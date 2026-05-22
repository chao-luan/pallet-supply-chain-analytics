import os
import json
import time
import uuid
import threading
import subprocess
import sys
from datetime import datetime

import pandas as pd
import requests
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse

from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.interval import IntervalTrigger

from src.training import train_full_and_save
from src.inference import predict_future_30d_daily

app = FastAPI(title="Stable Pallet Forecast Service", version="4.0")

# ======================
# 路径配置
# ======================
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
PROCESSED_DIR = os.getenv("PROCESSED_DIR", os.path.join(PROJECT_ROOT, "processed"))
MODEL_DIR = os.getenv("MODEL_DIR", os.path.join(PROJECT_ROOT, "model3"))
RESULT_DIR = os.getenv("RESULT_DIR", os.path.join(PROJECT_ROOT, "result3"))

os.makedirs(PROCESSED_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

#数据处理
DATA_PROCESS_SCRIPT = os.getenv("DATA_PROCESS_SCRIPT", os.path.join(PROCESSED_DIR, "data_process.py"))
DATA_PROCESS_CWD = os.getenv("DATA_PROCESS_CWD", PROCESSED_DIR)
PYTHON_BIN = os.getenv("PYTHON_BIN", sys.executable)

# 训练用数据
DATA_PATH = os.getenv("DATA_PATH", os.path.join(PROCESSED_DIR, "merged_overdue_dataset.csv"))

# 训练的模型
MODEL_PATH = os.getenv("MODEL_PATH", os.path.join(MODEL_DIR, "stable_pallet_models.pkl"))
RESULT_CSV = os.getenv("RESULT_CSV", os.path.join(RESULT_DIR, "stable_predictions_30days.csv"))

# 临时文件
MODEL_TMP = MODEL_PATH + ".tmp"
RESULT_TMP = RESULT_CSV + ".tmp"

# 推送目标
PUSH_URL = os.getenv("PUSH_URL", "").strip()
PUSH_TOKEN = os.getenv("PUSH_TOKEN", "").strip()

# 模型过期阈值：默认14天
MODEL_TTL_SECONDS = int(os.getenv("MODEL_TTL_SECONDS", str(14 * 24 * 3600)))

# APScheduler时区
SCHED_TZ = os.getenv("TZ", "Asia/Shanghai")
scheduler = BackgroundScheduler(timezone=SCHED_TZ)

# ======================
# 任务管理，同一时刻只跑一个pipeline
# ======================
JOBS = {}
JOBS_LOCK = threading.Lock()
PIPELINE_LOCK = threading.Lock()


def _now_str():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _set_job(job_id: str, **kwargs):
    with JOBS_LOCK:
        JOBS.setdefault(job_id, {})
        JOBS[job_id].update(kwargs)


def _get_job(job_id: str):
    with JOBS_LOCK:
        return JOBS.get(job_id)


def _model_is_stale() -> bool:
    if not os.path.exists(MODEL_PATH):
        return True
    mtime = os.path.getmtime(MODEL_PATH)
    return (time.time() - mtime) > MODEL_TTL_SECONDS


def _atomic_replace(src: str, dst: str, retries: int = 10, sleep_sec: float = 0.3):
    """
    原子替换：保证数据完整性
    """
    last_err = None
    for _ in range(retries):
        try:
            os.replace(src, dst)
            return
        except Exception as e:
            last_err = e
            time.sleep(sleep_sec)
    raise RuntimeError(f"atomic replace failed: {src} -> {dst}, err={last_err}")


def _run_data_process() -> str:
    """
    跑processed/data_process.py更新数据。
    """
    if not os.path.exists(DATA_PROCESS_SCRIPT):
        raise FileNotFoundError(f"data_process.py not found: {DATA_PROCESS_SCRIPT}")

    p = subprocess.run(
        [PYTHON_BIN, DATA_PROCESS_SCRIPT],
        cwd=DATA_PROCESS_CWD,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if p.returncode != 0:
        err = (p.stderr or "")[-3000:]
        out = (p.stdout or "")[-3000:]
        raise RuntimeError(f"data_process failed.\nSTDOULOCAL_PATH_REDACTED")

    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Expected dataset not found after data_process: {DATA_PATH}")

    return (p.stdout or "")[-1500:]


def _push_by_user(csv_path: str):
    """
    按user_id推送：每个会员一个payload
    """
    if not PUSH_URL:
        return {"pushed": False, "reason": "PUSH_URL not set"}
    if not os.path.exists(csv_path):
        return {"pushed": False, "reason": f"CSV not found: {csv_path}"}

    headers = {"Content-Type": "application/json"}
    if PUSH_TOKEN:
        headers["Authorization"] = f"Bearer {PUSH_TOKEN}"

    df = pd.read_csv(csv_path)
    if df.empty:
        return {"pushed": True, "users": 0, "rows": 0}

    df["user_id"] = df["user_id"].astype(str)

    users = 0
    rows_sent = 0

    for user_id, g in df.groupby("user_id"):
        rows = g.sort_values("date").to_dict(orient="records")
        payload = {
            "type": "stable_predictions_30days",
            "generated_at": _now_str(),
            "user_id": user_id,
            "rows": rows,
        }
        r = requests.post(
            PUSH_URL,
            headers=headers,
            data=json.dumps(payload, ensure_ascii=False),
            timeout=120,
        )
        r.raise_for_status()
        users += 1
        rows_sent += len(rows)

    return {"pushed": True, "users": users, "rows": rows_sent}


def _run_pipeline(job_id: str, do_train: bool, do_predict: bool, do_push: bool):
    """
    后台pipeline
    """
    _set_job(job_id, status="running", started_at=_now_str(), progress=0, message="Pipeline started")

    with PIPELINE_LOCK:
        try:
            # 0) 训练前：更新数据
            if do_train or do_predict:
                _set_job(job_id, progress=5, message="Data processing started")
                log_tail = _run_data_process()
                _set_job(job_id, progress=12, message="Data processing finished", data_process_log_tail=log_tail)
            else:
                _set_job(job_id, progress=10, message="Data processing skipped")

            # 1) 训练
            trained_meta = None
            if do_train:
                _set_job(job_id, progress=15, message="Training started")
                trained_meta = train_full_and_save(data_path=DATA_PATH, model_path=MODEL_TMP)
                _set_job(job_id, progress=45, message="Training finished", train_meta_path=trained_meta)
            else:
                _set_job(job_id, progress=30, message="Training skipped")

            # 2) 预测
            pred_rows = 0
            pred_users = 0
            if do_predict:
                _set_job(job_id, progress=55, message="Prediction started")
                # 如果本次训练了新模型，用 MODEL_TMP；否则用稳定的 MODEL_PATH
                model_for_pred = MODEL_TMP if do_train else MODEL_PATH
                pred_df = predict_future_30d_daily(
                    data_path=DATA_PATH,
                    model_path=model_for_pred,
                    days=30,
                    save_csv_path=RESULT_TMP,
                )
                pred_rows = int(len(pred_df))
                pred_users = int(pred_df["user_id"].nunique()) if (not pred_df.empty and "user_id" in pred_df.columns) else 0
                _set_job(
                    job_id,
                    progress=85,
                    message="Prediction finished",
                    result_rows=pred_rows,
                    result_users=pred_users,
                    result_tmp=RESULT_TMP,
                )
            else:
                _set_job(job_id, progress=70, message="Prediction skipped")

            # 3) 原子替换
            _set_job(job_id, progress=90, message="Publishing artifacts (atomic replace)")

            # 3.1 替换模型
            if do_train:
                if not os.path.exists(MODEL_TMP):
                    raise FileNotFoundError(f"MODEL_TMP missing: {MODEL_TMP}")
                _atomic_replace(MODEL_TMP, MODEL_PATH)

                # 同步 meta 文件名（可选）
                # train_full_and_save 会生成 <model>_meta.json
                tmp_meta = os.path.splitext(MODEL_TMP)[0] + "_meta.json"
                stable_meta = os.path.splitext(MODEL_PATH)[0] + "_meta.json"
                if os.path.exists(tmp_meta):
                    _atomic_replace(tmp_meta, stable_meta)

                _set_job(job_id, model_path=MODEL_PATH)

            # 3.2 替换结果 CSV
            if do_predict:
                if not os.path.exists(RESULT_TMP):
                    raise FileNotFoundError(f"RESULT_TMP missing: {RESULT_TMP}")
                _atomic_replace(RESULT_TMP, RESULT_CSV)
                _set_job(job_id, result_csv=RESULT_CSV)

            _set_job(job_id, progress=93, message="Publish finished")

            # 4) 推送（按会员）
            if do_push:
                _set_job(job_id, progress=95, message="Push started")
                push_res = _push_by_user(RESULT_CSV)
                _set_job(job_id, progress=98, message="Push finished", push_result=push_res)
            else:
                _set_job(job_id, progress=97, message="Push skipped")

            _set_job(job_id, status="done", progress=100, finished_at=_now_str(), message="Pipeline done")

        except Exception as e:
            _set_job(job_id, status="failed", finished_at=_now_str(), error=str(e), message="Pipeline failed")


def _start_job(do_train: bool, do_predict: bool, do_push: bool) -> str:
    job_id = uuid.uuid4().hex
    _set_job(job_id, status="queued", created_at=_now_str(), do_train=do_train, do_predict=do_predict, do_push=do_push)
    t = threading.Thread(target=_run_pipeline, args=(job_id, do_train, do_predict, do_push), daemon=True)
    t.start()
    return job_id


# ======================
# 定时任务：每14天重训+预测+推送（包含 data_process）
# ======================
def scheduled_retrain_predict_push():
    _start_job(do_train=True, do_predict=True, do_push=True)


@app.on_event("startup")
def on_startup():
    # 启动时：如果没模型，先后台训练一次（只训练，不预测不推送）
    if not os.path.exists(MODEL_PATH):
        _start_job(do_train=True, do_predict=False, do_push=False)

    # 每14天跑一次全流程
    scheduler.add_job(
        scheduled_retrain_predict_push,
        trigger=IntervalTrigger(days=14),
        id="retrain_predict_push_14d",
        replace_existing=True,
        max_instances=1,
        coalesce=True,
        misfire_grace_time=3600,
    )
    scheduler.start()


@app.on_event("shutdown")
def on_shutdown():
    scheduler.shutdown(wait=False)


# ======================
# API
# ======================
@app.get("/health")
def health():
    return {
        "status": "ok",
        "time": _now_str(),
        "data_path": DATA_PATH,
        "model_path": MODEL_PATH,
        "result_csv": RESULT_CSV,
    }


# 手动训练：更新数据 -> 训练（不预测）
@app.post("/jobs/train")
def start_train():
    job_id = _start_job(do_train=True, do_predict=False, do_push=False)
    return {"ok": True, "job_id": job_id, "note": "data_process + train only (no predict)"}


# 手动预测：默认模型过期则先训练；预测结果发布后不影响查询
@app.post("/jobs/predict")
def start_predict(
    retrain_if_stale: bool = Query(True, description="模型过期则先训练再预测"),
    also_push: bool = Query(False, description="预测完成后是否按会员推送"),
):
    do_train = bool(retrain_if_stale and _model_is_stale())
    job_id = _start_job(do_train=do_train, do_predict=True, do_push=also_push)
    return {"ok": True, "job_id": job_id, "will_retrain": do_train}


# 手动全流程：更新数据 -> 训练 -> 预测 -> 按会员推送
@app.post("/jobs/train_predict_push")
def start_train_predict_push():
    job_id = _start_job(do_train=True, do_predict=True, do_push=True)
    return {"ok": True, "job_id": job_id}


# 查任务进度
@app.get("/jobs/{job_id}")
def get_job(job_id: str):
    job = _get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="job_id not found")
    return {"ok": True, "job": job}


# 结果元信息
@app.get("/results/latest_meta")
def latest_meta():
    if not os.path.exists(RESULT_CSV):
        return {"ok": True, "exists": False}

    stat = os.stat(RESULT_CSV)
    return {
        "ok": True,
        "exists": True,
        "result_csv": RESULT_CSV,
        "updated_at": datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
        "size_bytes": stat.st_size,
    }


# 仅返回有哪些user_id
@app.get("/results/users")
def list_users(limit: int = 2000):
    if not os.path.exists(RESULT_CSV):
        raise HTTPException(status_code=404, detail="result csv not found")
    df = pd.read_csv(RESULT_CSV, usecols=["user_id"])
    users = df["user_id"].dropna().astype(str).unique().tolist()
    return {"ok": True, "count": len(users), "users": users[:limit]}


# 返回某个 user 的预测明细
@app.get("/results/user/{user_id}")
def get_user_results(user_id: str):
    if not os.path.exists(RESULT_CSV):
        raise HTTPException(status_code=404, detail="result csv not found")

    df = pd.read_csv(RESULT_CSV)
    if "user_id" not in df.columns:
        raise HTTPException(status_code=500, detail="result csv missing user_id column")

    df["user_id"] = df["user_id"].astype(str)
    sub = df[df["user_id"] == str(user_id)].sort_values("date")
    data = sub.to_dict(orient="records")
    return {"ok": True, "user_id": str(user_id), "rows": len(data), "data": data}



# 推送最新结果（按 user_id）
@app.post("/push_latest")
def push_latest():
    try:
        res = _push_by_user(RESULT_CSV)
        return {"ok": True, **res}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ======================
# main：端口 8003
# ======================
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=8003, reload=False)
