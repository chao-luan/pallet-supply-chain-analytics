import os
import sys
import subprocess
import threading
from datetime import datetime
from typing import List, Dict, Optional
import pandas as pd

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.interval import IntervalTrigger


# =========================
# 基本配置
# =========================
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

PROCESSED_SCRIPT = os.getenv("PROCESSED_SCRIPT", "processed/data_process.py")
TRAIN_SCRIPT = os.getenv("TRAIN_SCRIPT", "LightGBM_LSTM.py")
SCORE_SCRIPT = os.getenv("SCORE_SCRIPT", "final_scores.py")

API_HOST = "0.0.0.0"
API_PORT = 8002

# 启动时是否自动跑一遍pipeline(也就是是否再重新训练一遍)
#启动时自动跑一遍
# RUN_PIPELINE_ON_STARTUP = os.getenv("RUN_PIPELINE_ON_STARTUP", "1") == "1"
#启动时不训练，直接推送现有结果到api
RUN_PIPELINE_ON_STARTUP = os.getenv("RUN_PIPELINE_ON_STARTUP", "1") == "0"

# 运行日志目录
LOG_DIR = os.path.join(PROJECT_ROOT, "logs")
os.makedirs(LOG_DIR, exist_ok=True)
PIPELINE_LOG = os.path.join(LOG_DIR, "pipeline.log")

# 防重入锁文件（避免同一时间跑两次模型训练）
LOCK_FILE = os.path.join(LOG_DIR, "pipeline.lock")


app = FastAPI(title="会员信用评分查询API（14天自动重新训练）")


# API的数据结构
class UserScore(BaseModel):
    user_id: str
    user_name: str
    trade_score: float
    finance_score: float
    cooperation_score: float
    final_score: float
    poy_rank: Optional[int] = None
    fdy_rank: Optional[int] = None
    rank_info: str
    风险等级: str


class BatchPushData(BaseModel):
    scores: List[UserScore]
    train_time: str



SCORES_LOCK = threading.RLock()
USER_SCORES: Dict[str, UserScore] = {}
LAST_TRAIN: str = ""


# pipeline状态
PIPELINE_STATE = {
    "running": False,
    "last_start": None,
    "last_end": None,
    "last_ok": None,
    "last_error": None,
    "last_steps": [],
}
PIPELINE_STATE_LOCK = threading.RLock()

scheduler: Optional[BackgroundScheduler] = None


def _now_str():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _append_log(line: str):
    line = f"[{_now_str()}] {line}"
    print(line)
    with open(PIPELINE_LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def _acquire_lock() -> bool:
    # 原子创建锁文件锁
    try:
        fd = os.open(LOCK_FILE, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, str(os.getpid()).encode("utf-8"))
        os.close(fd)
        return True
    except FileExistsError:
        return False


def _release_lock():
    try:
        if os.path.exists(LOCK_FILE):
            os.remove(LOCK_FILE)
    except Exception:
        pass


def _run_py(script_rel_path: str, step_name: str):
    script_path = os.path.join(PROJECT_ROOT, script_rel_path)
    if not os.path.exists(script_path):
        raise FileNotFoundError(f"找不到脚本：{script_rel_path}（解析到：{script_path}）")

    cmd = [sys.executable, "-X", "utf8", script_path]
    _append_log(f"STEP START: {step_name} | CMD: {' '.join(cmd)}")

    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    env["SCORE_PUSH_URL"] = f"http://127.0.0.1:{API_PORT}/push_scores"

    proc = subprocess.run(
        cmd,
        cwd=PROJECT_ROOT,
        capture_output=True,
        env=env
    )

    stdout = (proc.stdout or b"").decode("utf-8", errors="replace").strip()
    stderr = (proc.stderr or b"").decode("utf-8", errors="replace").strip()

    if stdout:
        _append_log(f"{step_name} STDOULOCAL_PATH_REDACTED")
    if stderr:
        _append_log(f"{step_name} STDERLOCAL_PATH_REDACTED")

    if proc.returncode != 0:
        raise RuntimeError(f"{step_name} 失败，returncode={proc.returncode}")

    _append_log(f"STEP END: {step_name} | OK")


# 启动时从CSV回灌旧结果
BOOTSTRAP_CSV = os.getenv("BOOTSTRAP_CSV", "final_results_with_ranking.csv")

def bootstrap_from_csv():
    """
    启动：从final_results_with_ranking.csv回灌到内存
    """
    global USER_SCORES, LAST_TRAIN

    path = os.path.join(PROJECT_ROOT, BOOTSTRAP_CSV)
    if not os.path.exists(path):
        _append_log(f"BOOTSTRAP: CSV not found: {path}")
        return

    try:
        df = pd.read_csv(path, dtype={"user_id": str})
    except Exception as e:
        _append_log(f"BOOTSTRAP: read csv failed: {repr(e)}")
        return

    required = ["user_id", "user_name", "trade_score", "finance_score",
                "cooperation_score", "final_score", "风险等级"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        _append_log(f"BOOTSTRAP: missing columns in CSV: {missing}")
        _append_log(f"BOOTSTRAP: csv columns are: {list(df.columns)}")
        return

    has_product_type = "product_type" in df.columns
    has_inv_zero = "is_inventory_all_zero" in df.columns
    has_poy_rank = "POY_rank" in df.columns
    has_fdy_rank = "FDY_rank" in df.columns
    has_poy_total = "POY_total" in df.columns
    has_fdy_total = "FDY_total" in df.columns

    new_map: Dict[str, UserScore] = {}
    ok_count, skip_count = 0, 0

    for _, row in df.iterrows():
        uid = str(row.get("user_id", "")).strip()
        if not uid:
            skip_count += 1
            continue

        poy_rank = row.get("POY_rank") if has_poy_rank else None
        fdy_rank = row.get("FDY_rank") if has_fdy_rank else None
        poy_total = row.get("POY_total", 0) if has_poy_total else 0
        fdy_total = row.get("FDY_total", 0) if has_fdy_total else 0

        product_type = str(row.get("product_type", "")).strip() if has_product_type else ""
        inv_zero = int(row.get("is_inventory_all_zero", 0) or 0) if has_inv_zero else 0

        if not product_type:
            rank_info = "缺少会员使用托盘类型的信息"
        elif inv_zero == 1:
            rank_info = "六个月内库存全为0，未参与排名"
        else:
            parts = []
            if poy_rank is not None and not pd.isna(poy_rank) and int(poy_total or 0) > 0:
                parts.append(f"POY排名：{int(poy_rank)}/{int(poy_total)}")
            if fdy_rank is not None and not pd.isna(fdy_rank) and int(fdy_total or 0) > 0:
                parts.append(f"FDY排名：{int(fdy_rank)}/{int(fdy_total)}")
            rank_info = "，".join(parts)

        try:
            score = UserScore(
                user_id=uid,
                user_name=str(row.get("user_name", "")),
                trade_score=float(row.get("trade_score", 0) or 0),
                finance_score=float(row.get("finance_score", 0) or 0),
                cooperation_score=float(row.get("cooperation_score", 0) or 0),
                final_score=float(row.get("final_score", 0) or 0),
                poy_rank=None if (poy_rank is None or pd.isna(poy_rank)) else int(poy_rank),
                fdy_rank=None if (fdy_rank is None or pd.isna(fdy_rank)) else int(fdy_rank),
                rank_info=rank_info,
                风险等级=str(row.get("风险等级", "")),
            )
            new_map[uid] = score
            ok_count += 1
        except Exception:
            skip_count += 1

    with SCORES_LOCK:
        USER_SCORES = new_map
        LAST_TRAIN = f"bootstrap_from_csv@{_now_str()}"

    _append_log(f"BOOTSTRAP: loaded={ok_count}, skipped={skip_count}, file={path}")



def run_pipeline():
    """
    14天一次的总流程：processed->train->final_scores
    """
    with PIPELINE_STATE_LOCK:
        if PIPELINE_STATE["running"]:
            _append_log("PIPELINE SKIP: already running")
            return

    # 防止多进程
    if not _acquire_lock():
        _append_log("PIPELINE SKIP: lock exists (another run in progress)")
        return

    with PIPELINE_STATE_LOCK:
        PIPELINE_STATE["running"] = True
        PIPELINE_STATE["last_start"] = _now_str()
        PIPELINE_STATE["last_end"] = None
        PIPELINE_STATE["last_ok"] = None
        PIPELINE_STATE["last_error"] = None
        PIPELINE_STATE["last_steps"] = []

    _append_log("PIPELINE START")

    try:
        with PIPELINE_STATE_LOCK:
            PIPELINE_STATE["last_steps"].append({"step": "processed", "time": _now_str()})
        _run_py(PROCESSED_SCRIPT, "processed/data_process")

        with PIPELINE_STATE_LOCK:
            PIPELINE_STATE["last_steps"].append({"step": "train", "time": _now_str()})
        _run_py(TRAIN_SCRIPT, "train/LightGBM_LSTM")

        with PIPELINE_STATE_LOCK:
            PIPELINE_STATE["last_steps"].append({"step": "score_and_push", "time": _now_str()})
        _run_py(SCORE_SCRIPT, "score/final_scores (push to /push_scores)")

        with PIPELINE_STATE_LOCK:
            PIPELINE_STATE["last_ok"] = True

        _append_log("PIPELINE END: OK")

    except Exception as e:
        with PIPELINE_STATE_LOCK:
            PIPELINE_STATE["last_ok"] = False
            PIPELINE_STATE["last_error"] = str(e)

        _append_log(f"PIPELINE END: FAIL | error={e}")

    finally:
        with PIPELINE_STATE_LOCK:
            PIPELINE_STATE["running"] = False
            PIPELINE_STATE["last_end"] = _now_str()

        _release_lock()


@app.post("/push_scores", summary="训练后推送所有会员评分")
def push_scores(data: BatchPushData):
    """
    原子更新：构建新 dict -> 一次性替换
    避免 clear() + 逐条写入导致的“半更新窗口”
    """
    global USER_SCORES, LAST_TRAIN

    new_map = {score.user_id: score for score in data.scores}

    with SCORES_LOCK:
        USER_SCORES = new_map
        LAST_TRAIN = data.train_time

    return {"code": 200, "msg": f"成功接收{len(data.scores)}个会员评分", "last_train": LAST_TRAIN}


@app.get("/get_score", summary="查询会员评分")
def get_score(
    user_id: Optional[List[str]] = Query(None, description="会员ID，多个用逗号分隔，如：user1,user2")
):
    if not user_id:
        raise HTTPException(status_code=400, detail="请传入user_id参数，例：?user_id=user1,user2")

    with SCORES_LOCK:
        snapshot_scores = USER_SCORES
        snapshot_train = LAST_TRAIN

    result = []
    missing = []
    for uid in user_id:
        uid = uid.strip()
        if uid in snapshot_scores:
            result.append(snapshot_scores[uid].dict())
        else:
            missing.append(uid)

    response = {"code": 200, "last_train_time": snapshot_train, "data": result}
    if missing:
        response["warning"] = f"未找到以下会员：{','.join(missing)}"
    return response


# =========================
# 手动触发 / 查看调度状态
# =========================
@app.post("/trigger_retrain", summary="手动触发：processed->train->final_scores->push")
def trigger_retrain():
    run_pipeline()

    with PIPELINE_STATE_LOCK:
        state = dict(PIPELINE_STATE)

    with SCORES_LOCK:
        last_train = LAST_TRAIN

    return {
        "code": 200,
        "msg": "已触发流水线（processed->train->final_scores->push）",
        "pipeline_state": state,
        "last_train_time": last_train
    }


@app.get("/scheduler_status", summary="查看调度器与流水线状态")
def scheduler_status():
    next_run = None
    if scheduler:
        job = scheduler.get_job("retrain_job")
        if job and job.next_run_time:
            next_run = job.next_run_time.strftime("%Y-%m-%d %H:%M:%S")

    with PIPELINE_STATE_LOCK:
        state = dict(PIPELINE_STATE)

    with SCORES_LOCK:
        last_train = LAST_TRAIN
        count = len(USER_SCORES)

    return {
        "code": 200,
        "api": {"host": API_HOST, "port": API_PORT},
        "stored_scores_count": count,
        "last_train_time": last_train,
        "pipeline_state": state,
        "next_run_time": next_run,
        "log_file": PIPELINE_LOG
    }


# =========================
# APScheduler：启动时注册每14天任务
# =========================
@app.on_event("startup")
def on_startup():
    global scheduler

    _append_log("API STARTUP")

    scheduler = BackgroundScheduler(timezone="Asia/Shanghai")

    # 每14天跑一次
    scheduler.add_job(
        run_pipeline,
        trigger=IntervalTrigger(days=14),
        id="retrain_job",
        replace_existing=True,
        max_instances=1,
        coalesce=True,
        misfire_grace_time=3600
    )
    scheduler.start()
    _append_log("SCHEDULER STARTED: IntervalTrigger(days=14)")

    bootstrap_from_csv()

    # 启动时自动跑一次
    if RUN_PIPELINE_ON_STARTUP:
        def _bg_startup_train():
            try:
                run_pipeline()
            except Exception as e:
                print("Startup training failed:", repr(e))
                _append_log(f"Startup training failed: {repr(e)}")

        threading.Thread(target=_bg_startup_train, daemon=True).start()
        _append_log("Startup pipeline launched in background thread (non-blocking).")


@app.on_event("shutdown")
def on_shutdown():
    global scheduler
    _append_log("API SHUTDOWN")
    if scheduler:
        scheduler.shutdown(wait=False)
        scheduler = None


# =========================
# 本地启动
# =========================
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app="api:app", host=API_HOST, port=API_PORT, reload=False)
