# -*- coding: utf-8 -*-
from __future__ import annotations
from pathlib import Path
import json
import warnings
from typing import Optional, List

import pandas as pd


def _booster_feature_names(model):
    """从 lightgbm 模型里取训练时的特征名"""
    try:
        booster = getattr(model, "booster_", None) or getattr(model, "_Booster", None)
        if booster is not None:
            return list(booster.feature_name())
    except Exception:
        pass
    # sklearn 风格
    try:
        return list(getattr(model, "feature_names_in_", []))
    except Exception:
        return None


def _load_feature_list_from_artifacts(artifacts_dir: str | Path, product: Optional[str]):
    artifacts_dir = Path(artifacts_dir)
    cands = []
    if product:
        cands.append(artifacts_dir / f"{product}_feature_cols.json")
        cands.append(artifacts_dir / f"feature_cols_{product}.json")
    cands.append(artifacts_dir / "feature_cols.json")
    for p in cands:
        if p.exists():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                pass
    return None


def get_expected_feature_names(model, artifacts_dir: Optional[str | Path] = None, product: Optional[str] = None):
    names = None
    if artifacts_dir:
        names = _load_feature_list_from_artifacts(artifacts_dir, product)
    if not names:
        names = _booster_feature_names(model)
    return names


def ensure_feature_parity(model,
                          X: pd.DataFrame,
                          product: Optional[str] = None,
                          artifacts_dir: Optional[str | Path] = None,
                          fill_value: float = 0.0) -> pd.DataFrame:
    """
    预测前对齐特征：缺的补、顺序对上、多的删掉
    """
    if not isinstance(X, pd.DataFrame):
        raise TypeError("X must be a pandas DataFrame.")

    expected = get_expected_feature_names(model, artifacts_dir, product)

    # 拿不到就尽量不动
    if not expected:
        if hasattr(model, "n_features_in_") and X.shape[1] == int(model.n_features_in_):
            return X
        warnings.warn("Could not determine expected feature names; input kept unchanged.")
        return X

    Xc = X.copy()

    # 加缺少的列
    missing = [c for c in expected if c not in Xc.columns]
    for c in missing:
        Xc[c] = fill_value

    # 删多余的
    extras = [c for c in Xc.columns if c not in expected]
    if extras:
        Xc = Xc.drop(columns=extras)

    # 排序
    Xc = Xc[expected]

    # 类型兜底
    for c in Xc.columns:
        if Xc[c].dtype.kind not in "iufcb":
            Xc[c] = pd.to_numeric(Xc[c], errors="coerce").fillna(0.0)

    if missing or extras:
        warnings.warn(f"[feature_guard] aligned features. added={missing}, dropped={extras}")

    return Xc
