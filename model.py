# -*- coding: utf-8 -*-
"""
model.py
========
異常偵測模型建立與推論。

- 主模型：IsolationForest
- 對照組：LocalOutlierFactor(novelty=True)、OneClassSVM
- 三模型共識用於提升高信心告警品質
- Anomaly Score 以 min-max 正規化為 0~1（分數越高越異常）
- 依 P99 自動決定告警閾值（可從 CONFIG 覆寫）
- 模型 + Scaler + metadata 以 joblib 儲存於 result/models/
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

from config import CONFIG, MODEL_DIR

logger = logging.getLogger(__name__)


@dataclass
class ModelBundle:
    """封裝三個模型 + scaler + 特徵欄位 + 版本資訊。"""
    iforest: IsolationForest
    lof: LocalOutlierFactor
    ocsvm: OneClassSVM
    scaler: StandardScaler
    feature_names: list
    threshold: float
    version: str
    trained_at: str


# ---------- 訓練 ----------
def train_models(X: pd.DataFrame, scaler: StandardScaler, feature_names: list) -> ModelBundle:
    """
    訓練三個異常偵測模型並回傳 ModelBundle。

    Args:
        X: 已標準化的特徵矩陣
        scaler: 前處理 StandardScaler
        feature_names: 特徵欄位順序

    Returns:
        ModelBundle
    """
    logger.info("訓練 IsolationForest ...")
    iforest = IsolationForest(
        n_estimators=CONFIG.iforest_n_estimators,
        max_samples=CONFIG.iforest_max_samples,
        contamination=CONFIG.iforest_contamination,
        random_state=CONFIG.iforest_random_state,
        n_jobs=-1,
    )
    iforest.fit(X.values)

    logger.info("訓練 LocalOutlierFactor(novelty=True) ...")
    lof = LocalOutlierFactor(
        n_neighbors=CONFIG.lof_n_neighbors,
        contamination=CONFIG.lof_contamination,
        novelty=True,
        n_jobs=-1,
    )
    lof.fit(X.values)

    logger.info("訓練 OneClassSVM ...")
    # OCSVM 對大資料集較慢，對超過 20000 筆取樣訓練
    if len(X) > 20000:
        sample = X.sample(n=20000, random_state=CONFIG.iforest_random_state)
        logger.info(f"OCSVM 取樣 {len(sample):,} 筆訓練")
    else:
        sample = X
    ocsvm = OneClassSVM(
        nu=CONFIG.ocsvm_nu,
        kernel=CONFIG.ocsvm_kernel,
        gamma=CONFIG.ocsvm_gamma,
    )
    ocsvm.fit(sample.values)

    # 以 IsolationForest 的原始分數計算 P99 閾值
    raw = -iforest.decision_function(X.values)  # 越大越異常
    threshold = float(np.percentile(raw, CONFIG.alert_percentile))
    logger.info(f"IsolationForest 原始分數 P{CONFIG.alert_percentile} 閾值：{threshold:.4f}")

    bundle = ModelBundle(
        iforest=iforest,
        lof=lof,
        ocsvm=ocsvm,
        scaler=scaler,
        feature_names=list(feature_names),
        threshold=threshold,
        version=CONFIG.model_version,
        trained_at=datetime.now().isoformat(timespec="seconds"),
    )
    return bundle


# ---------- 推論 ----------
def predict_anomalies(bundle: ModelBundle, X: pd.DataFrame) -> pd.DataFrame:
    """
    對每筆資料執行三模型推論，並輸出：
        anomaly_score_raw / anomaly_score (0~1) / is_anomaly / consensus
    """
    if_raw = -bundle.iforest.decision_function(X.values)
    if_pred = (bundle.iforest.predict(X.values) == -1).astype(int)

    lof_raw = -bundle.lof.decision_function(X.values)
    lof_pred = (bundle.lof.predict(X.values) == -1).astype(int)

    ocsvm_raw = -bundle.ocsvm.decision_function(X.values)
    ocsvm_pred = (bundle.ocsvm.predict(X.values) == -1).astype(int)

    # min-max 正規化到 0~1
    def norm(a: np.ndarray) -> np.ndarray:
        lo, hi = np.min(a), np.max(a)
        if hi - lo < 1e-9:
            return np.zeros_like(a)
        return (a - lo) / (hi - lo)

    result = pd.DataFrame({
        "anomaly_score_raw": if_raw,
        "anomaly_score": norm(if_raw),
        "iforest_flag": if_pred,
        "lof_flag": lof_pred,
        "ocsvm_flag": ocsvm_pred,
        "lof_score": norm(lof_raw),
        "ocsvm_score": norm(ocsvm_raw),
    }, index=X.index)

    result["consensus"] = result[["iforest_flag", "lof_flag", "ocsvm_flag"]].sum(axis=1)
    result["consensus_label"] = result["consensus"].astype(str) + "/3"

    # 是否告警：IsolationForest 原始分數超過 P99 閾值
    result["is_anomaly"] = (result["anomaly_score_raw"] >= bundle.threshold).astype(int)

    n_alert = int(result["is_anomaly"].sum())
    logger.info(f"告警數（IsolationForest P{CONFIG.alert_percentile}）：{n_alert} / {len(result)}")
    return result


# ---------- 儲存 / 載入 ----------
def save_bundle(bundle: ModelBundle, model_dir: Path = MODEL_DIR) -> Path:
    """儲存模型與 metadata。"""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    fname = f"iforest_bundle_{bundle.version}_{ts}.joblib"
    fpath = model_dir / fname
    joblib.dump(bundle, fpath)

    meta = {
        "version": bundle.version,
        "trained_at": bundle.trained_at,
        "feature_names": bundle.feature_names,
        "threshold": bundle.threshold,
        "n_features": len(bundle.feature_names),
        "file": fname,
        "iforest": {
            "n_estimators": bundle.iforest.n_estimators,
            "max_samples": str(bundle.iforest.max_samples),
            "contamination": str(bundle.iforest.contamination),
        },
    }
    with open(model_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    logger.info(f"模型已儲存：{fpath}")
    return fpath


def load_bundle(path: Path) -> ModelBundle:
    """載入模型 bundle。"""
    return joblib.load(path)


# ---------- 重訓入口（維運用） ----------
def retrain(X: pd.DataFrame, scaler: StandardScaler, feature_names: list) -> Tuple[ModelBundle, Path]:
    """
    重新訓練模型並儲存新版本（供排程或漂移警示觸發）。
    """
    logger.info("=== 觸發重訓 ===")
    bundle = train_models(X, scaler, feature_names)
    fpath = save_bundle(bundle)
    return bundle, fpath


# ---------- 特徵漂移監控 ----------
def population_stability_index(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """
    計算 PSI（Population Stability Index）。
    PSI < 0.1 穩定；0.1~0.2 中等；> 0.2 建議重訓。
    """
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    breakpoints = np.quantile(expected, np.linspace(0, 1, bins + 1))
    breakpoints[0], breakpoints[-1] = -np.inf, np.inf

    e_perc, _ = np.histogram(expected, bins=breakpoints)
    a_perc, _ = np.histogram(actual, bins=breakpoints)
    e_perc = np.clip(e_perc / max(len(expected), 1), 1e-6, None)
    a_perc = np.clip(a_perc / max(len(actual), 1), 1e-6, None)
    psi = float(np.sum((a_perc - e_perc) * np.log(a_perc / e_perc)))
    return psi


def check_drift(baseline: pd.DataFrame, current: pd.DataFrame) -> Dict[str, float]:
    """對每個特徵計算 PSI，回傳超過門檻的欄位。"""
    drift: Dict[str, float] = {}
    for c in baseline.columns:
        if c in current.columns:
            psi = population_stability_index(baseline[c].values, current[c].values)
            if psi > CONFIG.psi_threshold:
                drift[c] = round(psi, 4)
    if drift:
        logger.warning(f"偵測到特徵漂移（PSI > {CONFIG.psi_threshold}）：{drift}")
    return drift
