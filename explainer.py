# -*- coding: utf-8 -*-
"""
explainer.py
============
使用 SHAP TreeExplainer 解釋 IsolationForest 判定結果，
並將 Top-K 貢獻特徵轉為自然語言判定原因。
"""
from __future__ import annotations

import logging
from typing import List, Tuple

import numpy as np
import pandas as pd

try:
    import shap
    _HAS_SHAP = True
except Exception as e:  # pragma: no cover
    _HAS_SHAP = False
    _shap_err = e

logger = logging.getLogger(__name__)


# 特徵名 → 自然語言範本（缺少對應則走通用範本）
FEATURE_DESCRIPTIONS = {
    "distinct_dst_port":       "在此視窗內連線 {value:.0f} 個不同目的埠",
    "distinct_dst_ip":         "掃描 {value:.0f} 個不同目的 IP",
    "syn_ratio":               "SYN 旗標比例達 {value:.0%}",
    "rst_ratio":               "RST 旗標比例達 {value:.0%}",
    "flow_count":              "flow 筆數高達 {value:.0f} 筆",
    "total_bytes":             "累計傳輸位元組 {value:,.0f} bytes",
    "total_packets":           "累計封包數 {value:,.0f} 個",
    "avg_duration":            "平均連線時間 {value:.2f} 秒",
    "std_duration":            "連線時間標準差 {value:.2f}",
    "avg_flow_rate":           "平均流量速率 {value:,.0f} bytes/s",
    "max_flow_rate":           "尖峰流量速率 {value:,.0f} bytes/s",
    "bytes_cv":                "bytes 變異係數 {value:.2f}（低變異暗示週期性）",
    "port_ip_ratio":           "port/IP 比例 {value:.2f}",
    "bytes_per_flow":          "每 flow 平均 {value:,.0f} bytes",
    "bytes_per_packet":        "每封包 {value:.1f} bytes",
    "packets_per_sec":         "每秒 {value:.1f} 封包",
    "bytes_per_sec":           "每秒 {value:,.0f} bytes",
    "avg_packet_size":         "平均封包大小 {value:.0f} bytes",
    "Flow Duration":           "flow 持續時間 {value:.0f} ms",
    "Total Bytes":             "傳輸位元組 {value:,.0f}",
    "Total Packets":           "封包數 {value:,.0f}",
    "Flow Rate":               "流量速率 {value:,.0f} bytes/s",
}


def _describe(feature: str, value: float) -> str:
    tmpl = FEATURE_DESCRIPTIONS.get(feature)
    if tmpl:
        try:
            return tmpl.format(value=value)
        except Exception:
            pass
    # 通用範本
    return f"{feature} = {value:.3f}"


def build_explainer(iforest, X_background: pd.DataFrame):
    """建立 shap TreeExplainer（若 SHAP 不可用則回傳 None）。"""
    if not _HAS_SHAP:
        logger.warning(f"SHAP 不可用（{_shap_err}），將以特徵原始值近似排序")
        return None
    try:
        explainer = shap.TreeExplainer(iforest, X_background.values)
        logger.info("SHAP TreeExplainer 建立完成")
        return explainer
    except Exception as e:
        logger.warning(f"SHAP TreeExplainer 建立失敗：{e}，改用近似方法")
        return None


def explain_anomalies(
    explainer,
    X: pd.DataFrame,
    feature_names: List[str],
    top_k: int = 3,
) -> Tuple[List[List[Tuple[str, float, float]]], List[str]]:
    """
    對每筆資料計算 SHAP 貢獻並回傳 Top-K 特徵與自然語言描述。

    Returns:
        top_features: List[ List[(feature, shap_value, original_value)] ]
        reasons:      List[str]  自然語言判定原因
    """
    if explainer is not None:
        try:
            shap_values = explainer.shap_values(X.values, check_additivity=False)
        except Exception as e:
            logger.warning(f"SHAP 計算失敗：{e}，回退到近似方法")
            shap_values = None
    else:
        shap_values = None

    if shap_values is None:
        # 近似：以標準化後的絕對值作為重要性
        shap_values = np.abs(X.values)

    top_features: List[List[Tuple[str, float, float]]] = []
    reasons: List[str] = []

    abs_shap = np.abs(shap_values)
    for i in range(len(X)):
        idx = np.argsort(-abs_shap[i])[:top_k]
        entry = []
        parts = []
        for j in idx:
            fname = feature_names[j]
            sv = float(shap_values[i, j])
            ov = float(X.iloc[i, j])
            entry.append((fname, sv, ov))
            parts.append(_describe(fname, ov))
        top_features.append(entry)
        reasons.append("；".join(parts))

    return top_features, reasons


def explain_with_original_values(
    explainer,
    X_scaled: pd.DataFrame,
    X_original: pd.DataFrame,
    feature_names: List[str],
    top_k: int = 3,
) -> Tuple[List[List[dict]], List[str]]:
    """
    強化版：以 SHAP 排序 Top-K，但顯示原始值（未標準化）於自然語言中。

    Returns:
        detailed: 每筆 [{feature, shap, original_value, scaled_value}, ...]
        reasons:  自然語言字串
    """
    if explainer is not None:
        try:
            shap_values = explainer.shap_values(X_scaled.values, check_additivity=False)
        except Exception as e:
            logger.warning(f"SHAP 計算失敗：{e}，改採近似排序")
            shap_values = None
    else:
        shap_values = None

    if shap_values is None:
        shap_values = np.abs(X_scaled.values)

    abs_shap = np.abs(shap_values)
    detailed: List[List[dict]] = []
    reasons: List[str] = []

    # 對齊 X_original 與 feature_names（僅取交集）
    common = [f for f in feature_names if f in X_original.columns]
    orig_idx = {f: feature_names.index(f) for f in common}

    for i in range(len(X_scaled)):
        idx = np.argsort(-abs_shap[i])[:top_k]
        entry = []
        parts = []
        for j in idx:
            fname = feature_names[j]
            sv = float(shap_values[i, j])
            scaled_v = float(X_scaled.iloc[i, j])
            # 找原始值：若原始欄位存在則用之，否則用標準化後
            if fname in X_original.columns:
                orig_v = float(X_original.iloc[i][fname])
            else:
                orig_v = scaled_v
            entry.append({
                "feature": fname,
                "shap": round(sv, 4),
                "original_value": round(orig_v, 4),
                "scaled_value": round(scaled_v, 4),
            })
            parts.append(_describe(fname, orig_v))
        detailed.append(entry)
        reasons.append("；".join(parts))

    return detailed, reasons
