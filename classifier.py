# -*- coding: utf-8 -*-
"""
classifier.py
=============
規則式攻擊分類 + 風險評分。

- classify_attack(): 依 CONFIG.RULES 判定攻擊類型
- risk_score():      綜合 anomaly_score、分類嚴重度、影響範圍、模型共識、資產敏感度
"""
from __future__ import annotations

import logging
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from config import CLASS_SEVERITY, CONFIG, RISK_LEVELS, RISK_WEIGHTS, RULES

logger = logging.getLogger(__name__)


# ---------- 分類 ----------
def _match_port_scanning(row: pd.Series) -> Tuple[bool, float]:
    r = RULES["PortScanning"]
    if "distinct_dst_port" not in row:
        return False, 0.0
    score = 0.0
    hits = 0
    if row.get("distinct_dst_port", 0) >= r["min_distinct_dst_port"]:
        hits += 1; score += 0.4
    if row.get("syn_ratio", 0) >= r["min_syn_ratio"]:
        hits += 1; score += 0.3
    if row.get("bytes_per_flow", 1e9) <= r["max_bytes_per_flow"]:
        hits += 1; score += 0.3
    return hits >= 2, score


def _match_host_scanning(row: pd.Series) -> Tuple[bool, float]:
    r = RULES["HostScanning"]
    if "distinct_dst_ip" not in row:
        return False, 0.0
    score = 0.0
    hits = 0
    if row.get("distinct_dst_ip", 0) >= r["min_distinct_dst_ip"]:
        hits += 1; score += 0.6
    if row.get("avg_duration", 1e9) <= r["max_avg_duration"]:
        hits += 1; score += 0.4
    return hits >= 2, score


def _match_ddos(row: pd.Series) -> Tuple[bool, float]:
    r = RULES["DDoS"]
    score = 0.0
    hits = 0
    rate = row.get("max_flow_rate", row.get("Flow Rate", 0))
    if rate >= r["min_flow_rate"]:
        hits += 1; score += 0.4
    if row.get("total_packets", row.get("Total Packets", 0)) >= r["min_total_packets"]:
        hits += 1; score += 0.4
    if row.get("syn_ratio", 0) >= r["min_syn_ratio"]:
        hits += 1; score += 0.2
    return hits >= 2, score


def _match_c2_beaconing(row: pd.Series) -> Tuple[bool, float]:
    r = RULES["C2Beaconing"]
    if "std_duration" not in row:
        return False, 0.0
    score = 0.0
    hits = 0
    if row.get("std_duration", 1e9) <= r["max_duration_std"]:
        hits += 1; score += 0.4
    if row.get("flow_count", 0) >= r["min_flow_count"]:
        hits += 1; score += 0.3
    if row.get("bytes_cv", 1e9) <= r["max_bytes_std_ratio"]:
        hits += 1; score += 0.3
    return hits >= 3, score


def _match_data_exfil(row: pd.Series) -> Tuple[bool, float]:
    r = RULES["DataExfiltration"]
    score = 0.0
    hits = 0
    total_bytes = row.get("total_bytes", row.get("Total Bytes", 0))
    if total_bytes >= r["min_total_bytes"]:
        hits += 1; score += 0.6
    if row.get("avg_packet_size", row.get("Avg Packet Size", 0)) >= r["min_avg_packet_size"]:
        hits += 1; score += 0.4
    return hits >= 1 and total_bytes >= r["min_total_bytes"], score


def _match_brute_force(row: pd.Series) -> Tuple[bool, float]:
    r = RULES["BruteForce"]
    port = row.get("Destination Port", -1)
    try:
        port = int(port)
    except Exception:
        port = -1
    score = 0.0
    hits = 0
    if port in r["sensitive_ports"]:
        hits += 1; score += 0.5
    if row.get("flow_count", 0) >= r["min_flow_count"]:
        hits += 1; score += 0.3
    if row.get("avg_duration", 1e9) <= r["max_avg_duration"]:
        hits += 1; score += 0.2
    return hits >= 2, score


MATCHERS = [
    ("DataExfiltration", _match_data_exfil),
    ("DDoS",             _match_ddos),
    ("C2Beaconing",      _match_c2_beaconing),
    ("BruteForce",       _match_brute_force),
    ("PortScanning",     _match_port_scanning),
    ("HostScanning",     _match_host_scanning),
]


def classify_attack(row: pd.Series) -> Tuple[str, float]:
    """
    依規則式判定攻擊類型。優先級由 MATCHERS 順序決定。

    Returns:
        (classification, classification_confidence)
    """
    best = ("UnknownAnomaly", 0.0)
    for name, fn in MATCHERS:
        ok, conf = fn(row)
        if ok and conf > best[1]:
            best = (name, conf)
    return best


# ---------- 風險評分 ----------
def _scope_score(row: pd.Series) -> float:
    """影響範圍分數（0~1）。"""
    dst_ip = row.get("distinct_dst_ip", 1)
    dst_port = row.get("distinct_dst_port", 1)
    # 對數縮放後映射
    return float(min(1.0, (np.log1p(dst_ip) + np.log1p(dst_port)) / 12.0))


def compute_risk(
    df_meta: pd.DataFrame,
    df_scores: pd.DataFrame,
    asset_sensitivity: Dict[str, float] | None = None,
) -> pd.DataFrame:
    """
    綜合各因子計算風險分數 (0~100) 與等級。

    Args:
        df_meta: 包含分類所需特徵（聚合後特徵欄位）
        df_scores: 包含 anomaly_score / consensus 等
        asset_sensitivity: {ip: 0~1}，可選

    Returns:
        DataFrame，包含 classification, classification_confidence,
        risk_score, risk_level, risk_color, recommendation
    """
    asset_sensitivity = asset_sensitivity or {}
    combined = pd.concat([df_meta.reset_index(drop=True),
                          df_scores.reset_index(drop=True)], axis=1)

    classifications: List[str] = []
    confidences: List[float] = []
    risk_scores: List[float] = []

    for _, row in combined.iterrows():
        cls, conf = classify_attack(row)
        classifications.append(cls)
        confidences.append(round(conf, 3))

        sev = CLASS_SEVERITY.get(cls, 0.5)
        anomaly = float(row.get("anomaly_score", 0.0))
        scope = _scope_score(row)
        consensus = float(row.get("consensus", 0)) / 3.0
        asset = asset_sensitivity.get(str(row.get("Destination IP", "")), 0.3)

        w = RISK_WEIGHTS
        score = (
            w["anomaly_score"]     * anomaly +
            w["class_severity"]    * sev +
            w["scope"]             * scope +
            w["consensus"]         * consensus +
            w["asset_sensitivity"] * asset
        ) * 100.0
        risk_scores.append(round(min(100.0, max(0.0, score)), 2))

    out = pd.DataFrame({
        "classification": classifications,
        "classification_confidence": confidences,
        "risk_score": risk_scores,
    })
    out["risk_level"], out["risk_color"] = zip(*[risk_bucket(s) for s in risk_scores])
    out["recommendation"] = [RECOMMENDATIONS.get(c, RECOMMENDATIONS["Default"])
                             for c in classifications]
    return out


def risk_bucket(score: float) -> Tuple[str, str]:
    """依 RISK_LEVELS 分級。"""
    for name, threshold, color in RISK_LEVELS:
        if score >= threshold:
            return name, color
    return "Low", "#7F8C8D"


# ---------- 建議處置 ----------
RECOMMENDATIONS: Dict[str, str] = {
    "PortScanning":
        "封鎖來源 IP、於防火牆加入速率限制；檢視內部主機是否已遭掃描並確認暴露服務。",
    "HostScanning":
        "隔離來源主機並全網段掃毒；檢查是否有橫向移動跡象與異常帳號活動。",
    "DDoS":
        "啟動流量清洗（Scrubbing）、與 ISP 協同過濾；於邊界防火牆封鎖攻擊 IP 段。",
    "C2Beaconing":
        "立即封鎖 C2 目的 IP/Domain 並隔離感染主機；擷取記憶體採證並全機掃毒。",
    "DataExfiltration":
        "阻斷外送連線、封鎖目的 IP；檢視 DLP 記錄並通報資安事件應變小組（CSIRT）。",
    "BruteForce":
        "啟用帳號鎖定與 MFA；封鎖來源 IP、檢查是否有帳號成功登入與可疑操作。",
    "UnknownAnomaly":
        "由資安人員人工複核；比對威脅情資（TI）並持續監控該來源。",
    "Default":
        "由資安人員複核並比對威脅情資。",
}
