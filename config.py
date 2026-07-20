# -*- coding: utf-8 -*-
"""
config.py
==========
集中管理所有可調參數（資料路徑、聚合視窗、模型超參數、分類規則、風險權重、報表輸出）。
所有其他模組皆從此匯入 CONFIG（dataclass 實例），方便統一調整。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List


# ---------- 目錄設定 ----------
BASE_DIR: Path = Path(__file__).resolve().parent
SOURCE_DIR: Path = BASE_DIR / "Source"      # 輸入 NetFlow CSV
HTML_DIR: Path = BASE_DIR / "html"          # HTML 報表輸出
RESULT_DIR: Path = BASE_DIR / "result"      # CSV / JSON / log / model 輸出
MODEL_DIR: Path = RESULT_DIR / "models"     # 模型與 metadata
LOG_DIR: Path = RESULT_DIR / "logs"         # 日誌檔
TEMPLATE_DIR: Path = BASE_DIR / "templates"  # Jinja2 樣板

for _d in (SOURCE_DIR, HTML_DIR, RESULT_DIR, MODEL_DIR, LOG_DIR, TEMPLATE_DIR):
    _d.mkdir(parents=True, exist_ok=True)


# ---------- 攻擊分類規則（rule-based 門檻） ----------
# 集中於此，便於資安人員依環境微調
RULES: Dict[str, Dict[str, float]] = {
    "PortScanning": {
        "min_distinct_dst_port": 50,   # 短時間內連線超過 50 個不同 port
        "min_syn_ratio": 0.7,          # SYN 比例 > 70%
        "max_bytes_per_flow": 200,     # 每 flow bytes 極低（多為 SYN 探測）
    },
    "HostScanning": {
        "min_distinct_dst_ip": 30,     # 連線超過 30 個不同目的 IP
        "max_avg_duration": 1.0,       # 平均連線 <= 1 秒
    },
    "DDoS": {
        "min_flow_rate": 1_000_000,    # Bytes/sec 極高
        "min_total_packets": 5000,     # 大量封包
        "min_syn_ratio": 0.5,
    },
    "C2Beaconing": {
        "max_duration_std": 2.0,       # duration 標準差極低（規律）
        "min_flow_count": 5,           # 至少 5 次連線
        "max_bytes_std_ratio": 0.2,    # bytes 變異係數低
    },
    "DataExfiltration": {
        "min_total_bytes": 50_000_000,  # 外送流量超過 50MB
        "min_avg_packet_size": 1000,
    },
    "BruteForce": {
        "sensitive_ports": [22, 3389, 445, 21, 23, 1433, 3306],
        "min_flow_count": 20,
        "max_avg_duration": 5.0,
    },
}


# ---------- 攻擊分類固有嚴重度（風險評分用） ----------
CLASS_SEVERITY: Dict[str, float] = {
    "DataExfiltration": 1.00,
    "C2Beaconing":      0.95,
    "DDoS":             0.90,
    "BruteForce":       0.80,
    "HostScanning":     0.65,
    "PortScanning":     0.60,
    "UnknownAnomaly":   0.50,
}


# ---------- 風險評分權重 ----------
RISK_WEIGHTS: Dict[str, float] = {
    "anomaly_score":     0.45,   # 模型分數（權重最高）
    "class_severity":    0.25,   # 攻擊類型嚴重度
    "scope":             0.15,   # 影響範圍（distinct IP/port）
    "consensus":         0.10,   # 多模型共識
    "asset_sensitivity": 0.05,   # 目標資產敏感度（可選）
}


# ---------- 風險等級門檻 ----------
RISK_LEVELS: List[tuple] = [
    ("Critical", 90, "#C0392B"),
    ("High",     70, "#E67E22"),
    ("Medium",   40, "#F1C40F"),
    ("Low",       0, "#7F8C8D"),
]


@dataclass
class Config:
    """系統主要設定（dataclass），可依需求覆寫。"""

    # ----- 資料載入 -----
    input_path: str = str(SOURCE_DIR / "netflow.csv")  # 僅分析此檔案
    file_format: str = "csv"              # csv / nfdump / ipfix (擴充介面)
    chunksize: int = 200_000              # 大檔案分批讀取
    encoding: str = "utf-8"

    # ----- 聚合設定 -----
    use_aggregation: bool = True          # True: session-level；False: 單筆 flow
    window_minutes: int = 5               # 時間視窗大小（分鐘）
    aggregate_by: str = "SourceIP"        # 聚合鍵

    # ----- 特徵工程 -----
    log_transform_cols: List[str] = field(default_factory=lambda: [
        "Total Bytes", "Total Packets", "Flow Duration", "Flow Rate",
    ])
    drop_cols_for_model: List[str] = field(default_factory=lambda: [
        "Source IP", "Destination IP", "Timestamp",
    ])

    # ----- Isolation Forest -----
    iforest_n_estimators: int = 200
    iforest_max_samples: str | int = "auto"
    iforest_contamination: str | float = "auto"   # 建議值 0.01（真實環境異常 < 1%）
    iforest_random_state: int = 42

    # ----- 對照模型 -----
    lof_n_neighbors: int = 20
    lof_contamination: float = 0.01
    ocsvm_nu: float = 0.01
    ocsvm_kernel: str = "rbf"
    ocsvm_gamma: str = "scale"

    # ----- 告警閾值 -----
    alert_percentile: float = 99.0        # P99 之上視為異常告警

    # ----- 報表 -----
    top_n_ip: int = 10
    top_n_port: int = 20
    detail_page_size: int = 50
    model_version: str = "v1.0.0"

    # ----- 漂移監控 -----
    psi_threshold: float = 0.2            # PSI > 0.2 建議重訓


# 全域單例
CONFIG = Config()
