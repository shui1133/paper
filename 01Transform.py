# -*- coding: utf-8 -*-
"""
01Transform.py
==============
讀取 Elasticsearch 匯出的 NetFlow JSON（`Source/netflow_10000.json`），
轉換為本案系統使用的 NetFlow CSV 格式（`Source/netflow.csv`）。

輸出欄位（與 `data_loader.EXPECTED_COLUMNS` 一致）：
    Timestamp, Source IP, Destination IP, Source Port, Destination Port,
    Protocol, TCP Flags, Flow Duration, Total Packets, Total Bytes,
    Avg Packet Size, Flow Rate

欄位對應（來源 → 目標）：
    @timestamp / event.end        → Timestamp（UTC，格式 YYYY-MM-DD HH:MM:SS.ffffff）
    source.ip                     → Source IP
    destination.ip                → Destination IP
    source.port                   → Source Port
    destination.port              → Destination Port
    network.transport             → Protocol（大寫；缺少時以 network.iana_number 推斷）
    network.flags[]               → TCP Flags（TCP 縮寫串，如 "PA"、"SA"）
    event.duration (ns)           → Flow Duration（毫秒）
    network.packets / source.packets → Total Packets
    network.bytes   / source.bytes   → Total Bytes
    Total Bytes / Total Packets   → Avg Packet Size
    Total Bytes / (Flow Duration/1000) → Flow Rate（bytes/sec）
"""
from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from config import SOURCE_DIR

logger = logging.getLogger(__name__)


# ---------- 常數 ----------
INPUT_JSON: Path = SOURCE_DIR / "netflow_10000.json"
OUTPUT_CSV: Path = SOURCE_DIR / "netflow.csv"

# TCP Flag 全名 → 單字元對照（沿用 preprocess._expand_tcp_flags 的縮寫）
TCP_FLAG_MAP: Dict[str, str] = {
    "SYN": "S",
    "ACK": "A",
    "FIN": "F",
    "RST": "R",
    "PSH": "P",
    "URG": "U",
    "ECE": "E",
    "CWR": "C",
    "NS":  "N",
}

# IANA protocol number → 名稱（僅補 transport 缺失時使用）
IANA_PROTO_MAP: Dict[int, str] = {
    1: "ICMP", 6: "TCP", 17: "UDP", 47: "GRE", 50: "ESP", 58: "ICMPV6",
}

# 目標欄位順序
OUTPUT_COLUMNS: List[str] = [
    "Timestamp", "Source IP", "Destination IP", "Source Port", "Destination Port",
    "Protocol", "TCP Flags", "Flow Duration", "Total Packets", "Total Bytes",
    "Avg Packet Size", "Flow Rate",
]


# ---------- 工具函式 ----------
def _parse_timestamp(ts: Optional[str]) -> Optional[datetime]:
    """解析 ISO8601（尾綴 Z）時間字串。"""
    if not ts:
        return None
    try:
        # Python 3.11+ 支援 "Z"，較舊版本以 +00:00 取代
        return datetime.fromisoformat(ts.replace("Z", "+00:00")).replace(tzinfo=None)
    except ValueError:
        return None


def _encode_flags(flags: Any) -> str:
    """將 ['PSH','ACK'] 之類的列表轉為 'PA'。"""
    if not isinstance(flags, list):
        return ""
    out = []
    for f in flags:
        code = TCP_FLAG_MAP.get(str(f).upper())
        if code and code not in out:
            out.append(code)
    return "".join(out)


def _resolve_protocol(network: Dict[str, Any]) -> str:
    """優先使用 network.transport；否則以 iana_number 對照。"""
    transport = network.get("transport")
    if isinstance(transport, str) and transport:
        return transport.upper()
    return IANA_PROTO_MAP.get(int(network.get("iana_number", 0) or 0), "")


def _first_positive(*values: Any) -> int:
    """回傳第一個 > 0 的整數；皆無則回傳 0。"""
    for v in values:
        try:
            iv = int(v)
        except (TypeError, ValueError):
            continue
        if iv > 0:
            return iv
    return 0


# ---------- 主要轉換 ----------
def transform_record(src: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """將單筆 `_source` 轉為輸出格式；欄位不足以構成 flow 則回傳 None。"""
    source = src.get("source") or {}
    dest = src.get("destination") or {}
    network = src.get("network") or {}
    event = src.get("event") or {}

    src_ip = source.get("ip")
    dst_ip = dest.get("ip")
    if not src_ip or not dst_ip:
        return None  # 沒有雙端 IP 的紀錄無法作為 flow

    ts = _parse_timestamp(src.get("@timestamp") or event.get("end") or event.get("start"))
    if ts is None:
        return None

    protocol = _resolve_protocol(network)
    tcp_flags = _encode_flags(network.get("flags")) if protocol == "TCP" else ""

    # event.duration 為奈秒 → 轉毫秒（最小 1 以避免除零）
    duration_ns = event.get("duration", 0) or 0
    try:
        duration_ms = max(1, int(round(int(duration_ns) / 1_000_000)))
    except (TypeError, ValueError):
        duration_ms = 1

    total_packets = _first_positive(network.get("packets"), source.get("packets"), 1)
    total_bytes = _first_positive(network.get("bytes"), source.get("bytes"), 0)

    avg_pkt_size = (total_bytes / total_packets) if total_packets else 0.0
    flow_rate = (total_bytes / (duration_ms / 1000.0)) if duration_ms else 0.0

    return {
        "Timestamp": ts,
        "Source IP": src_ip,
        "Destination IP": dst_ip,
        "Source Port": int(source.get("port") or 0),
        "Destination Port": int(dest.get("port") or 0),
        "Protocol": protocol,
        "TCP Flags": tcp_flags,
        "Flow Duration": duration_ms,
        "Total Packets": total_packets,
        "Total Bytes": total_bytes,
        "Avg Packet Size": avg_pkt_size,
        "Flow Rate": flow_rate,
    }


def load_hits(json_path: Path) -> List[Dict[str, Any]]:
    """讀取 ES 查詢結果 JSON，回傳 hits.hits 列表。"""
    logger.info(f"讀取來源檔：{json_path}")
    with json_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    hits = payload.get("hits", {}).get("hits", [])
    if not isinstance(hits, list):
        raise ValueError("JSON 內 hits.hits 結構不符預期")
    logger.info(f"共讀入 {len(hits):,} 筆 hits")
    return hits


def transform(hits: List[Dict[str, Any]]) -> pd.DataFrame:
    """批次轉換 hits → DataFrame。"""
    rows: List[Dict[str, Any]] = []
    skipped = 0
    for hit in hits:
        src = hit.get("_source") if isinstance(hit, dict) else None
        if not isinstance(src, dict):
            skipped += 1
            continue
        row = transform_record(src)
        if row is None:
            skipped += 1
            continue
        rows.append(row)

    df = pd.DataFrame(rows, columns=OUTPUT_COLUMNS)
    df.sort_values("Timestamp", inplace=True, kind="stable")
    df.reset_index(drop=True, inplace=True)
    logger.info(f"轉換完成：輸出 {len(df):,} 筆；略過 {skipped:,} 筆（欄位不足或格式錯誤）")
    return df


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    if not INPUT_JSON.exists():
        raise FileNotFoundError(f"找不到來源 JSON：{INPUT_JSON}")

    hits = load_hits(INPUT_JSON)
    df = transform(hits)

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")
    logger.info(f"輸出檔已寫入：{OUTPUT_CSV}（{len(df):,} 筆）")


if __name__ == "__main__":
    main()
