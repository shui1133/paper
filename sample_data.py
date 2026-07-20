# -*- coding: utf-8 -*-
"""
sample_data.py
==============
產生模擬 NetFlow 資料（正常流量 + 注入四類異常），使系統可直接執行測試。

注入異常類型：
- Port Scanning
- DDoS / Flooding
- C2 Beaconing
- Data Exfiltration
"""
from __future__ import annotations

import logging
import random
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from config import SOURCE_DIR

logger = logging.getLogger(__name__)


def _rand_ip(prefix: str = "10.0") -> str:
    return f"{prefix}.{random.randint(0, 255)}.{random.randint(1, 254)}"


def _rand_pub_ip() -> str:
    return f"{random.randint(11, 200)}.{random.randint(0, 255)}.{random.randint(0, 255)}.{random.randint(1, 254)}"


def generate_normal(n: int, start: datetime) -> pd.DataFrame:
    """產生 n 筆常見的正常流量。"""
    rows = []
    for _ in range(n):
        proto = random.choices(["TCP", "UDP", "ICMP"], weights=[7, 2.5, 0.5])[0]
        dst_port = random.choices(
            [80, 443, 53, 22, 3389, random.randint(1024, 65535)],
            weights=[3, 4, 2, 0.5, 0.3, 1])[0]
        duration = max(1, int(np.random.exponential(3000)))       # ms
        packets = max(1, int(np.random.gamma(2, 20)))
        bytes_ = max(64, int(packets * np.random.uniform(60, 900)))
        rows.append({
            "Timestamp": start + timedelta(seconds=random.uniform(0, 3600)),
            "Source IP": _rand_ip("10.10"),
            "Destination IP": _rand_pub_ip(),
            "Source Port": random.randint(49152, 65535),
            "Destination Port": dst_port,
            "Protocol": proto,
            "TCP Flags": random.choice(["SA", "AP", "FA", "PA", ""]) if proto == "TCP" else "",
            "Flow Duration": duration,
            "Total Packets": packets,
            "Total Bytes": bytes_,
            "Avg Packet Size": bytes_ / packets,
            "Flow Rate": bytes_ / max(duration / 1000, 0.01),
        })
    return pd.DataFrame(rows)


def inject_port_scan(start: datetime) -> pd.DataFrame:
    """單一來源掃描 500 個 port。"""
    src = "10.10.99.7"
    dst = "10.10.20.15"
    base = start + timedelta(minutes=random.randint(0, 50))
    rows = []
    for port in random.sample(range(1, 65535), 500):
        rows.append({
            "Timestamp": base + timedelta(milliseconds=random.randint(1, 30000)),
            "Source IP": src, "Destination IP": dst,
            "Source Port": random.randint(49152, 65535),
            "Destination Port": port,
            "Protocol": "TCP",
            "TCP Flags": "S",
            "Flow Duration": random.randint(1, 20),
            "Total Packets": 1, "Total Bytes": 64,
            "Avg Packet Size": 64, "Flow Rate": 6400.0,
        })
    return pd.DataFrame(rows)


def inject_ddos(start: datetime) -> pd.DataFrame:
    """DDoS SYN flood：多來源打同一目的。"""
    dst = "10.10.30.88"
    base = start + timedelta(minutes=random.randint(5, 40))
    rows = []
    for _ in range(3000):
        rows.append({
            "Timestamp": base + timedelta(milliseconds=random.randint(1, 60000)),
            "Source IP": _rand_ip("172.16"),
            "Destination IP": dst,
            "Source Port": random.randint(1024, 65535),
            "Destination Port": 80,
            "Protocol": "TCP", "TCP Flags": "S",
            "Flow Duration": random.randint(1, 30),
            "Total Packets": random.randint(200, 800),
            "Total Bytes": random.randint(200_000, 900_000),
            "Avg Packet Size": 1200,
            "Flow Rate": random.uniform(2_000_000, 8_000_000),
        })
    return pd.DataFrame(rows)


def inject_c2_beaconing(start: datetime) -> pd.DataFrame:
    """C2 Beaconing：規律週期性小流量。"""
    src = "10.10.55.101"
    dst = "203.0.113.66"
    base = start + timedelta(minutes=random.randint(0, 30))
    rows = []
    for i in range(60):  # 每 60 秒一次，共 60 次
        ts = base + timedelta(seconds=60 * i + random.uniform(-1, 1))
        rows.append({
            "Timestamp": ts,
            "Source IP": src, "Destination IP": dst,
            "Source Port": random.randint(49152, 65535),
            "Destination Port": 443,
            "Protocol": "TCP", "TCP Flags": "AP",
            "Flow Duration": 500 + random.randint(-20, 20),
            "Total Packets": 4,
            "Total Bytes": 512 + random.randint(-10, 10),
            "Avg Packet Size": 128, "Flow Rate": 1024.0,
        })
    return pd.DataFrame(rows)


def inject_data_exfil(start: datetime) -> pd.DataFrame:
    """大量外送資料。"""
    src = "10.10.77.200"
    dst = "198.51.100.44"
    base = start + timedelta(minutes=random.randint(10, 45))
    rows = []
    for i in range(20):
        rows.append({
            "Timestamp": base + timedelta(seconds=i * 30),
            "Source IP": src, "Destination IP": dst,
            "Source Port": random.randint(49152, 65535),
            "Destination Port": 443,
            "Protocol": "TCP", "TCP Flags": "AP",
            "Flow Duration": random.randint(20000, 60000),
            "Total Packets": random.randint(3000, 8000),
            "Total Bytes": random.randint(5_000_000, 15_000_000),
            "Avg Packet Size": 1400,
            "Flow Rate": random.uniform(200_000, 800_000),
        })
    return pd.DataFrame(rows)


def generate_sample(n_normal: int = 5000, seed: int = 42,
                    out_path: Path | None = None) -> Path:
    """
    產生完整模擬資料集並存為 CSV。

    Returns:
        產生的 CSV 路徑
    """
    random.seed(seed)
    np.random.seed(seed)

    start = datetime.now().replace(microsecond=0) - timedelta(hours=1)
    parts = [
        generate_normal(n_normal, start),
        inject_port_scan(start),
        inject_ddos(start),
        inject_c2_beaconing(start),
        inject_data_exfil(start),
    ]
    df = pd.concat(parts, ignore_index=True)
    df = df.sort_values("Timestamp").reset_index(drop=True)

    out_path = out_path or (SOURCE_DIR / "sample_netflow.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False, encoding="utf-8")
    logger.info(f"已產生模擬資料 {len(df):,} 筆：{out_path}")
    return out_path


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = generate_sample()
    print(f"OK -> {p}")
