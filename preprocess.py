# -*- coding: utf-8 -*-
"""
preprocess.py
=============
資料清洗、時間視窗聚合、特徵工程模組。

流程：
    clean_data()          → 去重、處理缺失值、型別轉換、異常值過濾
    aggregate_sessions()  → 以 Source IP + 時間視窗聚合成 session-level 特徵
    feature_engineering() → 衍生特徵、Port 分類、Protocol / TCP Flag 展開、log1p、標準化
"""
from __future__ import annotations

import logging
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from config import CONFIG

logger = logging.getLogger(__name__)


# ---------- 1. 清洗 ----------
def clean_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """
    清洗 NetFlow 原始資料。

    Args:
        df: 原始 DataFrame

    Returns:
        cleaned_df, stats（各項移除原因與筆數）
    """
    stats: Dict[str, int] = {"initial": len(df)}
    logger.info(f"清洗前：{len(df):,} 筆")

    # 去重
    before = len(df)
    df = df.drop_duplicates()
    stats["dropped_duplicated"] = before - len(df)

    # 型別轉換（數值欄位）
    numeric_cols = ["Flow Duration", "Total Packets", "Total Bytes",
                    "Avg Packet Size", "Source Port", "Destination Port", "Flow Rate"]
    for c in numeric_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # Timestamp 轉為 datetime
    if "Timestamp" in df.columns:
        df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")

    # 處理缺失值
    before = len(df)
    df = df.dropna(subset=[c for c in numeric_cols if c in df.columns])
    stats["dropped_missing"] = before - len(df)

    # 異常值：負值 / Duration = 0 且 Bytes = 0（無意義紀錄）
    before = len(df)
    mask_neg = (df["Flow Duration"] < 0) | (df["Total Bytes"] < 0) | (df["Total Packets"] < 0)
    mask_zero = (df["Flow Duration"] == 0) & (df["Total Bytes"] == 0) & (df["Total Packets"] == 0)
    df = df[~(mask_neg | mask_zero)].copy()
    stats["dropped_invalid_values"] = before - len(df)

    # Port 範圍檢查
    if "Source Port" in df.columns:
        df = df[(df["Source Port"].between(0, 65535)) & (df["Destination Port"].between(0, 65535))]

    stats["final"] = len(df)
    logger.info(f"清洗後：{len(df):,} 筆；移除統計：{stats}")
    return df.reset_index(drop=True), stats


# ---------- 2. 時間視窗聚合 ----------
def _syn_ratio(flags: pd.Series) -> float:
    """計算 TCP Flags 字串中含 'S' 的比例。"""
    if len(flags) == 0:
        return 0.0
    return flags.astype(str).str.contains("S").mean()


def _rst_ratio(flags: pd.Series) -> float:
    if len(flags) == 0:
        return 0.0
    return flags.astype(str).str.contains("R").mean()


def aggregate_sessions(df: pd.DataFrame, window_minutes: int | None = None) -> pd.DataFrame:
    """
    以 Source IP + 時間視窗聚合為 session-level 特徵。

    Args:
        df: 已清洗的 DataFrame
        window_minutes: 視窗大小（分鐘），預設讀 CONFIG

    Returns:
        聚合後的 DataFrame（每列 = 一個 IP × 時間視窗）
    """
    window_minutes = window_minutes or CONFIG.window_minutes
    if "Timestamp" not in df.columns:
        raise ValueError("aggregate_sessions 需要 Timestamp 欄位")

    df = df.sort_values("Timestamp").copy()
    df["window"] = df["Timestamp"].dt.floor(f"{window_minutes}min")

    logger.info(f"以 {window_minutes} 分鐘視窗聚合，共 {df['window'].nunique()} 個視窗")

    grouped = df.groupby(["Source IP", "window"], as_index=False)
    agg = grouped.agg(
        flow_count=("Total Bytes", "size"),
        total_bytes=("Total Bytes", "sum"),
        total_packets=("Total Packets", "sum"),
        distinct_dst_ip=("Destination IP", "nunique"),
        distinct_dst_port=("Destination Port", "nunique"),
        avg_duration=("Flow Duration", "mean"),
        std_duration=("Flow Duration", "std"),
        avg_bytes=("Total Bytes", "mean"),
        std_bytes=("Total Bytes", "std"),
        avg_packet_size=("Avg Packet Size", "mean"),
        max_flow_rate=("Flow Rate", "max"),
        avg_flow_rate=("Flow Rate", "mean"),
        syn_ratio=("TCP Flags", _syn_ratio),
        rst_ratio=("TCP Flags", _rst_ratio),
        primary_dst_port=("Destination Port",
                          lambda s: int(s.mode().iloc[0]) if not s.mode().empty else -1),
        primary_protocol=("Protocol",
                          lambda s: s.mode().iloc[0] if not s.mode().empty else "UNKNOWN"),
        sample_dst_ip=("Destination IP", lambda s: s.iloc[0]),
    )
    agg["std_duration"] = agg["std_duration"].fillna(0.0)
    agg["std_bytes"] = agg["std_bytes"].fillna(0.0)
    # bytes 變異係數（判定 C2 beaconing 用）
    agg["bytes_cv"] = np.where(agg["avg_bytes"] > 0, agg["std_bytes"] / agg["avg_bytes"], 0.0)

    # 對應報表欄位命名
    agg = agg.rename(columns={"window": "Timestamp",
                              "Source IP": "Source IP",
                              "sample_dst_ip": "Destination IP",
                              "primary_dst_port": "Destination Port",
                              "primary_protocol": "Protocol"})

    logger.info(f"聚合後：{len(agg):,} 筆 session 紀錄")
    return agg


# ---------- 3. 特徵工程 ----------
def _port_category(port: int) -> str:
    if 0 <= port <= 1023:
        return "well_known"
    if 1024 <= port <= 49151:
        return "registered"
    return "dynamic"


def _expand_tcp_flags(series: pd.Series) -> pd.DataFrame:
    """將 TCP Flags 字串展開為個別旗標的二元欄位。"""
    flags = ["S", "A", "F", "R", "P", "U"]
    names = ["flag_SYN", "flag_ACK", "flag_FIN", "flag_RST", "flag_PSH", "flag_URG"]
    out = pd.DataFrame(index=series.index)
    s = series.astype(str)
    for f, n in zip(flags, names):
        out[n] = s.str.contains(f).astype(int)
    return out


def feature_engineering(
    df: pd.DataFrame,
    aggregated: bool,
    scaler: StandardScaler | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, StandardScaler, List[str]]:
    """
    特徵工程：衍生特徵、One-Hot、log1p、標準化。

    Args:
        df: 清洗（或聚合）後的 DataFrame
        aggregated: 是否為聚合後資料
        scaler: 若已訓練，可傳入以套用；否則新建

    Returns:
        X_scaled: 給模型用的標準化特徵矩陣 (DataFrame)
        meta_df:  保留給報表用的原始欄位（IP、Timestamp 等 + 部分數值特徵）
        scaler:   StandardScaler 實例（可存檔）
        feature_names: 最終進入模型的特徵欄位名稱
    """
    df = df.copy()

    # 追蹤欄位（不進模型）
    meta_cols = [c for c in ["Source IP", "Destination IP", "Timestamp",
                             "Destination Port", "Protocol"] if c in df.columns]
    meta_df = df[meta_cols].copy()

    if aggregated:
        # ---- 聚合後特徵 ----
        df["bytes_per_flow"] = df["total_bytes"] / df["flow_count"].replace(0, np.nan)
        df["packets_per_flow"] = df["total_packets"] / df["flow_count"].replace(0, np.nan)
        df["port_ip_ratio"] = df["distinct_dst_port"] / df["distinct_dst_ip"].replace(0, np.nan)
        df = df.fillna(0)

        # Port 分類 One-Hot（以主要 port）
        df["port_category"] = df["Destination Port"].apply(_port_category)
        df = pd.concat([df, pd.get_dummies(df["port_category"], prefix="port")], axis=1)

        # Protocol One-Hot
        df = pd.concat([df, pd.get_dummies(df["Protocol"], prefix="proto")], axis=1)

        # log 變換
        for c in ["total_bytes", "total_packets", "avg_duration", "max_flow_rate",
                  "avg_flow_rate", "bytes_per_flow", "flow_count"]:
            if c in df.columns:
                df[c + "_log"] = np.log1p(df[c].clip(lower=0))

        drop = meta_cols + ["port_category", "Protocol",
                            "Destination Port", "Source IP", "Destination IP", "Timestamp"]
        feature_cols = [c for c in df.columns if c not in drop]

    else:
        # ---- 單筆 flow 特徵 ----
        df["bytes_per_packet"] = df["Total Bytes"] / df["Total Packets"].replace(0, np.nan)
        df["packets_per_sec"] = df["Total Packets"] / (df["Flow Duration"].replace(0, np.nan) / 1000.0)
        df["bytes_per_sec"] = df["Total Bytes"] / (df["Flow Duration"].replace(0, np.nan) / 1000.0)
        df = df.fillna(0)

        df["dst_port_category"] = df["Destination Port"].apply(_port_category)
        df = pd.concat([df, pd.get_dummies(df["dst_port_category"], prefix="dstport")], axis=1)
        df = pd.concat([df, pd.get_dummies(df["Protocol"], prefix="proto")], axis=1)

        # TCP Flags 展開
        if "TCP Flags" in df.columns:
            flag_df = _expand_tcp_flags(df["TCP Flags"])
            df = pd.concat([df, flag_df], axis=1)

        # log 變換
        for c in CONFIG.log_transform_cols:
            if c in df.columns:
                df[c + "_log"] = np.log1p(df[c].clip(lower=0))

        drop = (meta_cols + CONFIG.drop_cols_for_model +
                ["TCP Flags", "dst_port_category", "Protocol",
                 "Source Port", "Destination Port"])
        feature_cols = [c for c in df.columns if c not in drop]

    # 僅保留數值型
    feature_cols = [c for c in feature_cols
                    if pd.api.types.is_numeric_dtype(df[c]) or df[c].dtype == bool]
    X = df[feature_cols].astype(float).replace([np.inf, -np.inf], 0.0).fillna(0.0)

    if scaler is None:
        scaler = StandardScaler()
        X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=feature_cols, index=X.index)
    else:
        X_scaled = pd.DataFrame(scaler.transform(X), columns=feature_cols, index=X.index)

    # meta_df 也附上重要原始數值特徵（給分類與報表用）
    keep_for_meta = [c for c in df.columns if c not in feature_cols and c not in meta_cols]
    meta_df = pd.concat([meta_df, df[[c for c in df.columns
                                      if c not in meta_df.columns]].copy()], axis=1)

    logger.info(f"特徵工程完成：{len(feature_cols)} 維特徵，共 {len(X_scaled):,} 筆")
    return X_scaled, meta_df, scaler, feature_cols
