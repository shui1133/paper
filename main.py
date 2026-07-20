# -*- coding: utf-8 -*-
"""
main.py
=======
NetFlow 異常流量偵測系統進入點。

執行流程：
    1. 載入資料
    2. 清洗
    3. 時間視窗聚合（可選）
    4. 特徵工程
    5. 訓練 IsolationForest + LOF + OneClassSVM
    6. 推論（三模型共識）
    7. SHAP 解釋
    8. 規則式攻擊分類 + 風險評分
    9. 產出 HTML / CSV / JSON 報表

CLI:
    python main.py                         # 分析 Source/netflow.csv
    python main.py --input path/to/x.csv   # 指定其他檔案
    python main.py --sample                # 產生模擬資料後直接分析
"""
from __future__ import annotations

import argparse
import logging
import shutil
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from config import CONFIG, HTML_DIR, LOG_DIR, RESULT_DIR
from data_loader import get_loader
from preprocess import aggregate_sessions, clean_data, feature_engineering
from model import predict_anomalies, save_bundle, train_models
from explainer import build_explainer, explain_with_original_values
from classifier import compute_risk
from report import build_appendix, build_report


# ---------- Logging ----------
def setup_logging() -> logging.Logger:
    log_file = LOG_DIR / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    fmt = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
    logging.basicConfig(
        level=logging.INFO,
        format=fmt,
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_file, encoding="utf-8"),
        ],
    )
    return logging.getLogger("main")


class Stage:
    """簡易階段計時 context manager。"""
    def __init__(self, name: str, logger: logging.Logger):
        self.name = name; self.logger = logger
    def __enter__(self):
        self.t0 = time.perf_counter()
        self.logger.info(f"=== [{self.name}] 開始 ===")
        return self
    def __exit__(self, *args):
        dt = time.perf_counter() - self.t0
        self.logger.info(f"=== [{self.name}] 完成，耗時 {dt:.2f} 秒 ===")


def run_pipeline(input_path: str, use_sample: bool = False) -> None:
    logger = setup_logging()
    logger.info(f"CONFIG: window={CONFIG.window_minutes}min, aggregation={CONFIG.use_aggregation}, "
                f"contamination={CONFIG.iforest_contamination}, alert_percentile={CONFIG.alert_percentile}")

    # 清除 result 目錄內容（保留目錄結構）
    logger.info("清除舊結果檔案...")
    for item in RESULT_DIR.glob("*"):
        if item.name not in (".gitkeep", "logs", "models"):
            try:
                if item.is_dir():
                    shutil.rmtree(item)
                else:
                    item.unlink()
            except (OSError, PermissionError) as e:
                logger.warning(f"無法刪除 {item}：{e}")
    
    # 清除舊的 CSV 和 JSON 報表檔案（但保留 models）
    for pattern in ("*.csv", "*.json"):
        for f in RESULT_DIR.glob(pattern):
            try:
                f.unlink()
            except (OSError, PermissionError):
                pass
    
    # 重新確保必要目錄存在
    from config import MODEL_DIR, LOG_DIR
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    try:
        # 0. 產生模擬資料（可選）
        if use_sample:
            from sample_data import generate_sample
            with Stage("產生模擬資料", logger):
                sample_path = generate_sample()
                input_path = str(sample_path.parent)

        # 1. 載入
        with Stage("資料載入", logger):
            loader = get_loader(input_path, "csv")
            raw_df = loader.load()

        # 2. 清洗
        with Stage("資料清洗", logger):
            clean_df, clean_stats = clean_data(raw_df)

        if len(clean_df) == 0:
            logger.error("清洗後無資料可分析，程式結束")
            return

        # 3. 聚合
        if CONFIG.use_aggregation:
            with Stage("時間視窗聚合", logger):
                work_df = aggregate_sessions(clean_df)
        else:
            work_df = clean_df

        # 4. 特徵工程
        with Stage("特徵工程", logger):
            X_scaled, meta_df, scaler, feature_names = feature_engineering(
                work_df, aggregated=CONFIG.use_aggregation,
            )

        # 5. 訓練
        with Stage("模型訓練", logger):
            bundle = train_models(X_scaled, scaler, feature_names)
            save_bundle(bundle)

        # 6. 推論
        with Stage("模型推論", logger):
            scores_df = predict_anomalies(bundle, X_scaled)

        # 更新 IsolationForest 的正規化閾值（配合 anomaly_score 0~1）
        raw_thr = bundle.threshold
        norm_thr = float(scores_df.loc[
            (scores_df["anomaly_score_raw"] - raw_thr).abs().idxmin(),
            "anomaly_score",
        ])

        # 7. SHAP
        with Stage("SHAP 解釋", logger):
            # 為加速，SHAP 只針對候選異常筆
            anomaly_mask = scores_df["is_anomaly"] == 1
            X_anom = X_scaled[anomaly_mask]
            meta_anom = meta_df.loc[anomaly_mask].copy()
            scores_anom = scores_df.loc[anomaly_mask].copy()

            if len(X_anom) == 0:
                logger.warning("沒有偵測到任何異常，仍會產出空報表")
                top_features, reasons = [], []
                feature_shap_mean = {}
            else:
                # 背景取樣（加速 SHAP）
                bg = X_scaled.sample(n=min(500, len(X_scaled)),
                                     random_state=CONFIG.iforest_random_state)
                explainer = build_explainer(bundle.iforest, bg)

                # 限制單次 SHAP 計算量
                if len(X_anom) > 2000:
                    logger.info(f"異常數 {len(X_anom)} 過多，SHAP 取樣前 2000 筆")
                    idx = X_anom.index[:2000]
                    top_features, reasons = explain_with_original_values(
                        explainer, X_scaled.loc[idx], meta_df.loc[idx],
                        feature_names, top_k=3,
                    )
                    # 其餘以近似方式標註
                    extra_top, extra_reason = explain_with_original_values(
                        None, X_scaled.loc[X_anom.index[2000:]],
                        meta_df.loc[X_anom.index[2000:]],
                        feature_names, top_k=3,
                    )
                    top_features += extra_top
                    reasons += extra_reason
                else:
                    top_features, reasons = explain_with_original_values(
                        explainer, X_anom, meta_anom, feature_names, top_k=3,
                    )

                # 計算平均 |SHAP| 供圖表用
                acc: dict = {}
                cnt: dict = {}
                for entry in top_features:
                    for it in entry:
                        acc[it["feature"]] = acc.get(it["feature"], 0.0) + abs(it["shap"])
                        cnt[it["feature"]] = cnt.get(it["feature"], 0) + 1
                feature_shap_mean = {k: acc[k] / cnt[k] for k in acc}

        # 8. 分類 + 風險評分
        with Stage("攻擊分類與風險評分", logger):
            if len(X_anom) > 0:
                risk_df = compute_risk(meta_anom, scores_anom)
            else:
                risk_df = pd.DataFrame(columns=["classification", "classification_confidence",
                                                "risk_score", "risk_level", "risk_color",
                                                "recommendation"])

        # 9. 組明細
        with Stage("彙整明細", logger):
            if len(X_anom) > 0:
                detail = pd.DataFrame({
                    "timestamp": meta_anom["Timestamp"].astype(str).values,
                    "src_ip": meta_anom["Source IP"].astype(str).values,
                    "dst_ip": meta_anom["Destination IP"].astype(str).values,
                    "port_proto": (meta_anom["Destination Port"].astype(str) + "/" +
                                   meta_anom["Protocol"].astype(str)).values,
                    "anomaly_score": scores_anom["anomaly_score"].values,
                    "consensus": scores_anom["consensus_label"].values,
                    "reason": reasons,
                    "top_features": top_features,
                })
                detail = pd.concat([detail.reset_index(drop=True),
                                    risk_df.reset_index(drop=True)], axis=1)
                # 保留完整原始特徵（供展開列查看）
                raw_dicts = meta_anom.reset_index(drop=True).to_dict(orient="records")
                detail["raw"] = [
                    {k: (v.isoformat() if hasattr(v, "isoformat") else v)
                     for k, v in d.items() if pd.notna(v) if not isinstance(v, float) or not np.isinf(v)}
                    for d in raw_dicts
                ]
                # 依風險分數排序
                detail = detail.sort_values("risk_score", ascending=False).reset_index(drop=True)
            else:
                detail = pd.DataFrame(columns=[
                    "timestamp", "src_ip", "dst_ip", "port_proto",
                    "anomaly_score", "consensus", "reason", "top_features",
                    "classification", "classification_confidence",
                    "risk_score", "risk_level", "risk_color", "recommendation", "raw",
                ])

        # 10. 輸出報表
        with Stage("產出報表", logger):
            appendix = build_appendix(clean_stats, bundle, feature_names)
            paths = build_report(
                detail_df=detail,
                all_scores=scores_df["anomaly_score"],
                threshold=norm_thr,
                X_scaled=X_scaled,
                is_anomaly=scores_df["is_anomaly"].values,
                feature_shap=feature_shap_mean,
                appendix=appendix,
            )
            logger.info(f"輸出檔案：{paths}")

        logger.info("=== 分析流程全部完成 ===")

    except Exception as e:
        logging.getLogger("main").exception(f"執行失敗：{e}")
        raise


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="NetFlow 異常流量偵測與分析系統")
    p.add_argument("--input", "-i", default=str(CONFIG.input_path),
                   help="輸入 NetFlow CSV 檔案（預設：./Source/netflow.csv）")
    p.add_argument("--output", "-o", default=str(RESULT_DIR),
                   help="輸出目錄（HTML 於 ./html，其餘於此路徑；預設：./result）")
    p.add_argument("--sample", action="store_true",
                   help="產生模擬資料並執行分析（用於測試）")
    p.add_argument("--flow-level", action="store_true",
                   help="以單筆 flow 為分析單位（跳過時間視窗聚合）")
    p.add_argument("--window", type=int, default=None,
                   help="聚合視窗大小（分鐘），覆寫 CONFIG")
    p.add_argument("--contamination", type=str, default=None,
                   help="IsolationForest contamination（'auto' 或 0~0.5 的小數）")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # CLI 覆寫 CONFIG
    if args.flow_level:
        CONFIG.use_aggregation = False
    if args.window is not None:
        CONFIG.window_minutes = args.window
    if args.contamination is not None:
        try:
            CONFIG.iforest_contamination = float(args.contamination)
        except ValueError:
            CONFIG.iforest_contamination = args.contamination

    run_pipeline(args.input, use_sample=args.sample)


if __name__ == "__main__":
    main()
