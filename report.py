# -*- coding: utf-8 -*-
"""
report.py
=========
產生單一自包含 HTML 報表、CSV 明細與 JSON 摘要。

- 圖表：matplotlib 產生後轉 base64 PNG 內嵌
- 樣板：Jinja2（templates/report.html.j2）
"""
from __future__ import annotations

import base64
import io
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from jinja2 import Environment, FileSystemLoader, select_autoescape
from sklearn.decomposition import PCA

from config import CLASS_SEVERITY, CONFIG, HTML_DIR, RESULT_DIR, RISK_WEIGHTS, RULES, TEMPLATE_DIR
from classifier import RECOMMENDATIONS

logger = logging.getLogger(__name__)


# 中文字型 fallback（避免中文顯示為方塊）
plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "Noto Sans TC",
                                   "SimHei", "PingFang TC", "Arial"]
plt.rcParams["axes.unicode_minus"] = False


# ---------- 圖表工具 ----------
def _fig_to_b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=110)
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _chart_timeline(df: pd.DataFrame) -> str:
    fig, ax = plt.subplots(figsize=(7, 3.2))
    if len(df):
        s = df.set_index("timestamp")["risk_score"]
        s.index = pd.to_datetime(s.index, errors="coerce")
        counts = s.resample("5min").count()
        ax.plot(counts.index, counts.values, marker="o", color="#C0392B", linewidth=1.5)
        ax.fill_between(counts.index, counts.values, alpha=0.2, color="#C0392B")
    ax.set_title("異常事件時間序列")
    ax.set_ylabel("異常數")
    ax.grid(alpha=.3)
    fig.autofmt_xdate()
    return _fig_to_b64(fig)


def _chart_class_pie(df: pd.DataFrame) -> str:
    fig, ax = plt.subplots(figsize=(6, 4))
    counts = df["classification"].value_counts()
    colors = ["#8E44AD", "#2C3E50", "#C0392B", "#D35400",
              "#16A085", "#2980B9", "#7F8C8D"][:len(counts)]
    ax.pie(counts.values, labels=counts.index, autopct="%1.1f%%",
           colors=colors, startangle=90)
    ax.set_title("攻擊分類分布")
    return _fig_to_b64(fig)


def _chart_score_hist(scores: np.ndarray, threshold: float) -> str:
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.hist(scores, bins=50, color="#2E86DE", edgecolor="white")
    ax.axvline(threshold, color="#C0392B", linestyle="--",
               label=f"P{CONFIG.alert_percentile:.0f} 閾值={threshold:.2f}")
    ax.set_title("Anomaly Score 分布")
    ax.set_xlabel("Anomaly Score (0~1)")
    ax.legend()
    ax.grid(alpha=.3)
    return _fig_to_b64(fig)


def _chart_top_ips(df: pd.DataFrame, n: int) -> str:
    fig, ax = plt.subplots(figsize=(7, 3.4))
    top = (df.groupby("src_ip")["risk_score"].max()
             .sort_values(ascending=False).head(n))
    ax.barh(top.index[::-1], top.values[::-1], color="#E67E22")
    ax.set_title(f"Top {n} 高風險來源 IP（依最高風險分數）")
    ax.set_xlabel("Risk Score")
    ax.grid(axis="x", alpha=.3)
    return _fig_to_b64(fig)


def _chart_port_heat(df: pd.DataFrame, n: int) -> str:
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ports = df["port_proto"].str.split("/").str[0]
    top = ports.value_counts().head(n)
    ax.bar(top.index.astype(str), top.values, color="#8E44AD")
    ax.set_title(f"Top {n} 目的埠異常次數")
    ax.set_xlabel("Destination Port")
    ax.set_ylabel("Count")
    ax.tick_params(axis="x", rotation=45)
    ax.grid(axis="y", alpha=.3)
    return _fig_to_b64(fig)


def _chart_pca(X: pd.DataFrame, is_anomaly: np.ndarray) -> str:
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    n_comp = min(2, X.shape[1])
    if n_comp < 2 or len(X) < 3:
        ax.text(0.5, 0.5, "資料不足以繪製 PCA", ha="center", va="center")
        ax.axis("off")
        return _fig_to_b64(fig)
    pca = PCA(n_components=2)
    proj = pca.fit_transform(X.values)
    mask = is_anomaly.astype(bool)
    ax.scatter(proj[~mask, 0], proj[~mask, 1], s=6, alpha=0.4,
               color="#3498DB", label="Normal")
    ax.scatter(proj[mask, 0], proj[mask, 1], s=14, alpha=0.9,
               color="#C0392B", label="Anomaly")
    ax.set_title("PCA 二維散布：正常 vs 異常")
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
    ax.legend()
    ax.grid(alpha=.3)
    return _fig_to_b64(fig)


def _chart_shap_importance(feature_shap: Dict[str, float]) -> str:
    fig, ax = plt.subplots(figsize=(7, 3.6))
    items = sorted(feature_shap.items(), key=lambda x: -x[1])[:15]
    if not items:
        ax.text(0.5, 0.5, "無 SHAP 資料", ha="center", va="center")
        ax.axis("off"); return _fig_to_b64(fig)
    names = [k for k, _ in items][::-1]
    values = [v for _, v in items][::-1]
    ax.barh(names, values, color="#16A085")
    ax.set_title("平均 SHAP 特徵重要性（Top 15）")
    ax.set_xlabel("平均 |SHAP|")
    ax.grid(axis="x", alpha=.3)
    return _fig_to_b64(fig)


# ---------- 主報表產生 ----------
def build_report(
    detail_df: pd.DataFrame,
    all_scores: pd.Series,
    threshold: float,
    X_scaled: pd.DataFrame,
    is_anomaly: np.ndarray,
    feature_shap: Dict[str, float],
    appendix: Dict[str, str],
    output_html: Path | None = None,
    output_csv: Path | None = None,
    output_json: Path | None = None,
) -> Dict[str, Path]:
    """
    產生單一 HTML 報表 + CSV + JSON。

    Args:
        detail_df: 異常明細（僅告警筆數）
        all_scores: 全體 anomaly_score（0~1）
        threshold: 對應 all_scores 的告警閾值（正規化後）
        X_scaled: 全體標準化特徵（供 PCA）
        is_anomaly: 全體告警旗標
        feature_shap: 平均 |SHAP| 值 dict
        appendix: 附錄字串
        output_html/csv/json: 檔案路徑（不提供則自動命名）

    Returns:
        {"html": ..., "csv": ..., "json": ...}
    """
    ts = datetime.now().strftime("%Y%m%d_%H%M")
    output_html = output_html or (HTML_DIR / f"anomaly_report_{ts}.html")
    output_csv = output_csv or (RESULT_DIR / f"anomaly_report_{ts}.csv")
    output_json = output_json or (RESULT_DIR / f"anomaly_summary_{ts}.json")

    # ---- KPI ----
    total = int(len(is_anomaly))
    n_anom = int(np.sum(is_anomaly))
    ratio = f"{(n_anom / total * 100):.2f}%" if total else "0.00%"
    level_counts = detail_df["risk_level"].value_counts().to_dict() if len(detail_df) else {}
    kpi = {
        "total_flows": f"{total:,}",
        "anomaly_count": f"{n_anom:,}",
        "anomaly_ratio": ratio,
        "critical": int(level_counts.get("Critical", 0)),
        "high":     int(level_counts.get("High", 0)),
        "medium":   int(level_counts.get("Medium", 0)),
        "low":      int(level_counts.get("Low", 0)),
        "distinct_src_ip": int(detail_df["src_ip"].nunique()) if len(detail_df) else 0,
    }

    # ---- Charts ----
    charts = []
    if len(detail_df):
        charts.append({"title": "異常事件時間序列", "image_b64": _chart_timeline(detail_df)})
        charts.append({"title": "攻擊分類分布",      "image_b64": _chart_class_pie(detail_df)})
    charts.append({"title": "Anomaly Score 分布",
                   "image_b64": _chart_score_hist(all_scores.values, threshold)})
    if len(detail_df):
        charts.append({"title": f"Top {CONFIG.top_n_ip} 高風險來源 IP",
                       "image_b64": _chart_top_ips(detail_df, CONFIG.top_n_ip)})
        charts.append({"title": f"Top {CONFIG.top_n_port} 目的埠異常次數",
                       "image_b64": _chart_port_heat(detail_df, CONFIG.top_n_port)})
    charts.append({"title": "PCA 二維散布（正常 vs 異常）",
                   "image_b64": _chart_pca(X_scaled, is_anomaly)})
    charts.append({"title": "平均 SHAP 特徵重要性",
                   "image_b64": _chart_shap_importance(feature_shap)})

    # ---- 建議處置 ----
    recommendations = []
    if len(detail_df):
        for cls, cnt in detail_df["classification"].value_counts().items():
            recommendations.append({
                "classification": cls,
                "count": int(cnt),
                "text": RECOMMENDATIONS.get(cls, RECOMMENDATIONS["Default"]),
            })
    else:
        recommendations.append({
            "classification": "UnknownAnomaly", "count": 0,
            "text": "本次分析未偵測到告警事件。",
        })

    # ---- Detail JSON（供前端 JS） ----
    detail_records: List[dict] = []
    for i, row in detail_df.reset_index(drop=True).iterrows():
        detail_records.append({
            "idx": i + 1,
            "timestamp": str(row.get("timestamp", "")),
            "src_ip": str(row.get("src_ip", "")),
            "dst_ip": str(row.get("dst_ip", "")),
            "port_proto": str(row.get("port_proto", "")),
            "classification": str(row.get("classification", "UnknownAnomaly")),
            "risk_score": float(row.get("risk_score", 0.0)),
            "risk_level": str(row.get("risk_level", "Low")),
            "risk_color": str(row.get("risk_color", "#7F8C8D")),
            "anomaly_score": float(row.get("anomaly_score", 0.0)),
            "consensus": str(row.get("consensus", "0/3")),
            "reason": str(row.get("reason", "")),
            "top_features": row.get("top_features", []),
            "raw": row.get("raw", {}),
        })

    classifications_all = sorted({r["classification"] for r in detail_records}) or list(CLASS_SEVERITY.keys())

    # ---- 樣板渲染 ----
    env = Environment(
        loader=FileSystemLoader(str(TEMPLATE_DIR)),
        autoescape=select_autoescape(["html", "xml"]),
    )
    tmpl = env.get_template("report.html.j2")

    if len(detail_df):
        rng_start = str(detail_df["timestamp"].min())
        rng_end = str(detail_df["timestamp"].max())
    else:
        rng_start = rng_end = "N/A"

    html = tmpl.render(
        generated_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        data_range_start=rng_start,
        data_range_end=rng_end,
        model_version=CONFIG.model_version,
        kpi=kpi,
        charts=charts,
        classifications=classifications_all,
        recommendations=recommendations,
        appendix=appendix,
        detail_json=json.dumps(detail_records, ensure_ascii=False, default=str),
    )

    output_html.parent.mkdir(parents=True, exist_ok=True)
    output_html.write_text(html, encoding="utf-8")
    logger.info(f"HTML 報表已輸出：{output_html}")

    # ---- CSV 匯出 ----
    csv_cols = ["timestamp", "src_ip", "dst_ip", "port_proto",
                "classification", "classification_confidence",
                "risk_score", "risk_level",
                "anomaly_score", "consensus", "reason"]
    csv_df = detail_df[[c for c in csv_cols if c in detail_df.columns]].copy()
    csv_df.to_csv(output_csv, index=False, encoding="utf-8-sig")
    logger.info(f"CSV 明細已輸出：{output_csv}")

    # ---- JSON 摘要 ----
    summary = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "model_version": CONFIG.model_version,
        "kpi": kpi,
        "classification_distribution": (detail_df["classification"].value_counts().to_dict()
                                        if len(detail_df) else {}),
        "top_source_ips": (detail_df.groupby("src_ip")["risk_score"].max()
                           .sort_values(ascending=False).head(10).to_dict()
                           if len(detail_df) else {}),
        "threshold_normalized": float(threshold),
    }
    output_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str),
                           encoding="utf-8")
    logger.info(f"JSON 摘要已輸出：{output_json}")

    return {"html": output_html, "csv": output_csv, "json": output_json}


def build_appendix(clean_stats: dict, bundle, feature_names: List[str]) -> Dict[str, str]:
    """建構附錄文字資訊。"""
    return {
        "clean_stats": json.dumps(clean_stats, ensure_ascii=False, indent=2),
        "model_params": json.dumps({
            "version": bundle.version,
            "trained_at": bundle.trained_at,
            "iforest_n_estimators": bundle.iforest.n_estimators,
            "iforest_max_samples": str(bundle.iforest.max_samples),
            "iforest_contamination": str(bundle.iforest.contamination),
            "alert_percentile": CONFIG.alert_percentile,
            "threshold_raw": bundle.threshold,
        }, ensure_ascii=False, indent=2),
        "feature_count": len(feature_names),
        "features": "\n".join(feature_names),
        "rules": json.dumps(RULES, ensure_ascii=False, indent=2),
        "risk_weights": json.dumps(RISK_WEIGHTS, ensure_ascii=False, indent=2),
    }
