# -*- coding: utf-8 -*-
"""
02Dashboard.py
==============
彙整 `result/` 目錄下所有 `anomaly_report_*.csv`（由 main.py 產出）之異常事件，
生成一個獨立、互動式的 Dashboard：`index.html`。

功能：
- 統整所有歷次分析結果為單一資料集
- 支援使用者以時間區間（起訖時間）過濾分析
- 支援攻擊分類、風險等級、來源 IP 快速過濾
- 動態重算 KPI、時間序列、分類分佈、Top N 來源/埠、明細表
- 完全自包含：資料以 JSON 內嵌，圖表使用 Chart.js（CDN）
"""
from __future__ import annotations

import json
import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import pandas as pd

from config import BASE_DIR, RESULT_DIR

logger = logging.getLogger(__name__)


# ---------- 路徑 ----------
OUTPUT_HTML: Path = BASE_DIR / "index.html"
CSV_PATTERN: str = "anomaly_report_*.csv"
JSON_PATTERN: str = "anomaly_summary_*.json"
RUN_ID_RE = re.compile(r"anomaly_(?:report|summary)_(\d{8}_\d{4})\.(?:csv|json)$")


# ---------- 資料彙整 ----------
def _extract_run_id(path: Path) -> str:
    m = RUN_ID_RE.search(path.name)
    return m.group(1) if m else path.stem


def _run_id_to_iso(run_id: str) -> str:
    """20260720_1521 → 2026-07-20 15:21"""
    try:
        return datetime.strptime(run_id, "%Y%m%d_%H%M").strftime("%Y-%m-%d %H:%M")
    except ValueError:
        return run_id


def load_all_reports(result_dir: Path) -> pd.DataFrame:
    """讀取全部 anomaly_report_*.csv 並合併，加上 run_id 欄位。"""
    files = sorted(result_dir.glob(CSV_PATTERN))
    if not files:
        raise FileNotFoundError(
            f"找不到任何 {CSV_PATTERN}，請先執行 main.py 產生分析結果"
        )
    dfs: List[pd.DataFrame] = []
    for f in files:
        try:
            df = pd.read_csv(f, encoding="utf-8-sig")
        except UnicodeDecodeError:
            df = pd.read_csv(f, encoding="utf-8")
        if df.empty:
            continue
        df["run_id"] = _extract_run_id(f)
        dfs.append(df)
        logger.info(f"讀取 {f.name}：{len(df)} 筆")
    if not dfs:
        raise ValueError("所有報表 CSV 皆為空")
    combined = pd.concat(dfs, ignore_index=True)
    combined["timestamp"] = pd.to_datetime(combined["timestamp"], errors="coerce")
    combined = combined.dropna(subset=["timestamp"])
    combined = combined.sort_values("timestamp").reset_index(drop=True)
    return combined


def load_all_summaries(result_dir: Path) -> List[Dict]:
    """讀取全部 anomaly_summary_*.json，用於顯示歷次執行紀錄。"""
    files = sorted(result_dir.glob(JSON_PATTERN))
    summaries: List[Dict] = []
    for f in files:
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        data["run_id"] = _extract_run_id(f)
        data["run_id_display"] = _run_id_to_iso(data["run_id"])
        summaries.append(data)
    return summaries


def build_records(df: pd.DataFrame) -> List[Dict]:
    """轉換 DataFrame 為前端 JS 使用的 record list。"""
    records = []
    for _, row in df.iterrows():
        records.append({
            "run_id": str(row.get("run_id", "")),
            "timestamp": row["timestamp"].isoformat(),
            "src_ip": str(row.get("src_ip", "")),
            "dst_ip": str(row.get("dst_ip", "")),
            "port_proto": str(row.get("port_proto", "")),
            "classification": str(row.get("classification", "UnknownAnomaly")),
            "classification_confidence": float(row.get("classification_confidence", 0) or 0),
            "risk_score": float(row.get("risk_score", 0) or 0),
            "risk_level": str(row.get("risk_level", "Low")),
            "anomaly_score": float(row.get("anomaly_score", 0) or 0),
            "consensus": str(row.get("consensus", "")),
            "reason": str(row.get("reason", "")),
        })
    return records


# ---------- HTML 樣板 ----------
HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>NetFlow 異常偵測 Dashboard</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
<style>
  :root {
    --bg: #0f172a; --panel: #1e293b; --panel-2: #273449;
    --text: #e2e8f0; --muted: #94a3b8; --accent: #38bdf8;
    --critical: #ef4444; --high: #f97316; --medium: #eab308; --low: #22c55e;
    --border: #334155;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: -apple-system, "Segoe UI", "Microsoft JhengHei",
      "PingFang TC", "Noto Sans TC", Arial, sans-serif;
    background: var(--bg); color: var(--text); line-height: 1.5;
  }
  header {
    padding: 20px 28px; background: linear-gradient(135deg,#1e40af,#0f172a);
    border-bottom: 1px solid var(--border);
  }
  header h1 { margin: 0 0 4px; font-size: 22px; letter-spacing: 1px; }
  header .meta { color: var(--muted); font-size: 13px; }
  main { padding: 20px 28px 40px; max-width: 1600px; margin: 0 auto; }

  .filters {
    background: var(--panel); padding: 16px 20px; border-radius: 10px;
    border: 1px solid var(--border); margin-bottom: 20px;
    display: grid; gap: 12px;
    grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
    align-items: end;
  }
  .filters label { font-size: 12px; color: var(--muted); display:block; margin-bottom:4px; }
  .filters input, .filters select {
    width: 100%; padding: 7px 9px; background: var(--panel-2);
    color: var(--text); border: 1px solid var(--border); border-radius: 6px;
    font-size: 13px;
  }
  .filters .quick { display: flex; gap: 6px; flex-wrap: wrap; }
  .filters button {
    padding: 6px 12px; border: 1px solid var(--border); background: var(--panel-2);
    color: var(--text); border-radius: 6px; cursor: pointer; font-size: 12px;
  }
  .filters button:hover { background: #334155; }
  .filters button.reset { background: #dc2626; border-color: #dc2626; }
  .filters button.reset:hover { background: #b91c1c; }

  .kpis { display: grid; gap: 14px;
    grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
    margin-bottom: 20px;
  }
  .kpi {
    background: var(--panel); padding: 14px 16px; border-radius: 10px;
    border: 1px solid var(--border);
  }
  .kpi .label { color: var(--muted); font-size: 12px; text-transform: uppercase; letter-spacing: .5px; }
  .kpi .value { font-size: 28px; font-weight: 700; margin-top: 4px; }
  .kpi.critical .value { color: var(--critical); }
  .kpi.high .value { color: var(--high); }
  .kpi.medium .value { color: var(--medium); }
  .kpi.low .value { color: var(--low); }
  .kpi.accent .value { color: var(--accent); }

  .grid { display: grid; gap: 16px; margin-bottom: 20px; }
  .grid-2 { grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); }
  .grid-3 { grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); }

  .card {
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 10px; padding: 16px 18px;
  }
  .card h3 { margin: 0 0 12px; font-size: 15px; color: var(--accent); }
  .chart-wrap { position: relative; height: 260px; }
  .chart-wrap.tall { height: 320px; }

  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { padding: 8px 10px; text-align: left; border-bottom: 1px solid var(--border); }
  th {
    background: var(--panel-2); color: var(--muted); font-weight: 600;
    text-transform: uppercase; font-size: 11px; letter-spacing: .5px;
    cursor: pointer; user-select: none; position: sticky; top: 0;
  }
  th:hover { color: var(--text); }
  tr:hover td { background: rgba(56,189,248,0.05); }
  td.risk { font-weight: 700; }
  .risk-critical { color: var(--critical); }
  .risk-high     { color: var(--high); }
  .risk-medium   { color: var(--medium); }
  .risk-low      { color: var(--low); }

  .table-wrap { max-height: 520px; overflow: auto; }
  .table-info { color: var(--muted); font-size: 12px; margin-top: 8px; }
  .empty { color: var(--muted); text-align: center; padding: 40px 0; }
  .badge {
    display:inline-block; padding: 2px 8px; border-radius: 10px;
    font-size: 11px; background: var(--panel-2); color: var(--muted);
    border: 1px solid var(--border);
  }
</style>
</head>
<body>
<header>
  <h1>NetFlow 異常偵測 Dashboard</h1>
  <div class="meta">
    生成時間：__GENERATED_AT__ &nbsp;|&nbsp;
    模型版本：__MODEL_VERSION__ &nbsp;|&nbsp;
    彙整 <span id="runCount">__RUN_COUNT__</span> 次執行、共 <span id="totalCount">__TOTAL_COUNT__</span> 筆異常事件
  </div>
</header>

<main>
  <!-- 篩選器 -->
  <section class="filters">
    <div>
      <label for="startDate">起始時間</label>
      <input type="datetime-local" id="startDate" step="60" />
    </div>
    <div>
      <label for="endDate">結束時間</label>
      <input type="datetime-local" id="endDate" step="60" />
    </div>
    <div>
      <label for="runFilter">執行批次</label>
      <select id="runFilter"><option value="">全部</option></select>
    </div>
    <div>
      <label for="classFilter">攻擊分類</label>
      <select id="classFilter"><option value="">全部</option></select>
    </div>
    <div>
      <label for="levelFilter">風險等級</label>
      <select id="levelFilter">
        <option value="">全部</option>
        <option value="Critical">Critical</option>
        <option value="High">High</option>
        <option value="Medium">Medium</option>
        <option value="Low">Low</option>
      </select>
    </div>
    <div>
      <label for="ipFilter">來源 IP（子字串）</label>
      <input type="text" id="ipFilter" placeholder="例：10.10." />
    </div>
    <div style="grid-column: 1 / -1;">
      <label>快速時間區間</label>
      <div class="quick">
        <button data-range="1h">近 1 小時</button>
        <button data-range="6h">近 6 小時</button>
        <button data-range="24h">近 24 小時</button>
        <button data-range="7d">近 7 天</button>
        <button data-range="all">全部</button>
        <button class="reset" id="resetBtn">重設全部篩選</button>
      </div>
    </div>
  </section>

  <!-- KPI -->
  <section class="kpis">
    <div class="kpi accent"><div class="label">異常事件數</div><div class="value" id="kpiCount">0</div></div>
    <div class="kpi critical"><div class="label">Critical</div><div class="value" id="kpiCritical">0</div></div>
    <div class="kpi high"><div class="label">High</div><div class="value" id="kpiHigh">0</div></div>
    <div class="kpi medium"><div class="label">Medium</div><div class="value" id="kpiMedium">0</div></div>
    <div class="kpi low"><div class="label">Low</div><div class="value" id="kpiLow">0</div></div>
    <div class="kpi"><div class="label">相異來源 IP</div><div class="value" id="kpiSrcIp">0</div></div>
    <div class="kpi"><div class="label">平均風險分數</div><div class="value" id="kpiAvgRisk">0</div></div>
    <div class="kpi"><div class="label">最高風險分數</div><div class="value" id="kpiMaxRisk">0</div></div>
  </section>

  <!-- 圖表 -->
  <section class="grid grid-2">
    <div class="card">
      <h3>異常事件時間序列</h3>
      <div class="chart-wrap"><canvas id="chartTimeline"></canvas></div>
    </div>
    <div class="card">
      <h3>風險分數分佈（Histogram）</h3>
      <div class="chart-wrap"><canvas id="chartRiskHist"></canvas></div>
    </div>
  </section>

  <section class="grid grid-3">
    <div class="card">
      <h3>攻擊分類分佈</h3>
      <div class="chart-wrap"><canvas id="chartClass"></canvas></div>
    </div>
    <div class="card">
      <h3>風險等級分佈</h3>
      <div class="chart-wrap"><canvas id="chartLevel"></canvas></div>
    </div>
    <div class="card">
      <h3>Top 10 來源 IP</h3>
      <div class="chart-wrap tall"><canvas id="chartTopIp"></canvas></div>
    </div>
  </section>

  <section class="grid grid-2">
    <div class="card">
      <h3>Top 10 目的埠</h3>
      <div class="chart-wrap tall"><canvas id="chartTopPort"></canvas></div>
    </div>
    <div class="card">
      <h3>各次執行異常數趨勢</h3>
      <div class="chart-wrap tall"><canvas id="chartRun"></canvas></div>
    </div>
  </section>

  <!-- 明細表 -->
  <section class="card">
    <h3>異常事件明細</h3>
    <div class="table-wrap">
      <table id="detailTable">
        <thead>
          <tr>
            <th data-key="timestamp">時間</th>
            <th data-key="run_id">執行批次</th>
            <th data-key="src_ip">來源 IP</th>
            <th data-key="dst_ip">目的 IP</th>
            <th data-key="port_proto">埠/協定</th>
            <th data-key="classification">分類</th>
            <th data-key="risk_score">風險分數</th>
            <th data-key="risk_level">風險等級</th>
            <th data-key="anomaly_score">異常分數</th>
            <th data-key="consensus">共識</th>
            <th data-key="reason">原因</th>
          </tr>
        </thead>
        <tbody></tbody>
      </table>
    </div>
    <div class="table-info">
      顯示 <span id="tableCount">0</span> 筆（最多顯示 500 筆，請縮小篩選範圍查看更多）
    </div>
  </section>
</main>

<script>
/* ---------- 內嵌資料 ---------- */
const RECORDS = __RECORDS_JSON__;
const RUNS    = __RUNS_JSON__;

/* ---------- 全域狀態 ---------- */
const state = {
  start: null, end: null, run: "", cls: "", level: "", ip: "",
  sortKey: "risk_score", sortDir: "desc",
};
const charts = {};

/* ---------- 工具 ---------- */
const RISK_COLOR = {
  Critical: "#ef4444", High: "#f97316", Medium: "#eab308", Low: "#22c55e",
};
const PALETTE = ["#38bdf8","#a78bfa","#f472b6","#f59e0b","#22c55e","#ef4444",
                 "#14b8a6","#eab308","#8b5cf6","#f97316","#0ea5e9","#84cc16"];

function pad(n) { return String(n).padStart(2, "0"); }
function toLocalInput(iso) {
  const d = new Date(iso);
  return `${d.getFullYear()}-${pad(d.getMonth()+1)}-${pad(d.getDate())}T${pad(d.getHours())}:${pad(d.getMinutes())}`;
}
function fromLocalInput(v) { return v ? new Date(v).getTime() : null; }

/* ---------- 篩選 ---------- */
function getFiltered() {
  const s = state.start, e = state.end;
  return RECORDS.filter(r => {
    const t = r._t;
    if (s !== null && t < s) return false;
    if (e !== null && t > e) return false;
    if (state.run && r.run_id !== state.run) return false;
    if (state.cls && r.classification !== state.cls) return false;
    if (state.level && r.risk_level !== state.level) return false;
    if (state.ip && !r.src_ip.includes(state.ip)) return false;
    return true;
  });
}

/* ---------- KPI ---------- */
function updateKPI(data) {
  const $ = (id) => document.getElementById(id);
  $("kpiCount").textContent = data.length.toLocaleString();
  const cnt = { Critical: 0, High: 0, Medium: 0, Low: 0 };
  const ips = new Set(); let sum = 0, max = 0;
  data.forEach(r => {
    cnt[r.risk_level] = (cnt[r.risk_level] || 0) + 1;
    ips.add(r.src_ip); sum += r.risk_score;
    if (r.risk_score > max) max = r.risk_score;
  });
  $("kpiCritical").textContent = cnt.Critical;
  $("kpiHigh").textContent = cnt.High;
  $("kpiMedium").textContent = cnt.Medium;
  $("kpiLow").textContent = cnt.Low;
  $("kpiSrcIp").textContent = ips.size;
  $("kpiAvgRisk").textContent = data.length ? (sum / data.length).toFixed(2) : "0";
  $("kpiMaxRisk").textContent = max.toFixed(2);
}

/* ---------- 圖表：共用 ---------- */
const CHART_DEFAULTS = {
  responsive: true, maintainAspectRatio: false,
  plugins: {
    legend: { labels: { color: "#e2e8f0", boxWidth: 12 } },
    tooltip: { backgroundColor: "#1e293b", borderColor: "#334155", borderWidth: 1 },
  },
  scales: {
    x: { ticks: { color: "#94a3b8" }, grid: { color: "rgba(148,163,184,0.1)" } },
    y: { ticks: { color: "#94a3b8" }, grid: { color: "rgba(148,163,184,0.1)" } },
  },
};

function bucketTimeline(data) {
  if (data.length === 0) return { labels: [], values: [] };
  const times = data.map(r => r._t);
  const min = Math.min(...times), max = Math.max(...times);
  const span = Math.max(max - min, 60000);
  const target = 40;                         // 目標橫軸點數
  const stepMs = Math.max(60000, Math.ceil(span / target / 60000) * 60000);
  const buckets = {};
  data.forEach(r => {
    const b = Math.floor(r._t / stepMs) * stepMs;
    buckets[b] = (buckets[b] || 0) + 1;
  });
  const keys = Object.keys(buckets).map(Number).sort((a,b)=>a-b);
  return {
    labels: keys.map(k => {
      const d = new Date(k);
      return `${pad(d.getMonth()+1)}/${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}`;
    }),
    values: keys.map(k => buckets[k]),
  };
}

function drawTimeline(data) {
  const b = bucketTimeline(data);
  const ctx = document.getElementById("chartTimeline");
  if (charts.timeline) charts.timeline.destroy();
  charts.timeline = new Chart(ctx, {
    type: "line",
    data: {
      labels: b.labels,
      datasets: [{
        label: "異常數", data: b.values,
        borderColor: "#38bdf8", backgroundColor: "rgba(56,189,248,0.2)",
        fill: true, tension: 0.3, pointRadius: 2,
      }],
    },
    options: CHART_DEFAULTS,
  });
}

function drawRiskHist(data) {
  const bins = 20;
  const counts = new Array(bins).fill(0);
  data.forEach(r => {
    const i = Math.min(bins - 1, Math.floor(r.risk_score / 100 * bins));
    counts[i]++;
  });
  const labels = counts.map((_, i) => `${(i*100/bins).toFixed(0)}-${((i+1)*100/bins).toFixed(0)}`);
  const ctx = document.getElementById("chartRiskHist");
  if (charts.riskHist) charts.riskHist.destroy();
  charts.riskHist = new Chart(ctx, {
    type: "bar",
    data: { labels, datasets: [{
      label: "筆數", data: counts, backgroundColor: "#a78bfa",
    }]},
    options: CHART_DEFAULTS,
  });
}

function drawClass(data) {
  const cnt = {};
  data.forEach(r => cnt[r.classification] = (cnt[r.classification] || 0) + 1);
  const labels = Object.keys(cnt);
  const values = labels.map(k => cnt[k]);
  const ctx = document.getElementById("chartClass");
  if (charts.cls) charts.cls.destroy();
  charts.cls = new Chart(ctx, {
    type: "doughnut",
    data: { labels, datasets: [{
      data: values, backgroundColor: labels.map((_,i)=>PALETTE[i%PALETTE.length]),
      borderColor: "#1e293b", borderWidth: 2,
    }]},
    options: {
      responsive: true, maintainAspectRatio: false,
      plugins: { legend: { position: "right", labels: { color: "#e2e8f0", boxWidth: 12 } } },
    },
  });
}

function drawLevel(data) {
  const cnt = { Critical: 0, High: 0, Medium: 0, Low: 0 };
  data.forEach(r => cnt[r.risk_level] = (cnt[r.risk_level] || 0) + 1);
  const labels = Object.keys(cnt);
  const values = labels.map(k => cnt[k]);
  const ctx = document.getElementById("chartLevel");
  if (charts.level) charts.level.destroy();
  charts.level = new Chart(ctx, {
    type: "bar",
    data: { labels, datasets: [{
      data: values, backgroundColor: labels.map(l => RISK_COLOR[l]),
    }]},
    options: { ...CHART_DEFAULTS, plugins: { ...CHART_DEFAULTS.plugins, legend: { display: false } } },
  });
}

function drawTopIp(data) {
  const cnt = {};
  data.forEach(r => cnt[r.src_ip] = Math.max(cnt[r.src_ip] || 0, r.risk_score));
  const top = Object.entries(cnt).sort((a,b)=>b[1]-a[1]).slice(0,10);
  const ctx = document.getElementById("chartTopIp");
  if (charts.topIp) charts.topIp.destroy();
  charts.topIp = new Chart(ctx, {
    type: "bar",
    data: {
      labels: top.map(t=>t[0]),
      datasets: [{ label: "最高風險分數", data: top.map(t=>t[1]),
        backgroundColor: "#f97316" }],
    },
    options: { ...CHART_DEFAULTS, indexAxis: "y",
      plugins: { ...CHART_DEFAULTS.plugins, legend: { display: false } } },
  });
}

function drawTopPort(data) {
  const cnt = {};
  data.forEach(r => {
    const p = r.port_proto.split("/")[0];
    cnt[p] = (cnt[p] || 0) + 1;
  });
  const top = Object.entries(cnt).sort((a,b)=>b[1]-a[1]).slice(0,10);
  const ctx = document.getElementById("chartTopPort");
  if (charts.topPort) charts.topPort.destroy();
  charts.topPort = new Chart(ctx, {
    type: "bar",
    data: {
      labels: top.map(t=>t[0]),
      datasets: [{ label: "次數", data: top.map(t=>t[1]),
        backgroundColor: "#14b8a6" }],
    },
    options: { ...CHART_DEFAULTS,
      plugins: { ...CHART_DEFAULTS.plugins, legend: { display: false } } },
  });
}

function drawRun(data) {
  const cnt = {};
  data.forEach(r => cnt[r.run_id] = (cnt[r.run_id] || 0) + 1);
  const keys = Object.keys(cnt).sort();
  const ctx = document.getElementById("chartRun");
  if (charts.run) charts.run.destroy();
  charts.run = new Chart(ctx, {
    type: "bar",
    data: {
      labels: keys,
      datasets: [{ label: "異常數", data: keys.map(k=>cnt[k]),
        backgroundColor: "#38bdf8" }],
    },
    options: { ...CHART_DEFAULTS,
      plugins: { ...CHART_DEFAULTS.plugins, legend: { display: false } } },
  });
}

/* ---------- 明細表 ---------- */
function renderTable(data) {
  const tbody = document.querySelector("#detailTable tbody");
  const sorted = [...data].sort((a,b) => {
    let av = a[state.sortKey], bv = b[state.sortKey];
    if (typeof av === "string") { av = av.toLowerCase(); bv = String(bv).toLowerCase(); }
    if (av < bv) return state.sortDir === "asc" ? -1 : 1;
    if (av > bv) return state.sortDir === "asc" ? 1 : -1;
    return 0;
  });
  const view = sorted.slice(0, 500);
  document.getElementById("tableCount").textContent = view.length;

  if (view.length === 0) {
    tbody.innerHTML = '<tr><td colspan="11" class="empty">此區間無異常事件</td></tr>';
    return;
  }
  const rows = view.map(r => `
    <tr>
      <td>${r.timestamp.replace("T"," ").slice(0,19)}</td>
      <td><span class="badge">${r.run_id}</span></td>
      <td>${r.src_ip}</td>
      <td>${r.dst_ip}</td>
      <td>${r.port_proto}</td>
      <td>${r.classification}</td>
      <td class="risk risk-${r.risk_level.toLowerCase()}">${r.risk_score.toFixed(2)}</td>
      <td class="risk-${r.risk_level.toLowerCase()}">${r.risk_level}</td>
      <td>${r.anomaly_score.toFixed(3)}</td>
      <td>${r.consensus}</td>
      <td>${r.reason}</td>
    </tr>
  `).join("");
  tbody.innerHTML = rows;
}

/* ---------- 主渲染 ---------- */
function refresh() {
  const data = getFiltered();
  updateKPI(data);
  drawTimeline(data);
  drawRiskHist(data);
  drawClass(data);
  drawLevel(data);
  drawTopIp(data);
  drawTopPort(data);
  drawRun(data);
  renderTable(data);
}

/* ---------- 事件綁定 ---------- */
function initFilters() {
  // 預先計算時間戳快取
  RECORDS.forEach(r => r._t = new Date(r.timestamp).getTime());

  if (RECORDS.length === 0) return;

  const times = RECORDS.map(r => r._t);
  const minT = Math.min(...times), maxT = Math.max(...times);
  document.getElementById("startDate").min = toLocalInput(minT);
  document.getElementById("startDate").max = toLocalInput(maxT);
  document.getElementById("endDate").min = toLocalInput(minT);
  document.getElementById("endDate").max = toLocalInput(maxT);

  // 執行批次、分類 dropdown
  const runs = [...new Set(RECORDS.map(r => r.run_id))].sort();
  const runSel = document.getElementById("runFilter");
  runs.forEach(r => {
    const o = document.createElement("option"); o.value = r; o.textContent = r; runSel.appendChild(o);
  });
  const clses = [...new Set(RECORDS.map(r => r.classification))].sort();
  const clsSel = document.getElementById("classFilter");
  clses.forEach(c => {
    const o = document.createElement("option"); o.value = c; o.textContent = c; clsSel.appendChild(o);
  });

  // 輸入事件
  document.getElementById("startDate").addEventListener("change", (e) => {
    state.start = fromLocalInput(e.target.value); refresh();
  });
  document.getElementById("endDate").addEventListener("change", (e) => {
    state.end = fromLocalInput(e.target.value); refresh();
  });
  document.getElementById("runFilter").addEventListener("change", e => { state.run = e.target.value; refresh(); });
  document.getElementById("classFilter").addEventListener("change", e => { state.cls = e.target.value; refresh(); });
  document.getElementById("levelFilter").addEventListener("change", e => { state.level = e.target.value; refresh(); });
  document.getElementById("ipFilter").addEventListener("input", e => { state.ip = e.target.value.trim(); refresh(); });

  // 快速時間區間
  document.querySelectorAll(".quick button[data-range]").forEach(btn => {
    btn.addEventListener("click", () => {
      const r = btn.getAttribute("data-range");
      let s = null, e = maxT;
      const M = 60000;
      if (r === "1h")  s = e - 1 * 60 * M;
      else if (r === "6h")  s = e - 6 * 60 * M;
      else if (r === "24h") s = e - 24 * 60 * M;
      else if (r === "7d")  s = e - 7 * 24 * 60 * M;
      else if (r === "all") { s = null; e = null; }
      state.start = s; state.end = e;
      document.getElementById("startDate").value = s !== null ? toLocalInput(s) : "";
      document.getElementById("endDate").value   = e !== null ? toLocalInput(e) : "";
      refresh();
    });
  });

  // 重設
  document.getElementById("resetBtn").addEventListener("click", () => {
    state.start = state.end = null;
    state.run = state.cls = state.level = state.ip = "";
    ["startDate","endDate","ipFilter"].forEach(id => document.getElementById(id).value = "");
    ["runFilter","classFilter","levelFilter"].forEach(id => document.getElementById(id).value = "");
    refresh();
  });

  // 排序
  document.querySelectorAll("#detailTable th").forEach(th => {
    th.addEventListener("click", () => {
      const key = th.getAttribute("data-key");
      if (state.sortKey === key) state.sortDir = state.sortDir === "asc" ? "desc" : "asc";
      else { state.sortKey = key; state.sortDir = "desc"; }
      renderTable(getFiltered());
    });
  });
}

/* ---------- 啟動 ---------- */
initFilters();
refresh();
</script>
</body>
</html>
"""


def build_dashboard(output_html: Path = OUTPUT_HTML) -> Path:
    df = load_all_reports(RESULT_DIR)
    summaries = load_all_summaries(RESULT_DIR)
    records = build_records(df)

    latest_model_version = "n/a"
    if summaries:
        latest_model_version = summaries[-1].get("model_version", "n/a")

    html = (
        HTML_TEMPLATE
        .replace("__GENERATED_AT__", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        .replace("__MODEL_VERSION__", str(latest_model_version))
        .replace("__RUN_COUNT__", str(df["run_id"].nunique()))
        .replace("__TOTAL_COUNT__", f"{len(records):,}")
        .replace("__RECORDS_JSON__", json.dumps(records, ensure_ascii=False))
        .replace("__RUNS_JSON__", json.dumps(summaries, ensure_ascii=False, default=str))
    )

    output_html.write_text(html, encoding="utf-8")
    logger.info(f"Dashboard 已輸出：{output_html}（{len(records):,} 筆事件、"
                f"{df['run_id'].nunique()} 次執行）")
    return output_html


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    build_dashboard()


if __name__ == "__main__":
    main()
