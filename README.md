# NetFlow 異常流量偵測與分析系統

以 Python 撰寫的完整 NetFlow 異常偵測系統，整合 **Isolation Forest + LOF + One-Class SVM** 三模型共識、**SHAP** 解釋、**規則式攻擊分類** 與 **風險評分**，最終輸出**單一自包含、可離線開啟**的互動式 HTML 分析報表。

## 特色

- **三模型交叉比對**：Isolation Forest（主）＋ LOF＋One-Class SVM，標記高信心告警
- **時間視窗聚合**：以 Source IP × 5 分鐘視窗聚合成 session-level 特徵，可捕捉 Port Scan / DDoS / C2 Beaconing 等單筆 flow 難以偵測的行為
- **SHAP 自然語言解釋**：每筆異常輸出 Top 3 貢獻特徵並轉為中文判定原因
- **規則式攻擊分類**：Port Scanning / Host Scanning / DDoS / C2 Beaconing / Data Exfiltration / Brute Force / Unknown
- **風險評分 0-100**：綜合 anomaly score、分類嚴重度、影響範圍、模型共識、資產敏感度
- **單一 HTML 報表**：KPI 儀表板、圖表、可搜尋 / 排序 / 篩選 / 分頁 / 匯出 CSV 的明細表、可展開列、建議處置、附錄
- **同步輸出**：`anomaly_report.csv`（SIEM）、`anomaly_summary.json`（自動化串接）
- **維運**：joblib 模型版本管理、PSI 特徵漂移監控、`retrain()` 介面

## 專案結構

```
├── config.py              # 集中所有參數（dataclass）
├── data_loader.py         # CSV / nfdump / IPFIX 抽象載入器
├── preprocess.py          # 清洗、視窗聚合、特徵工程
├── model.py               # IsolationForest + LOF + OCSVM，PSI 漂移
├── explainer.py           # SHAP + 自然語言原因
├── classifier.py          # 規則分類 + 風險評分 + 建議處置
├── report.py              # HTML / CSV / JSON 報表產生
├── sample_data.py         # 模擬資料（含 4 類異常注入）
├── main.py                # 進入點
├── templates/
│   └── report.html.j2     # Jinja2 樣板
├── Source/                # 輸入 CSV
├── html/                  # HTML 報表輸出
└── result/                # CSV / JSON / logs / models
```

## 安裝

```powershell
python -m pip install -r requirements.txt
```

需求：Python 3.10+

## 執行

```powershell
# 1) 用內建模擬資料快速驗證
python main.py --sample

# 2) 分析自己的 NetFlow CSV（Source\ 內全部 CSV 會合併）
python main.py --input Source --output result

# 3) 常用調參
python main.py --sample --window 10 --contamination 0.01
python main.py --sample --flow-level      # 不聚合，以單筆 flow 為單位
```

## NetFlow 輸入欄位

| 欄位 | 說明 |
|------|------|
| Flow Duration | 流量持續時間 (ms) |
| Total Packets | 總封包數 |
| Total Bytes | 總位元組數 |
| Avg Packet Size | 平均封包大小 |
| Source Port / Destination Port | 來源／目的埠 |
| Protocol | TCP / UDP / ICMP |
| TCP Flags | SYN/ACK/FIN/RST/PSH/URG |
| Flow Rate | 流量速率 |
| Source IP / Destination IP / Timestamp | 追蹤與聚合（不進模型） |

## 風險評分

```
risk_score = 100 × (
    0.45·anomaly_score +
    0.25·class_severity +
    0.15·scope +
    0.10·consensus/3 +
    0.05·asset_sensitivity
)
```

| 等級 | 分數 | 建議 |
|------|------|------|
| Critical | 90-100 | 立即處置（隔離、封鎖、CSIRT） |
| High | 70-89 | 4 小時內人工複核 |
| Medium | 40-69 | 24 小時內排入分析佇列 |
| Low | 0-39 | 週報彙整 |

## 調參重點

1. `CONFIG.iforest_contamination`：預設 `'auto'`，真實環境建議 `0.005~0.02`
2. `CONFIG.alert_percentile`：告警門檻百分位（預設 P99）
3. `CONFIG.window_minutes`：Port Scan / DDoS 用 5 分鐘；C2 Beaconing 建議 15~30 分鐘
4. `RULES`：所有攻擊分類門檻集中於 `config.py`，可依環境微調
5. `RISK_WEIGHTS`：可調整權重反映組織風險偏好

## 誤報處理

- **短期**：加白名單過濾
- **中期**：分析誤報樣本的 SHAP Top-3 特徵，微調 `RULES` 門檻
- **長期**：以人工複核標籤累積，加入半監督式校正層
- **漂移警示**：`model.check_drift(baseline_X, current_X)`；PSI > 0.2 觸發 `model.retrain(...)`

## License

MIT
