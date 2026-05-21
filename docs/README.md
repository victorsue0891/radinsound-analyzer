# 聲學雨量計 — rain-report CLI v2

## 專案概述

使用 ESP32 + INMP441 麥克風錄製雨滴撞擊音訊，透過訊號處理偵測雨滴波峰，
並與台大大氣觀測站（NTUAS）及中央氣象局（CODiS）的實測降雨資料進行交叉比對，
產出互動式 HTML 分析報告。

### v2 改進

- **時間對齊修正**：三源統一使用 0-23 索引（代表 HH:00–(HH+1):00 時段）
- **錄音覆蓋率**：標記覆蓋率不足（<50%）的時段，避免誤判為無雨
- **自適應閾值**：基於噪音底限動態調整偵測閾值
- **校正曲線**：線性迴歸建立 drop_count → mm 轉換公式
- **相關性分析**：Pearson / Spearman 相關係數量化驗證

## 硬體

| 項目 | 規格 |
|------|------|
| 微控制器 | ESP32 |
| 麥克風 | INMP441（I2S 數位 MEMS） |
| 錄音格式 | WAV, PCM 16-bit, 單聲道, 48 kHz |
| 錄音時長 | 約 1 小時/檔案 |

## 目錄結構

```
radinsound/
├── rain_report.py        ← CLI 主程式（唯一程式碼）
├── refer/
│   └── NTU-format.xls    ← NTUAS 資料格式規格書
├── docs/                 ← 本文件集
│   ├── README.md
│   └── TECHNICAL.md
│
└── YYYYMMDD/             ← 每日資料與產出
    ├── RainSound/        ← WAV 錄音 (YYYYMMDD_HHMMSS.wav)
    ├── NTUAS/            ← 台大大氣資料 (YYYYMMDD.txt)
    ├── CODIS/            ← 氣象局資料 (YYYYMMDD.csv)
    ├── rainsound.json    ← [產出] 逐時雨滴偵測數（含覆蓋率）
    ├── ntuas.json        ← [產出] 逐時降雨量
    ├── codis.json        ← [產出] 逐時降雨量
    ├── stats.json        ← [產出] 相關性分析與校正參數
    └── report.html       ← [產出] 互動式分析報告
```

## 安裝

```bash
pip install numpy scipy
```

## 使用方式

```bash
python rain_report.py YYYYMMDD/
```

### 可選參數

| 參數 | 預設值 | 說明 |
|------|--------|------|
| `--threshold` | 0.05 | 波峰偵測基礎閾值（自適應模式下為下限） |
| `--min-distance` | 5 | 波峰最小間距 (ms) |
| `--no-adaptive` | — | 停用自適應閾值，改用固定 threshold |

### 範例

```bash
# 分析 2026/02/27 的資料
python rain_report.py 20260227/

# 使用較低閾值偵測更微弱的雨滴
python rain_report.py 20260227/ --threshold 0.03

# 增加間距以避免暴雨時的餘震重複計數
python rain_report.py 20260227/ --min-distance 10

# 停用自適應閾值（用於對照實驗）
python rain_report.py 20260227/ --no-adaptive
```

## 產出說明

### JSON 檔案

**rainsound.json** — 每小時一筆，共 24 筆（hour 0-23 = 00:00–01:00 至 23:00–24:00）：
```json
{
  "hour": 3,
  "drop_count": 429,
  "avg_amplitude": 0.073266,
  "duration_sec": 3403.184,
  "coverage_ratio": 0.9453,
  "effective_threshold": 0.05,
  "noise_floor": 0.003,
  "insufficient": false
}
```

- `coverage_ratio`：錄音覆蓋率（duration / 3600），< 0.5 時 `insufficient=true`
- `effective_threshold`：實際使用的閾值（自適應後）
- `insufficient=true` 時 `drop_count` 為 `null`，代表資料不足而非無雨

**ntuas.json / codis.json** — 每小時一筆（hour 0-23，已對齊）：
```json
{"hour": 3, "rainfall_mm": 8.5}
```

**stats.json** — 相關性分析與校正曲線：
```json
{
  "correlation": {
    "rs_vs_ntuas": {
      "pearson_r": 0.9869, "pearson_p": 0.000006,
      "spearman_r": 0.875, "spearman_p": 0.004436,
      "n_pairs": 8
    },
    "rs_vs_codis": {
      "pearson_r": 0.9934, "pearson_p": 0.0,
      "spearman_r": 0.7013, "spearman_p": 0.035294,
      "n_pairs": 9
    },
    "ntuas_vs_codis": {
      "pearson_r": 0.9774, "pearson_p": 0.0,
      "spearman_r": 0.7669, "spearman_p": 0.00002,
      "n_pairs": 23
    }
  },
  "calibration": {
    "slope": 0.019179, "intercept": -0.127, "r_squared": 0.9742,
    "n_points": 9,
    "formula": "mm = 0.019179 * drops + -0.1270"
  },
  "summary": {"valid_hours": 9, "total_hours": 24, "coverage_pct": 37.5}
}
```

缺少資料的時段以 `null` 表示。CODiS 的微量降雨（`T`）以 `0.05` mm 記錄。

### HTML 報告

單一自包含檔案（使用 Plotly.js CDN），包含：
- 降雨量統計卡片（三源總量與峰值）
- 相關性分析卡片（Pearson r 值與顯著性標記）
- 校正曲線公式與 R²
- 三源降雨趨勢疊合圖（含校正後估計線，雙 Y 軸）
- 校正散佈圖（drops vs mm + 迴歸線）
- 各來源獨立圖表（RainSound 含覆蓋率不足標記）
- 逐時數據一覽表（含覆蓋率、估計雨量欄位）

所有圖表支援互動式縮放、平移與懸停檢視。

## 資料來源

| 代號 | 來源 | 量測單位 |
|------|------|----------|
| RainSound | 本專案聲學雨量計 | 雨滴數/小時 |
| NTUAS | 台大大氣觀測站 (A0A01) | mm/小時 |
| CODiS | [中央氣象局觀測資料查詢系統](https://codis.cwa.gov.tw/StationData) | mm/小時 |
