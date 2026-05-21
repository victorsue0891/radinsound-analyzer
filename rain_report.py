#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
rain-report CLI 工具 v2

用法：
    python rain_report.py YYYYMMDD/

從指定日期資料夾中讀取三個資料來源：
    YYYYMMDD/RainSound/  — 聲學雨量計 WAV 錄音
    YYYYMMDD/NTUAS/      — 台大大氣觀測站資料 (YYYYMMDD.txt)
    YYYYMMDD/CODIS/      — 中央氣象局 CODiS 資料 (YYYYMMDD.csv)

產出（放在 YYYYMMDD/ 內）：
    rainsound.json  — 每小時雨滴偵測數（含覆蓋率）
    ntuas.json      — 每小時降雨量 (mm)
    codis.json      — 每小時降雨量 (mm)
    report.html     — 互動式視覺化分析報告（含相關性分析與校正曲線）

改進項目（v2）：
    - 時間軸統一為 0-23（代表 HH:00–(HH+1):00 時段）
    - 三源時間正確對齊
    - 錄音覆蓋率指標（coverage_ratio），不足時段標記為資料不足
    - 自適應閾值：基於噪音底限的動態 threshold
    - 校正曲線：迴歸計算 drop_count → estimated_mm
    - 相關性統計：Pearson / Spearman 係數
"""

import argparse
import csv
import glob
import json
import os
import struct
import sys

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfilt, find_peaks
from scipy.stats import pearsonr, spearmanr


# ============================================================
# 常數
# ============================================================

COVERAGE_THRESHOLD = 0.5   # 錄音覆蓋率低於此值視為資料不足
NOISE_FLOOR_SECONDS = 2.0  # 用於估計噪音底限的取樣秒數
ADAPTIVE_K = 4.0           # 自適應閾值倍率: threshold = max(base, k * noise_floor)


# ============================================================
# 模組一：RainSound 分析
# ============================================================

def estimate_noise_floor(signal, sr, duration_sec=NOISE_FLOOR_SECONDS, window_count=10):
    """估計訊號的噪音底限。
    
    將訊號分成多個窗口，取能量最低的窗口作為噪音代表。
    回傳該窗口的均方根值 (RMS)。
    """
    window_samples = int(sr * duration_sec)
    if len(signal) < window_samples * 2:
        # 訊號太短，直接用前段
        return float(np.sqrt(np.mean(signal[:min(len(signal), window_samples)] ** 2)))
    
    # 均勻取樣多個窗口位置
    step = max(1, (len(signal) - window_samples) // window_count)
    min_rms = float('inf')
    
    for start in range(0, len(signal) - window_samples, step):
        window = signal[start:start + window_samples]
        rms = float(np.sqrt(np.mean(window ** 2)))
        if rms < min_rms:
            min_rms = rms
    
    return min_rms


def analyze_wav(wav_path, lowcut=1000, highcut=6000, filter_order=4,
                height_threshold=0.05, min_distance_ms=5, adaptive=True):
    """分析單一 WAV 檔案，回傳偵測到的雨滴數、平均振幅、覆蓋率等。
    
    參數:
        adaptive: 是否使用自適應閾值（基於噪音底限）
    """
    try:
        sr, raw_signal = wavfile.read(wav_path)
    except Exception:
        with open(wav_path, 'rb') as f:
            header = f.read(44)
            sr = struct.unpack_from('<I', header, 24)[0]
            bits = struct.unpack_from('<H', header, 34)[0]
            raw_bytes = f.read()
        if bits == 16:
            raw_signal = np.frombuffer(raw_bytes, dtype=np.int16)
        else:
            raw_signal = np.frombuffer(raw_bytes, dtype=np.int32)

    if raw_signal.dtype == np.int16:
        signal = raw_signal.astype(np.float64) / 32768.0
    elif raw_signal.dtype == np.int32:
        signal = raw_signal.astype(np.float64) / 2147483648.0
    else:
        signal = raw_signal.astype(np.float64)

    if signal.ndim > 1:
        signal = signal[:, 0]

    duration_sec = len(signal) / sr
    coverage_ratio = min(1.0, duration_sec / 3600.0)

    # 訊號太短（< 1 秒），無法有效分析
    if duration_sec < 1.0:
        return {
            "count": 0,
            "avg_amplitude": 0.0,
            "duration_sec": round(duration_sec, 3),
            "coverage_ratio": round(coverage_ratio, 4),
            "effective_threshold": height_threshold,
            "noise_floor": 0.0,
            "insufficient": True,
        }

    # 帶通濾波
    nyquist = sr / 2.0
    sos = butter(filter_order, [lowcut / nyquist, highcut / nyquist], btype='band', output='sos')
    filtered = sosfilt(sos, signal)
    envelope = np.abs(filtered)

    # 自適應閾值
    noise_floor = estimate_noise_floor(envelope, sr)
    if adaptive:
        effective_threshold = max(height_threshold, ADAPTIVE_K * noise_floor)
    else:
        effective_threshold = height_threshold

    # 波峰偵測
    min_distance_samples = max(1, int(sr * min_distance_ms / 1000.0))
    peaks, properties = find_peaks(envelope, height=effective_threshold, distance=min_distance_samples)

    count = len(peaks)
    avg_amplitude = float(np.mean(properties['peak_heights'])) if count > 0 else 0.0

    return {
        "count": count,
        "avg_amplitude": round(avg_amplitude, 6),
        "duration_sec": round(duration_sec, 3),
        "coverage_ratio": round(coverage_ratio, 4),
        "effective_threshold": round(effective_threshold, 6),
        "noise_floor": round(noise_floor, 6),
        "insufficient": coverage_ratio < COVERAGE_THRESHOLD,
    }


def parse_rainsound(folder_path, date_str, height_threshold=0.05, min_distance_ms=5):
    """解析 RainSound 資料夾，回傳每小時雨滴數列表（索引 0-23）。
    
    檔名格式: YYYYMMDD_HHMMSS.wav
    小時 HH 直接作為索引（HH:00 開始的錄音覆蓋 HH:00–(HH+1):00 時段）
    """
    wav_files = sorted(glob.glob(os.path.join(folder_path, f"{date_str}_*.wav")))
    if not wav_files:
        wav_files = sorted(glob.glob(os.path.join(folder_path, "*.wav")))

    hourly_data = {}
    for wav_path in wav_files:
        fname = os.path.basename(wav_path)
        try:
            hour = int(fname.split('_')[1][:2])
        except (IndexError, ValueError):
            continue

        print(f"  [RainSound] 分析 {fname} ...")
        result = analyze_wav(wav_path, height_threshold=height_threshold,
                           min_distance_ms=min_distance_ms)
        
        status = ""
        if result["insufficient"]:
            status = f" [!] 覆蓋率 {result['coverage_ratio']:.1%}"
        
        hourly_data[hour] = {
            "hour": hour,
            "drop_count": result["count"] if not result["insufficient"] else None,
            "avg_amplitude": result["avg_amplitude"],
            "duration_sec": result["duration_sec"],
            "coverage_ratio": result["coverage_ratio"],
            "effective_threshold": result["effective_threshold"],
            "noise_floor": result["noise_floor"],
            "insufficient": result["insufficient"],
        }
        print(f"    → {result['count']} 滴 | 閾值={result['effective_threshold']:.4f} | "
              f"覆蓋={result['coverage_ratio']:.1%}{status}")

    # 補齊 0-23 小時
    output = []
    for h in range(24):
        if h in hourly_data:
            output.append(hourly_data[h])
        else:
            output.append({
                "hour": h, "drop_count": None, "avg_amplitude": None,
                "duration_sec": None, "coverage_ratio": 0.0,
                "effective_threshold": None, "noise_floor": None,
                "insufficient": True,
            })

    return output


# ============================================================
# 模組二：NTUAS 解析
# ============================================================

def parse_ntuas(folder_path, date_str):
    """解析 NTUAS 資料夾，回傳每小時降雨量列表（索引 0-23）。
    
    NTUAS 的 HR 記錄中 fields[3] 的時間為 YYYYMMDDHHmm，
    HH 為 01-24，代表累積至該時刻的小時降雨量。
    hour=01 → 00:00-01:00 → 統一索引 0
    hour=04 → 03:00-04:00 → 統一索引 3
    hour=24 → 23:00-00:00 → 統一索引 23
    """
    txt_path = os.path.join(folder_path, f"{date_str}.txt")
    if not os.path.exists(txt_path):
        txt_files = glob.glob(os.path.join(folder_path, "*.txt"))
        if txt_files:
            txt_path = txt_files[0]
        else:
            print(f"  [NTUAS] 找不到資料檔案於 {folder_path}")
            return [{"hour": h, "rainfall_mm": None} for h in range(24)]

    print(f"  [NTUAS] 讀取 {os.path.basename(txt_path)} ...")

    hourly_data = {}
    with open(txt_path, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            line = line.strip()
            if ',HR,' not in line or date_str not in line:
                continue
            fields = line.split(',')
            if len(fields) < 26:
                continue
            try:
                # fields[3] 格式: YYYYMMDDHHmm，取 HH (位置 8-10)
                raw_hour = int(fields[3][8:10])
                rain_val = float(fields[25].strip())
            except (ValueError, IndexError):
                continue
            
            # 轉為統一索引: hour 01 → index 0, hour 24 → index 23
            unified_index = raw_hour - 1
            if 0 <= unified_index <= 23:
                hourly_data[unified_index] = rain_val
                print(f"    {unified_index:02d}:00-{unified_index+1:02d}:00 → {rain_val:.1f} mm")

    # 組裝 0-23
    output = []
    for h in range(24):
        output.append({
            "hour": h,
            "rainfall_mm": hourly_data.get(h, None)
        })

    return output


# ============================================================
# 模組三：CODiS 解析
# ============================================================

def parse_codis(folder_path, date_str):
    """解析 CODiS 資料夾，回傳每小時降雨量列表（索引 0-23）。
    
    CODiS CSV 中第一欄為 01-24，代表累積至該時刻的小時降雨量。
    hour=01 → 00:00-01:00 → 統一索引 0
    hour=04 → 03:00-04:00 → 統一索引 3
    """
    csv_path = os.path.join(folder_path, f"{date_str}.csv")
    if not os.path.exists(csv_path):
        csv_files = glob.glob(os.path.join(folder_path, "*.csv"))
        if csv_files:
            csv_path = csv_files[0]
        else:
            print(f"  [CODiS] 找不到資料檔案於 {folder_path}")
            return [{"hour": h, "rainfall_mm": None} for h in range(24)]

    print(f"  [CODiS] 讀取 {os.path.basename(csv_path)} ...")

    hourly_data = {}
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        next(reader)  # 跳過中文標題
        next(reader)  # 跳過英文標題
        for row in reader:
            try:
                raw_hour = int(row[0])
                precip = row[10].strip()
            except (IndexError, ValueError):
                continue

            if precip == 'T':
                val = 0.05  # Trace: 微量 < 0.1mm
            elif precip in ('/', '', '-', 'X', 'x'):
                val = None
            else:
                try:
                    val = float(precip)
                except ValueError:
                    val = None

            # 轉為統一索引
            unified_index = raw_hour - 1
            if 0 <= unified_index <= 23:
                hourly_data[unified_index] = val
                label = 'T' if val == 0.05 else (f'{val:.1f} mm' if val is not None else 'N/A')
                print(f"    {unified_index:02d}:00-{unified_index+1:02d}:00 → {label}")

    output = []
    for h in range(24):
        output.append({
            "hour": h,
            "rainfall_mm": hourly_data.get(h, None)
        })

    return output


# ============================================================
# 模組四：統計分析
# ============================================================

def compute_statistics(rainsound_data, ntuas_data, codis_data):
    """計算三源之間的相關性統計與校正曲線參數。
    
    回傳:
        dict with keys: correlation, calibration, summary
    """
    stats = {
        "correlation": {},
        "calibration": {},
        "summary": {},
    }

    # 提取有效資料點（同時有 RainSound 與參考資料的時段，且覆蓋率足夠）
    rs_counts = []
    ntuas_vals = []
    codis_vals = []
    ref_combined = []  # NTUAS 優先，CODiS 補充

    for i in range(24):
        rs = rainsound_data[i]
        ntu = ntuas_data[i]
        cod = codis_data[i]

        rs_valid = (rs["drop_count"] is not None and not rs.get("insufficient", False))
        ntu_valid = (ntu["rainfall_mm"] is not None)
        cod_valid = (cod["rainfall_mm"] is not None)

        if rs_valid and ntu_valid:
            rs_counts.append(rs["drop_count"])
            ntuas_vals.append(ntu["rainfall_mm"])

        if rs_valid and cod_valid:
            codis_vals.append(cod["rainfall_mm"])
            if not ntu_valid:
                # 只有 CODiS 有資料時，用於 combined
                pass

        # 合併參考值（NTUAS 優先）
        ref_val = ntu["rainfall_mm"] if ntu_valid else (cod["rainfall_mm"] if cod_valid else None)
        if rs_valid and ref_val is not None:
            ref_combined.append((rs["drop_count"], ref_val))

    # --- Pearson / Spearman 相關性 ---
    if len(rs_counts) >= 3:
        rs_arr = np.array(rs_counts, dtype=float)
        ntu_arr = np.array(ntuas_vals, dtype=float)
        
        # 避免全零情況
        if np.std(rs_arr) > 0 and np.std(ntu_arr) > 0:
            pearson_r, pearson_p = pearsonr(rs_arr, ntu_arr)
            spearman_r, spearman_p = spearmanr(rs_arr, ntu_arr)
            stats["correlation"]["rs_vs_ntuas"] = {
                "pearson_r": round(pearson_r, 4),
                "pearson_p": round(pearson_p, 6),
                "spearman_r": round(spearman_r, 4),
                "spearman_p": round(spearman_p, 6),
                "n_pairs": len(rs_counts),
            }

    if len(codis_vals) >= 3 and len(rs_counts) >= 3:
        # 對齊的 CODiS 資料
        rs_cod_pairs = []
        for i in range(24):
            rs = rainsound_data[i]
            cod = codis_data[i]
            rs_valid = (rs["drop_count"] is not None and not rs.get("insufficient", False))
            cod_valid = (cod["rainfall_mm"] is not None)
            if rs_valid and cod_valid:
                rs_cod_pairs.append((rs["drop_count"], cod["rainfall_mm"]))
        
        if len(rs_cod_pairs) >= 3:
            rs_arr2 = np.array([p[0] for p in rs_cod_pairs], dtype=float)
            cod_arr = np.array([p[1] for p in rs_cod_pairs], dtype=float)
            if np.std(rs_arr2) > 0 and np.std(cod_arr) > 0:
                pearson_r, pearson_p = pearsonr(rs_arr2, cod_arr)
                spearman_r, spearman_p = spearmanr(rs_arr2, cod_arr)
                stats["correlation"]["rs_vs_codis"] = {
                    "pearson_r": round(pearson_r, 4),
                    "pearson_p": round(pearson_p, 6),
                    "spearman_r": round(spearman_r, 4),
                    "spearman_p": round(spearman_p, 6),
                    "n_pairs": len(rs_cod_pairs),
                }

    # NTUAS vs CODiS
    ntu_cod_pairs = []
    for i in range(24):
        ntu = ntuas_data[i]
        cod = codis_data[i]
        if ntu["rainfall_mm"] is not None and cod["rainfall_mm"] is not None:
            ntu_cod_pairs.append((ntu["rainfall_mm"], cod["rainfall_mm"]))
    
    if len(ntu_cod_pairs) >= 3:
        ntu_arr = np.array([p[0] for p in ntu_cod_pairs], dtype=float)
        cod_arr = np.array([p[1] for p in ntu_cod_pairs], dtype=float)
        if np.std(ntu_arr) > 0 and np.std(cod_arr) > 0:
            pearson_r, pearson_p = pearsonr(ntu_arr, cod_arr)
            stats["correlation"]["ntuas_vs_codis"] = {
                "pearson_r": round(pearson_r, 4),
                "pearson_p": round(pearson_p, 6),
                "spearman_r": round(spearmanr(ntu_arr, cod_arr)[0], 4),
                "spearman_p": round(spearmanr(ntu_arr, cod_arr)[1], 6),
                "n_pairs": len(ntu_cod_pairs),
            }

    # --- 校正曲線（線性迴歸: drop_count → mm） ---
    if len(ref_combined) >= 3:
        x = np.array([p[0] for p in ref_combined], dtype=float)
        y = np.array([p[1] for p in ref_combined], dtype=float)
        
        # 排除全零
        if np.std(x) > 0:
            # 線性迴歸 y = slope * x + intercept
            slope, intercept = np.polyfit(x, y, 1)
            # R²
            y_pred = slope * x + intercept
            ss_res = np.sum((y - y_pred) ** 2)
            ss_tot = np.sum((y - np.mean(y)) ** 2)
            r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
            
            stats["calibration"] = {
                "slope": round(slope, 6),
                "intercept": round(intercept, 4),
                "r_squared": round(r_squared, 4),
                "n_points": len(ref_combined),
                "formula": f"mm = {slope:.6f} * drops + {intercept:.4f}",
            }

    # --- 摘要 ---
    valid_hours = sum(1 for d in rainsound_data if not d.get("insufficient", True))
    stats["summary"] = {
        "valid_hours": valid_hours,
        "total_hours": 24,
        "coverage_pct": round(valid_hours / 24 * 100, 1),
    }

    return stats


# ============================================================
# HTML 報告產生器
# ============================================================

def generate_html_report(date_str, rainsound_data, ntuas_data, codis_data, stats, output_path):
    """產生互動式 HTML 報告（含相關性分析、校正曲線、覆蓋率標記）。"""

    # 準備圖表資料 — 統一 0-23
    hours = list(range(24))
    rs_counts = [d["drop_count"] for d in rainsound_data]
    rs_coverage = [d.get("coverage_ratio", 0) for d in rainsound_data]
    rs_insufficient = [d.get("insufficient", True) for d in rainsound_data]
    ntuas_rain = [d["rainfall_mm"] for d in ntuas_data]
    codis_rain = [d["rainfall_mm"] for d in codis_data]

    # 計算校正後的估計雨量
    calibration = stats.get("calibration", {})
    rs_estimated_mm = []
    if calibration.get("slope") is not None:
        for d in rainsound_data:
            if d["drop_count"] is not None and not d.get("insufficient", True):
                est = calibration["slope"] * d["drop_count"] + calibration["intercept"]
                rs_estimated_mm.append(round(max(0, est), 2))
            else:
                rs_estimated_mm.append(None)
    else:
        rs_estimated_mm = [None] * 24

    # 計算統計
    rs_valid = [c for c in rs_counts if c is not None]
    total_drops = sum(rs_valid) if rs_valid else 0
    ntuas_valid = [r for r in ntuas_rain if r is not None]
    total_ntuas = sum(ntuas_valid) if ntuas_valid else 0
    codis_valid = [r for r in codis_rain if r is not None]
    total_codis = sum(codis_valid) if codis_valid else 0

    # 格式化日期
    date_display = f"{date_str[:4]}/{date_str[4:6]}/{date_str[6:8]}"

    # 相關性文字
    corr = stats.get("correlation", {})
    corr_rs_ntu = corr.get("rs_vs_ntuas", {})
    corr_rs_cod = corr.get("rs_vs_codis", {})
    corr_ntu_cod = corr.get("ntuas_vs_codis", {})

    # JSON 資料嵌入
    chart_data = {
        "hours": hours,
        "rainsound": {
            "counts": rs_counts,
            "coverage": rs_coverage,
            "insufficient": rs_insufficient,
            "estimated_mm": rs_estimated_mm,
        },
        "ntuas": {"rainfall": ntuas_rain},
        "codis": {"rainfall": codis_rain},
        "stats": stats,
    }
    data_json = json.dumps(chart_data, ensure_ascii=False)

    # 相關性卡片 HTML
    def corr_card(title, data, color):
        if not data:
            return f'''<div class="stat-card">
                <div class="value" style="color:{color}">N/A</div>
                <div class="label">{title}<br>資料不足</div>
            </div>'''
        r = data.get("pearson_r", 0)
        p = data.get("pearson_p", 1)
        sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
        return f'''<div class="stat-card">
                <div class="value" style="color:{color}">{r:.3f}{sig}</div>
                <div class="label">{title}<br>Pearson r (n={data.get("n_pairs", 0)})</div>
            </div>'''

    html = f"""<!DOCTYPE html>
<html lang="zh-TW">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>聲學雨量計分析報告 - {date_display}</title>
    <script src="https://cdn.plot.ly/plotly-2.35.0.min.js"></script>
    <style>
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
            color: #e0e0e0;
            min-height: 100vh;
            padding: 20px;
        }}
        .container {{ max-width: 1400px; margin: 0 auto; }}
        h1 {{
            text-align: center;
            font-size: 2em;
            margin-bottom: 10px;
            background: linear-gradient(90deg, #00d2ff, #3a7bd5);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }}
        .subtitle {{
            text-align: center;
            color: #888;
            margin-bottom: 30px;
            font-size: 0.95em;
        }}
        .section-title {{
            font-size: 1.1em;
            color: #aaa;
            margin: 25px 0 12px 0;
            padding-left: 10px;
            border-left: 3px solid #3a7bd5;
        }}
        .stats-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
            gap: 12px;
            margin-bottom: 20px;
        }}
        .stat-card {{
            background: rgba(255,255,255,0.05);
            border: 1px solid rgba(255,255,255,0.1);
            border-radius: 12px;
            padding: 18px 12px;
            text-align: center;
            backdrop-filter: blur(10px);
        }}
        .stat-card .value {{
            font-size: 1.8em;
            font-weight: bold;
            color: #00d2ff;
        }}
        .stat-card .label {{
            font-size: 0.8em;
            color: #aaa;
            margin-top: 5px;
        }}
        .chart-section {{
            background: rgba(255,255,255,0.03);
            border: 1px solid rgba(255,255,255,0.08);
            border-radius: 12px;
            padding: 20px;
            margin-bottom: 25px;
        }}
        .chart-section h2 {{
            font-size: 1.2em;
            margin-bottom: 15px;
            color: #ccc;
        }}
        .chart-container {{ width: 100%; }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin-top: 10px;
            font-size: 0.9em;
        }}
        th, td {{
            padding: 8px 10px;
            text-align: center;
            border-bottom: 1px solid rgba(255,255,255,0.08);
        }}
        th {{
            background: rgba(58,123,213,0.2);
            color: #00d2ff;
            font-weight: 600;
            position: sticky;
            top: 0;
        }}
        tr:hover {{ background: rgba(255,255,255,0.03); }}
        .insufficient {{ color: #ff9800; font-style: italic; }}
        .source-tag {{
            display: inline-block;
            padding: 2px 8px;
            border-radius: 4px;
            font-size: 0.8em;
            font-weight: 600;
        }}
        .tag-rs {{ background: rgba(255,112,67,0.2); color: #FF7043; }}
        .tag-ntu {{ background: rgba(76,175,80,0.2); color: #4CAF50; }}
        .tag-codis {{ background: rgba(33,150,243,0.2); color: #2196F3; }}
        .calibration-box {{
            background: rgba(255,255,255,0.05);
            border: 1px solid rgba(255,193,7,0.3);
            border-radius: 8px;
            padding: 15px;
            margin: 10px 0;
            font-family: monospace;
            font-size: 0.9em;
        }}
        .footer {{
            text-align: center;
            color: #666;
            margin-top: 30px;
            font-size: 0.8em;
        }}
    </style>
</head>
<body>
<div class="container">
    <h1>🌧️ 聲學雨量計 - 降雨分析報告</h1>
    <p class="subtitle">
        日期：{date_display} ｜
        有效時段：{stats['summary']['valid_hours']}/24 小時 ({stats['summary']['coverage_pct']}%) ｜
        <span class="source-tag tag-rs">RainSound</span>
        <span class="source-tag tag-ntu">NTUAS</span>
        <span class="source-tag tag-codis">CODiS</span>
    </p>

    <!-- 降雨量統計 -->
    <div class="section-title">降雨量統計</div>
    <div class="stats-grid">
        <div class="stat-card">
            <div class="value">{total_drops:,}</div>
            <div class="label">RainSound 雨滴總數</div>
        </div>
        <div class="stat-card">
            <div class="value">{total_ntuas:.1f} mm</div>
            <div class="label">NTUAS 總降水量</div>
        </div>
        <div class="stat-card">
            <div class="value">{total_codis:.1f} mm</div>
            <div class="label">CODiS 總降水量</div>
        </div>
        <div class="stat-card">
            <div class="value">{max(rs_valid) if rs_valid else 0:,}</div>
            <div class="label">RainSound 最大時雨滴數</div>
        </div>
        <div class="stat-card">
            <div class="value">{max(ntuas_valid) if ntuas_valid else 0:.1f} mm</div>
            <div class="label">NTUAS 最大時雨量</div>
        </div>
        <div class="stat-card">
            <div class="value">{max(codis_valid) if codis_valid else 0:.1f} mm</div>
            <div class="label">CODiS 最大時雨量</div>
        </div>
    </div>

    <!-- 相關性統計 -->
    <div class="section-title">相關性分析（Pearson r）</div>
    <div class="stats-grid">
        {corr_card("RainSound vs NTUAS", corr_rs_ntu, "#FF7043")}
        {corr_card("RainSound vs CODiS", corr_rs_cod, "#2196F3")}
        {corr_card("NTUAS vs CODiS", corr_ntu_cod, "#4CAF50")}
    </div>

    <!-- 校正曲線 -->
    {"" if not calibration.get("slope") else f'''
    <div class="section-title">校正曲線（線性迴歸）</div>
    <div class="calibration-box">
        <strong>公式：</strong>{calibration["formula"]}<br>
        <strong>R² = {calibration["r_squared"]:.4f}</strong>（使用 {calibration["n_points"]} 個有效時段）
    </div>
    '''}

    <!-- 三源降雨趨勢疊合圖 -->
    <div class="chart-section">
        <h2>📊 降雨趨勢（三源比較，時間已對齊）</h2>
        <div id="chart-combined" class="chart-container"></div>
    </div>

    <!-- 校正散佈圖 -->
    <div class="chart-section">
        <h2>📈 校正散佈圖（雨滴數 vs 降水量）</h2>
        <div id="chart-scatter" class="chart-container"></div>
    </div>

    <!-- 個別來源圖表 -->
    <div class="chart-section">
        <h2>🎤 RainSound 聲學雨量計 - 逐時雨滴偵測</h2>
        <p style="color:#888;font-size:0.85em;margin-bottom:10px;">
            橘色=有效偵測　灰色=覆蓋率不足（&lt;{COVERAGE_THRESHOLD:.0%}）
        </p>
        <div id="chart-rainsound" class="chart-container"></div>
    </div>

    <div class="chart-section">
        <h2>🏫 NTUAS 台大大氣觀測站 - 逐時降水量</h2>
        <div id="chart-ntuas" class="chart-container"></div>
    </div>

    <div class="chart-section">
        <h2>🏛️ CODiS 中央氣象局 - 逐時降水量</h2>
        <div id="chart-codis" class="chart-container"></div>
    </div>

    <!-- 數據表格 -->
    <div class="chart-section">
        <h2>📋 逐時數據一覽表</h2>
        <table>
            <thead>
                <tr>
                    <th>時段</th>
                    <th>RainSound（滴）</th>
                    <th>覆蓋率</th>
                    <th>估計雨量（mm）</th>
                    <th>NTUAS（mm）</th>
                    <th>CODiS（mm）</th>
                </tr>
            </thead>
            <tbody id="data-table"></tbody>
        </table>
    </div>

    <p class="footer">
        rain-report v2 ｜ 帶通 1–6 kHz ｜ 自適應閾值 (k={ADAPTIVE_K}) ｜ 覆蓋率門檻 {COVERAGE_THRESHOLD:.0%}
    </p>
</div>

<script>
const data = {data_json};

const darkLayout = {{
    paper_bgcolor: 'rgba(0,0,0,0)',
    plot_bgcolor: 'rgba(0,0,0,0)',
    font: {{ color: '#ccc' }},
    xaxis: {{ gridcolor: 'rgba(255,255,255,0.05)' }},
    yaxis: {{ gridcolor: 'rgba(255,255,255,0.05)' }},
    margin: {{ t: 40, b: 50, l: 60, r: 60 }},
}};
const config = {{ responsive: true, displayModeBar: true }};

// 統一時間標籤 0-23
const hourLabels = data.hours.map(h => String(h).padStart(2, '0') + ':00–' + String(h+1).padStart(2,'0') + ':00');
const shortLabels = data.hours.map(h => String(h).padStart(2, '0') + ':00');

// === 三源疊合圖 ===
function renderCombined() {{
    // RainSound 有效與不足分開標示
    const rsValid = data.rainsound.counts.map((c, i) => data.rainsound.insufficient[i] ? null : c);
    
    const traceRS = {{
        x: shortLabels,
        y: rsValid,
        type: 'bar',
        name: 'RainSound（雨滴數）',
        marker: {{ color: 'rgba(255,112,67,0.5)' }},
        yaxis: 'y2'
    }};
    
    // 校正後估計值
    const traceEst = {{
        x: shortLabels,
        y: data.rainsound.estimated_mm,
        type: 'scatter',
        mode: 'lines+markers',
        name: 'RainSound 估計（mm）',
        line: {{ color: '#FF9800', width: 2, dash: 'dash' }},
        marker: {{ size: 5 }},
        connectgaps: false
    }};
    
    const traceNTU = {{
        x: shortLabels,
        y: data.ntuas.rainfall,
        type: 'scatter',
        mode: 'lines+markers',
        name: 'NTUAS（mm）',
        line: {{ color: '#4CAF50', width: 2.5 }},
        marker: {{ size: 7 }},
        connectgaps: true
    }};
    const traceCODiS = {{
        x: shortLabels,
        y: data.codis.rainfall,
        type: 'scatter',
        mode: 'lines+markers',
        name: 'CODiS（mm）',
        line: {{ color: '#2196F3', width: 2.5 }},
        marker: {{ size: 7, symbol: 'square' }},
        connectgaps: true
    }};

    const layout = {{
        ...darkLayout,
        height: 480,
        yaxis: {{ ...darkLayout.yaxis, title: '降水量（mm）', side: 'left' }},
        yaxis2: {{ title: '雨滴數（滴）', overlaying: 'y', side: 'right', gridcolor: 'rgba(255,255,255,0.03)' }},
        legend: {{ x: 0.01, y: 0.99, bgcolor: 'rgba(0,0,0,0.6)' }},
        barmode: 'overlay'
    }};

    Plotly.newPlot('chart-combined', [traceRS, traceEst, traceNTU, traceCODiS], layout, config);
}}

// === 校正散佈圖 ===
function renderScatter() {{
    const pairs = [];
    for (let i = 0; i < 24; i++) {{
        const c = data.rainsound.counts[i];
        const insuf = data.rainsound.insufficient[i];
        const ntu = data.ntuas.rainfall[i];
        const cod = data.codis.rainfall[i];
        if (c !== null && !insuf) {{
            if (ntu !== null) pairs.push({{x: c, y: ntu, src: 'NTUAS'}});
            if (cod !== null) pairs.push({{x: c, y: cod, src: 'CODiS'}});
        }}
    }}
    
    const ntuPairs = pairs.filter(p => p.src === 'NTUAS');
    const codPairs = pairs.filter(p => p.src === 'CODiS');
    
    const traces = [];
    if (ntuPairs.length > 0) {{
        traces.push({{
            x: ntuPairs.map(p => p.x),
            y: ntuPairs.map(p => p.y),
            type: 'scatter',
            mode: 'markers',
            name: 'vs NTUAS',
            marker: {{ color: '#4CAF50', size: 10, opacity: 0.7 }}
        }});
    }}
    if (codPairs.length > 0) {{
        traces.push({{
            x: codPairs.map(p => p.x),
            y: codPairs.map(p => p.y),
            type: 'scatter',
            mode: 'markers',
            name: 'vs CODiS',
            marker: {{ color: '#2196F3', size: 10, symbol: 'square', opacity: 0.7 }}
        }});
    }}
    
    // 迴歸線
    const cal = data.stats.calibration;
    if (cal && cal.slope !== undefined) {{
        const allX = pairs.map(p => p.x);
        const xMin = 0;
        const xMax = Math.max(...allX) * 1.1;
        traces.push({{
            x: [xMin, xMax],
            y: [cal.slope * xMin + cal.intercept, cal.slope * xMax + cal.intercept],
            type: 'scatter',
            mode: 'lines',
            name: `迴歸線 (R²=${{cal.r_squared.toFixed(3)}})`,
            line: {{ color: '#FFC107', width: 2, dash: 'dash' }}
        }});
    }}
    
    const layout = {{
        ...darkLayout,
        height: 400,
        xaxis: {{ ...darkLayout.xaxis, title: '雨滴數（滴/小時）' }},
        yaxis: {{ ...darkLayout.yaxis, title: '降水量（mm）' }},
        legend: {{ x: 0.01, y: 0.99, bgcolor: 'rgba(0,0,0,0.6)' }},
    }};
    
    Plotly.newPlot('chart-scatter', traces, layout, config);
}}

// === RainSound 圖（含覆蓋率標記）===
function renderRainSound() {{
    const colors = data.rainsound.counts.map((c, i) => 
        data.rainsound.insufficient[i] ? 'rgba(150,150,150,0.4)' : 'rgba(255,112,67,0.7)'
    );
    const borders = data.rainsound.counts.map((c, i) => 
        data.rainsound.insufficient[i] ? '#999' : '#FF7043'
    );
    
    // 將 insufficient 時段顯示為 0（但灰色）
    const displayCounts = data.rainsound.counts.map((c, i) => {{
        if (data.rainsound.insufficient[i]) return 0;
        return c !== null ? c : 0;
    }});
    
    const trace = {{
        x: shortLabels,
        y: displayCounts,
        type: 'bar',
        marker: {{ color: colors, line: {{ color: borders, width: 1 }} }},
        name: '雨滴數',
        hovertemplate: data.rainsound.counts.map((c, i) => {{
            if (data.rainsound.insufficient[i]) {{
                return `%{{x}}<br>覆蓋率: ${{(data.rainsound.coverage[i]*100).toFixed(1)}}%<br><b>資料不足</b><extra></extra>`;
            }}
            return `%{{x}}<br>雨滴數: ${{c}}<br>覆蓋率: ${{(data.rainsound.coverage[i]*100).toFixed(1)}}%<extra></extra>`;
        }})
    }};
    const layout = {{
        ...darkLayout,
        height: 300,
        xaxis: {{ ...darkLayout.xaxis, title: '時間' }},
        yaxis: {{ ...darkLayout.yaxis, title: '雨滴數（滴/小時）' }},
    }};
    Plotly.newPlot('chart-rainsound', [trace], layout, config);
}}

// === NTUAS 圖 ===
function renderNTUAS() {{
    const trace = {{
        x: shortLabels,
        y: data.ntuas.rainfall,
        type: 'scatter',
        mode: 'lines+markers',
        fill: 'tozeroy',
        line: {{ color: '#4CAF50', width: 2 }},
        fillcolor: 'rgba(76,175,80,0.2)',
        connectgaps: true,
        name: '降水量'
    }};
    const layout = {{
        ...darkLayout,
        height: 300,
        xaxis: {{ ...darkLayout.xaxis, title: '時間' }},
        yaxis: {{ ...darkLayout.yaxis, title: '降水量（mm）' }},
    }};
    Plotly.newPlot('chart-ntuas', [trace], layout, config);
}}

// === CODiS 圖 ===
function renderCODiS() {{
    const trace = {{
        x: shortLabels,
        y: data.codis.rainfall,
        type: 'scatter',
        mode: 'lines+markers',
        fill: 'tozeroy',
        line: {{ color: '#2196F3', width: 2 }},
        fillcolor: 'rgba(33,150,243,0.2)',
        connectgaps: true,
        name: '降水量'
    }};
    const layout = {{
        ...darkLayout,
        height: 300,
        xaxis: {{ ...darkLayout.xaxis, title: '時間' }},
        yaxis: {{ ...darkLayout.yaxis, title: '降水量（mm）' }},
    }};
    Plotly.newPlot('chart-codis', [trace], layout, config);
}}

// === 數據表格 ===
function renderTable() {{
    const tbody = document.getElementById('data-table');
    for (let i = 0; i < 24; i++) {{
        const h = data.hours[i];
        const rs = data.rainsound.counts[i];
        const insuf = data.rainsound.insufficient[i];
        const cov = data.rainsound.coverage[i];
        const est = data.rainsound.estimated_mm[i];
        const ntu = data.ntuas.rainfall[i];
        const codis = data.codis.rainfall[i];

        const tr = document.createElement('tr');
        if (insuf) tr.classList.add('insufficient');
        
        const timeStr = String(h).padStart(2,'0') + ':00–' + String(h+1).padStart(2,'0') + ':00';
        const rsStr = insuf ? '⚠ 不足' : (rs !== null ? rs.toLocaleString() : '—');
        const covStr = (cov * 100).toFixed(0) + '%';
        const estStr = est !== null ? est.toFixed(2) : '—';
        const ntuStr = ntu !== null ? ntu.toFixed(1) : '—';
        const codisStr = codis !== null ? (codis === 0.05 ? 'T' : codis.toFixed(1)) : '—';

        tr.innerHTML = `
            <td>${{timeStr}}</td>
            <td>${{rsStr}}</td>
            <td>${{covStr}}</td>
            <td>${{estStr}}</td>
            <td>${{ntuStr}}</td>
            <td>${{codisStr}}</td>
        `;
        tbody.appendChild(tr);
    }}
}}

// 初始化
renderCombined();
renderScatter();
renderRainSound();
renderNTUAS();
renderCODiS();
renderTable();
</script>
</body>
</html>"""

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html)


# ============================================================
# CLI 主程式
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description='聲學雨量計分析報告產生器 v2',
        usage='python rain_report.py YYYYMMDD/'
    )
    parser.add_argument(
        'date_folder',
        help='日期資料夾路徑（格式為 YYYYMMDD/）'
    )
    parser.add_argument(
        '--threshold', type=float, default=0.05,
        help='波峰偵測基礎閾值（預設 0.05，自適應模式下為下限）'
    )
    parser.add_argument(
        '--min-distance', type=float, default=5,
        help='最小波峰間距 ms（預設 5）'
    )
    parser.add_argument(
        '--no-adaptive', action='store_true',
        help='停用自適應閾值，使用固定 threshold'
    )

    args = parser.parse_args()

    # 解析資料夾路徑
    folder = args.date_folder.rstrip('/').rstrip('\\')
    if not os.path.isdir(folder):
        print(f"錯誤：資料夾 '{folder}' 不存在。")
        sys.exit(1)

    # 從資料夾名稱提取日期
    date_str = os.path.basename(folder)
    if not (len(date_str) == 8 and date_str.isdigit()):
        print(f"警告：資料夾名稱 '{date_str}' 不符合 YYYYMMDD 格式，將嘗試繼續。")

    print(f"{'='*43}")
    print(f"  聲學雨量計分析報告 v2 - {date_str}")
    print(f"  自適應閾值：{'停用' if args.no_adaptive else f'啟用 (k={ADAPTIVE_K})'}")
    print(f"  覆蓋率門檻：{COVERAGE_THRESHOLD:.0%}")
    print(f"{'='*43}")

    # 確認子資料夾
    rainsound_folder = os.path.join(folder, "RainSound")
    ntuas_folder = os.path.join(folder, "NTUAS")
    codis_folder = os.path.join(folder, "CODIS")

    # === 解析 RainSound ===
    print(f"\n[1/4] RainSound 聲學雨量計")
    if os.path.isdir(rainsound_folder):
        rainsound_data = parse_rainsound(rainsound_folder, date_str,
                                         height_threshold=args.threshold,
                                         min_distance_ms=args.min_distance)
    else:
        print(f"  [!] 資料夾不存在：{rainsound_folder}")
        rainsound_data = [{
            "hour": h, "drop_count": None, "avg_amplitude": None,
            "duration_sec": None, "coverage_ratio": 0.0,
            "effective_threshold": None, "noise_floor": None, "insufficient": True,
        } for h in range(24)]

    # === 解析 NTUAS ===
    print(f"\n[2/4] NTUAS 台大大氣觀測站")
    if os.path.isdir(ntuas_folder):
        ntuas_data = parse_ntuas(ntuas_folder, date_str)
    else:
        print(f"  [!] 資料夾不存在：{ntuas_folder}")
        ntuas_data = [{"hour": h, "rainfall_mm": None} for h in range(24)]

    # === 解析 CODiS ===
    print(f"\n[3/4] CODiS 中央氣象局")
    if os.path.isdir(codis_folder):
        codis_data = parse_codis(codis_folder, date_str)
    else:
        print(f"  [!] 資料夾不存在：{codis_folder}")

    # === 統計分析 ===
    print(f"\n[4/4] 統計分析")
    stats = compute_statistics(rainsound_data, ntuas_data, codis_data)
    
    # 印出相關性結果
    corr = stats.get("correlation", {})
    if "rs_vs_ntuas" in corr:
        c = corr["rs_vs_ntuas"]
        print(f"  RainSound vs NTUAS: Pearson r={c['pearson_r']:.4f} (p={c['pearson_p']:.4f}), "
              f"Spearman rho={c['spearman_r']:.4f}")
    if "rs_vs_codis" in corr:
        c = corr["rs_vs_codis"]
        print(f"  RainSound vs CODiS: Pearson r={c['pearson_r']:.4f} (p={c['pearson_p']:.4f}), "
              f"Spearman rho={c['spearman_r']:.4f}")
    if "ntuas_vs_codis" in corr:
        c = corr["ntuas_vs_codis"]
        print(f"  NTUAS vs CODiS:     Pearson r={c['pearson_r']:.4f} (p={c['pearson_p']:.4f})")
    
    cal = stats.get("calibration", {})
    if cal.get("slope") is not None:
        print(f"  校正公式: {cal['formula']} (R2={cal['r_squared']:.4f})")
    
    print(f"  有效時段: {stats['summary']['valid_hours']}/24 小時")

    # === 輸出 JSON ===
    print(f"\n[輸出] 儲存 JSON 檔案...")

    rs_json_path = os.path.join(folder, "rainsound.json")
    with open(rs_json_path, 'w', encoding='utf-8') as f:
        json.dump(rainsound_data, f, ensure_ascii=False, indent=2)
    print(f"  OK {rs_json_path}")

    ntu_json_path = os.path.join(folder, "ntuas.json")
    with open(ntu_json_path, 'w', encoding='utf-8') as f:
        json.dump(ntuas_data, f, ensure_ascii=False, indent=2)
    print(f"  OK {ntu_json_path}")

    codis_json_path = os.path.join(folder, "codis.json")
    with open(codis_json_path, 'w', encoding='utf-8') as f:
        json.dump(codis_data, f, ensure_ascii=False, indent=2)
    print(f"  OK {codis_json_path}")

    stats_json_path = os.path.join(folder, "stats.json")
    with open(stats_json_path, 'w', encoding='utf-8') as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(f"  OK {stats_json_path}")

    # === 產生 HTML 報告 ===
    print(f"\n[輸出] 產生 HTML 報告...")
    html_path = os.path.join(folder, "report.html")
    generate_html_report(date_str, rainsound_data, ntuas_data, codis_data, stats, html_path)
    print(f"  OK {html_path}")

    print(f"\n{'='*43}")
    print(f"  完成！報告位於：{html_path}")
    print(f"{'='*43}")


if __name__ == "__main__":
    main()
