#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
threshold_search.py — 最佳閾值搜尋工具

針對有 NTUAS 實測資料的日期，測試不同 threshold 值，
找出使 Pearson r 最高（或 RMSE 最低）的最佳閾值。

用法：
    python threshold_search.py YYYYMMDD/
    python threshold_search.py YYYYMMDD/ --min 0.01 --max 0.15 --steps 30
"""

import argparse
import json
import os
import sys
import numpy as np

# 匯入主程式的函數
from rain_report import (
    parse_rainsound, parse_ntuas, COVERAGE_THRESHOLD
)
from scipy.stats import pearsonr


def evaluate_threshold(folder_path, date_str, threshold, min_distance_ms=5):
    """用指定 threshold 跑一次 RainSound 分析，回傳與 NTUAS 的比較指標。"""
    rainsound_folder = os.path.join(folder_path, "RainSound")
    ntuas_folder = os.path.join(folder_path, "NTUAS")

    if not os.path.isdir(rainsound_folder) or not os.path.isdir(ntuas_folder):
        return None

    # 靜音模式：暫時壓制 print
    import builtins
    _print = builtins.print
    builtins.print = lambda *a, **kw: None
    try:
        rs_data = parse_rainsound(rainsound_folder, date_str,
                                   height_threshold=threshold,
                                   min_distance_ms=min_distance_ms)
        ntu_data = parse_ntuas(ntuas_folder, date_str)
    finally:
        builtins.print = _print

    # 配對有效時段
    drops = []
    rain_mm = []
    for i in range(24):
        rs = rs_data[i]
        ntu = ntu_data[i]
        if (rs["drop_count"] is not None
                and not rs.get("insufficient", False)
                and ntu["rainfall_mm"] is not None):
            drops.append(rs["drop_count"])
            rain_mm.append(ntu["rainfall_mm"])

    if len(drops) < 3:
        return None

    drops_arr = np.array(drops, dtype=float)
    rain_arr = np.array(rain_mm, dtype=float)

    # 相關性
    if np.std(drops_arr) > 0 and np.std(rain_arr) > 0:
        r, p = pearsonr(drops_arr, rain_arr)
    else:
        r, p = 0.0, 1.0

    # 線性迴歸
    if np.std(drops_arr) > 0:
        slope, intercept = np.polyfit(drops_arr, rain_arr, 1)
        predicted = slope * drops_arr + intercept
        rmse = float(np.sqrt(np.mean((rain_arr - predicted) ** 2)))
        ss_res = np.sum((rain_arr - predicted) ** 2)
        ss_tot = np.sum((rain_arr - np.mean(rain_arr)) ** 2)
        r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else 0
    else:
        slope, intercept, rmse, r_squared = 0, 0, float('inf'), 0

    # 降雨時段的偵測率（NTUAS > 0 的時段，RainSound 是否偵測到 drops > 0）
    rain_hours = sum(1 for m in rain_mm if m > 0)
    detected_hours = sum(1 for d, m in zip(drops, rain_mm) if m > 0 and d > 0)

    # 無雨時段的誤報率（NTUAS == 0 的時段，RainSound 偵測到 drops > 0）
    dry_hours = sum(1 for m in rain_mm if m == 0)
    false_alarm_hours = sum(1 for d, m in zip(drops, rain_mm) if m == 0 and d > 0)

    total_drops = sum(drops)

    return {
        "threshold": threshold,
        "pearson_r": round(r, 6),
        "pearson_p": round(p, 8),
        "r_squared": round(r_squared, 6),
        "rmse": round(rmse, 4),
        "slope": round(slope, 8),
        "intercept": round(intercept, 4),
        "n_pairs": len(drops),
        "total_drops": total_drops,
        "rain_hours": rain_hours,
        "detected_hours": detected_hours,
        "dry_hours": dry_hours,
        "false_alarms": false_alarm_hours,
        "detection_rate": round(detected_hours / rain_hours, 3) if rain_hours > 0 else None,
        "false_alarm_rate": round(false_alarm_hours / dry_hours, 3) if dry_hours > 0 else None,
    }


def main():
    parser = argparse.ArgumentParser(
        description='最佳閾值搜尋工具',
        usage='python threshold_search.py YYYYMMDD/'
    )
    parser.add_argument('date_folder', help='日期資料夾路徑')
    parser.add_argument('--min', type=float, default=0.005, help='搜尋下限（預設 0.005）')
    parser.add_argument('--max', type=float, default=0.15, help='搜尋上限（預設 0.15）')
    parser.add_argument('--steps', type=int, default=30, help='搜尋步數（預設 30）')
    parser.add_argument('--min-distance', type=float, default=5, help='波峰最小間距 ms')
    parser.add_argument('--output', type=str, default=None, help='輸出 JSON 檔案路徑')

    args = parser.parse_args()

    folder = args.date_folder.rstrip('/').rstrip('\\')
    if not os.path.isdir(folder):
        print(f"錯誤：資料夾 '{folder}' 不存在。")
        sys.exit(1)

    date_str = os.path.basename(folder)
    thresholds = np.linspace(args.min, args.max, args.steps)

    print(f"{'='*65}")
    print(f"  閾值搜尋 — {date_str}")
    print(f"  範圍：{args.min:.4f} ~ {args.max:.4f}，共 {args.steps} 步")
    print(f"{'='*65}")

    results = []
    for i, th in enumerate(thresholds):
        sys.stdout.write(f"\r  [{i+1}/{args.steps}] threshold={th:.4f} ... ")
        sys.stdout.flush()
        r = evaluate_threshold(folder, date_str, th, args.min_distance)
        if r:
            results.append(r)
    print()

    if not results:
        print("錯誤：無法產生任何有效結果。")
        sys.exit(1)

    # 排序方式：Pearson r 最高
    best_r = max(results, key=lambda x: x["pearson_r"])
    # RMSE 最低
    best_rmse = min(results, key=lambda x: x["rmse"])
    # 綜合評分：r 高 + 誤報低 + 偵測率高
    def score(x):
        dr = x["detection_rate"] if x["detection_rate"] is not None else 0
        fa = x["false_alarm_rate"] if x["false_alarm_rate"] is not None else 1
        return x["pearson_r"] * 0.4 + x["r_squared"] * 0.3 + dr * 0.2 + (1 - fa) * 0.1
    best_score = max(results, key=score)

    # 輸出表格
    print(f"\n{'─'*100}")
    print(f"{'threshold':>10} {'pearson_r':>10} {'R²':>8} {'RMSE':>8} {'drops':>8} "
          f"{'偵測率':>8} {'誤報率':>8} {'slope':>12} {'intercept':>10}")
    print(f"{'─'*100}")

    for r in results:
        dr = f"{r['detection_rate']:.0%}" if r['detection_rate'] is not None else "N/A"
        fa = f"{r['false_alarm_rate']:.0%}" if r['false_alarm_rate'] is not None else "N/A"
        marker = ""
        if r["threshold"] == best_r["threshold"]:
            marker += " ← 最高r"
        if r["threshold"] == best_rmse["threshold"]:
            marker += " ← 最低RMSE"
        if r["threshold"] == best_score["threshold"]:
            marker += " ← 最佳綜合"
        print(f"{r['threshold']:>10.4f} {r['pearson_r']:>10.4f} {r['r_squared']:>8.4f} "
              f"{r['rmse']:>8.4f} {r['total_drops']:>8} {dr:>8} {fa:>8} "
              f"{r['slope']:>12.6f} {r['intercept']:>10.4f}{marker}")

    print(f"{'─'*100}")

    print(f"\n📊 最佳結果：")
    print(f"  最高 Pearson r：threshold = {best_r['threshold']:.4f} → r = {best_r['pearson_r']:.4f}")
    print(f"  最低 RMSE：     threshold = {best_rmse['threshold']:.4f} → RMSE = {best_rmse['rmse']:.4f}")
    print(f"  最佳綜合：      threshold = {best_score['threshold']:.4f} → "
          f"r={best_score['pearson_r']:.4f}, R²={best_score['r_squared']:.4f}, "
          f"偵測={best_score['detection_rate']}, 誤報={best_score['false_alarm_rate']}")

    # 輸出 JSON
    output_path = args.output or os.path.join(folder, "threshold_search.json")
    output_data = {
        "date": date_str,
        "search_range": {"min": args.min, "max": args.max, "steps": args.steps},
        "best": {
            "highest_r": best_r,
            "lowest_rmse": best_rmse,
            "best_overall": best_score,
        },
        "all_results": results,
    }
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)
    print(f"\n  結果已存至：{output_path}")


if __name__ == "__main__":
    main()
