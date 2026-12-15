"""Analyzes exported NeuralAIProfiler CSV/JSON files and prints performance metrics."""

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List

import numpy as np


def analyze_csv(csv_path: Path) -> Dict:
    frame_times: List[float] = []
    ai_costs: List[float] = []
    cls_costs: List[float] = []
    ext_costs: List[float] = []
    infer_lats: List[float] = []
    queue_delays: List[float] = []
    last_fallbacks = 0
    rows = 0

    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows += 1
            ft = float(row["total_frame_ms"])
            if ft > 0.0:
                frame_times.append(ft)
            ai_costs.append(float(row["main_thread_ai_ms"]))
            cls_costs.append(float(row["classical_planning_ms"]))
            ext_costs.append(float(row["feature_extraction_ms"]))
            inf = float(row["openvino_inference_latency_ms"])
            if inf > 0.0:
                infer_lats.append(inf)
            qd = float(row["inference_queue_delay_ms"])
            if qd > 0.0:
                queue_delays.append(qd)
            last_fallbacks = int(float(row["fallback_count"]))

    ft_arr = np.asarray(frame_times, dtype=np.float64) if frame_times else np.zeros((1,))
    avg_ft = float(np.mean(ft_arr))
    p50_ft = float(np.percentile(ft_arr, 50))
    p95_ft = float(np.percentile(ft_arr, 95))
    p99_ft = float(np.percentile(ft_arr, 99))

    avg_fps = 1000.0 / avg_ft if avg_ft > 0.0 else 0.0
    one_pct_low_fps = 1000.0 / p99_ft if p99_ft > 0.0 else 0.0

    inf_arr = np.asarray(infer_lats, dtype=np.float64) if infer_lats else np.zeros((1,))
    return {
        "csv": str(csv_path),
        "frames": rows,
        "avg_fps": avg_fps,
        "avg_frame_time_ms": avg_ft,
        "p50_frame_time_ms": p50_ft,
        "p95_frame_time_ms": p95_ft,
        "p99_frame_time_ms": p99_ft,
        "one_percent_low_fps": one_pct_low_fps,
        "avg_inference_latency_ms": float(np.mean(inf_arr)),
        "p95_inference_latency_ms": float(np.percentile(inf_arr, 95)),
        "avg_main_thread_ai_cost_ms": float(np.mean(ai_costs)) if ai_costs else 0.0,
        "avg_classical_planning_ms": float(np.mean(cls_costs)) if cls_costs else 0.0,
        "avg_feature_extraction_ms": float(np.mean(ext_costs)) if ext_costs else 0.0,
        "fallback_events": last_fallbacks,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze AnimalKart NeuralAIProfiler outputs.")
    parser.add_argument("--input-dir", type=Path, required=True,
                        help="Directory containing profile_*.csv and summary_*.json files.")
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    summaries = []
    for json_path in sorted(args.input_dir.rglob("summary_*.json")):
        with open(json_path, "r", encoding="utf-8") as jf:
            data = json.load(jf)
            data["summary_file"] = str(json_path)
            summaries.append(data)

    csv_reports = [analyze_csv(p) for p in sorted(args.input_dir.rglob("profile_*.csv"))]

    report = {"summaries": summaries, "csv_analysis": csv_reports}
    print(json.dumps(report, indent=2))
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as of:
            json.dump(report, of, indent=2)


if __name__ == "__main__":
    main()
