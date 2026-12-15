"""Offline microbenchmark for compiled OpenVINO IR policy latency and throughput."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import openvino as ov

from model import NUM_FEATURES


def benchmark_model(
    xml_path: Path,
    device: str,
    batch_sizes,
    warmup_iters: int,
    measure_iters: int,
):
    core = ov.Core()
    avail = core.available_devices
    if device not in avail and not any(d.startswith(device) for d in avail):
        raise RuntimeError(f"Requested OpenVINO device '{device}' not in available devices: {avail}")

    results = []
    for bs in batch_sizes:
        model = core.read_model(str(xml_path))
        model.reshape({model.inputs[0].any_name: [bs, NUM_FEATURES]})
        compiled = core.compile_model(model, device, {"PERFORMANCE_HINT": "LATENCY"})
        req = compiled.create_infer_request()
        dummy = np.random.randn(bs, NUM_FEATURES).astype(np.float32)

        for _ in range(warmup_iters):
            req.infer({0: dummy})

        latencies_ms = []
        for _ in range(measure_iters):
            t0 = time.perf_counter()
            req.infer({0: dummy})
            t1 = time.perf_counter()
            latencies_ms.append((t1 - t0) * 1000.0)

        arr = np.asarray(latencies_ms, dtype=np.float64)
        mean_ms = float(np.mean(arr))
        results.append({
            "batch_size": bs,
            "device": device,
            "mean_ms": mean_ms,
            "p50_ms": float(np.percentile(arr, 50)),
            "p95_ms": float(np.percentile(arr, 95)),
            "p99_ms": float(np.percentile(arr, 99)),
            "opponents_per_sec": (bs * 1000.0 / mean_ms) if mean_ms > 0.0 else 0.0,
        })
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark AnimalKart OpenVINO IR inference.")
    parser.add_argument("--model-xml", type=Path, required=True)
    parser.add_argument("--device", type=str, default="CPU")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 4, 8, 12])
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--iters", type=int, default=500)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    res = benchmark_model(args.model_xml, args.device, args.batch_sizes, args.warmup, args.iters)
    print(json.dumps(res, indent=2))
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
