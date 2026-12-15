"""Benchmark orchestrator comparing Modes A (Classical), B (Scheduled), C (Sync OpenVINO), D (Async OpenVINO)."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

MODE_MAP = {
    "A": ("classical", "Mode A: Original Classical AI"),
    "B": ("classical_scheduled", "Mode B: Scheduled Classical AI"),
    "C": ("neural_synchronous", "Mode C: Synchronous OpenVINO AI"),
    "D": ("hybrid_async", "Mode D: Asynchronous OpenVINO AI"),
}


def build_temp_config(base_cfg: dict, mode_value: str, device: str, hz: int, profile_dir: Path) -> dict:
    cfg = dict(base_cfg)
    cfg["enabled"] = (mode_value != "classical")
    cfg["execution_mode"] = mode_value
    cfg["device"] = device
    cfg["decision_frequency_hz"] = hz
    cfg["telemetry_enabled"] = False
    cfg["profiling_enabled"] = True
    cfg["profiler_output_dir"] = str(profile_dir)
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(description="Orchestrate AnimalKart A/B/C/D AI benchmarks.")
    parser.add_argument("--exe", type=Path, required=True, help="Path to animalkart.exe")
    parser.add_argument("--base-config", type=Path, required=True, help="Path to data/ai/config.json")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for exported profile summaries")
    parser.add_argument("--modes", nargs="+", choices=list(MODE_MAP.keys()), default=["A", "B", "C", "D"])
    parser.add_argument("--device", type=str, default="CPU")
    parser.add_argument("--hz", type=int, default=20)
    parser.add_argument("--track", type=str, default="olivermath")
    parser.add_argument("--karts", type=int, default=8)
    parser.add_argument("--laps", type=int, default=2)
    args = parser.parse_args()

    with open(args.base_config, "r", encoding="utf-8") as f:
        base_cfg = json.load(f)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        for key in args.modes:
            mode_val, desc = MODE_MAP[key]
            mode_out = args.output_dir / f"mode_{key}_{mode_val}"
            mode_out.mkdir(parents=True, exist_ok=True)
            cfg_file = tmp_path / f"config_{key}.json"
            cfg_data = build_temp_config(base_cfg, mode_val, args.device, args.hz, mode_out)
            with open(cfg_file, "w", encoding="utf-8") as cf:
                json.dump(cfg_data, cf, indent=2)

            cmd = [
                str(args.exe),
                f"--track={args.track}",
                f"--numkarts={args.karts}",
                f"--profile-laps={args.laps}",
                "--no-graphics",
                f"--neural-ai-config={cfg_file}",
            ]
            print(f"Running {desc}: {' '.join(cmd)}")
            subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
