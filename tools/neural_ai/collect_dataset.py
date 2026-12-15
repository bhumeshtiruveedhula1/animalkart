"""Organizes recorded imitation-learning JSONL telemetry files into indexed datasets."""

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

from model import NUM_CANDIDATES, NUM_FEATURES, NUM_NAV_CLASSES, SCHEMA_VERSION


def default_telemetry_dirs() -> List[Path]:
    dirs: List[Path] = []
    appdata = Path.home() / "AppData" / "Roaming" / "supertuxkart" / "config-0.10" / "neural_telemetry"
    if appdata.exists():
        dirs.append(appdata)
    return dirs


def validate_record(rec: Dict) -> bool:
    if rec.get("schema_version") != SCHEMA_VERSION:
        return False
    if not rec.get("training_label_valid", False):
        return False
    feats = rec.get("features")
    if not isinstance(feats, list) or len(feats) != NUM_FEATURES:
        return False
    validity = rec.get("candidate_validity")
    if not isinstance(validity, list) or len(validity) != NUM_CANDIDATES:
        return False
    label = rec.get("expert_nav_label")
    if not isinstance(label, int) or label < 0 or label >= NUM_NAV_CLASSES:
        return False
    if label < NUM_CANDIDATES and float(validity[label]) <= 0.5:
        return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect and index AnimalKart imitation-learning telemetry.")
    parser.add_argument("--input-dir", type=Path, nargs="*", default=None,
                        help="Directories containing telemetry_*.jsonl files.")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="Destination directory for curated policy telemetry shards.")
    parser.add_argument("--append-dagger", action="store_true",
                        help="Tag collected records as DAgger/hard-state refinement shards instead of overwriting.")
    args = parser.parse_args()

    input_dirs = args.input_dir if args.input_dir else default_telemetry_dirs()
    if not input_dirs:
        raise FileNotFoundError("No input telemetry directories provided or found in default STK user dir.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    shard_prefix = "dagger_" if args.append_dagger else "expert_"

    per_policy_handles = {}
    stats = defaultdict(lambda: {"total_lines": 0, "valid_records": 0, "dropped_records": 0, "races": set()})

    try:
        for d in input_dirs:
            if not d.exists():
                continue
            for jsonl_path in sorted(d.glob("*.jsonl")):
                with open(jsonl_path, "r", encoding="utf-8") as fin:
                    for raw_line in fin:
                        line = raw_line.strip()
                        if not line:
                            continue
                        try:
                            rec = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        policy = str(rec.get("policy", "")).lower()
                        if policy not in ("racing", "soccer", "battle"):
                            continue
                        stats[policy]["total_lines"] += 1
                        if not validate_record(rec):
                            stats[policy]["dropped_records"] += 1
                            continue

                        if policy not in per_policy_handles:
                            out_file = args.output_dir / f"{shard_prefix}{policy}.jsonl"
                            mode = "a" if args.append_dagger and out_file.exists() else "w"
                            per_policy_handles[policy] = open(out_file, mode, encoding="utf-8")
                        per_policy_handles[policy].write(json.dumps(rec) + "\n")
                        stats[policy]["valid_records"] += 1
                        stats[policy]["races"].add(str(rec.get("race_id", "")))
    finally:
        for h in per_policy_handles.values():
            h.close()

    manifest = {
        policy: {
            "total_lines": v["total_lines"],
            "valid_records": v["valid_records"],
            "dropped_records": v["dropped_records"],
            "unique_races": len(v["races"]),
            "races": sorted(v["races"]),
        }
        for policy, v in stats.items()
    }
    manifest_path = args.output_dir / "collection_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as mf:
        json.dump(manifest, mf, indent=2)
    print(f"Collection manifest written to {manifest_path}")


if __name__ == "__main__":
    main()
