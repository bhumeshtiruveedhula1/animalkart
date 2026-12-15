"""Prepares track- and race-grouped imitation-learning datasets with feature normalization."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from model import NUM_CANDIDATES, NUM_FEATURES, NUM_NAV_CLASSES, POLICY_NAMES, SCHEMA_VERSION


def is_valid_finite_record(rec: Dict, expected_policy: str) -> bool:
    if str(rec.get("policy", "")).lower() != expected_policy:
        return False
    if rec.get("schema_version") != SCHEMA_VERSION or not rec.get("training_label_valid", False):
        return False
    feats = rec.get("features")
    valids = rec.get("candidate_validity")
    label = rec.get("expert_nav_label")
    if not isinstance(feats, list) or len(feats) != NUM_FEATURES:
        return False
    if not isinstance(valids, list) or len(valids) != NUM_CANDIDATES:
        return False
    if not isinstance(label, int) or label < 0 or label >= NUM_NAV_CLASSES:
        return False
    if any((not math.isfinite(float(x))) for x in feats):
        return False
    if any((not math.isfinite(float(v))) for v in valids):
        return False
    if label < NUM_CANDIDATES and float(valids[label]) <= 0.5:
        return False
    spd = float(rec.get("expert_speed_target", 1.0))
    if not math.isfinite(spd):
        return False
    return True


def split_groups_by_track_and_race(
    records: List[Dict],
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    """Splits strictly by complete tracks first (unseen tracks for test when multiple tracks exist),
    otherwise by complete race_id, NEVER splitting consecutive simulation frames."""
    rng = np.random.default_rng(seed)
    by_track: Dict[str, List[Dict]] = defaultdict(list)
    for r in records:
        by_track[str(r.get("track_id", "unknown"))].append(r)

    tracks = sorted(by_track.keys())
    train_recs: List[Dict] = []
    val_recs: List[Dict] = []
    test_recs: List[Dict] = []

    if len(tracks) >= 3:
        perm = rng.permutation(len(tracks))
        shuffled_tracks = [tracks[i] for i in perm]
        n_test = max(1, int(round(len(tracks) * test_ratio)))
        n_val = max(1, int(round(len(tracks) * val_ratio)))
        if n_test + n_val >= len(tracks):
            n_val = 1
            n_test = 1
        test_tracks = set(shuffled_tracks[:n_test])
        val_tracks = set(shuffled_tracks[n_test:n_test + n_val])
        for t, items in by_track.items():
            if t in test_tracks:
                test_recs.extend(items)
            elif t in val_tracks:
                val_recs.extend(items)
            else:
                train_recs.extend(items)
        return train_recs, val_recs, test_recs

    # Fallback when fewer than 3 tracks recorded: group strictly by complete race_id
    by_race: Dict[str, List[Dict]] = defaultdict(list)
    for r in records:
        by_race[str(r.get("race_id", "race_0"))].append(r)
    races = sorted(by_race.keys())
    perm = rng.permutation(len(races))
    shuffled_races = [races[i] for i in perm]
    n_test = max(1, int(round(len(races) * test_ratio))) if len(races) >= 3 else 0
    n_val = max(1, int(round(len(races) * val_ratio))) if len(races) >= 2 else 0
    test_races = set(shuffled_races[:n_test])
    val_races = set(shuffled_races[n_test:n_test + n_val])
    for rid, items in by_race.items():
        if rid in test_races:
            test_recs.extend(items)
        elif rid in val_races:
            val_recs.extend(items)
        else:
            train_recs.extend(items)
    return train_recs, val_recs, test_recs


def records_to_arrays(records: List[Dict]) -> Dict[str, np.ndarray]:
    if not records:
        return {
            "features": np.zeros((0, NUM_FEATURES), dtype=np.float32),
            "candidate_valid": np.zeros((0, NUM_CANDIDATES), dtype=np.float32),
            "nav_label": np.zeros((0,), dtype=np.int64),
            "speed_target": np.zeros((0, 1), dtype=np.float32),
            "speed_valid": np.zeros((0, 1), dtype=np.float32),
        }
    feats = np.asarray([r["features"] for r in records], dtype=np.float32)
    cval = np.asarray([r["candidate_validity"] for r in records], dtype=np.float32)
    nav = np.asarray([r["expert_nav_label"] for r in records], dtype=np.int64)
    spd = np.asarray([[float(r.get("expert_speed_target", 1.0))] for r in records], dtype=np.float32)
    spd_v = np.asarray([[1.0 if r.get("expert_speed_valid", False) else 0.0] for r in records], dtype=np.float32)
    return {
        "features": feats,
        "candidate_valid": cval,
        "nav_label": nav,
        "speed_target": spd,
        "speed_valid": spd_v,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare train/val/test NPZ datasets for AnimalKart policies.")
    parser.add_argument("--policy", choices=POLICY_NAMES, required=True)
    parser.add_argument("--input-jsonl", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    records: List[Dict] = []
    skipped = 0
    for path in args.input_jsonl:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                rec = json.loads(s)
                if is_valid_finite_record(rec, args.policy):
                    records.append(rec)
                else:
                    skipped += 1

    if not records:
        raise RuntimeError(f"No valid records found for policy '{args.policy}'. Skipped {skipped}.")

    train_recs, val_recs, test_recs = split_groups_by_track_and_race(
        records, args.val_ratio, args.test_ratio, args.seed)

    train_arr = records_to_arrays(train_recs)
    val_arr = records_to_arrays(val_recs)
    test_arr = records_to_arrays(test_recs)

    # Compute per-feature normalization on training split only to avoid leakage
    mean = train_arr["features"].mean(axis=0).astype(np.float32)
    std = train_arr["features"].std(axis=0).astype(np.float32)
    std = np.where(std < 1e-4, 1.0, std).astype(np.float32)

    # Compute inverse-frequency class weights for class imbalance handling
    counts = np.bincount(train_arr["nav_label"], minlength=NUM_NAV_CLASSES).astype(np.float32)
    total = float(counts.sum())
    class_weights = np.where(counts > 0, total / (NUM_NAV_CLASSES * counts), 1.0).astype(np.float32)
    class_weights = np.clip(class_weights, 0.25, 10.0)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for split_name, arr in (("train", train_arr), ("val", val_arr), ("test", test_arr)):
        np.savez_compressed(
            args.output_dir / f"{args.policy}_{split_name}.npz",
            features=arr["features"],
            candidate_valid=arr["candidate_valid"],
            nav_label=arr["nav_label"],
            speed_target=arr["speed_target"],
            speed_valid=arr["speed_valid"],
        )

    stats = {
        "policy": args.policy,
        "schema_version": SCHEMA_VERSION,
        "num_features": NUM_FEATURES,
        "train_count": len(train_recs),
        "val_count": len(val_recs),
        "test_count": len(test_recs),
        "skipped_count": skipped,
        "class_counts": counts.tolist(),
        "class_weights": class_weights.tolist(),
        "feature_mean": mean.tolist(),
        "feature_std": std.tolist(),
        "train_tracks": sorted({str(r.get("track_id", "")) for r in train_recs}),
        "val_tracks": sorted({str(r.get("track_id", "")) for r in val_recs}),
        "test_tracks": sorted({str(r.get("track_id", "")) for r in test_recs}),
    }
    stats_path = args.output_dir / f"{args.policy}_stats.json"
    with open(stats_path, "w", encoding="utf-8") as sf:
        json.dump(stats, sf, indent=2)
    print(f"Prepared {args.policy} dataset -> {args.output_dir} (stats: {stats_path})")


if __name__ == "__main__":
    main()
