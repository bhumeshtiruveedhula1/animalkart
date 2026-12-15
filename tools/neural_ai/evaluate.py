"""Evaluates trained AnimalKart policy checkpoints on validation and unseen-track test splits."""

import argparse
import json
from pathlib import Path
from typing import Dict

import numpy as np
import torch

from model import (
    CLASSICAL_FALLBACK_CLASS,
    NUM_CANDIDATES,
    NUM_NAV_CLASSES,
    POLICY_NAMES,
    build_policy_model,
    mask_invalid_candidate_logits,
)


def evaluate_split(model: torch.nn.Module, npz_path: Path, mean: np.ndarray, std: np.ndarray, device: torch.device) -> Dict:
    data = np.load(npz_path)
    n = len(data["features"])
    if n == 0:
        return {"sample_count": 0}

    x = np.clip(((data["features"] - mean) / std).astype(np.float32), -10.0, 10.0)
    feats = torch.from_numpy(x).to(device)
    cand_valid = torch.from_numpy(data["candidate_valid"].astype(np.float32)).to(device)
    nav_label = data["nav_label"].astype(np.int64)
    spd_target = data["speed_target"].astype(np.float32).reshape(-1)
    spd_valid = data["speed_valid"].astype(np.float32).reshape(-1) > 0.5

    model.eval()
    with torch.no_grad():
        raw_logits, spd_pred = model(feats)
        masked_logits = mask_invalid_candidate_logits(raw_logits, cand_valid)

    raw_preds = raw_logits.argmax(dim=1).cpu().numpy()
    masked_preds = masked_logits.argmax(dim=1).cpu().numpy()
    spd_out = spd_pred.cpu().numpy().reshape(-1)
    cand_v_np = data["candidate_valid"]

    # Invalid candidate rate on unmasked vs masked logits
    raw_invalid = sum(
        1 for i, c in enumerate(raw_preds)
        if c < NUM_CANDIDATES and cand_v_np[i, c] <= 0.5
    )
    masked_invalid = sum(
        1 for i, c in enumerate(masked_preds)
        if c < NUM_CANDIDATES and cand_v_np[i, c] <= 0.5
    )

    per_class = {}
    for cls in range(NUM_NAV_CLASSES):
        tp = int(np.sum((masked_preds == cls) & (nav_label == cls)))
        fp = int(np.sum((masked_preds == cls) & (nav_label != cls)))
        fn = int(np.sum((masked_preds != cls) & (nav_label == cls)))
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        per_class[str(cls)] = {
            "support": int(np.sum(nav_label == cls)),
            "precision": precision,
            "recall": recall,
        }

    spd_mae = float(np.mean(np.abs(spd_out[spd_valid] - spd_target[spd_valid]))) if np.any(spd_valid) else None
    spd_rmse = float(np.sqrt(np.mean((spd_out[spd_valid] - spd_target[spd_valid]) ** 2))) if np.any(spd_valid) else None

    return {
        "sample_count": int(n),
        "navigation_accuracy": float(np.mean(masked_preds == nav_label)),
        "per_class": per_class,
        "fallback_prediction_frequency": float(np.mean(masked_preds == CLASSICAL_FALLBACK_CLASS)),
        "unmasked_invalid_candidate_frequency": float(raw_invalid / n),
        "masked_invalid_candidate_frequency": float(masked_invalid / n),
        "speed_mae": spd_mae,
        "speed_rmse": spd_rmse,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate AnimalKart neural policy checkpoint.")
    parser.add_argument("--policy", choices=POLICY_NAMES, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device)
    model = build_policy_model(args.policy).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    mean = np.asarray(ckpt["feature_mean"], dtype=np.float32)
    std = np.asarray(ckpt["feature_std"], dtype=np.float32)

    results = {}
    for split in ("val", "test"):
        p = args.dataset_dir / f"{args.policy}_{split}.npz"
        if p.exists():
            results[split] = evaluate_split(model, p, mean, std, device)

    print(json.dumps(results, indent=2))
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
