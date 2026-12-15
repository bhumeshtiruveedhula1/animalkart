"""PyTorch imitation-learning trainer for AnimalKart Racing, Soccer, and Battle policies."""

import argparse
import json
import random
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from model import (
    CLASSICAL_FALLBACK_CLASS,
    NUM_CANDIDATES,
    NUM_FEATURES,
    NUM_NAV_CLASSES,
    POLICY_NAMES,
    SCHEMA_VERSION,
    build_policy_model,
    mask_invalid_candidate_logits,
)


def set_reproducible_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_npz_split(
    npz_path: Path,
    mean: np.ndarray,
    std: np.ndarray,
) -> TensorDataset:
    data = np.load(npz_path)
    x = ((data["features"] - mean) / std).astype(np.float32)
    x = np.clip(x, -10.0, 10.0)
    return TensorDataset(
        torch.from_numpy(x),
        torch.from_numpy(data["candidate_valid"].astype(np.float32)),
        torch.from_numpy(data["nav_label"].astype(np.int64)),
        torch.from_numpy(data["speed_target"].astype(np.float32)),
        torch.from_numpy(data["speed_valid"].astype(np.float32)),
    )


def compute_masked_speed_loss(
    speed_pred: torch.Tensor,
    speed_target: torch.Tensor,
    speed_valid: torch.Tensor,
    loss_fn: nn.SmoothL1Loss,
) -> torch.Tensor:
    per_elem = loss_fn(speed_pred, speed_target)
    masked = per_elem * speed_valid
    denom = torch.clamp(speed_valid.sum(), min=1.0)
    return masked.sum() / denom


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    nav_loss_fn: nn.CrossEntropyLoss,
    speed_loss_fn: nn.SmoothL1Loss,
    speed_loss_weight: float,
    device: torch.device,
    optimizer: torch.optim.Optimizer = None,
) -> Dict[str, float]:
    is_train = optimizer is not None
    model.train(mode=is_train)

    total_loss = 0.0
    total_nav_loss = 0.0
    total_spd_loss = 0.0
    total_correct = 0
    total_count = 0

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for feats, cand_valid, nav_lbl, spd_tgt, spd_vld in loader:
            feats = feats.to(device)
            cand_valid = cand_valid.to(device)
            nav_lbl = nav_lbl.to(device)
            spd_tgt = spd_tgt.to(device)
            spd_vld = spd_vld.to(device)

            if is_train:
                optimizer.zero_grad()

            nav_logits, spd_pred = model(feats)
            masked_logits = mask_invalid_candidate_logits(nav_logits, cand_valid)
            l_nav = nav_loss_fn(masked_logits, nav_lbl)
            l_spd = compute_masked_speed_loss(spd_pred, spd_tgt, spd_vld, speed_loss_fn)
            loss = l_nav + speed_loss_weight * l_spd

            if is_train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                optimizer.step()

            bs = feats.size(0)
            total_loss += float(loss.item()) * bs
            total_nav_loss += float(l_nav.item()) * bs
            total_spd_loss += float(l_spd.item()) * bs
            preds = masked_logits.argmax(dim=1)
            total_correct += int((preds == nav_lbl).sum().item())
            total_count += bs

    denom = max(1, total_count)
    return {
        "loss": total_loss / denom,
        "nav_loss": total_nav_loss / denom,
        "speed_loss": total_spd_loss / denom,
        "accuracy": total_correct / denom,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train an AnimalKart imitation-learning policy.")
    parser.add_argument("--policy", choices=POLICY_NAMES, required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--speed-loss-weight", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--resume-checkpoint", type=Path, default=None,
                        help="Optional checkpoint for DAgger refinement training.")
    args = parser.parse_args()

    set_reproducible_seed(args.seed)
    device = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available()) or args.device == "cuda"
        else "cpu"
    )

    stats_path = args.dataset_dir / f"{args.policy}_stats.json"
    with open(stats_path, "r", encoding="utf-8") as sf:
        stats = json.load(sf)

    mean = np.asarray(stats["feature_mean"], dtype=np.float32)
    std = np.asarray(stats["feature_std"], dtype=np.float32)
    class_weights = torch.tensor(stats["class_weights"], dtype=torch.float32, device=device)

    train_ds = load_npz_split(args.dataset_dir / f"{args.policy}_train.npz", mean, std)
    val_ds = load_npz_split(args.dataset_dir / f"{args.policy}_val.npz", mean, std)
    if len(train_ds) == 0:
        raise RuntimeError(f"Training split for '{args.policy}' is empty.")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False) if len(val_ds) > 0 else None

    model = build_policy_model(args.policy).to(device)
    if args.resume_checkpoint is not None:
        ckpt = torch.load(args.resume_checkpoint, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])

    nav_loss_fn = nn.CrossEntropyLoss(weight=class_weights)
    speed_loss_fn = nn.SmoothL1Loss(reduction="none")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")
    no_improve_epochs = 0
    history = []
    ckpt_path = args.output_dir / f"{args.policy}_best.pt"

    for epoch in range(1, args.epochs + 1):
        tr = run_epoch(model, train_loader, nav_loss_fn, speed_loss_fn, args.speed_loss_weight, device, optimizer)
        va = run_epoch(model, val_loader, nav_loss_fn, speed_loss_fn, args.speed_loss_weight, device, None) if val_loader else tr
        scheduler.step(va["loss"])

        record = {"epoch": epoch, "train": tr, "val": va}
        history.append(record)
        print(
            f"[Epoch {epoch:03d}] train_loss={tr['loss']:.4f} train_acc={tr['accuracy']:.4f} "
            f"val_loss={va['loss']:.4f} val_acc={va['accuracy']:.4f}"
        )

        if va["loss"] < best_val_loss - 1e-5:
            best_val_loss = va["loss"]
            no_improve_epochs = 0
            torch.save({
                "policy": args.policy,
                "schema_version": SCHEMA_VERSION,
                "num_features": NUM_FEATURES,
                "num_nav_classes": NUM_NAV_CLASSES,
                "model_state_dict": model.state_dict(),
                "feature_mean": mean.tolist(),
                "feature_std": std.tolist(),
                "training_config": vars(args),
                "best_val_metrics": va,
            }, ckpt_path)
        else:
            no_improve_epochs += 1
            if no_improve_epochs >= args.patience:
                print(f"Early stopping triggered after {epoch} epochs.")
                break

    summary_path = args.output_dir / f"{args.policy}_training_summary.json"
    with open(summary_path, "w", encoding="utf-8") as out_f:
        json.dump({
            "policy": args.policy,
            "schema_version": SCHEMA_VERSION,
            "best_val_loss": best_val_loss,
            "checkpoint": str(ckpt_path),
            "history": history,
        }, out_f, indent=2, default=str)


if __name__ == "__main__":
    main()
