"""Exports trained PyTorch policy checkpoints to ONNX with dynamic batch size [N, 48]."""

import argparse
import json
from pathlib import Path

import onnx
import torch

from model import NUM_FEATURES, NUM_NAV_CLASSES, POLICY_NAMES, SCHEMA_VERSION, build_policy_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Export AnimalKart PyTorch checkpoint to ONNX.")
    parser.add_argument("--policy", choices=POLICY_NAMES, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-onnx", type=Path, required=True)
    parser.add_argument("--opset", type=int, default=14)
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    model = build_policy_model(args.policy)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    dummy_input = torch.zeros((1, NUM_FEATURES), dtype=torch.float32)
    args.output_onnx.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        model,
        dummy_input,
        str(args.output_onnx),
        export_params=True,
        opset_version=args.opset,
        do_constant_folding=True,
        input_names=["features"],
        output_names=["nav_logits", "speed_pred"],
        dynamic_axes={
            "features": {0: "batch"},
            "nav_logits": {0: "batch"},
            "speed_pred": {0: "batch"},
        },
    )

    onnx_model = onnx.load(str(args.output_onnx))
    onnx.checker.check_model(onnx_model)

    meta_template = {
        "model_id": f"{args.policy}_policy",
        "model_version": "1.0.0",
        "feature_schema_version": SCHEMA_VERSION,
        "input_tensor_name": "features",
        "input_tensor_shape": ["batch", NUM_FEATURES],
        "input_feature_dim": NUM_FEATURES,
        "nav_output_tensor_name": "nav_logits",
        "speed_output_tensor_name": "speed_pred",
        "output_tensor_names": ["nav_logits", "speed_pred"],
        "output_tensor_shapes": [["batch", NUM_NAV_CLASSES], ["batch", 1]],
        "nav_output_dim": NUM_NAV_CLASSES,
        "speed_output_dim": 1,
        "feature_mean": ckpt["feature_mean"],
        "feature_std": ckpt["feature_std"],
        "training_config": ckpt.get("training_config", {}),
    }
    meta_path = args.output_onnx.with_name(f"{args.policy}_policy_export_meta.json")
    with open(meta_path, "w", encoding="utf-8") as mf:
        json.dump(meta_template, mf, indent=2, default=str)

    print(f"Exported and verified ONNX model -> {args.output_onnx} (meta: {meta_path})")


if __name__ == "__main__":
    main()
