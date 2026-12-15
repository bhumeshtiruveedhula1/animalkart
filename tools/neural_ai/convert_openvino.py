"""Converts exported ONNX policy models into OpenVINO IR XML/BIN + runtime metadata JSON."""

import argparse
import hashlib
import json
from pathlib import Path

import openvino as ov

from model import NUM_FEATURES, NUM_NAV_CLASSES, POLICY_NAMES, SCHEMA_VERSION


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert AnimalKart ONNX policy to OpenVINO IR.")
    parser.add_argument("--policy", choices=POLICY_NAMES, required=True)
    parser.add_argument("--onnx-path", type=Path, required=True)
    parser.add_argument("--export-meta", type=Path, required=True,
                        help="JSON metadata written by export_model.py")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--fp16", action="store_true",
                        help="Compress OpenVINO IR weights to FP16 (FP32 baseline when omitted).")
    parser.add_argument("--model-version", type=str, default="1.0.0")
    args = parser.parse_args()

    with open(args.export_meta, "r", encoding="utf-8") as f:
        meta = json.load(f)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    xml_path = args.output_dir / f"{args.policy}_policy.xml"
    bin_path = args.output_dir / f"{args.policy}_policy.bin"
    meta_out_path = args.output_dir / f"{args.policy}_policy_metadata.json"

    ov_model = ov.convert_model(str(args.onnx_path))
    ov.save_model(ov_model, str(xml_path), compress_to_fp16=args.fp16)

    runtime_meta = {
        "model_id": f"{args.policy}_policy",
        "model_version": args.model_version,
        "feature_schema_version": SCHEMA_VERSION,
        "input_tensor_name": meta.get("input_tensor_name", "features"),
        "input_tensor_shape": ["batch", NUM_FEATURES],
        "input_feature_dim": NUM_FEATURES,
        "nav_output_tensor_name": meta.get("nav_output_tensor_name", "nav_logits"),
        "speed_output_tensor_name": meta.get("speed_output_tensor_name", "speed_pred"),
        "output_tensor_names": ["nav_logits", "speed_pred"],
        "output_tensor_shapes": [["batch", NUM_NAV_CLASSES], ["batch", 1]],
        "nav_output_dim": NUM_NAV_CLASSES,
        "speed_output_dim": 1,
        "precision": "FP16" if args.fp16 else "FP32",
        "feature_mean": meta["feature_mean"],
        "feature_std": meta["feature_std"],
        "training_config": meta.get("training_config", {}),
        "checksum_sha256": sha256_file(bin_path),
    }

    with open(meta_out_path, "w", encoding="utf-8") as mf:
        json.dump(runtime_meta, mf, indent=2, default=str)

    print(f"Converted OpenVINO IR: {xml_path} + {bin_path} -> metadata: {meta_out_path}")


if __name__ == "__main__":
    main()
