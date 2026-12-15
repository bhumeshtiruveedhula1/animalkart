"""Applies optional INT8 post-training quantization using OpenVINO + NNCF."""

import argparse
import hashlib
import json
from pathlib import Path

import nncf
import numpy as np
import openvino as ov

from model import POLICY_NAMES


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Quantize OpenVINO IR policy model to INT8 with NNCF.")
    parser.add_argument("--policy", choices=POLICY_NAMES, required=True)
    parser.add_argument("--fp32-xml", type=Path, required=True)
    parser.add_argument("--metadata-json", type=Path, required=True)
    parser.add_argument("--calibration-npz", type=Path, required=True,
                        help="Representative validation/train NPZ produced by prepare_dataset.py")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--subset-size", type=int, default=300)
    args = parser.parse_args()

    with open(args.metadata_json, "r", encoding="utf-8") as mf:
        meta = json.load(mf)

    mean = np.asarray(meta["feature_mean"], dtype=np.float32)
    std = np.asarray(meta["feature_std"], dtype=np.float32)
    raw = np.load(args.calibration_npz)["features"]
    normed = np.clip(((raw - mean) / std).astype(np.float32), -10.0, 10.0)
    if len(normed) == 0:
        raise RuntimeError("Calibration dataset is empty.")

    sample_n = min(args.subset_size, len(normed))
    calib_samples = [normed[i : i + 1] for i in range(sample_n)]
    input_name = meta.get("input_tensor_name", "features")
    calib_dataset = nncf.Dataset(calib_samples, transform_func=lambda x: {input_name: x})

    core = ov.Core()
    ov_model = core.read_model(str(args.fp32_xml))
    quantized_model = nncf.quantize(
        ov_model,
        calib_dataset,
        subset_size=sample_n,
        preset=nncf.QuantizationPreset.MIXED,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_xml = args.output_dir / f"{args.policy}_policy.xml"
    out_bin = args.output_dir / f"{args.policy}_policy.bin"
    out_meta = args.output_dir / f"{args.policy}_policy_metadata.json"

    ov.save_model(quantized_model, str(out_xml))

    meta["precision"] = "INT8"
    meta["quantization_calibration_samples"] = sample_n
    meta["checksum_sha256"] = sha256_file(out_bin)
    with open(out_meta, "w", encoding="utf-8") as mf:
        json.dump(meta, mf, indent=2)

    print(f"Quantized INT8 model saved -> {out_xml} (meta: {out_meta})")


if __name__ == "__main__":
    main()
