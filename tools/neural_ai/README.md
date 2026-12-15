# AnimalKart Neural AI Offline Training, Conversion & Benchmarking Tools

Offline Python pipeline used to collect telemetry, prepare datasets, train PyTorch models, export ONNX, convert/quantize OpenVINO IR models, benchmark latency/FPS, and package the Windows distribution.

> **Runtime Note:** Neither Python nor PyTorch/ONNX/NNCF are ever required to run the compiled `animalkart.exe` game.

## Pipeline Steps
1. **Collect Imitation Telemetry:** Run AnimalKart with `telemetry_enabled: true` in `data/ai/config.json` (or `--neural-ai-telemetry`).
2. **Organize Telemetry Shards:** `python tools/neural_ai/collect_dataset.py --output-dir datasets/raw`
3. **Prepare Track/Race-Split Datasets:** `python tools/neural_ai/prepare_dataset.py --policy racing --input-jsonl datasets/raw/expert_racing.jsonl --output-dir datasets/prepared`
4. **Train Policy Model:** `python tools/neural_ai/train.py --policy racing --dataset-dir datasets/prepared --output-dir checkpoints`
5. **Evaluate:** `python tools/neural_ai/evaluate.py --policy racing --checkpoint checkpoints/racing_best.pt --dataset-dir datasets/prepared`
6. **Export ONNX:** `python tools/neural_ai/export_model.py --policy racing --checkpoint checkpoints/racing_best.pt --output-onnx exports/racing_policy.onnx`
7. **Convert to OpenVINO IR:** `python tools/neural_ai/convert_openvino.py --policy racing --onnx-path exports/racing_policy.onnx --export-meta exports/racing_policy_export_meta.json --output-dir data/ai/models`
8. **Optional INT8 Quantization:** `python tools/neural_ai/quantize_model.py --policy racing --fp32-xml data/ai/models/racing_policy.xml --metadata-json data/ai/models/racing_policy_metadata.json --calibration-npz datasets/prepared/racing_val.npz --output-dir data/ai/models`
9. **Benchmark & Analyze:** `benchmark_inference.py`, `benchmark_game.py`, `analyze_benchmarks.py`
10. **Package Portable Windows Build:** `tools/neural_ai/package_runtime.ps1`
