# AnimalKart Neural AI Data Directory

This folder stores runtime configuration, feature schema documentation, and compiled OpenVINO IR models loaded by `AnimalKart::NeuralAI::NeuralAIManager`.

## Files
- `config.json`: Central neural AI execution mode, OpenVINO device (`CPU` / `GPU` / `AUTO`), decision frequency (`decision_frequency_hz`), staleness guard (`maximum_prediction_age_ms`), precision hint (`FP32` / `FP16` / `INT8`), telemetry toggle, and profiling toggle.
- `feature_schema.json`: Canonical 48-float numerical input schema (`schema_version = 1`) shared identically between `src/ai/neural/feature_extractor.cpp` and `tools/neural_ai/`.
- `models/`: Place trained OpenVINO IR `.xml`, `.bin`, and `*_metadata.json` artifacts here.

## Safe Fallback Behavior
- If `animalkart_openvino.dll` (or OpenVINO Runtime DLLs) or the trained model files under `data/ai/models/` are absent, AnimalKart launches normally and runs the verified classical opponent AI (`SkiddingAI`, `SoccerAI`, `BattleAI`) without crashing or claiming neural inference is active.
