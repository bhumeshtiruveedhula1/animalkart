# Trained OpenVINO Policy Models Directory

Place exported and converted OpenVINO IR models here for runtime loading:

- `racing_policy.xml`, `racing_policy.bin`, `racing_policy_metadata.json`
- `soccer_policy.xml`, `soccer_policy.bin`, `soccer_policy_metadata.json`
- `battle_policy.xml`, `battle_policy.bin`, `battle_policy_metadata.json`

Trained weights and synthetic XML/BIN files are **not** pre-generated in this repository. Generate them from real recorded imitation telemetry using the pipeline in `tools/neural_ai/`.
