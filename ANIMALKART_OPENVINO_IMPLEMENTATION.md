# AnimalKart — Intel OpenVINO Hybrid Neural AI Implementation

This document details the complete source-level implementation of the Intel OpenVINO hybrid neural opponent AI subsystem in **AnimalKart** (`C:\Users\bhumeshjyothi\RacingGameLab\stk-code-1.5-custom`).

> **Execution Status Notice:**
> - **Source Code & Scripts:** IMPLEMENTED
> - **Compilation (`animalkart.exe`, `animalkart_openvino.dll`):** NOT EXECUTED
> - **Telemetry Collection, Training, Export & Quantization:** NOT EXECUTED (trained `.xml`/`.bin` models do not yet exist)
> - **Testing, Inference & Benchmarking:** NOT EXECUTED
> - **Validation Status:** Requires CMake/MSVC compilation, OpenVINO Runtime SDK installation, dataset collection, PyTorch training, OpenVINO IR conversion, and runtime profiling measurements.

---

## 1. Complete Implemented Architecture

```text
Real-Time Game Environment (World / DriveGraph / ArenaGraph / Bullet Physics)
            |
Game-State Feature Extraction (src/ai/neural/feature_extractor.cpp)
            |
Normalized Numerical Features (48 floats: 16 common + 16 mode + 16 candidates)
            |
Immutable State Snapshot (OpponentSnapshot)
            |
Asynchronous Inference Scheduler (src/ai/neural/inference_scheduler.cpp)
            |
Multi-Opponent Input Tensor [N, 48] per PolicyId (Racing / Soccer / Battle)
            |
Dynamic OpenVINO Backend Proxy -> animalkart_openvino.dll (ov::Core / CompiledModel / InferRequest)
            |
Compiled Neural Policy (FP32 / FP16 / INT8 IR)
            |
Neural Decision Output (nav_logits [N, 5], speed_pred [N, 1])
            |
Decision Validation (src/ai/neural/decision_validator.cpp)
            |
Hybrid Opponent Controller (SkiddingAI / SoccerAI / BattleAI)
            |
KartControl (steer, accel, brake, skid, nitro, fire, rescue)
            |
Bullet Physics (Physics::update -> STKDynamicsWorld::stepSimulation)
```

All safety-critical subsystems remain classical and authoritative: emergency crash avoidance (`SkiddingAI::checkCrashes`), off-road recovery, stuck rescue (`RescueAnimation`), item collection and hazard avoidance (`handleItemCollectionAndAvoidance`), nitro/zipper logic, drifting FSM (`canSkid`/`setSteering`), and arena navmesh pathfinding (`ArenaAI::updateAimingPosition`).

---

## 2. Newly Created Files

### C++ Neural AI Subsystem (`src/ai/neural/`)
- `src/ai/neural/neural_types.hpp` — Core enums (`ExecutionMode`, `PolicyId`, `PrecisionMode`, `FallbackReason`), `NavigationCandidate`, `OpponentSnapshot`, `PolicyPrediction`, `ValidatedDecision`, `ModelMetadata`, `TelemetryRecord`.
- `src/ai/neural/feature_schema.hpp` — Canonical schema constants (`AK_FEATURE_SCHEMA_VERSION = 1`, `AK_NUM_FEATURES = 48`, `AK_NUM_CANDIDATES = 4`, `AK_NUM_NAV_CLASSES = 5`), enum indices, clamping and finiteness guards.
- `src/ai/neural/neural_ai_config.hpp`, `src/ai/neural/neural_ai_config.cpp` — Self-contained recursive-descent JSON parser, configuration loader (`data/ai/config.json`), and CLI override parser (`--neural-ai-config`, `--neural-ai-mode`, `--neural-ai-device`, `--neural-ai-hz`, `--neural-ai-telemetry`, `--neural-ai-profile`).
- `src/ai/neural/inference_backend.hpp` — Abstract backend interface (`InferenceBackend`).
- `src/ai/neural/openvino_backend.hpp` — Versioned C ABI (`AK_OV_ABI_VERSION = 1`, `AKOvApiTable`) and `DynamicOpenVINOBackend` class declaration.
- `src/ai/neural/openvino_dynamic_loader.cpp` — Cross-platform dynamic loader (`LoadLibraryExW` / `dlopen`) allowing `animalkart.exe` to start normally in classical mode if `animalkart_openvino.dll` or OpenVINO runtime DLLs are missing.
- `src/ai/neural/openvino_backend.cpp` — OpenVINO C++ Runtime DLL implementation (`ov::Core`, `ov::Model`, `ov::CompiledModel`, `ov::InferRequest`, `ov::Tensor`, dynamic batch reshape `[-1, 48]`, `start_async()`/`wait()`, device fallback, optional model caching).
- `src/ai/neural/feature_extractor.hpp`, `src/ai/neural/feature_extractor.cpp` — Extracts immutable 48-float `OpponentSnapshot` + 4 bounded navigation candidates for Racing, Soccer, and Battle modes, plus expert target matching.
- `src/ai/neural/inference_scheduler.hpp`, `src/ai/neural/inference_scheduler.cpp` — Dedicated worker thread, latest-state replacement map per `(PolicyId, kart_id)`, bounded batching, decision-frequency throttling, race-generation / kart-elimination pruning, and synchronous evaluation path.
- `src/ai/neural/racing_policy.hpp`, `src/ai/neural/racing_policy.cpp` — Racing metadata loader, feature normalizer, and masked softmax prediction decoder.
- `src/ai/neural/soccer_policy.hpp`, `src/ai/neural/soccer_policy.cpp` — Soccer metadata loader, normalizer, and decoder.
- `src/ai/neural/battle_policy.hpp`, `src/ai/neural/battle_policy.cpp` — Battle metadata loader, normalizer, and decoder.
- `src/ai/neural/decision_validator.hpp`, `src/ai/neural/decision_validator.cpp` — Centralized NaN/Inf, shape, schema, kart ID, race generation, prediction age, candidate mask, speed bounds, and safety-override validator with rate-limited fallback logging.
- `src/ai/neural/telemetry_recorder.hpp`, `src/ai/neural/telemetry_recorder.cpp` — Buffered background-writer JSONL telemetry recorder (`telemetry_enabled = false` by default).
- `src/ai/neural/neural_ai_profiler.hpp`, `src/ai/neural/neural_ai_profiler.cpp` — Monotonic frame/AI/inference/physics/render profiler exporting CSV + JSON reports.
- `src/ai/neural/neural_ai_manager.hpp`, `src/ai/neural/neural_ai_manager.cpp` — Top-level lifecycle singleton coordinating config, OpenVINO backend, policies, scheduler, validator, telemetry, and profiler.

### Runtime Data & Configuration (`data/ai/`)
- `data/ai/config.json` — Default neural runtime configuration.
- `data/ai/feature_schema.json` — Canonical 48-feature schema specification (`schema_version: 1`).
- `data/ai/README.md` — Data configuration documentation.
- `data/ai/models/README.md` — Target directory guide for trained IR artifacts.

### Offline Python & Packaging Tools (`tools/neural_ai/`)
- `tools/neural_ai/requirements.txt`
- `tools/neural_ai/model.py`
- `tools/neural_ai/collect_dataset.py`
- `tools/neural_ai/prepare_dataset.py`
- `tools/neural_ai/train.py`
- `tools/neural_ai/evaluate.py`
- `tools/neural_ai/export_model.py`
- `tools/neural_ai/convert_openvino.py`
- `tools/neural_ai/quantize_model.py`
- `tools/neural_ai/benchmark_inference.py`
- `tools/neural_ai/benchmark_game.py`
- `tools/neural_ai/analyze_benchmarks.py`
- `tools/neural_ai/package_runtime.ps1`
- `tools/neural_ai/README.md`

---

## 3. Modified Existing Files

- `CMakeLists.txt` — Added `option(ENABLE_OPENVINO_AI "Enable OpenVINO neural opponent AI" OFF)`, excluded `src/ai/neural/openvino_backend.cpp` from `STK_SOURCES`, added `animalkart_openvino` shared library target linked to `openvino::runtime` (`find_package(OpenVINO REQUIRED COMPONENTS Runtime)`), and guarded missing non-Windows install targets.
- `sources.cmake` — Updated header comment timestamp trigger for globbing `src/ai/neural/*`.
- `src/main.cpp` — Initializes `NeuralAIManager::create()` before `handleCmdLine()` (allowing CLI overrides to be consumed cleanly before unknown-flag rejection) and invokes `NeuralAIManager::destroy()` in `cleanSuperTuxKart()`.
- `src/main_loop.cpp` — Added `beginFrame()`, rendering timing (`addRenderingTimeMs()`), and `endFrame()` around `MainLoop::run()`.
- `src/modes/world.cpp` — Integrated `onRaceStart()`, `onRaceEnd()` (in `World::reset(true)` and `World::~World()`), `onKartEliminated()`, and physics step timing (`addPhysicsTimeMs()`).
- `src/karts/controller/skidding_ai.hpp`, `src/karts/controller/skidding_ai.cpp` — Integrated `RacingPolicy`, inexpensive candidate extraction, asynchronous/synchronous target replacement, scheduled classical caching (`CLASSICAL_SCHEDULED`), shadow validation, bounded speed recommendation (`setSlowdown`), and imitation telemetry capture.
- `src/karts/controller/soccer_ai.cpp` — Integrated `SoccerPolicy` tactical objective selection in `SoccerAI::findTarget()` with `ArenaGraph` navigation preserved.
- `src/karts/controller/battle_ai.hpp`, `src/karts/controller/battle_ai.cpp` — Added `BattleAI::update()` timing and integrated `BattlePolicy` tactical objective selection in `BattleAI::findTarget()`.
- `README.md` — Updated to reflect implemented neural source code vs. pending compilation, training, and validation.

---

## 4. OpenVINO Integration Points

- **Compile-Time Isolation:** `ENABLE_OPENVINO_AI` (`CMakeLists.txt`) controls whether `find_package(OpenVINO REQUIRED COMPONENTS Runtime)` runs and compiles `animalkart_openvino.dll`. When `OFF`, `animalkart.exe` compiles normally without the OpenVINO SDK.
- **Runtime Isolation:** `DynamicOpenVINOBackend` (`src/ai/neural/openvino_dynamic_loader.cpp`) loads `animalkart_openvino.dll` via `LoadLibraryExW` and resolves `ak_ov_get_api(AK_OV_ABI_VERSION, &m_api)`. Missing DLLs or SDK runtime libraries are logged once and fall back cleanly to classical AI without failing process startup.

---

## 5. Feature Schema (`schema_version = 1`, 48 `float32` inputs)

- **Indices `0..15` (Common):** `local_vel_forward`, `local_vel_lateral`, `speed_norm`, `heading_err_sin`, `heading_err_cos`, `current_steer`, `energy_norm`, `difficulty_norm`, `opp1_rel_x`, `opp1_rel_z`, `opp1_rel_speed`, `opp1_present`, `opp2_rel_x`, `opp2_rel_z`, `opp2_rel_speed`, `opp2_present`.
- **Indices `16..31` (Mode-Specific):**
  - *Racing:* center offset, width, 4-hop curvature, safe turn speed, road/kart collision flags, slipstream ready, nearest good/bad item local XY, race position, Follow-the-Leader flag/distance, powerup/skidding flags.
  - *Soccer:* ball local pos/velocity, own & opposing goal sin/cos headings, chaser/attacker role flags, closest teammate local pos/mask, score diff, own-goal threat flag, normalized time.
  - *Battle:* target relative pos/vel/presence, projectile proximity/count, nearest good/bad arena items, offensive item/shield flags, normalized lives (3-Strikes) or score (FFA), normalized time, 3-Strikes mode flag.
- **Indices `32..47` (4 Bounded Candidates x 4 floats):** `[local_x (/60m), local_z (/60m), normalized_cost, valid_mask]`.
  - Non-finite values (`NaN`/`Inf`) reject snapshot submission; normalized features are bounded in `[-4, 4]` before optional training `mean`/`std` standardization (`[-10, 10]`).

---

## 6. Neural Model Architecture (`tools/neural_ai/model.py`)

Each policy (`RacingPolicyNet`, `SoccerPolicyNet`, `BattlePolicyNet`) uses a shared backbone and two heads:
- Input: `[N, 48]` (`"features"`)
- Backbone: `Linear(48, 128) -> ReLU -> Linear(128, 64) -> ReLU -> Linear(64, 32) -> ReLU`
- Navigation Head: `Linear(32, 5)` -> `"nav_logits"` `[N, 5]` (Candidates `0..3` + Class `4 = CLASSICAL_FALLBACK`)
- Speed Head: `Linear(32, 1) -> Sigmoid -> 0.25 + 0.75 * y` -> `"speed_pred"` `[N, 1]`
- Invalid candidates are masked with `-1e9` prior to argmax in both training (`mask_invalid_candidate_logits`) and C++ decoding (`applyMaskedSoftmaxPrediction`).

---

## 7. Training Methodology (`tools/neural_ai/train.py`, `prepare_dataset.py`)

- **Expert Teacher:** Classical AnimalKart controllers (`SkiddingAI`, `SoccerAI`, `BattleAI`).
- **Causal Ordering:** Features & candidates are extracted before expert planning; labels are recorded after expert target selection (`FeatureExtractor::matchExpertTargetToCandidate`).
- **Dataset Splits:** Grouped by complete tracks (`>= 3` tracks) or complete `race_id` runs; consecutive frames are never split across train/val/test.
- **Loss:** Class-weighted `CrossEntropyLoss` for navigation + masked `SmoothL1Loss` (`speed_valid`) weighted by `speed_loss_weight` for speed.
- **Training Features:** Per-feature z-score normalization (`feature_mean`, `feature_std` fitted on train split only), early stopping, deterministic seeds, checkpoint saving, and DAgger shard support (`--append-dagger`, `--resume-checkpoint`).

---

## 8. Model Export Workflow (`export_model.py`, `convert_openvino.py`, `quantize_model.py`)

```text
PyTorch Checkpoint (*_best.pt)
  -> export_model.py (ONNX opset 14, dynamic batch [N, 48])
  -> convert_openvino.py (OpenVINO ov.convert_model + ov.save_model, FP32 or FP16, SHA-256 + *_metadata.json)
  -> [Optional] quantize_model.py (NNCF INT8 PTQ with calibration NPZ subset -> IR + metadata)
```

---

## 9. Asynchronous Inference Lifecycle (`inference_scheduler.cpp`)

1. Main thread checks decision interval (`1000 / decision_frequency_hz`, default `50 ms` / `20 Hz`).
2. `submitSnapshot()` stores an immutable numeric `OpponentSnapshot` in `m_pending_snapshots[(PolicyId, kart_id)]`, overwriting any older queued snapshot for that kart (**latest-state replacement policy**).
3. Worker thread drains pending snapshots, filters by `m_active_generation`, groups by `PolicyId`, normalizes `[N, 48]`, calls `ov::InferRequest::start_async()` + `wait()` via `animalkart_openvino.dll`, decodes masked outputs, and writes `PolicyPrediction` into `m_latest_predictions` with monotonic completion timestamp.
4. Race reset (`onRaceReset`), shutdown (`stop()`), or kart elimination (`onKartEliminated`) immediately invalidates old generations and clears queued/cached predictions. Worker threads never touch `AbstractKart*` or `World*`.

---

## 10. Multi-Opponent Batching

- Snapshots queued in the same wakeup cycle are grouped by `PolicyId::RACING`, `PolicyId::SOCCER`, and `PolicyId::BATTLE`.
- `ov_compile_policy` reshapes each compiled `ov::Model` input to dynamic batch `[-1, 48]` once during startup; `infer_batch` dynamically resizes the reused `ov::Tensor` only when `[N, 48]` changes without recompiling the model.
- Tensor rows track `items[i].kart_id` explicitly so karts eliminated mid-race never shift or misattribute outputs.
- Batching can be toggled off (`"batch_inference": false`) for A/B latency comparison.

---

## 11. Racing Controller Integration (`skidding_ai.cpp`)

- At `SkiddingAI::handleSteering()`, when `off_road`, `m_crashes.m_kart`, and `ATTACH_BOMB` checks are clear:
  - In `HYBRID_ASYNCHRONOUS` / `NEURAL_SYNCHRONOUS` (with telemetry off), if a validated `RacingPolicy` candidate is accepted, `aim_point` and `last_node` are set directly from the candidate and `findNonCrashingPoint()` is **skipped**.
  - `decision.recommended_speed_ratio` is applied safely as `std::min(m_last_base_speed_cap, ratio)` through `MaxSpeed::MS_DECREASE_AI`.
  - Downstream `handleItems()`, `handleItemCollectionAndAvoidance()`, `steerToPoint()`, `canSkid()`, and rate-limited `setSteering()` remain unchanged.

---

## 12. Football Controller Integration (`soccer_ai.cpp`)

- Integrated inside `SoccerAI::findTarget()`.
- Candidate 0 selects ball aiming (`determineBallAimingPosition()` when ball chaser), Candidate 1 selects attacking opponent ball chaser, Candidate 2 selects nearest good item, Candidate 3 selects defensive guard pivot.
- `ArenaAI::configSteering()` still computes shortest paths across `ArenaGraph` (`updateAimingPosition()`) to reach the chosen objective.

---

## 13. Battle Controller Integration (`battle_ai.cpp`)

- Integrated inside `BattleAI::findTarget()` for Three Strikes Battle and Free-for-All (`ArenaAI`).
- Candidate 0 engages closest opponent, Candidate 1 collects item, Candidate 2 collects `SpareTireAI` life recovery, Candidate 3 selects evasive clearance node.
- `ArenaGraph` navigation, difficulty targeting rules (`EASY`/`BEST`), `useItems()`, `doUTurn()`, and `gettingUnstuck()` remain fully authoritative.

---

## 14. Fallback Behavior

Every prediction passes `DecisionValidator::validate()` (`decision_validator.cpp`). Fallback to classical planning occurs immediately when:
- Any output or input is `NaN`/`Inf`, tensor dimensions/schema mismatch, or model is unloaded.
- `kart_id` or `race_generation` mismatches, or `prediction_age_ms > maximum_prediction_age_ms` (`100 ms` default).
- Selected class is `4` (`CLASSICAL_FALLBACK`), candidate mask is `0`, `graph_node < 0`, or speed is out of bounds (`[0.1, 1.5]`).
- Safety overrides are active (`off_road`, `has_crash_risk`, `has_bomb_attached`).

---

## 15. CPU and GPU Execution Configuration (`config.json` & `openvino_backend.cpp`)

- `device`: `"CPU"` (default, keeps iGPU/dGPU free for OpenGL/Vulkan rendering), `"GPU"` (e.g. Intel Arc / Iris Xe OpenVINO GPU plugin), or `"AUTO"`.
- `fallback_device`: Automatic fallback target (default `"CPU"`) if preferred device fails compilation.
- `precision`: `"FP32"` (baseline), `"FP16"` (`ov::hint::inference_precision(ov::element::f16)`), or `"INT8"` (loaded from NNCF-quantized IR).
- `inference_threads`: Sets `ov::inference_num_threads` on CPU when `> 0`.
- `model_cache_dir`: Enables `ov::cache_dir` compiled model caching.

---

## 16. Performance Instrumentation (`neural_ai_profiler.cpp` & `analyze_benchmarks.py`)

Captures per-frame CSV (`profile_<tag>.csv`) and JSON summary (`summary_<tag>.json`) metrics using `std::chrono::steady_clock`: frame time, main-thread AI cost, classical planning time, feature extraction time, queue delay, OpenVINO inference latency, completion time, physics time, rendering time, opponent count, batch size, prediction age, fallback frequency/percentage, and inference failure count. `analyze_benchmarks.py` aggregates average FPS, P50/P95/P99 frame times, 1% low FPS, inference P95, and fallback rates.

---

## 17. Windows Packaging Requirements (`package_runtime.ps1`)

Bundles `animalkart.exe`, existing 22 runtime DLLs, `data/`, `run_animalkart.bat`, `COPYING`, `CREDITS`, `README.md`, `animalkart_openvino.dll`, OpenVINO SDK runtime DLLs (`openvino.dll`, CPU/AUTO/optional GPU plugins, `tbb*.dll`, `plugins.xml` resolved from `$env:INTEL_OPENVINO_DIR`), and `data/ai/models/*` without Python or PyTorch runtime dependencies.

---

## 18. Exact Build Commands (For Later Execution)

From a Visual Studio 2022 x64 environment (`C:\Users\bhumeshjyothi\RacingGameLab\stk-code-1.5-custom`):

**A. Classical-Only Build (`ENABLE_OPENVINO_AI=OFF`):**
```powershell
cmake -B build-x86_64 -G "Visual Studio 17 2022" -A x64 -DCHECK_ASSETS=OFF -DENABLE_OPENVINO_AI=OFF
cmake --build build-x86_64 --config Release --target supertuxkart -j 8
```

**B. OpenVINO-Enabled Build (`ENABLE_OPENVINO_AI=ON`):**
```powershell
# First initialize the OpenVINO C++ SDK environment, e.g.: & "<OPENVINO_SDK>\setupvars.ps1"
cmake -B build-x86_64 -G "Visual Studio 17 2022" -A x64 -DCHECK_ASSETS=OFF -DENABLE_OPENVINO_AI=ON
cmake --build build-x86_64 --config Release --target supertuxkart animalkart_openvino -j 8
```

---

## 19. Exact Telemetry Collection Commands (For Later Execution)

```powershell
# Enable buffered telemetry recording during automated racing or gameplay:
.\build-x86_64\bin\Release\animalkart.exe --neural-ai-mode=classical --neural-ai-telemetry --track=olivermath --numkarts=8 --profile-laps=3

# Index telemetry shards:
python tools/neural_ai/collect_dataset.py --output-dir datasets/raw
```

---

## 20. Exact Training and Conversion Commands (For Later Execution)

```powershell
# 1. Prepare track/race-grouped datasets:
python tools/neural_ai/prepare_dataset.py --policy racing --input-jsonl datasets/raw/expert_racing.jsonl --output-dir datasets/prepared

# 2. Train PyTorch model:
python tools/neural_ai/train.py --policy racing --dataset-dir datasets/prepared --output-dir checkpoints --epochs 50 --batch-size 256

# 3. Evaluate on unseen val/test tracks:
python tools/neural_ai/evaluate.py --policy racing --checkpoint checkpoints/racing_best.pt --dataset-dir datasets/prepared --output-json checkpoints/racing_eval.json

# 4. Export ONNX -> Convert OpenVINO IR (FP32 baseline):
python tools/neural_ai/export_model.py --policy racing --checkpoint checkpoints/racing_best.pt --output-onnx exports/racing_policy.onnx
python tools/neural_ai/convert_openvino.py --policy racing --onnx-path exports/racing_policy.onnx --export-meta exports/racing_policy_export_meta.json --output-dir data/ai/models

# 5. Optional INT8 quantization:
python tools/neural_ai/quantize_model.py --policy racing --fp32-xml data/ai/models/racing_policy.xml --metadata-json data/ai/models/racing_policy_metadata.json --calibration-npz datasets/prepared/racing_val.npz --output-dir data/ai/models
```

---

## 21. Exact Benchmarking Commands (For Later Execution)

```powershell
# Offline OpenVINO microbenchmark:
python tools/neural_ai/benchmark_inference.py --model-xml data/ai/models/racing_policy.xml --device CPU --batch-sizes 1 4 8 12 --output-json benchmarks/infer_cpu.json

# End-to-end game mode comparison (A: Classical, B: Scheduled, C: Sync, D: Async):
python tools/neural_ai/benchmark_game.py --exe build-x86_64/bin/Release/animalkart.exe --base-config data/ai/config.json --output-dir benchmarks/game --modes A B C D --device CPU --hz 20 --track olivermath --karts 8 --laps 2

# Compute FPS, P50/P95/P99 frame times, 1% low FPS, and fallback metrics:
python tools/neural_ai/analyze_benchmarks.py --input-dir benchmarks/game --output-json benchmarks/summary_report.json
```

---

## 22. Known Limitations

1. **Tactical Scope:** Neural models replace high-level candidate target selection (`RacingPolicy`, `SoccerPolicy`, `BattlePolicy`) and bounded racing speed ratio; emergency crash avoidance, item usage heuristics, drifting state transitions, rescue, and `ArenaGraph` shortest-path expansion remain classical.
2. **Untrained Models Until Pipeline Runs:** Because no fabricated weights are shipped in `data/ai/models/`, runtime behavior remains 100% classical until imitation telemetry is collected and models are trained/converted.
3. **Speed Head Integration:** Speed prediction (`speed_pred`) applies only inside `SkiddingAI` where `MaxSpeed::MS_DECREASE_AI` bounds velocity safely below the difficulty cap; Soccer and Battle modes retain turn-radius speed control (`ArenaAI::configSpeed`).

---

## 23. Outstanding Dependencies and Generated Artifacts

- **Build-Time / Runtime SDK Required for `ENABLE_OPENVINO_AI=ON`:** Official Intel OpenVINO C++ Runtime Toolkit (`OpenVINO_DIR` / `INTEL_OPENVINO_DIR`) matching Windows x64 MSVC 2022.
- **Offline Training Dependencies (Not Required at Runtime):** Python `>= 3.9` with `tools/neural_ai/requirements.txt` (`numpy`, `torch`, `onnx`, `onnxscript`, `openvino`, `nncf`).
- **Artifacts Requiring Generation:**
  - `build-x86_64/bin/Release/animalkart.exe` (rebuilt with new neural C++ sources)
  - `build-x86_64/bin/Release/animalkart_openvino.dll`
  - `data/ai/models/{racing,soccer,battle}_policy.{xml,bin}` and `*_metadata.json`
  - Telemetry datasets (`datasets/`) and benchmark measurements (`benchmarks/`)
