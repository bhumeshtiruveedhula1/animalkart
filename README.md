# AnimalKart

**Race Beyond the Ordinary.**

AnimalKart is a native 3D arcade kart racing game combining competitive racing, open-world exploration, diverse gameplay challenges and intelligent computer-controlled opponents.

Built in C++, AnimalKart brings together real-time vehicle physics, interactive environments and a hybrid neural AI architecture designed around Intel OpenVINO for efficient local inference.

`C++` · `Intel OpenVINO` · `PyTorch` · `OpenGL` · `Bullet Physics` · `Windows x64`

---

## Game Overview

AnimalKart delivers an interactive racing experience where players compete across different environments, select their preferred racers, master vehicle mechanics and participate in multiple gameplay challenges.

The game combines traditional arcade racing mechanics with a modular intelligence architecture that supports neural-assisted opponent decision-making.

## Game Modes

| Mode | Experience |
| --- | --- |
| Story Mode | Explore an interactive world and progress through racing challenges. |
| Singleplayer | Customize racers, difficulty levels and racing configurations. |
| Circuit Racing | Compete against opponents across challenging circuits. |
| Football | Control karts to pursue the ball and score goals. |
| Battle Derby | Compete in tactical arena-based challenges. |
| Follow the Leader | Survive progressive elimination while maintaining competitive positioning. |
| Grand Prix | Compete across a sequence of racing events. |

## Gameplay Features

- Multiple selectable racers and karts.
- Adjustable opponent difficulty.
- Diverse racing environments.
- Strategic power-ups and nitro boosts.
- Drifting and dynamic vehicle handling.
- Real-time collisions and vehicle physics.
- Intelligent opponent navigation.
- Story progression and competitive challenges.

## System Architecture

AnimalKart separates gameplay simulation, artificial intelligence and graphics rendering into interconnected subsystems.

```text
                             ANIMALKART
                                  |
         +------------------------+------------------------+
         |                        |                        |
   GAME SYSTEMS              AI SYSTEMS             GRAPHICS SYSTEMS
         |                        |                        |
  - Input Handling         - Feature Extraction     - 3D Rendering
  - Race Logic             - Neural Policies        - Track Geometry
  - Game Modes             - OpenVINO Inference     - Character Models
  - Progression            - AI Controller          - Lighting
  - Vehicle Physics                                 - Textures
  - Collisions                                      - Visual Effects
         |                        |                        |
         +------------------------+------------------------+
                                  |
                     REAL-TIME GAME EXPERIENCE
```

The modular architecture preserves the independence of vehicle simulation, rendering and opponent intelligence while allowing neural recommendations to influence gameplay decisions.

## Hybrid Neural Opponent Intelligence

AnimalKart's neural AI subsystem combines classical game intelligence with compact neural policies.

The architecture retains established navigation algorithms, collision avoidance, recovery mechanisms and gameplay rules while introducing learned recommendations for selected opponent decisions.

This hybrid approach allows neural intelligence to complement existing game systems rather than replacing the entire vehicle controller.

### Neural Decision Pipeline

```text
Real-Time Game Environment
            |
Game-State Feature Extraction
            |
Normalized Input Tensor
            |
Asynchronous Inference Scheduler
            |
Intel OpenVINO Runtime
            |
Neural Policy Prediction
            |
Decision Validation
            |
Hybrid Opponent Controller
            |
Vehicle Control and Physics
            |
Updated Game Environment
```

Neural recommendations are integrated through existing controller interfaces, keeping vehicle physics and game rules authoritative.

## Game-State Representation

The AI subsystem processes structured numerical information directly from the game engine.

Each opponent is represented using a 48-dimensional feature vector.

| Feature group | Dimensions |
| --- | ---: |
| Common vehicle and opponent information | 16 |
| Gameplay-specific information | 16 |
| Navigation candidate information | 16 |
| **Total** | **48** |

The feature representation incorporates vehicle movement, relative opponent positioning, navigation geometry and gameplay context. Four bounded navigation candidates provide potential movement objectives for the neural policy. This numerical representation avoids the computational overhead of processing rendered images and provides direct access to relevant game-state information.

## Neural Network Architecture

AnimalKart defines three specialized neural policy architectures:

- **RacingPolicy** — Circuit navigation and speed recommendations.
- **SoccerPolicy** — Tactical positioning and football objectives.
- **BattlePolicy** — Arena positioning and competitive navigation.

Each policy uses a compact feed-forward neural network architecture:

```text
Input Layer (48 Numerical Features)
            |
Dense Layer - 128 -> ReLU Activation
            |
Dense Layer - 64  -> ReLU Activation
            |
Dense Layer - 32  -> ReLU Activation
            |
      +-----+-----+
      |           |
Navigation     Speed
Head           Head
(5 Outputs)    (1 Output)
```

The navigation head evaluates four candidate objectives and a classical fallback option. The speed head provides a bounded target-speed recommendation for compatible racing controllers. The compact architecture is designed for latency-sensitive inference within an interactive game environment.

## Intel OpenVINO Integration

Intel OpenVINO provides the neural inference backend for AnimalKart's hybrid AI architecture. The integration is implemented through a native C++ inference subsystem with an independently loaded OpenVINO backend.

### Inference Architecture

```text
Neural Policy Model
        |
OpenVINO Model Representation
        |
Device-Specific Compilation
        |
Reusable Inference Requests
        |
Batched Opponent Features
        |
Neural Decision Outputs
```

The backend architecture supports:

- Device-specific model compilation.
- Shared compiled neural models.
- Reusable inference requests.
- Dynamic multi-opponent batching.
- CPU and compatible Intel GPU execution.
- Asynchronous inference scheduling.
- Runtime model compatibility checks.
- Classical AI fallback.

OpenVINO handles neural model execution, while the existing game engine remains responsible for simulation, physics and rendering.

### Dynamic Runtime Isolation

The OpenVINO backend is organized as a separate shared library:

`animalkart_openvino.dll`

A versioned runtime interface connects the backend to the main game executable. This separation is designed to preserve classical gameplay when the optional inference backend or required model artifacts are unavailable.

### Asynchronous AI Processing

AnimalKart separates neural inference scheduling from the main gameplay simulation:

```text
MAIN GAME THREAD                       INFERENCE WORKER

Capture Game State ------------------> Prepare Input Tensor
       |                                      |
Continue Simulation                    OpenVINO Inference
       |                                      |
Vehicle Physics  <-------------------- Completed Prediction
       |
Graphics Rendering
```

The inference scheduler processes immutable numerical snapshots rather than directly accessing mutable game objects. Completed recommendations are associated with their corresponding opponents and race states before being consumed by the gameplay controller. The architecture includes bounded scheduling, latest-state replacement and stale-prediction handling to prevent unnecessary accumulation of outdated inference requests.

### Multi-Opponent Inference

Multiple opponents can share a compiled neural policy instead of maintaining independent model instances:

```text
Opponent 1 ----+
Opponent 2 ----+
Opponent 3 ----+---> Batched Tensor [N, 48] ---> OpenVINO ---> Individual Decisions
Opponent 4 ----+
Opponent N ----+
```

The batching system groups opponents according to their gameplay policy and maintains explicit mappings between tensor rows and opponent identifiers. This design aims to reduce redundant model resources and inference-management overhead.

## Performance-Oriented Engineering

Real-time games must balance artificial intelligence, physics, game logic and graphics rendering within limited processing budgets. AnimalKart's neural subsystem is designed around the following optimization mechanisms:

| Optimization | Engineering purpose |
| --- | --- |
| Asynchronous inference | Reduce inference-related blocking of the gameplay thread. |
| Shared compiled models | Avoid redundant model initialization. |
| Multi-opponent batching | Process compatible opponent workloads together. |
| Tensor reuse | Reduce repeated memory allocation. |
| Bounded scheduling | Prevent accumulation of outdated AI requests. |
| Configurable decision frequency | Balance opponent responsiveness and computational cost. |
| Hardware-aware execution | Select suitable supported inference devices. |
| FP16 and INT8 tooling | Enable exploration of reduced-precision model optimization. |
| Classical fallback | Preserve established opponent behavior when neural recommendations are unavailable. |

These mechanisms target lower AI processing overhead and improved frame-time consistency, particularly when opponent decision-making contributes to the main-thread workload. Actual performance depends on the deployed models, hardware configuration, opponent count and rendering workload.

## Machine Learning Pipeline

AnimalKart includes an offline imitation-learning pipeline that uses the existing classical opponent controllers as expert teachers:

```text
Classical AI Opponents
        |
Gameplay Telemetry
        |
Expert Decision Collection
        |
Feature Engineering
        |
Training Dataset
        |
PyTorch Neural Policy
        |
ONNX Export
        |
OpenVINO Model Conversion
        |
Neural Policy Deployment
```

The training utilities cover:

- Gameplay telemetry collection.
- Dataset preparation.
- Mode-specific policy training.
- Model evaluation.
- ONNX export.
- OpenVINO model conversion.
- Optional post-training quantization.
- Inference benchmarking.

Training and model preparation are performed separately from the native game runtime. Python and PyTorch are not required for normal gameplay.

## Gameplay AI Integration

| Gameplay system | Neural integration |
| --- | --- |
| Circuit Racing | Navigation candidate selection and bounded speed recommendations. |
| Follow the Leader | Racing policy integration with existing elimination rules. |
| Grand Prix | Shared racing intelligence across compatible events. |
| Football | Tactical objective selection with existing arena navigation. |
| Battle Derby | Opponent-relative tactical positioning. |
| Story Mode | Corresponding opponent policies within compatible challenges. |

The existing controllers retain responsibility for emergency collision handling, navigation constraints, item usage, drifting, recovery and game-specific rules.

## Decision Validation

Neural recommendations pass through a validation layer before influencing vehicle behavior:

```text
Neural Recommendation
        |
Prediction Validation -> Navigation Constraints -> Current Gameplay Conditions
                                  |
                       +----------+----------+
                       |                     |
                     Valid                Invalid
                       |                     |
               Apply AI Decision     Classical Fallback
```

The validation architecture accounts for invalid numerical outputs, outdated predictions, incompatible models, invalid navigation candidates and race lifecycle changes.

## Technology Stack

| Component | Technology |
| --- | --- |
| Core development | C++ |
| AI inference | Intel OpenVINO C++ Runtime |
| Neural network development | PyTorch |
| Model interchange | ONNX |
| Model optimization | OpenVINO and NNCF |
| Graphics | OpenGL / Vulkan |
| Vehicle physics | Bullet Physics |
| Build system | CMake |
| Windows compiler | Microsoft Visual C++ |
| Offline ML utilities | Python |
| Target platform | Windows x64 |

## Project Structure

```text
AnimalKart/
|
+-- src/
|   +-- ai/
|   |   +-- neural/
|   |       +-- Feature Extraction
|   |       +-- Neural Policies
|   |       +-- OpenVINO Backend
|   |       +-- Inference Scheduler
|   |       +-- Decision Validation
|   |       +-- Telemetry
|   |       +-- Performance Profiling
|   +-- karts/
|   +-- modes/
|   +-- physics/
|   +-- graphics/
+-- data/
|   +-- ai/
|   |   +-- config.json
|   |   +-- feature_schema.json
|   |   +-- models/
|   +-- Game Assets
+-- tools/
|   +-- neural_ai/
|       +-- Training
|       +-- Dataset Preparation
|       +-- Model Export
|       +-- Quantization
|       +-- Benchmarking
|       +-- Runtime Packaging
+-- CMakeLists.txt
+-- run_animalkart.bat
+-- README.md
```

## Download and Play

AnimalKart is distributed as a portable Windows game package.

[Download AnimalKart](https://drive.google.com/drive/folders/1nYR4osQgqR56ecBwv3wpH5AzTaMXEa9e?usp=sharing)

### Installation

1. Download the AnimalKart ZIP package.
2. Extract the archive.
3. Open the extracted game directory.
4. Run `run_animalkart.bat`.
5. Select **Story Mode** or **Singleplayer** and start racing.

## Developer Setup

The source repository supports classical gameplay builds and optional OpenVINO-enabled builds.

### Development Requirements

- Windows x64.
- Visual Studio 2022 with C++ development tools.
- CMake.
- Intel OpenVINO Runtime SDK for neural-enabled builds.
- Python 3.9 or later for offline machine learning utilities.

The OpenVINO backend can be enabled using the CMake configuration option:

```cmake
ENABLE_OPENVINO_AI=ON
```

Neural execution requires compatible trained policy models, model metadata and the corresponding runtime libraries. These artifacts are generated through the included training, conversion and packaging pipeline (compilation, model training, conversion, and benchmarking have not yet been pre-executed in this source repository).

Detailed development instructions are available in:

- [`ANIMALKART_OPENVINO_IMPLEMENTATION.md`](ANIMALKART_OPENVINO_IMPLEMENTATION.md)
- [`tools/neural_ai/README.md`](tools/neural_ai/README.md)
- [`data/ai/README.md`](data/ai/README.md)

## Engineering Philosophy

AnimalKart follows a modular approach to real-time gaming intelligence:

Preserve reliable game mechanics. Introduce learned intelligence where appropriate. Optimize inference without compromising gameplay.

By combining classical navigation, neural policies, hardware-aware inference and real-time simulation, AnimalKart explores a practical approach to integrating modern AI technology into interactive gaming environments.

## Licenses and Acknowledgements

AnimalKart incorporates open-source technologies and game components. Applicable upstream licenses, asset attributions and third-party notices are retained within the project (`COPYING` and `data/CREDITS`).

---

**AnimalKart**
*Race. Explore. Compete. Survive.*
