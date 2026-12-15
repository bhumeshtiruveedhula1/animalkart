# AnimalKart

**A 3D arcade kart racing game featuring animal-themed racers, fast-paced races, track power-ups, nitro boosts, and singleplayer challenges.**

AnimalKart offers a streamlined racing experience centered on Story Mode and Singleplayer. Players select a racer and kart, compete against computer-controlled opponents, navigate varied 3D tracks, and use power-ups and nitro strategically to improve their race position.

The game is built using a customized open-source C++ and OpenGL racing engine, retaining its established vehicle physics, rendering, track assets, character systems, and audio while introducing the AnimalKart branding and simplified menu experience.

> **Technical status:** The game features described here are based on the project description. The team reports OpenVINO integration in opponent AI, but no AnimalKart-specific inference code, model, runtime logs, or benchmarks were supplied for verification. The OpenVINO section therefore documents the intended technical architecture, not a verified completed implementation.

## Table of Contents

- [Game Overview](#game-overview)
- [Game Modes](#game-modes)
- [Core Gameplay Features](#core-gameplay-features)
- [Game Architecture](#game-architecture)
- [Artificial Intelligence](#artificial-intelligence)
- [Intel OpenVINO Integration Design](#intel-openvino-integration-design)
- [Inference Pipeline](#inference-pipeline)
- [Runtime Reliability and Performance](#runtime-reliability-and-performance)
- [Intel Hardware](#intel-hardware)
- [Technical Validation](#technical-validation)
- [Project Status](#project-status)
- [Licensing and Attribution](#licensing-and-attribution)

## Game Overview

AnimalKart combines arcade-style driving with competitive racing and approachable gameplay. The experience emphasizes responsive controls, recognizable animal-themed characters, varied track environments, and strategic use of in-race items.

The main menu is intentionally simplified, allowing players to reach the primary game modes without navigating unnecessary options.

| Menu option | Purpose |
| --- | --- |
| Story Mode | Explore progression-based racing challenges. |
| Singleplayer | Start an individual race against computer-controlled opponents. |
| Profile Selection | Select a player profile. |
| Quit | Exit the game. |

## Game Modes

### Story Mode

Story Mode provides a progression-oriented racing experience. Players take on challenges, improve their driving skills, and progress through the available content. The mode combines vehicle control, track familiarity, opponent competition, and strategic item usage.

### Singleplayer

Singleplayer provides a direct racing experience against AI-controlled competitors. Players select available racers, karts, tracks, and race settings through the game's selection screens before entering a race.

Both modes use the same core racing engine and preserve the established physics and gameplay mechanics.

## Core Gameplay Features

- **3D arcade racing:** Real-time racing across diverse three-dimensional track environments.
- **Animal-themed racers:** A selection of characters and karts with distinct visual identities.
- **Computer-controlled opponents:** Non-player racers that navigate tracks and compete with the player.
- **Vehicle physics:** Acceleration, braking, steering, collisions, and interactions with the track environment.
- **Track power-ups:** Collectible racing items that introduce additional strategic decisions.
- **Nitro boosts:** Temporary speed boosts that reward effective timing and resource management.
- **Story progression:** Challenge-oriented gameplay with a progression system.
- **Interactive audio:** Racing sound effects and background audio.
- **Simplified navigation:** A focused home screen with quick access to the primary game modes.

## Game Architecture

AnimalKart retains the established C++ racing engine architecture. The main systems work together to provide real-time gameplay:

| Component | Responsibility |
| --- | --- |
| User interface | Main menu, profile selection, mode selection, and race interface. |
| Race management | Race state, progression, competitors, and race outcomes. |
| Vehicle physics | Movement, acceleration, braking, collisions, and track interaction. |
| Track system | Track geometry, navigation information, and environmental objects. |
| Opponent AI | Computer-controlled vehicle navigation and racing decisions. |
| Rendering | Three-dimensional scene rendering using OpenGL. |
| Audio | Music, vehicle sounds, and gameplay sound effects. |

```text
                    AnimalKart
                         |
               Game and Race Management
                         |
       +-----------------+------------------+
       |                 |                  |
   Player Input      Opponent AI       Track State
       |                 |                  |
       +-----------------+------------------+
                         |
                 Vehicle Controls
                         |
                  Physics Engine
                         |
                Rendering and Audio
```

## Artificial Intelligence

Computer-controlled racers form an important part of the AnimalKart experience. The existing opponent system is responsible for navigating the racing environment and generating vehicle-control decisions without direct player input.

In a racing game, AI-related decisions may include following the track, selecting steering actions, controlling speed, responding to nearby racers, and determining when to use available racing items. These are different from the physics calculations that actually move vehicles.

The OpenVINO design below targets the machine-learning inference portion of opponent decision-making. It does not replace the physics engine, graphics renderer, or deterministic game rules.

## Intel OpenVINO Integration Design

**Status: implementation and coverage require verification in the AnimalKart source tree.**

Intel OpenVINO is an inference toolkit for deploying trained machine-learning models. The intended AnimalKart integration uses OpenVINO Runtime to evaluate a racing-policy model locally on the Intel processor. Model outputs can then inform the control decisions of AI opponents.

The design places an inference adapter at the opponent-controller boundary. This allows different computer-controlled racers to share an inference backend while maintaining their individual race states. It also allows Story Mode and Singleplayer to reuse the same AI inference mechanism wherever they use the common opponent controller.

OpenVINO does not automatically convert existing rule-based racing AI into machine-learning AI. A compatible model, defined input and output contracts, and an explicit connection to the opponent control path are required.

### Proposed AI Coverage

| AI area | Intended OpenVINO role |
| --- | --- |
| Opponent steering | Infer steering adjustments using track and vehicle features. |
| Acceleration and braking | Predict appropriate speed-control actions. |
| Track navigation | Use track-relative features to inform driving decisions. |
| Nearby racers | Account for relative competitor position and movement. |
| Obstacle response | Use obstacle information when available to the model. |
| Overtaking | Inform tactical decisions if represented in the trained policy. |
| Power-up and nitro usage | Optionally infer item-use decisions if supported by the model outputs. |
| Story Mode opponents | Reuse the shared inference-enabled opponent controller. |
| Singleplayer opponents | Reuse the shared inference-enabled opponent controller. |

These entries describe intended coverage, not confirmed features. The actual scope depends on the model, controller integration, and tests.

### Proposed Software Components

| Component | Intended responsibility |
| --- | --- |
| OpenVINO Runtime C++ API | Load, compile, and execute a compatible AI model. |
| Racing-policy model | Convert numerical game-state features into control predictions. |
| Feature extractor | Read relevant race-state values and build model inputs. |
| Inference adapter | Manage tensors, inference requests, and outputs. |
| Control adapter | Validate and translate predictions into existing vehicle controls. |
| Existing opponent controller | Retain baseline behavior and provide a fallback. |

## Inference Pipeline

The following pipeline is an architectural reference for connecting an AI model to the game.

```text
Real-Time Game State
         |
         v
Opponent Feature Extraction
         |
         v
Feature Normalization and Input Tensor
         |
         v
OpenVINO Runtime
         |
         v
Compiled Model on Intel CPU
         |
         v
Model Output Tensor
         |
         v
Output Validation and Action Mapping
         |
         v
Opponent Vehicle Controller
         |
         v
Existing Racing Physics and Game State
```

### 1. Game-State Acquisition

At an opponent decision update, the controller obtains relevant information from the current race. Candidate features include vehicle speed, heading error, lateral track offset, upcoming track curvature, relative opponent positions, and obstacle distance.

Only features that are available in the engine and match the trained model's input specification should be included.

### 2. Feature Processing

The selected numerical features are arranged in a consistent order and normalized using the same preprocessing conventions used during model training. The resulting data is written to an OpenVINO input tensor with the expected element type and shape.

An illustrative input layout is:

```text
[ speed, heading_error, lateral_offset, track_curvature,
  opponent_relative_distance, opponent_relative_heading,
  obstacle_distance ]
```

The actual tensor names, feature order, units, normalization parameters, and dimensions must come from the deployed model. This example is not a confirmed AnimalKart model contract.

### 3. Model Initialization

A compatible trained racing-policy model is loaded using the OpenVINO C++ Runtime. For the intended Intel CPU deployment, the model is compiled with the `CPU` device target.

Model loading and compilation should occur during initialization rather than repeatedly inside the race update loop. The compiled model and inference requests should be reused throughout gameplay.

A minimal illustrative C++ initialization sequence is:

```cpp
#include <openvino/openvino.hpp>

ov::Core core;
auto model = core.read_model(model_path);
auto compiled_model = core.compile_model(model, "CPU");
auto infer_request = compiled_model.create_infer_request();
```

This snippet shows the proposed API usage; it is not extracted from the AnimalKart codebase.

### 4. Runtime Inference

At a configured AI update interval, the inference adapter supplies the feature tensor to the compiled model and executes inference. The resulting output tensor is read and interpreted according to the model's documented output contract.

```cpp
infer_request.set_input_tensor(input_tensor);
infer_request.infer();
auto output_tensor = infer_request.get_output_tensor();
```

This illustrative sequence assumes a compatible model and a correctly prepared input tensor. Production integration must additionally handle initialization failures, tensor validation, and request ownership.

### 5. Opponent Control Mapping

A racing-policy model could produce numerical steering, acceleration, and braking predictions, with optional additional tactical decisions.

| Example output | Interpretation |
| --- | --- |
| Steering | Signed steering adjustment within the engine's accepted range. |
| Throttle | Requested acceleration level. |
| Brake | Requested braking level. |
| Tactical action | Optional item usage or other supported racing decision. |

The control adapter validates all output values, clamps them to legal control ranges, and applies the game's deterministic rules before forwarding the result to the opponent controller.

### 6. Physics and Rendering

The existing engine processes validated control commands through its normal vehicle physics and rendering systems. The next game-state update supplies new observations for subsequent AI decisions, forming a closed-loop control system.

This separation keeps model inference focused on decision-making instead of incorrectly treating the inference toolkit as a replacement for the game engine.

## Runtime Reliability and Performance

The proposed runtime design prioritizes stable frame delivery and predictable opponent behavior.

- Compile the AI model once and reuse the compiled model across race updates.
- Avoid rebuilding inference objects or allocating unnecessary tensors on every frame.
- Separate the AI decision update frequency from the physics and rendering update frequency.
- Use separate inference requests for concurrently active operations, or synchronize shared request access.
- Evaluate batching or asynchronous inference only when model compatibility and measurements justify it.
- Reject invalid or non-finite model outputs before applying vehicle controls.
- Retain the original opponent controller as a fallback when inference is unavailable, fails, or misses a control deadline.

The design is intended to support local inference without a cloud service. Whether it improves latency, frame rate, processor utilization, or opponent behavior must be established through measurements.

## Intel Hardware

The project description reports gameplay testing on the following processor:

| Specification | Details |
| --- | --- |
| Processor | Intel Core i7-14650HX |
| Intended inference device | Intel CPU via OpenVINO Runtime (`CPU`) |
| Intended deployment | Local, on-device inference |
| Game implementation | C++ and OpenGL |

Gameplay testing on an Intel processor establishes that the game runs on Intel-powered hardware. It does not by itself establish that OpenVINO inference executes inside the game. A device compilation log and successful inference from an active opponent controller are needed to verify that claim.

## Technical Validation

A complete validation of the reported integration should demonstrate each of the following:

| Check | Required evidence |
| --- | --- |
| Runtime linkage | Build configuration or runtime logs showing OpenVINO is linked and initialized. |
| Model availability | Actual model artifact and documented input/output contract. |
| CPU compilation | Successful OpenVINO model compilation using the `CPU` device. |
| Live inference | An inference request executed from the active opponent AI update path. |
| Control application | A trace showing model outputs affect opponent vehicle controls. |
| Mode coverage | Successful inference-enabled opponents in Story Mode and Singleplayer. |
| Opponent coverage | Evidence that all intended opponent-controller variants use the inference path. |
| Fallback | A race remains playable when the model or inference backend is unavailable. |
| Performance | Measured inference latency and gameplay frame timings on the test system. |

No AnimalKart-specific inference measurements or test results were provided for this README. Do not interpret the validation targets above as completed tests.

## Project Status

| Feature | Status |
| --- | --- |
| AnimalKart branding and simplified menu | Reported implemented |
| Story Mode and Singleplayer | Available in the described game |
| 3D racing and existing vehicle physics | Available in the described game |
| Existing computer-controlled opponents | Available in the described game |
| Gameplay on Intel Core i7-14650HX | Reported tested |
| OpenVINO opponent integration | Reported by team; implementation not independently verified |
| Model-based steering and tactical control | Proposed coverage; verification pending |
| OpenVINO latency or performance improvements | Not measured in supplied evidence |

## Licensing and Attribution

AnimalKart is a customized derivative of an existing open-source racing game and engine. The project's branding and modifications do not change the ownership of inherited code, tracks, characters, audio, or other assets.

Preserve the applicable upstream copyright notices, license texts, third-party asset credits, and source provenance in the repository's licensing and attribution documentation. Distribute the project in accordance with the applicable licenses. This README is not a replacement for those notices.

---

**AnimalKart — 3D arcade racing, animal-themed characters, and a focused singleplayer experience.**
