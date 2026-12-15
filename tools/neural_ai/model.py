"""Shared PyTorch neural policy architecture and feature schema constants for AnimalKart."""

import json
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

SCHEMA_VERSION = 1
NUM_FEATURES = 48
NUM_CANDIDATES = 4
CANDIDATE_STRIDE = 4
CANDIDATE_BASE_INDEX = 32
NUM_NAV_CLASSES = 5  # 0..3 = navigation candidates, 4 = classical fallback
CLASSICAL_FALLBACK_CLASS = 4
POLICY_NAMES = ("racing", "soccer", "battle")


def load_feature_schema(schema_path: Optional[Path] = None) -> Dict:
    if schema_path is None:
        schema_path = Path(__file__).resolve().parents[2] / "data" / "ai" / "feature_schema.json"
    with open(schema_path, "r", encoding="utf-8") as f:
        schema = json.load(f)
    if schema.get("schema_version") != SCHEMA_VERSION or schema.get("num_features") != NUM_FEATURES:
        raise ValueError("Incompatible feature_schema.json definition.")
    return schema


class BasePolicyMLP(nn.Module):
    """Feed-forward multi-head policy matching C++ and OpenVINO tensor contracts.

    Inputs:
        features: Tensor of shape [N, 48] (float32)
    Outputs:
        nav_logits: Tensor of shape [N, 5] (unmasked logits over 4 candidates + fallback)
        speed_pred: Tensor of shape [N, 1] (normalized recommended speed target in [0.25, 1.0])
    """

    def __init__(self, policy_name: str, input_dim: int = NUM_FEATURES, nav_classes: int = NUM_NAV_CLASSES):
        super().__init__()
        self.policy_name = policy_name
        self.input_dim = input_dim
        self.nav_classes = nav_classes

        self.backbone = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
        )
        self.nav_head = nn.Linear(32, nav_classes)
        self.speed_head = nn.Sequential(
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )

    def forward(self, features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        hidden = self.backbone(features)
        nav_logits = self.nav_head(hidden)
        # Bound speed prediction safely into [0.25, 1.0]
        speed_pred = 0.25 + 0.75 * self.speed_head(hidden)
        return nav_logits, speed_pred


class RacingPolicyNet(BasePolicyMLP):
    def __init__(self):
        super().__init__("racing")


class SoccerPolicyNet(BasePolicyMLP):
    def __init__(self):
        super().__init__("soccer")


class BattlePolicyNet(BasePolicyMLP):
    def __init__(self):
        super().__init__("battle")


def build_policy_model(policy_name: str) -> BasePolicyMLP:
    key = policy_name.lower()
    if key == "racing":
        return RacingPolicyNet()
    if key == "soccer":
        return SoccerPolicyNet()
    if key == "battle":
        return BattlePolicyNet()
    raise ValueError(f"Unsupported policy_name '{policy_name}'. Expected one of {POLICY_NAMES}.")


def mask_invalid_candidate_logits(
    nav_logits: torch.Tensor,
    candidate_valid: torch.Tensor,
    mask_value: float = -1e9,
) -> torch.Tensor:
    """Masks out invalid candidate logits [N, 4] while always keeping class 4 (fallback) unmasked."""
    masked = nav_logits.clone()
    cand_slice = masked[:, :NUM_CANDIDATES]
    cand_slice = torch.where(candidate_valid > 0.5, cand_slice, torch.full_like(cand_slice, mask_value))
    masked[:, :NUM_CANDIDATES] = cand_slice
    return masked
