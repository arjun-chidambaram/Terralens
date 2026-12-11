"""Configuration and ablation toggles for TerraLens change analysis."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class ChangeAnalysisConfig:
    """Precision-first change analysis settings with per-step ablation toggles."""

    # Individual ablation toggles (Part 7)
    enable_registration: bool = True
    enable_normalization: bool = True
    enable_quality_masks: bool = True
    enable_seasonal_suppression: bool = True
    enable_persistence: bool = True

    # Core physical thresholds (no ground-truth tuning inside detector)
    min_blob_area_px: int = 450
    min_later_observations: int = 2
    min_valid_cell_fraction: float = 0.55
    confidence_threshold: float = 0.52

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_threshold_file(
        cls, threshold_path: Path, **overrides: Any
    ) -> "ChangeAnalysisConfig":
        kwargs: dict[str, Any] = {}
        if threshold_path.is_file():
            data = json.loads(threshold_path.read_text(encoding="utf-8"))
            if "confidence_threshold" in data:
                kwargs["confidence_threshold"] = float(data["confidence_threshold"])
        kwargs.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**kwargs)
