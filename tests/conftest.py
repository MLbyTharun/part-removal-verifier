from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from part_removal.config import Config  # noqa: E402


@pytest.fixture
def config_factory(tmp_path: Path):
    """Build a fully populated Config without requiring real model weights."""

    def make_config(**overrides: Any) -> Config:
        values: dict[str, Any] = {
            "yolo_model_path": tmp_path / "fake-model.pt",
            "yolo_device": "cpu",
            "yolo_conf_threshold": 0.35,
            "yolo_iou_threshold": 0.45,
            "yolo_use_tracker": True,
            "part_anchor_map": {"screw_a": "bracket_a"},
            "occluder_classes": (),
            "vlm_base_url": "http://localhost:11434/v1",
            "vlm_api_key": "test-key",
            "vlm_model": "fake-vlm",
            "vlm_timeout_sec": 2.0,
            "vlm_min_confidence": 0.75,
            "vlm_reasoning_effort": None,
            "vlm_max_tokens": 512,
            "vlm_max_image_edge": 768,
            "min_sharpness": 50.0,
            "min_anchor_box_px": 24,
            "max_occlusion_overlap": 0.15,
            "crop_padding_ratio": 0.15,
            "min_present_frames": 3,
            "min_absent_frames": 3,
            "verify_cooldown_sec": 1.0,
            "max_window_gap_sec": 5.0,
            "output_dir": tmp_path / "outputs",
        }
        values.update(overrides)
        return Config(**values)

    return make_config
