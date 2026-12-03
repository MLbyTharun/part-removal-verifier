from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

from part_removal.detector import (
    DetectorError,
    UltralyticsDetector,
    validate_model_class_names,
)


def test_class_validation_accepts_dict_and_sequence_names(
    config_factory,
) -> None:
    config = config_factory(
        part_anchor_map={"screw_a": "bracket_a"},
        occluder_classes=("hand",),
    )

    validate_model_class_names(
        config,
        {0: "bracket_a", 1: "screw_a", 2: "hand"},
    )
    validate_model_class_names(
        config,
        ["bracket_a", "screw_a", "hand"],
    )
    # Custom exports may not publish a class table; do not fail startup then.
    validate_model_class_names(config, [])


def test_class_validation_lists_missing_and_available_names(
    config_factory,
) -> None:
    config = config_factory(
        part_anchor_map={"screw_a": "bracket_a"},
        occluder_classes=("hand",),
    )

    with pytest.raises(DetectorError) as excinfo:
        validate_model_class_names(
            config,
            {0: "bracket_a", 1: "screw_a", 2: "glove"},
        )

    message = str(excinfo.value)
    assert "'hand'" in message
    assert "'bracket_a'" in message
    assert "'screw_a'" in message
    assert "'glove'" in message
    assert "PART_ANCHOR_MAP" in message
    assert "OCCLUDER_CLASSES" in message


def test_detector_startup_rejects_mismatched_model_classes(
    config_factory,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_path = tmp_path / "model.pt"
    model_path.write_bytes(b"fake weights for startup validation")
    config = config_factory(
        yolo_model_path=model_path,
        yolo_device="cpu",
        part_anchor_map={"screw_a": "bracket_a"},
        occluder_classes=("hand",),
    )

    class FakeYOLO:
        names = {0: "bracket_a", 1: "screw_a", 2: "glove"}

        def __init__(self, path: str) -> None:
            self.path = path

    fake_module = types.ModuleType("ultralytics")
    fake_module.YOLO = FakeYOLO  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ultralytics", fake_module)

    with pytest.raises(DetectorError) as excinfo:
        UltralyticsDetector(config)

    message = str(excinfo.value)
    assert "not present in the loaded model" in message
    assert "hand" in message
    assert "glove" in message


def test_detector_startup_accepts_matching_model_classes(
    config_factory,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_path = tmp_path / "model.pt"
    model_path.write_bytes(b"fake weights for startup validation")
    config = config_factory(
        yolo_model_path=model_path,
        yolo_device="cpu",
        part_anchor_map={"screw_a": "bracket_a"},
        occluder_classes=("hand",),
    )

    class FakeYOLO:
        names = {0: "bracket_a", 1: "screw_a", 2: "hand"}

        def __init__(self, path: str) -> None:
            self.path = path

    fake_module = types.ModuleType("ultralytics")
    fake_module.YOLO = FakeYOLO  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ultralytics", fake_module)

    detector = UltralyticsDetector(config)
    assert detector is not None
