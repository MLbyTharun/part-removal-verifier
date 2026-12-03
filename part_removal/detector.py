"""Detector abstraction and Ultralytics implementation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .config import Config
from .models import Detection


class DetectorError(RuntimeError):
    """Base error for detector setup or inference failures."""


class ModelNotFoundError(DetectorError):
    """The configured YOLO weights do not exist on disk."""


def validate_model_class_names(config: Config, names: Any) -> None:
    """Verify every configured class exists in the loaded YOLO model.

    Ultralytics exposes ``model.names`` either as ``{index: name}`` (the
    common case) or as a list/tuple of names. An empty/absent name table is
    tolerated because some custom exports do not publish one; in that case
    the runtime detector results still use whatever names the model emits.
    """

    if isinstance(names, dict):
        available = [str(value) for value in names.values()]
    elif isinstance(names, (list, tuple)):
        available = [str(value) for value in names]
    else:
        return

    if not available:
        return

    required = set(config.part_anchor_map)
    required.update(config.part_anchor_map.values())
    required.update(config.occluder_classes)
    missing = sorted(required - set(available))
    if not missing:
        return

    available_label = ", ".join(repr(name) for name in available)
    missing_label = ", ".join(repr(name) for name in missing)
    raise DetectorError(
        "Configured YOLO class name(s) not present in the loaded model: "
        f"{missing_label}. The model's available classes are: "
        f"{available_label}. Update PART_ANCHOR_MAP / OCCLUDER_CLASSES in "
        ".env to match the model's exact class names."
    )


class BaseDetector(ABC):
    """Interface used by the pipeline and by test doubles."""

    @abstractmethod
    def detect(self, frame: NDArray[np.uint8]) -> list[Detection]:
        """Return normalized detections for one BGR frame."""


class UltralyticsDetector(BaseDetector):
    """Ultralytics YOLO detector with ByteTrack tracking support.

    Importing Ultralytics (and its torch dependency) is deferred until after
    model-file validation so ``--validate-config`` and the test suite can run
    without loading a model.
    """

    def __init__(self, config: Config) -> None:
        self._config = config
        self._model_path = Path(config.yolo_model_path).expanduser()
        self._validate_model_path()

        try:
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover - dependency issue
            raise DetectorError(
                "Ultralytics is not installed. Install the runtime "
                "dependencies with: pip install -r requirements.txt"
            ) from exc

        self._device = self._resolve_device(config.yolo_device)
        try:
            self._model = YOLO(str(self._model_path))
        except Exception as exc:  # pragma: no cover - model-specific
            raise DetectorError(
                f"Could not load the YOLO model at {self._model_path}: {exc}"
            ) from exc

        # Fail fast on class-name typos instead of silently reporting
        # anchor_not_visible forever at runtime.
        validate_model_class_names(
            config, getattr(self._model, "names", None)
        )

    def _validate_model_path(self) -> None:
        if not self._model_path.exists():
            raise ModelNotFoundError(
                f"YOLO model file not found: {self._model_path}\n"
                "Set YOLO_MODEL_PATH in your .env to an existing .pt or "
                ".onnx Ultralytics weights file. This application never "
                "downloads or trains weights automatically."
            )
        if not self._model_path.is_file():
            raise DetectorError(
                f"YOLO_MODEL_PATH must point to a file, got: "
                f"{self._model_path}"
            )
        if self._model_path.suffix.lower() not in {".pt", ".onnx"}:
            raise DetectorError(
                "YOLO_MODEL_PATH must have a .pt or .onnx extension, got: "
                f"{self._model_path}"
            )

    @staticmethod
    def _resolve_device(requested: str) -> str:
        if requested != "auto":
            return requested
        try:  # torch is installed with Ultralytics, but keep this optional.
            import torch

            if torch.cuda.is_available():
                return "cuda"
            mps = getattr(torch.backends, "mps", None)
            if mps is not None and mps.is_available():
                return "mps"
        except ImportError:  # pragma: no cover - depends on environment
            pass
        return "cpu"

    def detect(self, frame: NDArray[np.uint8]) -> list[Detection]:
        if frame is None or frame.size == 0:
            return []

        kwargs: dict[str, Any] = {
            "conf": self._config.yolo_conf_threshold,
            "iou": self._config.yolo_iou_threshold,
            "device": self._device,
            "verbose": False,
        }

        try:
            if self._config.yolo_use_tracker:
                results = self._model.track(
                    source=frame,
                    persist=True,
                    tracker="bytetrack.yaml",
                    **kwargs,
                )
            else:
                results = self._model.predict(source=frame, **kwargs)
        except Exception as exc:  # pragma: no cover - model-specific
            hint = (
                " If this model cannot be tracked, set "
                "YOLO_USE_TRACKER=false in .env."
                if self._config.yolo_use_tracker
                else ""
            )
            raise DetectorError(
                f"YOLO inference failed: {exc}.{hint}"
            ) from exc

        return self._normalize_results(results)

    @staticmethod
    def _normalize_results(results: Any) -> list[Detection]:
        detections: list[Detection] = []
        for result in results or []:
            boxes = getattr(result, "boxes", None)
            if boxes is None or len(boxes) == 0:
                continue

            names = getattr(result, "names", None)
            if names is None:
                names = getattr(result, "model", None)
                names = getattr(names, "names", {})

            xyxy = boxes.xyxy.detach().cpu().numpy()
            confidences = boxes.conf.detach().cpu().numpy()
            classes = boxes.cls.detach().cpu().numpy()
            track_ids = None
            if getattr(boxes, "id", None) is not None:
                track_ids = boxes.id.detach().cpu().numpy()

            for index in range(len(boxes)):
                class_index = int(classes[index])
                if isinstance(names, dict):
                    class_name = str(names.get(class_index, class_index))
                else:
                    class_name = str(names[class_index])
                coords = tuple(float(value) for value in xyxy[index][:4])
                track_id = None
                if track_ids is not None and track_ids[index] is not None:
                    track_id = int(track_ids[index])
                detections.append(
                    Detection(
                        class_name=class_name,
                        confidence=float(confidences[index]),
                        bbox_xyxy=coords,  # type: ignore[arg-type]
                        track_id=track_id,
                    )
                )
        return detections
