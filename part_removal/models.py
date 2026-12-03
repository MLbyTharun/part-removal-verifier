"""Shared data models used by the detection, quality, VLM, and state layers."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray

BBoxXYXY = tuple[float, float, float, float]
Verdict = Literal["removed", "present", "uncertain"]


class PartState(str, Enum):
    """Temporal states for one tracked part class."""

    UNKNOWN = "UNKNOWN"
    PRESENT = "PRESENT"
    CANDIDATE_REMOVED = "CANDIDATE_REMOVED"
    VERIFYING = "VERIFYING"
    UNCERTAIN = "UNCERTAIN"
    CONFIRMED_REMOVED = "CONFIRMED_REMOVED"


@dataclass(frozen=True)
class Detection:
    """Normalized detector output.

    Coordinates are in pixels as ``(x1, y1, x2, y2)``. The detector layer is
    responsible for converting model-specific objects (for example
    Ultralytics ``Results``) into this shape.
    """

    class_name: str
    confidence: float
    bbox_xyxy: BBoxXYXY
    track_id: int | None = None

    @property
    def width(self) -> float:
        return max(0.0, self.bbox_xyxy[2] - self.bbox_xyxy[0])

    @property
    def height(self) -> float:
        return max(0.0, self.bbox_xyxy[3] - self.bbox_xyxy[1])

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox_xyxy
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


@dataclass(frozen=True)
class VLMResult:
    """A defensive, normalized VLM answer.

    Errors and malformed responses are represented as an ``uncertain`` result
    with confidence 0.0 rather than raising into the capture loop.
    """

    verdict: Verdict
    confidence: float
    reason: str
    raw_response: str | None = None
    error: str | None = None

    def __post_init__(self) -> None:
        if self.verdict not in ("removed", "present", "uncertain"):
            raise ValueError(f"Invalid VLM verdict: {self.verdict!r}")
        if not 0.0 <= float(self.confidence) <= 1.0:
            raise ValueError("VLM confidence must be between 0.0 and 1.0")

    @classmethod
    def uncertain(
        cls,
        reason: str,
        *,
        error: str | None = None,
        raw_response: str | None = None,
    ) -> "VLMResult":
        return cls(
            verdict="uncertain",
            confidence=0.0,
            reason=reason,
            raw_response=raw_response,
            error=error or reason,
        )


@dataclass(frozen=True)
class AnchorQuality:
    """Quality assessment for one anchor crop in one frame."""

    ok: bool
    reason: str | None
    sharpness: float
    padded_bbox: BBoxXYXY | None
    crop: NDArray[np.uint8] | None
    occlusion_overlap: float
    size_ok: bool


@dataclass
class VerificationJob:
    """A fully prepared before/after VLM verification request.

    The images are already zoomed anchor crops. The worker owns no frame or
    detector state, so verification can run off the capture thread safely.
    """

    part_name: str
    anchor_class: str
    before_image: NDArray[np.uint8]
    after_image: NDArray[np.uint8]
    before_sharpness: float
    after_sharpness: float
    before_frame_index: int
    after_frame_index: int
    trigger_frame_index: int
    submitted_at: float
    missing_frames: int
    anchor_bbox: BBoxXYXY
    anchor_confidence: float
    anchor_track_id: int | None
    baseline_part_bbox: BBoxXYXY | None
    baseline_part_confidence: float | None
    # Populated by the pipeline after crops are persisted and before dispatch.
    attempt_number: int = 0


@dataclass(frozen=True)
class AttemptArtifacts:
    """Files written for one VLM verification attempt."""

    attempt_number: int
    directory: Path
    before_path: Path
    after_path: Path
    comparison_path: Path

    def as_dict(self) -> dict[str, str]:
        return {
            "attempt_dir": str(self.directory),
            "before": str(self.before_path),
            "after": str(self.after_path),
            "comparison": str(self.comparison_path),
        }


@dataclass(frozen=True)
class PendingVerification:
    """A running VLM request and the artifacts that belong to it."""

    job: VerificationJob
    artifacts: AttemptArtifacts
    future: object


@dataclass
class HUDEntry:
    """Live overlay information for one part."""

    part_name: str
    anchor_class: str
    state: PartState
    sharpness: float | None = None
    quality_reason: str | None = None
    anchor_bbox: BBoxXYXY | None = None
    part_bbox: BBoxXYXY | None = None
    missing_frames: int = 0
    note: str = ""


@dataclass(frozen=True)
class FrameAnnotations:
    """Detections retained just long enough to draw the optional overlay."""

    detections: tuple[Detection, ...] = field(default_factory=tuple)
    hud: tuple[HUDEntry, ...] = field(default_factory=tuple)
    occluder_classes: tuple[str, ...] = field(default_factory=tuple)
