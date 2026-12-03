"""Double-confirmation fusion between temporal YOLO evidence and the VLM."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from .models import VLMResult


class FusionOutcome(str, Enum):
    CONFIRMED_REMOVED = "CONFIRMED_REMOVED"
    PRESENT = "PRESENT"
    UNCERTAIN = "UNCERTAIN"


@dataclass(frozen=True)
class FusionDecision:
    outcome: FusionOutcome
    reason: str


def fuse_verification(
    vlm_result: VLMResult,
    *,
    vlm_min_confidence: float,
    yolo_candidate_removed: bool,
) -> FusionDecision:
    """Apply the strict double-confirmation rule.

    A removal is never confirmed without both temporal YOLO evidence (the
    caller only verifies after MIN_ABSENT_FRAMES) and a sufficiently confident
    VLM ``removed`` answer.
    """

    if not yolo_candidate_removed:
        return FusionDecision(
            FusionOutcome.UNCERTAIN,
            "YOLO temporal removal evidence is not strong enough.",
        )

    confidence = float(vlm_result.confidence)
    if vlm_result.verdict == "removed":
        if confidence >= vlm_min_confidence:
            return FusionDecision(
                FusionOutcome.CONFIRMED_REMOVED,
                "YOLO absence window and confident VLM 'removed' verdict agree.",
            )
        return FusionDecision(
            FusionOutcome.UNCERTAIN,
            "VLM returned 'removed' below VLM_MIN_CONFIDENCE "
            f"({confidence:.3f} < {vlm_min_confidence:.3f}).",
        )

    if vlm_result.verdict == "present":
        if confidence >= vlm_min_confidence:
            return FusionDecision(
                FusionOutcome.PRESENT,
                "VLM reports the part is still present; YOLO removal "
                "candidate rejected.",
            )
        return FusionDecision(
            FusionOutcome.UNCERTAIN,
            "VLM returned 'present' below VLM_MIN_CONFIDENCE "
            f"({confidence:.3f} < {vlm_min_confidence:.3f}).",
        )

    return FusionDecision(
        FusionOutcome.UNCERTAIN,
        f"VLM could not verify removal: {vlm_result.reason}",
    )
