"""Independent per-part temporal state machine."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from .fusion import FusionDecision, FusionOutcome
from .models import (
    BBoxXYXY,
    Detection,
    PartState,
    VLMResult,
    VerificationJob,
)

# A newer baseline crop replaces the stored one only when it is at least this
# much sharper. This avoids churn from tiny focus variations while still
# upgrading to clearly better evidence.
SIGNIFICANT_SHARPNESS_GAIN = 1.10


@dataclass(frozen=True)
class FrameObservation:
    """One usable anchor frame. Frames that fail quality never reach here."""

    part_name: str
    anchor_class: str
    frame_index: int
    timestamp: float
    anchor: Detection
    part: Detection | None
    part_present: bool
    crop: NDArray[np.uint8]
    sharpness: float
    occluder_overlap: float


@dataclass(frozen=True)
class StateTransition:
    """A serializable state transition record for the output layer."""

    previous_state: PartState
    state: PartState
    reason: str
    frame_index: int
    timestamp: float
    anchor_bbox: BBoxXYXY
    anchor_confidence: float
    anchor_track_id: int | None
    part_bbox: BBoxXYXY | None
    part_confidence: float | None
    sharpness: float
    missing_frames: int


@dataclass
class StateMachineUpdate:
    """Transitions produced by a frame and at most one verification job."""

    transitions: list[StateTransition] = field(default_factory=list)
    job: VerificationJob | None = None


@dataclass
class VerificationUpdate:
    """Transitions produced when an asynchronous VLM result is applied."""

    transitions: list[StateTransition] = field(default_factory=list)


class PartStateMachine:
    """Temporal evidence accumulator for one part class.

    Safety rules implemented explicitly:
    * The pipeline never calls ``observe`` for a frame without the mapped
      anchor or for a frame that fails sharpness/size/occlusion checks.
      Consequently those frames do not advance or reset removal evidence.
    * A VLM result is the only way to reach CONFIRMED_REMOVED.
    """

    def __init__(
        self,
        part_name: str,
        anchor_class: str,
        *,
        min_present_frames: int,
        min_absent_frames: int,
        verify_cooldown_sec: float,
        max_window_gap_sec: float = 0.0,
    ) -> None:
        if min_present_frames < 1 or min_absent_frames < 1:
            raise ValueError("Frame thresholds must be at least 1.")
        if verify_cooldown_sec < 0:
            raise ValueError("Verification cooldown cannot be negative.")
        if max_window_gap_sec < 0:
            raise ValueError("Window gap cannot be negative.")

        self.part_name = part_name
        self.anchor_class = anchor_class
        self.min_present_frames = min_present_frames
        self.min_absent_frames = min_absent_frames
        self.verify_cooldown_sec = verify_cooldown_sec
        self.max_window_gap_sec = max_window_gap_sec

        self.state = PartState.UNKNOWN
        self.absent_frames = 0
        self._present_count = 0
        self._present_best: FrameObservation | None = None
        self._absent_best: FrameObservation | None = None
        self._present_window_last_at: float | None = None
        self._absent_window_last_at: float | None = None

        self._before_image: NDArray[np.uint8] | None = None
        self._before_sharpness = 0.0
        self._before_frame_index: int | None = None
        self._baseline_part_bbox: BBoxXYXY | None = None
        self._baseline_part_confidence: float | None = None
        self._last_attempt_at: float | None = None

    @property
    def before_sharpness(self) -> float:
        return self._before_sharpness

    @property
    def has_baseline(self) -> bool:
        return self._before_image is not None

    def observe(self, observation: FrameObservation) -> StateMachineUpdate:
        """Consume one quality-passed frame for this part."""

        update = StateMachineUpdate()
        if self.state == PartState.CONFIRMED_REMOVED:
            return update

        if self.state == PartState.UNKNOWN:
            self._observe_unknown(observation, update)
            return update

        if self.state == PartState.PRESENT:
            self._observe_present(observation, update)
            return update

        if self.state == PartState.UNCERTAIN:
            self._observe_uncertain(observation, update)
            return update

        if self.state == PartState.VERIFYING:
            # A VLM request is already in flight. Keep capture/inference live;
            # the result drives the next state in the capture thread.
            return update

        # CANDIDATE_REMOVED is a transient state only observable in the event
        # stream; it is advanced to VERIFYING in the same observation.
        return update

    def _observe_unknown(
        self,
        observation: FrameObservation,
        update: StateMachineUpdate,
    ) -> None:
        if not observation.part_present:
            self._present_count = 0
            self._present_best = None
            self._present_window_last_at = None
            return

        if self._window_expired(
            self._present_window_last_at, observation.timestamp
        ):
            self._present_count = 0
            self._present_best = None
        self._present_count += 1
        self._present_window_last_at = observation.timestamp
        self._present_best = self._sharpest(
            self._present_best, observation
        )
        if self._present_count < self.min_present_frames:
            return

        assert self._present_best is not None
        best = self._present_best
        self._before_image = best.crop.copy()
        self._before_sharpness = best.sharpness
        self._before_frame_index = best.frame_index
        self._baseline_part_bbox = (
            best.part.bbox_xyxy if best.part is not None else None
        )
        self._baseline_part_confidence = (
            best.part.confidence if best.part is not None else None
        )
        self._present_count = 0
        self._present_best = None
        self._present_window_last_at = None

        previous = self.state
        self.state = PartState.PRESENT
        update.transitions.append(
            self._transition(
                previous=previous,
                state=self.state,
                reason=(
                    "Baseline locked after "
                    f"{self.min_present_frames} qualifying frames with both "
                    "anchor and part visible."
                ),
                observation=best,
                # The baseline crop is the sharpest frame in the window, but
                # the transition itself happened on the current observation.
                # Keeping event frame/time current maintains a monotonic log.
                frame_index=observation.frame_index,
                timestamp=observation.timestamp,
                missing_frames=0,
            )
        )

    def _observe_present(
        self,
        observation: FrameObservation,
        update: StateMachineUpdate,
    ) -> None:
        if observation.part_present:
            self.absent_frames = 0
            self._absent_best = None
            self._absent_window_last_at = None
            self._refresh_before_if_significantly_sharper(observation)
            return

        self._reset_stale_absence_window(
            observation.timestamp
        )
        self.absent_frames += 1
        self._absent_window_last_at = observation.timestamp
        self._absent_best = self._sharpest(self._absent_best, observation)
        if self.absent_frames < self.min_absent_frames:
            return

        # A VLM "present" disagreement is a completed attempt too. Without
        # this cooldown check, YOLO can send another request every
        # MIN_ABSENT_FRAMES (~0.2 s at 30 FPS) while the VLM keeps saying the
        # part is visible.
        if not self._cooldown_elapsed(observation.timestamp):
            return

        assert self._absent_best is not None
        self._trigger_verification(observation, self._absent_best, update)

    def _observe_uncertain(
        self,
        observation: FrameObservation,
        update: StateMachineUpdate,
    ) -> None:
        if observation.part_present:
            previous = self.state
            self.state = PartState.PRESENT
            self.absent_frames = 0
            self._absent_best = None
            self._absent_window_last_at = None
            self._refresh_before_if_significantly_sharper(observation)
            update.transitions.append(
                self._transition(
                    previous=previous,
                    state=self.state,
                    reason=(
                        "Part is visible again; re-arming presence and "
                        "clearing removal evidence."
                    ),
                    observation=observation,
                    missing_frames=0,
                )
            )
            return

        self._reset_stale_absence_window(
            observation.timestamp
        )
        self.absent_frames += 1
        self._absent_window_last_at = observation.timestamp
        self._absent_best = self._sharpest(self._absent_best, observation)
        if self.absent_frames < self.min_absent_frames:
            return

        if not self._cooldown_elapsed(observation.timestamp):
            return

        assert self._absent_best is not None
        self._trigger_verification(observation, self._absent_best, update)

    def _trigger_verification(
        self,
        current: FrameObservation,
        best_absent: FrameObservation,
        update: StateMachineUpdate,
    ) -> None:
        if self._before_image is None:
            # Defensive: PRESENT/UNCERTAIN always has a baseline. Without it
            # there is no before image and we must not guess.
            return

        self._last_attempt_at = current.timestamp
        job = VerificationJob(
            part_name=self.part_name,
            anchor_class=self.anchor_class,
            before_image=self._before_image.copy(),
            after_image=best_absent.crop.copy(),
            before_sharpness=self._before_sharpness,
            after_sharpness=best_absent.sharpness,
            before_frame_index=self._before_frame_index or 0,
            after_frame_index=best_absent.frame_index,
            trigger_frame_index=current.frame_index,
            submitted_at=current.timestamp,
            missing_frames=self.absent_frames,
            anchor_bbox=best_absent.anchor.bbox_xyxy,
            anchor_confidence=best_absent.anchor.confidence,
            anchor_track_id=best_absent.anchor.track_id,
            baseline_part_bbox=self._baseline_part_bbox,
            baseline_part_confidence=self._baseline_part_confidence,
        )

        previous = self.state
        self.state = PartState.CANDIDATE_REMOVED
        update.transitions.append(
            self._transition(
                previous=previous,
                state=self.state,
                reason=(
                    f"Anchor remains visible and usable while part is missing "
                    f"for {self.absent_frames} consecutive qualifying frames "
                    f"(threshold {self.min_absent_frames})."
                ),
                observation=current,
                missing_frames=self.absent_frames,
            )
        )

        previous = self.state
        self.state = PartState.VERIFYING
        update.transitions.append(
            self._transition(
                previous=previous,
                state=self.state,
                reason=(
                    "Zoomed before/after crops queued for asynchronous VLM "
                    "double confirmation."
                ),
                observation=current,
                missing_frames=self.absent_frames,
            )
        )
        update.job = job

        self.absent_frames = 0
        self._absent_best = None
        self._absent_window_last_at = None

    def apply_verification(
        self,
        decision: FusionDecision,
        vlm_result: VLMResult,
        job: VerificationJob,
        *,
        now: float,
        frame_index: int,
    ) -> VerificationUpdate:
        """Apply a completed VLM verification to a part in VERIFYING."""

        update = VerificationUpdate()
        if self.state != PartState.VERIFYING:
            return update

        previous = self.state
        if decision.outcome == FusionOutcome.CONFIRMED_REMOVED:
            self.state = PartState.CONFIRMED_REMOVED
            reason = (
                "Double confirmation: temporal YOLO absence plus confident "
                f"VLM removal verdict. {decision.reason} "
                f"VLM reason: {vlm_result.reason}"
            )
        elif decision.outcome == FusionOutcome.PRESENT:
            self.state = PartState.PRESENT
            # A completed "present" attempt also starts the cooldown. This
            # prevents repeated VLM calls while YOLO keeps missing the part
            # at an angle but the VLM keeps seeing it.
            self._last_attempt_at = now
            reason = (
                f"VLM disagreement rejected the removal candidate. "
                f"{decision.reason} VLM reason: {vlm_result.reason}"
            )
        else:
            self.state = PartState.UNCERTAIN
            # The cooldown starts when the inconclusive result is known, not
            # when the request was submitted. A slow VLM must not make the
            # next retry immediately eligible.
            self._last_attempt_at = now
            reason = (
                f"Verification inconclusive; waiting for fresh evidence. "
                f"{decision.reason} VLM reason: {vlm_result.reason}"
            )

        self.absent_frames = 0
        self._absent_best = None
        self._absent_window_last_at = None
        update.transitions.append(
            StateTransition(
                previous_state=previous,
                state=self.state,
                reason=reason,
                frame_index=frame_index,
                timestamp=now,
                anchor_bbox=job.anchor_bbox,
                anchor_confidence=job.anchor_confidence,
                anchor_track_id=job.anchor_track_id,
                part_bbox=None,
                part_confidence=None,
                sharpness=job.after_sharpness,
                missing_frames=job.missing_frames,
            )
        )
        return update

    def _window_expired(
        self,
        last_observation_at: float | None,
        now: float,
    ) -> bool:
        """Return True when an in-progress evidence window is too old.

        Ignored frames (pan-away, blur, occlusion) never call ``observe``, so
        the state machine can only notice the gap when the next qualifying
        frame arrives. A gap longer than ``MAX_WINDOW_GAP_SEC`` invalidates
        partially accumulated evidence; it never resets a locked PRESENT
        state, because pan-away is not evidence of removal.
        """

        if self.max_window_gap_sec <= 0.0 or last_observation_at is None:
            return False
        return (now - last_observation_at) > self.max_window_gap_sec

    def _reset_stale_absence_window(self, now: float) -> None:
        if not self._window_expired(self._absent_window_last_at, now):
            return
        self.absent_frames = 0
        self._absent_best = None
        self._absent_window_last_at = None

    def _cooldown_elapsed(self, now: float) -> bool:
        if self._last_attempt_at is None:
            return True
        return (now - self._last_attempt_at) >= self.verify_cooldown_sec

    def _refresh_before_if_significantly_sharper(
        self,
        observation: FrameObservation,
    ) -> None:
        if observation.sharpness >= (
            self._before_sharpness * SIGNIFICANT_SHARPNESS_GAIN
        ):
            self._before_image = observation.crop.copy()
            self._before_sharpness = observation.sharpness
            self._before_frame_index = observation.frame_index
            if observation.part is not None:
                self._baseline_part_bbox = observation.part.bbox_xyxy
                self._baseline_part_confidence = (
                    observation.part.confidence
                )

    @staticmethod
    def _sharpest(
        current: FrameObservation | None,
        candidate: FrameObservation,
    ) -> FrameObservation:
        if current is None or candidate.sharpness > current.sharpness:
            return candidate
        return current

    def _transition(
        self,
        *,
        previous: PartState,
        state: PartState,
        reason: str,
        observation: FrameObservation,
        missing_frames: int,
        frame_index: int | None = None,
        timestamp: float | None = None,
    ) -> StateTransition:
        part = observation.part if observation.part_present else None
        return StateTransition(
            previous_state=previous,
            state=state,
            reason=reason,
            frame_index=(
                observation.frame_index
                if frame_index is None
                else frame_index
            ),
            timestamp=(
                observation.timestamp if timestamp is None else timestamp
            ),
            anchor_bbox=observation.anchor.bbox_xyxy,
            anchor_confidence=observation.anchor.confidence,
            anchor_track_id=observation.anchor.track_id,
            part_bbox=part.bbox_xyxy if part is not None else None,
            part_confidence=part.confidence if part is not None else None,
            sharpness=observation.sharpness,
            missing_frames=missing_frames,
        )
