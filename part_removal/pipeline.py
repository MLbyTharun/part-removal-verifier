"""Anchor-tracked YOLO + asynchronous zoomed before/after VLM pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .config import Config
from .detector import BaseDetector, UltralyticsDetector
from .fusion import fuse_verification
from .models import (
    Detection,
    FrameAnnotations,
    HUDEntry,
    PartState,
    VerificationJob,
)
from .outputs import OutputManager, draw_overlay
from .quality import (
    assess_anchor_quality,
    padded_bbox,
    part_is_associated,
)
from .state_machine import (
    FrameObservation,
    PartStateMachine,
    StateTransition,
)
from .vlm_verifier import (
    BaseVLMVerifier,
    OpenAICompatibleVLMVerifier,
)
from .worker import CompletedVerification, VerificationWorker


@dataclass(frozen=True)
class _TargetSelection:
    anchor: Detection
    part: Detection | None


class PartRemovalPipeline:
    """Coordinate detection, quality gating, temporal state, and VLM fusion."""

    def __init__(
        self,
        config: Config,
        *,
        detector: BaseDetector | None = None,
        verifier: BaseVLMVerifier | None = None,
        run_id: str | None = None,
        echo_status: bool = True,
        max_vlm_workers: int = 2,
        sync_vlm: bool = False,
        source_description: str | None = None,
        output_manager: OutputManager | None = None,
    ) -> None:
        self.config = config
        self.sync_vlm = sync_vlm
        # Construct the real detector before creating output artifacts so a
        # missing model fails cleanly without leaving junk run directories.
        self.detector = detector if detector is not None else UltralyticsDetector(config)
        self.verifier = (
            verifier
            if verifier is not None
            else OpenAICompatibleVLMVerifier(config)
        )
        self.output = output_manager or OutputManager(
            config.output_dir,
            run_id=run_id,
            echo_status=echo_status,
        )
        self.worker = VerificationWorker(
            self.verifier, max_workers=max_vlm_workers
        )
        self.machines: dict[str, PartStateMachine] = {
            part_name: PartStateMachine(
                part_name,
                anchor_name,
                min_present_frames=config.min_present_frames,
                min_absent_frames=config.min_absent_frames,
                verify_cooldown_sec=config.verify_cooldown_sec,
                max_window_gap_sec=config.max_window_gap_sec,
            )
            for part_name, anchor_name in config.part_anchor_map.items()
        }
        self._anchor_memory: dict[str, Detection] = {}
        self._last_annotations = FrameAnnotations(
            occluder_classes=config.occluder_classes
        )
        self._last_frame_index = -1
        self._last_timestamp = 0.0
        self._frame_count = 0
        self._finished = False

        self.output.write_event(
            "run_started",
            source=source_description,
            config=config.masked_summary(),
            parts=list(config.parts),
        )
        self.output.status(
            "Pipeline ready | parts: "
            + ", ".join(
                f"{part}->{anchor}"
                for part, anchor in config.part_anchor_map.items()
            )
        )
        self.output.status(
            f"Artifacts: {self.output.run_dir} | VLM: {config.vlm_model}"
        )

    @property
    def events_path(self) -> Path:
        return self.output.events_path

    @property
    def run_dir(self) -> Path:
        return self.output.run_dir

    def process_frame(
        self,
        frame: NDArray[np.uint8],
        frame_index: int,
        timestamp: float,
    ) -> None:
        """Analyze one frame and optionally wait for its VLM verification.

        Async mode (live sources) never waits on HTTP. Sync mode (local video
        by default) drains immediately after dispatching a job so retries can
        happen on later frames and offline runs are deterministic.
        """

        if self._finished:
            raise RuntimeError("Pipeline is already finished.")
        if frame is None or frame.size == 0:
            raise ValueError("Cannot process an empty frame.")

        self._last_frame_index = frame_index
        self._last_timestamp = float(timestamp)
        self._frame_count += 1

        # Apply any VLM results that completed since the previous frame.
        self._collect_completed(
            wait=False,
            now=float(timestamp),
            frame_index=frame_index,
        )

        detections = self.detector.detect(frame)
        frame_height, frame_width = frame.shape[:2]
        hud_entries: list[HUDEntry] = []

        for part_name, anchor_class in self.config.part_anchor_map.items():
            machine = self.machines[part_name]
            selection = self._select_target(
                part_name=part_name,
                anchor_class=anchor_class,
                detections=detections,
                frame_width=frame_width,
                frame_height=frame_height,
            )

            if selection is None:
                hud_entries.append(
                    HUDEntry(
                        part_name=part_name,
                        anchor_class=anchor_class,
                        state=machine.state,
                        quality_reason="anchor_not_visible",
                        missing_frames=machine.absent_frames,
                    )
                )
                continue

            anchor = selection.anchor
            self._anchor_memory[part_name] = anchor
            quality = assess_anchor_quality(
                frame,
                anchor,
                detections,
                min_sharpness=self.config.min_sharpness,
                min_anchor_box_px=self.config.min_anchor_box_px,
                max_occlusion_overlap=self.config.max_occlusion_overlap,
                occluder_classes=self.config.occluder_classes,
                padding_ratio=self.config.crop_padding_ratio,
            )

            if not quality.ok or quality.crop is None:
                hud_entries.append(
                    HUDEntry(
                        part_name=part_name,
                        anchor_class=anchor_class,
                        state=machine.state,
                        sharpness=quality.sharpness,
                        quality_reason=quality.reason,
                        anchor_bbox=anchor.bbox_xyxy,
                        part_bbox=(
                            selection.part.bbox_xyxy
                            if selection.part is not None
                            else None
                        ),
                        missing_frames=machine.absent_frames,
                    )
                )
                # Safety rule: failed quality frames are ignored entirely.
                # They neither reset PRESENT nor increment removal evidence.
                continue

            part = selection.part
            observation = FrameObservation(
                part_name=part_name,
                anchor_class=anchor_class,
                frame_index=frame_index,
                timestamp=float(timestamp),
                anchor=anchor,
                part=part,
                part_present=part is not None,
                crop=quality.crop,
                sharpness=quality.sharpness,
                occluder_overlap=quality.occlusion_overlap,
            )
            update = machine.observe(observation)

            for transition in update.transitions:
                self._emit_transition(part_name, anchor_class, transition)

            if update.job is not None:
                self._dispatch_verification(update.job)
                if self.sync_vlm:
                    # Local video read-ahead would otherwise finish before a
                    # 2-5 s VLM reply, hiding PRESENT/UNCERTAIN outcomes and
                    # preventing retries on later frames. Drain the just-
                    # dispatched attempt before advancing to the next frame.
                    self._collect_completed(
                        wait=True,
                        now=float(timestamp),
                        frame_index=frame_index,
                    )

            hud_entries.append(
                HUDEntry(
                    part_name=part_name,
                    anchor_class=anchor_class,
                    state=machine.state,
                    sharpness=quality.sharpness,
                    anchor_bbox=anchor.bbox_xyxy,
                    part_bbox=part.bbox_xyxy if part is not None else None,
                    missing_frames=machine.absent_frames,
                )
            )

        self._collect_completed(
            wait=False,
            now=float(timestamp),
            frame_index=frame_index,
        )
        self._last_annotations = FrameAnnotations(
            detections=tuple(detections),
            hud=tuple(hud_entries),
            occluder_classes=self.config.occluder_classes,
        )

    def annotate(self, frame: NDArray[np.uint8]) -> NDArray[np.uint8]:
        """Return a copy of ``frame`` with optional OpenCV overlays."""

        return draw_overlay(frame, self._last_annotations)

    def wait_for_pending_verifications(self) -> None:
        """Block until in-flight VLM jobs finish and apply their outcomes.

        This is useful for local-video processing and for deterministic
        callers. Live mode normally uses non-blocking polling instead.
        """

        self._collect_completed(
            wait=True,
            now=self._last_timestamp,
            frame_index=max(0, self._last_frame_index),
        )

    def finish(self, *, wait_for_vlm: bool = True) -> None:
        """Drain VLM work, write the run summary, and close resources."""

        if self._finished:
            return
        if wait_for_vlm:
            self.wait_for_pending_verifications()
        self._finished = True

        states = {
            part: machine.state.value
            for part, machine in self.machines.items()
        }
        confirmed = [
            part
            for part, machine in self.machines.items()
            if machine.state == PartState.CONFIRMED_REMOVED
        ]
        self.output.write_event(
            "run_finished",
            frame_count=self._frame_count,
            last_frame_index=self._last_frame_index,
            source_time_sec=self._last_timestamp,
            states=states,
            confirmed_removed=confirmed,
        )
        summary = ", ".join(f"{part}={state}" for part, state in states.items())
        self.output.status(f"Run finished | {summary}")
        if confirmed:
            self.output.status(
                "CONFIRMED REMOVED: " + ", ".join(confirmed)
            )
        self.worker.close()
        self.output.close()

    def _collect_completed(
        self,
        *,
        wait: bool,
        now: float,
        frame_index: int,
    ) -> None:
        completed = (
            self.worker.wait_all() if wait else self.worker.poll()
        )
        for item in completed:
            self._apply_verification_result(
                item, now=now, frame_index=frame_index
            )

    def _apply_verification_result(
        self,
        completed: CompletedVerification,
        *,
        now: float,
        frame_index: int,
    ) -> None:
        pending = completed.pending
        result = completed.result
        job = pending.job
        machine = self.machines[job.part_name]
        decision = fuse_verification(
            result,
            vlm_min_confidence=self.config.vlm_min_confidence,
            yolo_candidate_removed=True,
        )
        update = machine.apply_verification(
            decision,
            result,
            job,
            now=now,
            frame_index=frame_index,
        )

        crop_paths = pending.artifacts.as_dict()
        yolo_evidence = self._job_evidence(job)
        vlm_payload = {
            "verdict": result.verdict,
            "confidence": result.confidence,
            "reason": result.reason,
            "error": result.error,
        }
        self.output.write_event(
            "vlm_verification",
            part=job.part_name,
            anchor=job.anchor_class,
            frame_index=frame_index,
            source_time_sec=now,
            verification_frame_index=job.trigger_frame_index,
            state=machine.state.value,
            previous_state=(
                update.transitions[0].previous_state.value
                if update.transitions
                else machine.state.value
            ),
            yolo=yolo_evidence,
            vlm=vlm_payload,
            fusion={
                "outcome": decision.outcome.value,
                "reason": decision.reason,
            },
            crops=crop_paths,
        )
        self.output.status(
            f"{job.part_name}: VLM verdict={result.verdict} "
            f"confidence={result.confidence:.2f} -> {machine.state.value}"
        )

        for transition in update.transitions:
            self._emit_transition(
                job.part_name,
                job.anchor_class,
                transition,
                crops=crop_paths,
                vlm=vlm_payload,
            )

        if machine.state == PartState.CONFIRMED_REMOVED:
            self.output.write_event(
                "removal_confirmed",
                part=job.part_name,
                anchor=job.anchor_class,
                frame_index=frame_index,
                source_time_sec=now,
                state=machine.state.value,
                yolo=yolo_evidence,
                vlm=vlm_payload,
                fusion={
                    "outcome": decision.outcome.value,
                    "reason": decision.reason,
                },
                crops=crop_paths,
            )
            self.output.status(
                f"*** CONFIRMED_REMOVED: {job.part_name} *** "
                f"(VLM {result.confidence:.2f}; artifacts: "
                f"{Path(crop_paths['attempt_dir']).name})"
            )

    def _dispatch_verification(self, job: VerificationJob) -> None:
        artifacts = self.output.save_verification_attempt(job)
        self.worker.submit(job, artifacts)
        self.output.write_event(
            "verification_queued",
            part=job.part_name,
            anchor=job.anchor_class,
            frame_index=job.trigger_frame_index,
            source_time_sec=job.submitted_at,
            state=PartState.VERIFYING.value,
            missing_frames=job.missing_frames,
            yolo=self._job_evidence(job),
            crops=artifacts.as_dict(),
        )
        self.output.status(
            f"{job.part_name}: verification attempt "
            f"{artifacts.attempt_number:03d} queued "
            f"(sharp before={job.before_sharpness:.0f}, "
            f"after={job.after_sharpness:.0f})"
        )

    def _emit_transition(
        self,
        part_name: str,
        anchor_class: str,
        transition: StateTransition,
        *,
        crops: dict[str, str] | None = None,
        vlm: dict[str, Any] | None = None,
    ) -> None:
        event_fields: dict[str, Any] = {
            "part": part_name,
            "anchor": anchor_class,
            "previous_state": transition.previous_state.value,
            "state": transition.state.value,
            "reason": transition.reason,
            "frame_index": transition.frame_index,
            "source_time_sec": transition.timestamp,
            "yolo": {
                "anchor_bbox_xyxy": list(transition.anchor_bbox),
                "anchor_confidence": transition.anchor_confidence,
                "anchor_track_id": transition.anchor_track_id,
                "part_bbox_xyxy": (
                    list(transition.part_bbox)
                    if transition.part_bbox is not None
                    else None
                ),
                "part_confidence": transition.part_confidence,
                "missing_frames": transition.missing_frames,
                "anchor_sharpness": transition.sharpness,
            },
            "vlm": vlm,
            "crops": crops,
        }
        self.output.write_event("state_change", **event_fields)
        state = transition.state
        if state == PartState.CANDIDATE_REMOVED:
            self.output.status(
                f"{part_name}: CANDIDATE_REMOVED "
                f"(missing {transition.missing_frames} frames)"
            )
        elif state == PartState.CONFIRMED_REMOVED:
            # The dedicated removal_confirmed event is emitted separately.
            pass
        else:
            self.output.status(
                f"{part_name}: {transition.previous_state.value} -> "
                f"{state.value}"
            )

    def _select_target(
        self,
        *,
        part_name: str,
        anchor_class: str,
        detections: list[Detection],
        frame_width: int,
        frame_height: int,
    ) -> _TargetSelection | None:
        anchors = [
            detection
            for detection in detections
            if detection.class_name == anchor_class
        ]
        if not anchors:
            return None
        parts = [
            detection
            for detection in detections
            if detection.class_name == part_name
        ]

        pair_candidates: list[_TargetSelection] = []
        for anchor in anchors:
            anchor_area = padded_bbox(
                anchor.bbox_xyxy,
                self.config.crop_padding_ratio,
                frame_width,
                frame_height,
            )
            if anchor_area is None:
                continue
            associated = [
                part
                for part in parts
                if part_is_associated(part.bbox_xyxy, anchor_area)
            ]
            if associated:
                best_part = max(
                    associated, key=lambda detection: detection.confidence
                )
                pair_candidates.append(
                    _TargetSelection(anchor=anchor, part=best_part)
                )

        memory = self._anchor_memory.get(part_name)
        if pair_candidates:
            if memory is not None and memory.track_id is not None:
                tracked = [
                    pair
                    for pair in pair_candidates
                    if pair.anchor.track_id == memory.track_id
                ]
                if tracked:
                    return max(
                        tracked,
                        key=lambda pair: (
                            pair.anchor.confidence
                            + pair.part.confidence  # type: ignore[union-attr]
                        ),
                    )
            return max(
                pair_candidates,
                key=lambda pair: (
                    pair.anchor.confidence
                    + pair.part.confidence  # type: ignore[union-attr]
                ),
            )

        if memory is not None:
            if memory.track_id is not None:
                tracked = [
                    anchor
                    for anchor in anchors
                    if anchor.track_id == memory.track_id
                ]
                if tracked:
                    chosen = max(
                        tracked, key=lambda detection: detection.confidence
                    )
                    return _TargetSelection(anchor=chosen, part=None)

            memory_center = memory.center
            chosen = min(
                anchors,
                key=lambda detection: (
                    (detection.center[0] - memory_center[0]) ** 2
                    + (detection.center[1] - memory_center[1]) ** 2
                ),
            )
            return _TargetSelection(anchor=chosen, part=None)

        chosen = max(
            anchors,
            key=lambda detection: (
                detection.confidence,
                detection.area,
            ),
        )
        return _TargetSelection(anchor=chosen, part=None)

    @staticmethod
    def _job_evidence(job: VerificationJob) -> dict[str, Any]:
        return {
            "anchor_bbox_xyxy": list(job.anchor_bbox),
            "anchor_confidence": job.anchor_confidence,
            "anchor_track_id": job.anchor_track_id,
            "part_bbox_xyxy_at_baseline": (
                list(job.baseline_part_bbox)
                if job.baseline_part_bbox is not None
                else None
            ),
            "part_confidence_at_baseline": job.baseline_part_confidence,
            "missing_frames": job.missing_frames,
            "before_frame_index": job.before_frame_index,
            "after_frame_index": job.after_frame_index,
            "before_sharpness": job.before_sharpness,
            "after_sharpness": job.after_sharpness,
        }
