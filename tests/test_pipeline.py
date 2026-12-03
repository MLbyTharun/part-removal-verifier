from __future__ import annotations

import json
import threading
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
import pytest

from part_removal.detector import BaseDetector, ModelNotFoundError, UltralyticsDetector
from part_removal.models import Detection, PartState, VLMResult
from part_removal.pipeline import PartRemovalPipeline
from part_removal.quality import compute_sharpness, extract_padded_crop
from part_removal.vlm_verifier import BaseVLMVerifier

ANCHOR_CLASS = "bracket_a"
PART_CLASS = "screw_a"
ANCHOR_BOX = (180.0, 120.0, 460.0, 380.0)
PART_BOX = (290.0, 230.0, 330.0, 270.0)
CLIP_ANCHOR_BOX = (520.0, 80.0, 620.0, 210.0)
CLIP_BOX = (550.0, 120.0, 590.0, 160.0)


class ScriptedDetector(BaseDetector):
    def __init__(self, sequence: Sequence[Sequence[Detection]]) -> None:
        self.sequence = list(sequence)
        self.calls = 0

    def detect(self, frame: np.ndarray) -> list[Detection]:
        index = min(self.calls, len(self.sequence) - 1)
        self.calls += 1
        return list(self.sequence[index]) if self.sequence else []


class FakeVLMVerifier(BaseVLMVerifier):
    def __init__(self, responses: Sequence[VLMResult]) -> None:
        self.responses = list(responses)
        self.calls: list[str] = []
        self.received_before: list[np.ndarray] = []
        self.received_after: list[np.ndarray] = []

    def verify(
        self,
        before_image: np.ndarray,
        after_image: np.ndarray,
        *,
        part_name: str,
        anchor_class: str,
    ) -> VLMResult:
        self.calls.append(part_name)
        self.received_before.append(before_image.copy())
        self.received_after.append(after_image.copy())
        if not self.responses:
            return VLMResult.uncertain(
                "Unexpected verification call in test.", error="unexpected"
            )
        return self.responses.pop(0)


def make_frame(seed: int, *, blurred: bool = False) -> np.ndarray:
    rng = np.random.default_rng(seed)
    frame = rng.integers(0, 255, size=(480, 640, 3), dtype=np.uint8)
    frame = cv2.GaussianBlur(frame, (3, 3), 0)
    # Add a few structured details so the scene is not only noise.
    cv2.rectangle(frame, (175, 115), (465, 385), (90, 140, 90), 2)
    cv2.line(frame, (200, 300), (440, 160), (240, 240, 240), 2)
    if blurred:
        frame = cv2.GaussianBlur(frame, (21, 21), 0)
    return frame


def det(
    class_name: str,
    bbox: tuple[float, float, float, float],
    confidence: float = 0.9,
    track_id: int | None = None,
) -> Detection:
    return Detection(class_name, confidence, bbox, track_id)


def anchor_detection() -> Detection:
    return det(ANCHOR_CLASS, ANCHOR_BOX, 0.93, 1)


def part_detection() -> Detection:
    return det(PART_CLASS, PART_BOX, 0.88, 2)


def clip_anchor_detection() -> Detection:
    return det("housing_b", CLIP_ANCHOR_BOX, 0.91, 10)


def clip_detection() -> Detection:
    return det("clip_b", CLIP_BOX, 0.86, 11)


def run_sequence(
    pipeline: PartRemovalPipeline,
    sequence: Sequence[Sequence[Detection]],
    *,
    timestamps: Sequence[float] | None = None,
    blur_indices: set[int] | None = None,
    seed_offset: int = 0,
) -> None:
    assert len(sequence) == len(timestamps) if timestamps is not None else True
    for index, detections in enumerate(sequence):
        timestamp = (
            float(timestamps[index]) if timestamps is not None else float(index)
        )
        frame = make_frame(
            seed=1000 + seed_offset + index,
            blurred=index in (blur_indices or set()),
        )
        pipeline.process_frame(frame, index, timestamp)


def read_events(pipeline: PartRemovalPipeline) -> list[dict]:
    with pipeline.events_path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def test_happy_path_confirms_and_writes_crops_and_jsonl(
    config_factory,
) -> None:
    config = config_factory(
        min_present_frames=3,
        min_absent_frames=3,
        vlm_min_confidence=0.75,
    )
    sequence = [
        [anchor_detection(), part_detection()],
        [anchor_detection(), part_detection()],
        [anchor_detection(), part_detection()],
        [anchor_detection()],
        [anchor_detection()],
        [anchor_detection()],
    ]
    detector = ScriptedDetector(sequence)
    verifier = FakeVLMVerifier(
        [VLMResult("removed", 0.93, "The screw is clearly absent.")]
    )
    pipeline = PartRemovalPipeline(
        config,
        detector=detector,
        verifier=verifier,
        run_id="happy-run",
        echo_status=False,
    )

    run_sequence(pipeline, sequence)
    pipeline.wait_for_pending_verifications()

    assert pipeline.machines[PART_CLASS].state == PartState.CONFIRMED_REMOVED
    assert verifier.calls == [PART_CLASS]
    pipeline.finish()

    events = read_events(pipeline)
    state_changes = [
        event
        for event in events
        if event["event"] == "state_change"
        and event.get("part") == PART_CLASS
    ]
    states = [event["state"] for event in state_changes]
    assert "PRESENT" in states
    assert "CANDIDATE_REMOVED" in states
    assert "VERIFYING" in states
    assert states[-1] == "CONFIRMED_REMOVED"

    verifications = [
        event for event in events if event["event"] == "vlm_verification"
    ]
    assert len(verifications) == 1
    verification = verifications[0]
    assert verification["vlm"]["verdict"] == "removed"
    assert verification["vlm"]["confidence"] == 0.93
    assert verification["state"] == "CONFIRMED_REMOVED"
    assert verification["yolo"]["missing_frames"] == 3

    confirmed = [
        event for event in events if event["event"] == "removal_confirmed"
    ]
    assert len(confirmed) == 1
    assert confirmed[0]["part"] == PART_CLASS

    crops = verification["crops"]
    for key in ("before", "after", "comparison"):
        path = Path(crops[key])
        assert path.is_file()
        assert path.stat().st_size > 0
    part_dir = pipeline.run_dir / PART_CLASS
    assert (part_dir / "before.jpg").is_file()
    assert (part_dir / "after.jpg").is_file()
    assert (part_dir / "comparison.jpg").is_file()
    assert (pipeline.run_dir / "events.jsonl").is_file()

    for event in events:
        assert "timestamp" in event
        assert event["run_id"] == "happy-run"

    assert events[-1]["event"] == "run_finished"
    assert events[-1]["states"][PART_CLASS] == "CONFIRMED_REMOVED"


def test_moving_camera_pan_away_never_triggers_removal(
    config_factory,
) -> None:
    config = config_factory(min_present_frames=3, min_absent_frames=3)
    sequence = [
        [anchor_detection(), part_detection()],
        [anchor_detection(), part_detection()],
        [anchor_detection(), part_detection()],
    ] + [[] for _ in range(10)]
    detector = ScriptedDetector(sequence)
    verifier = FakeVLMVerifier([])
    pipeline = PartRemovalPipeline(
        config,
        detector=detector,
        verifier=verifier,
        run_id="pan-away",
        echo_status=False,
    )

    run_sequence(pipeline, sequence)
    pipeline.finish()

    assert pipeline.machines[PART_CLASS].state == PartState.PRESENT
    assert verifier.calls == []
    events = read_events(pipeline)
    assert not [e for e in events if e["event"] == "removal_confirmed"]
    assert not [e for e in events if e["event"] == "verification_queued"]
    assert not [
        e
        for e in events
        if e["event"] == "state_change"
        and e.get("state") == "CANDIDATE_REMOVED"
    ]


def test_hand_occlusion_ignores_frames_and_never_calls_vlm(
    config_factory,
) -> None:
    config = config_factory(
        occluder_classes=("hand",),
        max_occlusion_overlap=0.15,
        min_present_frames=3,
        min_absent_frames=3,
    )
    hand = det("hand", (100.0, 80.0, 540.0, 430.0), 0.96, 77)
    sequence = [
        [anchor_detection(), part_detection()],
        [anchor_detection(), part_detection()],
        [anchor_detection(), part_detection()],
    ] + [[anchor_detection(), hand] for _ in range(8)]
    detector = ScriptedDetector(sequence)
    verifier = FakeVLMVerifier([])
    pipeline = PartRemovalPipeline(
        config,
        detector=detector,
        verifier=verifier,
        run_id="occlusion",
        echo_status=False,
    )

    run_sequence(pipeline, sequence)
    pipeline.finish()

    machine = pipeline.machines[PART_CLASS]
    assert machine.state == PartState.PRESENT
    assert machine.absent_frames == 0
    assert verifier.calls == []
    assert not [
        e
        for e in read_events(pipeline)
        if e["event"] in {"verification_queued", "removal_confirmed"}
    ]


def test_blurry_frames_are_ignored_and_do_not_call_vlm(
    config_factory,
) -> None:
    config = config_factory(
        min_sharpness=100.0,
        min_present_frames=3,
        min_absent_frames=3,
    )
    sequence = [
        [anchor_detection(), part_detection()],
        [anchor_detection(), part_detection()],
        [anchor_detection(), part_detection()],
    ] + [[anchor_detection()] for _ in range(8)]
    detector = ScriptedDetector(sequence)
    verifier = FakeVLMVerifier([])
    pipeline = PartRemovalPipeline(
        config,
        detector=detector,
        verifier=verifier,
        run_id="blurry",
        echo_status=False,
    )

    run_sequence(
        pipeline,
        sequence,
        blur_indices=set(range(3, 11)),
    )
    pipeline.finish()

    machine = pipeline.machines[PART_CLASS]
    assert machine.state == PartState.PRESENT
    assert machine.absent_frames == 0
    assert verifier.calls == []


def test_sharpest_present_and_absent_crops_are_used(
    config_factory,
) -> None:
    config = config_factory(
        min_sharpness=50.0,
        min_present_frames=3,
        min_absent_frames=3,
    )
    sequence = [
        [anchor_detection(), part_detection()],
        [anchor_detection(), part_detection()],
        [anchor_detection(), part_detection()],
        [anchor_detection()],
        [anchor_detection()],
        [anchor_detection()],
    ]
    detector = ScriptedDetector(sequence)
    verifier = FakeVLMVerifier(
        [VLMResult("removed", 0.95, "Absent in the after crop.")]
    )
    pipeline = PartRemovalPipeline(
        config,
        detector=detector,
        verifier=verifier,
        run_id="sharpest",
        echo_status=False,
    )

    baseline_frames = [make_frame(seed=1000 + i) for i in range(3)]
    absent_frames = [make_frame(seed=1000 + i) for i in range(3, 6)]
    run_sequence(pipeline, sequence)
    pipeline.wait_for_pending_verifications()
    pipeline.finish()

    assert verifier.calls == [PART_CLASS]
    expected_before_sharpness = max(
        compute_sharpness(extract_padded_crop(frame, ANCHOR_BOX, 0.15)[0])
        for frame in baseline_frames
    )
    expected_after_sharpness = max(
        compute_sharpness(extract_padded_crop(frame, ANCHOR_BOX, 0.15)[0])
        for frame in absent_frames
    )
    assert compute_sharpness(verifier.received_before[0]) == pytest.approx(
        expected_before_sharpness
    )
    assert compute_sharpness(verifier.received_after[0]) == pytest.approx(
        expected_after_sharpness
    )


def test_vlm_present_disagreement_never_confirms(
    config_factory,
) -> None:
    config = config_factory(
        min_present_frames=3,
        min_absent_frames=3,
        vlm_min_confidence=0.75,
    )
    sequence = [
        [anchor_detection(), part_detection()],
        [anchor_detection(), part_detection()],
        [anchor_detection(), part_detection()],
    ] + [[anchor_detection()] for _ in range(4)]
    detector = ScriptedDetector(sequence)
    verifier = FakeVLMVerifier(
        [VLMResult("present", 0.97, "The screw is still visible.")]
    )
    pipeline = PartRemovalPipeline(
        config,
        detector=detector,
        verifier=verifier,
        run_id="disagreement",
        echo_status=False,
    )

    run_sequence(pipeline, sequence)
    pipeline.wait_for_pending_verifications()
    pipeline.finish()

    assert pipeline.machines[PART_CLASS].state == PartState.PRESENT
    assert verifier.calls == [PART_CLASS]
    events = read_events(pipeline)
    assert not [e for e in events if e["event"] == "removal_confirmed"]
    verification = next(
        e for e in events if e["event"] == "vlm_verification"
    )
    assert verification["vlm"]["verdict"] == "present"
    assert verification["state"] == "PRESENT"


def test_vlm_uncertain_timeout_retries_only_after_cooldown(
    config_factory,
) -> None:
    config = config_factory(
        min_present_frames=2,
        min_absent_frames=2,
        verify_cooldown_sec=2.0,
        vlm_min_confidence=0.75,
    )
    sequence = [
        [anchor_detection(), part_detection()],
        [anchor_detection(), part_detection()],
        [anchor_detection()],
        [anchor_detection()],
    ]
    timestamps = [0.0, 1.0, 2.0, 3.0]
    detector = ScriptedDetector(sequence)
    verifier = FakeVLMVerifier(
        [
            VLMResult.uncertain(
                "VLM request timed out after 2s.", error="timeout"
            ),
            VLMResult("removed", 0.91, "Confirmed absent on retry."),
        ]
    )
    pipeline = PartRemovalPipeline(
        config,
        detector=detector,
        verifier=verifier,
        run_id="uncertain-retry",
        echo_status=False,
    )

    run_sequence(pipeline, sequence, timestamps=timestamps)
    pipeline.wait_for_pending_verifications()

    assert pipeline.machines[PART_CLASS].state == PartState.UNCERTAIN
    assert len(verifier.calls) == 1

    # Frames at 4.0 and 4.5 reach the absence threshold but stay inside the
    # cooldown window (2.0s from the attempt at t=3.0), so no retry is allowed.
    detector.sequence = [[anchor_detection()]]
    detector.calls = 0
    pipeline.process_frame(make_frame(seed=200), 4, 4.0)
    pipeline.process_frame(make_frame(seed=201), 5, 4.5)
    pipeline.wait_for_pending_verifications()
    assert len(verifier.calls) == 1
    assert pipeline.machines[PART_CLASS].state == PartState.UNCERTAIN

    pipeline.process_frame(make_frame(seed=202), 6, 5.1)
    pipeline.wait_for_pending_verifications()
    assert len(verifier.calls) == 2
    assert pipeline.machines[PART_CLASS].state == PartState.CONFIRMED_REMOVED
    pipeline.finish()

    events = read_events(pipeline)
    confirmed = [e for e in events if e["event"] == "removal_confirmed"]
    assert len(confirmed) == 1
    verifications = [
        e for e in events if e["event"] == "vlm_verification"
    ]
    assert [v["vlm"]["verdict"] for v in verifications] == [
        "uncertain",
        "removed",
    ]
    assert len(confirmed) == 1
    assert len(
        list((pipeline.run_dir / PART_CLASS).glob("attempt_*"))
    ) == 2


def test_multiple_parts_are_tracked_independently(
    config_factory,
) -> None:
    config = config_factory(
        part_anchor_map={
            "screw_a": "bracket_a",
            "clip_b": "housing_b",
        },
        min_present_frames=2,
        min_absent_frames=2,
        vlm_min_confidence=0.75,
    )
    both_present = [
        anchor_detection(),
        part_detection(),
        clip_anchor_detection(),
        clip_detection(),
    ]
    screw_missing = [
        anchor_detection(),
        clip_anchor_detection(),
        clip_detection(),
    ]
    both_missing = [anchor_detection(), clip_anchor_detection()]
    sequence = [
        both_present,
        both_present,
        screw_missing,
        screw_missing,
        both_missing,
        both_missing,
    ]
    detector = ScriptedDetector(sequence)
    verifier = FakeVLMVerifier(
        [
            VLMResult("removed", 0.9, "Screw is absent."),
            VLMResult("removed", 0.92, "Clip is absent."),
        ]
    )
    pipeline = PartRemovalPipeline(
        config,
        detector=detector,
        verifier=verifier,
        run_id="multi-part",
        echo_status=False,
    )

    # Baseline + screw absent while clip remains present.
    for index in range(4):
        pipeline.process_frame(make_frame(seed=1100 + index), index, float(index))
    pipeline.wait_for_pending_verifications()

    assert pipeline.machines["screw_a"].state == PartState.CONFIRMED_REMOVED
    assert pipeline.machines["clip_b"].state == PartState.PRESENT
    assert verifier.calls == ["screw_a"]

    # Clip disappears later. The already-confirmed screw must ignore frames.
    for index in range(4, 6):
        pipeline.process_frame(make_frame(seed=1100 + index), index, float(index))
    pipeline.wait_for_pending_verifications()
    pipeline.finish()

    assert pipeline.machines["screw_a"].state == PartState.CONFIRMED_REMOVED
    assert pipeline.machines["clip_b"].state == PartState.CONFIRMED_REMOVED
    assert verifier.calls == ["screw_a", "clip_b"]
    for part in ("screw_a", "clip_b"):
        assert (pipeline.run_dir / part / "before.jpg").is_file()
        assert (pipeline.run_dir / part / "after.jpg").is_file()


def test_live_processing_is_non_blocking_and_finish_drains_vlm(
    config_factory,
) -> None:
    config = config_factory(
        min_present_frames=2,
        min_absent_frames=2,
    )
    sequence = [
        [anchor_detection(), part_detection()],
        [anchor_detection(), part_detection()],
        [anchor_detection()],
        [anchor_detection()],
    ]

    started = threading.Event()
    release = threading.Event()

    class BlockingVerifier(BaseVLMVerifier):
        def __init__(self) -> None:
            self.calls = 0

        def verify(
            self,
            before_image: np.ndarray,
            after_image: np.ndarray,
            *,
            part_name: str,
            anchor_class: str,
        ) -> VLMResult:
            self.calls += 1
            started.set()
            # If capture were blocked on VLM latency, this would stall the
            # process_frame call below instead of returning promptly.
            if not release.wait(timeout=2.0):
                return VLMResult.uncertain("release timeout in test")
            return VLMResult("removed", 0.9, "Drained at finish.")

    verifier = BlockingVerifier()
    pipeline = PartRemovalPipeline(
        config,
        detector=ScriptedDetector(sequence),
        verifier=verifier,
        run_id="drain",
        echo_status=False,
    )

    run_sequence(pipeline, sequence)
    assert started.wait(timeout=1.0)
    assert pipeline.machines[PART_CLASS].state == PartState.VERIFYING
    release.set()

    # File-mode path: finish must await the in-flight request and apply the
    # result before writing run_finished / closing.
    pipeline.finish()
    assert pipeline.machines[PART_CLASS].state == PartState.CONFIRMED_REMOVED
    events = read_events(pipeline)
    assert events[-1]["event"] == "run_finished"
    assert events[-1]["states"][PART_CLASS] == "CONFIRMED_REMOVED"


def test_sync_vlm_retries_on_later_frames_but_async_waits(
    config_factory,
) -> None:
    config = config_factory(
        min_present_frames=2,
        min_absent_frames=2,
        verify_cooldown_sec=0.0,
    )
    sequence = [
        [anchor_detection(), part_detection()],
        [anchor_detection(), part_detection()],
        [anchor_detection()],
        [anchor_detection()],
        [anchor_detection()],
        [anchor_detection()],
    ]

    sync_verifier = FakeVLMVerifier(
        [
            VLMResult.uncertain("First attempt timed out.", error="timeout"),
            VLMResult("removed", 0.92, "Absent on the retry."),
        ]
    )
    sync_pipeline = PartRemovalPipeline(
        config,
        detector=ScriptedDetector(sequence),
        verifier=sync_verifier,
        run_id="sync-file",
        echo_status=False,
        sync_vlm=True,
    )
    run_sequence(sync_pipeline, sequence)
    sync_pipeline.finish()

    # The first uncertain result is applied before the next frame, so frames
    # 3-4 form a fresh absence window and retry within the same video.
    assert sync_verifier.calls == [PART_CLASS, PART_CLASS]
    assert (
        sync_pipeline.machines[PART_CLASS].state
        == PartState.CONFIRMED_REMOVED
    )

    release = threading.Event()

    class SlowVerifier(BaseVLMVerifier):
        def __init__(self) -> None:
            self.calls = 0

        def verify(
            self,
            before_image: np.ndarray,
            after_image: np.ndarray,
            *,
            part_name: str,
            anchor_class: str,
        ) -> VLMResult:
            self.calls += 1
            release.wait(timeout=2.0)
            return VLMResult.uncertain(
                "Pending during capture.", error="timeout"
            )

    async_verifier = SlowVerifier()
    async_pipeline = PartRemovalPipeline(
        config,
        detector=ScriptedDetector(sequence),
        verifier=async_verifier,
        run_id="async-file",
        echo_status=False,
        sync_vlm=False,
    )
    run_sequence(async_pipeline, sequence)
    assert async_pipeline.machines[PART_CLASS].state == PartState.VERIFYING

    release.set()
    async_pipeline.finish()

    assert async_verifier.calls == 1
    assert (
        async_pipeline.machines[PART_CLASS].state == PartState.UNCERTAIN
    )


def test_missing_yolo_weights_fails_with_actionable_message(
    config_factory,
    tmp_path: Path,
) -> None:
    missing = tmp_path / "does-not-exist.pt"
    config = config_factory(yolo_model_path=missing)

    try:
        UltralyticsDetector(config)
    except ModelNotFoundError as exc:
        message = str(exc)
        assert str(missing) in message
        assert "YOLO_MODEL_PATH" in message
        assert ".env" in message
    else:
        raise AssertionError("Expected ModelNotFoundError")
