from __future__ import annotations

import numpy as np

from part_removal.fusion import FusionDecision, FusionOutcome
from part_removal.models import Detection, PartState, VLMResult
from part_removal.state_machine import FrameObservation, PartStateMachine


def _observation(
    *,
    frame_index: int,
    timestamp: float,
    sharpness: float,
    part_present: bool,
) -> FrameObservation:
    anchor = Detection("bracket_a", 0.9, (10.0, 10.0, 110.0, 110.0))
    part = (
        Detection("screw_a", 0.8, (40.0, 40.0, 70.0, 70.0))
        if part_present
        else None
    )
    return FrameObservation(
        part_name="screw_a",
        anchor_class="bracket_a",
        frame_index=frame_index,
        timestamp=timestamp,
        anchor=anchor,
        part=part,
        part_present=part_present,
        crop=np.zeros((32, 32, 3), dtype=np.uint8),
        sharpness=sharpness,
        occluder_overlap=0.0,
    )


def _machine_at_present(
    *,
    min_absent_frames: int = 2,
    verify_cooldown_sec: float = 0.0,
    max_window_gap_sec: float = 5.0,
) -> PartStateMachine:
    machine = PartStateMachine(
        "screw_a",
        "bracket_a",
        min_present_frames=2,
        min_absent_frames=min_absent_frames,
        verify_cooldown_sec=verify_cooldown_sec,
        max_window_gap_sec=max_window_gap_sec,
    )
    machine.observe(
        _observation(
            frame_index=0,
            timestamp=0.0,
            sharpness=300.0,
            part_present=True,
        )
    )
    update = machine.observe(
        _observation(
            frame_index=1,
            timestamp=0.5,
            sharpness=200.0,
            part_present=True,
        )
    )
    assert machine.state == PartState.PRESENT
    assert update.transitions[-1].state == PartState.PRESENT
    return machine


def test_vlm_present_disagreement_starts_cooldown_before_retry() -> None:
    machine = _machine_at_present(
        min_absent_frames=2,
        verify_cooldown_sec=2.0,
    )

    machine.observe(
        _observation(
            frame_index=2,
            timestamp=1.0,
            sharpness=120.0,
            part_present=False,
        )
    )
    triggered = machine.observe(
        _observation(
            frame_index=3,
            timestamp=1.5,
            sharpness=130.0,
            part_present=False,
        )
    )
    assert triggered.job is not None
    assert machine.state == PartState.VERIFYING

    applied = machine.apply_verification(
        FusionDecision(
            FusionOutcome.PRESENT,
            "The VLM still sees the part.",
        ),
        VLMResult("present", 0.95, "Still visible."),
        triggered.job,
        now=10.0,
        frame_index=3,
    )
    assert applied.transitions[-1].state == PartState.PRESENT

    # The absence threshold is reached at t=10.2, but the PRESENT verdict just
    # applied at t=10.0 must suppress a second request until t=12.0.
    updates = [
        machine.observe(
            _observation(
                frame_index=frame_index,
                timestamp=timestamp,
                sharpness=sharpness,
                part_present=False,
            )
        )
        for frame_index, timestamp, sharpness in (
            (4, 10.1, 140.0),
            (5, 10.2, 150.0),
            (6, 11.0, 160.0),
            (7, 11.9, 170.0),
        )
    ]
    assert all(update.job is None for update in updates)
    assert machine.state == PartState.PRESENT
    assert machine.absent_frames == 4

    retried = machine.observe(
        _observation(
            frame_index=8,
            timestamp=12.0,
            sharpness=180.0,
            part_present=False,
        )
    )
    assert retried.job is not None
    assert machine.state == PartState.VERIFYING


def test_stale_absence_window_expires_but_present_state_survives() -> None:
    machine = _machine_at_present(
        min_absent_frames=3,
        max_window_gap_sec=5.0,
    )

    machine.observe(
        _observation(
            frame_index=2,
            timestamp=1.0,
            sharpness=120.0,
            part_present=False,
        )
    )
    machine.observe(
        _observation(
            frame_index=3,
            timestamp=1.5,
            sharpness=130.0,
            part_present=False,
        )
    )
    assert machine.absent_frames == 2

    # A 30-second pan-away produced no observations. This first frame after
    # the gap must not complete the old two-frame absence window.
    after_gap = machine.observe(
        _observation(
            frame_index=4,
            timestamp=31.5,
            sharpness=140.0,
            part_present=False,
        )
    )
    assert after_gap.job is None
    assert machine.state == PartState.PRESENT
    assert machine.absent_frames == 1

    machine.observe(
        _observation(
            frame_index=5,
            timestamp=32.0,
            sharpness=150.0,
            part_present=False,
        )
    )
    triggered = machine.observe(
        _observation(
            frame_index=6,
            timestamp=32.5,
            sharpness=160.0,
            part_present=False,
        )
    )
    assert triggered.job is not None
    assert triggered.job.missing_frames == 3


def test_long_pan_away_does_not_reset_a_locked_present_state() -> None:
    machine = _machine_at_present(max_window_gap_sec=5.0)

    update = machine.observe(
        _observation(
            frame_index=50,
            timestamp=60.0,
            sharpness=220.0,
            part_present=True,
        )
    )
    assert machine.state == PartState.PRESENT
    assert machine.absent_frames == 0
    assert update.transitions == []


def test_transition_uses_current_frame_while_crops_keep_sharpest_indices() -> None:
    machine = PartStateMachine(
        "screw_a",
        "bracket_a",
        min_present_frames=3,
        min_absent_frames=3,
        verify_cooldown_sec=0.0,
        max_window_gap_sec=5.0,
    )

    for frame_index, timestamp, sharpness in (
        (0, 0.0, 500.0),
        (1, 1.0, 100.0),
        (2, 2.0, 100.0),
    ):
        update = machine.observe(
            _observation(
                frame_index=frame_index,
                timestamp=timestamp,
                sharpness=sharpness,
                part_present=True,
            )
        )

    present = update.transitions[-1]
    assert present.state == PartState.PRESENT
    assert present.frame_index == 2
    assert present.timestamp == 2.0
    assert machine._before_frame_index == 0

    for frame_index, timestamp, sharpness in (
        (3, 3.0, 300.0),
        (4, 4.0, 500.0),
        (5, 5.0, 100.0),
    ):
        update = machine.observe(
            _observation(
                frame_index=frame_index,
                timestamp=timestamp,
                sharpness=sharpness,
                part_present=False,
            )
        )

    assert update.job is not None
    assert update.job.before_frame_index == 0
    assert update.job.after_frame_index == 4
    assert update.job.trigger_frame_index == 5
    for transition in update.transitions:
        assert transition.frame_index == 5
        assert transition.timestamp == 5.0
