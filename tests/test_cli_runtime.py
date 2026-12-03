from __future__ import annotations

import cv2
import pytest

from part_removal.cli import (
    _file_timestamp,
    _sync_vlm_for_source,
    build_parser,
)


class FakeCapture:
    def __init__(self, positions_ms: list[float]) -> None:
        self._positions = iter(positions_ms)

    def get(self, prop: int) -> float:
        assert prop == cv2.CAP_PROP_POS_MSEC
        return next(self._positions)


def test_vlm_mode_flags_parse() -> None:
    parser = build_parser()

    default = parser.parse_args(["--source", "video.mp4"])
    sync = parser.parse_args(["--source", "video.mp4", "--sync-vlm"])
    asynchronous = parser.parse_args(["--source", "0", "--async-vlm"])

    assert default.vlm_mode is None
    assert sync.vlm_mode == "sync"
    assert asynchronous.vlm_mode == "async"


def test_vlm_mode_defaults_to_sync_for_files_and_async_for_live() -> None:
    assert _sync_vlm_for_source(None, is_file=True)
    assert not _sync_vlm_for_source(None, is_file=False)
    assert _sync_vlm_for_source("sync", is_file=False)
    assert not _sync_vlm_for_source("async", is_file=True)


def test_file_timestamps_are_monotonically_non_decreasing() -> None:
    capture = FakeCapture([0.0, 2000.0, 0.0, 3000.0])

    timestamps = []
    previous = 0.0
    for frame_index in range(4):
        previous = _file_timestamp(
            capture,  # type: ignore[arg-type]
            frame_index,
            30.0,
            previous=previous,
        )
        timestamps.append(previous)

    assert timestamps == pytest.approx([0.0, 2.0, 2.0, 3.0])
    assert timestamps == sorted(timestamps)
