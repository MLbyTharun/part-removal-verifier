from __future__ import annotations

import time

import numpy as np

from part_removal.frame_grabber import LatestFrameGrabber


class FakeCapture:
    def __init__(self, frames: list[np.ndarray]) -> None:
        self._frames = list(frames)
        self.released = False

    def read(self) -> tuple[bool, np.ndarray | None]:
        if not self._frames:
            return False, None
        return True, self._frames.pop(0)

    def release(self) -> None:
        self.released = True


def _wait_until(predicate, timeout: float = 1.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.005)
    raise AssertionError("condition was not reached before timeout")


def test_grabber_keeps_only_the_latest_frame() -> None:
    frames = [
        np.full((2, 2, 3), value, dtype=np.uint8) for value in (10, 20, 30)
    ]
    capture = FakeCapture(frames)
    grabber = LatestFrameGrabber(capture)  # type: ignore[arg-type]

    # Simulate a consumer slower than the stream: by the time it reads, the
    # grabber has consumed all frames and retained only the newest one.
    _wait_until(lambda: grabber.ended)

    ok, frame = grabber.read(timeout=1.0)
    assert ok
    assert frame is not None
    assert int(frame[0, 0, 0]) == 30

    # That frame was already consumed; EOF follows rather than replaying it.
    ended, none_frame = grabber.read(timeout=0.1)
    assert not ended
    assert none_frame is None

    grabber.close()
    assert capture.released
