"""Latest-frame capture for live sources.

OpenCV's ``VideoCapture`` queues decoded frames internally. When YOLO
inference is slower than the camera/stream, reading one frame per inference
lets that queue grow into multi-second latency. A small grabber thread reads
continuously and retains only the newest frame, so the consumer always works
on current video.
"""

from __future__ import annotations

import threading
import time

import cv2
import numpy as np
from numpy.typing import NDArray


class LatestFrameGrabber:
    """Continuously drain a live capture while keeping only its latest frame."""

    def __init__(self, capture: cv2.VideoCapture) -> None:
        self._capture = capture
        self._condition = threading.Condition()
        self._latest_frame: NDArray[np.uint8] | None = None
        self._latest_id = 0
        self._consumed_id = 0
        self._ended = False
        self._closed = False
        self._thread = threading.Thread(
            target=self._run,
            name="live-frame-grabber",
            daemon=True,
        )
        self._thread.start()

    def read(
        self,
        timeout: float = 5.0,
    ) -> tuple[bool, NDArray[np.uint8] | None]:
        """Wait for a frame newer than the last returned one.

        Intermediate frames are intentionally skipped; only the most recent
        decoded image is returned. ``False`` means the stream ended, the
        grabber was closed, or the timeout elapsed.
        """

        deadline = time.monotonic() + max(0.0, timeout)
        with self._condition:
            while True:
                if self._latest_id > self._consumed_id:
                    self._consumed_id = self._latest_id
                    assert self._latest_frame is not None
                    return True, self._latest_frame
                if self._ended or self._closed:
                    return False, None

                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return False, None
                self._condition.wait(remaining)

    @property
    def ended(self) -> bool:
        """True once the source reached EOF or failed."""

        with self._condition:
            return self._ended

    def _run(self) -> None:
        while True:
            with self._condition:
                if self._closed:
                    return

            try:
                ok, frame = self._capture.read()
            except Exception:  # noqa: BLE001 - capture failure ends the stream
                ok, frame = False, None

            if not ok or frame is None:
                with self._condition:
                    self._ended = True
                    self._condition.notify_all()
                return

            with self._condition:
                if self._closed:
                    return
                self._latest_frame = frame
                self._latest_id += 1
                self._condition.notify_all()

    def close(self) -> None:
        """Stop the grabber and release the underlying capture."""

        with self._condition:
            if self._closed:
                return
            self._closed = True
            self._condition.notify_all()

        # Releasing first helps unblock a capture read waiting on a network
        # stream. The daemon thread is also joined so normal shutdown is clean.
        self._capture.release()
        self._thread.join(timeout=2.0)
