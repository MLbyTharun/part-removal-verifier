"""JSONL events, verification artifacts, console status, and overlays."""

from __future__ import annotations

import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import cv2
import numpy as np
from numpy.typing import NDArray

from .models import (
    AttemptArtifacts,
    FrameAnnotations,
    HUDEntry,
    PartState,
    VerificationJob,
)

_COLORS = {
    PartState.UNKNOWN: (180, 180, 180),
    PartState.PRESENT: (80, 210, 80),
    PartState.CANDIDATE_REMOVED: (0, 165, 255),
    PartState.VERIFYING: (0, 165, 255),
    PartState.UNCERTAIN: (0, 215, 255),
    PartState.CONFIRMED_REMOVED: (60, 60, 255),
}


class OutputManager:
    """Manage one run directory and its append-only event/artifact stream."""

    def __init__(
        self,
        output_dir: str | Path,
        *,
        run_id: str | None = None,
        echo_status: bool = True,
    ) -> None:
        self.base_output_dir = Path(output_dir).expanduser().resolve()
        self.run_id = run_id or _default_run_id()
        self.run_dir = self.base_output_dir / self.run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.events_path = self.run_dir / "events.jsonl"
        self._event_file = self.events_path.open("a", encoding="utf-8")
        self._attempt_counts: dict[str, int] = {}
        self._echo = echo_status

    def status(self, message: str) -> None:
        if self._echo:
            print(f"[{self.run_id}] {message}", flush=True)

    def write_event(self, event: str, **fields: Any) -> dict[str, Any]:
        record: dict[str, Any] = {
            "event": event,
            "run_id": self.run_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        record.update(fields)
        self._event_file.write(
            json.dumps(record, ensure_ascii=False, default=_json_default) + "\n"
        )
        self._event_file.flush()
        return record

    def next_attempt_number(self, part_name: str) -> int:
        number = self._attempt_counts.get(part_name, 0) + 1
        self._attempt_counts[part_name] = number
        return number

    def save_verification_attempt(
        self,
        job: VerificationJob,
    ) -> AttemptArtifacts:
        """Persist before/after/comparison images for one VLM attempt.

        Files live in per-attempt directories so retries are never
        overwritten. Convenience copies of the latest attempt are also written
        directly under the part directory as before.jpg/after.jpg/
        comparison.jpg.
        """

        attempt_number = self.next_attempt_number(job.part_name)
        job.attempt_number = attempt_number
        part_dir = self.run_dir / _safe_component(job.part_name)
        attempt_dir = part_dir / f"attempt_{attempt_number:03d}"
        attempt_dir.mkdir(parents=True, exist_ok=True)

        before_path = attempt_dir / "before.jpg"
        after_path = attempt_dir / "after.jpg"
        comparison_path = attempt_dir / "comparison.jpg"

        _write_jpeg(before_path, job.before_image)
        _write_jpeg(after_path, job.after_image)
        comparison = make_comparison_image(
            job.before_image,
            job.after_image,
            part_name=job.part_name,
            attempt_number=attempt_number,
            before_sharpness=job.before_sharpness,
            after_sharpness=job.after_sharpness,
        )
        _write_jpeg(comparison_path, comparison)

        # Latest-attempt convenience aliases.
        shutil.copyfile(before_path, part_dir / "before.jpg")
        shutil.copyfile(after_path, part_dir / "after.jpg")
        shutil.copyfile(comparison_path, part_dir / "comparison.jpg")

        return AttemptArtifacts(
            attempt_number=attempt_number,
            directory=attempt_dir,
            before_path=before_path,
            after_path=after_path,
            comparison_path=comparison_path,
        )

    def close(self) -> None:
        if not self._event_file.closed:
            self._event_file.flush()
            self._event_file.close()


def draw_overlay(
    frame: NDArray[np.uint8],
    annotations: FrameAnnotations,
) -> NDArray[np.uint8]:
    """Draw detections, quality/blur scores, and a per-part state HUD."""

    canvas = frame.copy()
    part_classes = {entry.part_name for entry in annotations.hud}
    anchor_classes = {entry.anchor_class for entry in annotations.hud}
    occluder_classes = set(annotations.occluder_classes)

    for detection in annotations.detections:
        if detection.class_name in occluder_classes:
            color = (40, 40, 220)
        elif detection.class_name in part_classes:
            color = (230, 180, 40)
        elif detection.class_name in anchor_classes:
            color = (60, 190, 60)
        else:
            continue
        x1, y1, x2, y2 = (int(round(v)) for v in detection.bbox_xyxy)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        label = f"{detection.class_name} {detection.confidence:.2f}"
        if detection.track_id is not None:
            label += f" #{detection.track_id}"
        _draw_text_with_background(
            canvas,
            label,
            (x1, max(15, y1 - 6)),
            color,
            font_scale=0.45,
        )

    if annotations.hud:
        _draw_hud(canvas, annotations.hud)
    return canvas


def make_comparison_image(
    before_image: NDArray[np.uint8],
    after_image: NDArray[np.uint8],
    *,
    part_name: str,
    attempt_number: int,
    before_sharpness: float,
    after_sharpness: float,
) -> NDArray[np.uint8]:
    """Create a labeled side-by-side before/after JPEG-ready image."""

    panel_width, panel_height = 480, 360
    header_height = 50
    before_panel = _fit_panel(
        before_image,
        panel_width,
        panel_height,
        header=f"BEFORE  sharp={before_sharpness:.0f}",
    )
    after_panel = _fit_panel(
        after_image,
        panel_width,
        panel_height,
        header=f"AFTER  sharp={after_sharpness:.0f}",
    )
    body = np.hstack([before_panel, after_panel])
    canvas = np.zeros(
        (body.shape[0] + header_height, body.shape[1], 3), dtype=np.uint8
    )
    canvas[:header_height] = (32, 32, 36)
    canvas[header_height:] = body
    title = (
        f"PART: {_as_ascii(part_name)}   |   VERIFICATION ATTEMPT "
        f"{attempt_number:03d}   |   SAME MOUNTING AREA"
    )
    cv2.putText(
        canvas,
        title,
        (14, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (245, 245, 245),
        1,
        cv2.LINE_AA,
    )
    cv2.line(
        canvas,
        (panel_width, header_height),
        (panel_width, canvas.shape[0]),
        (245, 245, 245),
        2,
    )
    return canvas


def _fit_panel(
    image: NDArray[np.uint8],
    width: int,
    height: int,
    *,
    header: str,
) -> NDArray[np.uint8]:
    panel = np.zeros((height, width, 3), dtype=np.uint8)
    if image is not None and image.size:
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        source_h, source_w = image.shape[:2]
        scale = min(width / source_w, height / source_h)
        resized = cv2.resize(
            image,
            (max(1, int(source_w * scale)), max(1, int(source_h * scale))),
            interpolation=cv2.INTER_AREA,
        )
        y = (height - resized.shape[0]) // 2
        x = (width - resized.shape[1]) // 2
        panel[y : y + resized.shape[0], x : x + resized.shape[1]] = resized

    _draw_text_with_background(
        panel,
        header,
        (10, 28),
        (245, 245, 245),
        font_scale=0.6,
    )
    return panel


def _draw_hud(
    canvas: NDArray[np.uint8],
    hud_entries: tuple[HUDEntry, ...],
) -> None:
    line_height = 22
    width = 500
    height = 14 + line_height * len(hud_entries)
    overlay = canvas.copy()
    cv2.rectangle(overlay, (8, 8), (8 + width, 8 + height), (15, 15, 18), -1)
    cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0, canvas)

    y = 28
    for entry in hud_entries:
        state_color = _COLORS.get(entry.state, (220, 220, 220))
        parts = [
            f"{entry.part_name} -> {entry.anchor_class}",
            f"[{entry.state.value}]",
        ]
        if entry.sharpness is not None:
            parts.append(f"sharp={entry.sharpness:.0f}")
        if entry.state == PartState.UNCERTAIN and entry.missing_frames:
            parts.append(f"missing={entry.missing_frames}")
        if entry.quality_reason:
            parts.append(entry.quality_reason)
        text = "  ".join(parts)
        cv2.putText(
            canvas,
            _as_ascii(text),
            (18, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            state_color,
            1,
            cv2.LINE_AA,
        )
        y += line_height


def _draw_text_with_background(
    image: NDArray[np.uint8],
    text: str,
    origin: tuple[int, int],
    color: tuple[int, int, int],
    *,
    font_scale: float,
) -> None:
    x, y = origin
    (text_w, text_h), baseline = cv2.getTextSize(
        text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1
    )
    cv2.rectangle(
        image,
        (x, y - text_h - 4),
        (x + text_w + 4, y + baseline),
        (20, 20, 22),
        -1,
    )
    cv2.putText(
        image,
        text,
        (x + 2, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        color,
        1,
        cv2.LINE_AA,
    )


def _write_jpeg(path: Path, image: NDArray[np.uint8]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if image is None or image.size == 0:
        raise ValueError(f"Refusing to write an empty crop to {path}")
    success = cv2.imwrite(
        str(path), image, [int(cv2.IMWRITE_JPEG_QUALITY), 95]
    )
    if not success:
        raise OSError(f"OpenCV could not write image: {path}")


def _safe_component(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9 ._-]+", "_", value).strip(" .")
    return cleaned or "part"


def _default_run_id() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"run_{stamp}_{uuid4().hex[:6]}"


def _as_ascii(value: str) -> str:
    return value.encode("ascii", errors="replace").decode("ascii")


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, PartState):
        return value.value
    return str(value)
