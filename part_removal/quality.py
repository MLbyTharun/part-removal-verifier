"""Anchor-centric frame quality checks and zoomed crop extraction."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Sequence

import cv2
import numpy as np
from numpy.typing import NDArray

from .models import AnchorQuality, BBoxXYXY, Detection

# A part whose center is outside the padded anchor is still considered
# attached when at least this fraction of the part box overlaps the anchor.
PART_OVERLAP_FRACTION = 0.10

# Sharpness is scale-normalized by resizing the anchor crop to this width
# before measuring Laplacian variance. Without this, moving closer/farther
# changes the apparent sharpness and makes MIN_SHARPNESS camera-distance
# dependent.
SHARPNESS_REFERENCE_WIDTH = 256


def padded_bbox(
    bbox_xyxy: BBoxXYXY,
    padding_ratio: float,
    frame_width: int,
    frame_height: int,
) -> BBoxXYXY | None:
    """Expand a box and clamp it to the frame, returning integer coordinates."""

    x1, y1, x2, y2 = (float(value) for value in bbox_xyxy)
    width = max(0.0, x2 - x1)
    height = max(0.0, y2 - y1)
    pad_x = width * max(0.0, padding_ratio)
    pad_y = height * max(0.0, padding_ratio)
    left = max(0, int(np.floor(x1 - pad_x)))
    top = max(0, int(np.floor(y1 - pad_y)))
    right = min(frame_width, int(np.ceil(x2 + pad_x)))
    bottom = min(frame_height, int(np.ceil(y2 + pad_y)))
    if right <= left or bottom <= top:
        return None
    return (float(left), float(top), float(right), float(bottom))


def intersection_area(one: BBoxXYXY, two: BBoxXYXY) -> float:
    left = max(one[0], two[0])
    top = max(one[1], two[1])
    right = min(one[2], two[2])
    bottom = min(one[3], two[3])
    return max(0.0, right - left) * max(0.0, bottom - top)


def bbox_area(bbox: BBoxXYXY) -> float:
    return max(0.0, bbox[2] - bbox[0]) * max(0.0, bbox[3] - bbox[1])


def overlap_fraction(reference: BBoxXYXY, other: BBoxXYXY) -> float:
    """Fraction of ``reference`` covered by ``other``."""

    area = bbox_area(reference)
    if area <= 0.0:
        return 0.0
    return min(1.0, intersection_area(reference, other) / area)


def union_overlap_fraction(
    reference: BBoxXYXY,
    boxes: Iterable[BBoxXYXY],
) -> float:
    """Fraction of ``reference`` covered by the union of ``boxes``.

    Overlapping occluder detections must not be counted twice. This uses an
    exact rectangle-union sweep (x slabs with merged y intervals), so a hand
    plus a tool can jointly exceed MAX_OCCLUSION_OVERLAP even when neither
    box does so individually.
    """

    reference_area = bbox_area(reference)
    if reference_area <= 0.0:
        return 0.0

    clipped: list[BBoxXYXY] = []
    for box in boxes:
        x1 = max(reference[0], float(box[0]))
        y1 = max(reference[1], float(box[1]))
        x2 = min(reference[2], float(box[2]))
        y2 = min(reference[3], float(box[3]))
        if x2 > x1 and y2 > y1:
            clipped.append((x1, y1, x2, y2))
    if not clipped:
        return 0.0

    x_edges = sorted({edge for box in clipped for edge in (box[0], box[2])})
    covered = 0.0
    for left, right in zip(x_edges, x_edges[1:]):
        if right <= left:
            continue
        intervals = sorted(
            (box[1], box[3])
            for box in clipped
            if box[0] <= left and box[2] >= right
        )
        if not intervals:
            continue
        merged_length = 0.0
        current_start, current_end = intervals[0]
        for start, end in intervals[1:]:
            if start > current_end:
                merged_length += current_end - current_start
                current_start, current_end = start, end
            else:
                current_end = max(current_end, end)
        merged_length += current_end - current_start
        covered += (right - left) * merged_length

    return min(1.0, covered / reference_area)


def part_is_associated(
    part_bbox: BBoxXYXY,
    anchor_padded_bbox: BBoxXYXY,
) -> bool:
    """Return True when the part center or a meaningful overlap is on-anchor."""

    center_x = (part_bbox[0] + part_bbox[2]) / 2.0
    center_y = (part_bbox[1] + part_bbox[3]) / 2.0
    if (
        anchor_padded_bbox[0] <= center_x <= anchor_padded_bbox[2]
        and anchor_padded_bbox[1] <= center_y <= anchor_padded_bbox[3]
    ):
        return True

    part_area = bbox_area(part_bbox)
    if part_area <= 0.0:
        return False
    overlap = intersection_area(part_bbox, anchor_padded_bbox) / part_area
    return overlap >= PART_OVERLAP_FRACTION


def compute_sharpness(image_bgr: NDArray[np.uint8]) -> float:
    """Scale-normalized Laplacian variance, a standard focus score.

    The grayscale crop is resized to ``SHARPNESS_REFERENCE_WIDTH`` (preserving
    aspect ratio) before measuring. This keeps the same physical blur level
    scored consistently as the camera moves closer or farther from the part.
    """

    if image_bgr is None or image_bgr.size == 0:
        return 0.0
    if image_bgr.ndim == 3:
        if image_bgr.shape[2] == 1:
            gray = image_bgr[:, :, 0]
        elif image_bgr.shape[2] == 4:
            gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGRA2GRAY)
        else:
            gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    else:
        gray = image_bgr

    height, width = gray.shape[:2]
    if width > 0 and height > 0 and width != SHARPNESS_REFERENCE_WIDTH:
        scale = SHARPNESS_REFERENCE_WIDTH / float(width)
        resized_height = max(1, int(round(height * scale)))
        interpolation = (
            cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        )
        gray = cv2.resize(
            gray,
            (SHARPNESS_REFERENCE_WIDTH, resized_height),
            interpolation=interpolation,
        )

    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def extract_padded_crop(
    frame: NDArray[np.uint8],
    anchor_bbox: BBoxXYXY,
    padding_ratio: float,
) -> tuple[NDArray[np.uint8] | None, BBoxXYXY | None]:
    """Extract a BGR anchor crop with padding, clamped to the frame."""

    if frame is None or frame.size == 0:
        return None, None
    height, width = frame.shape[:2]
    crop_bbox = padded_bbox(anchor_bbox, padding_ratio, width, height)
    if crop_bbox is None:
        return None, None
    x1, y1, x2, y2 = (int(round(value)) for value in crop_bbox)
    crop = frame[y1:y2, x1:x2].copy()
    if crop.size == 0:
        return None, None
    return crop, crop_bbox


def assess_anchor_quality(
    frame: NDArray[np.uint8],
    anchor: Detection,
    detections: Sequence[Detection],
    *,
    min_sharpness: float,
    min_anchor_box_px: int,
    max_occlusion_overlap: float,
    occluder_classes: Iterable[str],
    padding_ratio: float,
) -> AnchorQuality:
    """Evaluate one anchor using size, occlusion, and anchor-crop sharpness.

    Sharpness is intentionally measured on the padded anchor crop (the exact
    zoomed region sent to the VLM), not on the full frame. A globally sharp
    frame can still contain a blurred hand-held part area, and vice versa.
    Occlusion is the union coverage of every configured occluder over that
    padded anchor area, so multiple simultaneous occluders cannot evade the
    threshold by each covering only a small part separately.
    """

    crop, crop_bbox = extract_padded_crop(frame, anchor.bbox_xyxy, padding_ratio)
    anchor_area = bbox_area(anchor.bbox_xyxy)
    occluder_set = set(occluder_classes)
    occluder_boxes = [
        detection.bbox_xyxy
        for detection in detections
        if detection.class_name in occluder_set
    ]

    occlusion_reference = (
        crop_bbox if crop_bbox is not None else anchor.bbox_xyxy
    )
    union_overlap = union_overlap_fraction(
        occlusion_reference, occluder_boxes
    )

    sharpness = compute_sharpness(crop) if crop is not None else 0.0
    size_ok = (
        anchor.width >= float(min_anchor_box_px)
        and anchor.height >= float(min_anchor_box_px)
        and anchor_area > 0.0
    )

    reason: str | None = None
    if not size_ok:
        reason = "anchor_too_small"
    elif union_overlap > max_occlusion_overlap:
        reason = "anchor_occluded"
    elif sharpness < min_sharpness:
        reason = "anchor_blurry"
    elif crop is None:
        reason = "anchor_crop_empty"

    return AnchorQuality(
        ok=reason is None,
        reason=reason,
        sharpness=sharpness,
        padded_bbox=crop_bbox,
        crop=crop,
        occlusion_overlap=union_overlap,
        size_ok=size_ok,
    )
