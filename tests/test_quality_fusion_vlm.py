from __future__ import annotations

import cv2
import httpx
import numpy as np
import pytest

from part_removal.fusion import FusionOutcome, fuse_verification
from part_removal.models import Detection, VLMResult
from part_removal.quality import (
    assess_anchor_quality,
    part_is_associated,
    padded_bbox,
)
from part_removal.vlm_verifier import (
    OpenAICompatibleVLMVerifier,
    parse_vlm_response,
)


def _sharp_frame() -> np.ndarray:
    rng = np.random.default_rng(7)
    frame = rng.integers(0, 255, size=(480, 640, 3), dtype=np.uint8)
    return cv2.GaussianBlur(frame, (3, 3), 0)


def _anchor() -> Detection:
    return Detection("bracket_a", 0.9, (200.0, 120.0, 460.0, 380.0))


def test_crop_quality_uses_anchor_region_and_quality_checks() -> None:
    frame = _sharp_frame()
    anchor = _anchor()
    quality = assess_anchor_quality(
        frame,
        anchor,
        [anchor],
        min_sharpness=50.0,
        min_anchor_box_px=48,
        max_occlusion_overlap=0.15,
        occluder_classes=(),
        padding_ratio=0.15,
    )
    assert quality.ok
    assert quality.crop is not None
    assert quality.crop.shape[0] > anchor.height
    assert quality.sharpness > 50.0

    occluder = Detection(
        "hand", 0.95, (150.0, 80.0, 520.0, 420.0)
    )
    occluded = assess_anchor_quality(
        frame,
        anchor,
        [anchor, occluder],
        min_sharpness=50.0,
        min_anchor_box_px=48,
        max_occlusion_overlap=0.15,
        occluder_classes=("hand",),
        padding_ratio=0.15,
    )
    assert not occluded.ok
    assert occluded.reason == "anchor_occluded"
    assert occluded.occlusion_overlap > 0.15

    tiny_anchor = Detection("bracket_a", 0.9, (100.0, 100.0, 120.0, 120.0))
    tiny = assess_anchor_quality(
        frame,
        tiny_anchor,
        [tiny_anchor],
        min_sharpness=50.0,
        min_anchor_box_px=48,
        max_occlusion_overlap=0.15,
        occluder_classes=(),
        padding_ratio=0.15,
    )
    assert not tiny.ok
    assert tiny.reason == "anchor_too_small"


def test_blur_is_measured_on_the_anchor_crop() -> None:
    frame = _sharp_frame()
    anchor = _anchor()
    # Blur only the padded anchor area. A whole-frame sharpness heuristic
    # would pass this frame, but the anchor-specific check must fail it.
    padded = padded_bbox(anchor.bbox_xyxy, 0.15, 640, 480)
    assert padded is not None
    x1, y1, x2, y2 = (int(v) for v in padded)
    frame[y1:y2, x1:x2] = cv2.GaussianBlur(
        frame[y1:y2, x1:x2], (31, 31), 0
    )
    quality = assess_anchor_quality(
        frame,
        anchor,
        [anchor],
        min_sharpness=50.0,
        min_anchor_box_px=48,
        max_occlusion_overlap=0.15,
        occluder_classes=(),
        padding_ratio=0.15,
    )
    assert not quality.ok
    assert quality.reason == "anchor_blurry"


def test_part_association_accepts_center_or_overlap() -> None:
    anchor_area = padded_bbox((100.0, 100.0, 300.0, 300.0), 0.1, 640, 480)
    assert anchor_area is not None
    centered = Detection("part", 0.9, (150.0, 150.0, 170.0, 170.0))
    assert part_is_associated(centered.bbox_xyxy, anchor_area)
    outside = Detection("part", 0.9, (500.0, 400.0, 520.0, 420.0))
    assert not part_is_associated(outside.bbox_xyxy, anchor_area)


def test_fusion_never_confirms_without_both_signals() -> None:
    high = VLMResult("removed", 0.9, "gone")
    low = VLMResult("removed", 0.5, "maybe gone")
    present = VLMResult("present", 0.9, "still there")
    uncertain = VLMResult.uncertain("timeout")

    assert (
        fuse_verification(
            high,
            vlm_min_confidence=0.75,
            yolo_candidate_removed=True,
        ).outcome
        == FusionOutcome.CONFIRMED_REMOVED
    )
    assert (
        fuse_verification(
            low,
            vlm_min_confidence=0.75,
            yolo_candidate_removed=True,
        ).outcome
        == FusionOutcome.UNCERTAIN
    )
    assert (
        fuse_verification(
            present,
            vlm_min_confidence=0.75,
            yolo_candidate_removed=True,
        ).outcome
        == FusionOutcome.PRESENT
    )
    assert (
        fuse_verification(
            high,
            vlm_min_confidence=0.75,
            yolo_candidate_removed=False,
        ).outcome
        == FusionOutcome.UNCERTAIN
    )
    assert (
        fuse_verification(
            uncertain,
            vlm_min_confidence=0.75,
            yolo_candidate_removed=True,
        ).outcome
        == FusionOutcome.UNCERTAIN
    )


def test_vlm_json_parser_accepts_fences_and_rejects_malformed() -> None:
    fenced = """```json
    {"verdict": "removed", "confidence": 0.91, "reason": "Screw absent"}
    ```"""
    parsed = parse_vlm_response(fenced)
    assert parsed.verdict == "removed"
    assert parsed.confidence == pytest.approx(0.91)
    assert parsed.reason == "Screw absent"

    noisy = (
        'The answer is: {"verdict": "present", "confidence": "0.82", '
        '"reason": "Still visible"}'
    )
    parsed_noisy = parse_vlm_response(noisy)
    assert parsed_noisy.verdict == "present"
    assert parsed_noisy.confidence == pytest.approx(0.82)

    malformed = parse_vlm_response("I think it might be gone.")
    assert malformed.verdict == "uncertain"
    assert malformed.confidence == 0.0
    assert malformed.error == "invalid_json"
    assert "parse" in malformed.reason.lower()

    bad_confidence = parse_vlm_response(
        '{"verdict": "removed", "confidence": null, "reason": "gone"}'
    )
    assert bad_confidence.verdict == "uncertain"
    assert bad_confidence.confidence == 0.0


def test_vlm_request_uses_two_zoomed_images_and_reasoning_setting(
    config_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = config_factory(
        vlm_base_url="http://localhost:8000/v1",
        vlm_reasoning_effort="low",
    )
    captured: dict = {}

    class FakeResponse:
        text = '{"choices":[{"message":{"content":"..."}}]}'
        status_code = 200

        def raise_for_status(self):
            return None

        def json(self):
            return {
                "choices": [
                    {
                        "message": {
                            "content": (
                                '{"verdict": "removed", "confidence": 0.88, '
                                '"reason": "Mounting area is empty."}'
                            )
                        }
                    }
                ]
            }

    class FakeClient:
        def __init__(self, *args, **kwargs):
            captured["timeout"] = kwargs.get("timeout")

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, traceback):
            return False

        def post(self, url, headers, json):
            captured["url"] = url
            captured["headers"] = headers
            captured["payload"] = json
            return FakeResponse()

    monkeypatch.setattr(
        "part_removal.vlm_verifier.httpx.Client", FakeClient
    )
    verifier = OpenAICompatibleVLMVerifier(config)
    crop = _sharp_frame()[120:380, 180:460]
    result = verifier.verify(
        crop,
        crop,
        part_name="screw_a",
        anchor_class="bracket_a",
    )

    assert result.verdict == "removed"
    assert result.confidence == pytest.approx(0.88)
    assert captured["url"] == "http://localhost:8000/v1/chat/completions"
    assert captured["headers"]["Authorization"] == "Bearer test-key"
    payload = captured["payload"]
    assert payload["reasoning_effort"] == "low"
    user_content = payload["messages"][1]["content"]
    image_parts = [
        item for item in user_content if item.get("type") == "image_url"
    ]
    assert len(image_parts) == 2
    assert all(
        part["image_url"]["url"].startswith("data:image/jpeg;base64,")
        for part in image_parts
    )


def test_vlm_timeout_returns_uncertain_without_raising(
    config_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = config_factory()

    class TimeoutClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, traceback):
            return False

        def post(self, *args, **kwargs):
            raise httpx.ReadTimeout("simulated timeout")

    monkeypatch.setattr(
        "part_removal.vlm_verifier.httpx.Client", TimeoutClient
    )
    verifier = OpenAICompatibleVLMVerifier(config)
    result = verifier.verify(
        _sharp_frame()[120:380, 180:460],
        _sharp_frame()[120:380, 180:460],
        part_name="screw_a",
        anchor_class="bracket_a",
    )

    assert result.verdict == "uncertain"
    assert result.confidence == 0.0
    assert "timed out" in result.reason.lower()
    assert result.error
