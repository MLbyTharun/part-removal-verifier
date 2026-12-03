"""OpenAI-compatible vision verification and defensive response parsing."""

from __future__ import annotations

import base64
import json
from abc import ABC, abstractmethod
from typing import Any

import cv2
import httpx
import numpy as np
from numpy.typing import NDArray

from .config import Config
from .models import VLMResult

SYSTEM_PROMPT = (
    "You are a precise visual quality inspector for an assembly verification "
    "pipeline. You compare close-up crops of the exact same mounting area. "
    "You must never guess. Return strict JSON only."
)

# Explicit labels immediately before each image are important for small
# 2B-4B local VLMs, which can otherwise mix up the before/after crops.
BEFORE_IMAGE_LABEL = "Image 1 (BEFORE — part present):"
AFTER_IMAGE_LABEL = "Image 2 (AFTER — inspect whether part was removed):"

USER_PROMPT_TEMPLATE = """You are given two zoomed-in images of the same mounting area.

Image 1 (BEFORE): the part "{part}" was confidently visible on anchor "{anchor}".
Image 2 (AFTER): temporal tracking says the part may now be removed.

Compare the exact same mounting area, not lighting or camera-angle differences.
Use only visible evidence from these crops.

Rules:
- "removed": the part is clearly absent AND the mounting area is clearly visible.
- "present": the part is still visible, partially visible, or recognizable.
- "uncertain": blur, occlusion, a different area, or any ambiguity. Never guess.
- If you cannot see the mounting area in both images, answer "uncertain".

Return strict JSON only, with no markdown fences and no extra text. Use this
exact object shape, with "verdict" set to exactly one of "removed", "present",
or "uncertain":
{{"verdict": "uncertain", "confidence": 0.0, "reason": "short visual explanation"}}
Confidence must be a number from 0.0 to 1.0.
"""


class BaseVLMVerifier(ABC):
    """Verification interface used by the async worker and tests."""

    @abstractmethod
    def verify(
        self,
        before_image: NDArray[np.uint8],
        after_image: NDArray[np.uint8],
        *,
        part_name: str,
        anchor_class: str,
    ) -> VLMResult:
        """Compare before/after anchor crops and return a normalized result."""


class OpenAICompatibleVLMVerifier(BaseVLMVerifier):
    """VLM verifier for Ollama, vLLM, llama.cpp, and hosted OpenAI APIs."""

    def __init__(self, config: Config) -> None:
        self._config = config
        self._url = config.vlm_chat_completions_url

    def verify(
        self,
        before_image: NDArray[np.uint8],
        after_image: NDArray[np.uint8],
        *,
        part_name: str,
        anchor_class: str,
    ) -> VLMResult:
        # Verification runs in a background thread. Every failure path must
        # return an uncertain result instead of raising into that worker.
        try:
            before_uri = _to_jpeg_data_uri(
                before_image, self._config.vlm_max_image_edge
            )
            after_uri = _to_jpeg_data_uri(
                after_image, self._config.vlm_max_image_edge
            )
            payload: dict[str, Any] = {
                "model": self._config.vlm_model,
                "temperature": 0.0,
                "max_tokens": self._config.vlm_max_tokens,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": USER_PROMPT_TEMPLATE.format(
                                    part=part_name,
                                    anchor=anchor_class,
                                ),
                            },
                            {
                                "type": "text",
                                "text": BEFORE_IMAGE_LABEL,
                            },
                            {
                                "type": "image_url",
                                "image_url": {"url": before_uri},
                            },
                            {
                                "type": "text",
                                "text": AFTER_IMAGE_LABEL,
                            },
                            {
                                "type": "image_url",
                                "image_url": {"url": after_uri},
                            },
                        ],
                    },
                ],
            }
            if self._config.vlm_reasoning_effort:
                payload["reasoning_effort"] = (
                    self._config.vlm_reasoning_effort
                )

            headers = {"Content-Type": "application/json"}
            if self._config.vlm_api_key:
                headers["Authorization"] = (
                    f"Bearer {self._config.vlm_api_key}"
                )
            timeout = httpx.Timeout(self._config.vlm_timeout_sec)
            with httpx.Client(timeout=timeout) as client:
                response = client.post(
                    self._url, headers=headers, json=payload
                )
                response.raise_for_status()

            try:
                body = response.json()
            except ValueError as exc:
                return VLMResult.uncertain(
                    "VLM response was not valid JSON "
                    f"(HTTP body could not be decoded): {exc}",
                    error=str(exc),
                    raw_response=response.text[:2000],
                )

            raw_content = _extract_message_content(body)
            if raw_content is None:
                return VLMResult.uncertain(
                    "VLM response did not contain choices[0].message.content.",
                    error="missing_message_content",
                    raw_response=response.text[:2000],
                )
            return parse_vlm_response(raw_content)

        except httpx.TimeoutException:
            message = (
                "VLM request timed out after "
                f"{self._config.vlm_timeout_sec:g}s."
            )
            return VLMResult.uncertain(message, error=message)
        except httpx.HTTPStatusError as exc:
            detail = _safe_body_snippet(exc.response)
            message = (
                f"VLM HTTP {exc.response.status_code} error from "
                f"{self._url}: {detail}"
            )
            return VLMResult.uncertain(message, error=message)
        except httpx.HTTPError as exc:
            message = f"VLM HTTP request failed: {exc}"
            return VLMResult.uncertain(message, error=message)
        except Exception as exc:  # noqa: BLE001 - worker must never crash
            message = f"VLM verification failed unexpectedly: {exc}"
            return VLMResult.uncertain(message, error=message)


def parse_vlm_response(raw: str) -> VLMResult:
    """Parse a VLM answer defensively, tolerating markdown fences.

    Any malformed, incomplete, or out-of-range answer becomes ``uncertain``
    with confidence 0.0. It can never accidentally satisfy the confirmation
    threshold.
    """

    if not isinstance(raw, str) or not raw.strip():
        return VLMResult.uncertain(
            "VLM returned an empty response.",
            error="empty_response",
            raw_response=raw if isinstance(raw, str) else None,
        )

    text = _strip_markdown_fences(raw).strip()
    decoded = _decode_first_verdict_object(text)
    if decoded is None:
        return VLMResult.uncertain(
            "Could not parse a strict JSON verdict object from the VLM "
            "response.",
            error="invalid_json",
            raw_response=raw[:2000],
        )

    verdict_raw = decoded.get("verdict")
    if not isinstance(verdict_raw, str):
        return VLMResult.uncertain(
            "VLM JSON is missing a string 'verdict'.",
            error="missing_verdict",
            raw_response=raw[:2000],
        )
    verdict = verdict_raw.strip().lower()
    if verdict not in {"removed", "present", "uncertain"}:
        return VLMResult.uncertain(
            f"VLM returned an unsupported verdict {verdict_raw!r}.",
            error="invalid_verdict",
            raw_response=raw[:2000],
        )

    confidence = _parse_confidence(decoded.get("confidence"))
    if confidence is None:
        return VLMResult.uncertain(
            "VLM verdict has a missing or invalid confidence; refusing to "
            "use it for confirmation.",
            error="invalid_confidence",
            raw_response=raw[:2000],
        )

    reason_raw = decoded.get("reason", "")
    reason = reason_raw.strip() if isinstance(reason_raw, str) else ""
    if not reason:
        reason = "The VLM supplied no visual explanation."

    return VLMResult(
        verdict=verdict,  # type: ignore[arg-type]
        confidence=confidence,
        reason=reason[:1000],
        raw_response=raw[:2000],
    )


def _limit_image_edge(
    image: NDArray[np.uint8],
    max_edge: int,
) -> NDArray[np.uint8]:
    """Downscale so the longest edge fits ``max_edge`` (0 disables)."""

    if max_edge <= 0:
        return image
    height, width = image.shape[:2]
    longest = max(height, width)
    if longest <= max_edge:
        return image
    scale = max_edge / float(longest)
    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))
    return cv2.resize(
        image,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA,
    )


def _to_jpeg_data_uri(
    image: NDArray[np.uint8],
    max_edge: int = 0,
) -> str:
    if image is None or image.size == 0:
        raise ValueError("Cannot encode an empty image for the VLM.")
    prepared = _limit_image_edge(image, max_edge)
    success, encoded = cv2.imencode(
        ".jpg", prepared, [int(cv2.IMWRITE_JPEG_QUALITY), 92]
    )
    if not success:
        raise ValueError("OpenCV failed to JPEG-encode a VLM crop.")
    b64 = base64.b64encode(encoded.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _extract_message_content(body: Any) -> str | None:
    if not isinstance(body, dict):
        return None
    choices = body.get("choices")
    if not isinstance(choices, list) or not choices:
        return None
    first = choices[0]
    if not isinstance(first, dict):
        return None
    message = first.get("message")
    if not isinstance(message, dict):
        return None
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        pieces: list[str] = []
        for item in content:
            if isinstance(item, str):
                pieces.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                pieces.append(item["text"])
        return "\n".join(pieces) if pieces else None
    return None


def _strip_markdown_fences(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines:
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        return "\n".join(lines)
    return stripped


def _decode_first_verdict_object(text: str) -> dict[str, Any] | None:
    decoder = json.JSONDecoder()
    for index, character in enumerate(text):
        if character != "{":
            continue
        try:
            candidate, _ = decoder.raw_decode(text, index)
        except json.JSONDecodeError:
            continue
        if isinstance(candidate, dict) and "verdict" in candidate:
            return candidate
    return None


def _parse_confidence(raw: Any) -> float | None:
    if isinstance(raw, bool) or raw is None:
        return None
    try:
        confidence = float(raw)
    except (TypeError, ValueError):
        return None
    # Be interoperable with servers that emit percentages, while still
    # rejecting nonsensical values outright.
    if 1.0 < confidence <= 100.0:
        confidence /= 100.0
    if not 0.0 <= confidence <= 1.0:
        return None
    return confidence


def _safe_body_snippet(response: httpx.Response) -> str:
    try:
        text = response.text
    except Exception:  # noqa: BLE001 - diagnostic only
        return "<unreadable response body>"
    text = " ".join(text.split())
    return text[:500] if text else "<empty response body>"
