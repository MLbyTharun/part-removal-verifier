"""Typed .env configuration loading and validation."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import urlparse

from dotenv import dotenv_values

REQUIRED_KEYS = (
    "YOLO_MODEL_PATH",
    "VLM_BASE_URL",
    "VLM_MODEL",
    "PART_ANCHOR_MAP",
)

DEFAULTS = {
    "YOLO_DEVICE": "auto",
    "YOLO_CONF_THRESHOLD": "0.35",
    "YOLO_IOU_THRESHOLD": "0.45",
    "YOLO_USE_TRACKER": "true",
    "OCCLUDER_CLASSES": "",
    "VLM_TIMEOUT_SEC": "30",
    "VLM_MIN_CONFIDENCE": "0.75",
    "VLM_REASONING_EFFORT": "",
    "VLM_MAX_TOKENS": "512",
    "VLM_MAX_IMAGE_EDGE": "768",
    "MIN_SHARPNESS": "80.0",
    "MIN_ANCHOR_BOX_PX": "48",
    "MAX_OCCLUSION_OVERLAP": "0.15",
    "CROP_PADDING_RATIO": "0.15",
    "MIN_PRESENT_FRAMES": "5",
    "MIN_ABSENT_FRAMES": "6",
    "VERIFY_COOLDOWN_SEC": "2.0",
    "MAX_WINDOW_GAP_SEC": "5.0",
    "OUTPUT_DIR": "./outputs",
}

# Reasoning/thinking VLMs spend tokens on hidden reasoning before the JSON
# answer. When reasoning is enabled and the operator has not chosen an
# explicit VLM_MAX_TOKENS, use a larger safe default so the verdict is not
# truncated mid-object.
VLM_REASONING_MAX_TOKENS_DEFAULT = "2048"


class ConfigError(ValueError):
    """Raised when the .env file is missing or contains invalid values."""


@dataclass(frozen=True)
class Config:
    """Validated, immutable runtime configuration."""

    yolo_model_path: Path
    yolo_device: str
    yolo_conf_threshold: float
    yolo_iou_threshold: float
    yolo_use_tracker: bool
    part_anchor_map: dict[str, str]
    occluder_classes: tuple[str, ...]

    vlm_base_url: str
    vlm_api_key: str
    vlm_model: str
    vlm_timeout_sec: float
    vlm_min_confidence: float
    vlm_reasoning_effort: str | None
    vlm_max_tokens: int
    vlm_max_image_edge: int

    min_sharpness: float
    min_anchor_box_px: int
    max_occlusion_overlap: float
    crop_padding_ratio: float
    min_present_frames: int
    min_absent_frames: int
    verify_cooldown_sec: float
    max_window_gap_sec: float
    output_dir: Path

    @property
    def parts(self) -> tuple[str, ...]:
        return tuple(self.part_anchor_map.keys())

    @property
    def vlm_chat_completions_url(self) -> str:
        base = self.vlm_base_url.rstrip("/")
        if base.endswith("/chat/completions"):
            return base
        return f"{base}/chat/completions"

    def with_output_dir(self, output_dir: str | Path) -> "Config":
        return replace(
            self,
            output_dir=Path(output_dir).expanduser().resolve(),
        )

    def masked_summary(self) -> dict[str, Any]:
        """Configuration values safe to print to a console or log."""

        return {
            "yolo_model_path": str(self.yolo_model_path),
            "yolo_device": self.yolo_device,
            "yolo_use_tracker": self.yolo_use_tracker,
            "part_anchor_map": dict(self.part_anchor_map),
            "occluder_classes": list(self.occluder_classes),
            "vlm_base_url": self.vlm_base_url,
            "vlm_model": self.vlm_model,
            "vlm_api_key": "***" if self.vlm_api_key else "<empty>",
            "vlm_timeout_sec": self.vlm_timeout_sec,
            "vlm_min_confidence": self.vlm_min_confidence,
            "vlm_reasoning_effort": self.vlm_reasoning_effort,
            "vlm_max_tokens": self.vlm_max_tokens,
            "vlm_max_image_edge": self.vlm_max_image_edge,
            "min_sharpness": self.min_sharpness,
            "min_anchor_box_px": self.min_anchor_box_px,
            "max_occlusion_overlap": self.max_occlusion_overlap,
            "crop_padding_ratio": self.crop_padding_ratio,
            "min_present_frames": self.min_present_frames,
            "min_absent_frames": self.min_absent_frames,
            "verify_cooldown_sec": self.verify_cooldown_sec,
            "max_window_gap_sec": self.max_window_gap_sec,
            "output_dir": str(self.output_dir),
        }


def load_config(
    env_path: str | Path = ".env",
    *,
    overrides: Mapping[str, str] | None = None,
) -> Config:
    """Load and validate configuration from ``env_path``.

    The file is parsed explicitly with python-dotenv. Process environment
    variables are intentionally not merged; this keeps ``--env FILE``
    deterministic and makes ``--validate-config`` reproducible. CLI values
    such as ``--output-dir`` are applied as explicit overrides.
    """

    path = Path(env_path).expanduser()
    if not path.is_file():
        raise ConfigError(
            f"Environment file not found: {path}. "
            "Copy .env.example to .env and fill in your model/endpoint paths."
        )

    file_values = dotenv_values(path)
    values: dict[str, str] = {
        key: str(value).strip()
        for key, value in file_values.items()
        if value is not None and str(value).strip() != ""
    }
    if overrides:
        values.update({key: str(value) for key, value in overrides.items()})

    yolo_model_path = _parse_model_path(_required(values, "YOLO_MODEL_PATH"))
    vlm_base_url = _parse_base_url(_required(values, "VLM_BASE_URL"))
    # Local llama.cpp/vLLM/Ollama servers frequently run without auth. An
    # empty key is valid: the verifier then omits the Authorization header.
    vlm_api_key = values.get("VLM_API_KEY", "").strip()
    vlm_model = _required(values, "VLM_MODEL")
    part_anchor_map = _parse_part_anchor_map(
        _required(values, "PART_ANCHOR_MAP")
    )

    occluder_classes = tuple(
        item.strip()
        for item in values.get("OCCLUDER_CLASSES", "").split(",")
        if item.strip()
    )
    if len(set(occluder_classes)) != len(occluder_classes):
        raise ConfigError("OCCLUDER_CLASSES contains duplicate class names.")
    conflicts = sorted(set(occluder_classes) & set(part_anchor_map))
    if conflicts:
        raise ConfigError(
            "OCCLUDER_CLASSES cannot include part classes: "
            + ", ".join(conflicts)
        )
    anchor_conflicts = sorted(
        set(occluder_classes) & set(part_anchor_map.values())
    )
    if anchor_conflicts:
        raise ConfigError(
            "OCCLUDER_CLASSES cannot include anchor classes: "
            + ", ".join(anchor_conflicts)
        )

    device = values.get("YOLO_DEVICE", DEFAULTS["YOLO_DEVICE"]).lower()
    if device not in {"auto", "cuda", "mps", "cpu"}:
        raise ConfigError(
            "YOLO_DEVICE must be one of: auto, cuda, mps, cpu."
        )

    reasoning = values.get("VLM_REASONING_EFFORT", "").strip()

    config = Config(
        yolo_model_path=yolo_model_path,
        yolo_device=device,
        yolo_conf_threshold=_float_value(
            values, "YOLO_CONF_THRESHOLD", minimum=0.0, maximum=1.0
        ),
        yolo_iou_threshold=_float_value(
            values, "YOLO_IOU_THRESHOLD", minimum=0.0, maximum=1.0
        ),
        yolo_use_tracker=_bool_value(values, "YOLO_USE_TRACKER"),
        part_anchor_map=part_anchor_map,
        occluder_classes=occluder_classes,
        vlm_base_url=vlm_base_url,
        vlm_api_key=vlm_api_key,
        vlm_model=vlm_model,
        vlm_timeout_sec=_float_value(
            values, "VLM_TIMEOUT_SEC", minimum=0.001
        ),
        vlm_min_confidence=_float_value(
            values, "VLM_MIN_CONFIDENCE", minimum=0.0, maximum=1.0
        ),
        vlm_reasoning_effort=reasoning or None,
        vlm_max_tokens=_int_value(
            values,
            "VLM_MAX_TOKENS",
            minimum=1,
            default=(
                VLM_REASONING_MAX_TOKENS_DEFAULT if reasoning else None
            ),
        ),
        vlm_max_image_edge=_int_value(
            values, "VLM_MAX_IMAGE_EDGE", minimum=0
        ),
        min_sharpness=_float_value(
            values, "MIN_SHARPNESS", minimum=0.0
        ),
        min_anchor_box_px=_int_value(
            values, "MIN_ANCHOR_BOX_PX", minimum=1
        ),
        max_occlusion_overlap=_float_value(
            values, "MAX_OCCLUSION_OVERLAP", minimum=0.0, maximum=1.0
        ),
        crop_padding_ratio=_float_value(
            values, "CROP_PADDING_RATIO", minimum=0.0, maximum=2.0
        ),
        min_present_frames=_int_value(
            values, "MIN_PRESENT_FRAMES", minimum=1
        ),
        min_absent_frames=_int_value(
            values, "MIN_ABSENT_FRAMES", minimum=1
        ),
        verify_cooldown_sec=_float_value(
            values, "VERIFY_COOLDOWN_SEC", minimum=0.0
        ),
        max_window_gap_sec=_float_value(
            values, "MAX_WINDOW_GAP_SEC", minimum=0.0
        ),
        output_dir=Path(
            values.get("OUTPUT_DIR", DEFAULTS["OUTPUT_DIR"])
        ).expanduser().resolve(),
    )
    return config


def _required(values: Mapping[str, str], key: str) -> str:
    value = values.get(key, "").strip()
    if not value:
        raise ConfigError(
            f"Missing required configuration value {key}. "
            "See .env.example for documentation."
        )
    return value


def _parse_model_path(raw: str) -> Path:
    path = Path(raw).expanduser()
    if path.suffix.lower() not in {".pt", ".onnx"}:
        raise ConfigError(
            "YOLO_MODEL_PATH must point to a .pt or .onnx Ultralytics "
            f"model, got: {raw}"
        )
    return path.resolve()


def _parse_base_url(raw: str) -> str:
    parsed = urlparse(raw)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ConfigError(
            "VLM_BASE_URL must be an http(s) URL, for example "
            "http://localhost:11434/v1."
        )
    return raw.rstrip("/")


def _parse_part_anchor_map(raw: str) -> dict[str, str]:
    try:
        decoded = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ConfigError(
            "PART_ANCHOR_MAP must be valid JSON, for example "
            '{"screw_a": "bracket_a"}. '
            f"JSON error: {exc.msg} at character {exc.pos}."
        ) from exc

    if not isinstance(decoded, dict) or not decoded:
        raise ConfigError(
            "PART_ANCHOR_MAP must be a non-empty JSON object mapping part "
            'class names to anchor class names, e.g. {"screw_a": "bracket_a"}.'
        )

    mapping: dict[str, str] = {}
    for part, anchor in decoded.items():
        if not isinstance(part, str) or not isinstance(anchor, str):
            raise ConfigError(
                "PART_ANCHOR_MAP keys and values must both be strings."
            )
        part = part.strip()
        anchor = anchor.strip()
        if not part or not anchor:
            raise ConfigError(
                "PART_ANCHOR_MAP cannot contain empty class names."
            )
        if part == anchor:
            raise ConfigError(
                f"Part class {part!r} cannot map to itself as its anchor."
            )
        mapping[part] = anchor
    return mapping


def _float_value(
    values: Mapping[str, str],
    key: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    raw = values.get(key, DEFAULTS.get(key, ""))
    try:
        number = float(raw)
    except (TypeError, ValueError) as exc:
        raise ConfigError(
            f"{key} must be a number, got {raw!r}."
        ) from exc
    if minimum is not None and number < minimum:
        raise ConfigError(f"{key} must be >= {minimum}, got {number}.")
    if maximum is not None and number > maximum:
        raise ConfigError(f"{key} must be <= {maximum}, got {number}.")
    return number


def _int_value(
    values: Mapping[str, str],
    key: str,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
    default: str | None = None,
) -> int:
    raw = values.get(
        key, default if default is not None else DEFAULTS.get(key, "")
    )
    try:
        number = int(raw)
    except (TypeError, ValueError) as exc:
        raise ConfigError(
            f"{key} must be an integer, got {raw!r}."
        ) from exc
    if minimum is not None and number < minimum:
        raise ConfigError(f"{key} must be >= {minimum}, got {number}.")
    if maximum is not None and number > maximum:
        raise ConfigError(f"{key} must be <= {maximum}, got {number}.")
    return number


def _bool_value(values: Mapping[str, str], key: str) -> bool:
    raw = values.get(key, DEFAULTS[key]).strip().lower()
    if raw in {"true", "1", "yes", "on"}:
        return True
    if raw in {"false", "0", "no", "off"}:
        return False
    raise ConfigError(
        f"{key} must be true or false, got {raw!r}."
    )
