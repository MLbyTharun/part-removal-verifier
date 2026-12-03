from __future__ import annotations

from pathlib import Path

import pytest

from part_removal.cli import main
from part_removal.config import ConfigError, load_config

ROOT = Path(__file__).resolve().parents[1]
ENV_EXAMPLE = ROOT / ".env.example"


def test_env_example_loads_and_has_expected_defaults() -> None:
    config = load_config(ENV_EXAMPLE)

    assert config.part_anchor_map == {
        "screw_a": "bracket_a",
        "clip_b": "housing_b",
    }
    assert config.occluder_classes == ("hand", "tool")
    assert config.yolo_conf_threshold == pytest.approx(0.35)
    assert config.min_present_frames == 5
    assert config.min_absent_frames == 6
    assert config.vlm_min_confidence == pytest.approx(0.75)
    assert config.vlm_chat_completions_url.endswith("/v1/chat/completions")
    assert config.vlm_api_key not in str(config.masked_summary())


def test_validate_config_cli_works_against_env_example(
    capsys: pytest.CaptureFixture[str],
) -> None:
    exit_code = main(
        ["--env", str(ENV_EXAMPLE), "--validate-config"]
    )
    output = capsys.readouterr().out

    assert exit_code == 0
    assert "Configuration is structurally valid" in output
    assert "screw_a" in output
    assert "bracket_a" in output
    assert "Validation passed" in output


def test_invalid_part_anchor_map_is_rejected(
    tmp_path: Path,
) -> None:
    env_text = ENV_EXAMPLE.read_text(encoding="utf-8")
    env_text = env_text.replace(
        'PART_ANCHOR_MAP={"screw_a": "bracket_a", '
        '"clip_b": "housing_b"}',
        "PART_ANCHOR_MAP=not-json",
    )
    env_file = tmp_path / "bad.env"
    env_file.write_text(env_text, encoding="utf-8")

    with pytest.raises(ConfigError, match="PART_ANCHOR_MAP must be valid JSON"):
        load_config(env_file)


def test_missing_env_file_is_actionable(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="Copy .env.example to .env"):
        load_config(tmp_path / "missing.env")


def test_missing_source_without_validate_is_an_argparse_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["--env", str(ENV_EXAMPLE)])
    assert excinfo.value.code == 2
    assert "--source is required" in capsys.readouterr().err
