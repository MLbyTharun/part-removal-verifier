"""Command-line entry point for file, webcam, and RTSP verification."""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence
from urllib.parse import urlparse

import cv2

from .config import Config, ConfigError, load_config
from .detector import DetectorError
from .frame_grabber import LatestFrameGrabber
from .pipeline import PartRemovalPipeline


@dataclass
class OpenedSource:
    capture: cv2.VideoCapture
    is_file: bool
    fps: float
    description: str
    grabber: LatestFrameGrabber | None = None

    def read(self) -> tuple[bool, Any]:
        if self.grabber is not None:
            return self.grabber.read()
        return self.capture.read()

    def close(self) -> None:
        if self.grabber is not None:
            self.grabber.close()
        else:
            self.capture.release()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="part-removal",
        description=(
            "Verify part removal with anchor-tracked YOLO detection and "
            "zoomed before/after VLM double confirmation."
        ),
    )
    parser.add_argument(
        "--source",
        help=(
            "Local video file path, webcam index (for example 0), or RTSP/"
            "HTTP stream URL. Required unless --validate-config is used."
        ),
    )
    parser.add_argument(
        "--env",
        default=".env",
        help="Path to the .env configuration file (default: .env).",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Override OUTPUT_DIR from the .env file.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Show a live annotated OpenCV window (press q to quit).",
    )
    parser.add_argument(
        "--save-video",
        default=None,
        help="Optional path for an annotated output video.",
    )
    parser.add_argument(
        "--validate-config",
        action="store_true",
        help="Validate .env and class mappings, then exit.",
    )
    vlm_mode = parser.add_mutually_exclusive_group()
    vlm_mode.add_argument(
        "--sync-vlm",
        dest="vlm_mode",
        action="store_const",
        const="sync",
        help=(
            "Wait for each VLM attempt before reading the next frame. "
            "Default for local video files."
        ),
    )
    vlm_mode.add_argument(
        "--async-vlm",
        dest="vlm_mode",
        action="store_const",
        const="async",
        help=(
            "Never block capture on VLM latency. Default for webcams and "
            "RTSP/HTTP streams; file mode drains at EOF."
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.validate_config and not args.source:
        parser.error("--source is required unless --validate-config is used.")

    try:
        config = load_config(args.env)
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    if args.output_dir:
        config = config.with_output_dir(args.output_dir)

    if args.validate_config:
        return _validate_config(config)

    return _run(config, args)


def _validate_config(config: Config) -> int:
    print("Configuration is structurally valid.")
    print(f"  YOLO model        : {config.yolo_model_path}")
    print(f"  YOLO device       : {config.yolo_device}")
    print(f"  YOLO tracker      : {config.yolo_use_tracker}")
    print("  Part -> anchor    :")
    for part, anchor in config.part_anchor_map.items():
        print(f"    {part!r} -> {anchor!r}")
    if config.occluder_classes:
        print(f"  Occluder classes  : {', '.join(config.occluder_classes)}")
    else:
        print("  Occluder classes  : <disabled>")
    print(f"  VLM endpoint      : {config.vlm_chat_completions_url}")
    print(f"  VLM model         : {config.vlm_model}")
    print(f"  VLM API key       : {'***' if config.vlm_api_key else '<empty>'}")
    print(f"  Output directory  : {config.output_dir}")
    print(
        "  Thresholds        : "
        f"sharpness={config.min_sharpness:g}, "
        f"anchor_px={config.min_anchor_box_px}, "
        f"present_frames={config.min_present_frames}, "
        f"absent_frames={config.min_absent_frames}, "
        f"vlm_conf={config.vlm_min_confidence:g}, "
        f"cooldown={config.verify_cooldown_sec:g}s"
    )

    warnings: list[str] = []
    if not config.yolo_model_path.exists():
        warnings.append(
            "YOLO_MODEL_PATH does not exist yet: "
            f"{config.yolo_model_path}. Runtime inference will fail with "
            "an actionable error until you place the model there or update "
            ".env."
        )
    # Mapping classes cannot be checked against the model without loading
    # weights; the YOLO runtime check handles that on first startup.
    if warnings:
        print("\nWarnings:")
        for warning in warnings:
            print(f"  - {warning}")
        print("\nValidation passed with warnings (runtime model file required).")
    else:
        print("\nValidation passed.")
    return 0


def _run(config: Config, args: argparse.Namespace) -> int:
    source = _open_source(args.source)
    if source is None:
        return 2

    pipeline: PartRemovalPipeline | None = None
    writer: cv2.VideoWriter | None = None
    show_enabled = bool(args.show)
    interrupted = False
    status = 0
    try:
        source_description = source.description
        sync_vlm = _sync_vlm_for_source(args.vlm_mode, source.is_file)
        pipeline = PartRemovalPipeline(
            config,
            source_description=source_description,
            sync_vlm=sync_vlm,
        )
        pipeline.output.status(
            "VLM mode: synchronous (one attempt per triggering frame)"
            if sync_vlm
            else "VLM mode: asynchronous (capture never blocks)"
        )
        if args.show:
            show_enabled = _try_create_window()
            if not show_enabled:
                pipeline.output.status(
                    "OpenCV preview is unavailable (headless build or no "
                    "display); continuing without --show."
                )

        save_path = (
            Path(args.save_video).expanduser().resolve()
            if args.save_video
            else None
        )
        if save_path is not None:
            save_path.parent.mkdir(parents=True, exist_ok=True)

        stream_start = time.monotonic()
        frame_index = 0
        last_file_timestamp = 0.0
        while True:
            ok, frame = source.read()
            if not ok or frame is None:
                break

            if source.is_file:
                timestamp = _file_timestamp(
                    source.capture,
                    frame_index,
                    source.fps,
                    previous=last_file_timestamp,
                )
                last_file_timestamp = timestamp
            else:
                timestamp = time.monotonic() - stream_start

            pipeline.process_frame(frame, frame_index, timestamp)

            if show_enabled or save_path is not None:
                annotated = pipeline.annotate(frame)
                if save_path is not None and writer is None:
                    writer = _open_video_writer(
                        save_path,
                        fps=source.fps,
                        frame=annotated,
                    )
                if writer is not None:
                    writer.write(annotated)
                if show_enabled:
                    try:
                        cv2.imshow("Part Removal Verification", annotated)
                        if (cv2.waitKey(1) & 0xFF) == ord("q"):
                            pipeline.output.status(
                                "Preview quit requested; draining VLM jobs."
                            )
                            break
                    except cv2.error as exc:
                        show_enabled = False
                        pipeline.output.status(
                            f"Preview window failed ({exc}); continuing "
                            "headless."
                        )

            frame_index += 1

        # Crucial for file mode: wait for every in-flight VLM job before
        # exiting so CONFIRMED_REMOVED events are never lost.
        pipeline.finish()
        print(f"\nEvents file: {pipeline.events_path}")
        print(f"Artifacts  : {pipeline.run_dir}")
    except KeyboardInterrupt:
        interrupted = True
        if pipeline is not None:
            pipeline.output.status("Interrupted; draining VLM jobs.")
            pipeline.finish()
        else:
            print("\nInterrupted.", file=sys.stderr)
    except (DetectorError, OSError, ValueError, RuntimeError) as exc:
        print(f"Runtime error: {exc}", file=sys.stderr)
        status = 1
        if pipeline is not None:
            try:
                pipeline.finish()
            except Exception:  # noqa: BLE001 - preserve original error
                pass
    finally:
        source.close()
        if writer is not None:
            writer.release()
        if show_enabled:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass

    return 130 if interrupted else status


def _open_source(source_arg: str) -> OpenedSource | None:
    raw = str(source_arg).strip()
    is_file = False
    if raw.isdigit():
        capture = cv2.VideoCapture(int(raw))
        description = f"webcam:{raw}"
    elif raw.startswith(("rtsp://", "rtsps://", "http://", "https://")):
        safe_url = _mask_url_credentials(raw)
        capture = cv2.VideoCapture(raw)
        description = f"stream:{safe_url}"
    else:
        path = Path(raw).expanduser()
        if not path.is_file():
            print(
                f"Video source not found: {path}\n"
                "Pass an existing local video file, a webcam index such as 0, "
                "or an RTSP/HTTP stream URL.",
                file=sys.stderr,
            )
            return None
        capture = cv2.VideoCapture(str(path))
        is_file = True
        description = f"file:{path.resolve()}"

    if not capture.isOpened():
        capture.release()
        print(
            f"Could not open video source: {description}\n"
            "Check the path/index/URL, network access, and camera "
            "permissions.",
            file=sys.stderr,
        )
        return None

    fps = capture.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0 or fps > 1000:
        fps = 30.0
    grabber = None if is_file else LatestFrameGrabber(capture)
    return OpenedSource(
        capture=capture,
        is_file=is_file,
        fps=float(fps),
        description=description,
        grabber=grabber,
    )


def _sync_vlm_for_source(
    requested_mode: str | None,
    is_file: bool,
) -> bool:
    """Resolve the VLM waiting policy.

    Explicit ``--sync-vlm`` / ``--async-vlm`` always wins. Otherwise local
    files wait per attempt for deterministic retries, while live sources
    remain asynchronous so capture never lags behind the stream.
    """

    if requested_mode == "sync":
        return True
    if requested_mode == "async":
        return False
    return is_file


def _file_timestamp(
    capture: cv2.VideoCapture,
    frame_index: int,
    fallback_fps: float,
    *,
    previous: float = 0.0,
) -> float:
    """Return a non-decreasing source timestamp.

    ``CAP_PROP_POS_MSEC`` can dip to 0 on some B-frame/container combinations
    or near EOF. Event order and retry cooldowns must not move backwards, so
    clamp against the previously emitted timestamp.
    """

    position_ms = capture.get(cv2.CAP_PROP_POS_MSEC)
    if position_ms and position_ms > 0:
        candidate = float(position_ms) / 1000.0
    else:
        candidate = frame_index / max(fallback_fps, 1e-9)
    return max(float(previous), candidate)


def _open_video_writer(
    path: Path,
    *,
    fps: float,
    frame: cv2.typing.MatLike,
) -> cv2.VideoWriter:
    suffix = path.suffix.lower()
    codec = "XVID" if suffix == ".avi" else "mp4v"
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*codec),
        max(1.0, fps),
        (frame.shape[1], frame.shape[0]),
    )
    if not writer.isOpened():
        writer.release()
        raise OSError(
            f"Could not open output video writer for {path}. "
            "Try an .mp4 or .avi path with a supported codec."
        )
    return writer


def _try_create_window() -> bool:
    try:
        cv2.namedWindow("Part Removal Verification", cv2.WINDOW_NORMAL)
        return True
    except cv2.error:
        return False


def _mask_url_credentials(url: str) -> str:
    try:
        parsed = urlparse(url)
        if parsed.username is None and parsed.password is None:
            return url
        host = parsed.hostname or ""
        if parsed.port:
            host += f":{parsed.port}"
        return parsed._replace(netloc=f"***:***@{host}").geturl()
    except ValueError:
        return "<stream URL>"


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
