"""Live GelSight acquisition, depth reconstruction and dot-pattern decoding."""

import argparse
import sys
import time
from pathlib import Path


def build_parser(defaults=None):
    parser = argparse.ArgumentParser(
        description="GelSight Mini realtime position and orientation decoder"
    )
    config_group = parser.add_mutually_exclusive_group()
    config_group.add_argument(
        "--config",
        type=Path,
        help="YAML configuration file; default: project config.yaml if present",
    )
    config_group.add_argument(
        "--no-config", action="store_true", help="Ignore config.yaml and use built-in defaults"
    )
    parser.add_argument(
        "--list-cameras", action="store_true", help="List Linux video devices and exit"
    )
    parser.add_argument(
        "--camera", type=int, help="Video device index; default: automatically find GelSight"
    )
    parser.add_argument(
        "--camera-name", default="GelSight", help="Camera name substring for automatic discovery"
    )
    parser.add_argument("--weights", type=Path, default=Path(__file__).parent / "weights/nnmini.pt")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument(
        "--encoding",
        choices=["legacy", "tvtag"],
        default="legacy",
        help="Default: existing physical 4x4 tag; tvtag: paper 3x3 example",
    )
    parser.add_argument(
        "--sns", type=str, help="Comma-separated SNS for tvtag encoding; must match fabricated tag"
    )
    grid_mode = parser.add_mutually_exclusive_group()
    grid_mode.add_argument(
        "--manual", dest="manual", action="store_true", help="Use fixed grid spacing"
    )
    grid_mode.add_argument(
        "--auto", dest="manual", action="store_false", help="Estimate grid spacing automatically"
    )
    parser.set_defaults(manual=False)
    parser.add_argument("--grid-size", type=float, default=3.0, help="Physical grid spacing in mm")
    parser.add_argument(
        "--grid-width", type=float, default=24.2, help="Image grid spacing in pixels, manual mode"
    )
    parser.add_argument(
        "--tolerance", type=float, default=3.5, help="Grid fitting tolerance in pixels"
    )
    parser.add_argument("--area-min", type=float, default=10.0)
    parser.add_argument("--area-max", type=float, default=220.0)
    parser.add_argument(
        "--temporal-search",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Prioritize previous-frame angle candidates, falling back on failure",
    )
    parser.add_argument(
        "--tracking-angle-range",
        type=float,
        default=3.0,
        help="Local angle search radius in degrees",
    )
    parser.add_argument(
        "--tracking-full-interval",
        type=int,
        default=30,
        help="Run full search at least every N successful frames",
    )
    parser.add_argument(
        "--ring-confidence",
        type=float,
        default=0.7,
        help="Ring recovery correlation threshold, 0 to 1",
    )
    parser.add_argument(
        "--baseline-frames", type=int, default=50, help="Number of untouched frames for background"
    )
    parser.add_argument(
        "--depth-scale", type=float, default=20.0, help="Depth to grayscale multiplier"
    )
    if defaults:
        parser.set_defaults(**defaults)
    return parser


def parse_arguments(argv=None):
    from .configuration import DEFAULT_CONFIG, load_config

    preliminary = argparse.ArgumentParser(add_help=False)
    group = preliminary.add_mutually_exclusive_group()
    group.add_argument("--config", type=Path)
    group.add_argument("--no-config", action="store_true")
    known, _ = preliminary.parse_known_args(argv)
    active = None
    defaults = {}
    if not known.no_config:
        selected = known.config if known.config is not None else DEFAULT_CONFIG
        if known.config is not None or selected.is_file():
            try:
                defaults = load_config(selected)
            except ValueError as exc:
                build_parser().error(str(exc))
            active = selected.expanduser().resolve()
    parser = build_parser(defaults)
    args = parser.parse_args(argv)
    # argparse does not check choices for defaults supplied by set_defaults.
    for key, choices in [
        ("device", ("cpu", "cuda")),
        ("encoding", ("legacy", "tvtag")),
    ]:
        if getattr(args, key) not in choices:
            parser.error(f"{key} must be one of: {', '.join(choices)}")
    args.active_config = active
    return parser, args


def main(argv=None):
    parser, args = parse_arguments(argv)
    from .camera import list_cameras

    if args.list_cameras:
        cameras = list_cameras()
        for index, name in cameras:
            print(f"/dev/video{index}: {name}")
        if not cameras:
            print("No video devices detected. Connect GelSight and try again.")
        return 0
    sns = None
    if args.sns:
        if args.encoding != "tvtag":
            parser.error("--sns requires --encoding tvtag")
        try:
            sns = (
                tuple(args.sns)
                if isinstance(args.sns, list)
                else tuple(int(value.strip()) for value in args.sns.split(","))
            )
        except ValueError:
            parser.error("--sns must be comma-separated integers")
    import numpy as np

    values = [
        args.grid_size,
        args.grid_width,
        args.tolerance,
        args.area_min,
        args.area_max,
        args.depth_scale,
    ]
    if (
        not np.isfinite(values).all()
        or min(values[:3]) <= 0
        or not 0 <= args.area_min < args.area_max
        or args.depth_scale <= 0
    ):
        parser.error(
            "Grid spacing and tolerance must be positive; contour area bounds must be increasing and nonnegative"
        )
    if not 0 < args.ring_confidence <= 1:
        parser.error("ring_confidence must be greater than 0 and at most 1")
    if not np.isfinite(args.tracking_angle_range) or not 0 < args.tracking_angle_range <= 45:
        parser.error("tracking_angle_range must be in (0,45] degrees")
    if args.tracking_full_interval < 1:
        parser.error("tracking_full_interval must be a positive integer")
    if args.baseline_frames < 1:
        parser.error("baseline_frames must be positive")
    if args.camera is not None and args.camera < 0:
        parser.error("camera must be nonnegative")
    if not args.weights.is_file():
        parser.error(f"Weights not found: {args.weights}")
    try:
        import torch
    except ImportError:
        print(
            'Live dependencies are missing. Run: python -m pip install -e ".[live]"',
            file=sys.stderr,
        )
        return 1
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Run with --device cpu")
    import cv2

    from .camera import Camera
    from .paper_decoder import PaperLiveDecoder
    from .reconstruction import DepthReconstructor

    camera = None
    try:
        recon = DepthReconstructor(args.weights, args.device, baseline_frames=args.baseline_frames)
        decoder = PaperLiveDecoder(
            auto=not args.manual,
            grid_size=args.grid_size,
            grid_width=args.grid_width,
            tolerance=args.tolerance,
            area=(args.area_min, args.area_max),
            encoding=args.encoding,
            sns=sns,
            ring_confidence=args.ring_confidence,
            temporal_search=args.temporal_search,
            tracking_angle_range=args.tracking_angle_range,
            tracking_full_interval=args.tracking_full_interval,
        )
        camera = Camera(args.camera, args.camera_name)
        last_log = 0.0
        while True:
            frame = camera.read()
            depth = recon.get_depthmap(frame)
            if depth is None:
                continue
            depth_image = np.clip(depth * args.depth_scale, 0, 255).astype(np.uint8)
            orientation, _, center, _ = decoder.decode(depth_image)
            if orientation is None:
                if time.monotonic() - last_log >= 0.5:
                    print("pose: None", flush=True)
                    last_log = time.monotonic()
            else:
                print(f"pose: [{center[0]:.2f}, {center[1]:.2f}, {orientation:.2f}]", flush=True)
                last_log = time.monotonic()
        return 0
    except KeyboardInterrupt:
        return 0
    except (RuntimeError, OSError, ValueError, cv2.error) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    finally:
        if camera is not None:
            camera.close()
