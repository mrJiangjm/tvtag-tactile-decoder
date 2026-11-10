"""Pattern construction, printable geometry, previews and decoder metadata."""

import json
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
import numpy as np
import yaml

from tactile_decoder.tvtag_codec import OFFSETS, LegacyTagCodec, TVTagCodec

from .geometry import build_parts


@dataclass(frozen=True)
class Parameters:
    encoding: str = "legacy"
    tape_size: float = 30.0
    grid_size: float = 3.0
    marker_id: int = 23
    margin_mm: float = 3.0
    base_th: float = 3.0
    raise_h: float = 3.0
    dot_r_mm: float = 0.5
    dot_h_mm: float = 1.0
    clearance_mm: float = 0.15
    grid_width: int = 24

    @classmethod
    def parse(cls, data):
        if not isinstance(data, dict):
            raise ValueError("Expected a JSON object")
        if not all(isinstance(key, str) for key in data):
            raise ValueError("Parameter names must be strings")
        allowed = {field.name for field in fields(cls)}
        extra = data.keys() - allowed
        if extra:
            raise ValueError("Unknown parameters: " + ", ".join(sorted(extra)))
        values = {}
        for key, value in data.items():
            if key == "encoding":
                if value not in ("legacy", "tvtag"):
                    raise ValueError("Encoding must be legacy or tvtag")
                values[key] = value
                continue
            if isinstance(value, bool):
                raise ValueError(f"{key} must be numeric")
            try:
                number = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{key} must be numeric") from exc
            if not math.isfinite(number):
                raise ValueError(f"{key} must be finite")
            if key in ("marker_id", "grid_width"):
                if not number.is_integer():
                    raise ValueError(f"{key} must be an integer")
                values[key] = int(number)
            else:
                values[key] = number
        result = cls(**values)
        if not 0 <= result.marker_id <= 99:
            raise ValueError("Marker ID must be from 0 to 99")
        if not 12 <= result.grid_width <= 48:
            raise ValueError(
                "Mesh resolution must be an integer from 12 to 48 pixels per grid unit"
            )
        if not 1 <= result.grid_size <= 6:
            raise ValueError("Physical grid spacing must be from 1 to 6 mm")
        if not math.isclose(result.tape_size, result.grid_size * 10, abs_tol=1e-6):
            raise ValueError(
                "The coding region must equal 10 times grid spacing for the matching 10x10 pattern"
            )
        if not 0.5 <= result.margin_mm <= 10:
            raise ValueError("Outer margin must be from 0.5 to 10 mm")
        if not 0.4 <= result.base_th <= 6 or not 0.4 <= result.raise_h <= 6:
            raise ValueError("Base and relief thickness must be from 0.4 to 6 mm")
        if not 0.1 <= result.dot_r_mm or not 0.1 <= result.dot_h_mm <= 3:
            raise ValueError(
                "Dot radius must be at least 0.1 mm and cylinder height from 0.1 to 3 mm"
            )
        if not 0 <= result.clearance_mm <= 0.5:
            raise ValueError("Clearance must be from 0 to 0.5 mm")
        if result.dot_r_mm + result.clearance_mm >= result.grid_size / 3:
            raise ValueError(
                "Dot radius plus clearance must be smaller than one third of grid spacing"
            )
        return result


def generate(parameters, output_dir):
    params = parameters
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    codec = LegacyTagCodec() if params.encoding == "legacy" else TVTagCodec()
    if codec.size != 10:
        raise ValueError("This Web layout requires the decoder legacy pattern to remain 10x10")
    symbols = codec.symbols
    points = np.array([(x, y) for y in range(10) for x in range(10)], dtype=float)
    points += OFFSETS[symbols.ravel()]
    pitch = params.grid_size / params.grid_width
    cell_px = params.grid_width * 2
    border_px = cell_px
    marker_width = cell_px * 7  # Five coding cells and one black border cell on each side.
    margin_px = round(params.margin_mm / pitch)
    if marker_width + 2 * margin_px > 1024:
        raise ValueError("Raster exceeds 1024 pixels; lower mesh resolution or margin")
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
    marker = cv2.aruco.generateImageMarker(dictionary, params.marker_id, marker_width, borderBits=1)
    canvas = cv2.copyMakeBorder(
        marker, margin_px, margin_px, margin_px, margin_px, cv2.BORDER_CONSTANT, value=255
    )
    # Quarter-cell placement inside ArUco coding cells, away from color boundaries.
    raster_origin = margin_px + border_px + params.grid_width / 2
    centers = np.rint(points * params.grid_width + raster_origin).astype(int)
    cv2.imwrite(str(output_dir / "marker.png"), canvas)
    preview = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
    for x, y in centers:
        cv2.circle(
            preview, (int(x), int(y)), max(2, round(params.dot_r_mm / pitch)), (60, 120, 230), -1
        )
    cv2.imwrite(str(output_dir / "preview.png"), preview)
    pattern = np.full((params.grid_width * 10, params.grid_width * 10), 255, np.uint8)
    for x, y in np.rint((points + 0.5) * params.grid_width).astype(int):
        cv2.circle(pattern, (int(x), int(y)), max(1, round(params.dot_r_mm / pitch)), 0, -1)
    cv2.imwrite(str(output_dir / "pattern.png"), pattern)
    geometry = build_parts(
        canvas,
        centers,
        pitch=pitch,
        base_th=params.base_th,
        raise_h=params.raise_h,
        dot_r_mm=params.dot_r_mm,
        dot_h_mm=params.dot_h_mm,
        clearance_mm=params.clearance_mm,
        output_dir=output_dir,
    )
    if not geometry["white_watertight"] or not geometry["black_watertight"]:
        raise ValueError("Generated mesh is not watertight; adjust resolution or geometry")
    metadata = {
        "format_version": 1,
        "parameters": asdict(params),
        "pattern_shape": [10, 10],
        "window_size": codec.window_size,
        "symbols": symbols.tolist(),
        "dot_count": len(points),
        "pixel_pitch_mm": pitch,
        "plate_width_mm": canvas.shape[1] * pitch,
        "coding_origin_from_plate_top_left_mm": [raster_origin * pitch] * 2,
        "decoder_origin_grid_units": codec.origin.tolist(),
        "decoder_to_plate_top_left_offset_mm": [
            (raster_origin * pitch) - float(origin) * params.grid_size for origin in codec.origin
        ],
        "coordinate_note": "Dot XY uses image axes (right/down). STL XY has the same axes, centered on the plate; assembly Z points upward.",
        "geometry": geometry,
        "decoder": {
            "encoding": params.encoding,
            "grid_size": params.grid_size,
            "sns": list(codec.sns) if params.encoding == "tvtag" else None,
        },
    }
    # Convert NumPy scalar SNS elements for portable JSON output.
    if metadata["decoder"]["sns"] is not None:
        metadata["decoder"]["sns"] = [int(v) for v in metadata["decoder"]["sns"]]
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
    config_note = """# Merge these physical pattern settings into the decoder config.yaml.
# Retain/calibrate camera grid_width: generator mesh resolution is unrelated.
# Existing default sensor settings are intentionally not exported here.
"""
    (output_dir / "decoder_config.yaml").write_text(
        config_note + yaml.safe_dump(metadata["decoder"], sort_keys=False)
    )
    with ZipFile(output_dir / "tag.zip", "w", compression=ZIP_DEFLATED) as archive:
        for name in [
            "white.stl",
            "black.stl",
            "marker.png",
            "preview.png",
            "pattern.png",
            "metadata.json",
            "decoder_config.yaml",
        ]:
            archive.write(output_dir / name, name)
    return metadata
