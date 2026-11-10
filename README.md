# Tactile Decoder

This repository contains a tactile pose decoder and tag generator developed using the method described in *TVtag: VisuoTactile Marker for High-accuracy Pose Estimation for Robotic Manipulation*. The implementation includes adaptations for the existing physical tag; it is not asserted to be the official paper implementation.

Decode a GelSight Mini image into the planar pose of the sensor on an encoded tactile tag. The default configuration uses the existing 4 × 4 tag and paper-style lattice alignment.

## Install

On Linux, from the project directory:

```bash
conda env create -f environment.yml
conda activate tactile-decoder
```

## Run

Connect the GelSight Mini and run:

```bash
conda activate tactile-decoder
python main.py
```

Leave the gel untouched while the first 50 frames are collected for the background. Then press the encoded tag against the gel. The terminal prints the pose for each successful frame:

```text
pose: [14.03, 21.74, 265.71]
```

The values are `[x, y, theta]`: sensor-center position in the tag frame in millimeters and orientation in degrees. Image coordinates point right and down; positive angles appear clockwise. If a frame cannot be decoded, the output is `pose: None`. Press Ctrl+C to stop.

## Configuration

Edit `config.yaml` and restart the program. Its defaults are tuned for the existing sensor and tag. Change one detection parameter at a time when tuning.

| Setting | Default | Description |
| --- | --- | --- |
| `camera` | `null` | Discover the GelSight automatically; set a device index if necessary. |
| `camera_name` | `GelSight` | Name used to find the camera automatically. |
| `weights` | `null` | Use the bundled depth model; set a path to use another compatible model. |
| `device` | `cpu` | Device for depth reconstruction. |
| `encoding` | `legacy` | Encoding of the existing physical tag. |
| `sns` | `null` | Sequence setting for the paper-example tag; leave null for the existing tag. |
| `manual` | `true` | Use the configured pixel spacing. |
| `grid_size` | `3.0` | Physical spacing between tag dots in millimeters; must match the tag. |
| `grid_width` | `38.2` | Expected spacing between dots in camera pixels. |
| `tolerance` | `3.8` | Allowed lattice alignment error in pixels. |
| `area_min` | `10.0` | Minimum detected contour area in square pixels. |
| `area_max` | `600.0` | Maximum detected contour area in square pixels; larger values can include merged regions. |
| `ring_confidence` | `0.70` | Confidence threshold for recovering circular dots. Lower values admit weaker detections. |
| `depth_scale` | `20.0` | Multiplier applied to reconstructed depth before image conversion. |
| `baseline_frames` | `50` | Number of untouched frames used for the startup background. |
| `temporal_search` | `true` | Search near the previous orientation first, with full-search fallback. |
| `tracking_angle_range` | `3.0` | Radius of the initial orientation search in degrees. |
| `tracking_full_interval` | `30` | Run a full search at least every this many successful frames. |

If no pose appears, ensure the gel was untouched during startup and that a complete 4 × 4 symbol window of the matching tag is in contact. If the camera is not found, check its connection and permissions, then set `camera` to its device index.

## Generate a tag

The included Web generator creates a matching pattern and printable STL files:

```bash
python -m pip install -e ".[web]"
python -m web
```

Open http://127.0.0.1:5001. See [the generator README](web/README.md) for dimensions and printing instructions.

## License and provenance

See [LICENSE](LICENSE) and [NOTICE](NOTICE) for the retained license and source provenance.
