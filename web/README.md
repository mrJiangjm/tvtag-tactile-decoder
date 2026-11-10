# Tactile Tag Generator

A local Web interface for producing the encoded patterns used by this repository's tactile decoder. It exports two printable STL parts, an ArUco image, tactile-pattern previews, and decoder metadata.

The generator reuses `tactile_decoder.tvtag_codec` directly. It does not maintain a second copy of the MNS/SNS encoding implementation.

## Install and run

From the repository root, reuse the existing Conda environment:

```bash
conda activate tactile-decoder
python -m pip install -e ".[web]"
python -m web
```

Open **http://127.0.0.1:5001** in a browser. Choose the pattern and physical dimensions, click **Generate tag files**, then download **all files** or the individual parts.

The generator does not need GelSight, PyTorch, OpenSCAD, or a robot. Its optional dependencies are Flask, trimesh, and scikit-image, in addition to the core package's NumPy, OpenCV, SciPy, and PyYAML. The OpenCV build must provide `cv2.aruco`.

For a separate environment, create and activate one before installing the optional package:

```bash
conda create -n tactile-tag-generator python=3.10 pip -y
conda activate tactile-tag-generator
python -m pip install -e ".[web]"
python -m web
```

The installed `tag-generator` command is equivalent to `python -m web`. To override the server address or settings:

```bash
python -m web --port 5002
python -m web --config web/config.yaml
```

The default bind address is localhost. Stop the server with Ctrl+C. This entry point runs Flask's local development server with debug mode disabled; no hosting or public deployment is included.

## Pattern compatibility

| Selection | Decoder setting | Window | Pattern |
| --- | --- | --- | --- |
| Existing tag | `encoding: legacy` | 4 x 4 | The repository's existing Anoto-derived code |
| Paper example | `encoding: tvtag` | 3 x 3 | MNS `(0,0,0,1)`, SNS `(0,3,2,1,0,1,1,3,1)` |

Both modes produce **10 x 10 dots** inside a 5 x 5 ArUco coding region, using `DICT_5X5_100` and one black border cell. This deliberately matches the decoder's shipped finite tag size; arbitrary dot-grid counts and custom SNS search are not part of this interface.

Changing ArUco marker ID changes the visible black/white pattern, not the tactile sequence. Changing tactile encoding requires a matching physical tag and the corresponding decoder setting.

The Web generator's **mesh resolution** is not the live camera's **pixel grid spacing**, despite the inherited field name `grid_width`. Never copy that field into the decoder configuration. Calibrate camera spacing from actual sensor images.

## Configuration and dimensions

Edit `web/config.yaml` and restart the server. Values under `defaults` populate the browser form; edits in the form apply to that generation request only. This configuration is separate from the repository-root `config.yaml` used for live decoding.

### Physical parameters

| Key | Default | Meaning |
| --- | --- | --- |
| `encoding` | `legacy` | Existing 4 x 4 or paper-example `tvtag` 3 x 3 encoding. |
| `tape_size` | `30.0` | Side length of the tactile/ArUco **coding region**, in mm. It must equal `10 * grid_size`. This excludes the black border and outer margin. |
| `grid_size` | `3.0` | Physical tactile lattice spacing, in mm. Valid range 1–6 mm. Changing this field in the form updates coding-region size automatically. |
| `marker_id` | `23` | ArUco ID, an integer from 0 to 99. |
| `margin_mm` | `3.0` | Outer white margin per side, outside the black border, in mm. |
| `base_th` | `3.0` | Continuous white base thickness, in mm. |
| `raise_h` | `3.0` | White relief height and matching black insert thickness, in mm. |
| `dot_r_mm` | `0.5` | Dot cylinder radius and hemispherical-cap radius, in mm. |
| `dot_h_mm` | `1.0` | Cylinder height above the relief, in mm. The cap adds approximately `dot_r_mm` to the protrusion height. |
| `clearance_mm` | `0.15` | Shrinks the black insert mask to provide assembly clearance; actual clearance is voxel-quantized. |
| `grid_width` | `24` | Integer meshing pixels per lattice unit, 12–48. Higher values increase detail, memory use, processing time, and file size. This is unrelated to camera resolution. |

The ArUco coding region has five cells, with two tactile lattice units per cell. Including the black border, marker side length is `14 * grid_size`; total plate side length is approximately `14 * grid_size + 2 * margin_mm`.

**Default dimensions are therefore a 30 mm coding region, a 42 mm ArUco marker, and a 48 mm plate**, rather than a 30 mm overall tag. The outer margin is rounded to the raster pitch.

Voxel pitch is `grid_size / grid_width` mm. Base, relief, cylinder, radius, and clearance are quantized to that pitch. Effective values are exported in `metadata.json`; marching-cubes surfaces can differ from nominal dimensions by roughly a voxel. At the default pitch of 0.125 mm, a requested 0.15 mm clearance becomes 0.125 mm. At resolution 12, pitch is 0.25 mm and the same requested clearance becomes 0.25 mm.

Dot radius plus clearance must stay below one third of lattice spacing to keep dots inside their color regions. Raster width is limited to 1024 pixels and the working volume to 30 million voxels; reduce mesh resolution or thickness if a configuration exceeds these limits.

### Server settings

| Key | Default | Meaning |
| --- | --- | --- |
| `server.host` | `127.0.0.1` | Local bind address. |
| `server.port` | `5001` | HTTP port, 1–65535. |
| `server.output_dir` | `generated` | Export directory. Relative paths resolve against the Web YAML file's directory. |
| `server.retention_hours` | `24` | Completed export jobs older than this are removed on subsequent generations. |

One export runs at a time. Invalid parameters return a readable form error; a second concurrent request is told to retry. Files are restricted to generated job IDs and a fixed list of download names.

## Exported files

| File | Contents |
| --- | --- |
| `white.stl` | Continuous base, raised white ArUco regions, and dots located on white regions. |
| `black.stl` | Black insert regions and their dots; may contain multiple disconnected pieces. |
| `marker.png` | Plain black/white ArUco marker with margin. |
| `pattern.png` | Tactile dot pattern on a white coding-region background. |
| `preview.png` | ArUco layout with colored tactile-dot locations for inspection. |
| `metadata.json` | Parameters, exact symbol matrix, coordinate offsets, effective geometry, and mesh checks. |
| `decoder_config.yaml` | Physical-pattern settings to merge into the live decoder configuration. |
| `tag.zip` | All seven files above in one archive. |

Generated assets are stored under `web/generated/<job_id>/` and ignored by Git. Historical STL files, screenshots, tests, experiment scripts, unused CAD libraries, and the duplicated microdots package are not included in the cleaned generator.

## Use with the decoder

1. Generate the desired encoding and print the two parts in their respective colors.
2. Import both STL parts into your slicer at their shared coordinates. The white base bottom is Z=0; the black insert sits at the top of the base. When printing a part separately, use the slicer's normal drop-to-bed operation. Black inserts can be separate islands.
3. Inspect dimensions, effective clearance, fit, and surface quality before assembly. Mesh validation does not establish printer tolerances or tactile localization accuracy.
4. Merge `encoding`, `grid_size`, and `sns` from the exported `decoder_config.yaml` into the existing live configuration. **Do not replace the entire configuration with this partial snippet**, which intentionally omits sensor-specific settings.
5. Keep the actual 10 x 10 physical pattern and calibrate the live camera's pixel spacing. The current live defaults are tuned to an existing sensor/tag, not every newly printed surface.

The live pose uses its documented tag origin; the STL uses plate-centered XY coordinates. `metadata.json` provides `coding_origin_from_plate_top_left_mm` and `decoder_to_plate_top_left_offset_mm` to relate them. For a decoder center `[x,y]`, add the latter offset to obtain the sensor center in plate-top-left coordinates. Subtract half the plate width per axis to obtain plate-centered XY. Image and exported raster axes point right/down; this does not by itself define a robot frame.

The default paper-example origin is half a lattice unit; the existing legacy decoder retains its one-lattice-unit origin. These offsets must not be silently interchanged when using generated tags for manipulation.

## Code layout and validation

```text
web/
  __main__.py          python -m web entry point
  app.py               Configuration, form route and download service
  generator.py         Shared-codec patterns, previews and export bundle
  geometry.py          Voxel-based parts with cylindrical/hemispherical dots
  config.yaml          Server settings and form defaults
  templates/index.html English form
  static/app.js        Form submission, feedback and downloads
  static/style.css     Responsive page styling
  requirements.txt     Optional Web dependencies
```

Checks cover both encodings against the decoder's symbol matrices, generated ArUco ID recognition, 100 exported dots, watertight meshes with positive volume, complete ZIP downloads, invalid requests, and download-path restrictions. The browser form, generation feedback, preview, and download links have also been exercised. Printed fit and pose accuracy still require physical validation.

## Provenance

This module replaces the former `jiangjiaming1/web` working tree copied into the project. Geometry follows its `fab2.py` voxel/marching-cubes approach; broken imports, unused experimental dependencies, global parameter coupling, and generated artifacts were removed. Dot coding is now shared with the decoder. Both parts use consistent assembly coordinates and upward Z instead of the former negative-Z export convention.

See the repository's `NOTICE` and retained `LICENSE`. No additional upstream licensing rights or official implementation equivalence are asserted.
