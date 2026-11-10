"""Load and validate user-editable YAML defaults before CLI overrides."""

import math
from pathlib import Path

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "config.yaml"
BOOLEAN_KEYS = {"manual", "temporal_search"}
NUMBER_KEYS = {
    "grid_size",
    "grid_width",
    "tolerance",
    "area_min",
    "area_max",
    "depth_scale",
    "ring_confidence",
    "tracking_angle_range",
}
STRING_KEYS = {"camera_name", "device", "encoding"}
PATH_KEYS = {"weights"}
ALLOWED = (
    BOOLEAN_KEYS
    | NUMBER_KEYS
    | STRING_KEYS
    | PATH_KEYS
    | {"camera", "sns", "baseline_frames", "tracking_full_interval"}
)


def load_config(path):
    try:
        import yaml
    except ImportError as exc:
        raise ValueError(
            'YAML support is missing; run: python -m pip install -e ".[live]"'
        ) from exc

    class UniqueLoader(yaml.SafeLoader):
        pass

    def mapping(loader, node, deep=False):
        result = {}
        for key_node, value_node in node.value:
            key = loader.construct_object(key_node, deep=deep)
            if not isinstance(key, str):
                raise ValueError("Config keys must be strings")
            if key in result:
                raise ValueError(f"Duplicate config key: {key}")
            result[key] = loader.construct_object(value_node, deep=deep)
        return result

    UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, mapping)
    path = Path(path).expanduser().resolve()
    try:
        data = yaml.load(path.read_text(), Loader=UniqueLoader)
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError(f"Cannot read config {path}: {exc}") from exc
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ValueError("Config must be a YAML mapping")
    unknown = data.keys() - ALLOWED
    if unknown:
        raise ValueError(f"Unknown config keys: {', '.join(sorted(unknown))}")
    for key, value in data.items():
        if key in BOOLEAN_KEYS and type(value) is not bool:
            raise ValueError(f"{key} must be true or false (without quotes)")
        if key in NUMBER_KEYS and (type(value) not in (int, float) or not math.isfinite(value)):
            raise ValueError(f"{key} must be a finite number")
        if key in STRING_KEYS and (not isinstance(value, str) or not value.strip()):
            raise ValueError(f"{key} must be a nonempty string")
        if key == "camera" and value is not None and (type(value) is not int or value < 0):
            raise ValueError("camera must be null or a nonnegative integer")
        if key in ("baseline_frames", "tracking_full_interval") and (
            type(value) is not int or value < 1
        ):
            raise ValueError(f"{key} must be a positive integer")
        if key == "sns" and value is not None:
            if (
                not isinstance(value, list)
                or len(value) < 2
                or any(type(v) is not int or v not in range(4) for v in value)
            ):
                raise ValueError("sns must be null or a list of at least two integers from 0 to 3")
        if (
            key in PATH_KEYS
            and value is not None
            and (not isinstance(value, str) or not value.strip())
        ):
            raise ValueError(
                f"{key} must be a path string" + (" or null" if key == "weights" else "")
            )
    for key in PATH_KEYS:
        if key in data and data[key] is not None:
            target = Path(data[key]).expanduser()
            data[key] = target if target.is_absolute() else path.parent / target
    # null means use the bundled model, not disable reconstruction.
    if data.get("weights", "absent") is None:
        del data["weights"]
    return data
