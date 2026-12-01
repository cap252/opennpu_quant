from dataclasses import dataclass
from pathlib import Path
from importlib.resources import files
from .._io import read_yaml


_RETIRED_MODELS = frozenset(
    {
        "efficientnet_lite0",
        "yolov9_t",
        "posenet_101",
        "deeplabv3plus_r50_voc",
        "yolov3_full",
        "yolov4_full",
        "yolov7_full",
        "yolov9_s",
    }
)


def require_supported(name):
    if name in _RETIRED_MODELS:
        raise ValueError(
            f"Unsupported model in the CNN30 release: {name}. "
            "Use a release supporting this model to prepare or execute it."
        )


@dataclass(frozen=True)
class ModelSpec:
    recipe: dict

    def __post_init__(self):
        require_supported(self.recipe.get("name"))
        validate_recipe_policy(self.recipe)

    @property
    def name(self):
        return self.recipe["name"]

    @classmethod
    def for_run(cls, name, directory, *, profile=None):
        """Load the local recipe when present, keeping the packaged default profile."""
        from .evaluation_profiles import apply_profile, profile_name

        local = Path(directory) / "recipe.yaml"
        spec = cls.load(local if local.is_file() else name)
        if spec.name != name:
            raise ValueError(f"Local recipe name {spec.name!r} does not match {name!r}")
        if profile is None and name in model_names():
            profile = profile_name(cls.load(name).recipe)
            previous = profile_name(spec.recipe)
            if local.is_file() and previous != profile:
                import warnings

                warnings.warn(
                    f"{name}: local profile {previous} is replaced by the packaged "
                    f"default {profile}. To compare another convention, set "
                    f"evaluation.profiles.{name} explicitly.",
                    UserWarning,
                    stacklevel=2,
                )
        return cls(apply_profile(spec.recipe, profile)) if profile is not None else spec

    @classmethod
    def load(cls, name):
        require_supported(str(name))
        path = Path(name)
        if path.is_file():
            data = read_yaml(path)
        else:
            if str(name) not in model_names():
                raise ValueError(
                    f"Unknown model: {name}. Packaged models: {', '.join(model_names())}"
                )
            data = read_yaml(
                files("opennpu_quant.resources.models").joinpath(str(name) + ".yaml")
            )
        required = {
            "name",
            "title",
            "task",
            "dataset",
            "metric",
            "input",
            "graphs",
            "preprocess",
            "decode",
            "source",
            "export",
        }
        allowed = required | {"network_input_map", "calibration"}
        if not isinstance(data, dict):
            raise ValueError(f"Model recipe must be a mapping: {name}")
        missing, unknown = required - set(data), set(data) - allowed
        if missing or unknown:
            _reject_removed_settings(data)
            raise ValueError(
                f"Invalid model recipe keys in {name}: "
                f"missing {sorted(missing)}, unknown {sorted(map(str, unknown))}"
            )
        if (
            set(data["graphs"]) - {"network", "preprocess", "postprocess"}
            or "network" not in data["graphs"]
        ):
            raise ValueError("Expected a network and optional host graphs")
        calibration = data.get("calibration")
        if calibration is not None:
            shape = data["input"]["shape"]
            if (
                not isinstance(calibration, dict)
                or set(calibration) != {"network", "preprocess"}
                or not isinstance(calibration["preprocess"], dict)
                or "kind" not in calibration["preprocess"]
            ):
                raise ValueError("calibration needs a network and a preprocess mapping")
            if not data["export"].get("dynamic_spatial") or any(
                type(d) is not int for d in shape
            ):
                raise ValueError(
                    "calibration applies to fixed-input recipes traced with dynamic_spatial"
                )
        for value in recipe_files(data):
            if Path(value).is_absolute() or ".." in Path(value).parts:
                raise ValueError("Unsafe graph path")
        return cls(data)


def recipe_files(recipe):
    """Graph files of an exported model folder, the calibration network included."""
    names = list(recipe["graphs"].values())
    if "calibration" in recipe:
        names.append(recipe["calibration"]["network"])
    return names


def calibration_recipe(recipe):
    """Recipe of the calibration network: the traced network with symbolic spatial axes,
    read with the source preprocessing instead of the fixed input's padding."""
    derived = {k: v for k, v in recipe.items() if k != "calibration"}
    spatial = (2, 3) if recipe["input"]["layout"] == "NCHW" else (1, 2)
    shape = list(recipe["input"]["shape"])
    shape[spatial[0]], shape[spatial[1]] = "height", "width"
    derived.update(
        input=dict(recipe["input"], shape=shape),
        graphs={"network": recipe["calibration"]["network"]},
        preprocess=recipe["calibration"]["preprocess"],
    )
    return derived


def model_names():
    return sorted(
        p.name[:-5]
        for p in files("opennpu_quant.resources.models").iterdir()
        if p.name.endswith(".yaml")
    )


# Built-in preprocessing kinds that fix the network input layout.
PREPROCESS_LAYOUT = {
    "center_crop": "NCHW",
    "letterbox": "NCHW",
    "resize_bgr_mean": "NCHW",
    "resize_uint8": "NHWC",
    **dict.fromkeys(
        (
            "resize_normalize",
            "nanodet",
            "unet_letterbox",
            "mmseg_resize",
            "mmseg_letterbox",
            "yolov5_letterbox",
            "yolov7_letterbox",
            "yolox",
            "letterbox_dynamic",
            "aligned_face",
        ),
        "NCHW",
    ),
}


def _reject_removed_settings(recipe):
    """Reject removed keys without restricting plugin-owned preprocessing settings."""
    paths = [
        "outputs",
        "network_outputs",
        "metric_params",
        "input.dtype",
        "export.framework_parity.rtol",
        "export.framework_parity.atol",
        "export.framework_parity.require_top5_order",
    ]
    kind = recipe.get("preprocess", {}).get("kind")
    if kind in ("resize_uint8", "resize_bgr_mean"):
        paths.append("preprocess.interpolation")
    elif kind == "longer_side_pad":
        paths.append("preprocess.pad")
    decode_keys = {
        "retinaface": ("record", "rescale", "priors.clip"),
        "tf_od_api": ("boxes_to",),
        "yolo": (
            "score",
            "boxes",
            "category_ids",
            "nms.impl",
            "nms.per_class",
            "nms.score_threshold",
        ),
    }
    paths.extend(
        "decode." + key
        for key in decode_keys.get(recipe.get("decode", {}).get("kind"), ())
    )
    removed = []
    for path in sorted(paths):
        node = recipe
        for key in path.split("."):
            if not isinstance(node, dict) or key not in node:
                break
            node = node[key]
        else:
            removed.append(path)
    if removed:
        raise ValueError(
            "Unknown setting(s): "
            + ", ".join(removed)
            + ". Remove these keys; their behavior is fixed or the setting is no longer supported."
        )


def validate_recipe_policy(recipe):
    """Check that recipe settings agree with each other and with the preprocessing."""
    _reject_removed_settings(recipe)
    from .evaluation_profiles import profile_name

    profile_name(recipe)
    layout = recipe.get("input", {}).get("layout")
    if layout not in ("NCHW", "NHWC"):
        raise ValueError("Recipe input.layout must be NCHW or NHWC")
    kind = recipe.get("preprocess", {}).get("kind")
    expected = PREPROCESS_LAYOUT.get(kind)
    if expected and layout != expected:
        raise ValueError(f"Preprocessing {kind} produces {expected}; set input.layout")
    if not isinstance(recipe.get("export", {}).get("framework_parity", {}), dict):
        raise ValueError("export.framework_parity must be a mapping")
    if recipe.get("export", {}).get("family") == "tf_deeplab":
        for key in ("graph_input", "graph_output"):
            value = recipe["export"].get(key)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError("Invalid DeepLab graph tensor name: " + key)
