"""Load and validate experiment YAML: core10, cnn30 or a user file.

An experiment names the models, scheme families, conditions and run settings.
validate() rejects unknown keys and wrong types before any work starts, and every
error names the YAML key path, e.g. "adaround.steps must be an integer >= 1".
"""

from dataclasses import fields
from functools import cache
from importlib.resources import files
import json
from pathlib import Path
import re
import warnings

from ._io import read_yaml
from ._validation import (
    check_boolean,
    check_device,
    check_integer,
    check_mapping,
    check_number,
)
from .ort.config import DEFAULT_GPU_MEMORY_LIMIT
from .quant.config import AdaroundConfig
from .quant.scheme import Scheme

PRESETS = ("core10", "cnn30")
DEFAULT_INPUT_CACHE_BYTES = 2 * 1024**3
# Top-level sections; activation_cache is the only optional one.
SECTIONS = {
    "name",
    "models",
    "runtime",
    "calibration",
    "schemes",
    "conditions",
    "percentiles",
    "adaround",
    "activation_cache",
    "evaluation",
    "output",
    "report",
}
# Section -> (allowed keys, required keys).
SECTION_KEYS = {
    "runtime": (
        {"device", "intra_op_threads", "inter_op_threads", "cuda"},
        {"device", "intra_op_threads", "inter_op_threads"},
    ),
    "calibration": (
        {
            "device",
            "histogram_bins",
            "samples",
            "input_cache",
            "expected_samples_identity",
            "source_inputs",
        },
        {"device", "histogram_bins", "samples"},
    ),
    "evaluation": ({"limit", "profiles"}, {"limit"}),
    "output": (
        {
            "save_qdq_models",
            "save_predictions",
            "raw_samples",
            "raw_sample_ids",
            "raw_max_bytes",
        },
        {"save_qdq_models", "save_predictions"},
    ),
    "report": ({"primary_metric", "target_mean_recovery"}, set()),
    "activation_cache": (
        {"enabled", "host_bytes", "device_bytes", "device_reserve_bytes"},
        set(),
    ),
}


def load_config(name="core10"):
    """Load a packaged preset or an experiment YAML/JSON file and validate it."""
    path = Path(name)
    if not path.is_file():
        if str(name) not in PRESETS:
            raise ValueError(
                f"Experiment file not found: {name}. Pass an existing YAML file "
                f"or a packaged preset: {', '.join(PRESETS)}"
            )
        path = files("opennpu_quant.resources.experiments").joinpath(
            str(name) + ".yaml"
        )
    if path.name.endswith(".json"):
        from ._io import read_json

        value = read_json(path)
    else:
        value = read_yaml(path)
    validate(value)
    return value


def validate(value, *, models_dir=None):
    """Check an experiment mapping. With models_dir, local recipes are checked too."""
    check_mapping(
        value, "experiment", allowed=SECTIONS, required=SECTIONS - {"activation_cache"}
    )
    _validate_names(value)
    _validate_settings(value)
    _validate_conditions(value)
    _validate_models(value, models_dir)
    check_mapping(
        value["adaround"],
        "adaround",
        allowed={field.name for field in fields(AdaroundConfig)},
    )
    try:
        AdaroundConfig(**value["adaround"])
    except ValueError as error:
        raise ValueError(f"adaround.{error}") from None


def _validate_names(value):
    if not isinstance(value["models"], (list, tuple)):
        raise ValueError("models must be a list of model names")
    check_mapping(value["conditions"], "conditions")
    if not value["conditions"]:
        raise ValueError("conditions must contain at least one condition")
    for section in ("schemes", "percentiles", "adaround"):
        check_mapping(value[section], section)
    for path, names in (
        ("name", [value["name"]]),
        ("models", value["models"]),
        ("conditions", value["conditions"]),
    ):
        if any(
            not isinstance(n, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", n)
            for n in names
        ):
            raise ValueError(
                path + " must use simple names (letters, digits, '_' or '-')"
            )
    if not value["models"]:
        raise ValueError("models must list at least one model")
    if len(value["models"]) != len(set(value["models"])):
        raise ValueError("Unique model names required")


def _validate_settings(value):
    from .results import report_policy

    for section, (allowed, required) in SECTION_KEYS.items():
        check_mapping(
            value.get(section, {}), section, allowed=allowed, required=required
        )
    samples = check_mapping(value["calibration"]["samples"], "calibration.samples")
    if not samples:
        raise ValueError("calibration.samples must contain dataset sample counts")
    for dataset, count in samples.items():
        check_integer(count, f"calibration.samples.{dataset}", 1)
    expected = check_mapping(
        value["calibration"].get("expected_samples_identity", {}),
        "calibration.expected_samples_identity",
    )
    for model, digest in expected.items():
        if (
            model not in value["models"]
            or not isinstance(digest, str)
            or not re.fullmatch(r"[0-9a-f]{64}", digest)
        ):
            raise ValueError(
                "calibration.expected_samples_identity must map selected models to SHA256 digests"
            )
    sources = value["calibration"].get("source_inputs", [])
    if (
        not isinstance(sources, list)
        or any(not isinstance(model, str) for model in sources)
        or len(set(sources)) != len(sources)
    ):
        raise ValueError("calibration.source_inputs must list distinct model names")
    for field in ("intra_op_threads", "inter_op_threads"):
        check_integer(value["runtime"][field], "runtime." + field, 0)
    limit = value["evaluation"]["limit"]
    if limit is not None:
        check_integer(limit, "evaluation.limit", 1)
    profiles = check_mapping(
        value["evaluation"].get("profiles", {}), "evaluation.profiles"
    )
    from .models.evaluation_profiles import validate_profile

    for model, profile in profiles.items():
        validate_profile(model, profile)
    for field in ("save_qdq_models", "save_predictions"):
        check_boolean(value["output"][field], "output." + field)
    from .evaluation.capture import settings as capture_settings

    capture_settings(value["output"])
    for field, item in value.get("activation_cache", {}).items():
        if field == "enabled":
            check_boolean(item, "activation_cache.enabled")
        else:
            check_integer(item, "activation_cache." + field, 0)
    check_device(value["runtime"]["device"], "runtime.device")
    check_device(value["calibration"]["device"], "calibration.device", allow_run=True)
    check_integer(
        value["calibration"]["histogram_bins"], "calibration.histogram_bins", 2
    )
    cache = value["calibration"].get("input_cache", {})
    check_mapping(cache, "calibration.input_cache", allowed={"enabled", "max_bytes"})
    check_boolean(cache.get("enabled", False), "calibration.input_cache.enabled")
    check_integer(
        cache.get("max_bytes", DEFAULT_INPUT_CACHE_BYTES),
        "calibration.input_cache.max_bytes",
        1,
    )
    report_policy(value.get("report"))
    cuda = value["runtime"].get("cuda", {})
    check_mapping(cuda, "runtime.cuda", allowed={"gpu_mem_limit"})
    check_integer(
        cuda.get("gpu_mem_limit", DEFAULT_GPU_MEMORY_LIMIT),
        "runtime.cuda.gpu_mem_limit",
        1,
    )


def _validate_models(value, models_dir):
    from .models.spec import ModelSpec, model_names, require_supported

    packaged = model_names()
    for model in value["models"]:
        require_supported(model)
        local = (
            Path(models_dir) / model / "recipe.yaml" if models_dir is not None else None
        )
        source = local if local is not None and local.is_file() else model
        if models_dir is not None and (source != model or model in packaged):
            spec = ModelSpec.load(source)
            if spec.recipe["task"] == "face_verification":
                from .data.lfw_protocol import require_full

                require_full(limit=value["evaluation"]["limit"])
            dataset = spec.recipe["dataset"]
            if dataset not in value["calibration"]["samples"]:
                raise ValueError(
                    f"Missing setting: calibration.samples.{dataset} (model '{model}')"
                )
            if model in value["calibration"].get("source_inputs", []) and (
                "calibration" not in spec.recipe
            ):
                raise ValueError(
                    f"calibration.source_inputs lists {model}, whose recipe has no calibration network"
                )
        for condition, policy in value["conditions"].items():
            if policy:
                scheme_for_condition(value, model, condition)
    if models_dir is not None:
        # A profile for an unselected model is fine; one for no known model is a typo.
        known = set(packaged) | {
            path.parent.name for path in Path(models_dir).glob("*/recipe.yaml")
        }
        unknown = sorted(
            str(model)
            for model in value["evaluation"].get("profiles", {})
            if model not in known
        )
        if unknown:
            raise ValueError(
                "evaluation.profiles names unknown models: " + ", ".join(unknown)
            )
        unknown = sorted(
            model
            for model in value["calibration"].get("source_inputs", [])
            if model not in known
        )
        if unknown:
            raise ValueError(
                "calibration.source_inputs names unknown models: " + ", ".join(unknown)
            )


def _validate_conditions(value):
    for name, row in value["conditions"].items():
        check_mapping(row, "conditions." + name, allowed={"scheme", "adaround"})
        if name == "fp32" and row:
            raise ValueError("conditions.fp32 must be an empty mapping: fp32: {}")
        if "adaround" in row:
            check_boolean(row["adaround"], f"conditions.{name}.adaround")
        if row and (
            not isinstance(row.get("scheme"), str)
            or row["scheme"] not in value["schemes"]
        ):
            raise ValueError(
                f"Invalid conditions.{name}.scheme; scheme families: "
                + ", ".join(map(str, value["schemes"]))
            )
        if not row and name != "fp32":
            raise ValueError(f"conditions.{name} needs a scheme; only fp32 may omit it")
    used = {row["scheme"] for row in value["conditions"].values() if row}
    for family in sorted(used):
        fields = value["schemes"][family]
        if (
            isinstance(fields, dict)
            and fields.get("placement") == "npu"
            and "fuse_activations" not in fields
        ):
            # Stored policies keep this compatibility default, so the value stays true.
            warnings.warn(
                f"schemes.{family} sets placement: npu without fuse_activations, which "
                "reads as fuse_activations: true and fuses producer and activation "
                "boundaries. The presets set false; set the field explicitly.",
                UserWarning,
                stacklevel=2,
            )


def _scheme_key(fields):
    # Recorded percentiles select ranges, so they apply to either Q/DQ placement.
    normalized = Scheme().to_dict() | fields
    # Serialization omits this default; explicit YAML defaults have the same key.
    if normalized.get("quantizer_sharing", "legacy") == "legacy":
        normalized.pop("quantizer_sharing", None)
    return json.dumps(
        {
            k: v
            for k, v in normalized.items()
            if k
            not in ("percentile", "histogram_bins", "placement", "fuse_activations")
        },
        sort_keys=True,
    )


@cache
def _recorded_percentiles():
    """Recorded policies distinguish RTN from AdaRound, including renamed conditions."""
    source = read_yaml(files("opennpu_quant.resources.experiments") / "cnn30.yaml")
    recorded = {}
    for model in source["models"]:
        for condition, policy in source["conditions"].items():
            if not policy:
                continue
            family = policy["scheme"]
            scheme = source["schemes"][family]
            explicit = source["percentiles"][model]
            percentile = explicit.get(family, explicit.get(condition))
            if percentile is None:
                raise ValueError("Packaged presets require explicit percentiles")
            key = (model, _scheme_key(scheme), bool(policy.get("adaround")))
            recorded.setdefault(key, set()).add(percentile)
    return recorded


def scheme_for_condition(config, model, condition):
    """Resolve the actual policy of a condition. FP32 has no quantization scheme."""
    policy = config["conditions"][condition]
    return (
        _scheme_for(
            config,
            model,
            policy["scheme"],
            adaround=bool(policy.get("adaround")),
            condition=condition,
        )
        if policy
        else None
    )


def _scheme_for(config, model, family, *, adaround, condition):
    fields = dict(check_mapping(config["schemes"][family], f"schemes.{family}"))
    check_boolean(
        fields.get("activation_symmetric", False),
        f"schemes.{family}.activation_symmetric",
    )
    bins = fields.get("quantized_bins", 128)
    check_integer(bins, f"schemes.{family}.quantized_bins", 2)
    if bins > config["calibration"]["histogram_bins"]:
        raise ValueError(
            f"calibration.histogram_bins must be >= schemes.{family}.quantized_bins ({bins})"
        )
    if fields.get("percentile") in ("per_model", "recorded"):
        path = f"percentiles.{model}"
        per_model = config["percentiles"].get(model)
        if per_model is not None:
            check_mapping(per_model, path)
        if per_model is not None and family in per_model:
            percentile = per_model[family]
        elif per_model is not None and condition in per_model:
            percentile = per_model[condition]
        elif fields["percentile"] == "recorded":
            values = _recorded_percentiles().get(
                (model, _scheme_key(fields), adaround), set()
            )
            if len(values) != 1:
                raise ValueError(
                    f"Missing setting: {path}.{family}. No single percentile in the "
                    f"packaged selection matches this model, schemes.{family} and "
                    f"{condition}. Set an explicit percentile."
                )
            percentile = next(iter(values))
        else:
            raise ValueError(
                "Missing setting: " + path + ("" if per_model is None else "." + family)
            )
        check_number(percentile, f"{path}.{family}")
        if not 0 < percentile <= 100:
            raise ValueError(f"{path}.{family} must be in (0, 100]")
        fields["percentile"] = percentile
    elif fields.get("percentile") is not None:
        check_number(fields["percentile"], f"schemes.{family}.percentile")
        if not 0 < fields["percentile"] <= 100:
            raise ValueError(f"schemes.{family}.percentile must be in (0, 100]")
    fields["histogram_bins"] = config["calibration"]["histogram_bins"]
    try:
        # Experiment files are persisted policies, just like result.json schemes.
        return Scheme.from_dict(fields)
    except TypeError as error:
        raise ValueError(f"Invalid schemes.{family} setting: {error}") from None


def runtime(config, device=None):
    """OrtConfig for the experiment's runtime settings (device defaults to runtime.device)."""
    from .ort.config import OrtConfig

    policy = config["runtime"]
    device = device or policy["device"]
    check_device(device, "runtime.device")
    opts = dict(
        intra_op_threads=policy["intra_op_threads"],
        inter_op_threads=policy["inter_op_threads"],
    )
    if device == "cpu":
        return OrtConfig.cpu(**opts)
    return OrtConfig.cuda(
        int(device[5:]),
        memory_limit=policy.get("cuda", {}).get(
            "gpu_mem_limit", DEFAULT_GPU_MEMORY_LIMIT
        ),
        **opts,
    )
