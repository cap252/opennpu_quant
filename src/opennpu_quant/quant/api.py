"""quantize(): calibrate (or reuse statistics) -> select ranges -> insert Q/DQ -> AdaRound."""

from dataclasses import dataclass, replace
from onnx import TensorProto
from opennpu_quant.graph.model import load_model, model_identity
from .calibration import (
    CalibrationStats,
    collection_plan,
    _collect_statistics,
    _validate_source,
    _validate_collection,
)
from .config import QuantizationConfig
from opennpu_quant._types import OnnxSource, FeedFactory
from opennpu_quant.ort.config import OrtConfig


@dataclass(frozen=True)
class QuantizationResult:
    """Owned QDQ model and evidence returned by quantize() or apply_adaround().

    Attributes
    ----------
    model : onnx.ModelProto
        Result graph; the caller's original model is not modified.
    config : QuantizationConfig
        Effective quantization policy. RTN construction clears config.adaround;
        optimization then sets config.adaround and records audit['adaround'].
    range_identity : str
        Selected range/encoding identity, preserved by fixed-encoding AdaRound.
    audit : dict
        Source-model and ordered calibration-input identities, encoded-parameter
        and protection checks and, when
        optimized, AdaRound details. Do not edit evidence to force reuse.

    Examples
    --------
    With a prepared model and feeds:

    >>> from opennpu_quant import quantize, QuantizationConfig
    >>> result = quantize(model, feeds, config=QuantizationConfig())
    >>> assert result.range_identity == result.audit['range_identity']
    """

    model: object
    config: QuantizationConfig
    range_identity: str
    audit: dict


def quantize(
    model: OnnxSource,
    calibration: FeedFactory | CalibrationStats,
    *,
    config: QuantizationConfig,
    ort: OrtConfig,
    reconstruction_feeds: FeedFactory | None = None,
    adaround_checkpoint_dir=None,
) -> QuantizationResult:
    from .engine import infer_model

    reconstruction = (
        reconstruction_feeds
        if reconstruction_feeds is not None
        else (calibration if callable(calibration) else None)
    )
    if config.adaround is not None and reconstruction is None:
        raise ValueError("AdaRound with CalibrationStats requires reconstruction_feeds")

    if ort.optimization != "ORT_DISABLE_ALL":
        raise ValueError("QDQ requires ORT_DISABLE_ALL")
    owned = load_model(model)
    _validate_network(owned)
    identity = model_identity(owned)
    inferred = infer_model(owned)
    collection = collection_plan(inferred, config)
    stats = (
        calibration
        if isinstance(calibration, CalibrationStats)
        else _collect_statistics(
            inferred,
            identity,
            collection,
            calibration,
            config=config.calibration,
            ort=ort,
        )
    )
    value = _rtn_from_statistics(inferred, identity, stats, collection, config, ort)
    if config.adaround is not None:
        from .adaround import apply_adaround

        return apply_adaround(
            owned,
            value,
            reconstruction,
            config=config.adaround,
            ort=ort,
            checkpoint_dir=adaround_checkpoint_dir,
        )
    return value


def _validate_network(model):
    supported = (TensorProto.FLOAT, TensorProto.INT64, TensorProto.BOOL)
    if any(v.type.tensor_type.elem_type not in supported for v in model.graph.input):
        raise ValueError(
            "Only FP32 features and explicit INT64/boolean structural inputs are supported"
        )
    opset = next(
        (v.version for v in model.opset_import if v.domain in ("", "ai.onnx")), 0
    )
    if not 13 <= opset <= 21:
        raise ValueError("QDQ supports verified ONNX opsets 13 through 21")


def _rtn_from_statistics(inferred, identity, stats, collection, config, ort):
    from .engine import quantization_plan, quantize_planned
    from .ranges import select_ranges

    _validate_source(stats, identity, config.calibration, ort)
    _validate_collection(stats, collection)
    # A valid scope can select no boundaries. Validation above still checks
    # feeds, replay, coverage and evidence; histogram estimators need no work.
    ranges = (
        {}
        if stats.quantizer_plan is not None and not stats.quantizer_plan["groups"]
        else select_ranges(
            stats.histograms,
            stats.minmax,
            config=config.calibration,
            activation_symmetric=config.activation_symmetric,
        )
    )
    rtn_config = replace(config, adaround=None)
    scheme = rtn_config.scheme()
    # Groups plan the exact emission layout before calibration. Legacy
    # statistics cover all tensors and may be reused for different placements.
    plan = (
        collection[0]
        if stats.quantizer_plan is not None
        else quantization_plan(inferred, scheme, stats.protection)
    )
    result, audit = quantize_planned(inferred, ranges, scheme, plan)
    audit["source_model_identity"] = identity
    audit["calibration_inputs_identity"] = stats.samples_identity
    return QuantizationResult(result, rtn_config, audit["range_identity"], audit)
