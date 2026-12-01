"""calibrate(): replay the feeds through the FP32 model and collect activation statistics."""

from dataclasses import dataclass, replace
from pathlib import Path
import copy
import hashlib
import tempfile
import numpy as np
import onnx
from opennpu_quant._io import object_hash
from opennpu_quant.graph.model import model_identity
from opennpu_quant.ort.session import create_session, environment
from opennpu_quant.ort.fetch import run_tensors
from .config import CalibrationConfig, QuantizationConfig
from opennpu_quant._types import OnnxSource, FeedFactory
from opennpu_quant.ort.config import OrtConfig
from .histograms import FixedHistograms


from opennpu_quant._feeds import feed_digest


@dataclass(frozen=True)
class CalibrationStats:
    """Collected ranges, histograms and reuse evidence returned by calibrate().

    Attributes
    ----------
    model_identity, plan_identity, samples_identity : str
        Original model, histogram plan and ordered input fingerprints.
    sample_count, histogram_bins : int
        Collected feed count and bin count.
    minmax, histograms : dict, FixedHistograms
        Tensor ranges and signed/absolute histogram observations.
    protection : dict
        Activation boundaries used for graph and tensor coverage validation.
    environment : dict
        Numerical ORT collection profile; physical paths are not compatibility proof.
    statistics_identity : str
        Digest of the numerical ranges, histogram content and shared-group plan.
    quantizer_plan : dict or None
        Versioned shared quantizers, observers, constraints and consumer bindings.
        None for legacy tensor collection. Group histograms count observations
        at each recorded site; sample_count always counts input feeds.

    Use calibrate() rather than constructing evidence manually. The dataclass is
    frozen, but nested arrays/dicts must also remain unchanged. quantize() validates
    model, plan, histograms, environment and statistics before reuse.

    Examples
    --------
    With model and a replayable feeds function:

    >>> from opennpu_quant import calibrate, quantize, QuantizationConfig
    >>> stats = calibrate(model, feeds)
    >>> reused = quantize(model, stats, config=QuantizationConfig())
    >>> assert stats.sample_count > 0
    """

    model_identity: str
    plan_identity: str
    samples_identity: str
    sample_count: int
    histogram_bins: int
    minmax: dict
    histograms: FixedHistograms
    protection: dict
    environment: dict
    statistics_identity: str
    quantizer_plan: dict | None = None


def statistics_identity(ranges, histograms, quantizer_plan=None):
    digest = hashlib.sha256(object_hash(ranges).encode())
    for name, row in sorted(histograms.rows.items()):
        digest.update(name.encode())
        for key in ("signed", "absolute", "signed_edges", "absolute_edges"):
            digest.update(np.ascontiguousarray(row[key]).tobytes())
        digest.update(object_hash([int(row["count"]), int(row["images"])]).encode())
    if quantizer_plan is not None:
        digest.update(object_hash(quantizer_plan).encode())
    return digest.hexdigest()


def collection_plan(model, quantization=None):
    from .engine import require_folded

    if quantization is not None:
        require_folded(model, quantization.placement)
    return _observation_plan(model, quantization)


def _observation_plan(model, quantization):
    """Plan observations on an inferred graph after its placement preflight."""
    from .engine import layout, quantization_plan

    if quantization is not None and quantization.quantizer_sharing == "groups":
        plan = quantization_plan(model, quantization.scheme())
        groups = plan["quantizer_groups"]
        observations = {g["id"]: g["observers"] for g in groups["groups"]}
        identity = object_hash([plan["rows"], groups])
    else:
        plan = layout(model, "all")
        groups = None
        observations = {name: [name] for name in plan["tensors"]}
        identity = object_hash(plan["rows"])
    return plan, observations, groups, identity


def _collect_statistics(model, identity, collection, feeds, *, config, ort):
    if ort.optimization != "ORT_DISABLE_ALL":
        raise ValueError(
            "Calibration/QDQ require ORT_DISABLE_ALL to preserve protected boundaries"
        )
    return _collect_planned(
        model,
        identity,
        collection,
        feeds,
        bins=config.histogram_bins,
        session_factory=lambda source: create_session(source, ort),
        scratch=ort.scratch,
        execution=environment(ort),
    )


def _collect_planned(
    model, identity, collection, feeds, *, bins, session_factory, scratch, execution
):
    """Two passes over the feeds through a model that outputs every planned tensor.

    Pass 1 records min/max per tensor; pass 2 fills histograms with fixed edges at
    +/-(absmax * 1.00001 + 1e-6). Both passes must see identical ordered inputs.
    """
    from .engine import _add_calibration_outputs

    if not callable(feeds):
        raise TypeError(
            "calibrate() needs a fresh-iterator feed factory: a zero-argument callable "
            "returning a new iterator of {input name: array} dicts on every call "
            "(calibration reads inputs twice). Example: calibrate(model, lambda: iter(feed_list))"
        )
    plan, observations, group_plan, plan_identity = collection
    names = sorted({name for values in observations.values() for name in values})
    destinations = {name: [] for name in names}
    for group, sites in observations.items():
        for name in sites:
            destinations[name].append(group)
    ranges = {
        name: dict(lowest=float("inf"), highest=-float("inf")) for name in observations
    }
    signatures = []
    sample_digests = []
    counts = []
    with tempfile.TemporaryDirectory(
        dir=scratch, prefix="opennpu_calibration_"
    ) as directory:
        path = Path(directory) / "augmented.onnx"
        augmented = copy.deepcopy(model)
        _add_calibration_outputs(augmented, names)
        onnx.save_model(augmented, path)
        del augmented
        session = session_factory(path)
        for pass_index in range(2):
            if pass_index:
                for group, limits in ranges.items():
                    if limits["lowest"] == float("inf"):
                        raise ValueError(
                            "No FP32 calibration values observed for " + group
                        )
                histograms = FixedHistograms(ranges, bins)
            signature = hashlib.sha256()
            count = 0
            for feed in feeds():
                before = feed_digest(feed)
                if not pass_index:
                    sample_digests.append(before)
                elif count >= len(sample_digests) or sample_digests[count] != before:
                    raise ValueError(
                        "Calibration replay changed ordered samples or values"
                    )
                values = run_tensors(session, names, feed)
                if feed_digest(feed) != before:
                    raise ValueError("Calibration modified caller inputs")
                signature.update(before.encode())
                for name, value in zip(names, values):
                    if (
                        value.dtype != np.float32
                        or (not value.size and group_plan is None)
                        or (not np.isfinite(value).all())
                    ):
                        raise ValueError("Invalid FP32 calibration tensor: " + name)
                    for group in destinations[name]:
                        if pass_index:
                            histograms.add(group, value)
                        elif value.size:
                            ranges[group]["lowest"] = min(
                                ranges[group]["lowest"], float(value.min())
                            )
                            ranges[group]["highest"] = max(
                                ranges[group]["highest"], float(value.max())
                            )
                count += 1
            if not pass_index and not count:
                # Without samples the first pass leaves no range to histogram.
                raise ValueError("Calibration feeds yielded no samples")
            signatures.append(signature.hexdigest())
            counts.append(count)
        del session
    if counts[0] == 0 or counts[0] != counts[1] or signatures[0] != signatures[1]:
        raise ValueError("Calibration replay changed ordered samples or values")
    return CalibrationStats(
        identity,
        plan_identity,
        signatures[0],
        counts[0],
        bins,
        ranges,
        histograms,
        plan["protection"],
        execution or {},
        statistics_identity(ranges, histograms, group_plan),
        group_plan,
    )


def calibrate(
    model: OnnxSource,
    feeds: FeedFactory,
    *,
    config: CalibrationConfig | QuantizationConfig,
    ort: OrtConfig,
) -> CalibrationStats:
    """Require feeds() to replay identical ordered inputs for both passes."""
    if ort.optimization != "ORT_DISABLE_ALL":
        raise ValueError(
            "Calibration/QDQ require ORT_DISABLE_ALL to preserve protected boundaries"
        )
    from .engine import infer_model

    inferred = infer_model(model)
    quantization = config if isinstance(config, QuantizationConfig) else None
    collection = collection_plan(inferred, quantization)
    return _collect_statistics(
        inferred,
        model_identity(model),
        collection,
        feeds,
        config=quantization.calibration if quantization else config,
        ort=ort,
    )


def validate_statistics(model, stats, *, config, ort, samples_identity=None):
    """Validate an imported bundle against its consumer, never its original path."""
    from .engine import infer_model

    quantization = config if isinstance(config, QuantizationConfig) else None
    _validate_source(
        stats,
        model_identity(model),
        quantization.calibration if quantization else config,
        ort,
        samples_identity,
    )
    _validate_collection(stats, collection_plan(infer_model(model), quantization))


def _validate_source(stats, identity, config, ort, samples_identity=None):
    if not isinstance(stats, CalibrationStats):
        raise ValueError("Expected CalibrationStats")
    if stats.model_identity != identity:
        raise ValueError("Calibration model identity mismatch")
    if (
        stats.histogram_bins != config.histogram_bins
        or stats.histograms.bins != stats.histogram_bins
    ):
        raise ValueError("Calibration histogram configuration mismatch")
    if stats.environment != environment(ort):
        raise ValueError("Calibration ORT environment mismatch")
    if samples_identity is not None and stats.samples_identity != samples_identity:
        raise ValueError("Calibration ordered feed identity mismatch")


def rebind(stats, collection, identity):
    """Statistics of a calibration network, bound to the network it was folded into.

    Each observation of the target plan takes the ranges and histograms of the source
    observation with the same definition: a quantizer group with the same members, observers
    and constraints, or a tensor of the same name. Folding removes nodes, so an edge member
    is identified by its consumer's operator and outputs rather than its node index. The
    target identity, plan and protection replace the source's, so quantize() checks the
    result like the target's own statistics.
    """
    plan, observations, group_plan, plan_identity = collection
    if group_plan is None:
        names = {name: name for name in observations}
    elif stats.quantizer_plan is None:
        raise ValueError(
            "Statistics without quantizer groups cannot serve a grouped plan"
        )
    else:

        def definitions(quantizer_plan):
            nodes = quantizer_plan["nodes"]

            def member(name):
                if not name.startswith("edge:"):
                    return name
                _, index, port = name.split(":")
                node = nodes[int(index)]
                return ["edge", node["op_type"], node["outputs"], port]

            return {
                object_hash(
                    dict(
                        {k: v for k, v in g.items() if k not in ("id", "members")},
                        members=sorted(map(member, g["members"]), key=object_hash),
                    )
                ): g["id"]
                for g in quantizer_plan["groups"]
            }

        source = definitions(stats.quantizer_plan)
        names = {g: source.get(d) for d, g in definitions(group_plan).items()}
        if len(names) != len(group_plan["groups"]):
            raise ValueError("Ambiguous quantizer group definitions")
    if None in names.values() or sorted(names.values()) != sorted(stats.minmax):
        raise ValueError(
            "The calibration network's observations differ from the network's"
        )
    minmax = {target: stats.minmax[name] for target, name in names.items()}
    histograms = copy.copy(stats.histograms)
    histograms.rows = {
        target: stats.histograms.rows[name] for target, name in names.items()
    }
    return replace(
        stats,
        model_identity=identity,
        plan_identity=plan_identity,
        minmax=minmax,
        histograms=histograms,
        protection=plan["protection"],
        quantizer_plan=group_plan,
        statistics_identity=statistics_identity(minmax, histograms, group_plan),
    )


def _validate_collection(stats, collection):
    plan, observations, group_plan, plan_identity = collection
    if stats.quantizer_plan != group_plan:
        raise ValueError(
            "Calibration quantizer group plan mismatch; recalibrate with the quantization config"
        )
    if object_hash(stats.protection) != object_hash(plan["protection"]):
        raise ValueError("Calibration protection manifest was modified")
    if stats.plan_identity != plan_identity:
        raise ValueError("Calibration role/protection plan mismatch")
    if set(stats.minmax) != set(observations) or set(stats.histograms.rows) != set(
        observations
    ):
        raise ValueError("Calibration tensor coverage mismatch")
    if stats.sample_count < 1 or any(
        row["images"] != stats.sample_count * len(observations[name])
        or row["count"] < 1
        for name, row in stats.histograms.rows.items()
    ):
        raise ValueError("Calibration observation count mismatch")
    if stats.statistics_identity != statistics_identity(
        stats.minmax, stats.histograms, group_plan
    ):
        raise ValueError("Calibration statistics were modified")
    expected = FixedHistograms(stats.minmax, stats.histogram_bins)
    for name, row in stats.histograms.rows.items():
        shape = expected.rows[name]
        if any(row[key] != shape[key] for key in ("low", "high", "bound")):
            raise ValueError("Calibration histogram range metadata mismatch")
        for key in ("signed_edges", "absolute_edges"):
            if not np.array_equal(row[key], shape[key]):
                raise ValueError("Calibration histogram edges mismatch")
        for key in ("signed", "absolute"):
            counts = np.asarray(row[key])
            if (
                counts.shape != (stats.histogram_bins,)
                or counts.dtype != np.int64
                or np.any(counts < 0)
                or int(counts.sum()) != row["count"]
            ):
                raise ValueError("Calibration histogram counts mismatch")


def load_statistics(folder):
    """Load an explicit bundle; semantic validation is required before consumption."""
    from opennpu_quant._io import read_json

    folder = Path(folder)
    return CalibrationStats(
        histograms=FixedHistograms.load(folder / "histograms.npz"),
        **read_json(folder / "statistics.json"),
    )
