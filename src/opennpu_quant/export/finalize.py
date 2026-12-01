import copy
import numpy as np
import onnx
from ..graph.folding import describe, fold_into_conv, unfolded
from ..graph.partition import extract, rename_input
from ..ort.session import create_session
from ..ort.config import OrtConfig
from ..ort.fetch import run_tensors
from .parity import framework_compare as framework_compare, validate_framework

# onnxsim can expose a rewrite only after another pass removed a node; for example a
# no-op Reshape between a Conv and its BatchNormalization. Repeat until nothing changes.
MAX_SIMPLIFY_PASSES = 4


def _structure(model):
    return (
        tuple((n.op_type, tuple(n.input), tuple(n.output)) for n in model.graph.node),
        tuple(sorted(t.name for t in model.graph.initializer)),
    )


def _require_folded(network):
    remaining = unfolded(network)
    if remaining:
        raise ValueError(
            "The network graph keeps operators that NPU kernels fold into Conv: "
            + describe(remaining)
            + ". Fold them into the adjacent convolution before export."
        )


def simplify(model, recipe):
    """Simplify a copy while preserving public inputs and runtime overrides.

    Detach optional-input defaults during each onnxsim call so they cannot be
    folded as constants; restore their original values only after contract checks.
    ``mutable_initializer=True`` alone does not prevent onnxsim constant folding.
    """
    import onnxsim

    model = copy.deepcopy(model)
    inputs = [(v.name, v.type.SerializeToString()) for v in model.graph.input]
    output_types = [(v.name, v.type.tensor_type.elem_type) for v in model.graph.output]
    input_names = {name for name, _ in inputs}
    defaults = {
        t.name: copy.deepcopy(t)
        for t in model.graph.initializer
        if t.name in input_names
    }
    for passes in range(1, MAX_SIMPLIFY_PASSES + 1):
        before = _structure(model)
        constants = [t for t in model.graph.initializer if t.name not in defaults]
        del model.graph.initializer[:]
        model.graph.initializer.extend(constants)
        model, checked = onnxsim.simplify(
            model,
            check_n=0,
            perform_optimization=recipe["export"].get("simplify_optimization", True),
            skipped_optimizers=recipe["export"].get("skipped_optimizers"),
            mutable_initializer=True,
        )
        if not checked:
            raise ValueError("onnxsim validation failed")
        if inputs != [(v.name, v.type.SerializeToString()) for v in model.graph.input]:
            raise ValueError("onnxsim changed the graph input contract")
        if output_types != [
            (v.name, v.type.tensor_type.elem_type) for v in model.graph.output
        ]:
            raise ValueError("onnxsim changed the graph output names or dtypes")
        # There were no defaults in the graph given to onnxsim. Reject invented
        # defaults before restoration; never hide a changed value by overwriting it.
        if any(t.name in input_names for t in model.graph.initializer):
            raise ValueError("onnxsim changed runtime-overridable initializer defaults")
        model.graph.initializer.extend(defaults.values())
        if _structure(model) == before:
            break
    return model, passes


def compare(expected, actual, *, scaled=False):
    """Max absolute difference per output. Differences above tolerance raise.

    ``scaled`` adds 1e-5 of each output's largest magnitude to the absolute tolerance.
    Folding into Conv changes float32 rounding in every convolution, and elements near
    zero of a large-scale output (pixel coordinates) can then exceed a fixed 1e-5.
    """
    if set(expected) != set(actual):
        raise ValueError("Output names changed")
    result = {}
    for name, a in expected.items():
        b = actual[name]
        if a.shape != b.shape or a.dtype != b.dtype:
            raise ValueError("Output shape/dtype changed: " + name)
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError("Nonfinite export output")
        atol = 1e-5 * (max(1.0, float(np.abs(a).max())) if scaled and a.size else 1.0)
        np.testing.assert_allclose(a, b, rtol=1e-4, atol=atol, err_msg=name)
        result[name] = (
            float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))
            if a.size
            else 0.0
        )
    return result


def outputs(model, feeds):
    session = create_session(model, OrtConfig.cpu())
    names = [v.name for v in session.get_outputs()]
    return [dict(zip(names, run_tensors(session, names, feed))) for feed in feeds]


def finalize(raw, recipe, feeds, references, destination, *, validation="strict"):
    if validation not in ("strict", "functional"):
        raise ValueError("Unknown export validation mode")
    if not feeds or len(feeds) != len(references):
        raise ValueError("Export requires one framework reference per input fixture")
    fixed_input = recipe["export"].get("dynamic_spatial") and all(
        type(d) is int for d in recipe["input"]["shape"]
    )
    model = onnx.load(raw)
    onnx.checker.check_model(model, full_check=True)
    raw_values = outputs(model, feeds)
    checks = [
        dict(framework_raw=validate_framework(a, b, recipe, validation))
        for a, b in zip(references, raw_values, strict=True)
    ]
    transformations = {}
    if recipe["export"].get("fold_constant_floors"):
        from .boundaries import fold_constant_floors

        model, transformations["constant_floors"] = fold_constant_floors(model)

    if recipe["name"] == "yolov7_face":
        from .broadcast import replace_parameter_tiles
        from .boundaries import materialize_tensor_constants

        model, transformations["broadcast"] = replace_parameter_tiles(
            model, expected={"Add": 3, "Mul": 3}
        )
        model, transformations["constants"] = materialize_tensor_constants(model)
    model = onnx.shape_inference.infer_shapes(model, check_type=True)
    if recipe["export"].get("simplify", False):
        model, transformations["simplify_passes"] = simplify(model, recipe)
    model = onnx.shape_inference.infer_shapes(model, check_type=True)
    values = outputs(model, feeds)
    for check, a, b in zip(checks, raw_values, values, strict=True):
        check["raw_final"] = compare(a, b)
    available = {
        v.name
        for v in [*model.graph.input, *model.graph.value_info, *model.graph.output]
    }
    split = recipe["export"].get("split", {})
    boundary = split.get("network_input", "images")
    ends = split.get("network_outputs", [v.name for v in model.graph.output])
    if recipe["export"]["family"] == "retinanet":
        convs = [n for n in model.graph.node if n.op_type == "Conv"]
        stems = [n for n in convs if n.name.endswith("/backbone/body/conv1/Conv")]
        if len(stems) != 1 or stems[0] != convs[0]:
            raise ValueError("Ambiguous RetinaNet input transform boundary")
        boundary = stems[0].input[0]
    # tf2onnx suffix counters may differ. Resolve by verified dataflow and head semantics.
    if recipe["export"]["family"] == "tf_ssd":
        convs = [n for n in model.graph.node if n.op_type == "Conv"]
        if not convs or "Conv1" not in convs[0].name:
            raise ValueError("Ambiguous SSD stem")
        boundary = convs[0].input[0]
        ends = []
        for k in reversed(range(6)):
            for kind, tail in [
                ("Class", "ClassPredictor"),
                ("Box", "BoxEncodingPredictor"),
            ]:
                matches = [
                    x
                    for x in available
                    if x.endswith(
                        f"BoxPredictor/Convolutional{kind}Head_{k}/{tail}/BiasAdd:0"
                    )
                ]
                if len(matches) != 1:
                    raise ValueError("Ambiguous SSD head boundary")
                ends += matches
    if boundary not in available or any(x not in available for x in ends):
        raise ValueError(
            "Export boundary tensors changed; explicit resolver update required"
        )
    parts = {}
    if boundary != "images":
        parts["preprocess"] = extract(model, ["images"], [boundary])
        if any(
            n.op_type in ("Conv", "Gemm", "MatMul")
            for n in parts["preprocess"].graph.node
        ):
            raise ValueError("Network leaked into CPU input graph")
    if recipe["export"].get("split_detector"):
        from .boundaries import split_detector

        net, post, transformations["boundary"] = split_detector(model, recipe["name"])
        ends = [v.name for v in net.graph.output]
        parts["network"] = (
            rename_input(extract(net, [boundary], ends), boundary, "images")
            if boundary != "images"
            else net
        )
        parts["postprocess"] = post
        transformations["boundary"]["network_input_map"] = {"images": boundary}
        final_names = [v.name for v in model.graph.output]
    else:
        parts["network"] = rename_input(
            extract(model, [boundary], ends), boundary, "images"
        )
        final_names = [v.name for v in model.graph.output]
        if ends != final_names:
            parts["postprocess"] = extract(model, ends, final_names)
    if set(parts) != set(recipe["graphs"]):
        raise ValueError("Unexpected host partition topology")
    # NPU kernels apply BatchNormalization and channel affine constants inside the
    # convolution, so quantization must see them folded. Fold the network graph only,
    # and only after the split: the boundary search above reads the exported operators
    # (the YOLOv7-face split looks for its learned output scales), and host graphs run
    # as exported. The partition check below compares the folded network's outputs.
    parts["network"], folded = fold_into_conv(parts["network"])
    # Always clean the network after splitting and folding. A recipe's `simplify`
    # switch controls only the optional full-graph pass before the boundary search.
    # The CPU host graphs are already cut and cannot move across this pass.
    network_before_simplify = create_session(parts["network"], OrtConfig.cpu())
    parts["network"], transformations["network_simplify_passes"] = simplify(
        parts["network"], recipe
    )
    # Simplification can expose affine operators previously hidden by a Shape-
    # computed Reshape. Fold again, then inspect the graph that will be saved.
    parts["network"], newly_folded = fold_into_conv(parts["network"])
    if folded or newly_folded:
        transformations["folded_into_conv"] = folded + newly_folded
    _require_folded(parts["network"])
    sessions = {k: create_session(v, OrtConfig.cpu()) for k, v in parts.items()}
    for i, feed in enumerate(feeds):
        context = dict(feed)
        if "preprocess" in sessions:
            p = sessions["preprocess"]
            names = [v.name for v in p.get_outputs()]
            context.update(zip(names, run_tensors(p, names, feed)))
        net = sessions["network"]
        names = [v.name for v in net.get_outputs()]
        network_feed = {"images": context[boundary]}
        network_values = dict(zip(names, run_tensors(net, names, network_feed)))
        expected_network = dict(
            zip(names, run_tensors(network_before_simplify, names, network_feed))
        )
        try:
            checks[i]["network_simplify"] = compare(expected_network, network_values)
        except (AssertionError, ValueError) as error:
            raise ValueError(
                "Network simplification changed fixture outputs"
            ) from error
        context.update(network_values)
        if "postprocess" in sessions:
            p = sessions["postprocess"]
            names = [v.name for v in p.get_outputs()]
            context.update(
                zip(
                    names,
                    run_tensors(
                        p, names, {v.name: context[v.name] for v in p.get_inputs()}
                    ),
                )
            )
        checks[i]["partition"] = compare(
            values[i], {n: context[n] for n in final_names}, scaled=fixed_input
        )
    if fixed_input:
        # The trace keeps symbolic spatial axes, so its shape computations stay explicit
        # operators. Fold them at the recipe's fixed input size before saving.
        from .fixed_input import check_fixtures, fold

        if "preprocess" in parts:
            raise ValueError("Fixed-input folding does not support a CPU input graph")
        traced = parts["network"], parts.get("postprocess")
        if "calibration" in recipe:
            # Calibration on source inputs reads the traced network, which keeps its axes.
            onnx.checker.check_model(traced[0], full_check=True)
            onnx.save_model(traced[0], destination / recipe["calibration"]["network"])
        parts["network"], post, record = fold(*traced, recipe["input"]["shape"])
        # The fold changes no weights, but it is the graph that will be saved.
        _require_folded(parts["network"])
        if post is not None:
            parts["postprocess"] = post
        record["fixtures_identical"] = check_fixtures(
            traced, (parts["network"], post), feeds
        )
        transformations["fixed_input"] = record
        ends = [v.name for v in parts["network"].graph.output]
    structure = dict(state="not_checked", purpose="historical_release_comparison")
    for key, part in parts.items():
        onnx.checker.check_model(part, full_check=True)
        onnx.save_model(part, destination / recipe["graphs"][key])
    return dict(
        checks=checks,
        network_input_map={"images": boundary},
        network_outputs=ends,
        atol=1e-5,
        rtol=1e-4,
        fixture_count=len(feeds),
        state="passed",
        mode=validation,
        framework_parity_passed=all(
            c["framework_raw"].get("strict_passed", False) for c in checks
        ),
        framework_numerical_action="record_only",
        framework_raw_numerical_passed=all(
            c["framework_raw"]["raw_numerical_passed"] for c in checks
        ),
        framework_diagnostics_state=(
            "agreement"
            if all(c["framework_raw"]["state"] == "agreement" for c in checks)
            else "differences"
        ),
        transformations=transformations,
        release_structure=structure,
        execution_scope=dict(
            framework="cpu",
            network="cpu",
            host="cpu",
            gpu_network="not_checked",
        ),
    )
