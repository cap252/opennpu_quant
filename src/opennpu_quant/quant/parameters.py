import hashlib
import numpy as np
from onnx import numpy_helper
from opennpu_quant._io import object_hash
from opennpu_quant.graph.model import load_model
from .scales import normal_scale, is_pot


def equivalent_dq(actual, expected, arrays):
    """Compare the quantized source and effective parameters of a runtime DQ clone."""
    if (
        actual.op_type != "DequantizeLinear"
        or expected.op_type != actual.op_type
        or actual.domain != expected.domain
        or len(actual.input) not in (2, 3)
        or len(expected.input) not in (2, 3)
        or actual.input[0] != expected.input[0]
    ):
        return False

    def same(left, right):
        return left.dtype == right.dtype and np.array_equal(left, right)

    scale, other_scale = (arrays.get(n.input[1]) for n in (actual, expected))
    if scale is None or other_scale is None or not same(scale, other_scale):
        return False
    zeros = []
    for node in (actual, expected):
        name = node.input[2] if len(node.input) == 3 else ""
        if name and name not in arrays:
            return False
        zeros.append(arrays[name] if name else None)
    a, b = zeros
    # ONNX defaults an omitted zero point to zero in the source's dtype.
    if a is None or b is None:
        present = b if a is None else a
        same_zero = present is None or not np.any(present)
    else:
        same_zero = same(a, b)
    return (
        same_zero
        and _axis(actual, arrays) == _axis(expected, arrays)
        and _block_size(actual) == _block_size(expected)
    )


def parameter_identity(model, expected_nodes=None):
    arrays = {t.name: numpy_helper.to_array(t) for t in model.graph.initializer}

    def identity(value):
        return dict(
            dtype=str(value.dtype),
            shape=list(value.shape),
            sha256=hashlib.sha256(value.tobytes()).hexdigest(),
        )

    rows = []
    qdq = [
        node
        for node in model.graph.node
        if node.op_type in ("QuantizeLinear", "DequantizeLinear")
    ]
    if expected_nodes is not None:
        expected_nodes = set(expected_nodes)
        expected = {node.name: node for node in qdq if node.name in expected_nodes}
        if set(expected) != expected_nodes:
            raise ValueError("ORT removed required QDQ nodes")
        by_input = {}
        for node in expected.values():
            if node.op_type == "DequantizeLinear":
                by_input.setdefault(node.input[0], []).append(node)
        inputs = {v.name for v in model.graph.input}
        immutable = {n: v for n, v in arrays.items() if n not in inputs}
        for node in qdq:
            if node.name not in expected and not any(
                equivalent_dq(node, original, immutable)
                for original in by_input.get(node.input[0], ())
            ):
                raise ValueError("Unexpected runtime QDQ node: " + node.name)
    for node in model.graph.node:
        if node.op_type not in ("QuantizeLinear", "DequantizeLinear"):
            continue
        if expected_nodes is not None and node.name not in expected_nodes:
            continue
        rows.append(
            dict(
                node=node.name,
                op=node.op_type,
                axis=_axis(node, arrays),
                scale=identity(arrays[node.input[1]]),
                zero=identity(arrays[node.input[2]]),
                codes=identity(arrays[node.input[0]])
                if node.input[0] in arrays
                else None,
            )
        )
        if _block_size(node):
            rows[-1]["block_size"] = _block_size(node)
    return object_hash(sorted(rows, key=lambda row: (row["node"], row["op"])))


def _block_size(node):
    return next((a.i for a in node.attribute if a.name == "block_size"), 0)


def _axis(node, arrays):
    # Axis is ignored for scalar scales; ORT materializes the default axis=1.
    return (
        None
        if arrays[node.input[1]].ndim == 0
        else next((a.i for a in node.attribute if a.name == "axis"), 1)
    )


def verify_parameters(source, audit, *, runtime=False):
    from .bindings import resolve_runtime_copies

    model = load_model(source)
    copies = resolve_runtime_copies(model) if runtime else {}
    return _verify_parameters(model, audit, runtime=runtime, copy_sources=copies)


def _verify_parameters(model, audit, *, runtime, copy_sources):
    if audit.get("parameter_identity") != parameter_identity(
        model, audit.get("parameter_nodes") if runtime else None
    ):
        raise ValueError("QDQ parameter identity changed")
    details = audit.get("scale_audit")
    if details is None:
        raise ValueError("Missing scale audit; regenerate the quantization audit")
    arrays = {t.name: numpy_helper.to_array(t) for t in model.graph.initializer}
    nodes = {node.name: node for node in model.graph.node}

    def parameters(name):
        node = nodes[name]
        return arrays[node.input[1]], arrays[node.input[2]]

    for row in details["activations"]:
        scale, zero = parameters(row["dq_node"])
        qscale, qzero = parameters(row["q_node"])
        if nodes[row["dq_node"]].input[0] != nodes[row["q_node"]].output[0]:
            raise ValueError("Activation Q/DQ connection changed")
        if not np.array_equal(scale, qscale) or not np.array_equal(zero, qzero):
            raise ValueError("Activation Q/DQ parameters differ")
        if (
            scale.shape != ()
            or zero.dtype != np.int8
            or float(scale) != row["final_scale"]
            or int(zero) != row["zero_point"]
        ):
            raise ValueError("Activation scale record differs from graph")
        if row["policy"] != "float" and not is_pot(scale):
            raise ValueError("Activation scale is not exactly PoT")
    from .bindings import BindingVerifier, verify_bindings

    check = BindingVerifier(model, runtime, copy_sources)
    group_plan = audit.get("quantizer_groups")
    if (
        audit.get("scheme", {}).get("quantizer_sharing") == "groups"
        and group_plan is None
    ):
        raise ValueError("Missing shared quantizer plan")
    # Legacy aliases use tensor names; shared groups use unique boundary IDs.
    # A valid user tensor name can equal a private edge ID.
    if group_plan is None:
        recorded = {row["tensor"]: row for row in details["activations"]}
        aliases = audit.get("raw_aliases", {})
        for tensor, row in recorded.items():
            if nodes[row["q_node"]].input[0] != aliases.get(tensor, tensor):
                raise ValueError(
                    "Activation quantizer input binding changed: " + tensor
                )
            if tensor in aliases and not check.receives(tensor, nodes[row["dq_node"]]):
                raise ValueError("Activation graph output binding changed: " + tensor)
            source = recorded.get(row.get("encoding_source", tensor))
            if source is None or (source["final_scale"], source["zero_point"]) != (
                row["final_scale"],
                row["zero_point"],
            ):
                raise ValueError("Shared activation encoding differs from its source")
    if group_plan is not None:
        if audit.get("quantizer_plan_identity") != object_hash(group_plan):
            raise ValueError("Shared quantizer plan was modified")
        group_ranges = audit.get("group_ranges")
        if not isinstance(group_ranges, dict) or audit.get(
            "range_identity"
        ) != object_hash([group_ranges, group_plan]):
            raise ValueError("Shared quantizer range evidence changed")
        rows = {row.get("boundary_id"): row for row in details["activations"]}
        expected = {b["id"] for b in group_plan["boundaries"]}
        if set(rows) != expected:
            raise ValueError("Shared quantizer boundary coverage changed")
        for group in group_plan["groups"]:
            refs = set()
            values = set()
            for member in group["members"]:
                row = rows[member]
                if row.get("quantizer_group") != group["id"]:
                    raise ValueError("Shared quantizer group assignment changed")
                selected = group_ranges.get(group["id"], {})
                if row["selected_range"] != [
                    selected.get("lowest"),
                    selected.get("highest"),
                ]:
                    raise ValueError(
                        "Shared quantizer selected range differs from audit"
                    )
                for key in ("q_node", "dq_node"):
                    refs.add(tuple(nodes[row[key]].input[1:3]))
                values.add((row["final_scale"], row["zero_point"]))
            if len(values) != 1 or (not runtime and len(refs) != 1):
                raise ValueError(
                    "Shared quantizer must reference one scale and zero-point initializer"
                )
        _verify_group_bindings(model, group_plan, rows, nodes, audit, check)
    verify_bindings(model, audit, check)
    training = audit.get("adaround")
    if audit.get("scheme", {}).get("adaround") is not None and not isinstance(
        training, dict
    ):
        raise ValueError("Missing AdaRound final weight evidence")
    fitted = {}
    if training is not None:
        fitted = {layer["node"]: layer for layer in training["layers"]}
        if (
            training["final_parameter_identity"] != audit["parameter_identity"]
            or len(fitted) != len(training["layers"])
            or fitted.keys() != {row["consumer"] for row in details["weights"]}
        ):
            raise ValueError("AdaRound final weight evidence differs from the graph")
    for row in details["weights"]:
        scale, zero = parameters(row["dq_node"])
        expected = np.asarray(row["final_scale"], np.float32)
        node = nodes[row["dq_node"]]
        axis = _axis(node, arrays)
        if (
            not np.array_equal(scale, expected)
            or axis != row["axis"]
            or np.any(zero)
            or zero.dtype != np.int8
        ):
            raise ValueError("Weight scale/axis record differs from graph")
        if training is not None:
            layer = fitted[row["consumer"]]
            recorded = audit["graph_bindings"]["constants"].get(layer["encoded_weight"])
            if (
                recorded is None
                or (not runtime and layer["encoded_weight"] != node.input[0])
                or recorded.get("sha256") != layer["final_code_sha256"]
                or not check.matches_literal(node.input[0], recorded)
            ):
                raise ValueError(
                    "AdaRound final weight binding changed: "
                    + layer["encoded_weight"]
                    + ". Regenerate the AdaRound result with this implementation."
                )
        codes = arrays[node.input[0]]
        if codes.dtype != np.int8 or (
            axis is not None and codes.shape[axis] != scale.size
        ):
            raise ValueError("Weight code or channel shape mismatch")
        if row["policy"] != "float" and not is_pot(scale):
            raise ValueError("Weight scale is not exactly PoT")
    for row in details["biases"]:
        scale, zero = parameters(row["dq_node"])
        act, _ = parameters(row["activation_dq_node"])
        weight, _ = parameters(row["weight_dq_node"])
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            expected = np.asarray(act * weight, np.float32)
        normal_scale(scale)
        if (
            not np.array_equal(scale, expected)
            or np.any(zero)
            or zero.dtype != np.int32
        ):
            raise ValueError(
                "Bias scale must equal final activation scale times weight scale"
            )
        if arrays[nodes[row["dq_node"]].input[0]].dtype != np.int32:
            raise ValueError("Bias codes must be INT32")
        if row["pot_required"] and not is_pot(scale):
            raise ValueError("Bias scale is not exactly PoT")
    return dict(
        passed=True,
        parameter_identity=audit["parameter_identity"],
        bias_adjusted_channels=details["bias_adjusted_channels"],
    )


def _verify_group_bindings(model, plan, rows, nodes, audit, check):
    """Follow each consumer back to its planned Q output, including ORT DQ clones."""
    if "nodes" not in plan or "graph_outputs" not in plan:
        raise ValueError(
            "Missing shared quantizer node identities; regenerate the audit"
        )
    if [v.name for v in model.graph.output] != plan["graph_outputs"]:
        raise ValueError("Shared quantizer output binding changed")
    aliases = audit.get("raw_aliases", {})
    consumers = [
        check.consumer(
            n["domain"], n["op_type"], [aliases.get(v, v) for v in n["outputs"]]
        )
        for n in plan["nodes"]
    ]
    receives = check.receives

    inputs = {v.name for v in model.graph.input}
    for boundary in plan["boundaries"]:
        row = rows[boundary["id"]]
        q, dq = nodes[row["q_node"]], nodes[row["dq_node"]]
        tensor = boundary["tensor"]
        # Input-as-output passthroughs retain the public input, not an added DQ.
        if boundary["graph_output"] and tensor not in inputs:
            if not receives(tensor, dq):
                raise ValueError("Shared quantizer output binding changed")
        if "input_boundary" in boundary:
            source_dq = nodes[rows[boundary["input_boundary"]]["dq_node"]]
            source_matches = receives(q.input[0], source_dq)
        else:
            source_matches = q.input[0] == aliases.get(tensor, tensor)
        if not source_matches or any(
            consumers[i] is None
            or p >= len(consumers[i].input)
            or not receives(consumers[i].input[p], dq)
            for i, p in boundary["edges"]
        ):
            raise ValueError("Shared quantizer consumer binding changed")
