"""Plan shared quantizers before collection; one observer and encoding per group.

The plan contains consumer-specific boundaries, not just tensor aliases. Only
standard ONNX Q/DQ nodes and shared parameter initializers are exported.
"""

import copy
from collections import defaultdict

import numpy as np
from onnx import helper, numpy_helper

from opennpu_quant.graph.model import constant_initializers


VERSION = 5
# Backward propagation must not cross interpolation, averaging or padding.
UPSTREAM = {
    "Reshape",
    "Transpose",
    "Flatten",
    "Squeeze",
    "Unsqueeze",
    "Slice",
    "Split",
    "Identity",
    "Gather",
    "GatherElements",
    "Expand",
    "DepthToSpace",
    "SpaceToDepth",
    "MaxPool",
    "GlobalMaxPool",
    "Concat",
    "Relu",
    "Clip",
}


def merge_constraints(left, right):
    """Merge partial fixed range endpoints, rejecting incompatible endpoints.

    These constrain the selected real range. Signed symmetric quantization still
    expands it about zero; PoT rounding may expand or contract the encoding grid.
    """
    result = {}
    for key, value in [*left.items(), *right.items()]:
        if key not in ("minimum", "maximum") or not np.isfinite(value):
            raise ValueError("Invalid quantizer range constraint")
        if key in result and result[key] != value:
            raise ValueError("Conflicting quantizer range constraint: " + key)
        result[key] = value
    low, high = result.get("minimum"), result.get("maximum")
    if low is not None and high is not None and low >= high:
        raise ValueError("Empty quantizer constrained range")
    if (low is not None and low > 0) or (high is not None and high < 0):
        raise ValueError("Quantizer constrained range must contain zero")
    return result


def _activation_constraint(node, arrays):
    if node.op_type == "Relu":
        return {"minimum": 0.0}
    if node.op_type != "Clip":
        return None
    result = {}
    for position, key in ((1, "minimum"), (2, "maximum")):
        if len(node.input) <= position or not node.input[position]:
            continue
        value = arrays.get(node.input[position])
        if value is None or value.size != 1:
            return None
        dtype = value.dtype
        value = float(value.reshape(-1)[0])
        if np.issubdtype(dtype, np.floating):
            limits = np.finfo(dtype)
            if (key == "minimum" and value <= limits.min) or (
                key == "maximum" and value >= limits.max
            ):
                continue  # ONNX default Clip endpoints represent an absent bound.
        if np.isnan(value):
            return None
        if np.isfinite(value):
            result[key] = value
        elif (key == "minimum" and value > 0) or (key == "maximum" and value < 0):
            return None
    try:
        return merge_constraints({}, result)
    except ValueError:
        return None


def build_group_plan(model, layout, scheme):
    """Return a deterministic, JSON-serializable boundary/group/observer plan."""
    from .engine import SAME_ENCODING, _keeps_values

    if scheme.get("placement") != "npu" or scheme.get("fuse_activations", False):
        raise ValueError(
            "Shared quantizers require explicit npu Q/DQ placement (placement=npu, fuse_activations=False)"
        )
    nodes = model.graph.node
    arrays = {v.name: numpy_helper.to_array(v) for v in constant_initializers(model)}
    sparse = {v.values.name for v in model.graph.sparse_initializer}
    for node in nodes:
        if node.op_type == "Constant":
            for attribute in node.attribute:
                if attribute.name == "value":
                    arrays[node.output[0]] = numpy_helper.to_array(attribute.t)
                elif attribute.name == "sparse_value":
                    sparse.add(node.output[0])
    producers = {name: (i, n) for i, n in enumerate(nodes) for name in n.output}
    uses = defaultdict(list)
    for index, node in enumerate(nodes):
        for position, name in enumerate(node.input):
            if name:
                uses[name].append((index, position))
    boundaries = {}
    tensor_binding = {}
    for name in layout["tensors"]:
        key = "tensor:" + name
        tensor_binding[name] = key
        boundaries[key] = dict(
            id=key,
            tensor=name,
            private=False,
            edges=[],
            graph_output=name in layout["outputs"],
        )
    parents = {key: key for key in boundaries}
    constraints = {key: {} for key in boundaries}
    observers = {key: [b["tensor"]] for key, b in boundaries.items()}
    anchors = {key: -1 for key in boundaries}
    decisions = []

    def root(key):
        while parents[key] != key:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    def join(source, target, *, observation=None, constraint=None):
        source, target = root(source), root(target)
        merged = merge_constraints(constraints[target], constraints[source])
        if constraint is not None:
            merged = merge_constraints(merged, constraint)
        parents[source] = target
        constraints[target] = merged
        if observation is not None:
            observers[target] = list(observation)
        anchors[target] = max(anchors[source], anchors[target])

    # Create branch-private ReLU/Clip input boundaries before any range is seen.
    # The post-activation observation defines both sides; other fanout keeps its
    # original boundary. LeakyRelu is deliberately absent.
    activation_outputs = set()
    edge_binding = {}
    for index, node in enumerate(nodes):
        if node.op_type not in ("Relu", "Clip"):
            continue
        if (index, 0) not in layout["edges"] or not node.output:
            continue
        output = tensor_binding.get(node.output[0])
        if output is None:
            decisions.append(
                dict(
                    node=index, action="skip_activation", reason="output_outside_scope"
                )
            )
            continue
        limits = _activation_constraint(node, arrays)
        if limits is None:
            decisions.append(
                dict(
                    node=index,
                    action="skip_activation",
                    reason="unsupported_or_dynamic_clip_bounds",
                )
            )
            continue
        original = boundaries[tensor_binding[node.input[0]]]
        key = f"edge:{index}:0"
        boundaries[key] = dict(
            id=key,
            tensor=node.input[0],
            private=True,
            edges=[[index, 0]],
            graph_output=False,
        )
        parent = producers.get(node.input[0])
        movement_boundary = (
            parent is not None
            and parent[1].op_type in SAME_ENCODING
            and (parent[0], 0) in layout["edges"]
            and _keeps_values(parent[1], arrays)
        )
        if movement_boundary or node.input[0] in activation_outputs:
            # Preserve an established movement/activation output quantizer;
            # a subsequent activation must not bypass it with a raw branch.
            boundaries[key]["input_boundary"] = original["id"]
        parents[key] = key
        constraints[key] = limits
        observers[key] = [node.output[0]]
        anchors[key] = -1
        join(key, output, observation=[node.output[0]])
        activation_outputs.add(node.output[0])
        edge_binding[index, 0] = key
        decisions.append(
            dict(
                node=index,
                action="share_activation",
                boundary=key,
                output=node.output[0],
                constraints=limits,
            )
        )

    # Assign each consumer exactly once, after private activation edges are known.
    for edge, name in sorted(layout["edges"].items()):
        if edge not in edge_binding:
            key = tensor_binding[name]
            edge_binding[edge] = key
            boundaries[key]["edges"].append(list(edge))

    # Dead default boundaries must not leave extra Q/DQ nodes on a private path.
    required = {
        b["input_boundary"] for b in boundaries.values() if "input_boundary" in b
    }
    for key in list(boundaries):
        binding = boundaries[key]
        if not binding["edges"] and not binding["graph_output"] and key not in required:
            del boundaries[key]
            tensor_binding.pop(binding["tensor"], None)

    # Preserve the established forward sharing for movement/pool operations.
    # Only the input observer is used, avoiding repeated observations of reshapes.
    for index, node in enumerate(nodes):
        source = edge_binding.get((index, 0))
        if (
            node.op_type not in SAME_ENCODING
            or source is None
            or not _keeps_values(node, arrays)
        ):
            continue
        for name in node.output:
            target = tensor_binding.get(name)
            if target is not None:
                join(target, source)

    # Index the surviving members once. Only successful Concat joins change it.
    group_members = defaultdict(list)
    for key, binding in boundaries.items():
        group_members[root(key)].append(binding)

    def safe_upstream(key, concat):
        """Inspect every group member, including Split siblings and raw readers."""
        key = root(key)
        ends = set()
        for binding in group_members[key]:
            if binding["graph_output"]:
                return False, "graph_output", binding["tensor"]
            edges = binding["edges"] if binding["private"] else uses[binding["tensor"]]
            for edge in edges:
                index, position = edge
                other = edge_binding.get((index, position))
                if other is None or root(other) != key:
                    return False, "raw_or_other_quantizer_consumer", [index, position]
                node = nodes[index]
                outputs = [tensor_binding.get(n) for n in node.output if n]
                internal = bool(outputs) and all(
                    k is not None and root(k) == key for k in outputs
                )
                if internal:
                    if node.op_type not in UPSTREAM:
                        return False, "non_upstream_operator", index
                else:
                    ends.add(index)
        if ends != {concat}:
            return False, "other_end_consumer", sorted(ends)
        return True, "exclusive_path", None

    # Concat outputs have the same values (and multiplicity) as their inputs.
    # Set their observations even if branch or range guards prevent every join.
    # A private activation still has its own post-activation observer until a
    # compatible join proves that the Concat can use that quantizer.
    concat_merges = []
    skipped = {}
    for index, node in enumerate(nodes):
        if node.op_type != "Concat" or len(node.output) != 1:
            continue
        name = node.output[0]
        target = tensor_binding.get(name)
        readers = [edge_binding.get(edge) for edge in uses[name]]
        sites = [n for n in node.input if n]
        if target is not None:
            key = root(target)
            if any(n in sparse for n in sites):
                # Fetching a sparse literal as an ORT graph output can deprive
                # Concat of its dense input. The dense result has exactly the
                # same multiset, including implicit zeros and repeated inputs.
                sites = [name]
                decisions.append(
                    dict(
                        node=index,
                        action="observe_concat_output",
                        reason="sparse_operand",
                    )
                )
            observers[key] = sites
            anchors[key] = index
        elif len(readers) == 1 and name not in layout["outputs"]:
            target = readers[0]

        # Changing the incoming grids changes even the raw Concat result. Every
        # reader must pass through this boundary, including parameter inputs
        # such as PRelu slopes that are absent from the planned feature edges.
        bypass = any(
            reader is None
            or (reader != target and boundaries[reader].get("input_boundary") != target)
            for reader in readers
        )
        inputs = [edge_binding.get((index, p)) for p, n in enumerate(node.input) if n]
        if bypass or target is None or not inputs or None in inputs:
            skipped[index, "*"] = dict(
                node=index,
                action="skip_concat",
                reason="other_output_consumer" if bypass else "unquantized_boundary",
            )
            continue
        concat_merges.append((index, target, inputs, sites))
        # Establish constraints before processing chains in reverse order.
        limits = [constraints[root(k)] for k in inputs]
        if all(c == limits[0] for c in limits):
            try:
                constraints[root(target)] = merge_constraints(
                    constraints[root(target)], limits[0]
                )
            except ValueError:
                decisions.append(
                    dict(
                        node=index,
                        action="skip_constraint",
                        reason="range_constraint_conflict",
                    )
                )

    # A monotonic fixed point includes upstream Concat chains without a depth cap.
    # A merge always reduces the number of groups, so the loop must terminate.
    while True:
        changed = False
        for index, boundary, inputs, sites in reversed(concat_merges):
            target = root(boundary)
            limits = [constraints[root(k)] for k in inputs]
            # Match AIMET's conservative fixed-range conflict behavior: common
            # constraints propagate, otherwise constrained branches stay separate.
            common = limits[0] if all(c == limits[0] for c in limits) else {}
            try:
                destination = merge_constraints(constraints[target], common)
            except ValueError:
                skipped[(index, "*")] = dict(
                    node=index, action="skip_concat", reason="range_constraint_conflict"
                )
                continue
            for source in dict.fromkeys(root(k) for k in inputs):
                if source == root(target):
                    continue
                if constraints[source] != common or (
                    destination and constraints[source] != destination
                ):
                    skipped[(index, source)] = dict(
                        node=index,
                        action="skip_concat_input",
                        group_member=source,
                        reason="range_constraint_conflict",
                    )
                    continue
                safe, reason, detail = safe_upstream(source, index)
                if not safe:
                    skipped[(index, source)] = dict(
                        node=index,
                        action="skip_concat_input",
                        group_member=source,
                        reason=reason,
                        detail=detail,
                    )
                    continue
                moved = group_members.pop(source)
                before = sorted(b["id"] for b in moved)
                group_members[target].extend(moved)
                join(source, target, constraint=destination)
                # One shared observer pools Concat inputs, never also its output.
                # Preserve a later Concat's observation frontier after chain merges.
                if anchors[target] <= index:
                    observers[target] = sites
                    anchors[target] = index
                changed = True
                skipped.pop((index, source), None)
                decisions.append(
                    dict(
                        node=index, action="merge_concat", members=before, target=target
                    )
                )
        if not changed:
            break

    roots = sorted(group_members)
    ids = {key: f"g{index:05d}" for index, key in enumerate(roots)}
    groups = []
    for key in roots:
        bindings = group_members[key]
        # Sorting groups/bindings is deterministic; observer order preserves
        # Concat multiplicity (Concat(x,x) contains two copies, by definition).
        groups.append(
            dict(
                id=ids[key],
                members=sorted(b["id"] for b in bindings),
                observers=observers[key],
                constraints=constraints[key],
                dtype="int8",
                bitwidth=8,
                symmetric=bool(scheme["activation_symmetric"]),
                scale_policy=scheme.get("activation_scale_policy", "float"),
            )
        )
    for key, binding in boundaries.items():
        binding["group"] = ids[root(key)]
        binding["consumers"] = [
            dict(node=i, input=p, planned=(i, p) in layout["edges"])
            for i, p in (
                binding["edges"] if binding["private"] else uses[binding["tensor"]]
            )
        ]
    return dict(
        version=VERSION,
        # ORT can reorder/rename nodes and clone DQ. Original output names
        # identify consumer nodes independently of their serialized position.
        nodes=[
            dict(op_type=n.op_type, domain=n.domain, outputs=list(n.output))
            for n in nodes
        ],
        graph_outputs=[v.name for v in model.graph.output],
        scope=scheme["scope"],
        observer_policy="concat_inputs_once_or_dense_result_for_sparse; movement_input; activation_output",
        groups=groups,
        boundaries=sorted(boundaries.values(), key=lambda b: (b["private"], b["id"])),
        decisions=decisions + list(skipped.values()),
    )


def constrained_ranges(ranges, group_plan):
    """Clamp each selected range into its group's activation bounds.

    A bound limits the values but says nothing about where they lie, so a wide Clip
    such as +/-65504 must not widen the calibrated range.
    """
    result = copy.deepcopy(ranges)
    for group in group_plan["groups"]:
        row = result[group["id"]]
        constraints = group["constraints"]
        if "minimum" in constraints:
            row["lowest"] = max(row["lowest"], constraints["minimum"])
        if "maximum" in constraints:
            row["highest"] = min(row["highest"], constraints["maximum"])
        if row["lowest"] > row["highest"]:
            raise ValueError("Selected range conflicts with quantizer constraints")
    return result


def insert_group_qdq(model, plan, ranges, scheme, new_initializers, scale_audit):
    """Encode each group once; every member references the SAME initializers."""
    from .engine import QDQ_PREFIX, _add_initializer, activation_params
    from .scales import activation_parameters

    grouped = plan["quantizer_groups"]
    nodes = model.graph.node
    producers = {name: i for i, node in enumerate(nodes) for name in node.output}
    parameters = {}
    for group in grouped["groups"]:
        key = group["id"]
        scale, zero = activation_params(ranges[key], scheme["activation_symmetric"])
        scale, zero, record = activation_parameters(
            ranges[key],
            scale,
            zero,
            scheme["activation_symmetric"],
            scale_audit["activation_scale_policy"],
        )
        prefix = QDQ_PREFIX + key
        sn = _add_initializer(new_initializers, prefix + "_scale", scale)
        zn = _add_initializer(new_initializers, prefix + "_zero", zero)
        parameters[key] = (scale, zero, sn, zn, record)
    aliases, after, inputs, qparams = {}, defaultdict(list), [], {}
    for number, binding in enumerate(grouped["boundaries"]):
        name = binding["tensor"]
        if binding["graph_output"] and name in producers:
            raw = f"{QDQ_PREFIX}a{number}_original"
            aliases[name] = raw
            node = nodes[producers[name]]
            node.output[list(node.output).index(name)] = raw
    dq_outputs = {}
    for number, binding in enumerate(grouped["boundaries"]):
        name, key = binding["tensor"], binding["group"]
        scale, zero, sn, zn, record = parameters[key]
        prefix = f"{QDQ_PREFIX}a{number}"
        dq_output = (
            name if binding["graph_output"] and name in producers else prefix + "_dq"
        )
        source = (
            dq_outputs[binding["input_boundary"]]
            if "input_boundary" in binding
            else aliases.get(name, name)
        )
        q = helper.make_node(
            "QuantizeLinear",
            [source, sn, zn],
            [prefix + "_q"],
            name=prefix + "_QuantizeLinear",
        )
        dq = helper.make_node(
            "DequantizeLinear",
            [prefix + "_q", sn, zn],
            [dq_output],
            name=prefix + "_DequantizeLinear",
        )
        dq_outputs[binding["id"]] = dq_output
        for index, position in binding["edges"]:
            nodes[index].input[position] = dq_output
        if name in producers:
            after[producers[name]].extend([q, dq])
        else:
            inputs.extend([q, dq])
        if not binding["private"]:
            qparams[name] = (scale, zero)
        scale_audit["activations"].append(
            dict(
                record,
                tensor=binding["id"] if binding["private"] else name,
                source_tensor=name,
                boundary_id=binding["id"],
                quantizer_group=key,
                q_node=q.name,
                dq_node=dq.name,
            )
        )
    for index, node in enumerate(nodes):
        for position, name in enumerate(node.input):
            if name in aliases and (index, position) not in plan["edges"]:
                node.input[position] = aliases[name]
    return qparams, aliases, after, inputs
