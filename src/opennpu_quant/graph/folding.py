"""Fold BatchNormalization and per-channel constant affine operators into Conv.

Integer NPU kernels apply these operators as part of a convolution. A following
BatchNormalization or channel scale changes the weights and bias, a following channel
offset changes the bias, and a channel offset added before a convolution without
padding moves into its bias. Kept as separate operators, they give the QDQ graph an
extra quantization point at the convolution output that the hardware does not have.

``fold_into_conv`` applies these rules until none matches. ``unfolded`` lists what
is left: every BatchNormalization and any operator the rules could still fold. A
reshape or identity that keeps the shape may sit between a convolution and the
operator it absorbs; such no-op nodes are removed with the folded operator.
"""

import copy
from collections import defaultdict

import numpy as np
import onnx
from onnx import helper, numpy_helper

from .partition import dependencies


def _standard(node):
    return node.domain in ("", "ai.onnx") and not node.overload


class _Graph:
    """Lookup tables for one state of the graph; rebuilt after every change."""

    def __init__(self, model):
        self.model = model
        graph = model.graph
        inferred = onnx.shape_inference.infer_shapes(model)
        self.shapes = {}
        for value in [
            *inferred.graph.input,
            *inferred.graph.value_info,
            *inferred.graph.output,
        ]:
            dims = value.type.tensor_type.shape.dim
            if value.type.tensor_type.HasField("shape"):
                self.shapes[value.name] = tuple(
                    d.dim_value if d.HasField("dim_value") else None for d in dims
                )
        self.producer = {o: n for n in graph.node for o in n.output if o}
        self.uses = defaultdict(int)
        for node in graph.node:
            for name in dependencies(node):
                self.uses[name] += sum(1 for x in node.input if x == name) or 1
        self.outputs = {v.name for v in graph.output}
        # An initializer that is also a graph input is a default the caller can
        # replace at run time, so it is not a constant.
        overridable = {v.name for v in graph.input}
        self.initializers = {
            t.name: t for t in graph.initializer if t.name not in overridable
        }
        self.constant_nodes = {
            n.output[0]: n
            for n in graph.node
            if _standard(n)
            and n.op_type == "Constant"
            and len(n.attribute) == 1
            and n.attribute[0].name == "value"
        }

    def constant(self, name):
        if name in self.initializers:
            return numpy_helper.to_array(self.initializers[name])
        if name in self.constant_nodes:
            return numpy_helper.to_array(self.constant_nodes[name].attribute[0].t)
        return None

    def single_use(self, name):
        return self.uses.get(name, 0) == 1 and name not in self.outputs

    def noop(self, node):
        if node.op_type == "Identity":
            return True
        if node.op_type != "Reshape" or self.constant(node.input[1]) is None:
            return False
        before = self.shapes.get(node.input[0])
        return (
            before is not None
            and all(d is not None for d in before)
            and before == self.shapes.get(node.output[0])
        )

    def conv_before(self, name):
        """(conv, no-op nodes) when `name` is a single-use Conv output, maybe via no-ops."""
        chain = []
        while self.single_use(name):
            node = self.producer.get(name)
            if node is None or not _standard(node):
                return None
            if node.op_type == "Conv":
                return node, chain
            if not self.noop(node):
                return None
            chain.append(node)
            name = node.input[0]
        return None

    def conv_parameters(self, conv):
        weight = self.constant(conv.input[1]) if len(conv.input) > 1 else None
        if weight is None or weight.dtype != np.float32 or weight.ndim < 3:
            return None
        if len(conv.input) > 2 and conv.input[2]:
            bias = self.constant(conv.input[2])
            if (
                bias is None
                or bias.dtype != np.float32
                or bias.shape != weight.shape[:1]
            ):
                return None
        else:
            bias = np.zeros(weight.shape[:1], np.float32)
        return weight, bias


def _attributes(node):
    return {a.name: helper.get_attribute_value(a) for a in node.attribute}


def _channel_vector(value, channels, rank):
    """A scalar or [1, C, 1, ...] constant as a length-C vector, else None."""
    if value is None or value.dtype != np.float32:
        return None
    # Even a single element can add leading dimensions through broadcasting.
    if value.ndim > rank:
        return None
    if value.size == 1:
        return np.full(channels, value.reshape(-1)[0], np.float32)
    shape = (1,) * (rank - value.ndim) + value.shape
    if shape[0] != 1 or shape[1] != channels or any(d != 1 for d in shape[2:]):
        return None
    return value.reshape(channels)


def _zero_padding(conv):
    attributes = _attributes(conv)
    auto_pad = attributes.get("auto_pad", b"NOTSET")
    auto_pad = auto_pad.decode() if isinstance(auto_pad, bytes) else auto_pad
    return auto_pad in ("NOTSET", "VALID") and not any(attributes.get("pads", []))


def _match_batch_norm(g, node):
    if node.op_type != "BatchNormalization" or len(node.output) != 1:
        return None
    if _attributes(node).get("training_mode", 0):
        return None
    found = g.conv_before(node.input[0])
    if found is None:
        return None
    conv, chain = found
    parameters = g.conv_parameters(conv)
    values = [g.constant(name) for name in node.input[1:5]]
    if parameters is None or any(v is None or v.ndim != 1 for v in values):
        return None
    weight, bias = parameters
    if any(v.shape != weight.shape[:1] for v in values):
        return None
    scale, offset, mean, variance = (v.astype(np.float64) for v in values)
    epsilon = _attributes(node).get("epsilon", 1e-5)
    factor = scale / np.sqrt(variance + epsilon)
    return dict(
        kind="batch_normalization",
        conv=conv,
        removed=[node, *chain],
        output=node.output[0],
        weight=weight.astype(np.float64)
        * factor.reshape((-1,) + (1,) * (weight.ndim - 1)),
        bias=(bias.astype(np.float64) - mean) * factor + offset,
    )


def _match_after_conv(g, node):
    if node.op_type not in ("Mul", "Add", "Sub") or len(node.input) != 2:
        return None
    constants = [g.constant(name) for name in node.input]
    if (constants[0] is None) == (constants[1] is None):
        return None
    position = 0 if constants[0] is None else 1
    if node.op_type == "Sub" and position != 0:
        return None
    found = g.conv_before(node.input[position])
    if found is None:
        return None
    conv, chain = found
    parameters = g.conv_parameters(conv)
    if parameters is None:
        return None
    weight, bias = parameters
    vector = _channel_vector(constants[1 - position], weight.shape[0], weight.ndim)
    if vector is None:
        return None
    vector = vector.astype(np.float64)
    weight, bias = weight.astype(np.float64), bias.astype(np.float64)
    if node.op_type == "Mul":
        weight = weight * vector.reshape((-1,) + (1,) * (weight.ndim - 1))
        bias = bias * vector
        kind = "output_scale"
    else:
        bias = bias + vector if node.op_type == "Add" else bias - vector
        kind = "output_offset"
    return dict(
        kind=kind,
        conv=conv,
        removed=[node, *chain],
        output=node.output[0],
        weight=weight,
        bias=bias,
    )


def _match_before_conv(g, node):
    if (
        node.op_type != "Add"
        or len(node.input) != 2
        or not g.single_use(node.output[0])
    ):
        return None
    constants = [g.constant(name) for name in node.input]
    if (constants[0] is None) == (constants[1] is None):
        return None
    position = 0 if constants[0] is None else 1
    users = [n for n in g.model.graph.node if node.output[0] in n.input]
    if len(users) != 1 or not _standard(users[0]) or users[0].op_type != "Conv":
        return None
    conv = users[0]
    if list(conv.input).index(node.output[0]) != 0 or not _zero_padding(conv):
        return None
    if _attributes(conv).get("group", 1) != 1:
        return None
    parameters = g.conv_parameters(conv)
    if parameters is None:
        return None
    weight, bias = parameters
    # Removing Add must not remove a broadcast that supplies the Conv's rank or
    # channel dimension. Spatial dimensions may remain dynamic.
    shape = g.shapes.get(node.input[position])
    if shape is None or len(shape) != weight.ndim or shape[1] != weight.shape[1]:
        return None
    vector = _channel_vector(constants[1 - position], weight.shape[1], weight.ndim)
    if vector is None:
        return None
    weight64 = weight.astype(np.float64)
    shift = weight64.reshape(weight.shape[0], weight.shape[1], -1).sum(axis=2) @ vector
    return dict(
        kind="input_offset",
        conv=conv,
        removed=[node],
        input=node.input[position],
        weight=weight64,
        bias=bias.astype(np.float64) + shift,
    )


RULES = (_match_batch_norm, _match_after_conv, _match_before_conv)


def _matches(model):
    g = _Graph(model)
    for node in filter(_standard, model.graph.node):
        for rule in RULES:
            match = rule(g, node)
            if match is not None:
                yield g, match


def _tensor_names(graph):
    """An outer initializer is visible in each nested ONNX graph's SSA scope."""
    names = {
        t.name
        for t in (*graph.input, *graph.output, *graph.value_info, *graph.initializer)
    }
    names.update(t.values.name for t in graph.sparse_initializer)
    for node in graph.node:
        names.update(node.input)
        names.update(node.output)
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.GRAPH:
                names.update(_tensor_names(attr.g))
            elif attr.type == onnx.AttributeProto.GRAPHS:
                for subgraph in attr.graphs:
                    names.update(_tensor_names(subgraph))
    return names


def _unique(names, base):
    name, index = base, 1
    while name in names:
        index += 1
        name = f"{base}_{index}"
    return name


def _apply(model, match):
    graph = model.graph
    conv = match["conv"]
    replaced = {x for x in conv.input[1:3] if x}
    for node in match["removed"]:
        replaced |= {x for x in node.input if x}
    base = conv.name or conv.output[0]
    names = _tensor_names(graph)
    weight_name = _unique(names, base + "_folded_weight")
    graph.initializer.append(
        numpy_helper.from_array(match["weight"].astype(np.float32), weight_name)
    )
    bias_name = _unique(names, base + "_folded_bias")
    graph.initializer.append(
        numpy_helper.from_array(match["bias"].astype(np.float32), bias_name)
    )
    inputs = list(conv.input) + [""] * (3 - len(conv.input))
    inputs[1], inputs[2] = weight_name, bias_name
    if "input" in match:
        inputs[0] = match["input"]
    del conv.input[:]
    conv.input.extend(inputs)
    if "output" in match:
        conv.output[0] = match["output"]
    removed = {id(n) for n in match["removed"]}
    nodes = [n for n in graph.node if id(n) not in removed]
    del graph.node[:]
    graph.node.extend(nodes)
    _prune(model, replaced)
    return dict(
        kind=match["kind"],
        conv=conv.name,
        removed=[n.name or n.op_type for n in match["removed"]],
    )


def _prune(model, candidates):
    """Drop replaced constants nothing reads any more, and stale value_info."""
    graph = model.graph
    used = {v.name for v in graph.output}
    for node in graph.node:
        used |= dependencies(node)
    unused = candidates - used
    kept = [t for t in graph.initializer if t.name not in unused]
    del graph.initializer[:]
    graph.initializer.extend(kept)
    nodes = [
        n
        for n in graph.node
        if not (
            _standard(n)
            and n.op_type == "Constant"
            and n.output
            and n.output[0] in unused
        )
    ]
    del graph.node[:]
    graph.node.extend(nodes)
    present = (
        {o for n in graph.node for o in n.output}
        | {v.name for v in graph.input}
        | {t.name for t in graph.initializer}
    )
    info = [v for v in graph.value_info if v.name in present]
    del graph.value_info[:]
    graph.value_info.extend(info)


def fold_into_conv(model):
    """Return a folded copy of `model` and one record per folded operator."""
    model = copy.deepcopy(model)
    records = []
    while True:
        match = next(_matches(model), None)
        if match is None:
            return model, records
        records.append(_apply(model, match[1]))


def unfolded(model):
    """Every BatchNormalization, plus constant affine operators the rules can fold.

    Each row is dict(node, op_type, kind, foldable). A BatchNormalization the rules
    cannot fold, for example one after an Add or after a Conv output that another
    operator also reads, is listed with foldable False.
    """
    g = _Graph(model)
    rows = []
    for node in filter(_standard, model.graph.node):
        match = next((m for rule in RULES if (m := rule(g, node)) is not None), None)
        if match is not None:
            rows.append(
                dict(
                    node=node.name,
                    op_type=node.op_type,
                    kind=match["kind"],
                    foldable=True,
                )
            )
        elif node.op_type == "BatchNormalization":
            rows.append(
                dict(
                    node=node.name,
                    op_type=node.op_type,
                    kind="batch_normalization",
                    foldable=False,
                )
            )
    return rows


def describe(rows):
    return "; ".join(
        f"{row['op_type']} {row['node'] or '(unnamed)'}"
        + ("" if row["foldable"] else " (cannot be folded)")
        for row in rows
    )
