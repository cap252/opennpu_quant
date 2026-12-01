"""Fix a dynamically traced network to its recipe input and fold its shape computations.

The network input gets the fixed dimensions and its constants are folded. Values that leave
a Shape-derived subgraph become the constants they take at that size. Network outputs
that folding made constant integers and that the postprocess graph reads become
initializers of that graph, and the postprocess graph is folded for the fixed sizes too.
Weights are unchanged. On a seeded input every network and postprocess output must equal
the traced graphs' outputs bit for bit, and no Shape-derived node may remain in the
network. check_fixtures() repeats that comparison on further inputs.
"""

import copy

import numpy as np
import onnx
from onnx import helper, numpy_helper, shape_inference

SEED = 20261124
PASSES = 5


def run(model, feeds):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.log_severity_level = 3
    session = ort.InferenceSession(
        model.SerializeToString(), options, providers=["CPUExecutionProvider"]
    )
    names = [o.name for o in session.get_outputs()]
    return dict(
        zip(
            names,
            session.run(None, {i.name: feeds[i.name] for i in session.get_inputs()}),
        )
    )


def fix_inputs(model, shapes):
    """Set input dims and forget inferred shapes, keeping pass-through outputs typed."""
    model = copy.deepcopy(model)
    for value in model.graph.input:
        if value.name in shapes:
            dims = value.type.tensor_type.shape.dim
            if len(dims) != len(shapes[value.name]):
                raise ValueError("Fixed shape rank differs: " + value.name)
            for dim, size in zip(dims, shapes[value.name]):
                if dim.HasField("dim_value") and dim.dim_value != size:
                    raise ValueError(
                        "Fixed shape conflicts with the graph: " + value.name
                    )
                dim.Clear()
                dim.dim_value = int(size)
    del model.graph.value_info[:]
    inputs = {v.name: v for v in model.graph.input}
    for value in model.graph.output:
        if value.name in inputs:
            value.type.CopyFrom(inputs[value.name].type)
            continue
        for dim in value.type.tensor_type.shape.dim:
            if not dim.HasField("dim_value"):
                dim.Clear()
    return model


def fold_constants(model):
    """Constant folding only. Inputs, output names and dtypes must not change."""
    import onnxsim

    names = {v.name for v in model.graph.input}
    if any(t.name in names for t in model.graph.initializer):
        raise ValueError("Graph inputs with initializer defaults cannot be folded")
    inputs = [(v.name, v.type.SerializeToString()) for v in model.graph.input]
    outputs = [(v.name, v.type.tensor_type.elem_type) for v in model.graph.output]
    for _ in range(PASSES):
        before = model.SerializeToString()
        model, checked = onnxsim.simplify(
            model, check_n=0, perform_optimization=False, mutable_initializer=False
        )
        if not checked:
            raise ValueError("onnxsim validation failed")
        if inputs != [(v.name, v.type.SerializeToString()) for v in model.graph.input]:
            raise ValueError("Folding changed the graph inputs")
        if outputs != [
            (v.name, v.type.tensor_type.elem_type) for v in model.graph.output
        ]:
            raise ValueError("Folding changed the graph output names or dtypes")
        if model.SerializeToString() == before:
            break
    return model


def shape_subgraph(model):
    """(Shape-derived values, nodes computing them)."""
    graph = model.graph
    consts = {t.name for t in graph.initializer} | {
        o for n in graph.node if n.op_type == "Constant" for o in n.output
    }
    derived, nodes = set(), []
    for node in graph.node:
        live = [x for x in node.input if x and x not in consts]
        if node.op_type in ("Shape", "Size") or (
            live and all(x in derived for x in live)
        ):
            derived.update(node.output)
            nodes.append(node)
    return derived, nodes


def fold_shape_exits(model, feeds):
    """Replace each value leaving the Shape-derived subgraph by its value at this size."""
    derived, nodes = shape_subgraph(model)
    if not nodes:
        return model
    ids = {id(n) for n in nodes}
    outputs = {o.name for o in model.graph.output}
    exits = sorted(
        {
            x
            for n in model.graph.node
            if id(n) not in ids
            for x in n.input
            if x in derived
        }
        | (derived & outputs)
    )
    types = {
        v.name: v.type.tensor_type.elem_type
        for v in shape_inference.infer_shapes(model, data_prop=True).graph.value_info
    }
    probe = copy.deepcopy(model)
    probe.graph.output.extend(
        helper.make_tensor_value_info(x, types[x], None)
        for x in exits
        if x not in outputs
    )
    values = run(probe, feeds)
    folded = copy.deepcopy(model)
    keep = [n for n in folded.graph.node if not set(n.output) & derived]
    del folded.graph.node[:]
    folded.graph.node.extend(keep)
    folded.graph.initializer.extend(
        numpy_helper.from_array(values[x], x) for x in exits
    )
    return prune(folded, [o.name for o in folded.graph.output])


def prune(model, keep):
    """Keep only the listed outputs and the nodes and initializers they need."""
    model = copy.deepcopy(model)
    outputs = [o for o in model.graph.output if o.name in keep]
    del model.graph.output[:]
    model.graph.output.extend(outputs)
    needed, nodes = {o.name for o in outputs}, []
    for node in reversed(model.graph.node):
        if any(o in needed for o in node.output):
            nodes.append(node)
            needed.update(x for x in node.input if x)
    del model.graph.node[:]
    model.graph.node.extend(reversed(nodes))
    inits = [t for t in model.graph.initializer if t.name in needed]
    del model.graph.initializer[:]
    model.graph.initializer.extend(inits)
    return model


def same(a, b, names):
    for name in names:
        if (
            a[name].dtype != b[name].dtype
            or a[name].shape != b[name].shape
            or not np.array_equal(a[name], b[name])
        ):
            raise ValueError("Folding changed output " + name)


def floats(model):
    return {
        t.name: t.SerializeToString()
        for t in model.graph.initializer
        if t.data_type == onnx.TensorProto.FLOAT
    }


def fold(network, postprocess, shape):
    """(network, postprocess or None, record) for one fixed input shape."""
    name = network.graph.input[0].name
    if (
        len(network.graph.input) != 1
        or network.graph.input[0].type.tensor_type.elem_type != onnx.TensorProto.FLOAT
    ):
        raise ValueError("Expected one float32 network input")
    fixed = fix_inputs(network, {name: shape})  # rejects a conflicting fixed size first
    feeds = {name: np.random.default_rng(SEED).uniform(0, 1, shape).astype(np.float32)}
    reference = run(network, feeds)
    static = fold_shape_exits(fold_constants(fixed), feeds)
    record = dict(input=list(shape))
    post = None
    if postprocess is not None:
        values = run(static, feeds)
        reads = {i.name for i in postprocess.graph.input}
        # Only outputs that folding turned into constants move. An integer output that
        # still depends on the input, such as an ArgMax, stays a network output.
        fixed = {t.name for t in static.graph.initializer} | {
            o for n in static.graph.node if n.op_type == "Constant" for o in n.output
        }
        constants = {
            o: values[o]
            for o in values
            if o in reads and o in fixed and np.issubdtype(values[o].dtype, np.integer)
        }
        if constants:
            static = prune(
                static, [o.name for o in static.graph.output if o.name not in constants]
            )
            post = copy.deepcopy(postprocess)
            kept = [i for i in post.graph.input if i.name not in constants]
            del post.graph.input[:]
            post.graph.input.extend(kept)
            post.graph.initializer.extend(
                numpy_helper.from_array(v, n) for n, v in constants.items()
            )
        else:
            post = copy.deepcopy(postprocess)
        heads = run(static, feeds)
        post = fold_constants(
            fix_inputs(post, {i.name: heads[i.name].shape for i in post.graph.input})
        )
        same(
            run(postprocess, reference),
            run(post, heads),
            [o.name for o in postprocess.graph.output],
        )
        record["shapes_to_postprocess"] = {n: v.tolist() for n, v in constants.items()}
    # A last pass re-infers the intermediate shapes after pruning.
    static = fold_constants(static)
    same(reference, run(static, feeds), [o.name for o in static.graph.output])
    if shape_subgraph(static)[1]:
        raise ValueError("Shape-derived nodes remain in the network")
    if floats(network) != floats(static):
        raise ValueError("Folding changed float weights")
    for model in (static, post):
        if model is not None:
            onnx.checker.check_model(model, full_check=True)
    record.update(
        nodes_before=len(network.graph.node),
        nodes_after=len(static.graph.node),
        outputs_identical=True,
        seed=SEED,
    )
    return static, post, record


def check_fixtures(traced, folded, feeds):
    """Each fixture gives bit-identical network and host outputs before and after folding."""
    (network, postprocess), (static, post) = traced, folded
    shape = [d.dim_value for d in static.graph.input[0].type.tensor_type.shape.dim]
    for feed in feeds:
        if list(feed[static.graph.input[0].name].shape) != shape:
            raise ValueError("Export fixtures must have the fixed input shape")
        heads, static_heads = run(network, feed), run(static, feed)
        same(heads, static_heads, [o.name for o in static.graph.output])
        if postprocess is not None:
            same(
                run(postprocess, heads),
                run(post, static_heads),
                [o.name for o in postprocess.graph.output],
            )
    return len(feeds)
