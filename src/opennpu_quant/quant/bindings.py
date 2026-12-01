"""Check data provenance across ordinary nodes and standard ORT function expansion."""

from functools import lru_cache
import hashlib
import numpy as np
from onnx import SparseTensorProto, TensorProto, defs, helper, numpy_helper

from opennpu_quant._io import object_hash


def _array_identity(value):
    return dict(
        dtype=str(value.dtype),
        shape=list(value.shape),
        sha256=hashlib.sha256(
            numpy_helper.from_array(value).SerializeToString(deterministic=True)
            if value.dtype.hasobject
            else value.tobytes()
        ).hexdigest(),
    )


def _literal_identity(value):
    if not isinstance(value, SparseTensorProto):
        return _array_identity(value)
    # ORT can serialize coordinate indices as linear offsets. Compare the
    # logical positions, shape and values without allocating the dense tensor.
    # ORT also narrows the index dtype to fit the largest offset.
    indices = numpy_helper.to_array(value.indices).astype(np.int64, copy=False)
    if indices.ndim == 2:
        indices = np.ravel_multi_index(indices.T, value.dims)
    return dict(
        shape=list(value.dims),
        indices=_array_identity(indices),
        values=_array_identity(numpy_helper.to_array(value.values)),
    )


def _constant_value(node):
    if node.domain or node.op_type != "Constant":
        return None
    for attr in node.attribute:
        if attr.name == "sparse_value":
            return attr.sparse_tensor
        if attr.name == "value":
            return numpy_helper.to_array(attr.t)
        dtype = {
            "value_float": np.float32,
            "value_floats": np.float32,
            "value_int": np.int64,
            "value_ints": np.int64,
            "value_string": object,
            "value_strings": object,
        }.get(attr.name)
        if dtype is not None:
            return np.asarray(helper.get_attribute_value(attr), dtype=dtype)
    return None


def _immutable_literals(model):
    inputs = {v.name for v in model.graph.input}
    values = {
        t.name: numpy_helper.to_array(t)
        for t in model.graph.initializer
        if t.name not in inputs
    }
    values.update(
        (t.values.name, t)
        for t in model.graph.sparse_initializer
        if t.values.name not in inputs
    )
    for node in model.graph.node:
        value = _constant_value(node)
        if value is not None:
            values[node.output[0]] = value
    return values


def input_contract(model):
    """Record the ordered caller-facing types and any overridable defaults."""
    graph = model.graph
    public = {v.name for v in graph.input}
    defaults = {
        t.name: _array_identity(numpy_helper.to_array(t))
        for t in graph.initializer
        if t.name in public
    }
    defaults.update(
        (t.values.name, _literal_identity(t))
        for t in graph.sparse_initializer
        if t.values.name in public
    )
    rows = []
    for value in graph.input:
        kind = value.type.WhichOneof("value")
        if kind not in ("tensor_type", "sparse_tensor_type"):
            raise ValueError("Unsupported public input contract: " + value.name)
        tensor = getattr(value.type, kind)
        dims = None
        if tensor.HasField("shape"):
            dims = [
                getattr(d, d.WhichOneof("value")) if d.WhichOneof("value") else None
                for d in tensor.shape.dim
            ]
        rows.append(
            dict(
                name=value.name,
                kind=kind,
                dtype=tensor.elem_type,
                shape=dims,
                default=defaults.get(value.name),
            )
        )
    return rows


def _attribute_value(value):
    if isinstance(value, list):
        return [_attribute_value(v) for v in value]
    if isinstance(value, TensorProto):
        return _array_identity(numpy_helper.to_array(value))
    if isinstance(value, SparseTensorProto):
        return _literal_identity(value)
    if isinstance(value, bytes):
        return {"bytes": value.hex()}
    if isinstance(value, float) and not np.isfinite(value):
        return {"float": value.hex()}
    if hasattr(value, "SerializeToString"):
        return {"protobuf": value.SerializeToString(deterministic=True).hex()}
    return value


@lru_cache(maxsize=256)
def _schema_defaults(domain, op, opset):
    try:
        schema = defs.get_schema(op, opset, domain)
    except defs.SchemaError:
        return {}
    return {
        name: _attribute_value(helper.get_attribute_value(a.default_value))
        for name, a in schema.attributes.items()
        if a.default_value.type
    }


def _attributes(node, opsets):
    """Compare effective values across ORT serialization of schema defaults."""
    defaults = _schema_defaults(node.domain, node.op_type, opsets[node.domain])
    values = {
        a.name: _attribute_value(helper.get_attribute_value(a)) for a in node.attribute
    }
    if not node.domain and node.op_type == "Transpose" and "perm" in values:
        perm = values["perm"]
        if perm == list(reversed(range(len(perm)))):
            del values["perm"]  # ONNX default for a valid permutation of this rank.
    return {k: v for k, v in values.items() if k not in defaults or v != defaults[k]}


def capture_bindings(model):
    literals = _immutable_literals(model)
    # Consumers of ordinary operators are checked by value, so ORT may
    # remove or rename a Constant when it proves the literal is redundant.
    # Public results and Q/DQ inputs also need an independent name check.
    pinned = {v.name for v in model.graph.output}
    pinned.update(
        name
        for node in model.graph.node
        if node.op_type in ("QuantizeLinear", "DequantizeLinear")
        for name in node.input
    )
    opsets = {entry.domain: entry.version for entry in model.opset_import}
    rows, dq = [], {}
    for node in model.graph.node:
        if node.op_type == "DequantizeLinear":
            dq[node.output[0]] = node.name
        if node.op_type in ("QuantizeLinear", "DequantizeLinear"):
            continue
        rows.append(
            dict(
                domain=node.domain,
                op_type=node.op_type,
                inputs=list(node.input),
                outputs=list(node.output),
            )
        )
        if not node.domain and node.op_type == "Constant":
            rows[-1]["pinned"] = node.output[0] in pinned
        else:
            rows[-1]["attributes"] = _attributes(node, opsets)
    return dict(
        version=3,
        inputs=input_contract(model),
        opsets={
            domain: opsets[domain] for domain in {n.domain for n in model.graph.node}
        },
        nodes=rows,
        dq_outputs=dq,
        constants={n: _literal_identity(v) for n, v in literals.items()},
        outputs=[v.name for v in model.graph.output],
    )


def record_bindings(model, audit):
    """Bind the audit and its digest to the same finalized ONNX graph."""
    evidence = capture_bindings(model)
    audit.update(graph_bindings=evidence, graph_binding_identity=object_hash(evidence))


def resolve_runtime_copies(model):
    """Resolve ORT host/device transfers on an owned runtime graph before checking data edges."""
    types = {"MemcpyFromHost", "MemcpyToHost"}
    local = {(fn.domain, fn.name, fn.overload) for fn in model.functions}
    copies = {}
    for node in model.graph.node:
        if node.domain or node.op_type not in types:
            continue
        if (
            node.overload
            or ("", node.op_type, "") in local
            or node.attribute
            or len(node.input) != 1
            or len(node.output) != 1
            or not node.input[0]
            or not node.output[0]
        ):
            raise ValueError("Unsupported runtime memory-copy binding: " + node.name)
        copies[node.output[0]] = node.input[0]
    if not copies:
        return {}
    for output in copies:
        path = set()
        value = output
        while value in copies:
            if value in path:
                raise ValueError("Cyclic runtime memory-copy binding: " + value)
            path.add(value)
            value = copies[value]
        for name in path:
            copies[name] = value
    for node in model.graph.node:
        for i, value in enumerate(node.input):
            if value in copies:
                node.input[i] = copies[value]
    return copies


class BindingVerifier:
    def __init__(self, model, runtime, copy_sources=None):
        self.runtime = runtime
        self.copy_sources = copy_sources or {}
        self.literals = _immutable_literals(model)
        self.literal_hashes = {}
        self.producers = {v: n for n in model.graph.node for v in n.output if v}
        self.nodes = {n.name: n for n in model.graph.node}
        self.ordinary = {
            (n.domain, n.op_type, tuple(n.output)): n for n in model.graph.node
        }

    def matches_literal(self, name, identity):
        name = self.copy_sources.get(name, name)
        if name not in self.literals:
            return False
        if name not in self.literal_hashes:
            self.literal_hashes[name] = _literal_identity(self.literals[name])
        return self.literal_hashes[name] == identity

    def receives(self, value, expected):
        if not self.runtime:
            return value == expected.output[0]
        from .parameters import equivalent_dq

        actual = self.producers.get(self.copy_sources.get(value, value))
        return actual is not None and equivalent_dq(actual, expected, self.literals)

    def _same_value(self, a, b):
        expected = self.producers.get(b)
        return a == b or (expected is not None and self.receives(a, expected))

    def consumer(self, domain, op_type, outputs):
        node = self.ordinary.get((domain, op_type, tuple(outputs)))
        if (
            node is not None
            or not self.runtime
            or domain
            or op_type not in ("HardSwish", "Mish")
            or len(outputs) != 1
        ):
            return node
        # ONNX HardSwish-14 / Mish-18 function bodies. Match structure, attributes
        # and every repeated X edge; recognizing only the terminal Mul is unsafe.
        mul = self.producers.get(outputs[0])
        if (
            mul is None
            or mul.domain
            or mul.op_type != "Mul"
            or mul.attribute
            or len(mul.input) != 2
        ):
            return None
        source = mul.input[0]
        inner = self.producers.get(mul.input[1])
        if inner is None or inner.domain:
            return None
        if op_type == "HardSwish":
            attrs = {a.name: helper.get_attribute_value(a) for a in inner.attribute}
            if (
                inner.op_type != "HardSigmoid"
                or len(inner.input) != 1
                or set(attrs) - {"alpha", "beta"}
                or attrs.get("alpha", 0.2) != float(np.float32(1 / 6))
                or attrs.get("beta", 0.5) != 0.5
            ):
                return None
        else:
            if inner.op_type != "Tanh" or inner.attribute or len(inner.input) != 1:
                return None
            inner = self.producers.get(inner.input[0])
            if (
                inner is None
                or inner.domain
                or inner.op_type != "Softplus"
                or inner.attribute
                or len(inner.input) != 1
            ):
                return None
        if not self._same_value(inner.input[0], source):
            return None
        return helper.make_node(op_type, [source], outputs, domain=domain)


def verify_bindings(model, audit, check):
    evidence = audit.get("graph_bindings")
    if evidence is None:
        raise ValueError(
            "Missing graph binding evidence; regenerate the quantization audit"
        )
    if audit.get("graph_binding_identity") != object_hash(evidence):
        raise ValueError("Graph binding evidence changed")
    version = evidence.get("version")
    if version not in (1, 2, 3):
        raise ValueError("Regenerate graph binding evidence for this audit version")
    if version == 1 and (
        model.graph.sparse_initializer
        or any(
            n["op_type"] == "Constant"
            and not n["domain"]
            and n["outputs"][0] not in evidence["constants"]
            for n in evidence["nodes"]
        )
    ):
        raise ValueError("Regenerate graph binding evidence for sparse constants")
    if [v.name for v in model.graph.output] != evidence["outputs"]:
        raise ValueError("Graph output binding changed")
    opsets = {entry.domain: entry.version for entry in model.opset_import}
    if version == 3:
        if input_contract(model) != evidence["inputs"]:
            raise ValueError("Public input contract changed")
        if any(opsets.get(d) != v for d, v in evidence["opsets"].items()):
            raise ValueError("Operator binding opset changed")
    runtime = check.runtime
    legacy_reads = set(evidence["outputs"])
    if version == 1 and runtime:
        # v1 records ordinary readers and activation sources. Generated weight,
        # bias and encoding names occupy the reserved __matrix_ namespace.
        # A missing ordinary Constant outside all of these can be proven dead
        # even when verify_parameters is given only the executed graph.
        legacy_reads.update(v for row in evidence["nodes"] for v in row["inputs"])
        aliases = audit.get("raw_aliases", {})
        legacy_reads.update(
            aliases.get(r["tensor"], r["tensor"])
            for r in audit["scale_audit"]["activations"]
        )
        legacy_reads.update(
            v
            for n in model.graph.node
            if n.op_type in ("QuantizeLinear", "DequantizeLinear")
            for v in n.input
        )
    for name in evidence["outputs"]:
        if name in evidence["constants"] and not check.matches_literal(
            name, evidence["constants"][name]
        ):
            raise ValueError("Graph output binding changed: " + name)
    for row in evidence["nodes"]:
        node = check.consumer(row["domain"], row["op_type"], row["outputs"])
        if not row["domain"] and row["op_type"] == "Constant":
            name = row["outputs"][0]
            if version == 1:
                pinned = name in legacy_reads or name.startswith("__matrix_")
            else:
                pinned = row["pinned"]
            if runtime and node is None and not pinned:
                # A live ordinary consumer below still has to read the same
                # immutable literal. A genuinely dead Constant has no consumer.
                continue
            if name in evidence["constants"] and not check.matches_literal(
                name, evidence["constants"][name]
            ):
                raise ValueError("Graph consumer binding changed: Constant")
            if runtime and node is None and name in evidence["constants"]:
                continue  # A named, equal immutable initializer supplies the value.
        if node is None or len(node.input) != len(row["inputs"]):
            raise ValueError("Graph consumer binding changed: " + row["op_type"])
        if version == 3 and (row["domain"] or row["op_type"] != "Constant"):
            if _attributes(node, opsets) != row["attributes"]:
                raise ValueError("Operator attributes changed: " + row["op_type"])
        for value, expected in zip(node.input, row["inputs"]):
            if expected in evidence["dq_outputs"]:
                dq = check.nodes[evidence["dq_outputs"][expected]]
                valid = check.receives(value, dq)
            elif expected in evidence["constants"]:
                # ORT may deduplicate immutable constants, never overridable inputs.
                valid = (value == expected or runtime) and check.matches_literal(
                    value, evidence["constants"][expected]
                )
            else:
                valid = value == expected
            if not valid:
                raise ValueError("Graph consumer binding changed: " + row["op_type"])
