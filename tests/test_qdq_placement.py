"""Explicit activation boundaries, optional fusion, shared encodings and legacy placement."""

import copy
import importlib.util
import json
import unittest
from collections import defaultdict
from dataclasses import replace

import numpy as np
from onnx import helper as h, numpy_helper as nh

from opennpu_quant import (
    AdaroundConfig,
    OrtConfig,
    QuantizationConfig,
    Scheme,
    apply_adaround,
    calibrate,
    quantize,
)
from opennpu_quant.configuration import _scheme_key
from opennpu_quant.quant.adaround import frozen_identity
from opennpu_quant.ort.session import create_session
from opennpu_quant.quant.parameters import parameter_identity, verify_parameters
from opennpu_quant.results import normalize_scheme, raw_scheme, scheme_label

RNG = np.random.default_rng(11)


def weight(out_channels, in_channels, kernel=3):
    return (
        RNG.standard_normal((out_channels, in_channels, kernel, kernel)) * 0.3
    ).astype(np.float32)


def network():
    """Conv+Relu -> MaxPool, two branches with Clip and LeakyRelu, Concat, shared Conv."""
    nodes = [
        h.make_node("Conv", ["images", "w1", "b1"], ["c1"], name="conv1", pads=[1] * 4),
        h.make_node("Relu", ["c1"], ["r1"], name="relu1"),
        h.make_node(
            "MaxPool", ["r1"], ["p1"], name="pool", kernel_shape=[2, 2], strides=[2, 2]
        ),
        h.make_node("Conv", ["p1", "w2", "b2"], ["c2"], name="conv2", pads=[1] * 4),
        h.make_node("Clip", ["c2", "low", "high"], ["r2"], name="relu6"),
        h.make_node("Conv", ["p1", "w3", "b3"], ["c3"], name="conv3", pads=[1] * 4),
        h.make_node("LeakyRelu", ["c3"], ["r3"], name="leaky", alpha=0.1),
        h.make_node("Concat", ["r2", "r3"], ["cat"], name="concat", axis=1),
        # conv4's output feeds Relu and the final Add, so it keeps its own Q/DQ.
        h.make_node("Conv", ["cat", "w4", "b4"], ["c4"], name="conv4"),
        h.make_node("Relu", ["c4"], ["r4"], name="relu4"),
        h.make_node("Add", ["r4", "c4"], ["y"], name="merge"),
    ]
    inits = [
        nh.from_array(weight(4, 3), "w1"),
        nh.from_array(RNG.standard_normal(4).astype(np.float32) * 0.1, "b1"),
        nh.from_array(weight(4, 4), "w2"),
        nh.from_array(RNG.standard_normal(4).astype(np.float32) * 0.1, "b2"),
        nh.from_array(weight(4, 4), "w3"),
        nh.from_array(RNG.standard_normal(4).astype(np.float32) * 0.1, "b3"),
        nh.from_array(weight(4, 8, 1), "w4"),
        nh.from_array(RNG.standard_normal(4).astype(np.float32) * 0.1, "b4"),
        nh.from_array(np.asarray(0.0, np.float32), "low"),
        nh.from_array(np.asarray(6.0, np.float32), "high"),
    ]
    graph = h.make_graph(
        nodes,
        "placement",
        [h.make_tensor_value_info("images", 1, [1, 3, 8, 8])],
        [h.make_tensor_value_info("y", 1, [1, 4, 4, 4])],
        inits,
    )
    return h.make_model(graph, ir_version=8, opset_imports=[h.make_opsetid("", 17)])


def rules_network():
    """One graph for each placement rule; returned with its graph outputs."""

    def conv(source, output, name, scale, inputs=3):
        w = nh.from_array(weight(4, inputs) * np.float32(scale), name + "_w")
        node = h.make_node("Conv", [source, w.name], [output], name=name, pads=[1] * 4)
        return node, w

    nodes, inits = [], []
    for source, output, name, scale, inputs in (
        ("images", "c1", "conv1", 0.2, 3),
        ("images", "c2", "conv2", 0.2, 3),
        ("images", "c3", "conv3", 3.0, 3),
        ("images", "c4", "conv4", 0.2, 3),
        ("images", "c7", "conv7", 1.0, 3),
    ):
        node, w = conv(source, output, name, scale, inputs)
        nodes.append(node)
        inits.append(w)
    nodes += [
        h.make_node("Relu", ["c1"], ["r1"], name="relu1"),
        h.make_node("Relu", ["c2"], ["r2"], name="relu2"),
        h.make_node("MaxPool", ["r2"], ["p2"], name="pool2", kernel_shape=[1, 1]),
        h.make_node("Relu", ["c3"], ["r3"], name="relu3"),
        h.make_node("Relu", ["c4"], ["r4"], name="relu4"),
        # r1 has a second reader, p2 inherits r2's encoding, r3 only feeds the
        # Concat and r4 is also a graph output.
        h.make_node("Concat", ["r1", "p2", "r3", "r4"], ["cat"], name="concat", axis=1),
        # Two pools over r7: all Concat inputs already share r7's encoding.
        h.make_node("Relu", ["c7"], ["r7"], name="relu7"),
        h.make_node(
            "MaxPool", ["r7"], ["m1"], name="pool7a", kernel_shape=[3, 3], pads=[1] * 4
        ),
        h.make_node(
            "MaxPool", ["m1"], ["m2"], name="pool7b", kernel_shape=[3, 3], pads=[1] * 4
        ),
        h.make_node("Concat", ["r7", "m1", "m2"], ["sppf"], name="sppf", axis=1),
    ]
    for source, output, name, scale, inputs in (
        ("r1", "c5", "conv5", 1.0, 4),
        ("cat", "c6", "conv6", 0.3, 16),
    ):
        node, w = conv(source, output, name, scale, inputs)
        nodes.append(node)
        inits.append(w)
    nodes += [
        # A Relu after an Add is fused as after a Conv.
        h.make_node("Add", ["c5", "c6"], ["s"], name="residual"),
        h.make_node("Relu", ["s"], ["rs"], name="relu_add"),
    ]
    node, w = conv("rs", "c8", "conv8", 1.0, 4)
    nodes.append(node)
    inits.append(w)
    nodes += [
        # Bounds computed from data: the Clip is not fused.
        h.make_node("ReduceMin", ["images"], ["low"], name="low", keepdims=0),
        h.make_node("ReduceMax", ["images"], ["high"], name="high", keepdims=0),
        h.make_node("Clip", ["c8", "low", "high"], ["k8"], name="data_clip"),
    ]
    node, w = conv("k8", "c9", "conv9", 1.0, 4)
    nodes.append(node)
    inits.append(w)
    nodes += [
        # c9 is a graph output, so the Relu reads it through Q/DQ.
        h.make_node("Relu", ["c9"], ["r9"], name="relu9"),
        h.make_node("Pad", ["r9", "pads"], ["pz"], name="zero_pad"),
        h.make_node("Pad", ["r9", "pads", "minus_five"], ["pn"], name="value_pad"),
        h.make_node("Slice", ["r9", "starts", "ends", "axes"], ["sl"], name="slice"),
    ]
    inits += [
        nh.from_array(np.asarray([0, 0, 1, 1, 0, 0, 1, 1], np.int64), "pads"),
        nh.from_array(np.asarray(-5.0, np.float32), "minus_five"),
        nh.from_array(np.asarray([0], np.int64), "starts"),
        nh.from_array(np.asarray([2], np.int64), "ends"),
        nh.from_array(np.asarray([1], np.int64), "axes"),
    ]
    outputs = {
        "r4": [1, 4, 8, 8],
        "sppf": [1, 12, 8, 8],
        "c9": [1, 4, 8, 8],
        "pz": [1, 4, 10, 10],
        "pn": [1, 4, 10, 10],
        "sl": [1, 2, 8, 8],
    }
    graph = h.make_graph(
        nodes,
        "rules",
        [h.make_tensor_value_info("images", 1, [1, 3, 8, 8])],
        [h.make_tensor_value_info(n, 1, s) for n, s in outputs.items()],
        inits,
    )
    return h.make_model(graph, ir_version=8, opset_imports=[h.make_opsetid("", 17)])


def reads_dequantized(model, name):
    """True when the node called `name` reads its first input from a DequantizeLinear."""
    producer = {o: n for n in model.graph.node for o in n.output}
    node = next(n for n in model.graph.node if n.name == name)
    source = producer.get(node.input[0])
    return source is not None and source.op_type == "DequantizeLinear"


def feeds():
    for i in range(6):
        yield {
            "images": np.random.default_rng(i)
            .standard_normal((1, 3, 8, 8))
            .astype(np.float32)
        }


def encodings(model):
    """{FP32 tensor: (scale, zero point)} of every activation Q/DQ pair."""
    arrays = {t.name: nh.to_array(t) for t in model.graph.initializer}
    outputs = {v.name for v in model.graph.output}
    result = {}
    for node in model.graph.node:
        if node.op_type == "QuantizeLinear":
            name = node.input[0]
            if name.endswith("_original"):
                name = next(
                    n.output[0]
                    for n in model.graph.node
                    if n.op_type == "DequantizeLinear" and n.input[0] == node.output[0]
                )
            result[name] = (
                float(arrays[node.input[1]]),
                int(arrays[node.input[2]]),
            )
    assert outputs <= set(result) | outputs
    return result


def readers(model):
    table = defaultdict(list)
    for node in model.graph.node:
        for name in node.input:
            table[name].append(node)
    return table


class PlacementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = network()
        cls.stats = calibrate(cls.model, feeds, ort=OrtConfig.cpu())

    def quantized(self, **settings):
        settings.setdefault(
            "fuse_activations", settings.get("placement", "npu") == "npu"
        )
        return quantize(self.model, self.stats, Scheme(**settings), ort=OrtConfig.cpu())

    def test_default_is_npu_and_stored_policies_read_as_independent(self):
        self.assertEqual("npu", Scheme().placement)
        self.assertEqual("npu", QuantizationConfig().placement)
        self.assertEqual("npu", Scheme().config().scheme()["placement"])
        legacy = {k: v for k, v in Scheme().to_dict().items() if k != "placement"}
        self.assertEqual("independent", Scheme.from_dict(legacy).placement)
        stored = QuantizationConfig().to_dict()
        del stored["placement"]
        self.assertEqual("independent", QuantizationConfig.from_dict(stored).placement)
        self.assertNotIn(
            "placement", QuantizationConfig(placement="independent").scheme()
        )
        with self.assertRaisesRegex(ValueError, "placement"):
            Scheme(placement="fused")

    def test_default_preserves_conv_activation_boundaries_and_scale_sharing(self):
        self.assertFalse(Scheme().fuse_activations)
        self.assertFalse(QuantizationConfig().fuse_activations)
        for settings in (
            {},
            dict(activation_scale="pot_ceil", weight_scale="pot_ceil"),
            dict(
                activation_symmetric=True,
                weight_granularity="per_tensor",
                activation_scale="pot_ceil",
                weight_scale="pot_ceil",
            ),
        ):
            with self.subTest(**settings):
                result = quantize(
                    self.model, self.stats, Scheme(**settings), ort=OrtConfig.cpu()
                )
                code = encodings(result.model)
                for tensor, activation, output in (
                    ("c1", "relu1", "r1"),
                    ("c2", "relu6", "r2"),
                    ("c3", "leaky", "r3"),
                ):
                    self.assertIn(tensor, code)
                    self.assertTrue(reads_dequantized(result.model, activation))
                    self.assertIn(output, code)
                self.assertEqual([], result.audit["placement"]["fused_activations"])
                self.assertEqual(code["r1"], code["p1"])
                self.assertEqual(code["cat"], code["r2"])
                self.assertEqual(code["cat"], code["r3"])
                self.assertFalse(result.audit["scheme"]["fuse_activations"])
                verify_parameters(result.model, result.audit)

    def test_stored_fusion_policy_and_new_policy_have_distinct_identities(self):
        old = Scheme().to_dict()
        del old["fuse_activations"]
        restored = Scheme.from_dict(old)
        self.assertTrue(restored.fuse_activations)
        full = QuantizationConfig().to_dict()
        del full["fuse_activations"]
        self.assertTrue(QuantizationConfig.from_dict(full).fuse_activations)
        self.assertNotEqual(restored.config().scheme(), Scheme().config().scheme())
        self.assertNotEqual(restored.name, Scheme().name)
        self.assertNotIn("fuse_activations", restored.config().scheme())
        self.assertFalse(Scheme.from_dict({}).fuse_activations)
        for invalid in (0, 1, "false", None):
            with (
                self.subTest(invalid=invalid),
                self.assertRaisesRegex(ValueError, "fuse_activations"),
            ):
                Scheme(fuse_activations=invalid)
        with self.assertRaisesRegex(ValueError, "fuse_activations"):
            Scheme(placement="independent", fuse_activations=True)
        npu = normalize_scheme(Scheme().to_dict())
        legacy = normalize_scheme(old)
        self.assertNotEqual(scheme_label(npu), scheme_label(legacy))
        self.assertFalse(npu["fuse_activations"])
        self.assertTrue(legacy["fuse_activations"])
        self.assertEqual(_scheme_key(old), _scheme_key(Scheme().to_dict()))

    def test_npu_placement_fuses_activations_and_shares_encodings(self):
        for settings in (
            {},
            dict(activation_scale="pot_ceil", weight_scale="pot_ceil"),
            dict(
                activation_symmetric=True,
                weight_granularity="per_tensor",
                activation_scale="pot_ceil",
                weight_scale="pot_ceil",
            ),
        ):
            with self.subTest(**settings):
                result = self.quantized(**settings)
                model = result.model
                verify_parameters(model, result.audit)
                read = readers(model)
                code = encodings(model)
                # Relu, Clip and LeakyRelu read the FP32 Conv outputs directly.
                for conv, activation in (
                    ("c1", "relu1"),
                    ("c2", "relu6"),
                    ("c3", "leaky"),
                ):
                    self.assertNotIn(conv, code)
                    self.assertEqual([activation], [n.name for n in read[conv]])
                # conv4's output has two readers, so it keeps its own Q/DQ.
                self.assertIn("c4", code)
                # MaxPool keeps its input encoding.
                self.assertEqual(code["r1"], code["p1"])
                # Both Concat inputs are written in the Concat encoding.
                self.assertEqual(code["cat"], code["r2"])
                self.assertEqual(code["cat"], code["r3"])
                placement = result.audit["placement"]
                self.assertEqual(
                    ["relu1", "relu6", "leaky"],
                    [row["activation"] for row in placement["fused_activations"]],
                )
                self.assertEqual(
                    {"p1": "r1", "r2": "cat", "r3": "cat"},
                    placement["shared_encodings"],
                )

    def test_concat_rounds_private_inputs_once_and_preserves_other_readers(self):
        calibration = {
            "a": np.asarray([[-16.0, -0.5, 0.5, 15.875]], np.float32),
            "b": np.asarray([[-128.0, -1.0, 1.0, 127.0]], np.float32),
        }
        feed = {
            "a": np.asarray([[0.501, -0.501, 0.499, -0.499]], np.float32),
            "b": np.asarray([[0.0, 1.0, -1.0, 2.0]], np.float32),
        }
        for shared in (False, True):
            with self.subTest(shared=shared):
                nodes = [h.make_node("Concat", ["a", "b"], ["cat"], axis=1)]
                outputs = [h.make_tensor_value_info("cat", 1, [1, 8])]
                if shared:
                    nodes.append(h.make_node("Identity", ["a"], ["side"]))
                    outputs.append(h.make_tensor_value_info("side", 1, [1, 4]))
                model = h.make_model(
                    h.make_graph(
                        nodes,
                        "concat_rounding",
                        [h.make_tensor_value_info(n, 1, [1, 4]) for n in ("a", "b")],
                        outputs,
                    ),
                    ir_version=8,
                    opset_imports=[h.make_opsetid("", 17)],
                )
                stats = calibrate(
                    model, lambda: iter([calibration]), ort=OrtConfig.cpu()
                )
                actual = {}
                for placement in ("independent", "npu"):
                    result = quantize(
                        model,
                        stats,
                        Scheme(method="minmax", percentile=None, placement=placement),
                        ort=OrtConfig.cpu(),
                    )
                    code = encodings(result.model)
                    self.assertEqual((1.0, 0), code["cat"])
                    self.assertEqual(
                        (0.125 if shared or placement == "independent" else 1.0, 0),
                        code["a"],
                    )
                    actual[placement] = create_session(
                        result.model, OrtConfig.cpu()
                    ).run(None, feed)
                # Independent input rounding maps +/-0.501 to +/-0.5, then the
                # output's ties-to-even rounding maps both to zero.
                np.testing.assert_array_equal(actual["independent"][0][0, :4], 0.0)
                expected = [0.0] * 4 if shared else [1.0, -1.0, 0.0, 0.0]
                np.testing.assert_array_equal(actual["npu"][0][0, :4], expected)
                if shared:
                    np.testing.assert_array_equal(
                        actual["npu"][1], actual["independent"][1]
                    )
                    np.testing.assert_array_equal(
                        actual["npu"][1], [[0.5, -0.5, 0.5, -0.5]]
                    )

    def test_global_average_pool_keeps_its_own_range(self):
        nodes = [
            h.make_node("Conv", ["images", "w1"], ["c1"], name="conv1", pads=[1] * 4),
            h.make_node("Relu", ["c1"], ["r1"], name="relu1"),
            h.make_node(
                "AveragePool",
                ["r1"],
                ["a1"],
                name="window",
                kernel_shape=[2, 2],
                strides=[2, 2],
            ),
            h.make_node("GlobalAveragePool", ["a1"], ["g1"], name="global"),
            h.make_node("Flatten", ["g1"], ["f1"], name="flatten"),
            h.make_node("Gemm", ["f1", "w2"], ["y"], name="classifier"),
        ]
        inits = [
            nh.from_array(weight(4, 3), "w1"),
            nh.from_array(RNG.standard_normal((4, 5)).astype(np.float32), "w2"),
        ]
        graph = h.make_graph(
            nodes,
            "pooling",
            [h.make_tensor_value_info("images", 1, [1, 3, 8, 8])],
            [h.make_tensor_value_info("y", 1, [1, 5])],
            inits,
        )
        model = h.make_model(
            graph, ir_version=8, opset_imports=[h.make_opsetid("", 17)]
        )
        stats = calibrate(model, feeds, ort=OrtConfig.cpu())
        result = quantize(model, stats, Scheme(), ort=OrtConfig.cpu())
        verify_parameters(result.model, result.audit)
        code = encodings(result.model)
        # A window average keeps the input encoding; Flatten only moves values.
        self.assertEqual(code["r1"], code["a1"])
        self.assertEqual(code["g1"], code["f1"])
        # The mean over the whole map is narrower than the map: its own, finer scale.
        self.assertLess(code["g1"][0], code["a1"][0])
        self.assertEqual(
            {"a1": "r1", "f1": "g1"}, result.audit["placement"]["shared_encodings"]
        )

    def test_explicit_placement_keeps_the_silu_whole(self):
        nodes = [
            h.make_node("Conv", ["images", "w1", "b1"], ["c1"], name="conv1"),
            h.make_node("Sigmoid", ["c1"], ["s1"], name="gate"),
            h.make_node("Mul", ["c1", "s1"], ["y"], name="silu"),
        ]
        inits = [
            nh.from_array(weight(4, 3, 1), "w1"),
            nh.from_array(RNG.standard_normal(4).astype(np.float32) * 0.1, "b1"),
        ]
        graph = h.make_graph(
            nodes,
            "silu",
            [h.make_tensor_value_info("images", 1, [1, 3, 8, 8])],
            [h.make_tensor_value_info("y", 1, [1, 4, 8, 8])],
            inits,
        )
        model = h.make_model(
            graph, ir_version=8, opset_imports=[h.make_opsetid("", 17)]
        )
        for sharing in ("legacy", "groups"):
            with self.subTest(sharing):
                result = quantize(
                    model,
                    feeds,
                    config=QuantizationConfig(quantizer_sharing=sharing),
                    ort=OrtConfig.cpu(),
                )
                verify_parameters(result.model, result.audit)
                producer = {o: n for n in result.model.graph.node for o in n.output}
                mul = next(n for n in result.model.graph.node if n.name == "silu")
                # Conv -> Q -> DQ -> Sigmoid -> Mul. The Sigmoid output has no Q/DQ.
                self.assertEqual("DequantizeLinear", producer[mul.input[0]].op_type)
                self.assertTrue(reads_dequantized(result.model, "gate"))
                self.assertEqual("Sigmoid", producer[mul.input[1]].op_type)
                self.assertNotIn("s1", encodings(result.model))
                (region,) = result.audit["protected_regions"]["regions"]
                self.assertEqual("silu", region["kind"])
                self.assertTrue(region["internal_edges"])
                self.assertNotIn("boundary_edges", region)

    def test_basic_scope_quantizes_the_fused_activation_output(self):
        independent = encodings(
            self.quantized(scope="basic", placement="independent").model
        )
        # The 1.0.2 placement quantizes the inputs and outputs of each Conv.
        self.assertEqual(
            {"images", "c1", "p1", "c2", "c3", "cat", "c4"}, set(independent)
        )
        result = self.quantized(scope="basic")
        verify_parameters(result.model, result.audit)
        code = encodings(result.model)
        # A fused activation's output replaces its Conv output, also when it feeds a
        # MaxPool or a Concat and not another Conv.
        self.assertEqual({"images", "r1", "p1", "r2", "r3", "cat", "c4"}, set(code))
        self.assertEqual(code["r1"], code["p1"])
        self.assertEqual(code["cat"], code["r2"])
        self.assertEqual(code["cat"], code["r3"])

    def test_independent_placement_keeps_the_102_graph(self):
        result = self.quantized(placement="independent")
        code = encodings(result.model)
        self.assertTrue({"c1", "c2", "c3", "c4", "r1", "p1"} <= set(code))
        self.assertNotIn("placement", result.audit)
        self.assertNotIn(
            "encoding_source",
            json.dumps(result.audit["scale_audit"]["activations"]),
        )

    def test_npu_placement_refuses_a_batch_norm_left_after_conv(self):
        model = network()
        nodes = list(model.graph.node)
        nodes[0].output[0] = "c1_conv"
        nodes.insert(
            1,
            h.make_node(
                "BatchNormalization",
                ["c1_conv", "s", "o", "m", "v"],
                ["c1"],
                name="bn",
            ),
        )
        del model.graph.node[:]
        model.graph.node.extend(nodes)
        model.graph.initializer.extend(
            [
                nh.from_array(np.ones(4, np.float32), name)
                for name in ("s", "o", "m", "v")
            ]
        )
        stats = calibrate(model, feeds, ort=OrtConfig.cpu())
        with self.assertRaisesRegex(ValueError, "BatchNormalization bn"):
            quantize(model, stats, Scheme(), ort=OrtConfig.cpu())
        quantize(model, stats, Scheme(placement="independent"), ort=OrtConfig.cpu())

    def test_reports_name_the_npu_placement_only(self):
        npu = normalize_scheme(Scheme(fuse_activations=True).to_dict())
        legacy = normalize_scheme(
            {k: v for k, v in Scheme().to_dict().items() if k != "placement"}
        )
        self.assertEqual("npu", npu["placement"])
        self.assertEqual("independent", legacy["placement"])
        self.assertTrue(scheme_label(npu).endswith("/RTN/npu"))
        self.assertTrue(scheme_label(legacy).endswith("/RTN"))
        row = dict(
            condition="pot_rtn",
            scope="all",
            activation_symmetric=False,
            weight_granularity="per_channel",
            activation_scale="float",
            weight_scale="float",
            calibration="percentile",
            rounding="rtn",
        )
        self.assertTrue(
            raw_scheme(dict(row, quantization_json=json.dumps(npu))).endswith(
                " | placement=npu"
            )
        )
        self.assertNotIn(
            "placement", raw_scheme(dict(row, quantization_json=json.dumps(legacy)))
        )

    def test_recorded_percentiles_apply_to_either_placement(self):
        fields = dict(activation_scale="pot_ceil", weight_scale="pot_ceil")
        self.assertEqual(
            _scheme_key(dict(fields, placement="npu")),
            _scheme_key(dict(fields, placement="independent")),
        )


class PlacementRuleTests(unittest.TestCase):
    """Each NPU placement rule, including the cases that must keep their own encoding."""

    @classmethod
    def setUpClass(cls):
        cls.model = rules_network()
        cls.stats = calibrate(cls.model, feeds, ort=OrtConfig.cpu())
        cls.result = quantize(
            cls.model, cls.stats, Scheme(fuse_activations=True), ort=OrtConfig.cpu()
        )
        cls.own = encodings(
            quantize(
                cls.model,
                cls.stats,
                Scheme(placement="independent"),
                ort=OrtConfig.cpu(),
            ).model
        )
        cls.code = encodings(cls.result.model)

    def test_concat_writes_only_inputs_nothing_else_reads(self):
        code, own = self.code, self.own
        verify_parameters(self.result.model, self.result.audit)
        # r3 only feeds the Concat: written directly in the Concat encoding.
        self.assertEqual(code["cat"], code["r3"])
        # r1 also feeds conv5, which must keep reading r1 in its own encoding.
        self.assertEqual(own["r1"], code["r1"])
        self.assertNotEqual(code["cat"], code["r1"])
        # p2 already has r2's encoding through the MaxPool; it is not re-pointed.
        self.assertEqual(code["r2"], code["p2"])
        self.assertNotEqual(code["cat"], code["p2"])
        # r4 is a graph output and keeps its own range.
        self.assertEqual(own["r4"], code["r4"])
        self.assertNotEqual(code["cat"], code["r4"])
        shared = self.result.audit["placement"]["shared_encodings"]
        self.assertEqual("cat", shared["r3"])
        self.assertNotIn("r1", shared)
        self.assertNotIn("r4", shared)
        self.assertEqual("r2", shared["p2"])

    def test_concat_of_one_encoding_passes_it_on(self):
        code = self.code
        self.assertEqual(code["r7"], code["m1"])
        self.assertEqual(code["r7"], code["m2"])
        self.assertEqual(code["r7"], code["sppf"])
        self.assertEqual(
            "r7", self.result.audit["placement"]["shared_encodings"]["sppf"]
        )

    def test_fused_and_unfused_activations(self):
        fused = {
            row["activation"]
            for row in self.result.audit["placement"]["fused_activations"]
        }
        # Relu after Conv and after Add are fused; the producer outputs get no Q/DQ.
        self.assertTrue(
            {"relu1", "relu2", "relu3", "relu4", "relu7", "relu_add"} <= fused
        )
        for producer in ("c1", "c2", "c3", "c4", "c7", "s"):
            self.assertNotIn(producer, self.code)
        # Data-dependent Clip bounds and a producer output that is a graph output.
        self.assertNotIn("data_clip", fused)
        self.assertNotIn("relu9", fused)
        self.assertIn("c8", self.code)
        self.assertIn("c9", self.code)
        self.assertTrue(reads_dequantized(self.result.model, "data_clip"))
        self.assertTrue(reads_dequantized(self.result.model, "relu9"))

    def test_pad_and_slice_encodings(self):
        code = self.code
        self.assertEqual(code["r9"], code["pz"])
        self.assertEqual(code["r9"], code["sl"])
        # Padding with -5 adds a value outside r9's range.
        self.assertEqual(self.own["pn"], code["pn"])
        self.assertNotEqual(code["r9"], code["pn"])

    def test_parameter_check_rejects_a_shared_tensor_with_its_own_encoding(self):
        model = copy.deepcopy(self.result.model)
        audit = copy.deepcopy(self.result.audit)
        row = next(
            r
            for r in audit["scale_audit"]["activations"]
            if r.get("encoding_source") == "r1" or r["tensor"] == "p2"
        )
        # Give the shared tensor a different, internally consistent encoding.
        nodes = {n.name: n for n in model.graph.node}
        scales = {nodes[row["q_node"]].input[1], nodes[row["dq_node"]].input[1]}
        for initializer in model.graph.initializer:
            if initializer.name in scales:
                value = nh.to_array(initializer) * np.float32(2)
                initializer.CopyFrom(nh.from_array(value, initializer.name))
        row["final_scale"] *= 2
        audit["parameter_identity"] = parameter_identity(model)
        with self.assertRaisesRegex(ValueError, "Shared activation encoding"):
            verify_parameters(model, audit)


@unittest.skipUnless(
    importlib.util.find_spec("torch"),
    "Torch is not installed",
)
class AdaroundPlacementTests(unittest.TestCase):
    OPTIONS = AdaroundConfig(steps=4, batch_size=2, window_samples=2, window_steps=2)

    def test_adaround_keeps_the_placement_of_its_rtn_graph(self):
        model = network()
        stats = calibrate(model, feeds, ort=OrtConfig.cpu())
        for placement in ("npu", "independent"):
            with self.subTest(placement=placement):
                rtn = quantize(
                    model, stats, Scheme(placement=placement), ort=OrtConfig.cpu()
                )
                result = apply_adaround(
                    model, rtn, feeds, self.OPTIONS, ort=OrtConfig.cpu()
                )
                layers = result.audit["adaround"]["layers"]
                names = {row["encoded_weight"] for row in layers}
                self.assertEqual(
                    ["conv1", "conv2", "conv3", "conv4"],
                    [row["name"] for row in layers],
                )
                # Only weight codes change; every Q/DQ stays where the RTN graph has it.
                self.assertEqual(
                    frozen_identity(rtn.model, names),
                    frozen_identity(result.model, names),
                )
                self.assertEqual(encodings(rtn.model), encodings(result.model))
                self.assertEqual(placement, result.config.placement)
                self.assertEqual(
                    rtn.audit.get("placement"), result.audit.get("placement")
                )
                verify_parameters(result.model, result.audit)

    def test_quantize_runs_adaround_with_fused_activations(self):
        config = replace(Scheme(fuse_activations=True).config(), adaround=self.OPTIONS)
        result = quantize(network(), feeds, config=config, ort=OrtConfig.cpu())
        self.assertEqual("completed", result.audit["adaround"]["state"])
        self.assertEqual(
            ["relu1", "relu6", "leaky"],
            [
                row["activation"]
                for row in result.audit["placement"]["fused_activations"]
            ],
        )
        self.assertNotIn("c1", encodings(result.model))


if __name__ == "__main__":
    unittest.main()
