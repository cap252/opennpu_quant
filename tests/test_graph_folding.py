"""BatchNormalization and constant affine operators fold into the adjacent Conv."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh

from opennpu_quant.export.finalize import finalize, outputs
from opennpu_quant.graph.folding import fold_into_conv, unfolded

RNG = np.random.default_rng(7)


def conv_weight(out_channels=4, in_channels=3, kernel=3):
    return RNG.standard_normal((out_channels, in_channels, kernel, kernel)).astype(
        np.float32
    )


def batch_norm_constants(prefix, channels=4):
    return [
        nh.from_array(
            RNG.uniform(0.5, 1.5, channels).astype(np.float32), prefix + "_scale"
        ),
        nh.from_array(
            RNG.standard_normal(channels).astype(np.float32), prefix + "_shift"
        ),
        nh.from_array(
            RNG.standard_normal(channels).astype(np.float32), prefix + "_mean"
        ),
        nh.from_array(
            RNG.uniform(0.5, 2.0, channels).astype(np.float32), prefix + "_var"
        ),
    ]


def model(nodes, initializers, outputs=("y",), shape=(1, 4, 6, 6)):
    graph = h.make_graph(
        nodes,
        "folding",
        [h.make_tensor_value_info("images", 1, [1, 3, 6, 6])],
        [h.make_tensor_value_info(name, 1, list(shape)) for name in outputs],
        initializers,
    )
    return h.make_model(graph, ir_version=8, opset_imports=[h.make_opsetid("", 17)])


def run(m, x):
    return outputs(m, [{"images": x}])[0]


def face_head_model(heads=3):
    """A backbone Conv, then per head: learned offset -> 1x1 Conv -> learned scale.

    The learned constants are broadcast with Expand and Tile over the feature's
    spatial size, as the YOLOv7-face export writes its ImplicitA/ImplicitM layers for
    variable input sizes.
    """
    nodes = [
        h.make_node(
            "Conv", ["images", "backbone_w"], ["b"], name="backbone", pads=[1] * 4
        ),
        h.make_node("LeakyRelu", ["b"], ["f"], name="act", alpha=0.1),
    ]
    inits = [
        nh.from_array(conv_weight(8, 3), "backbone_w"),
        nh.from_array(np.asarray([1, 1, 1, 1], np.int64), "ones"),
        nh.from_array(np.asarray([1, 1], np.int64), "batch_channel"),
        nh.from_array(np.asarray([2], np.int64), "height_axis"),
        nh.from_array(np.asarray([3], np.int64), "width_axis"),
    ]

    def spatial_tile(parameter, feature):
        """Nodes that repeat a [1, C, 1, 1] parameter over `feature`'s height and width."""
        p = parameter
        return [
            h.make_node("Shape", [feature], [p + "_shape"], name=p + "_shape"),
            h.make_node(
                "Gather", [p + "_shape", "height_axis"], [p + "_h"], name=p + "_h"
            ),
            h.make_node(
                "Gather", [p + "_shape", "width_axis"], [p + "_w"], name=p + "_w"
            ),
            h.make_node(
                "Concat",
                ["batch_channel", p + "_h", p + "_w"],
                [p + "_repeats"],
                name=p + "_repeats",
                axis=0,
            ),
            h.make_node("Expand", [p, "ones"], [p + "_expanded"], name=p + "_expand"),
            h.make_node(
                "Tile",
                [p + "_expanded", p + "_repeats"],
                [p + "_tiled"],
                name=p + "_tile",
            ),
        ]

    pooled = []
    for k in range(heads):
        offset, scale = f"ia{k}", f"im{k}"
        inits += [
            nh.from_array(
                (RNG.standard_normal((1, 8, 1, 1)) * 0.1).astype(np.float32), offset
            ),
            nh.from_array(conv_weight(6, 8, 1), f"head{k}_w"),
            nh.from_array(RNG.standard_normal(6).astype(np.float32), f"head{k}_b"),
            nh.from_array(
                RNG.uniform(0.5, 1.5, (1, 6, 1, 1)).astype(np.float32), scale
            ),
        ]
        nodes += spatial_tile(offset, "f")
        nodes += [
            h.make_node("Add", ["f", offset + "_tiled"], [f"a{k}"], name=f"offset{k}"),
            h.make_node(
                "Conv",
                [f"a{k}", f"head{k}_w", f"head{k}_b"],
                [f"c{k}"],
                name=f"head{k}",
            ),
        ]
        nodes += spatial_tile(scale, f"c{k}")
        nodes += [
            h.make_node(
                "Mul", [f"c{k}", scale + "_tiled"], [f"m{k}"], name=f"scale{k}"
            ),
            h.make_node("Sigmoid", [f"m{k}"], [f"s{k}"], name=f"decode{k}"),
            h.make_node(
                "ReduceMean",
                [f"s{k}"],
                [f"p{k}"],
                name=f"pool{k}",
                axes=[2, 3],
                keepdims=0,
            ),
        ]
        pooled.append(f"p{k}")
    nodes.append(h.make_node("Concat", pooled, ["prediction"], name="join", axis=1))
    graph = h.make_graph(
        nodes,
        "face_head",
        [h.make_tensor_value_info("images", 1, [1, 3, "h", "w"])],
        [h.make_tensor_value_info("prediction", 1, [1, 6 * heads])],
        inits,
    )
    return h.make_model(graph, ir_version=8, opset_imports=[h.make_opsetid("", 17)])


class FoldingTests(unittest.TestCase):
    def test_new_folded_parameters_cannot_be_overridden_by_unused_public_inputs(self):
        shape = [1, 1, 1, 1]
        inputs = [
            h.make_tensor_value_info(n, 1, dims)
            for n, dims in (
                ("x", shape),
                ("conv_folded_weight", shape),
                ("conv_folded_bias", [1]),
            )
        ]
        graph = h.make_graph(
            [
                h.make_node("Conv", ["x", "w"], ["c"], name="conv"),
                h.make_node("Add", ["c", "b"], ["y"]),
            ],
            "public_names",
            inputs,
            [h.make_tensor_value_info("y", 1, shape)],
            [
                nh.from_array(np.ones(shape, np.float32), "w"),
                nh.from_array(np.array([2], np.float32), "b"),
            ],
        )
        original = h.make_model(
            graph, ir_version=8, opset_imports=[h.make_opsetid("", 17)]
        )
        folded, records = fold_into_conv(original)
        self.assertEqual(len(records), 1)
        self.assertFalse(
            {v.name for v in inputs} & {t.name for t in folded.graph.initializer}
        )
        feed = [
            {
                "x": np.full(shape, 3, np.float32),
                "conv_folded_weight": np.full(shape, 4, np.float32),
                "conv_folded_bias": np.array([-7], np.float32),
            }
        ]
        np.testing.assert_array_equal(
            outputs(original, feed)[0]["y"], outputs(folded, feed)[0]["y"]
        )

    def test_folded_names_respect_nested_graph_scopes(self):
        shape = [1, 1, 1, 1]
        x = h.make_tensor_value_info("x", 1, shape)
        branch_output = h.make_tensor_value_info("conv_folded_weight", 1, shape)
        branch = h.make_graph(
            [h.make_node("Identity", ["x"], [branch_output.name])],
            "branch",
            [],
            [branch_output],
        )
        graph = h.make_graph(
            [
                h.make_node("Conv", ["x", "w"], ["c"], name="conv"),
                h.make_node("Add", ["c", "b"], ["y"]),
                h.make_node(
                    "If", ["choose"], ["extra"], then_branch=branch, else_branch=branch
                ),
            ],
            "outer",
            [x, h.make_tensor_value_info("choose", onnx.TensorProto.BOOL, [])],
            [h.make_tensor_value_info(n, 1, shape) for n in ("y", "extra")],
            [
                nh.from_array(np.ones(shape, np.float32), "w"),
                nh.from_array(np.array([2], np.float32), "b"),
            ],
        )
        original = h.make_model(
            graph, ir_version=8, opset_imports=[h.make_opsetid("", 17)]
        )
        onnx.checker.check_model(original)
        folded, changes = fold_into_conv(original)
        self.assertEqual(len(changes), 1)
        onnx.checker.check_model(folded)

    def test_local_functions_named_like_standard_ops_are_not_folded(self):
        w = nh.from_array(np.ones((1, 1, 1, 1), np.float32), "w")
        b = nh.from_array(np.array([2], np.float32), "b")
        shape = [1, 1, 1, 1]
        x = h.make_tensor_value_info("x", 1, shape)
        y = h.make_tensor_value_info("y", 1, shape)
        ops = [h.make_opsetid("", 17), h.make_opsetid("example", 1)]
        functions = [
            h.make_function(
                "example", op, ins, ["o"], [h.make_node(body, ins, ["o"])], ops[:1]
            )
            for op, ins, body in (
                ("Add", ["x", "b"], "Sub"),
                ("Identity", ["x"], "Neg"),
                ("Conv", ["x", "w"], "Conv"),
            )
        ]
        conv = h.make_node("Conv", ["x", "w"], ["c"])
        cases = [
            [conv, h.make_node("Add", ["c", "b"], ["y"], domain="example")],
            [
                conv,
                h.make_node("Identity", ["c"], ["i"], domain="example"),
                h.make_node("Add", ["i", "b"], ["y"]),
            ],
            [
                h.make_node("Conv", ["x", "w"], ["c"], domain="example"),
                h.make_node("Add", ["c", "b"], ["y"]),
            ],
            [
                h.make_node("Add", ["x", "b"], ["i"]),
                h.make_node("Conv", ["i", "w"], ["y"], domain="example"),
            ],
        ]
        for nodes in cases:
            with self.subTest(nodes=[(n.domain, n.op_type) for n in nodes]):
                original = h.make_model(
                    h.make_graph(nodes, "local", [x], [y], [w, b]),
                    opset_imports=ops,
                    functions=functions,
                    ir_version=8,
                )
                folded, changes = fold_into_conv(original)
                self.assertEqual([], changes)
                self.assertEqual([], unfolded(original))
                feeds = [{"x": np.full(shape, 3, np.float32)}]
                np.testing.assert_array_equal(
                    outputs(original, feeds)[0]["y"], outputs(folded, feeds)[0]["y"]
                )

    def test_placement_preflight_precedes_both_calibration_passes(self):
        from unittest.mock import Mock
        from opennpu_quant import (
            CalibrationConfig,
            QuantizationConfig,
            calibrate,
            quantize,
        )

        m = model(
            [
                h.make_node("Conv", ["images", "w"], ["conv"]),
                h.make_node("Mul", ["conv", "factor"], ["y"]),
            ],
            [
                nh.from_array(np.ones((4, 3, 1, 1), np.float32), "w"),
                nh.from_array(np.full((4, 1, 1), 2, np.float32), "factor"),
            ],
        )
        feed = {"images": np.ones((1, 3, 6, 6), np.float32)}
        for mode in ("legacy", "groups"):
            cfg = QuantizationConfig(quantizer_sharing=mode)
            for api in (calibrate, quantize):
                with self.subTest(mode=mode, api=api.__name__):
                    factory = Mock(side_effect=AssertionError("read before preflight"))
                    with self.assertRaisesRegex(
                        ValueError, "folded into the adjacent Conv"
                    ):
                        api(m, factory, config=cfg)
                    factory.assert_not_called()
        # Independent placement and placement-agnostic statistics accept the source.
        independent = QuantizationConfig(placement="independent")
        stats = calibrate(m, lambda: iter([feed]), config=CalibrationConfig())
        self.assertEqual(stats.sample_count, 1)
        self.assertTrue(quantize(m, stats, config=independent).audit["passed"])

    def test_output_affine_keeps_broadcast_rank_expansion(self):
        for operation in ("Mul", "Add", "Sub"):
            with self.subTest(operation=operation):
                before = model(
                    [
                        h.make_node("Conv", ["images", "w"], ["c"], name="conv"),
                        h.make_node(operation, ["c", "k"], ["y"], name="affine"),
                    ],
                    [
                        nh.from_array(conv_weight(kernel=1), "w"),
                        nh.from_array(np.full((1, 1, 1, 1, 1), 2.0, np.float32), "k"),
                    ],
                    shape=(1, 1, 4, 6, 6),
                )
                onnx.checker.check_model(before, full_check=True)
                after, records = fold_into_conv(before)
                self.assertEqual([], records)
                onnx.checker.check_model(after, full_check=True)
                self.assert_same_outputs(before, after)

    def test_input_offset_keeps_broadcast_rank_and_channel_expansion(self):
        for shape in ([3, 6, 6], [1, 1, 6, 6], [1, "channels", 6, 6]):
            with self.subTest(shape=shape):
                before = model(
                    [
                        h.make_node(
                            "Add", ["images", "offset"], ["shifted"], name="offset"
                        ),
                        h.make_node("Conv", ["shifted", "w"], ["y"], name="conv"),
                    ],
                    [
                        nh.from_array(conv_weight(kernel=1), "w"),
                        nh.from_array(np.ones((1, 3, 1, 1), np.float32), "offset"),
                    ],
                )
                before.graph.input[0].CopyFrom(
                    h.make_tensor_value_info("images", 1, shape)
                )
                onnx.checker.check_model(before, full_check=True)
                after, records = fold_into_conv(before)
                self.assertEqual([], records)
                onnx.checker.check_model(after, full_check=True)
                actual_shape = [1 if isinstance(d, str) else d for d in shape]
                x = np.arange(np.prod(actual_shape), dtype=np.float32).reshape(
                    actual_shape
                )
                np.testing.assert_array_equal(run(before, x)["y"], run(after, x)["y"])

    def test_reshape_with_overridable_shape_is_not_removed(self):
        before = model(
            [
                h.make_node("Conv", ["images", "w"], ["c"], name="conv"),
                h.make_node("Reshape", ["c", "shape"], ["r"], name="reshape"),
                h.make_node("Mul", ["r", "gain"], ["y"], name="gain"),
            ],
            [
                nh.from_array(conv_weight(kernel=1), "w"),
                nh.from_array(np.asarray([1, 4, 6, 6], np.int64), "shape"),
                nh.from_array(np.asarray(2.0, np.float32), "gain"),
            ],
            shape=(None, None, None, None),
        )
        before.graph.input.append(h.make_tensor_value_info("shape", 7, [4]))
        onnx.checker.check_model(before, full_check=True)
        after, records = fold_into_conv(before)
        self.assertEqual([], records)
        onnx.checker.check_model(after, full_check=True)
        feed = {
            "images": np.arange(108, dtype=np.float32).reshape(1, 3, 6, 6),
            "shape": np.asarray([1, 4, 3, 12], np.int64),
        }
        expected = outputs(before, [feed])[0]["y"]
        actual = outputs(after, [feed])[0]["y"]
        self.assertEqual((1, 4, 3, 12), actual.shape)
        np.testing.assert_array_equal(expected, actual)

    def assert_same_outputs(self, before, after):
        x = RNG.standard_normal((1, 3, 6, 6)).astype(np.float32)
        a, b = run(before, x), run(after, x)
        self.assertEqual(set(a), set(b))
        for name in a:
            np.testing.assert_allclose(a[name], b[name], rtol=1e-5, atol=1e-5)

    def test_batch_norm_folds_through_a_shape_preserving_reshape(self):
        nodes = [
            h.make_node("Conv", ["images", "w"], ["c"], name="conv", pads=[1, 1, 1, 1]),
            h.make_node("Reshape", ["c", "shape"], ["r"], name="noop"),
            h.make_node(
                "BatchNormalization",
                ["r", "bn_scale", "bn_shift", "bn_mean", "bn_var"],
                ["b"],
                name="bn",
                epsilon=1e-3,
            ),
            h.make_node("Relu", ["b"], ["y"], name="relu"),
        ]
        inits = [
            nh.from_array(conv_weight(), "w"),
            nh.from_array(np.asarray([1, 4, 6, 6], np.int64), "shape"),
            *batch_norm_constants("bn"),
        ]
        before = model(nodes, inits)
        self.assertEqual(["batch_normalization"], [r["kind"] for r in unfolded(before)])
        after, records = fold_into_conv(before)
        onnx.checker.check_model(after, full_check=True)
        self.assertEqual(["Conv", "Relu"], [n.op_type for n in after.graph.node])
        self.assertEqual([["bn", "noop"]], [r["removed"] for r in records])
        self.assertEqual([], unfolded(after))
        self.assertEqual(
            {"conv_folded_weight", "conv_folded_bias"},
            {t.name for t in after.graph.initializer},
        )
        self.assert_same_outputs(before, after)

    def test_channel_scale_and_offset_after_conv_and_offset_before_pointwise_conv(self):
        nodes = [
            h.make_node("Add", ["images", "a"], ["xa"], name="implicit_add"),
            h.make_node("Conv", ["xa", "w", "bias"], ["c"], name="conv"),
            h.make_node("Mul", ["c", "m"], ["cm"], name="implicit_mul"),
            h.make_node("Sub", ["cm", "o"], ["y"], name="offset"),
        ]
        inits = [
            nh.from_array(RNG.standard_normal((1, 3, 1, 1)).astype(np.float32), "a"),
            nh.from_array(conv_weight(kernel=1), "w"),
            nh.from_array(RNG.standard_normal(4).astype(np.float32), "bias"),
            nh.from_array(RNG.standard_normal((1, 4, 1, 1)).astype(np.float32), "m"),
            nh.from_array(np.asarray(0.25, np.float32), "o"),
        ]
        before = model(nodes, inits)
        after, records = fold_into_conv(before)
        self.assertEqual(["Conv"], [n.op_type for n in after.graph.node])
        self.assertEqual(
            ["input_offset", "output_scale", "output_offset"],
            [r["kind"] for r in records],
        )
        self.assertEqual("y", after.graph.node[0].output[0])
        self.assertEqual("images", after.graph.node[0].input[0])
        self.assert_same_outputs(before, after)

    def test_operators_that_cannot_be_folded_stay(self):
        nodes = [
            h.make_node("Conv", ["images", "w"], ["c"], name="conv", pads=[1, 1, 1, 1]),
            h.make_node("Relu", ["c"], ["side"], name="side"),
            # The Conv output has a second consumer, so the BatchNormalization stays.
            h.make_node(
                "BatchNormalization",
                ["c", "bn_scale", "bn_shift", "bn_mean", "bn_var"],
                ["b"],
                name="shared_bn",
            ),
            h.make_node("Add", ["b", "side"], ["s"], name="merge"),
            # A BatchNormalization after an Add has no Conv to fold into.
            h.make_node(
                "BatchNormalization",
                ["s", "late_scale", "late_shift", "late_mean", "late_var"],
                ["y"],
                name="late_bn",
            ),
            # Padding keeps an input offset out of the bias.
            h.make_node("Add", ["images", "a"], ["xa"], name="offset"),
            h.make_node("Conv", ["xa", "w"], ["z"], name="padded", pads=[1, 1, 1, 1]),
        ]
        inits = [
            nh.from_array(conv_weight(), "w"),
            nh.from_array(np.ones((1, 3, 1, 1), np.float32), "a"),
            *batch_norm_constants("bn"),
            *batch_norm_constants("late"),
        ]
        before = model(nodes, inits, outputs=("y", "z"))
        after, records = fold_into_conv(before)
        self.assertEqual([], records)
        self.assertEqual(before.SerializeToString(), after.SerializeToString())
        self.assertEqual(
            [("shared_bn", False), ("late_bn", False)],
            [(r["node"], r["foldable"]) for r in unfolded(before)],
        )

    def test_operators_that_change_values_differently_stay(self):
        bn = batch_norm_constants("bn", channels=6)
        cases = {
            # BatchNormalization in training mode normalizes with batch statistics.
            "training_bn": (
                [
                    h.make_node(
                        "BatchNormalization",
                        ["c", "bn_scale", "bn_shift", "bn_mean", "bn_var"],
                        ["y", "running_mean", "running_var"],
                        name="train_bn",
                        training_mode=1,
                    )
                ],
                bn,
                (1, 6, 6, 6),
            ),
            # Six values that broadcast along the width, not along the six channels.
            "width_constant": (
                [h.make_node("Mul", ["c", "k"], ["y"], name="width_scale")],
                [
                    nh.from_array(
                        RNG.uniform(0.5, 1.5, (1, 1, 1, 6)).astype(np.float32), "k"
                    )
                ],
                (1, 6, 6, 6),
            ),
            # A constant minus the Conv output negates the Conv, it is not an offset.
            "constant_minus_conv": (
                [h.make_node("Sub", ["k", "c"], ["y"], name="flip")],
                [
                    nh.from_array(
                        RNG.standard_normal((1, 6, 1, 1)).astype(np.float32), "k"
                    )
                ],
                (1, 6, 6, 6),
            ),
            # A Reshape that moves values between batch and channel positions.
            "layout_reshape": (
                [
                    h.make_node("Reshape", ["c", "shape"], ["r"], name="split_batch"),
                    h.make_node("Mul", ["r", "k"], ["y"], name="after_reshape"),
                ],
                [
                    nh.from_array(np.asarray([2, 6, 3, 6], np.int64), "shape"),
                    nh.from_array(
                        RNG.uniform(0.5, 1.5, (1, 6, 1, 1)).astype(np.float32), "k"
                    ),
                ],
                (2, 6, 3, 6),
            ),
        }
        for name, (tail, constants, shape) in cases.items():
            with self.subTest(case=name):
                nodes = [
                    h.make_node(
                        "Conv", ["images", "w"], ["c"], name="conv", pads=[1, 1, 1, 1]
                    ),
                    *tail,
                ]
                before = model(
                    nodes,
                    [nh.from_array(conv_weight(6), "w"), *constants],
                    shape=shape,
                )
                onnx.checker.check_model(before, full_check=True)
                after, records = fold_into_conv(before)
                self.assertEqual([], records)
                self.assertEqual(before.SerializeToString(), after.SerializeToString())

    def test_initializers_the_caller_can_replace_are_not_folded(self):
        nodes = [
            h.make_node("Conv", ["images", "w"], ["c"], name="conv", pads=[1, 1, 1, 1]),
            h.make_node(
                "BatchNormalization",
                ["c", "bn_scale", "bn_shift", "bn_mean", "bn_var"],
                ["b"],
                name="bn",
            ),
            h.make_node("Mul", ["b", "gain"], ["y"], name="gain"),
        ]
        inits = [
            nh.from_array(conv_weight(), "w"),
            *batch_norm_constants("bn"),
            nh.from_array(np.full((1, 4, 1, 1), 2.0, np.float32), "gain"),
        ]
        cases = (
            # (overridable initializer, operators after folding, what still cannot fold)
            ("bn_scale", ["Conv", "BatchNormalization", "Mul"], [("bn", False)]),
            ("w", ["Conv", "BatchNormalization", "Mul"], [("bn", False)]),
            ("gain", ["Conv", "Mul"], []),
        )
        for name, operators, remaining in cases:
            with self.subTest(overridable=name):
                before = model(nodes, inits)
                shape = next(
                    list(t.dims) for t in before.graph.initializer if t.name == name
                )
                # Listing an initializer as a graph input makes it a default value.
                before.graph.input.append(h.make_tensor_value_info(name, 1, shape))
                onnx.checker.check_model(before, full_check=True)
                after, _ = fold_into_conv(before)
                self.assertEqual(operators, [n.op_type for n in after.graph.node])
                self.assertIn(
                    name, {n for node in after.graph.node for n in node.input}
                )
                self.assertEqual(
                    remaining, [(r["node"], r["foldable"]) for r in unfolded(after)]
                )

    def test_folding_keeps_the_value_info_of_remaining_tensors(self):
        nodes = [
            h.make_node("Conv", ["images", "w"], ["c"], name="conv", pads=[1, 1, 1, 1]),
            h.make_node(
                "BatchNormalization",
                ["c", "bn_scale", "bn_shift", "bn_mean", "bn_var"],
                ["b"],
                name="bn",
            ),
            h.make_node("Conv", ["b", "w2"], ["y"], name="conv2", pads=[1, 1, 1, 1]),
        ]
        inits = [
            nh.from_array(conv_weight(), "w"),
            *batch_norm_constants("bn"),
            nh.from_array(conv_weight(4, 4), "w2"),
        ]
        before = model(nodes, inits)
        before.graph.value_info.extend(
            [
                h.make_tensor_value_info("c", 1, [1, 4, 6, 6]),
                h.make_tensor_value_info("b", 1, [1, 4, 6, 6]),
                # Exporters also describe initializers here, for example constants
                # that were converted from Constant nodes.
                h.make_tensor_value_info("w2", 1, [4, 4, 3, 3]),
                h.make_tensor_value_info("bn_scale", 1, [4]),
            ]
        )
        after, records = fold_into_conv(before)
        self.assertEqual(["batch_normalization"], [r["kind"] for r in records])
        # 'c' and the BatchNormalization scale are gone; 'b' and 'w2' are still there.
        self.assertEqual(["b", "w2"], [v.name for v in after.graph.value_info])
        onnx.checker.check_model(after, full_check=True)


class ExportFoldingTests(unittest.TestCase):
    recipe = dict(
        name="folding_fixture",
        task="detection",
        export=dict(family="fixture"),
        graphs=dict(network="network.onnx"),
    )

    def export(self, m, recipe=None):
        """Run finalize(); returns its result and the saved graphs by role."""
        recipe = recipe or self.recipe
        feed = {"images": RNG.standard_normal((1, 3, 6, 6)).astype(np.float32)}
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            raw = root / "raw.onnx"
            onnx.save(m, raw)
            result = finalize(raw, recipe, [feed], outputs(m, [feed]), root)
            graphs = {
                role: onnx.load(root / name) for role, name in recipe["graphs"].items()
            }
        return result, graphs

    def test_export_folds_batch_norm_and_records_it(self):
        nodes = [
            h.make_node("Conv", ["images", "w"], ["c"], name="conv", pads=[1, 1, 1, 1]),
            h.make_node(
                "BatchNormalization",
                ["c", "bn_scale", "bn_shift", "bn_mean", "bn_var"],
                ["y"],
                name="bn",
            ),
        ]
        m = model(
            nodes, [nh.from_array(conv_weight(), "w"), *batch_norm_constants("bn")]
        )
        result, graphs = self.export(m)
        self.assertEqual(["Conv"], [n.op_type for n in graphs["network"].graph.node])
        self.assertEqual(
            ["batch_normalization"],
            [r["kind"] for r in result["transformations"]["folded_into_conv"]],
        )

    def test_export_splits_the_face_head_before_folding_its_learned_scales(self):
        # The YOLOv7-face split finds each head by its learned output scale, so the
        # scales must still be separate operators when the graph is split.
        recipe = dict(
            name="yolov7_face",
            task="face",
            export=dict(family="yolov7_face", split_detector=True),
            graphs=dict(network="network.onnx", postprocess="postprocess.onnx"),
        )
        result, graphs = self.export(face_head_model(), recipe)
        transformations = result["transformations"]
        self.assertEqual({"Add": 3, "Mul": 3}, transformations["broadcast"]["counts"])
        self.assertEqual(
            ["m0", "m1", "m2"],
            [
                row["network_output"]
                for row in transformations["boundary"]["learned_output_scales"]
            ],
        )
        self.assertEqual(
            ["input_offset", "output_scale"] * 3,
            [row["kind"] for row in transformations["folded_into_conv"]],
        )
        network = graphs["network"]
        self.assertEqual(
            ["Conv", "LeakyRelu", "Conv", "Conv", "Conv"],
            [n.op_type for n in network.graph.node],
        )
        self.assertEqual(["m0", "m1", "m2"], [v.name for v in network.graph.output])
        self.assertEqual([], unfolded(network))
        self.assertEqual(
            ["Sigmoid", "ReduceMean"] * 3 + ["Concat"],
            [n.op_type for n in graphs["postprocess"].graph.node],
        )
        self.assertLess(result["checks"][0]["partition"]["prediction"], 1e-5)

    def test_export_folds_the_network_graph_only(self):
        # A constant scale in the host graph stays there, also right after the
        # network's output Conv: folding it would move the network boundary.
        nodes = [
            h.make_node("Conv", ["images", "w"], ["c"], name="conv", pads=[1, 1, 1, 1]),
            h.make_node("Mul", ["c", "gain"], ["y"], name="decode_scale"),
        ]
        m = model(
            nodes,
            [
                nh.from_array(conv_weight(), "w"),
                nh.from_array(np.asarray(8.0, np.float32), "gain"),
            ],
        )
        recipe = dict(
            self.recipe,
            export=dict(
                family="fixture",
                split=dict(network_input="images", network_outputs=["c"]),
            ),
            graphs=dict(network="network.onnx", postprocess="postprocess.onnx"),
        )
        result, graphs = self.export(m, recipe)
        self.assertEqual(["Conv"], [n.op_type for n in graphs["network"].graph.node])
        self.assertEqual(["c"], [v.name for v in graphs["network"].graph.output])
        self.assertEqual(["Mul"], [n.op_type for n in graphs["postprocess"].graph.node])
        self.assertNotIn("folded_into_conv", result["transformations"])

    def test_export_fails_when_a_batch_norm_cannot_be_folded(self):
        nodes = [
            h.make_node("Conv", ["images", "w"], ["c"], name="conv", pads=[1, 1, 1, 1]),
            h.make_node("Relu", ["c"], ["r"], name="relu"),
            h.make_node(
                "BatchNormalization",
                ["r", "bn_scale", "bn_shift", "bn_mean", "bn_var"],
                ["y"],
                name="after_relu",
            ),
        ]
        m = model(
            nodes, [nh.from_array(conv_weight(), "w"), *batch_norm_constants("bn")]
        )
        with self.assertRaisesRegex(ValueError, "BatchNormalization after_relu"):
            self.export(m)


if __name__ == "__main__":
    unittest.main()
