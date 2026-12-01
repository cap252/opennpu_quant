"""Runtime-overridable ONNX initializer defaults must never become fixed parameters."""

import importlib.util
import unittest
import warnings

import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh

from opennpu_quant import AdaroundConfig, OrtConfig, Scheme, apply_adaround, quantize
from opennpu_quant.export.boundaries import fold_constant_floors
from opennpu_quant.graph.activations import recognize
from opennpu_quant.graph.partition import extract, rename_input
from opennpu_quant.ort.fetch import run_tensors
from opennpu_quant.ort.session import create_session


POLICY = Scheme(method="minmax", percentile=None)


def weighted(op, parameter):
    shape = [1, 1, 1, 1] if op == "Conv" else [1, 1]
    values = {"w": np.ones(shape, np.float32), "b": np.zeros(1, np.float32)}
    inputs = [h.make_tensor_value_info("x", 1, shape)]
    if parameter:
        inputs.append(h.make_tensor_value_info(parameter, 1, values[parameter].shape))
    names = ["x", "w"] + (["b"] if op != "MatMul" else [])
    return h.make_model(
        h.make_graph(
            [h.make_node(op, names, ["y"], name="layer")],
            "defaults",
            inputs,
            [h.make_tensor_value_info("y", 1, shape)],
            [nh.from_array(values[n], n) for n in names[1:]],
        ),
        ir_version=8,
        opset_imports=[h.make_opsetid("", 18)],
    )


def run(model, feed, name="y"):
    session = create_session(model, OrtConfig.cpu())
    return run_tensors(session, [name], feed)[0]


class InitializerDefaultTests(unittest.TestCase):
    def test_conv_and_gemm_overridable_weights_are_rejected(self):
        for op in ("Conv", "Gemm"):
            with self.subTest(op=op):
                model = weighted(op, "w")
                shape = [1, 1, 1, 1] if op == "Conv" else [1, 1]
                feed = {
                    "x": np.ones(shape, np.float32),
                    "w": np.full(shape, 2, np.float32),
                }
                np.testing.assert_array_equal(run(model, feed), 2)
                with self.assertRaisesRegex(
                    ValueError, "remove only 'w' from graph.input.*recalibrate"
                ):
                    quantize(model, lambda: iter([feed]), POLICY)

    def test_overridable_bias_keeps_default_and_runtime_override(self):
        for op in ("Conv", "Gemm"):
            with self.subTest(op=op):
                model = weighted(op, "b")
                shape = [1, 1, 1, 1] if op == "Conv" else [1, 1]
                default = {"x": np.ones(shape, np.float32)}
                override = dict(default, b=np.array([3], np.float32))
                before = model.SerializeToString()
                result = quantize(model, lambda: iter([default, override]), POLICY)
                self.assertEqual(before, model.SerializeToString())
                self.assertIn("b", {v.name for v in result.model.graph.input})
                self.assertEqual([], result.audit["scale_audit"]["biases"])
                np.testing.assert_allclose(run(result.model, default), 1, atol=0.02)
                np.testing.assert_allclose(run(result.model, override), 4, atol=0.02)

    def test_overridable_matmul_weight_is_an_activation(self):
        model = weighted("MatMul", "w")
        default = {"x": np.ones((1, 1), np.float32)}
        override = dict(default, w=np.full((1, 1), 2, np.float32))
        with self.assertWarnsRegex(UserWarning, "MatMul.*w.*per-tensor activation"):
            result = quantize(model, lambda: iter([default, override]), POLICY)
        self.assertEqual([], result.audit["weights"])
        self.assertIn("w", result.audit["quantized_tensors"])
        self.assertEqual(
            [
                dict(
                    node=0,
                    node_name="layer",
                    tensor="w",
                    input_index=1,
                    quantization="per_tensor_activation",
                    reason="initializer_is_graph_input",
                )
            ],
            result.audit["overridable_matmul_inputs"],
        )
        session = create_session(result.model, OrtConfig.cpu())
        self.assertEqual(
            ["w"], [v.name for v in session.get_overridable_initializers()]
        )
        np.testing.assert_allclose(run(result.model, default), 1, atol=0.02)
        np.testing.assert_allclose(run(result.model, override), 2, atol=0.02)

    def test_explicit_freezing_retains_fixed_weight_quantization(self):
        for op in ("Conv", "Gemm", "MatMul"):
            with self.subTest(op=op):
                model = weighted(op, "w")
                # The migration documented for legacy initializer inputs.
                fixed = {"w"}
                inputs = [v for v in model.graph.input if v.name not in fixed]
                del model.graph.input[:]
                model.graph.input.extend(inputs)
                shape = [1, 1, 1, 1] if op == "Conv" else [1, 1]
                feed = {"x": np.ones(shape, np.float32)}
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    result = quantize(model, lambda: iter([feed]), POLICY)
                self.assertFalse(caught)
                self.assertEqual(
                    ["w"], [row["tensor"] for row in result.audit["weights"]]
                )
                self.assertIsNotNone(result.audit["weights"][0]["axis"])
                self.assertNotIn("overridable_matmul_inputs", result.audit)
                session = create_session(result.model, OrtConfig.cpu())
                self.assertEqual(["x"], [v.name for v in session.get_inputs()])
                self.assertEqual([], session.get_overridable_initializers())
                np.testing.assert_allclose(run(result.model, feed), 1, atol=0.02)

    def test_dynamic_matmul_without_a_default_has_no_legacy_warning(self):
        model = weighted("MatMul", "w")
        del model.graph.initializer[:]
        feed = {"x": np.ones((1, 1), np.float32), "w": np.full((1, 1), 2, np.float32)}
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = quantize(model, lambda: iter([feed]), POLICY)
        self.assertFalse(caught)
        self.assertNotIn("overridable_matmul_inputs", result.audit)
        self.assertEqual([], result.audit["weights"])
        np.testing.assert_allclose(run(result.model, feed), 2, atol=0.02)

    def test_dynamic_pad_value_does_not_inherit_input_encoding(self):
        model = h.make_model(
            h.make_graph(
                [h.make_node("Pad", ["x", "pads", "value"], ["y"])],
                "pad",
                [
                    h.make_tensor_value_info("x", 1, [1, 2]),
                    h.make_tensor_value_info("value", 1, []),
                ],
                [h.make_tensor_value_info("y", 1, [1, 4])],
                [
                    nh.from_array(np.array([0, 1, 0, 1], np.int64), "pads"),
                    nh.from_array(np.array(0, np.float32), "value"),
                ],
            ),
            ir_version=8,
            opset_imports=[h.make_opsetid("", 18)],
        )
        feed = {"x": np.array([[-1, 1]], np.float32), "value": np.array(10, np.float32)}
        result = quantize(model, lambda: iter([feed]), POLICY)
        self.assertNotIn("y", result.audit["placement"]["shared_encodings"])
        self.assertGreater(float(run(result.model, feed)[0, 0]), 9.9)

    def test_dynamic_activation_parameter_is_not_recognized_as_constant(self):
        model = h.make_model(
            h.make_graph(
                [
                    h.make_node("Greater", ["x", "zero"], ["positive"]),
                    h.make_node("Mul", ["x", "slope"], ["negative"]),
                    h.make_node("Where", ["positive", "x", "negative"], ["y"]),
                ],
                "slope",
                [
                    h.make_tensor_value_info("x", 1, [1, 2]),
                    h.make_tensor_value_info("slope", 1, []),
                ],
                [h.make_tensor_value_info("y", 1, [1, 2])],
                [
                    nh.from_array(np.array(0, np.float32), "zero"),
                    nh.from_array(np.array(0.1, np.float32), "slope"),
                ],
            ),
            ir_version=8,
            opset_imports=[h.make_opsetid("", 18)],
        )
        self.assertNotIn("leaky_relu", recognize(model)["counts"])
        del model.graph.input[1]
        self.assertIn("leaky_relu", recognize(model)["counts"])

    def test_partition_preserves_optional_defaults(self):
        model = weighted("MatMul", "w")
        cut = extract(model, ["x", "w"], ["y"])
        for feed in (
            {"x": np.ones((1, 1), np.float32)},
            {"x": np.ones((1, 1), np.float32), "w": np.full((1, 1), 2, np.float32)},
        ):
            np.testing.assert_array_equal(run(model, feed), run(cut, feed))

    def test_partition_cannot_silently_freeze_an_omitted_input(self):
        with self.assertRaisesRegex(ValueError, "Unbound graph input/capture: w"):
            extract(weighted("MatMul", "w"), ["x"], ["y"])

    def test_renaming_optional_input_preserves_default(self):
        model = rename_input(weighted("MatMul", "w"), "w", "weight")
        default = {"x": np.ones((1, 1), np.float32)}
        np.testing.assert_array_equal(run(model, default), 1)
        np.testing.assert_array_equal(
            run(model, dict(default, weight=np.full((1, 1), 2, np.float32))), 2
        )

    def test_renaming_passthrough_input_keeps_a_valid_output(self):
        model = h.make_model(
            h.make_graph(
                [],
                "passthrough",
                [h.make_tensor_value_info("x", 1, [1])],
                [h.make_tensor_value_info("x", 1, [1])],
            ),
            ir_version=8,
            opset_imports=[h.make_opsetid("", 18)],
        )
        renamed = rename_input(model, "x", "images")
        np.testing.assert_array_equal(
            run(renamed, {"images": np.array([3], np.float32)}, "images"), [3]
        )

    def test_floor_preserves_runtime_initializer_override(self):
        model = h.make_model(
            h.make_graph(
                [h.make_node("Floor", ["x"], ["y"])],
                "floor",
                [h.make_tensor_value_info("x", 1, [1])],
                [h.make_tensor_value_info("y", 1, [1])],
                [nh.from_array(np.array([1.5], np.float32), "x")],
            ),
            ir_version=8,
            opset_imports=[h.make_opsetid("", 18)],
        )
        folded, report = fold_constant_floors(model)
        self.assertEqual([], report["changes"])
        for feed in ({}, {"x": np.array([3.7], np.float32)}):
            np.testing.assert_array_equal(run(model, feed), run(folded, feed))

    def test_floor_does_not_fold_an_unrelated_custom_function(self):
        function = h.make_function(
            "review",
            "Floor",
            ["x"],
            ["y"],
            [h.make_node("Neg", ["x"], ["y"])],
            [h.make_opsetid("", 18)],
        )
        model = h.make_model(
            h.make_graph(
                [h.make_node("Floor", ["x"], ["y"], domain="review")],
                "custom",
                [],
                [h.make_tensor_value_info("y", 1, [1])],
                [nh.from_array(np.array([1.5], np.float32), "x")],
            ),
            ir_version=8,
            opset_imports=[h.make_opsetid("", 18), h.make_opsetid("review", 1)],
            functions=[function],
        )
        onnx.checker.check_model(model, full_check=True)
        folded, report = fold_constant_floors(model)
        self.assertEqual([], report["changes"])
        np.testing.assert_array_equal(run(model, {}), run(folded, {}))

    @unittest.skipUnless(
        importlib.util.find_spec("torch"),
        "Torch is not installed",
    )
    def test_adaround_rejects_dynamic_bias_before_training(self):
        model = weighted("Conv", "b")
        feed = {"x": np.ones((1, 1, 1, 1), np.float32), "b": np.array([3], np.float32)}
        feeds = lambda: iter([feed])
        result = quantize(model, feeds, POLICY)
        with self.assertRaisesRegex(
            ValueError, "stored in graph.initializer and absent from graph.input.*'b'"
        ):
            apply_adaround(
                model,
                result,
                feeds,
                config=AdaroundConfig(steps=1, batch_size=1),
                ort=OrtConfig.cpu(),
            )

    @unittest.skipUnless(
        importlib.util.find_spec("torch"),
        "Torch is not installed",
    )
    def test_adaround_constant_bias_explains_initializer_storage_requirement(self):
        model = weighted("Conv", None)
        bias = model.graph.initializer.pop()
        model.graph.node.insert(0, h.make_node("Constant", [], ["b"], value=bias))
        feed = {"x": np.ones((1, 1, 1, 1), np.float32)}
        feeds = lambda: iter([feed])
        result = quantize(model, feeds, POLICY)
        np.testing.assert_allclose(run(result.model, feed), 1, atol=0.02)
        with self.assertRaisesRegex(
            ValueError, "materialize Constant outputs as initializers"
        ):
            apply_adaround(
                model,
                result,
                feeds,
                config=AdaroundConfig(steps=1, batch_size=1),
                ort=OrtConfig.cpu(),
            )

    @unittest.skipUnless(
        importlib.util.find_spec("torch"),
        "Torch is not installed",
    )
    def test_adaround_restores_determinism_warning_policy_after_exception(self):
        import torch
        from opennpu_quant.quant.adaround import _torch_policy

        enabled = torch.are_deterministic_algorithms_enabled()
        warning = torch.is_deterministic_algorithms_warn_only_enabled()
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
            with self.assertRaisesRegex(RuntimeError, "probe"):
                with _torch_policy(torch, "cpu"):
                    raise RuntimeError("probe")
            self.assertTrue(torch.are_deterministic_algorithms_enabled())
            self.assertTrue(torch.is_deterministic_algorithms_warn_only_enabled())
        finally:
            torch.use_deterministic_algorithms(enabled, warn_only=warning)
