from dataclasses import replace
from pathlib import Path
import copy
import tempfile
import unittest
import importlib.util
from unittest.mock import patch
import numpy as np
import onnx
from onnx import helper as h, numpy_helper as n
from opennpu_quant import (
    AdaroundConfig,
    QuantizationConfig,
    CalibrationConfig,
    OrtConfig,
    quantize,
    calibrate,
    apply_adaround,
)
from opennpu_quant.quant.adaround import frozen_identity, rounding_state, rounding_codes
from opennpu_quant.exceptions import BudgetError
from opennpu_quant.quant.parameters import verify_parameters
from tests.library_fixtures import toy_model, feeds
from tests.ort.test_pot_quantization import shared_graph, shared_feeds

SMALL = AdaroundConfig(steps=4, batch_size=2, window_samples=2, window_steps=2)
QCONFIG = QuantizationConfig(
    calibration=CalibrationConfig(),
    activation_symmetric=True,
    scope="all",
    weight_granularity="per_channel",
    activation_scale_policy="pot_ceil",
    weight_scale_policy="pot_ceil",
)


def group_conv():
    w = np.arange(36, dtype=np.float32).reshape(4, 1, 3, 3) / 33 - 0.4
    b = np.asarray([0.02, -0.1, 0.2, 0], np.float32)
    graph = h.make_graph(
        [
            h.make_node(
                "Conv",
                ["x", "w", "b"],
                ["y"],
                name="depthwise",
                group=2,
                pads=[1, 0, 2, 1],
                strides=[2, 1],
                dilations=[1, 2],
            )
        ],
        "group",
        [h.make_tensor_value_info("x", 1, [1, 2, 7, 8])],
        [h.make_tensor_value_info("y", 1, [1, 4, 4, 5])],
        [n.from_array(w, "w"), n.from_array(b, "b")],
    )
    return h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=10)


def two_layers(samples=6):
    """Gemm, Relu, Gemm with random parameters, and its random inputs."""
    rng = np.random.default_rng(5)
    model = h.make_model(
        h.make_graph(
            [
                h.make_node("Gemm", ["x", "w1", "b1"], ["hidden"], name="first"),
                h.make_node("Relu", ["hidden"], ["active"], name="relu"),
                h.make_node("Gemm", ["active", "w2", "b2"], ["y"], name="second"),
            ],
            "two_layers",
            [h.make_tensor_value_info("x", 1, [1, 8])],
            [h.make_tensor_value_info("y", 1, [1, 5])],
            [
                n.from_array(rng.normal(size=(8, 6)).astype(np.float32), "w1"),
                n.from_array(rng.normal(size=6).astype(np.float32), "b1"),
                n.from_array(rng.normal(size=(6, 5)).astype(np.float32), "w2"),
                n.from_array(rng.normal(size=5).astype(np.float32), "b2"),
            ],
        ),
        opset_imports=[h.make_opsetid("", 18)],
        ir_version=10,
    )
    return model, [rng.normal(size=(1, 8)).astype(np.float32) for _ in range(samples)]


def initializer(model, name):
    return n.to_array(next(v for v in model.graph.initializer if v.name == name))


def conv_feeds():
    for i in range(3):
        yield {
            "x": np.random.default_rng(i).normal(size=(1, 2, 7, 8)).astype(np.float32)
        }


@unittest.skipUnless(
    importlib.util.find_spec("torch"),
    "Torch is not installed",
)
class AdaroundTests(unittest.TestCase):
    def test_configuration_roundtrip_and_default_name(self):
        q = replace(QCONFIG, adaround=SMALL)
        self.assertEqual(q, QuantizationConfig.from_dict(q.to_dict()))
        self.assertIn("__adaround_", q.name)
        self.assertNotIn("adaround", QCONFIG.name)
        self.assertIsNone(QuantizationConfig.from_dict({"scope": "all"}).adaround)
        for options in (
            {"steps": 0},
            {"device": "magic"},
            {"learning_rate": float("nan")},
            {"warmup_fraction": 1},
            {"batch_size": True},
        ):
            with self.assertRaises(ValueError):
                AdaroundConfig(**options)

    def test_only_codes_change_and_public_inputs_untouched(self):
        model = toy_model()
        original = model.SerializeToString()
        rtn = quantize(model, feeds, config=QCONFIG, ort=OrtConfig.cpu())
        before = rtn.model.SerializeToString()
        audit = copy.deepcopy(rtn.audit)
        result = apply_adaround(model, rtn, feeds, config=SMALL, ort=OrtConfig.cpu())
        names = {row["encoded_weight"] for row in result.audit["adaround"]["layers"]}
        self.assertEqual(
            frozen_identity(rtn.model, names), frozen_identity(result.model, names)
        )
        self.assertEqual(original, model.SerializeToString())
        self.assertEqual(before, rtn.model.SerializeToString())
        self.assertEqual(audit, rtn.audit)
        self.assertEqual(rtn.range_identity, result.range_identity)
        verify_parameters(
            onnx.load_from_string(result.model.SerializeToString()), result.audit
        )
        self.assertEqual(0, result.audit["internal_qdq_count"])
        self.assertEqual(
            ["alpha"], result.audit["adaround"]["layers"][0]["gradient_parameters"]
        )
        from opennpu_quant.quant.engine import audit_runtime
        from opennpu_quant.ort.session import create_session

        with tempfile.TemporaryDirectory() as folder:
            a, b = Path(folder) / "a.onnx", Path(folder) / "b.onnx"
            onnx.save(result.model, a)
            session = create_session(a, OrtConfig.cpu(), optimized=b)
            del session
            self.assertTrue(
                audit_runtime(a, b, result.audit)["parameter_verification"]["passed"]
            )

    def test_rounding_integer_saturation_zero_and_gradients(self):
        import torch

        weights = np.array(
            [-1000, -128, -127.4, -1, 0, 0.2, 0.5, 1, 126.9, 127, 1000], np.float32
        )
        alpha, floor, scale, active = rounding_state(
            weights, np.float32(1), device="cpu"
        )
        soft = rounding_codes(alpha, floor, active, hard=False)
        soft.sum().backward()
        self.assertIsNotNone(alpha.grad)
        self.assertIsNone(floor.grad)
        self.assertIsNone(scale.grad)
        self.assertTrue(torch.all(alpha.grad[~active] == 0))
        hard = rounding_codes(alpha, floor, active, hard=True).detach().numpy()
        self.assertTrue(np.all(hard >= -128))
        self.assertTrue(np.all(hard <= 127))
        np.testing.assert_array_equal(hard[[1, 3, 4, 7, 9]], weights[[1, 3, 4, 7, 9]])
        alpha, fl, sc, ac = rounding_state(
            np.zeros(3, np.float32), np.float32(1), device="cpu"
        )
        self.assertFalse(ac.any())
        self.assertTrue((rounding_codes(alpha, fl, ac, hard=True) == 0).all())

    def test_rounding_starts_from_the_weights(self):
        # h(alpha) starts at the fractional part, so the soft codes start at w / s and
        # the hard codes at nearest rounding. Saturated choices are not trained.
        weights = np.random.default_rng(3).normal(size=500).astype(np.float32)
        scale = np.float32(0.05)
        alpha, floor, _, active = rounding_state(weights, scale, device="cpu")
        quotient = weights / scale
        self.assertTrue(active.all())
        soft = rounding_codes(alpha, floor, active, hard=False).detach().numpy()
        np.testing.assert_allclose(soft, quotient, rtol=0, atol=1e-4)
        hard = rounding_codes(alpha, floor, active, hard=True).numpy()
        fraction = quotient - np.floor(quotient)
        clear = np.abs(fraction - 0.5) > 1e-3
        np.testing.assert_array_equal(
            hard[clear], (np.floor(quotient) + (fraction >= 0.5))[clear]
        )
        saturated = np.asarray([200.3, -200.3, 127.5, -128.5, 126.5, -127.5])
        *_, active = rounding_state(saturated.astype(np.float32), 1, device="cpu")
        self.assertEqual([False] * 4 + [True] * 2, active.tolist())

    def test_regularizer_warmup_annealing_and_direction(self):
        import torch
        from opennpu_quant.quant.adaround import _regularizer

        config = AdaroundConfig(steps=100)
        start, last = 20, config.steps - 1
        self.assertEqual(start, config.steps * config.warmup_fraction)
        # |2h - 1| = 0.5 for h = 0.75 and h = 0.25, so each term is 1 - 0.5^beta.
        h = torch.tensor([0.75, 0.25])
        alpha = torch.logit((h + 0.1) / 1.2).requires_grad_(True)
        active = torch.tensor([True, True])

        def value(step):
            return float(_regularizer(alpha, active, step, config))

        self.assertEqual(0.0, value(start - 1))
        # beta goes from beta_start after the warm-up to beta_end at the last step.
        for step, beta in ((start, config.beta_start), (last, config.beta_end)):
            expected = 2 * config.regularization * (1 - 0.5**beta)
            self.assertAlmostEqual(expected, value(step), places=6)
        self.assertGreater(value(start), value(60))
        self.assertGreater(value(60), value(last))
        # Gradient descent moves h towards the nearer of floor (0) and floor + 1 (1).
        _regularizer(alpha, active, 60, config).backward()
        self.assertLess(alpha.grad[0], 0)
        self.assertGreater(alpha.grad[1], 0)

    def test_reconstruction_loss_sums_channels_and_averages_the_rest(self):
        import torch
        from opennpu_quant.quant.adaround import reconstruction_loss

        rng = np.random.default_rng(7)
        for op_type, shape, axis in (
            ("Conv", (2, 3, 4, 5), 1),
            ("Gemm", (2, 6), -1),
            ("MatMul", (2, 4, 6), -1),
        ):
            output, target = rng.normal(size=(2, *shape))
            node = h.make_node(op_type, ["x", "w"], ["y"])
            actual = reconstruction_loss(
                torch.tensor(output), torch.tensor(target), node
            )
            expected = np.square(output - target).sum(axis=axis).mean()
            self.assertAlmostEqual(expected, float(actual), places=10)

    def test_reconstruction_reads_the_student_and_targets_fp32(self):
        # Each layer reads its input from the QDQ model with the earlier layers already
        # optimized and is compared with the FP32 layer output. Recompute the recorded
        # errors (channel-sum squared error over the first window) with ORT.
        import onnxruntime

        model, data = two_layers()

        def inputs():
            return iter([{"x": x} for x in data])

        config = replace(SMALL, steps=6, window_samples=3)
        rtn = quantize(model, inputs, config=QCONFIG, ort=OrtConfig.cpu())
        result = apply_adaround(model, rtn, inputs, config=config, ort=OrtConfig.cpu())

        def values(graph, name):
            graph = copy.deepcopy(graph)
            del graph.graph.output[:]
            graph.graph.output.append(h.make_tensor_value_info(name, 1, None))
            options = onnxruntime.SessionOptions()
            options.graph_optimization_level = (
                onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
            )
            session = onnxruntime.InferenceSession(
                graph.SerializeToString(), options, providers=["CPUExecutionProvider"]
            )
            window = data[: config.window_samples]
            return np.stack([session.run(None, {"x": x})[0] for x in window])

        def error(output, target):
            difference = output.astype(np.float64) - target.astype(np.float64)
            return float(np.square(difference).sum(axis=-1).mean())

        layers = result.audit["adaround"]["layers"]
        self.assertEqual(["first", "second"], [row["name"] for row in layers])
        for row in layers:
            codes = row["encoded_weight"]
            dq = next(v for v in result.model.graph.node if v.input[0] == codes)
            node = next(v for v in result.model.graph.node if dq.output[0] in v.input)
            source = next(v for v in model.graph.node if v.name == row["name"])
            # The layer with its RTN codes, after the earlier layers' optimized codes.
            student = copy.deepcopy(result.model)
            initial = next(v for v in rtn.model.graph.initializer if v.name == codes)
            target = next(v for v in student.graph.initializer if v.name == codes)
            target.CopyFrom(initial)
            teacher = values(model, source.output[0])
            recorded = (
                row["initial_hard_reconstruction_error"],
                row["final_hard_reconstruction_error"],
            )
            recomputed = (
                error(values(student, node.output[0]), teacher),
                error(values(result.model, node.output[0]), teacher),
            )
            np.testing.assert_allclose(recorded, recomputed, rtol=1e-4)
            # The RTN output as target would give error 0, and FP32 layer inputs
            # (the FP32 graph with the RTN weights) another error.
            fp32_input = copy.deepcopy(model)
            weight = next(
                v for v in fp32_input.graph.initializer if v.name == source.input[1]
            )
            scale = n.to_array(
                next(v for v in rtn.model.graph.initializer if v.name == dq.input[1])
            )
            weight.CopyFrom(
                n.from_array(
                    n.to_array(initial).astype(np.float32) * scale, weight.name
                )
            )
            other = error(values(fp32_input, source.output[0]), teacher)
            self.assertGreater(recorded[0], 0)
            self.assertGreater(abs(other - recorded[0]), 1e-3 * recorded[0])

    def test_one_step_moves_each_rounding_logit_by_at_most_the_learning_rate(self):
        # Adam's first step changes each alpha by at most the learning rate, so only a
        # choice whose initial alpha is that close to zero can leave nearest rounding.
        model, data = two_layers()

        def inputs():
            return iter([{"x": x} for x in data])

        rtn = quantize(model, inputs, config=QCONFIG, ort=OrtConfig.cpu())
        config = replace(SMALL, steps=1)
        result = apply_adaround(model, rtn, inputs, config=config, ort=OrtConfig.cpu())
        for row in result.audit["adaround"]["layers"]:
            codes = row["encoded_weight"]
            dq = next(v for v in rtn.model.graph.node if v.input[0] == codes)
            # Per-channel scales of a Gemm weight without transB lie on its last axis.
            alpha, *_ = rounding_state(
                initializer(model, row["source_weight"]),
                initializer(rtn.model, dq.input[1]),
                device="cpu",
            )
            far = (alpha.detach().abs() > 1.01 * config.learning_rate).numpy()
            self.assertGreater(far.mean(), 0.9)
            np.testing.assert_array_equal(
                initializer(rtn.model, codes)[far],
                initializer(result.model, codes)[far],
            )

    def test_training_is_reproducible(self):
        model, data = two_layers(samples=8)

        def inputs():
            return iter([{"x": x} for x in data])

        rtn = quantize(model, inputs, config=QCONFIG, ort=OrtConfig.cpu())
        # A large learning rate changes codes within a few steps, so the minibatch
        # order matters; the same seed must still give the same codes.
        config = AdaroundConfig(
            steps=30,
            learning_rate=0.05,
            batch_size=2,
            window_samples=8,
            window_steps=30,
            device="cpu",
        )
        runs = [
            apply_adaround(model, rtn, inputs, config=config, ort=OrtConfig.cpu())
            for _ in range(2)
        ]
        self.assertGreater(
            sum(row["changed_codes"] for row in runs[0].audit["adaround"]["layers"]), 0
        )
        self.assertEqual(
            runs[0].model.SerializeToString(), runs[1].model.SerializeToString()
        )
        from opennpu_quant._io import object_hash
        from opennpu_quant.quant.bindings import capture_bindings
        from opennpu_quant.quant.engine import audit_runtime
        from opennpu_quant.ort.session import create_session

        final = runs[0]
        with tempfile.TemporaryDirectory() as folder:
            saved = Path(folder) / "trained.onnx"
            executed = Path(folder) / "executed.onnx"
            onnx.save(final.model, saved)
            evidence = capture_bindings(onnx.load(saved))
            self.assertEqual(evidence, final.audit["graph_bindings"])
            self.assertEqual(
                object_hash(evidence), final.audit["graph_binding_identity"]
            )
            self.assertEqual(capture_bindings(rtn.model), rtn.audit["graph_bindings"])
            self.assertNotEqual(
                evidence["constants"], rtn.audit["graph_bindings"]["constants"]
            )
            create_session(saved, OrtConfig.cpu(), optimized=executed)
            self.assertTrue(audit_runtime(saved, executed, final.audit)["passed"])
            # The RTN binding evidence is self-consistent, but the verifier binds
            # the hashes to the *trained* DQ operands and must reject it.
            stale = dict(
                final.audit,
                graph_bindings=rtn.audit["graph_bindings"],
                graph_binding_identity=rtn.audit["graph_binding_identity"],
            )
            with self.assertRaisesRegex(ValueError, "AdaRound final weight binding"):
                verify_parameters(saved, stale)
            with self.assertRaisesRegex(ValueError, "AdaRound final weight binding"):
                audit_runtime(saved, executed, stale)
            del stale["adaround"]
            with self.assertRaisesRegex(
                ValueError, "Missing AdaRound final weight evidence"
            ):
                verify_parameters(saved, stale)
            with self.assertRaisesRegex(
                ValueError, "Missing AdaRound final weight evidence"
            ):
                audit_runtime(saved, executed, stale)

    def test_each_layer_reads_window_samples_in_order_from_the_first(self):
        # A layer loads window_samples new samples every window_steps steps, starting
        # again from the first sample, so fewer steps also use fewer distinct samples.
        from opennpu_quant.quant import adaround as module

        model, data = two_layers(samples=40)

        def inputs():
            return iter([{"x": x} for x in data])

        rtn = quantize(model, inputs, config=QCONFIG, ort=OrtConfig.cpu())
        original = module._Replay.next
        for steps, seen in ((9, 8), (20, 16), (60, 40)):
            reads = []

            def recorded(replay):
                value = original(replay)
                if "test_reads" not in vars(replay):
                    replay.test_reads = []
                    reads.append(replay.test_reads)
                replay.test_reads.append(replay.index - 1)
                return value

            config = replace(SMALL, steps=steps, window_samples=4, window_steps=5)
            with (
                self.subTest(steps=steps),
                patch.object(module._Replay, "next", recorded),
            ):
                result = apply_adaround(
                    model, rtn, inputs, config=config, ort=OrtConfig.cpu()
                )
                self.assertEqual(
                    [seen, seen],
                    [
                        row["reconstruction_samples_seen"]
                        for row in result.audit["adaround"]["layers"]
                    ],
                )
                # Per layer: the training replay, one window per window_steps, and the
                # first window again for the final error. 60 steps wrap past sample 39.
                windows = -(-steps // 5)
                self.assertEqual(
                    [4, 4, 4 * windows, 4 * windows], sorted(map(len, reads))
                )
                for sequence in reads:
                    self.assertEqual([i % 40 for i in range(len(sequence))], sequence)

    def test_group_conv_stride_dilation_asymmetric_padding(self):
        q = quantize(group_conv(), conv_feeds, config=QCONFIG, ort=OrtConfig.cpu())
        result = apply_adaround(
            group_conv(), q, conv_feeds, config=SMALL, ort=OrtConfig.cpu()
        )
        row = result.audit["adaround"]["layers"][0]
        self.assertEqual(0, row["axis"])
        self.assertGreater(row["parity_samples"], 0)

    def test_sparse_operand_in_the_teacher_and_student_prefix(self):
        from opennpu_quant.quant.adaround import _prefix
        from opennpu_quant.ort.session import create_session

        model = toy_model()
        offset = h.make_sparse_tensor(
            n.from_array(np.array([0.25, -0.5], np.float32), "offset"),
            n.from_array(np.array([0, 2], np.int64)),
            [4],
        )
        model.graph.sparse_initializer.append(offset)
        model.graph.node[0].input[0] = "features"
        model.graph.node.insert(0, h.make_node("Add", ["x", "offset"], ["features"]))
        feed = next(feeds())
        features = create_session(_prefix(model, ["features"]), OrtConfig.cpu()).run(
            None, feed
        )[0]
        np.testing.assert_array_equal(
            features, feed["x"] + np.array([0.25, 0, -0.5, 0], np.float32)
        )
        for mode in ("legacy", "groups"):
            with self.subTest(sharing=mode):
                rtn = quantize(
                    model, feeds, config=replace(QCONFIG, quantizer_sharing=mode)
                )
                final = apply_adaround(model, rtn, feeds, config=SMALL)
                self.assertEqual(len(final.audit["adaround"]["layers"]), 1)
                self.assertTrue(verify_parameters(final.model, final.audit)["passed"])

    def test_matmul_audit_distinguishes_a_literal_from_an_overridable_default(self):
        model = shared_graph()
        default = n.from_array(np.ones((3, 2), np.float32), "dynamic")
        literal = n.from_array(np.ones((4, 2), np.float32))
        model.graph.initializer.append(default)
        model.graph.node.extend(
            [
                h.make_node("Constant", [], ["literal"], value=literal),
                h.make_node(
                    "MatMul", ["x", "literal"], ["from_literal"], name="literal_mm"
                ),
            ]
        )
        model.graph.output.append(h.make_tensor_value_info("from_literal", 1, [1, 2]))
        rtn = quantize(model, shared_feeds, config=QCONFIG)
        result = apply_adaround(model, rtn, shared_feeds, config=SMALL)
        self.assertEqual(
            [r["name"] for r in result.audit["adaround"]["dynamic_matmul"]], ["dynamic"]
        )

    def test_gemm_axes_constant_and_dynamic_matmul(self):
        q = quantize(shared_graph(), shared_feeds, config=QCONFIG, ort=OrtConfig.cpu())
        result = apply_adaround(
            shared_graph(), q, shared_feeds, config=SMALL, ort=OrtConfig.cpu()
        )
        self.assertEqual(
            [1, 0, 1], [r["axis"] for r in result.audit["adaround"]["layers"]]
        )
        self.assertEqual(1, len(result.audit["adaround"]["dynamic_matmul"]))
        verify_parameters(result.model, result.audit)

    def test_gemm_transposed_input_batch_axis(self):
        model = toy_model()
        model.graph.node[0].attribute.append(h.make_attribute("transA", 1))
        model.graph.input[0].CopyFrom(h.make_tensor_value_info("x", 1, [4, 1]))

        def transposed():
            for item in feeds():
                yield {"x": item["x"].T.copy()}

        q = quantize(model, transposed, config=QCONFIG, ort=OrtConfig.cpu())
        result = apply_adaround(model, q, transposed, config=SMALL, ort=OrtConfig.cpu())
        self.assertEqual(1, len(result.audit["adaround"]["layers"]))

    def test_factory_required_and_replay_tamper_detected(self):
        model = toy_model()
        stats = calibrate(model, feeds, config=CalibrationConfig(), ort=OrtConfig.cpu())
        with self.assertRaisesRegex(ValueError, "reconstruction_feeds"):
            quantize(
                model,
                stats,
                config=replace(QCONFIG, adaround=SMALL),
                ort=OrtConfig.cpu(),
            )
        count = [0]

        def changing():
            count[0] += 1
            for row in feeds():
                yield {"x": row["x"] + np.float32(count[0])}

        q = quantize(model, stats, config=QCONFIG, ort=OrtConfig.cpu())
        with self.assertRaisesRegex(ValueError, "replay changed"):
            apply_adaround(model, q, changing, config=SMALL, ort=OrtConfig.cpu())

    def test_cached_codes_must_preserve_integer_points(self):
        from opennpu_quant.quant.adaround import validate_hard_codes

        weights = np.asarray([0.5, 0.6, -1000], np.float32)
        validate_hard_codes(weights, np.float32(0.5), np.asarray([1, 2, -128], np.int8))
        for codes in ([2, 2, -128], [1, 3, -128], [1, 2, -127]):
            with self.assertRaisesRegex(ValueError, "floor/ceil"):
                validate_hard_codes(
                    weights, np.float32(0.5), np.asarray(codes, np.int8)
                )

    def test_checkpoint_resume_and_tamper(self):
        model = toy_model()
        training = replace(SMALL, steps=12, learning_rate=0.1)
        q = quantize(model, feeds, config=QCONFIG, ort=OrtConfig.cpu())
        with tempfile.TemporaryDirectory() as folder:
            a = apply_adaround(
                model,
                q,
                feeds,
                config=training,
                ort=OrtConfig.cpu(),
                checkpoint_dir=folder,
            )
            self.assertGreater(a.audit["adaround"]["changed_codes"], 0)
            with patch(
                "opennpu_quant.quant.adaround._fit_layer",
                side_effect=AssertionError("must reuse"),
            ):
                b = apply_adaround(
                    model,
                    q,
                    feeds,
                    config=training,
                    ort=OrtConfig.cpu(),
                    checkpoint_dir=folder,
                )
            self.assertEqual(a.model.SerializeToString(), b.model.SerializeToString())
            from opennpu_quant.quant.bindings import capture_bindings
            from opennpu_quant._io import object_hash, read_json

            evidence = capture_bindings(b.model)
            self.assertEqual(evidence, b.audit["graph_bindings"])
            self.assertEqual(object_hash(evidence), b.audit["graph_binding_identity"])

            path = (
                Path(folder) / read_json(Path(folder) / "completed.json")["codes_file"]
            )
            path.write_bytes(path.read_bytes() + b"modified")
            with self.assertRaisesRegex(ValueError, "checkpoint was modified"):
                apply_adaround(
                    model,
                    q,
                    feeds,
                    config=training,
                    ort=OrtConfig.cpu(),
                    checkpoint_dir=folder,
                )

    def test_nonfinite_and_window_budget(self):
        q = quantize(toy_model(), feeds, config=QCONFIG, ort=OrtConfig.cpu())

        def bad():
            yield {"x": np.full((1, 4), np.nan, np.float32)}

        with self.assertRaisesRegex(ValueError, "nonfinite"):
            apply_adaround(toy_model(), q, bad, config=SMALL, ort=OrtConfig.cpu())
        with self.assertRaises(BudgetError):
            apply_adaround(
                toy_model(),
                q,
                feeds,
                config=replace(SMALL, window_bytes=1),
                ort=OrtConfig.cpu(),
            )

    def test_encoded_shared_weight_rejected(self):
        model = toy_model()
        q = quantize(model, feeds, config=QCONFIG, ort=OrtConfig.cpu())
        shared = onnx.load_from_string(q.model.SerializeToString())
        shared.graph.node.append(
            h.make_node("Identity", ["__matrix_w0_dq"], ["shared"], name="extra")
        )
        q = replace(q, model=shared)
        with self.assertRaisesRegex(ValueError, "Shared encoded"):
            apply_adaround(model, q, feeds, config=SMALL, ort=OrtConfig.cpu())

    def test_quantize_feed_api_equals_explicit(self):
        model = toy_model()
        rtn = quantize(model, feeds, config=QCONFIG, ort=OrtConfig.cpu())
        a = apply_adaround(model, rtn, feeds, config=SMALL, ort=OrtConfig.cpu())
        b = quantize(
            model, feeds, config=replace(QCONFIG, adaround=SMALL), ort=OrtConfig.cpu()
        )
        self.assertEqual(a.model.SerializeToString(), b.model.SerializeToString())

    def test_conv_with_empty_optional_bias_name(self):
        rng = np.random.default_rng(0)
        model = h.make_model(
            h.make_graph(
                [h.make_node("Conv", ["x", "w", ""], ["y"], name="conv")],
                "empty_bias",
                [h.make_tensor_value_info("x", 1, [1, 2, 4, 4])],
                [h.make_tensor_value_info("y", 1, [1, 3, 4, 4])],
                [n.from_array(rng.normal(size=(3, 2, 1, 1)).astype(np.float32), "w")],
            ),
            opset_imports=[h.make_opsetid("", 18)],
            ir_version=10,
        )
        data = [rng.normal(size=(1, 2, 4, 4)).astype(np.float32) for _ in range(4)]

        def inputs():
            return iter([{"x": x} for x in data])

        rtn = quantize(model, inputs, config=QCONFIG, ort=OrtConfig.cpu())
        optimized = apply_adaround(
            model, rtn, inputs, config=SMALL, ort=OrtConfig.cpu()
        )
        self.assertEqual(rtn.range_identity, optimized.range_identity)

    def test_cuda_request_without_cuda_torch_fails_before_any_work(self):
        cuda = replace(SMALL, device="cuda")
        with patch("torch.cuda.is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "CUDA Torch is unavailable"):
                apply_adaround(None, None, None, config=cuda, ort=OrtConfig.cpu())


@unittest.skipUnless(
    importlib.util.find_spec("torch"),
    "Torch is not installed",
)
class AdaroundRestartTests(unittest.TestCase):
    def test_only_completed_prefix_is_reused_after_interrupt(self):
        model = toy_model()
        # Append a second independent constant projection after the protected activation.
        model.graph.initializer.append(
            n.from_array(np.eye(6, dtype=np.float32) * 0.3, "w2")
        )
        model.graph.node.append(
            h.make_node("MatMul", ["logits", "w2"], ["final"], name="second")
        )
        model.graph.output[0].CopyFrom(h.make_tensor_value_info("final", 1, [1, 6]))
        rtn = quantize(model, feeds, config=QCONFIG, ort=OrtConfig.cpu())
        from opennpu_quant.quant import adaround as implementation

        original_fit = implementation._fit_layer
        attempts = []

        def interrupted(row, *args, **kwargs):
            attempts.append(row["index"])
            if len(attempts) == 2:
                raise KeyboardInterrupt("simulated interruption")
            return original_fit(row, *args, **kwargs)

        with tempfile.TemporaryDirectory() as folder:
            with patch.object(implementation, "_fit_layer", side_effect=interrupted):
                with self.assertRaises(KeyboardInterrupt):
                    apply_adaround(
                        model,
                        rtn,
                        feeds,
                        config=SMALL,
                        ort=OrtConfig.cpu(),
                        checkpoint_dir=folder,
                    )
            resumed_nodes = []

            def observed(row, *args, **kwargs):
                resumed_nodes.append(row["index"])
                return original_fit(row, *args, **kwargs)

            with patch.object(implementation, "_fit_layer", side_effect=observed):
                resumed = apply_adaround(
                    model,
                    rtn,
                    feeds,
                    config=SMALL,
                    ort=OrtConfig.cpu(),
                    checkpoint_dir=folder,
                )
            uninterrupted = apply_adaround(
                model, rtn, feeds, config=SMALL, ort=OrtConfig.cpu()
            )
            self.assertEqual([3], resumed_nodes)
            self.assertEqual(
                uninterrupted.model.SerializeToString(),
                resumed.model.SerializeToString(),
            )


if __name__ == "__main__":
    unittest.main()
