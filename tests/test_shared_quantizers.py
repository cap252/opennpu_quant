"""Shared observers, whole-group branch safety and actual shared ONNX parameters."""

import copy
import importlib.util
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh

from opennpu_quant import (
    CalibrationConfig,
    OrtConfig,
    QuantizationConfig,
    Scheme,
    calibrate,
    quantize,
)
from opennpu_quant.quant import calibration as calibration_api
from opennpu_quant.quant.calibration import collection_plan
from opennpu_quant.quant.engine import infer_model
from opennpu_quant.quant.groups import merge_constraints
from opennpu_quant.quant.parameters import parameter_identity, verify_parameters
from opennpu_quant.quant.storage import save_statistics, read_statistics, statistics_key
from opennpu_quant.ort.session import create_session
from opennpu_quant.results import normalize_scheme, scheme_label
from tests.test_qdq_placement import network


def config(**kwargs):
    return QuantizationConfig(
        quantizer_sharing="groups",
        calibration=CalibrationConfig(histogram_bins=128),
        **kwargs,
    )


def model(nodes, inputs, outputs, inits=()):
    return h.make_model(
        h.make_graph(
            nodes,
            "groups",
            [h.make_tensor_value_info(n, 1, s) for n, s in inputs],
            [h.make_tensor_value_info(n, 1, s) for n, s in outputs],
            list(inits),
        ),
        ir_version=8,
        opset_imports=[h.make_opsetid("", 17)],
    )


def concat_network():
    return model(
        [
            h.make_node("Transpose", ["a"], ["t1"], perm=[0, 2, 1]),
            h.make_node("Transpose", ["t1"], ["t2"], perm=[0, 2, 1]),
            h.make_node("Concat", ["t2", "b"], ["y"], axis=1),
        ],
        [("a", [1, 2, 2]), ("b", [1, 2, 2])],
        [("y", [1, 4, 2])],
    )


def feeds():
    return iter(
        [
            dict(
                a=np.array([[[-4, -1], [0, 2]]], np.float32),
                b=np.array([[[3, 5], [7, 9]]], np.float32),
            )
        ]
    )


def plan(m, c=None):
    return collection_plan(infer_model(m), c or config())[2]


def binding(p, name):
    return next(b for b in p["boundaries"] if b["id"] == "tensor:" + name)


class SharedQuantizers(unittest.TestCase):
    def test_policy_serialization_and_labels(self):
        c = config()
        self.assertEqual(QuantizationConfig.from_dict(c.to_dict()), c)
        self.assertEqual(
            Scheme.from_dict(
                Scheme(quantizer_sharing="groups").to_dict()
            ).quantizer_sharing,
            "groups",
        )
        self.assertNotIn("quantizer_sharing", QuantizationConfig().scheme())
        self.assertNotIn("quantizer_sharing", Scheme().to_dict())
        self.assertIn("shared_quantizers", scheme_label(normalize_scheme(c.to_dict())))
        for kwargs in (
            {"quantizer_sharing": "bad"},
            {"quantizer_sharing": "groups", "placement": "independent"},
            {"quantizer_sharing": "groups", "fuse_activations": True},
        ):
            with self.assertRaises(ValueError):
                QuantizationConfig(**kwargs)

    def test_merge_partial_constraints_and_reject_conflicts(self):
        self.assertEqual(
            merge_constraints({"minimum": 0.0}, {"maximum": 6.0}),
            {"minimum": 0.0, "maximum": 6.0},
        )
        for a, b in [
            ({"minimum": 0}, {"minimum": -1}),
            ({"maximum": 6}, {"maximum": 1}),
            ({"minimum": 2}, {}),
            ({"minimum": 0}, {"maximum": 0}),
        ]:
            with self.assertRaises(ValueError):
                merge_constraints(a, b)

    def test_upstream_moves_use_one_joint_observer_and_parameters(self):
        m, c = concat_network(), config()
        original = m.SerializeToString()
        stats = calibrate(m, feeds, config=c)
        p = stats.quantizer_plan
        self.assertEqual(len(p["groups"]), 1)
        g = p["groups"][0]
        self.assertEqual(g["observers"], ["t2", "b"])
        self.assertEqual(stats.histograms.rows[g["id"]]["count"], 8)
        self.assertEqual(stats.histograms.rows[g["id"]]["images"], 2)
        self.assertEqual(stats.minmax[g["id"]], {"lowest": -4, "highest": 9})
        result = quantize(m, stats, config=c)
        onnx.checker.check_model(result.model, full_check=True)
        qdq = [
            n
            for n in result.model.graph.node
            if n.op_type in ("QuantizeLinear", "DequantizeLinear")
        ]
        self.assertEqual(len({tuple(n.input[1:3]) for n in qdq}), 1)
        self.assertEqual(m.SerializeToString(), original)
        self.assertTrue(verify_parameters(result.model, result.audit)["passed"])
        self.assertTrue(
            np.isfinite(
                create_session(result.model, OrtConfig.cpu()).run(None, next(feeds()))[
                    0
                ]
            ).all()
        )

    def test_split_sibling_graph_output_blocks_upstream_group(self):
        m = model(
            [
                h.make_node("Split", ["a", "sizes"], ["left", "right"], axis=1),
                h.make_node("Identity", ["left"], ["path"]),
                h.make_node("Concat", ["path", "b"], ["y"], axis=1),
            ],
            [("a", [1, 4]), ("b", [1, 2])],
            [("y", [1, 4]), ("right", [1, 2])],
            [nh.from_array(np.array([2, 2], np.int64), "sizes")],
        )
        p = plan(m)
        self.assertEqual(binding(p, "a")["group"], binding(p, "right")["group"])
        self.assertNotEqual(binding(p, "a")["group"], binding(p, "y")["group"])
        self.assertTrue(any(d.get("reason") == "graph_output" for d in p["decisions"]))

    def test_split_sibling_other_consumer_blocks_upstream_group(self):
        m = model(
            [
                h.make_node("Split", ["a", "sizes"], ["left", "right"], axis=1),
                h.make_node("Add", ["right", "b"], ["other"]),
                h.make_node("Concat", ["left", "b"], ["y"], axis=1),
            ],
            [("a", [1, 4]), ("b", [1, 2])],
            [("y", [1, 4]), ("other", [1, 2])],
            [nh.from_array(np.array([2, 2], np.int64), "sizes")],
        )
        p = plan(m)
        self.assertNotEqual(binding(p, "a")["group"], binding(p, "y")["group"])
        self.assertTrue(
            any(d.get("reason") == "other_end_consumer" for d in p["decisions"])
        )

    def test_protected_raw_reader_blocks_group(self):
        m = model(
            [
                h.make_node("Sigmoid", ["a"], ["s"]),
                h.make_node("Mul", ["a", "s"], ["swish"]),
                h.make_node("Concat", ["s", "b"], ["y"], axis=1),
            ],
            [("a", [1, 2]), ("b", [1, 2])],
            [("y", [1, 4]), ("swish", [1, 2])],
        )
        p = plan(m)
        self.assertNotEqual(binding(p, "s")["group"], binding(p, "y")["group"])
        self.assertTrue(
            any(
                d.get("reason") == "raw_or_other_quantizer_consumer"
                for d in p["decisions"]
            )
        )

    def test_average_pool_is_not_safe_upstream(self):
        m = model(
            [
                h.make_node("AveragePool", ["a"], ["pooled"], kernel_shape=[2, 2]),
                h.make_node("Concat", ["pooled", "b"], ["y"], axis=1),
            ],
            [("a", [1, 1, 2, 2]), ("b", [1, 1, 1, 1])],
            [("y", [1, 2, 1, 1])],
        )
        p = plan(m)
        self.assertEqual(binding(p, "a")["group"], binding(p, "pooled")["group"])
        self.assertNotEqual(binding(p, "a")["group"], binding(p, "y")["group"])
        self.assertTrue(
            any(d.get("reason") == "non_upstream_operator" for d in p["decisions"])
        )

    def test_clip_bounds_clamp_the_calibrated_range(self):
        x = np.linspace(-3.0, 5.0, 16, dtype=np.float32).reshape(1, 1, 4, 4)
        for low, high, expected in (
            (-65504.0, 65504.0, [-3.0, 5.0]),
            (0.0, 100.0, [0.0, 5.0]),
            (0.0, 4.0, [0.0, 4.0]),
        ):
            with self.subTest(bounds=(low, high)):
                m = model(
                    [h.make_node("Clip", ["a", "low", "high"], ["y"])],
                    [("a", [1, 1, 4, 4])],
                    [("y", [1, 1, 4, 4])],
                    [
                        nh.from_array(np.float32(low), "low"),
                        nh.from_array(np.float32(high), "high"),
                    ],
                )
                result = quantize(m, lambda: iter([{"a": x}]), config=config())
                rows = [
                    row["selected_range"]
                    for row in result.audit["scale_audit"]["activations"]
                    if row["source_tensor"] == "y"
                ]
                self.assertTrue(rows)
                for selected in rows:
                    self.assertEqual(expected, selected)

    def test_activation_private_boundary_constraints_bias_and_leaky_exclusion(self):
        m, c = network(), config()
        rng = np.random.default_rng(123)
        samples = [
            {"images": rng.standard_normal((1, 3, 8, 8)).astype(np.float32)}
            for _ in range(2)
        ]
        for scale in ("float", "pot_ceil"):
            for symmetric in (False, True):
                q = replace(
                    c,
                    activation_scale_policy=scale,
                    weight_scale_policy=scale,
                    activation_symmetric=symmetric,
                )
                result = quantize(m, lambda: iter(samples), config=q)
                self.assertTrue(verify_parameters(result.model, result.audit)["passed"])
                nodes = {n.name: n for n in result.model.graph.node}
                producer = {o: n for n in result.model.graph.node for o in n.output}
                for name in ("relu1", "relu6", "relu4"):
                    node = nodes[name]
                    before = producer[node.input[0]]
                    after = next(
                        n
                        for n in result.model.graph.node
                        if n.op_type == "QuantizeLinear"
                        and n.input[0] == node.output[0]
                    )
                    self.assertEqual(list(before.input[1:3]), list(after.input[1:3]))
                node = nodes["leaky"]
                before = producer[node.input[0]]
                after = next(
                    n
                    for n in result.model.graph.node
                    if n.op_type == "QuantizeLinear" and n.input[0] == node.output[0]
                )
                self.assertNotEqual(list(before.input[1:3]), list(after.input[1:3]))
                # Fanout c4 -> Add retains its own boundary rather than Relu's.
                self.assertNotEqual(nodes["merge"].input[1], nodes["relu4"].input[0])
                clip_group = next(
                    g
                    for g in result.audit["quantizer_groups"]["groups"]
                    if "edge:4:0" in g["members"]
                )
                self.assertEqual(
                    clip_group["constraints"], {"minimum": 0.0, "maximum": 6.0}
                )
                # The bounds clamp the calibrated range rather than replace it.
                for row in result.audit["scale_audit"]["activations"]:
                    if row["quantizer_group"] == clip_group["id"]:
                        low, high = row["selected_range"]
                        self.assertEqual(0.0, low)
                        self.assertTrue(0.0 < high <= 6.0)

    def test_group_cache_validation_and_policy_identity(self):
        m, c = concat_network(), config()
        old = calibrate(m, feeds, config=c.calibration)
        with self.assertRaisesRegex(ValueError, "quantizer group plan"):
            quantize(m, old, config=c)
        stats = calibrate(m, feeds, config=c)
        altered = copy.deepcopy(stats)
        altered.quantizer_plan["groups"][0]["observers"].pop()
        with self.assertRaisesRegex(ValueError, "quantizer group plan"):
            quantize(m, altered, config=c)
        with self.assertRaisesRegex(ValueError, "quantizer group plan"):
            quantize(m, stats, config=replace(c, activation_symmetric=True))
        with tempfile.TemporaryDirectory() as directory:
            save_statistics(stats, directory)
            restored = read_statistics(directory, m, config=c, ort=OrtConfig.cpu())
            self.assertEqual(restored.statistics_identity, stats.statistics_identity)
            self.assertEqual(
                quantize(m, stats, config=c).model.SerializeToString(),
                quantize(m, restored, config=c).model.SerializeToString(),
            )
        key = lambda p: statistics_key(
            stats.model_identity,
            stats.samples_identity,
            128,
            OrtConfig.cpu(),
            quantizer_plan=p,
        )
        self.assertNotEqual(key(None), key(stats.quantizer_plan))

    def test_equal_parameter_copies_are_not_shared(self):
        result = quantize(concat_network(), feeds, config=config())
        changed = copy.deepcopy(result.model)
        q = next(n for n in changed.graph.node if n.op_type == "QuantizeLinear")
        t = next(t for t in changed.graph.initializer if t.name == q.input[1])
        clone = copy.deepcopy(t)
        clone.name = "copied_scale"
        changed.graph.initializer.append(clone)
        q.input[1] = clone.name
        # Numerical parameter hash alone cannot detect loss of initializer sharing.
        self.assertEqual(
            parameter_identity(changed), result.audit["parameter_identity"]
        )
        with self.assertRaisesRegex(ValueError, "one scale"):
            verify_parameters(changed, result.audit)

    def test_repeated_concat_input_observation_has_correct_multiplicity(self):
        m = model(
            [h.make_node("Concat", ["a", "a"], ["y"], axis=1)],
            [("a", [1, 2])],
            [("y", [1, 4])],
        )
        stats = calibrate(
            m, lambda: iter([{"a": np.array([[1, 2]], np.float32)}]), config=config()
        )
        group = stats.quantizer_plan["groups"][0]
        self.assertEqual(group["observers"], ["a", "a"])
        self.assertEqual(stats.histograms.rows[group["id"]]["count"], 4)

    def test_replay_order_and_count_are_still_checked(self):
        turn = 0

        def changed():
            nonlocal turn
            turn += 1
            return iter(
                [
                    {
                        "a": np.ones((1, 2, 2), np.float32) * turn,
                        "b": np.ones((1, 2, 2), np.float32),
                    }
                ]
            )

        with self.assertRaisesRegex(ValueError, "replay changed"):
            calibrate(concat_network(), changed, config=config())

    def test_concat_chain_plan_is_deterministic(self):
        m = model(
            [
                h.make_node("Concat", ["a", "b"], ["first"], axis=1),
                h.make_node("Identity", ["first"], ["path"]),
                h.make_node("Concat", ["path", "c"], ["y"], axis=1),
            ],
            [("a", [1, 2]), ("b", [1, 2]), ("c", [1, 2])],
            [("y", [1, 6])],
        )
        p = plan(m)
        self.assertEqual(len(p["groups"]), 1)
        self.assertEqual(p["groups"][0]["observers"], ["path", "c"])
        self.assertEqual(
            json.dumps(p, sort_keys=True), json.dumps(plan(m), sort_keys=True)
        )

    def test_consecutive_activations_keep_both_real_boundaries(self):
        m = model(
            [
                h.make_node("Relu", ["a"], ["r"], name="first"),
                h.make_node("Clip", ["r", "zero", "six"], ["y"], name="second"),
            ],
            [("a", [1, 4])],
            [("y", [1, 4])],
            [
                nh.from_array(np.array(0, np.float32), "zero"),
                nh.from_array(np.array(6, np.float32), "six"),
            ],
        )
        result = quantize(
            m,
            lambda: iter([{"a": np.array([[-2, 1, 5, 9]], np.float32)}]),
            config=config(),
        )
        producer = {v: n for n in result.model.graph.node for v in n.output}
        second = next(n for n in result.model.graph.node if n.name == "second")
        second_input_q = producer[producer[second.input[0]].input[0]]
        first_output_dq = producer[second_input_q.input[0]]
        self.assertEqual(first_output_dq.op_type, "DequantizeLinear")
        first = next(n for n in result.model.graph.node if n.name == "first")
        first_input_dq = producer[first.input[0]]
        self.assertEqual(
            list(first_input_dq.input[1:3]), list(first_output_dq.input[1:3])
        )
        onnx.checker.check_model(result.model, full_check=True)

    def test_common_and_conflicting_activation_constraints_at_concat(self):
        for upper in (None, 6.0):
            second = (
                h.make_node("Relu", ["b"], ["rb"])
                if upper is None
                else h.make_node("Clip", ["b", "zero", "six"], ["rb"])
            )
            m = model(
                [
                    h.make_node("Relu", ["a"], ["ra"]),
                    second,
                    h.make_node("Concat", ["ra", "rb"], ["y"], axis=1),
                ],
                [("a", [1, 2]), ("b", [1, 2])],
                [("y", [1, 4])],
                []
                if upper is None
                else [
                    nh.from_array(np.array(0, np.float32), "zero"),
                    nh.from_array(np.array(6, np.float32), "six"),
                ],
            )
            p = plan(m)
            if upper is None:
                self.assertEqual(binding(p, "ra")["group"], binding(p, "y")["group"])
                self.assertEqual(len(p["groups"]), 1)
                self.assertEqual(p["groups"][0]["constraints"], {"minimum": 0.0})
            else:
                self.assertNotEqual(binding(p, "ra")["group"], binding(p, "y")["group"])
                self.assertNotEqual(binding(p, "rb")["group"], binding(p, "y")["group"])
                self.assertTrue(
                    any(
                        d.get("reason") == "range_constraint_conflict"
                        for d in p["decisions"]
                    )
                )

    def test_dynamic_clip_is_not_silently_shared(self):
        m = model(
            [h.make_node("Clip", ["a", "limit"], ["y"])],
            [("a", [1, 2]), ("limit", [])],
            [("y", [1, 2])],
        )
        p = plan(m)
        self.assertNotEqual(binding(p, "a")["group"], binding(p, "y")["group"])
        self.assertTrue(
            any(
                d.get("reason") == "unsupported_or_dynamic_clip_bounds"
                for d in p["decisions"]
            )
        )

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Torch is not installed")
    def test_adaround_preserves_group_parameters(self):
        from opennpu_quant import AdaroundConfig, apply_adaround
        from tests.library_fixtures import toy_model, feeds as toy_feeds

        m = toy_model()
        result = quantize(m, toy_feeds, config=config())
        tuned = apply_adaround(
            m,
            result,
            toy_feeds,
            AdaroundConfig(
                steps=2, batch_size=1, window_samples=2, window_steps=1, device="cpu"
            ),
        )
        self.assertEqual(
            result.audit["quantizer_groups"], tuned.audit["quantizer_groups"]
        )
        self.assertEqual(result.range_identity, tuned.range_identity)
        self.assertTrue(verify_parameters(tuned.model, tuned.audit)["passed"])

    def test_runner_reuses_group_plan_across_conditions_and_validates_disk_statistics(
        self,
    ):
        from unittest.mock import patch
        from opennpu_quant import runner
        from opennpu_quant.quant import groups
        from tests.test_result_reliability import fixture

        with tempfile.TemporaryDirectory() as directory:
            paths, c = fixture(Path(directory))
            c["schemes"]["pot"].update(
                quantizer_sharing="groups", placement="npu", fuse_activations=False
            )
            c["schemes"]["second"] = dict(c["schemes"]["pot"], percentile=99.0)
            c["conditions"]["pot_second"] = dict(scheme="second", adaround=False)
            c["schemes"]["signed"] = dict(
                c["schemes"]["pot"], activation_symmetric=True, percentile=99.0
            )
            c["conditions"]["signed_rtn"] = dict(scheme="signed")
            for policy in ("cold", "disk"):
                with (
                    self.subTest(policy=policy),
                    patch.object(
                        groups, "build_group_plan", wraps=groups.build_group_plan
                    ) as build,
                    patch.object(
                        calibration_api,
                        "_collect_planned",
                        wraps=calibration_api._collect_planned,
                    ) as collect,
                ):
                    c["name"] = policy
                    runner.run(c, paths, formats="json")
                    self.assertEqual(build.call_count, 2)
                    self.assertEqual(collect.call_count, 2 if policy == "cold" else 0)

    def test_runner_recollects_distinct_group_policies(self):
        from unittest.mock import patch
        from opennpu_quant import runner
        from tests.test_result_reliability import fixture
        from opennpu_quant._io import read_json

        with tempfile.TemporaryDirectory() as directory:
            paths, c = fixture(Path(directory))
            # Conditions with independent statistics and with shared groups in one run.
            c["schemes"]["float"]["quantizer_sharing"] = "groups"
            c["schemes"]["float"]["placement"] = "npu"
            c["schemes"]["float"]["fuse_activations"] = False
            c["conditions"]["float_rtn"] = {"scheme": "float", "adaround": False}
            with patch.object(
                calibration_api,
                "_collect_planned",
                wraps=calibration_api._collect_planned,
            ) as collect:
                runner.run(c, paths, formats="json")
                self.assertEqual(collect.call_count, 2)
            stats_files = list(
                (paths.cache / "calibration/toy").glob("*/complete.json")
            )
            self.assertEqual(len(stats_files), 2)
            with patch.object(
                calibration_api,
                "_collect_planned",
                side_effect=AssertionError("cached statistics expected"),
            ):
                runner.run(c, paths, formats="json")
            audit = read_json(
                paths.runs / c["name"] / ".state/toy/float_rtn/quantization.json"
            )
            self.assertIn("quantizer_groups", audit)
            with patch.object(
                calibration_api,
                "_collect_planned",
                wraps=calibration_api._collect_planned,
            ) as collect:
                runner.run(c, paths, recalibrate=True, formats="json")
                self.assertEqual(collect.call_count, 2)
            # Resume must validate each policy against its own collected statistics.
            with patch.object(
                runner,
                "_collect_statistics",
                side_effect=AssertionError("reuse expected"),
            ):
                runner.run(c, paths, formats="json")

    def test_shared_plan_and_consumer_binding_tampering_are_detected(self):
        result = quantize(concat_network(), feeds, config=config())
        audit = copy.deepcopy(result.audit)
        audit["quantizer_groups"]["groups"][0]["observers"].pop()
        with self.assertRaisesRegex(ValueError, "plan was modified"):
            verify_parameters(result.model, audit)
        altered = copy.deepcopy(result.model)
        cat = next(n for n in altered.graph.node if n.op_type == "Concat")
        cat.input[0] = cat.input[1]
        with self.assertRaisesRegex(ValueError, "consumer binding"):
            verify_parameters(altered, result.audit)

    def test_activation_after_movement_preserves_movement_group(self):
        m = model(
            [
                h.make_node("Transpose", ["a"], ["moved"], perm=[1, 0], name="move"),
                h.make_node("Relu", ["moved"], ["y"], name="relu"),
            ],
            [("a", [1, 4])],
            [("y", [4, 1])],
        )
        result = quantize(
            m,
            lambda: iter([{"a": np.array([[-2, 1, 5, 9]], np.float32)}]),
            config=config(),
        )
        producer = {o: n for n in result.model.graph.node for o in n.output}
        relu = next(n for n in result.model.graph.node if n.name == "relu")
        move = next(n for n in result.model.graph.node if n.name == "move")
        relu_input_q = producer[producer[relu.input[0]].input[0]]
        move_output_dq = producer[relu_input_q.input[0]]
        move_input_dq = producer[move.input[0]]
        self.assertEqual(move_output_dq.op_type, "DequantizeLinear")
        self.assertEqual(
            list(move_output_dq.input[1:3]), list(move_input_dq.input[1:3])
        )
        onnx.checker.check_model(result.model, full_check=True)

    def test_nested_concat_does_not_leak_relu_constraint_into_negative_branch(self):
        m = model(
            [
                h.make_node("Relu", ["a"], ["ra"]),
                h.make_node("Relu", ["b"], ["rb"]),
                h.make_node("Concat", ["ra", "rb"], ["positive"], axis=1),
                h.make_node("Concat", ["positive", "c"], ["y"], axis=1),
            ],
            [("a", [1, 2]), ("b", [1, 2]), ("c", [1, 2])],
            [("y", [1, 6])],
        )
        p = plan(m)
        self.assertNotEqual(binding(p, "positive")["group"], binding(p, "y")["group"])
        out = next(g for g in p["groups"] if g["id"] == binding(p, "y")["group"])
        self.assertEqual(out["constraints"], {})
        stats = calibrate(
            m,
            lambda: iter(
                [
                    {
                        "a": np.array([[1, 2]], np.float32),
                        "b": np.array([[3, 4]], np.float32),
                        "c": np.array([[-9, -2]], np.float32),
                    }
                ]
            ),
            config=config(),
        )
        self.assertEqual(stats.minmax[out["id"]]["lowest"], -9)

    def test_range_identity_includes_effective_constraints_and_group_plan(self):
        from opennpu_quant._io import object_hash

        result = quantize(concat_network(), feeds, config=config())
        self.assertEqual(
            result.range_identity,
            object_hash(
                [result.audit["group_ranges"], result.audit["quantizer_groups"]]
            ),
        )

    def test_shared_range_evidence_tampering_is_detected(self):
        result = quantize(concat_network(), feeds, config=config())
        audit = copy.deepcopy(result.audit)
        key = next(iter(audit["group_ranges"]))
        audit["group_ranges"][key]["highest"] += 1
        with self.assertRaisesRegex(ValueError, "range evidence"):
            verify_parameters(result.model, audit)

    def test_user_tensor_name_cannot_collide_with_private_boundary_id(self):
        m = network()
        original = m.graph.input[0].name
        m.graph.input[0].name = "edge:1:0"
        for node in m.graph.node:
            for i, name in enumerate(node.input):
                if name == original:
                    node.input[i] = "edge:1:0"
        result = quantize(
            m,
            lambda: iter([{"edge:1:0": np.ones((1, 3, 8, 8), np.float32)}]),
            config=config(),
        )
        self.assertTrue(verify_parameters(result.model, result.audit)["passed"])
        altered = copy.deepcopy(result.audit)
        del altered["quantizer_groups"]
        with self.assertRaisesRegex(ValueError, "Missing shared quantizer plan"):
            verify_parameters(result.model, altered)
