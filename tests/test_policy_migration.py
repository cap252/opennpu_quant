"""Persisted-policy migration and shared-quantizer graph integrity regressions."""

import copy
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import onnx
import yaml
from onnx import helper as h

from opennpu_quant import CalibrationConfig, OrtConfig, Scheme, calibrate, quantize
from opennpu_quant.configuration import load_config, scheme_for_condition, _scheme_key
from opennpu_quant.ort.session import create_session
from opennpu_quant.quant.engine import audit_runtime
from opennpu_quant.quant.parameters import verify_parameters
from tests.test_shared_quantizers import (
    binding,
    concat_network,
    config,
    feeds,
    model,
    plan,
)


class PolicyMigrationTests(unittest.TestCase):
    def test_old_yaml_uses_the_same_migration_as_stored_schemes(self):
        for placement in ("npu", "independent", None):
            with self.subTest(placement=placement), tempfile.TemporaryDirectory() as d:
                c = load_config("cnn30")
                fields = c["schemes"]["pot"]
                # Files written before shared quantizers have neither field.
                fields.pop("quantizer_sharing")
                fields.pop("fuse_activations")
                if placement is None:
                    fields.pop("placement")
                else:
                    fields["placement"] = placement
                path = Path(d) / "old.yaml"
                path.write_text(yaml.safe_dump(c))
                actual = scheme_for_condition(load_config(path), "resnet18", "pot_rtn")
                expected = Scheme.from_dict(dict(fields, percentile=actual.percentile))
                self.assertEqual(actual, expected)
                self.assertEqual(actual.fuse_activations, placement == "npu")
        self.assertFalse(Scheme().fuse_activations)
        self.assertFalse(
            scheme_for_condition(
                load_config("cnn30"), "resnet18", "pot_rtn"
            ).fuse_activations
        )

    def test_recorded_lookup_follows_the_packaged_groups_selection(self):
        c = load_config("cnn30")
        c["percentiles"] = {}
        fields = c["schemes"]["pot"]
        fields["percentile"] = "recorded"
        # The packaged selection uses shared quantizer groups, as the archives do.
        recorded = scheme_for_condition(c, "resnet18", "pot_rtn")
        self.assertEqual(recorded.percentile, 99.999)
        self.assertEqual(recorded.quantizer_sharing, "groups")
        # Explicit and omitted legacy defaults share one key, which the groups
        # selection does not match, so a legacy scheme needs explicit percentiles.
        fields["quantizer_sharing"] = "legacy"
        implicit = dict(fields)
        implicit.pop("quantizer_sharing")
        self.assertEqual(_scheme_key(fields), _scheme_key(implicit))
        self.assertNotEqual(
            _scheme_key(fields), _scheme_key(dict(fields, quantizer_sharing="groups"))
        )
        with self.assertRaisesRegex(ValueError, "No single percentile"):
            scheme_for_condition(c, "resnet18", "pot_rtn")

    def test_public_output_swaps_are_rejected_in_both_audits(self):
        m = model(
            [h.make_node("Relu", ["a"], ["p"]), h.make_node("Neg", ["a"], ["n"])],
            [("a", [2])],
            [("p", [2]), ("n", [2])],
        )
        result = quantize(
            m, lambda: iter([{"a": np.array([1, 2], np.float32)}]), config=config()
        )
        changed = copy.deepcopy(result.model)
        outputs = {
            n.output[0]: n
            for n in changed.graph.node
            if n.op_type == "DequantizeLinear"
        }
        outputs["p"].output[0], outputs["n"].output[0] = "n", "p"
        onnx.checker.check_model(changed)
        with tempfile.TemporaryDirectory() as d:
            source, executed = Path(d) / "source.onnx", Path(d) / "runtime.onnx"
            onnx.save(result.model, source)
            onnx.save(changed, executed)
            with self.assertRaisesRegex(ValueError, "[Oo]utput binding"):
                verify_parameters(changed, result.audit)
            with self.assertRaisesRegex(ValueError, "[Oo]utput binding"):
                audit_runtime(source, executed, result.audit)

    def test_runtime_consumer_rewiring_is_rejected_even_with_same_encoding(self):
        result = quantize(concat_network(), feeds, config=config())
        with tempfile.TemporaryDirectory() as d:
            source, executed = Path(d) / "source.onnx", Path(d) / "runtime.onnx"
            onnx.save(result.model, source)
            session = create_session(source, OrtConfig.cpu(), optimized=executed)
            del session
            self.assertTrue(audit_runtime(source, executed, result.audit)["passed"])
            changed = onnx.load(executed)
            cat = next(n for n in changed.graph.node if n.op_type == "Concat")
            cat.input[0] = cat.input[1]
            onnx.checker.check_model(changed)
            onnx.save(changed, executed)
            with self.assertRaisesRegex(ValueError, "consumer binding"):
                audit_runtime(source, executed, result.audit)

    def test_equivalent_runtime_dq_clones_are_allowed_but_other_sources_are_not(self):
        result = quantize(concat_network(), feeds, config=config())
        changed = copy.deepcopy(result.model)
        cat = next(n for n in changed.graph.node if n.op_type == "Concat")
        producer = {v: n for n in changed.graph.node for v in n.output}
        expected, other = producer[cat.input[0]], producer[cat.input[1]]
        clone = copy.deepcopy(expected)
        clone.name, clone.output[0] = "ort_clone", "ort_clone_output"
        cat.input[0] = clone.output[0]
        position = next(i for i, n in enumerate(changed.graph.node) if n == cat)
        changed.graph.node.insert(position, clone)
        onnx.checker.check_model(changed)
        self.assertTrue(
            verify_parameters(changed, result.audit, runtime=True)["passed"]
        )
        clone = next(n for n in changed.graph.node if n.name == "ort_clone")
        clone.input[0] = other.input[0]
        # The wrong source has identical shared parameters, and is itself a valid DQ clone.
        onnx.checker.check_model(changed)
        with self.assertRaisesRegex(ValueError, "consumer binding"):
            verify_parameters(changed, result.audit, runtime=True)

    def test_runtime_branch_reordering_and_private_activation_dependencies(self):
        m = model(
            [
                h.make_node("Transpose", ["a"], ["t"], perm=[1, 0]),
                h.make_node("Relu", ["t"], ["r"]),
                h.make_node("Relu", ["r"], ["p"]),
                h.make_node("Neg", ["a"], ["n"]),
            ],
            [("a", [2, 2])],
            [("p", [2, 2]), ("n", [2, 2])],
        )
        result = quantize(
            m,
            lambda: iter([{"a": np.array([[-2, 1], [3, 4]], np.float32)}]),
            config=config(),
        )
        with tempfile.TemporaryDirectory() as d:
            source, executed = Path(d) / "source.onnx", Path(d) / "runtime.onnx"
            onnx.save(result.model, source)
            session = create_session(source, OrtConfig.cpu(), optimized=executed)
            del session
            self.assertTrue(audit_runtime(source, executed, result.audit)["passed"])

    def test_public_input_passthrough_is_preserved(self):
        m = model(
            [h.make_node("Relu", ["a"], ["y"])], [("a", [2])], [("a", [2]), ("y", [2])]
        )
        feed = {"a": np.array([-2, 3], np.float32)}
        result = quantize(m, lambda: iter([feed]), config=config())
        self.assertTrue(verify_parameters(result.model, result.audit)["passed"])
        np.testing.assert_array_equal(
            create_session(result.model, OrtConfig.cpu()).run(None, feed)[0], feed["a"]
        )

    def test_runtime_private_input_cannot_bypass_previous_boundary(self):
        m = model(
            [h.make_node("Relu", ["a"], ["r"]), h.make_node("Relu", ["r"], ["y"])],
            [("a", [2])],
            [("y", [2])],
        )
        result = quantize(
            m, lambda: iter([{"a": np.array([-2, 3], np.float32)}]), config=config()
        )
        boundary = next(
            b
            for b in result.audit["quantizer_groups"]["boundaries"]
            if "input_boundary" in b
        )
        row = next(
            r
            for r in result.audit["scale_audit"]["activations"]
            if r["boundary_id"] == boundary["id"]
        )
        changed = copy.deepcopy(result.model)
        q = next(n for n in changed.graph.node if n.name == row["q_node"])
        q.input[0] = boundary["tensor"]
        onnx.checker.check_model(changed)
        with self.assertRaisesRegex(ValueError, "consumer binding"):
            verify_parameters(changed, result.audit, runtime=True)

    def test_empty_basic_plan_works_for_every_estimator_and_reusable_statistics(self):
        m = model([h.make_node("Relu", ["a"], ["y"])], [("a", [2])], [("y", [2])])
        feed = {"a": np.array([-2, 3], np.float32)}
        for method in ("MinMax", "Percentile", "Entropy"):
            with self.subTest(method=method):
                c = replace(
                    config(scope="basic"),
                    calibration=CalibrationConfig(
                        method=method,
                        percentile_value=99.99 if method == "Percentile" else None,
                        histogram_bins=128,
                    ),
                )
                stats = calibrate(m, lambda: iter([feed]), config=c)
                self.assertEqual(stats.sample_count, 1)
                self.assertEqual(stats.quantizer_plan["groups"], [])
                for calibration in (stats, lambda: iter([feed])):
                    result = quantize(m, calibration, config=c)
                    self.assertFalse(result.audit["scale_audit"]["activations"])
                    self.assertTrue(
                        verify_parameters(result.model, result.audit)["passed"]
                    )
                    np.testing.assert_array_equal(
                        create_session(result.model, OrtConfig.cpu()).run(None, feed)[
                            0
                        ],
                        [0, 3],
                    )

    def test_empty_plan_still_validates_feeds_and_replay(self):
        m = model([h.make_node("Relu", ["a"], ["y"])], [("a", [2])], [("y", [2])])
        c = config(scope="basic")
        with self.assertRaisesRegex(ValueError, "no samples"):
            quantize(m, lambda: iter([]), config=c)
        with self.assertRaisesRegex(ValueError, "dtype"):
            quantize(m, lambda: iter([{"a": np.array([1, 2], np.float64)}]), config=c)
        calls = iter([1, 2])
        with self.assertRaisesRegex(ValueError, "replay"):
            quantize(
                m,
                lambda: iter([{"a": np.array([next(calls), 2], np.float32)}]),
                config=c,
            )

    def test_maxpool_empty_optional_output_does_not_block_sharing(self):
        def network(outputs):
            return model(
                [
                    h.make_node("MaxPool", ["a"], outputs, kernel_shape=[2, 2]),
                    h.make_node("Concat", ["m", "b"], ["y"], axis=1),
                ],
                [("a", [1, 1, 2, 2]), ("b", [1, 1, 1, 1])],
                [("y", [1, 2, 1, 1])],
            )

        a, b = plan(network(["m"])), plan(network(["m", ""]))
        self.assertEqual(a["groups"], b["groups"])
        self.assertEqual(len(b["groups"]), 1)
        feed = {
            "a": np.array([[[[-3, -1], [2, 4]]]], np.float32),
            "b": np.array([[[[6]]]], np.float32),
        }
        result = quantize(network(["m", ""]), lambda: iter([feed]), config=config())
        with tempfile.TemporaryDirectory() as d:
            source, executed = Path(d) / "source.onnx", Path(d) / "runtime.onnx"
            onnx.save(result.model, source)
            session = create_session(source, OrtConfig.cpu(), optimized=executed)
            del session
            self.assertTrue(audit_runtime(source, executed, result.audit)["passed"])
        # A real indices output must remain a barrier, whether consumed or public.
        for public in (False, True):
            m = network(["m", "indices"])
            if public:
                m.graph.output.append(
                    h.make_tensor_value_info(
                        "indices", onnx.TensorProto.INT64, [1, 1, 1, 1]
                    )
                )
            else:
                m.graph.node.append(
                    h.make_node(
                        "Cast", ["indices"], ["index_values"], to=onnx.TensorProto.FLOAT
                    )
                )
                m.graph.output.append(
                    h.make_tensor_value_info("index_values", 1, [1, 1, 1, 1])
                )
            p = plan(m)
            self.assertNotEqual(binding(p, "a")["group"], binding(p, "y")["group"])
