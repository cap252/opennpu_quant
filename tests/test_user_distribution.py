"""The user checkout and installed runtime work without maintenance tools."""

import ast
from pathlib import Path
import unittest

from opennpu_quant.cli import build_parser
from opennpu_quant.configuration import load_config
from opennpu_quant.models.spec import model_names


class UserDistributionTests(unittest.TestCase):
    def test_user_commands_and_model_sets(self):
        parser = build_parser()
        for config in (
            "core10",
            "cnn30",
            "bundle/configs/core10.yaml",
            "bundle/configs/cnn30.yaml",
        ):
            self.assertEqual(
                config, parser.parse_args(["run", "-c", config, "--dry-run"]).config
            )
        core, cnn = (load_config(name) for name in ("core10", "cnn30"))
        self.assertEqual(core["models"], cnn["models"][:10])
        self.assertEqual(70, len(core["models"]) * len(core["conditions"]))
        self.assertEqual(210, len(cnn["models"]) * len(cnn["conditions"]))
        self.assertEqual(set(model_names()), set(cnn["models"]))

    def test_runtime_does_not_import_maintenance_tools(self):
        import opennpu_quant

        sources = sorted(Path(opennpu_quant.__file__).parent.rglob("*.py"))
        self.assertTrue(sources)
        for path in sources:
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.Import):
                    modules = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    modules = [node.module or ""]
                else:
                    continue
                for module in modules:
                    with self.subTest(file=path, module=module):
                        self.assertNotIn(
                            module.split(".")[0], {"tools", "build_presets"}
                        )
