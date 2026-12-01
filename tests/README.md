# Contributor checks

Use Python 3.11 and the CPU environment to run the self-contained suite. From a checkout, install the runtime and the development extras in the same environment.

```bash
./setup.sh --device cpu
source .venv/bin/activate
uv_bin=$(command -v uv || echo ./.tools/uv)
"$uv_bin" pip install --python .venv/bin/python -e '.[dev]'
ruff check src tests tools
ruff format --check src tests tools
python tools/build_presets.py --check
python -m unittest discover -s tests -t . -v
```

Tests that need Torch, torchvision or pycocotools are skipped when the package is missing. `setup.sh` installs all three, and CI fails if any test is skipped.

The suite uses small ONNX graphs and temporary datasets for calibration, Q/DQ placement, AdaRound, resume, inference, evaluation and reports. The CPU workflow runs the full suite against the installed wheel with Protobuf 3.20.3 and 7.36.2. It also checks the distributions, a CPU AdaRound demo and a dry run outside the checkout. [CI workflow](../.github/workflows/ci.yml)

To change the standalone presets, edit `tools/build_presets.py`, run `python tools/build_presets.py --write` and review the regenerated YAML against the preset contract fixture. Commit the definitions and the corresponding preset and fixture changes together. Run the `--check` command above before committing. [Preset generator](../tools/build_presets.py) · [Preset contract](fixtures/preset_contracts.json)

For accuracy measurements on the released models, prepare the datasets and run a full evaluation. [Release evaluation guide](../docs/reproducing-results.md)
