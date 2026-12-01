# Documentation

The project README covers installation, a demo and the first evaluation with supplied ONNX models. [Getting started](../README.md)

## Terms

| Term | Meaning |
|---|---|
| Generation config | An experiment YAML or JSON file, such as the packaged `core10` and `cnn30` presets. `run -c` with it creates INT8 models and evaluates them |
| Evaluation config | A YAML file with `mode: evaluate` that selects existing ONNX files from a catalog, such as `bundle/configs/cnn30.yaml` |
| Recipe | A model's input, preprocessing, graphs, decoder, metric and source checkpoint ([Recipe keys](model-reference.md#recipe-keys)) |
| Model bundle | A model folder with `network.onnx`, optional CPU host graphs and `model.json` ([Model bundles and recipes](models-and-data.md#model-bundles-and-recipes)) |
| Catalog | The `catalog.json` of a release bundle: candidate graphs, their hashes and recipes |
| Condition | One evaluation of a model in a config: `fp32`, or a scheme with RTN (`_rtn`) or AdaRound (`_adaround`) |
| Scheme | `pot` (Asym/PC PoT), `float` (Asym/PC float) or `sym_pot` (Sym/PT PoT): activation symmetry, weight granularity and scale policy ([Start with a preset](configuration.md#start-with-a-preset)) |

## Guides

| Page | Use it to |
|---|---|
| [Prepare models and data](models-and-data.md) | Prepare datasets, export FP32 models and add your own model. |
| [Evaluate release models](reproducing-results.md) | Evaluate the supplied archives, from one model to the 210 CNN30 conditions, and resume a run. |
| [Run experiments](run-pipeline.md) | Choose presets, follow a run and reuse completed work. |
| [Reports and Excel export](reporting.md) | Rebuild result tables and import them into Excel. |
| [Python API](api.md) | Calibrate, quantize and evaluate an ONNX model from Python. |

## Reference

| Page | Contents |
|---|---|
| [Architecture](architecture.md) | Processing flow, module responsibilities and execution settings. |
| [Configuration](configuration.md) | Presets, paths, policies and per-model overrides. |
| [Quantization](quantization.md) | Operator selection, calibration, scale computation, Q/DQ and AdaRound. |
| [Quantizer sharing](quantizer-rules.md) | Placement, observer groups, branch protection, range constraints and integer arithmetic. |
| [Model reference](model-reference.md) | Input layouts, preprocessing, decoder settings, model groups, fixed-input models and recipe keys. |
| [Model notices](../MODEL-NOTICES.md) | Model sources, license texts and weight terms of the 30 models. |
| [Evaluation profiles](evaluation-profiles.md) | Model-specific postprocessing and comparison settings. |
| [Validation scope](validation.md) | Interpreting partial runs, reference agreement and full-dataset accuracy. |
| [Release notes](../CHANGELOG.md) | Compatibility changes and migration instructions. |
| [Contributor checks](../tests/README.md) | Running the test suite and updating the packaged presets. |
