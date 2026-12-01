# How opennpu-quant works

`run -c` creates and evaluates INT8 models from a generation config, or evaluates existing ONNX files from an evaluation config. Both use the same inference, postprocessing, metrics and report calculations. This page shows the processing flow, the modules behind each stage and the execution settings that affect numerical results. [Quantization logic](quantization.md) covers the numerical details.

<a id="run-and-reproduce"></a>

## Processing flow

Calibration inputs determine numerical ranges for quantization. Evaluation inputs and ground truth measure the finished model. Their splits and order are separate. An evaluation config performs no calibration, although `data prepare` still checks the calibration images.

```mermaid
flowchart TD
    G[Generation config + FP32 ONNX + calibration data] --> Q[Calibration → RTN → optional AdaRound]
    Q --> M[Generated ONNX]
    C[Evaluation config + existing ONNX] --> E[Shared evaluation loop]
    M --> E
    D[Validation data + preprocessing and scoring profile] --> E
    E --> S[results.csv + settings.json + internal state]
    S --> R[report without inference]
```

Only `network.onnx` is quantized. CPU host graphs such as `preprocess.onnx` and `postprocess.onnx` stay in FP32. Postprocessing decodes the network outputs, and the evaluator scores them against the ground truth. Reports pair each INT8 result with a compatible FP32 result to compute recovery.

<a id="code-map"></a>
<a id="where-to-start-reading"></a>

## Main components and responsibilities

Paths below are relative to `src/opennpu_quant/`.

| Component | Responsibility | Main modules |
|---|---|---|
| Public execution | Parse settings, select the input mode, lock the output and publish results | `cli.py`, `public_run.py` |
| Condition outcomes and evidence | Classify errors, store condition status and verify completed measurements for reuse and reports | `exceptions.py`, `run_storage.py`, `run_records.py` |
| Generation | Resolve generation policies, collect statistics, create and reuse QDQ models | `configuration.py`, `runner.py`, `run_storage.py` |
| Existing ONNX inputs | Validate catalog paths, graph roles, candidates and defaults | `evaluation_config.py` |
| Model export | Convert pinned framework sources into an ONNX bundle, fold Conv operators, simplify the network and fold fixed spatial inputs | `export/`, `export/finalize.py`, `export/fixed_input.py`, `graph/folding.py` |
| Models and data | Load graph connections, prepare images and preserve split order | `models/bundle.py`, `models/spec.py`, `data/` |
| Quantization | Calibration, ranges, scales, Q/DQ placement and AdaRound. `quant/groups.py` plans shared quantizers, and `quant/bindings.py` records graph binding evidence for audits | `quant/`, `graph/` |
| Runtime and evaluation | Network sessions, host graphs, postprocessing and metrics | `ort/`, `models/adapter.py`, `evaluation/` |
| Reports | Read verified measurements, pair FP32 and INT8 results, and publish reports under output locks | `report.py`, `results.py`, `raw_report.py` |
| Reuse identities | Build separate identities for model generation, evaluation and saved conditions | `run_identity.py` |
| Python API | Public names and their documented contracts, thin wrappers over the quantization and evaluation modules | `__init__.py`, `api.py`, `quant/api.py` |
| Shared helpers | File I/O, locks, checksum downloads and type aliases used by several packages | `_io.py`, `_locking.py`, `_download.py`, `_types.py` |

The repository's `tools/` folder holds maintenance scripts outside the package: `fold_fixed_spatial.py` and `make_fixed_spatial_bundle.py` convert existing model folders and catalogs to the fixed inputs, and `build_presets.py` regenerates the packaged presets ([Contributor checks](../tests/README.md)).

The [Python API](api.md) exposes calibration, quantization, AdaRound and evaluation independently. The CLI and the API share these modules.

<a id="numerical-determinism"></a>

## Execution environment

Network execution uses the requested device with `ORT_DISABLE_ALL`, so ONNX Runtime does not fuse or remove Q/DQ. CUDA sessions use HEURISTIC cuDNN convolution search with TF32 disabled. Host graphs and Python scoring run on the CPU. The CLI sets unset numerical-library thread variables to 1, and the Python API leaves them to its caller ([Command-line overrides](configuration.md#command-line-overrides)).

Device and library differences can change floating-point outputs. They are recorded as diagnostics and do not by themselves reject a numerical result. Runtime changes still prevent inappropriate cache reuse ([Reuse and caching](run-pipeline.md#reuse-and-caching)). GPU execution evidence does not establish bitwise equality across GPU architectures.
