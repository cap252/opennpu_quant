# Quantization logic

This guide follows `quantize()` as it converts an FP32 model to INT8 QDQ. Paths are relative to `src/opennpu_quant/`.

```text
feeds → calibrate → CalibrationStats → select_ranges → quantization_plan → quantize_planned → QuantizationResult → (apply_adaround)
        two passes  min/max+histograms MinMax/Pct/Ent    Q/DQ targets      Q/DQ·INT8·INT32    model + audit         relearn codes only
```

## 1. Input requirements

`quantize()` in `quant/api.py` validates the following before processing:

- Graph inputs must be FP32 features or INT64/BOOL structural inputs such as indices and masks.
- Supported ONNX opsets are 13–21.
- `OrtConfig.optimization` must be `ORT_DISABLE_ALL` to prevent ORT from fusing or removing Q/DQ.
- Models that already contain Q/DQ are rejected (`engine.infer_model`).
- An initializer also declared as a graph input is a caller-overridable default, not a constant. Conv/Gemm weights must be immutable initializers. Dynamic MatMul operands retain activation Q/DQ. Overridable biases remain FP32 inputs. A fixed bias also stays FP32 when the feature input is constant and has no activation quantizer scale. AdaRound requires weights and biases stored in `graph.initializer` and absent from `graph.input`. A `Constant` node output must first be materialized as an initializer. See the migration below for legacy exports.
- Generated Q/DQ names use the reserved `__matrix_` prefix. Rename source node, tensor, initializer and public input/output names that begin with it before quantization.

### Legacy initializer inputs

Up to 1.0.2, quantization automatically froze an initializer that was also a graph input, so runtime weight or bias changes were silently ignored. Since 1.1.0 such inputs stay overridable. This affects old exporters and models exported with `keep_initializers_as_inputs=True`. [Release notes](../CHANGELOG.md) list the compatibility changes.

Conv/Gemm reject an overridable weight with an error that names the tensor and explains how to freeze it. MatMul supports dynamic operands and keeps the default and runtime overrides. For an initializer also used as its second input, it emits a `UserWarning` and records `audit["overridable_matmul_inputs"]`: node index/name, tensor, input index, `quantization="per_tensor_activation"`, and `reason="initializer_is_graph_input"`. These entries are not fixed weights in `audit["weights"]`. Per-tensor activation Q/DQ can produce different accuracy from the former weight quantization. Ordinary dynamic MatMul inputs without an initializer do not produce this legacy warning. The audit key is present only when an affected MatMul input receives activation Q/DQ.

If the parameters are fixed, explicitly freeze only the selected names **before calibration**. For example, replace `w` and `b` below with the exact weight/bias names in your model:

```python
import onnx

model = onnx.load("legacy.onnx")
fixed = {"w", "b"}
if not fixed <= {v.name for v in model.graph.initializer}:
    raise ValueError("Each selected fixed parameter must have an initializer")
inputs = [v for v in model.graph.input if v.name not in fixed]
del model.graph.input[:]
model.graph.input.extend(inputs)
onnx.checker.check_model(model)
onnx.save(model, "fixed.onnx")
```

Keep the initializers. Use `fixed.onnx` as the FP32 source for a new calibration and quantization. Do not reuse statistics or RTN models from the original graph. Conv/Gemm/MatMul then use the configured fixed-weight quantization. Preserve graph input entries for parameters that callers need to change at runtime. No automatic freezing option is enabled.

## 2. Selecting quantization targets: `engine.layout()`

An operator-role table at the top of `engine.py` defines which inputs are features (activations).

| Category | Example operators | Inputs to quantize |
|---|---|---|
| `FIRST` | Conv, Gemm, Pool, Normalization, activations such as Relu/Sigmoid/Gelu, Reshape/Transpose/Resize, DepthToSpace/SpaceToDepth, Softmax | First input only. Other inputs are parameters such as weights, shapes or axes |
| `ALL_INPUTS` | Add, Sub, Mul, Div, Pow, Min, Max, MatMul, Concat, comparisons | All inputs |
| `Where` | Where | Inputs 1 and 2, excluding condition input 0 |
| `STRUCTURAL` | Shape, Size, Constant, NonZero, Range, And/Or/Not | None. Outputs are also excluded |
| Other | ConvTranspose, Einsum, TopK, etc. | Fails with "Explicit input-role policy required". The entire graph is checked even for `basic` scope |

- Scope:
  - `basic` selects the feature inputs and outputs of Conv, Gemm and MatMul.
  - `all` selects all feature inputs in the table.
- Tensors derived from constants, including initializers, Constant nodes and their Reshape/Transpose operations, are not activations.
- For a selected feature produced by a node, DQ inherits its public output name. If a graph returns an input directly under its original name, callers receive the original input value. The audit lists these outputs in `preserved_passthrough_outputs`. Internal consumers of the same input can still receive Q/DQ.
- **Protected boundaries:** `recognize()` in `graph/activations.py` identifies decomposed activations such as `x * sigmoid(x)`, tanh-approximate GELU, decomposed Clip and softmax. Q/DQ is inserted at their boundaries, not internal edges.
  - Ambiguous or overlapping patterns are rejected, such as an `a * sigmoid(b)` gate without supporting Split/Slice provenance.

`layout()` returns a plan containing:

- `tensors`: tensors to quantize.
- `edges`: consumer inputs that must read DQ outputs.
- `rows`: per-node records saved in `quantization.json`.
- `protection`: protected boundaries.
- `placement`, `absorbed`, `encodings`: the Q/DQ placement below.

### Q/DQ placement

`placement` decides where activation Q/DQ goes and which tensors share an encoding. `npu`, the default and the preset value, preserves operator boundaries and reuses encodings for movement operators and eligible Concat inputs. It is a package policy, not a guarantee that every NPU backend accepts the graph unchanged. `independent` quantizes every feature tensor with its own range, as in 1.0.2.

Under the default `legacy` sharing policy, NPU placement applies the following rules.

- **Explicit activation boundaries (default):** `fuse_activations: false` keeps Q/DQ on both sides of Relu, Clip and LeakyRelu in `all` scope, including `Conv → Q → DQ → Relu/Clip → Q → DQ`. In `basic` scope, the selected Conv/Gemm/MatMul boundaries remain quantized. Activation outputs are selected only where that scope requires them.
- **Optional fused activations:** with `fuse_activations: true`, a Relu, a Clip with constant bounds or a LeakyRelu that is the only reader of a Conv, Gemm, MatMul, Add or Sub output reads that output without Q/DQ, unless the output is also a graph output. Only the activation output is quantized, as when a kernel applies the activation while requantizing its accumulator. In `basic` scope the activation output takes the place of the Conv, Gemm or MatMul output it fuses with, also when no other Conv, Gemm or MatMul reads it.
- **Shared encodings:** MaxPool, GlobalMaxPool, AveragePool, Resize, Reshape, Transpose, Flatten, Squeeze, Unsqueeze, Slice, Split, Pad (in a non-constant mode, or when it pads with zeros given by default or by a fixed initializer), Identity, Gather, GatherElements, Expand, DepthToSpace and SpaceToDepth give their outputs the input encoding when range-preserving. Cubic Resize and `tf_crop_and_resize` retain an independently calibrated output range because they can create values outside the input range. GlobalAveragePool keeps its own range, because the mean of a whole feature map is much narrower than the map. ONNX Runtime's QDQ quantizer makes the same split between AveragePool and GlobalAveragePool.
- **Concat:** sharing applies only when every Concat input is a quantized activation edge, so a Concat with a constant operand keeps independent encodings. When all inputs already share one encoding, the output takes it. Otherwise the output uses its own range, and each input that only the Concat reads, that is not a graph output and that does not already inherit an encoding, is written in the Concat encoding. Other inputs keep their encoding, so the other operators that read them are not affected, and are requantized at the output.
- BatchNormalization and constant affine operators next to a Conv must already be folded into it. Export folds them ([Export FP32 ONNX](models-and-data.md#export-fp32-onnx)). A graph that still has one fails with the node names.

Concat's common encoding means the same **scale and zero point**, not only the same scale. For a private input this policy changes the producer's output quantization: it rounds directly to the Concat encoding rather than rounding first to its own encoding and again to the output encoding. It uses the calibrated Concat output range, which can be clipped by the configured percentile. Sharing is not guaranteed to improve accuracy.

This differs from ONNX Runtime's default QDQ quantizer. Concat falls back to [`QDQOperatorBase`](https://github.com/microsoft/onnxruntime/blob/main/onnxruntime/python/tools/quantization/operators/qdq_base_operator.py), which quantizes the inputs and output separately. The [registry](https://github.com/microsoft/onnxruntime/blob/main/onnxruntime/python/tools/quantization/registry.py) does not give Concat a common-encoding handler. ORT's QOperator path instead builds [`QLinearConcat`](https://github.com/microsoft/onnxruntime/blob/main/onnxruntime/python/tools/quantization/operators/concat.py) with an encoding per input and one for the output. Its [CPU kernel](https://github.com/microsoft/onnxruntime/blob/main/onnxruntime/contrib_ops/cpu/quantization/qlinear_concat.cc) copies codes when the encodings match and requantizes when they differ. Runtime graph optimization and execution-provider support are separate from this calibration policy. The package's `independent` placement is its previous tensor-boundary policy, not a promise of whole-graph equivalence with ORT's quantizer.

A mixed-encoding Concat in this package remains a floating-point Concat between input DQ and output Q/DQ. Its output quantization models conversion of each input to the output encoding. A backend that only supports copying equal-encoding INT8 inputs must insert those conversions on the Concat edges. The policy does not force a shared branch's producer to adopt the Concat encoding, nor does it emit those backend-specific integer conversion operators. In YOLOv5, C3 branch outputs can share the Concat output encoding. SPPF inputs already inherit one encoding through MaxPool. FPN/PAN joins with Resize or shared skip branches can retain different input encodings.

With `quantizer_sharing: legacy`, calibration collects independent tensor statistics that cover both placements. The audit records omitted producer-to-activation boundaries in `placement.fused_activations` and the mapping from tensors to their encoding sources in `placement.shared_encodings`.

With `quantizer_sharing: groups`, the requested NPU layout determines the shared quantizers before calibration. Each group pools the observations at the sites listed in its plan, and its Q/DQ members reference one scale and zero-point pair. Groups keep explicit activation boundaries, and LeakyRelu keeps separate encodings. The audit stores the plan in `quantizer_groups`: each group's members, observers and constraints, every boundary with its consumers, and the merge and skip decisions. The `placement` mappings stay empty. [Quantizer sharing](quantizer-rules.md) specifies the constraints, observer positions, consumer guards and target limitations.

## 3. Calibration: `quant/calibration.py`

`calibrate(model, feeds)` replays `feeds()` **twice**. The argument must be a zero-argument function returning a new iterator each time.

1. Expose the observation sites selected by the plan and create an ORT session. Legacy calibration uses `all` scope and its statistics cover both `basic` and `all`. Group calibration uses the requested scope and fusion settings. Reuse requires a matching observation plan.
2. **First pass:** record minimum and maximum values per tensor for legacy calibration or across each group's observation sites for group calibration.
3. **Second pass:** use the first pass's maximum absolute value `absmax` to fix the interval `±(absmax × 1.00001 + 1e-6)`. Accumulate two histograms with `histogram_bins` bins (default 2048):
   - Signed values.
   - Absolute values `|x|`.
4. Inputs must match in both order and value between passes. Per-sample digests are compared and mismatches fail. This is why a list or an already-created generator is rejected.

`CalibrationStats` contains min/max values, histograms, protected boundaries, the ORT environment and their identities. Stored statistics are revalidated against the model, histogram settings, ORT environment and content hashes when loaded (`quant/storage.py`).

## 4. Range selection: `quant/ranges.py`

| Method | Computation |
|---|---|
| `MinMax` | Use the first pass's min/max directly |
| `Percentile` | Supply collected histograms to ORT `HistogramCollector`. Symmetric selection uses the `\|x\|` histogram, and asymmetric selection uses both tails of the signed histogram |
| `Entropy` | ORT entropy (KL) search using the signed histogram |

ORT clips the result to the observed [min, max]. Histograms are supplied through ORT internals, making the process version-sensitive. The validated ORT version is pinned to 1.20.2.

## 5. Activation scales and zero points

Activations use per-tensor signed INT8. ORT `compute_scale_zp` first computes the base scale (`engine.activation_params`).

```text
Symmetric:  code range [-127, 127],  scale = absmax / 127,       zero_point = 0
Asymmetric: include 0 in the range, scale = (max - min) / 255,  zero_point = round(-128 - min / scale)
Zero range: scale = 1, zero_point = 0
```

PoT policies adjust the base scale to a power of two (`quant/scales.py`).

```text
pot_nearest:  scale = 2^rint(log2 s)    (round in exponent space, exact ties use the even exponent)
pot_ceil:     scale = 2^ceil(log2 s)    (at least the base scale, preserving range coverage)
```

- “Nearest” refers to exponent-space distance. The boundary is `√2 · 2^k`, so 0.72 (log2 = −0.47) becomes 1.0 even though 0.5 is closer in linear distance.
- For asymmetric quantization, recompute the zero point using the PoT-adjusted scale: `clip(rint(-128 - min(low, 0) / scale), -128, 127)`. Range selection itself is not reoptimized for PoT.
- Scales must be within the FP32 normal range, with exponents −126 through 127.
- With `npu` placement and `legacy` sharing, a tensor that shares an encoding takes its range from its source tensor, so both get the same scale and zero point. Its scale audit row names that tensor in `encoding_source`. Under `groups`, each row names its `quantizer_group` and `boundary_id` instead.

## 6. Weights and biases: `engine._quantize_weights_and_biases`

Targets are Conv, Gemm and MatMul with initializer weights.

- **Weights:** symmetric signed INT8 with zero point 0.
  - Per-tensor or per-channel. The per-channel axis is the output channel: axis 0 for Conv and transposed (`transB`) Gemm, otherwise the last axis.
  - `float`: ORT `quantize_data` computes `scale = absmax / 127`.
  - `pot_nearest` / `pot_ceil`: adjust each channel's base scale to PoT.
  - `pot_mse`: choose between the lower and upper PoT candidates using the reconstruction MSE of the actual stored INT8 codes (`scales.choose_weight_scale`).
- **Biases:** INT32 with per-channel `bias_scale = activation_scale × weight_scale` and zero point 0.
  - Increase the weight scale if bias values exceed INT32 limits. Float policies use ORT's bias-scale adjustment. PoT policies round up to the next power of two at or above the required minimum scale.
- A floating-point MatMul with a Constant or Transpose(initializer) weight keeps that weight in FP32. Integer MatMul retains its integer arithmetic, including shape calculations with an INT64 initializer.

## 7. Graph reconstruction and verification

Reconstruct the graph with input Q/DQ and weight/bias DQ before each applicable node, followed by output Q/DQ. Drop replaced, unused FP32 weights and retain all public initializer defaults, including optional inputs with no internal reader. The resulting graph undergoes the following checks.

- ONNX checker with full checking.
- `verify()`: planned edges read DQ, protected internal edges and fused activation inputs have no Q/DQ, and parameters match the policy.
- `parameters.verify_parameters` checks code, scale and zero-point shapes, exact PoT scales (mantissa 0.5), bias scale products, and shared encodings. Graph binding evidence also checks public input names, types, shapes and defaults, effective ordinary operator attributes, and the sources and public results of activation Q/DQ. It records every consumer input, and reuse requires that evidence.
- Detailed scale audit (`audit["scale_audit"]`): records and checks activation Q/DQ connections, scales, zero points, weight axes, INT8 codes, INT32 biases and scale products for both float and PoT policies. It does not convert float scales to PoT.
- General runs additionally call `audit_runtime` to verify that required Q/DQ remains in ORT's executed graph. It accepts ORT's standard HardSwish and Mish expansions after checking their function structure.

These records are returned in `QuantizationResult.audit` and saved as `quantization.json` by `run`.

## 8. AdaRound: `quant/adaround.py`

AdaRound keeps RTN scales, zero points, biases and graph connections fixed, changing **only INT8 weight codes**.

- **Layer order:** optimize one layer at a time in graph order. Each layer uses:
  - Inputs from the QDQ student, including previously optimized layers.
  - Target outputs from the FP32 teacher.
- **Variables:** each element has `floor(w / s)` and a trainable `alpha`.
  - Soft codes are `floor + h(alpha)`, where `h = clip(1.2·sigmoid(alpha) − 0.1, 0, 1)`. This rectified sigmoid uses ζ = 1.1 and γ = −0.1.
  - After training, hard codes are `floor + (alpha ≥ 0)`.
  - Initialize `alpha` from the fractional part. Integer elements and those saturated at −128/127 are fixed.
- **Loss:** squared error between the Torch layer implementation (`adaround_ops.operation`) and teacher output, summed over output channels and averaged over the other axes (batch and positions), as in AIMET.
  - The loss compares the layer outputs themselves. The AdaRound paper and AIMET apply the activation that follows the layer, such as ReLU, to both outputs first.
  - After warm-up (default 20%), add `λ · Σ(1 − |2h − 1|^β)`. β follows a cosine schedule from 20 to 2.
- **Training:** Adam for `steps` per layer at `learning_rate` (defaults 10,000 and 1e-3).
  - Gather samples in windows of at most 32 samples and 512 MiB by default, refreshed every 100 steps.
  - Each layer reads the samples in order from the first, so it uses at most `window_samples × ceil(steps / window_steps)` distinct samples (3,200 by default). Fewer steps also use fewer samples.
  - Draw minibatches (default 8) with replacement. The generator seed is `seed` plus the layer's ONNX node index.
- **Parity:** each window checks Torch layer output against ORT. The largest difference must be within `atol + rtol × max|ORT output|` (defaults 1e-5 and 1e-4). Torch and ORT sum in different orders, and an output near zero can come from large terms, so the largest output, not each element, sets the tolerance. A wrong padding, stride, layout or bias still fails.
- **Checkpoints:** completed-layer evidence:
  - `completed.json`: completed layers and identity.
  - `codes_<sha>.npz`: completed-layer codes.
  - Resume after verified completed layers. Restart an interrupted layer from its beginning.
- **Activation cache** (`ActivationCacheConfig`): store each layer's sample (input, target) pairs in RAM (default 4 GiB), and place the current window on GPU (default 512 MiB with 2 GiB reserved free memory).
  - Caching affects speed, not results.

Within this quantization path, Torch is needed only for AdaRound. ORT produces the inputs and targets, and Torch computes one layer and its gradients.

## 9. Policy objects and defaults

`Scheme()`, `QuantizationConfig()` and `quantize(model, feeds)` without a policy share these defaults:

| Setting | Default |
|---|---|
| Scope | `all` |
| Activations | Asymmetric |
| Weights | Per-channel |
| Range selection | Percentile 99.99 |
| Activation / weight scales | float / float |
| Q/DQ placement | `npu` |
| Fuse producer and activation boundaries | `false` |
| Quantizer sharing | `legacy` |

Experiment YAML is converted to `Scheme` by `configuration.scheme_for_condition()`, which resolves each condition’s percentile and distinguishes RTN from AdaRound. `Scheme.config()` produces a `QuantizationConfig`, whose `scheme()` method supplies the engine dictionary. These are representations of one policy along a conversion path. Passing a `QuantizationConfig` directly skips the compact-policy conversion.

- `CalibrationConfig.percentile()` has another default: 99.999.
- Some `QuantizationConfig` fields, including certain precision, granularity and representation fields, allow only one value.
- `Scheme.from_dict()` and `QuantizationConfig.from_dict()` read a stored policy without `placement` as `independent`, the 1.0.2 placement. A stored `npu` policy without `fuse_activations` reads as `true`, so set `fuse_activations: false` explicitly to keep explicit activation boundaries. The presets include this field.
- An `npu` policy with `fuse_activations: false` records the field in its engine policy, so its run identities and report labels differ from fused ones. The engine policy of `independent` is unchanged from 1.0.2. Concat and movement-operator encoding sharing do not depend on this field.

## 10. Common limitations for custom models

- Any operator missing from the role table stops quantization (section 2).
- Ambiguous gates or overlapping activation patterns are rejected (section 2).
- Non-initializer constant MatMul weights remain FP32 (section 6).
- Input-type and opset restrictions apply (section 1).
- `npu` placement refuses a BatchNormalization or constant affine operator that could still be folded into a Conv ([Q/DQ placement](#qdq-placement)). Fold the graph first, or quantize with `placement="independent"`.

To fold a custom graph the way export does:

```python
import onnx
from opennpu_quant.graph.folding import fold_into_conv

model, folded = fold_into_conv(onnx.load("model.onnx"))
onnx.save(model, "model.folded.onnx")
```

`folded` has one record per folded operator. A BatchNormalization that has no Conv to fold into, or whose parameters are also graph inputs, stays a separate operator and is quantized as one.
