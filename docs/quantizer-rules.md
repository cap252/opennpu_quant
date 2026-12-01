# Quantizer sharing

An ONNX `QuantizeLinear` and `DequantizeLinear` pair marks a rounding boundary. Placement selects the boundaries. Sharing determines which boundaries use the same scale and zero point. These settings affect the INT8 values that downstream operators receive.

## Placement and activation boundaries

| Placement | Fuse activations | Sharing | Behavior |
|---|---|---|---|
| `independent` | `false` | `legacy` | Each selected tensor uses its own calibrated range. |
| `npu` | `false` | `legacy` | Default for new Python policies. Producer and activation boundaries stay explicit. Eligible movement and Concat edges can inherit an encoding. |
| `npu` | `true` | `legacy` | A supported producer with a single eligible Relu, Clip or LeakyRelu consumer can round after the activation. Public producer outputs retain their boundary. |
| `npu` | `false` | `groups` | Used by the `core10` and `cnn30` presets. The planner assigns shared quantizers before calibration. Member Q/DQ pairs reference the same ONNX scale and zero-point initializers. |

With `scope="all"` and explicit placement, a typical path is `Conv → Q → DQ → Relu → Q → DQ`. Under `groups`, the two pairs can use one quantizer. Under `legacy`, their activation ranges are selected separately. In every row of the table, a SiLU stays whole as `Conv → Q → DQ → Sigmoid → Mul → Q → DQ`, and the Mul also reads the Conv output's DQ. With `scope="basic"`, the planner can select the Conv output without selecting the Relu output. NPU placement also checks the source for Conv operations that still need folding.

Configuration files and stored policies without `placement` resolve to `independent`, the 1.0.2 placement. A stored `npu` policy without `fuse_activations` resolves to `true`. Specify all three fields in a policy you write by hand. The configuration reference describes how the runner resolves a saved scheme. [Configuration reference](configuration.md)

## What a group observes

A group contains tensor or consumer-specific boundaries, FP32 observation sites and optional minimum or maximum constraints. Calibration reads the same ordered feeds twice to collect extrema and then histograms with common bin edges. It selects a range for the group, clamps it to the group's constraints and derives one signed INT8 encoding. A constraint limits the range but does not widen it, so a wide Clip such as ±65504 keeps the observed range. Symmetry and power-of-two rounding can change the real values represented by the two extreme codes.

- **Relu** uses the activation output as its observation site and limits the minimum to zero. A private input boundary lets another consumer of the producer keep its own encoding. An activation after an established movement or activation boundary can requantize from its dequantized value.
- **Clip** follows the same rule for supported fixed scalar endpoints. An immutable initializer or a tensor-valued Constant can provide a bound. Omitted bounds, open infinities and the corresponding floating-point type extrema leave that endpoint unconstrained. Dynamic or overridable bounds and incompatible constraints keep separate encodings. A constrained range must contain zero.
- **LeakyRelu** retains separate input and output encodings. Its negative branch changes values.
- **Movement and pooling** can reuse the data input's encoding. Examples include Reshape, Transpose, Flatten, Split, MaxPool and AveragePool. GlobalAveragePool has its own range. Cubic Resize and `tf_crop_and_resize` can create values outside the input range, as can a nonzero constant Pad. These cases have their own output encoding.

## Concat and branches

A Concat output observer counts its input values with their original multiplicities. For example, `Concat(x, x, y)` counts `x` twice. For a sparse operand the planner observes the dense Concat result, which includes implicit zeros. Empty tensors add zero observations. Each selected group needs at least one value across calibration.

The planner can extend sharing upstream through operations such as Reshape, Transpose and MaxPool. Before merging, it checks the consumers of the whole candidate group, the other outputs of a Split, public graph outputs and readers outside the planned quantized edges. A tensor used as a PRelu slope is one such reader. Upstream propagation stops at averaging, interpolation and padding. Sharing requires compatible range constraints and an exclusive path to the target Concat. A protected branch can therefore enter Concat with a different scale. The group plan in the quantization audit records observation sites, merges and skips.

## Weights, bias and target arithmetic

The final activation scale determines the INT32 bias scale of a quantized Conv or Gemm. For each output channel, `s_bias = s_input × s_weight` and the bias zero point is zero. The quantizer checks that the rounded bias fits in INT32 and can enlarge eligible weight scales. AdaRound learns new INT8 weight codes on the fixed grid and preserves the scales, zero points and bias codes.

For power-of-two scales written as `s = 2⁻ᵖ`, an integer accumulator's output multiplier is `s_input × s_weight / s_output`. The corresponding right-shift count is `p_input + p_weight − p_output`. The graph expresses these scales in standard ONNX. Supported shift ranges, accumulator widths and device rounding require validation with the target compiler and hardware.

## Use shared calibration

Pass the same policy to calibration and quantization. Here `model` is an FP32 ONNX model and `feeds` is a zero-argument function returning a fresh iterator of preprocessed input dictionaries on every call.

```python
from opennpu_quant import CalibrationConfig, OrtConfig, QuantizationConfig, calibrate, quantize

ort = OrtConfig.cpu()
policy = QuantizationConfig(
    placement="npu",
    fuse_activations=False,
    quantizer_sharing="groups",
    calibration=CalibrationConfig.percentile(99.99),
)
statistics = calibrate(model, feeds, config=policy, ort=ort)
result = quantize(model, statistics, config=policy, ort=ort)
```

Collect fresh statistics when switching from `legacy` to `groups`. Reuse requires matching source, feeds and calibration policy. The API guide covers saving the model and using AdaRound. [Python API](api.md)
