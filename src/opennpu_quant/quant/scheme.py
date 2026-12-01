from dataclasses import dataclass, asdict
from .config import LEGACY_PLACEMENT, CalibrationConfig, QuantizationConfig

# Keep the compact representation's defaults tied to the full policy.
_DEFAULT_POLICY = QuantizationConfig()


@dataclass(frozen=True)
class Scheme:
    """Compact immutable policy converted to QuantizationConfig by config().

    Attributes
    ----------
    scope : str
        'basic' or 'all' (default).
    activation_symmetric : bool
        False by default; activation is signed INT8 per-tensor.
    weight_granularity : str
        'per_channel' (default) or 'per_tensor'; weights are symmetric INT8.
    method : str
        'percentile' (default), 'minmax' or 'entropy'.
    percentile : float or None
        Default 99.99 in (0, 100]; must be None for minmax or entropy.
    activation_scale, weight_scale : str
        Default 'float'; also 'pot_nearest' and 'pot_ceil'. Weight alone also
        supports 'pot_mse'. These describe INT8 scales, not FP32 execution.
    histogram_bins, quantized_bins : int
        Defaults 2048 and 128; 2 <= quantized_bins <= histogram_bins.
    placement : str
        'npu' (default) shares encodings for movement operators and eligible Concat inputs;
        'independent' quantizes every feature tensor with its own range (1.0.2).
        from_dict() reads a stored scheme without this key as 'independent'.

    fuse_activations : bool
        False (default) preserves producer-to-activation Q/DQ. True reproduces
        older fused boundaries in 'npu' placement. Stored 'npu' schemes lacking
        this field retain True when read with from_dict().

    quantizer_sharing : str
        'legacy' (default) or 'groups'. Groups share one observer and ONNX
        parameter pair; requires npu placement and fuse_activations=False.

    Scheme().config() equals QuantizationConfig(); conversion preserves the policy.

    Examples
    --------
    >>> from opennpu_quant import Scheme
    >>> scheme = Scheme(activation_scale='pot_ceil', weight_scale='pot_ceil')
    >>> config = scheme.config()
    >>> assert config.weight_granularity == 'per_channel'
    """

    scope: str = _DEFAULT_POLICY.scope
    activation_symmetric: bool = _DEFAULT_POLICY.activation_symmetric
    weight_granularity: str = _DEFAULT_POLICY.weight_granularity
    method: str = _DEFAULT_POLICY.calibration.method.lower()
    percentile: float | None = _DEFAULT_POLICY.calibration.percentile_value
    activation_scale: str = _DEFAULT_POLICY.activation_scale_policy
    weight_scale: str = _DEFAULT_POLICY.weight_scale_policy
    histogram_bins: int = _DEFAULT_POLICY.calibration.histogram_bins
    quantized_bins: int = _DEFAULT_POLICY.calibration.quantized_bins
    placement: str = _DEFAULT_POLICY.placement
    fuse_activations: bool = _DEFAULT_POLICY.fuse_activations
    quantizer_sharing: str = _DEFAULT_POLICY.quantizer_sharing

    def __post_init__(self):
        self.config()

    def config(self):
        methods = {"percentile": "Percentile", "minmax": "MinMax", "entropy": "Entropy"}
        if self.method not in methods:
            raise ValueError("Unknown calibration method: " + self.method)
        if self.method != "percentile" and self.percentile is not None:
            raise ValueError("Use percentile=None with minmax or entropy")
        return QuantizationConfig(
            scope=self.scope,
            activation_symmetric=self.activation_symmetric,
            weight_granularity=self.weight_granularity,
            activation_scale_policy=self.activation_scale,
            weight_scale_policy=self.weight_scale,
            calibration=CalibrationConfig(
                methods[self.method],
                self.percentile,
                self.histogram_bins,
                self.quantized_bins,
            ),
            placement=self.placement,
            fuse_activations=self.fuse_activations,
            quantizer_sharing=self.quantizer_sharing,
        )

    def to_dict(self):
        result = asdict(self)
        if self.quantizer_sharing == "legacy":
            result.pop("quantizer_sharing")
        return result

    @classmethod
    def from_dict(cls, value):
        values = {"placement": LEGACY_PLACEMENT, **value}
        values.setdefault("fuse_activations", values["placement"] == "npu")
        return cls(**values)

    @property
    def name(self):
        return self.config().name
