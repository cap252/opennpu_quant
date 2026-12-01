from dataclasses import asdict, dataclass, field
import math

ACTIVATION_SCALE_POLICIES = ("float", "pot_nearest", "pot_ceil")
WEIGHT_SCALE_POLICIES = (*ACTIVATION_SCALE_POLICIES, "pot_mse")
# Where activation Q/DQ goes. 'npu' follows fused integer kernels; 'independent' is the
# 1.0.2 placement, in which every feature tensor is quantized with its own range.
PLACEMENTS = ("npu", "independent")
# Stored policies written before placement existed used the independent placement.
LEGACY_PLACEMENT = "independent"


def scale_policies(scheme):
    activation = scheme.get("activation_scale_policy", "float")
    weight = scheme.get("weight_scale_policy", "float")
    if (
        activation not in ACTIVATION_SCALE_POLICIES
        or weight not in WEIGHT_SCALE_POLICIES
    ):
        raise ValueError("Unsupported activation/weight scale policy")
    return activation, weight


@dataclass(frozen=True)
class QuantPrecision:
    bits: int = 8
    signed: bool = True


@dataclass(frozen=True)
class CalibrationConfig:
    """Immutable histogram collection and activation range selection policy.

    Attributes
    ----------
    method : str
        'MinMax' (default), 'Percentile' or 'Entropy'. Collection records min/max
        and histograms; the method selects ranges when quantizing.
    percentile_value : float or None
        Required in (0, 100] for Percentile; None for other methods.
    histogram_bins, quantized_bins : int
        Defaults 2048 and 128; 2 <= quantized_bins <= histogram_bins.

    percentile(value=99.999) and entropy() are convenience constructors.

    Examples
    --------
    >>> from opennpu_quant import CalibrationConfig
    >>> selection = CalibrationConfig.percentile(99.99)
    >>> assert selection.method == 'Percentile'
    """

    method: str = "MinMax"
    percentile_value: float | None = None
    histogram_bins: int = 2048
    quantized_bins: int = 128

    def __post_init__(self):
        if self.method not in ("MinMax", "Percentile", "Entropy"):
            raise ValueError("Unsupported calibration method")
        if self.method == "Percentile":
            if (
                isinstance(self.percentile_value, bool)
                or not isinstance(self.percentile_value, (int, float))
                or not 0 < self.percentile_value <= 100
                or not math.isfinite(self.percentile_value)
            ):
                raise ValueError("Percentile must be in (0, 100]")
        elif self.percentile_value is not None:
            raise ValueError("percentile_value is only valid for Percentile")
        for key in ("histogram_bins", "quantized_bins"):
            if type(getattr(self, key)) is not int:
                raise ValueError(f"{key} must be an integer")
        if (
            self.histogram_bins < 2
            or not 2 <= self.quantized_bins <= self.histogram_bins
        ):
            raise ValueError("Invalid histogram/quantized bin count")

    @classmethod
    def percentile(cls, value=99.999, **kwargs):
        return cls("Percentile", value, **kwargs)

    @classmethod
    def entropy(cls, **kwargs):
        return cls("Entropy", **kwargs)

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, value):
        return cls(**value)


@dataclass(frozen=True)
class AdaroundConfig:
    """Immutable fixed-encoding weight rounding settings; Torch loads on use.

    Attributes
    ----------
    steps, learning_rate : int, float
        Positive steps per layer and learning rate; defaults 10000 and 1e-3.
    warmup_fraction, regularization : float
        Defaults 0.2 and 0.01; warmup is in [0, 1), regularization is nonnegative.
    beta_start, beta_end : float
        Defaults 20 and 2; beta_start >= beta_end > 0.
    seed : int
        Nonnegative deterministic layer seed base; default 20260928.
    batch_size, window_samples, window_bytes, window_steps : int
        Positive limits; defaults 8, 32, 512 MiB and 100. Byte limits are bytes.
    device : str
        'auto' (default), 'cpu' or 'cuda'; auto follows the ORT providers.
        GPU index comes from OrtConfig, not a 'cuda:N' value here.
    atol, rtol : float
        Nonnegative local-operation parity bounds, defaults 1e-5 and 1e-4. The largest
        Torch/ORT difference in a layer output must be within atol + rtol times the
        largest ORT output magnitude.
    validation : str
        Strict by default. Functional smoke records finite numerical mismatches
        in each layer audit; shapes and dtypes must still match.
        All floating settings must be finite. Do not loosen bounds to hide failures.

    Examples
    --------
    >>> from opennpu_quant import AdaroundConfig
    >>> smoke = AdaroundConfig(steps=20, batch_size=2, window_samples=4, window_steps=5)
    >>> assert smoke.steps == 20  # reduced smoke run, not the reference protocol
    """

    steps: int = 10000
    learning_rate: float = 1e-3
    warmup_fraction: float = 0.2
    regularization: float = 0.01
    beta_start: float = 20.0
    beta_end: float = 2.0
    seed: int = 20260928
    batch_size: int = 8
    window_samples: int = 32
    window_bytes: int = 512 * 1024**2
    window_steps: int = 100
    device: str = "auto"
    atol: float = 1e-5
    rtol: float = 1e-4
    validation: str = "strict"

    def __post_init__(self):
        # Messages name the field; experiment validation prefixes "adaround.".
        for key in (
            "steps",
            "batch_size",
            "window_samples",
            "window_bytes",
            "window_steps",
        ):
            if type(getattr(self, key)) is not int or getattr(self, key) < 1:
                raise ValueError(f"{key} must be an integer >= 1")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be an integer >= 0")
        for key in (
            "learning_rate",
            "regularization",
            "beta_start",
            "beta_end",
            "warmup_fraction",
            "atol",
            "rtol",
        ):
            value = getattr(self, key)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValueError(f"{key} must be a finite number")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be > 0")
        if not 0 <= self.warmup_fraction < 1:
            raise ValueError("warmup_fraction must be in [0, 1)")
        for key in ("regularization", "atol", "rtol"):
            if getattr(self, key) < 0:
                raise ValueError(f"{key} must be >= 0")
        if not self.beta_start >= self.beta_end > 0:
            raise ValueError("beta_start must be >= beta_end > 0")
        if self.validation not in ("strict", "functional"):
            raise ValueError("validation must be strict or functional")
        if self.device not in ("auto", "cpu", "cuda"):
            raise ValueError("device must be auto, cpu or cuda")

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, value):
        return cls(**value)

    @property
    def identity(self):
        from opennpu_quant._io import object_hash

        return object_hash(self.to_dict())


@dataclass(frozen=True)
class QuantizationConfig:
    """Immutable INT8 QDQ policy with the same defaults as Scheme().

    Attributes
    ----------
    activation_precision, weight_precision : QuantPrecision
        Signed 8-bit only; defaults instantiate that supported precision.
    activation_symmetric, weight_symmetric : bool
        Activation defaults False and weight True; weights stay symmetric.
    activation_granularity, weight_granularity : str
        Activation is 'per_tensor'; weight is 'per_channel' (default) or 'per_tensor'.
    scope, representation : str
        Scope is 'all' (default) or 'basic'; representation is 'QDQ'.
    calibration : CalibrationConfig
        Defaults to Percentile 99.99, matching Scheme(). Pass CalibrationConfig()
        explicitly for MinMax range selection.
    activation_scale_policy, weight_scale_policy : str
        'float' (default), 'pot_nearest' or 'pot_ceil'; weight also allows 'pot_mse'.
    adaround : AdaroundConfig or None
        None means RTN only; a configuration enables subsequent fixed-encoding AdaRound.
    weight_group_size : None
        Must remain None; per-group weights are unsupported.
    placement : str
        'npu' (default) or 'independent'. 'npu' keeps the input encoding for
        value-moving operators and shares a Concat encoding where its inputs allow.
        'independent' quantizes every feature tensor with its own range (the 1.0.2 behavior). from_dict() reads a
        stored policy without this key as 'independent'.

    quantizer_sharing : str
        'legacy' (default) selects tensor statistics; 'groups' plans shared
        observers and range constraints before calibration. Requires explicit
        npu Q/DQ. See docs/quantizer-rules.md.
    fuse_activations : bool
        False (default) keeps Q/DQ between a producer and Relu/Clip/LeakyRelu.
        True explicitly selects the older fused-boundary policy; requires 'npu'.
        from_dict() preserves old stored 'npu' policies without this field as True.

    scheme() returns the engine's policy dict, not a public Scheme object.

    Examples
    --------
    >>> from opennpu_quant import QuantizationConfig, CalibrationConfig
    >>> config = QuantizationConfig(scope='all', weight_granularity='per_channel',
    ...     calibration=CalibrationConfig.percentile(99.99))
    >>> assert config.representation == 'QDQ'
    """

    activation_precision: QuantPrecision = field(default_factory=QuantPrecision)
    weight_precision: QuantPrecision = field(default_factory=QuantPrecision)
    activation_symmetric: bool = False
    weight_symmetric: bool = True
    activation_granularity: str = "per_tensor"
    weight_granularity: str = "per_channel"
    scope: str = "all"
    representation: str = "QDQ"
    calibration: CalibrationConfig = field(
        default_factory=lambda: CalibrationConfig.percentile(99.99)
    )
    activation_scale_policy: str = "float"
    weight_scale_policy: str = "float"
    adaround: AdaroundConfig | None = None
    weight_group_size: int | None = None
    placement: str = "npu"
    fuse_activations: bool = False
    quantizer_sharing: str = "legacy"

    def __post_init__(self):
        scale_policies(vars(self))
        if self.placement not in PLACEMENTS:
            raise ValueError("placement must be npu or independent")
        for key in ("activation_symmetric", "weight_symmetric", "fuse_activations"):
            if type(getattr(self, key)) is not bool:
                raise ValueError(f"{key} must be boolean (true or false)")
        if self.fuse_activations and self.placement != "npu":
            raise ValueError("fuse_activations requires npu placement")
        if self.quantizer_sharing not in ("legacy", "groups"):
            raise ValueError("quantizer_sharing must be legacy or groups")
        if self.quantizer_sharing == "groups" and (
            self.placement != "npu" or self.fuse_activations
        ):
            raise ValueError(
                "Shared quantizers require explicit npu Q/DQ placement (placement=npu, fuse_activations=False)"
            )
        if not isinstance(self.calibration, CalibrationConfig):
            raise TypeError("calibration must be CalibrationConfig")
        if self.adaround is not None and not isinstance(self.adaround, AdaroundConfig):
            raise TypeError("adaround must be AdaroundConfig or None")
        if (
            self.activation_precision != QuantPrecision()
            or self.weight_precision != QuantPrecision()
        ):
            raise ValueError("Only signed INT8 activation and weight are implemented")
        if not self.weight_symmetric or self.activation_granularity != "per_tensor":
            raise ValueError(
                "Only symmetric weight / per-tensor activation are implemented"
            )
        if self.weight_granularity not in ("per_tensor", "per_channel"):
            raise ValueError("Unsupported weight granularity")
        if self.weight_group_size is not None:
            raise ValueError("weight_group_size is only valid for per_group weights")
        if self.scope not in ("basic", "all") or self.representation != "QDQ":
            raise ValueError("Only basic/all ONNX QDQ are implemented")

    def to_dict(self):
        result = asdict(self)
        if self.quantizer_sharing == "legacy":
            result.pop("quantizer_sharing")
        return result

    @classmethod
    def from_dict(cls, value):
        values = dict(value)
        values.setdefault("placement", LEGACY_PLACEMENT)
        values.setdefault("fuse_activations", values["placement"] == "npu")
        for name in ("activation_precision", "weight_precision"):
            if name in values:
                values[name] = QuantPrecision(**values[name])
        if values.get("adaround") is not None:
            values["adaround"] = AdaroundConfig.from_dict(values["adaround"])
        if "calibration" in values:
            values["calibration"] = CalibrationConfig.from_dict(values["calibration"])
        return cls(**values)

    def scheme(self):
        """Flat policy dict consumed by quant.engine (not a public Scheme object)."""
        result = dict(
            scope=self.scope,
            activation_symmetric=self.activation_symmetric,
            weight_per_channel=self.weight_granularity == "per_channel",
            method=self.calibration.method,
        )
        if self.calibration.percentile_value is not None:
            result["percentile"] = self.calibration.percentile_value
        if (
            self.activation_scale_policy != "float"
            or self.weight_scale_policy != "float"
        ):
            result.update(
                activation_scale_policy=self.activation_scale_policy,
                weight_scale_policy=self.weight_scale_policy,
            )
        if self.adaround is not None:
            result["adaround"] = self.adaround.to_dict()
        if self.quantizer_sharing != "legacy":
            result["quantizer_sharing"] = self.quantizer_sharing
        # Omitted for the 1.0.2 placement, so its engine policy and identities stay the same.
        if self.placement != LEGACY_PLACEMENT:
            result["placement"] = self.placement
            if not self.fuse_activations:
                result["fuse_activations"] = False
        return result

    @property
    def name(self):
        method = self.calibration.method.lower()
        if self.calibration.percentile_value is not None:
            method += "_" + str(self.calibration.percentile_value).replace(".", "_")
        suffix = (
            ""
            if (self.activation_scale_policy, self.weight_scale_policy)
            == ("float", "float")
            else f"__as_{self.activation_scale_policy}__ws_{self.weight_scale_policy}"
        )
        if self.adaround is not None:
            suffix += "__adaround_" + self.adaround.identity[:16]
        if self.quantizer_sharing != "legacy":
            suffix += "__quantizer_" + self.quantizer_sharing
        if self.placement != LEGACY_PLACEMENT:
            suffix += "__placement_" + self.placement
            if not self.fuse_activations:
                suffix += "__separate_activations"
        granularity = {
            "per_tensor": "_w_pt_",
            "per_channel": "_w_pc_",
        }[self.weight_granularity]
        return (
            ("a_sym" if self.activation_symmetric else "a_asym")
            + granularity
            + method
            + suffix
        )
