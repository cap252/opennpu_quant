"""Select activation ranges (MinMax, Percentile, Entropy) from collected statistics."""

import contextlib
import sys
import numpy as np
from .config import CalibrationConfig
from ..ort.numerics import histogram_collector


def select_ranges(
    histograms, minmax_ranges, *, config: CalibrationConfig, activation_symmetric
):
    """Select activation ranges without changing the collected statistics."""
    if config.method == "MinMax":
        return minmax_ranges
    if histograms is not None and histograms.bins != config.histogram_bins:
        raise ValueError("Histogram bin count differs from calibration config")
    return _histogram_ranges(
        histograms,
        config.method,
        symmetric=activation_symmetric,
        percentile=config.percentile_value,
        quantized_bins=config.quantized_bins,
    )


def _histogram_ranges(histograms, method, *, symmetric, percentile, quantized_bins):
    if method not in ("Percentile", "Entropy"):
        raise ValueError("Expected Percentile or Entropy")
    if histograms is None or not histograms.rows:
        raise ValueError("No histogram samples")
    collector = histogram_collector(
        method=method.lower(),
        symmetric=symmetric,
        num_bins=histograms.bins,
        num_quantized_bins=quantized_bins,
        percentile=percentile,
        scenario="same",
    )
    for name, row in histograms.rows.items():
        if row["images"] <= 0 or row["count"] <= 0:
            raise ValueError("No histogram samples: " + name)
        if method == "Percentile":
            # Symmetric uses |x|; asymmetric trims both signed tails.
            key = "absolute" if symmetric else "signed"
            collector.histogram_dict[name] = (
                row[key],
                row[key + "_edges"],
                row["low"],
                row["high"],
            )
        else:
            # ORT's centered entropy search does not use the symmetric flag.
            collector.histogram_dict[name] = (
                row["signed"],
                row["signed_edges"],
                row["low"],
                row["high"],
                row["bound"],
            )
    # ORT prints progress; keep stdout for the CLI's JSON result.
    with contextlib.redirect_stdout(sys.stderr):
        thresholds = collector.compute_collection_result()
    # ORT appends histogram data after (low, high); only the first two are ranges.
    ranges = {}
    for name, limits in thresholds.items():
        low, high = map(float, limits[:2])
        if low > high:
            if method != "Percentile":
                raise ValueError("Inverted histogram threshold: " + name)
            # ORT takes the left edge of the upper percentile bin. Clipping
            # to observed extrema can then invert a narrow, one-sided range.
            # Include that bin's right edge, still excluding outlier bins.
            row = histograms.rows[name]
            key = "absolute" if symmetric else "signed"
            counts = row[key]
            cdf = np.cumsum(counts, dtype=np.float64) / counts.sum()
            tail = (100.0 - percentile) / 200.0
            p = percentile / 100.0 if symmetric else 1.0 - tail
            edge = float(row[key + "_edges"][np.searchsorted(cdf, p) + 1])
            low = max(float(row["low"]), -edge) if symmetric else low
            high = min(float(row["high"]), edge)
        ranges[name] = dict(lowest=low, highest=high)
    return ranges
