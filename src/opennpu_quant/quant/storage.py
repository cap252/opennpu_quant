from contextlib import contextmanager
from pathlib import Path
import tempfile
import shutil
from dataclasses import fields
from .._identity import ORT_CODE, source_hashes
from .._io import atomic_json, object_hash, read_json, sha256
from .._locking import cache_lock
from ..ort.session import environment
from .calibration import load_statistics, validate_statistics

# Source files whose changes invalidate cached statistics.
STATISTICS_CODE = (
    "quant/calibration.py",
    "quant/histograms.py",
    "quant/engine.py",
    "quant/groups.py",
    *ORT_CODE,
)


def statistics_key(model_identity, samples_identity, bins, ort, *, quantizer_plan=None):
    """Cache key: model, ordered inputs, bins, ORT profile and the statistics code."""
    return object_hash(
        [
            model_identity,
            samples_identity,
            bins,
            environment(ort),
            source_hashes(*STATISTICS_CODE),
            quantizer_plan,
        ]
    )


def save_statistics(stats, directory):
    """Publish the completion manifest after writing statistics and hashes."""
    directory = Path(directory).resolve()
    with cache_lock(directory / ".lock"):
        parent = directory / "generations"
        parent.mkdir(parents=True, exist_ok=True)
        generation = Path(
            tempfile.mkdtemp(prefix=stats.statistics_identity + "-", dir=parent)
        )
        published = False
        try:
            stats.histograms.save(generation / "histograms.npz")
            atomic_json(
                generation / "statistics.json",
                {
                    f.name: getattr(stats, f.name)
                    for f in fields(stats)
                    if f.name != "histograms"
                },
            )
            hashes = {
                n: sha256(generation / n)
                for n in ("histograms.npz", "histograms.json", "statistics.json")
            }
            atomic_json(
                directory / "complete.json",
                dict(generation=str(generation.relative_to(directory)), files=hashes),
            )
            published = True
        finally:
            if not published:
                # An interruption immediately after pointer replacement must not
                # delete the newly committed generation.
                try:
                    published = read_json(directory / "complete.json").get(
                        "generation"
                    ) == str(generation.relative_to(directory))
                except (OSError, ValueError):
                    published = False
                if not published:
                    shutil.rmtree(generation, ignore_errors=True)


def read_statistics(directory, model, *, config, ort, samples_identity=None):
    with _open_statistics(directory) as stats:
        validate_statistics(
            model, stats, config=config, ort=ort, samples_identity=samples_identity
        )
        return stats


@contextmanager
def _open_statistics(directory):
    """Hold the shared generation lock through payload and consumer validation."""
    directory = Path(directory)
    with cache_lock(directory / ".lock", shared=True):
        proof = read_json(directory / "complete.json")
        generation = (directory / proof["generation"]).resolve()
        if not generation.is_relative_to(directory.resolve()):
            raise ValueError("Unsafe statistics path")
        if set(proof["files"]) != {
            "histograms.npz",
            "histograms.json",
            "statistics.json",
        }:
            raise ValueError("Incomplete statistics manifest")
        if any(
            sha256(generation / n) != digest for n, digest in proof["files"].items()
        ):
            raise ValueError("Statistics payload was modified")
        yield load_statistics(generation)
