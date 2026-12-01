"""Give FP32 model folders exported with dynamic spatial inputs their fixed recipe input.

`opennpu-quant export` folds these models itself. This tool converts folders that were
exported before, for example by 1.1.0, without the original checkpoints. It applies the
same fold as export (`opennpu_quant.export.fixed_input`): the network gets the fixed input
of each listed model's packaged recipe, and its shape computations become constants.
Network and postprocess outputs must stay identical bit for bit on the fold's seeded input
and on further seeded inputs, because no export fixtures are available here. Weights are
unchanged. A recipe with a calibration network keeps the source network there, byte for
byte. Existing output directories are rejected.

    python tools/fold_fixed_spatial.py SOURCE_MODELS TARGET_MODELS MODEL [MODEL ...]
"""

import argparse
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
import onnx

from opennpu_quant._io import sha256
from opennpu_quant.export.fixed_input import check_fixtures, fold
from opennpu_quant.models.spec import ModelSpec

# Seeds of the extra comparison inputs. The fold itself uses fixed_input.SEED.
FIXTURE_SEEDS = (1, 2, 3)


def fixtures(network, shape):
    name = network.graph.input[0].name
    return [
        {name: np.random.default_rng(seed).normal(size=shape).astype(np.float32)}
        for seed in FIXTURE_SEEDS
    ]


def convert(source, target, recipe):
    manifest = json.loads((source / "model.json").read_text())
    for name, digest in manifest["files"].items():
        if sha256(source / name) != digest:
            raise ValueError(f"Source graph hash mismatch: {source / name}")
    traced = onnx.load(str(source / "network.onnx"))
    if "calibration" in recipe:
        # The calibration network reads source images of any size.
        dims = traced.graph.input[0].type.tensor_type.shape.dim
        axes = (2, 3) if recipe["input"]["layout"] == "NCHW" else (1, 2)
        if any(dims[i].HasField("dim_value") for i in axes):
            raise ValueError(
                f"Calibration needs a source network with symbolic spatial axes: {source}"
            )
    post_path = source / "postprocess.onnx"
    postprocess = onnx.load(str(post_path)) if post_path.exists() else None
    network, post, record = fold(traced, postprocess, recipe["input"]["shape"])
    record["seeded_fixtures_identical"] = check_fixtures(
        (traced, postprocess),
        (network, post),
        fixtures(network, recipe["input"]["shape"]),
    )
    target.mkdir(parents=True)
    onnx.save(network, str(target / "network.onnx"))
    files = {"network.onnx": sha256(target / "network.onnx")}
    if post is not None:
        onnx.save(post, str(target / "postprocess.onnx"))
        files["postprocess.onnx"] = sha256(target / "postprocess.onnx")
    if "calibration" in recipe:
        name = recipe["calibration"]["network"]
        shutil.copyfile(source / "network.onnx", target / name)
        files[name] = sha256(target / name)
    for name in manifest["files"]:
        if name not in files:
            shutil.copyfile(source / name, target / name)
            files[name] = manifest["files"][name]
    validation = dict(manifest.get("validation", {}))
    validation["transformations"] = dict(
        validation.get("transformations", {}), fixed_input=record
    )
    # Shape outputs that moved into the postprocess graph are no network outputs now.
    ends = [o.name for o in network.graph.output]
    outputs = {"network_outputs": ends} if "network_outputs" in manifest else {}
    if "network_outputs" in validation:
        validation["network_outputs"] = ends
    (target / "model.json").write_text(
        json.dumps(
            dict(
                manifest,
                files=files,
                validation=validation,
                source_files=manifest["files"],
                **outputs,
            ),
            indent=1,
        )
        + "\n"
    )
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("models", nargs="+")
    args = parser.parse_args(argv)
    if args.target.exists():
        raise SystemExit(f"Target exists: {args.target}")
    args.target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.target.parent) as temp:
        stage = Path(temp) / "models"
        for name in args.models:
            recipe = ModelSpec.load(name).recipe
            if any(type(d) is not int or d < 1 for d in recipe["input"]["shape"]):
                raise SystemExit(f"{name}: the packaged recipe has no fixed input")
            record = convert(args.source / name, stage / name, recipe)
            print(
                name,
                json.dumps(
                    {k: record[k] for k in ("input", "nodes_before", "nodes_after")}
                ),
            )
        stage.rename(args.target)


if __name__ == "__main__":
    main()
