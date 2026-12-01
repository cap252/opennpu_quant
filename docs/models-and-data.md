# Prepare models and data

A new experiment needs a prepared dataset and an FP32 ONNX model bundle. This guide covers both, the files that make up a bundle and how to add your own model. Running experiments is covered in [Run experiments](run-pipeline.md).

## Prepare datasets

`data prepare` prepares data for execution: it checks the dataset layout, image counts, ground truth and the separation of calibration and evaluation images, then writes `<data>/<dataset>/manifest.json`. With `--download`, it also downloads the inputs for COCO 2017, VOC2012, ImageNet HF or LFW. Without this option it uses local files. LFW preparation also writes aligned face crops.

For both generation and evaluation configs, follow the order **download and extract → prepare the manifest → run**. `--download` combines the first two steps for supported datasets. Use the same `--data-dir` for preparation and execution. Release evaluation uses these locally prepared manifests and needs no other manifest files. Preparation checks calibration and validation inputs, but evaluating supplied ONNX models does not calibrate or train them.

### Download and prepare COCO 2017 or VOC2012

Run the command for the dataset you need. It downloads the archives, checks their SHA256 hashes, extracts the files into the required layout and prepares the manifest:

```bash
opennpu-quant data prepare coco --root /data/coco --download
opennpu-quant data prepare voc --root /data/voc --download
```

COCO uses its official S3 bucket. VOC2012 uses the [archive mirror](https://data.brainchip.com/dataset-mirror/voc/VOCtrainval_11-May-2012.tar) listed by TensorFlow Datasets, with a fixed checksum. For VOC, `--root` is the final dataset directory: the command places `JPEGImages/`, `SegmentationClass/` and `ImageSets/` directly under `/data/voc`. No manual extraction or directory renaming is needed.

A fresh COCO download includes the full training and validation archives plus annotations, about 20.4 GB in total. VOC2012 is about 2 GB. Allow additional disk space for the extracted files and temporary extraction. Calibration still uses the packaged list of 128 images, and preparation indexes the full evaluation set.

Existing required files are reused. Archives are cached under `<root>/.downloads` and checked before extraction. Rerunning the command can restore missing files from the cache. If an archive conflicts with an existing file, preparation stops without replacing that file. An interrupted archive download restarts on the next attempt.

### Manual downloads: COCO, WIDER FACE and VOC2012

WIDER FACE requires a separate download. The following sources also support manual preparation of COCO and VOC2012 if you already manage your own datasets. The training images supply calibration inputs, and the validation images and annotations supply evaluation inputs.

| Dataset | Download location | Files to obtain and extract |
|---|---|---|
| COCO 2017 | [Official downloads](https://cocodataset.org/#download) | `train2017.zip`, `val2017.zip`, `annotations_trainval2017.zip` (2017 Train/Val annotations) |
| WIDER FACE | [CUHK image archives](https://huggingface.co/datasets/CUHK-CSE/wider_face/tree/main/data), [official evaluation tools archive](https://mmlab.ie.cuhk.edu.hk/projects/WIDERFace/support/eval_script/eval_tools.zip) | `WIDER_train.zip`, `WIDER_val.zip`, and the official evaluation tools archive `eval_tools.zip` containing the validation `.mat` ground truth |
| VOC2012 | [Official development kit and data](https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/voc2012/#devkit), [checksum-verified archive mirror](https://data.brainchip.com/dataset-mirror/voc/VOCtrainval_11-May-2012.tar) used by `--download` | `VOCtrainval_11-May-2012.tar`, which includes images, segmentation masks and split lists |

Extract the COCO archives under one root so that it contains `train2017/`, `val2017/` and `annotations/instances_val2017.json` directly. Use the instance annotations for the detection and instance-segmentation models in `cnn30`.

For WIDER FACE, keep `WIDER_train/images/` and `WIDER_val/images/` under the dataset root. Place the evaluation tools at `<root>/eval_tools/`. Its `ground_truth/` directory must contain `wider_face_val.mat`, `wider_easy_val.mat`, `wider_medium_val.mat` and `wider_hard_val.mat`. The text annotations in `wider_face_split.zip` do not replace these `.mat` files.

Extract VOC2012 so that `VOCdevkit/VOC2012/` contains `JPEGImages/`, `SegmentationClass/` and `ImageSets/Segmentation/val.txt`. Pass the `VOC2012` directory itself as `--root`.

### Prepare local datasets

After downloading and extracting the files, run only the commands for the datasets you need and replace the paths with your own. These commands check existing files and write manifests. They do not download datasets.

```bash
opennpu-quant data prepare imagenet --root /data/imagenet --source folder
opennpu-quant data prepare coco --root /data/coco
opennpu-quant data prepare widerface --root /data/widerface
opennpu-quant data prepare voc --root /data/VOCdevkit/VOC2012
```

cnn30 uses ImageNet, COCO, WIDER FACE, VOC2012 and LFW.

Use the same `--home` or `--data-dir` for preparation and execution. Preparation always indexes the full validation set, even if a later run evaluates only a few samples with `--limit`. `--limit` uses a prefix of the manifest, except for LFW ([LFW](#lfw)).

| Dataset | Download through this CLI | Required layout | Full evaluation | Calibration |
|---|---|---|---:|---|
| ImageNet folder | No | `train/<wnid>/`, `val/<wnid>/` or `validation/` | 50,000 images | 1,000 training images selected with seed 20260917 |
| ImageNet HF | `--source hf --download` | `train_images/`, `validation_images/` and label information. Use `--source hf` | 50,000 images | Packaged fixed list of 1,000 images |
| COCO | `--download` | `train2017/`, `val2017/`, `annotations/instances_val2017.json` | 5,000 images | Packaged fixed list of 128 training images |
| WIDER FACE | No | `WIDER_train/images/`, `WIDER_val/images/` and the official `.mat` ground truth | 3,226 images | Packaged fixed list of 128 training images |
| VOC2012 | `--download` | `JPEGImages/`, `SegmentationClass/`, `ImageSets/Segmentation/val.txt` | 1,449 images | Packaged fixed list of 128 training images |
| LFW | `--download` | `pairs.txt`, `data/lfw_funneled/`, `lfw_funneled.json` landmarks | 6,000 pairs (15,402 views) | Packaged 128 images that do not appear in any evaluation pair |

The two ImageNet layouts select different calibration images. Matching statistics from another run requires the same list, order and preprocessing, not just the same dataset.

### Download ImageNet or LFW

For ImageNet HF, first obtain access on the [ImageNet dataset page](https://huggingface.co/datasets/ILSVRC/imagenet-1k). From the repository root, install the data dependencies, activate the environment and authenticate with an access token using [huggingface-cli login](https://huggingface.co/docs/huggingface_hub/v0.29.3/en/guides/cli#huggingface-cli-login). Use `--device cpu` for a CPU environment.

```bash
./setup.sh --device cuda --data
source .venv/bin/activate
huggingface-cli login
opennpu-quant data prepare imagenet --root /data/imagenet-hf --source hf --download
```

This command downloads the inputs and prepares their manifest. The downloader saves the fixed 1,000 calibration images from the training split and all 50,000 validation images. An existing ImageNet HF download can be prepared again with the same command without `--download`.

For LFW, the base setup already includes the preparation dependencies. On a Haswell-compatible Linux x86_64 CPU, use the reference alignment setting below. The command downloads the source files, aligns the faces and prepares the manifest. See [Reproduce LFW alignment](#reproduce-lfw-alignment) for other CPUs and input-hash validation.

```bash
OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1 \
  opennpu-quant data prepare lfw_mobilefacenet --root /data/lfw --download
```

### LFW

The CPU and CUDA `setup.sh` profiles include `scikit-image==0.25.2` for alignment. It is also part of the package's `images` extra. Preparation checks this dependency before downloading or reading the full dataset.

Preparation writes aligned 112×112 face crops into the data directory. `--download` fetches the pair list, images and landmarks from fixed URLs and checks their SHA256 hashes. If any image fails to align, preparation records the failures and writes no manifest.

A full evaluation scores all 6,000 pairs from 15,402 original and horizontally flipped image views. It reports `verification_accuracy`, with thresholds selected over ten folds, and `fixed_angle_accuracy` ([MobileFaceNet on LFW](model-reference.md#notes-on-specific-models)). LFW accuracy always needs all pairs.

### Reproduce LFW alignment

The pinned package versions do not fix NumPy/OpenBLAS CPU dispatch. Face alignment estimates a similarity transform with NumPy linear algebra. Different OpenBLAS kernels can change a few crop pixels and affect verification accuracy even when the source JPEGs, landmarks and pairs match.

The reference crops were aligned with the OpenBLAS `Haswell` kernel. On a Haswell-compatible Linux x86_64 CPU, prepare matching inputs with the variables set before Python starts:

```bash
OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1 \
  opennpu-quant data prepare lfw_mobilefacenet --root /data/lfw --download \
  --data-dir workspace/data
```

This setting applies to preparation. The prepared PNGs retain the resulting pixels. Changing an inference process's environment does not repair previously prepared crops. Keep previous results and manifests unchanged and use a new `--data-dir` when checking an alternate alignment environment.

Compare the `crop_sha256` values for every image in `lfw_mobilefacenet/alignment.json`, as well as source images, pair/fold order and original/flip views, before claiming input equivalence between servers. On another CPU or with different numerical libraries, validate these hashes instead of assuming that matching package versions guarantee identical aligned inputs.

Preparation also compares all crops with the reference crops. `alignment.json` records `crop_identity`, a SHA256 over the per-image `crop_sha256` values sorted by image key, and `matches_reference_crops`. `alignment_environment.json` records the OpenBLAS kernel, the detected CPU features and the numerical variables such as `OPENBLAS_CORETYPE` used for alignment, and is not part of the dataset identity. `data prepare` prints `matches_reference_crops` and `openblas_core`, and warns when the crops differ. A mismatch does not stop preparation: the crops remain valid inputs, but their LFW accuracy is not directly comparable with results from the reference crops.

### Full LFW evaluation only

Use the full manifest with `run --limit full` (or `--limit 6000`) or `evaluation.limit: null`. A numeric limit of 6,000 or more includes all pairs. A smaller effective limit is rejected before any model calibrates or infers, including mixed-model requests. For generation configs, omitting `--limit` uses the experiment's `evaluation.limit`. Evaluation configs default to the full dataset.

The complete pair order, ten folds and both image views are preserved. Calibration still uses the separate 128-image split. For small checks, select `--models resnet18,yolov5s`.

Partial LFW manifests and results are rejected for execution, reporting and comparison. Prepare the full dataset with the commands above.

## Export FP32 ONNX

```bash
opennpu-quant export resnet18
```

Export verifies the recipe's pinned checkpoint and source, then creates the ONNX bundle. `--validation strict` (default) and `--validation functional` are compatibility choices with the same checks. Both report finite framework-to-ONNX differences in the console and `model.json` without rejecting export. Shape, dtype, non-finite output, graph conversion and partition errors stop export.

Export checks use CPU fixtures and do not establish GPU execution or full-dataset accuracy. For GPU evaluation, run the exported network with `--device cuda:0`. Host graphs remain on CPU.

Export folds operators that NPU kernels run inside a convolution. In the network graph, a BatchNormalization after a Conv, a channel or scalar constant multiplied with or added to a Conv output, and a channel constant added before a Conv that has no padding and no groups move into that Conv's weights and bias. A shape-preserving Reshape or Identity between them is removed with them. Folding runs after the network graph is cut from the CPU host graphs, so the host graphs stay as exported, and the partition check compares the folded network with the original outputs. It allows each element 1e-5 plus 1e-4 of its own magnitude. Folding changes float32 rounding in each convolution, so for the fixed-input recipes described below the absolute part becomes 1e-5 times the output's largest magnitude when that magnitude exceeds 1.

Every exported `network.onnx` then runs onnxsim until the graph stops changing, at most four times. The network pass preserves public inputs, output names and dtypes, and runtime-overridable initializer defaults. Defaults are temporarily removed from the initializer list during onnxsim so constant folding cannot freeze runtime overrides, then restored unchanged. After simplification, Conv folding runs again and the remaining-operator check inspects this final graph. Each fixture compares the network outputs before simplification and after the second folding pass as well as the complete partitioned result. A mismatch stops export before saving the graphs. Host graphs are not simplified by this network pass.

The recipe `export.simplify` flag controls a separate, optional full-graph pass before partitioning. Setting it to false does not disable network cleanup. Both passes honor `export.skipped_optimizers` and `export.simplify_optimization`. YOLOv3-Tiny excludes `fuse_pad_into_pool` because explicit zero padding and implicit MaxPool padding differ for negative values.

`model.json` lists folded operators under `validation.transformations.folded_into_conv` and the onnxsim pass counts under `validation.transformations.simplify_passes` (optional full graph) and `validation.transformations.network_simplify_passes` (network). Export stops when the network graph still contains a BatchNormalization or a foldable constant operator, and names the node.

A recipe that sets `export.dynamic_spatial: true` and a fixed `input.shape` is traced with symbolic spatial axes and then folded at the fixed size. The network input gets the fixed dimensions, and every value computed from a Shape or Size operator becomes a constant. Constant shape outputs that the postprocess graph reads become constants of that graph, and the postprocess graph is folded for the fixed sizes too. Weights are unchanged. A seeded input and every export fixture must give bit-identical network and host outputs before and after folding, so the fixtures must have the fixed shape. `model.json` records the fold under `validation.transformations.fixed_input`. The five fixed-input CNN30 recipes are exported this way. A recipe with a `calibration` network also keeps the traced network under that name, and `tools/fold_fixed_spatial.py` keeps the source network there.

Running `export` again converts the model again. To evaluate a bundle you already have, skip export and follow [Evaluate an existing ONNX model](run-pipeline.md#evaluate-an-existing-onnx-model). Use `--weights FILE` to reuse an identical source checkpoint, or `--source-dir DIR` for a clean checkout at the pinned commit. Recipes whose `source` has an `archive_sha256` (YOLOv3-Tiny, YOLOX, YOLOv7-face, YOLOv5s-seg, U-Net-ResNet50, DeepLabV3-ResNet50 and FCN-ResNet50) compare that checkout file by file with the pinned GitHub source archive. Export reads the archive from `DIR.zip` next to the checkout. When that file is missing, export uses or downloads `<weights-dir>/sources/<model>/<commit>.zip`. Keep either file for an offline export.

### Extra export environments

You need these environments only to export models.

| Models | Environment |
|---|---|
| torchvision classifiers and other base Torch models | Included in the `setup.sh` environment |
| timm models, additional YOLO models, NanoDet and others | [export-extended-linux-py311.txt](../requirements/export-extended-linux-py311.txt) |
| The two MMSeg models | A separate interpreter. Follow the Torch 2.1.0 and compiled MMCV 2.1.0 installation order in [export-mmseg.txt](../requirements/export-mmseg.txt) |
| TF SSD and DeepLab | The TensorFlow/tf2onnx packages in the setup environment, or a separate interpreter selected with `--python` if they conflict |

A separate TensorFlow export interpreter selected with `--python` must also have `onnxsim==0.4.36` installed. Default network cleanup uses it for both TF SSD and DeepLab.

The setup environment does not require or install pip. From the repository root, select the same uv executable that setup uses and specify the destination interpreter explicitly. If uv was downloaded by setup, it is at `.tools/uv` and may not be on `PATH`.

```bash
if command -v uv >/dev/null 2>&1; then
  UV_BIN=uv
else
  UV_BIN="$PWD/.tools/uv"
fi
"$UV_BIN" pip install --python "$PWD/.venv/bin/python" \
  -r requirements/export-extended-linux-py311.txt
```

For MMSeg, create a separate environment and use the ordered install commands in [export-mmseg.txt](../requirements/export-mmseg.txt). Every install command must target that environment, not the main `.venv`.

```bash
"$UV_BIN" venv --python 3.11 workspace/mmseg-venv
"$UV_BIN" pip install --python workspace/mmseg-venv/bin/python \
  torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cpu
"$UV_BIN" pip install --python workspace/mmseg-venv/bin/python \
  mmcv==2.1.0 -f https://download.openmmlab.com/mmcv/dist/cpu/torch2.1/index.html
"$UV_BIN" pip install --python workspace/mmseg-venv/bin/python \
  -r requirements/export-mmseg.txt
opennpu-quant export deeplabv3_r50_voc --python "$PWD/workspace/mmseg-venv/bin/python"
```

With `--python`, export runs in that interpreter, while quantization and evaluation stay in the main environment. Do not use `mmcv-lite` for MMSeg. The TF DeepLab export checks its output on VOC validation images, so prepare VOC first.

## Model bundles and recipes

```text
<models-dir>/<model>/
├── network.onnx          Quantization and inference target
├── preprocess.onnx       Optional CPU input graph
├── postprocess.onnx      Optional CPU output graph
├── calibration.onnx      Optional traced network for calibration on source inputs
├── model.json            Export validation, file hashes and the network input map
└── recipe.yaml           Optional local recipe
```

Include the host graphs a model needs, using the file names in its recipe. If `model.json` exists, loading the bundle verifies the graph hashes and takes the network input map from it. Otherwise the recipe's `network_input_map` applies, and a model with a CPU preprocess graph needs one of the two: without them the bundle stops instead of feeding the raw input to the network. It also stops when the map names a tensor that is neither the recipe input nor a preprocess graph output. Quantization changes only `network.onnx`, and the CPU host graphs stay in FP32. For some models the recipe input differs from the actual network input, and the [model reference](model-reference.md) lists both.

With `calibration.source_inputs`, a fixed-input model with a `calibration` network reads its calibration images through the traced network with the recipe's `calibration.preprocess`, the source model's own preprocessing. The folded network then takes the traced network's statistics. Under `legacy` each tensor takes those of the tensor with the same name. Under `groups` each quantizer group takes those of the group with the same definition, with consumer edges identified by operator and outputs. The run stops if any observation differs. AdaRound also runs on the traced network. Its codes replace the folded network's codes after a check that both RTN graphs hold the same encodings. Evaluation always uses the folded network and the fixed input.

A recipe defines the inputs, preprocessing, graph boundaries, decoder, metric and source checkpoint ([Recipe keys](model-reference.md#recipe-keys)). See the packaged [ResNet-18 recipe](../src/opennpu_quant/resources/models/resnet18.yaml) for an example. A local recipe overrides the bundle settings of a packaged model, as described in [Precedence and local recipes](evaluation-profiles.md#precedence-and-local-recipes).

The five [fixed-input models](model-reference.md#fixed-input-models) are checked with square, landscape and portrait source images during export. Each image produces the declared fixed tensor shape. Custom dynamic recipes retain resolution checks and per-sample cache shapes. For a folder exported by 1.1.0 with dynamic spatial inputs, `python tools/fold_fixed_spatial.py SOURCE_MODELS TARGET_MODELS MODEL` applies the export's fold without the checkpoint, and compares the graphs on seeded inputs because it has no export fixtures. To convert an evaluation catalog instead, `python tools/make_fixed_spatial_bundle.py CATALOG OUTPUT` writes a new bundle in which the five networks take the fixed inputs and keep their nodes, weights and encodings.

## Add a custom model

1. Place the ONNX file and any host graphs in `<models-dir>/<name>/`.
2. Copy a similar packaged recipe to `recipe.yaml` and edit the name, input, preprocessing, decoder and graph mappings. When the copy gets a different model name, remove its `decode.profile` so that the evaluation behavior is selected from `decode.kind`.
3. Copy an experiment file, add the model and its percentiles under `percentiles.<model>`, and give the experiment a new name ([Configuration reference](configuration.md#example-change-a-percentile)).
4. Check the settings with `opennpu-quant run -c my_experiment.yaml --models my_model --dry-run`, then verify inputs, outputs and evaluation on a small run.

If no built-in decoder fits the model's outputs, write a custom evaluator with the [Python API](api.md). For custom `module:function` preprocessing, disable input caching with `--no-input-cache` or `calibration.input_cache.enabled: false`. Its implementation cannot be verified for result reuse. Use a new output directory or `--force` when running it again. Unsupported operators and other graph limits are listed in [Common limitations for custom models](quantization.md#10-common-limitations-for-custom-models).
