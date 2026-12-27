# Reproducing SC²

[README](../README.md) · [All 40 IQA results](../results/iqa.csv) · [Model definitions](../sc2iqa/encoders.py)

## Environment

Python 3.12 is the reference interpreter. The core NumPy API and tests do not need a GPU. To use the versions of the main libraries used for the paper, install the appropriate PyTorch 2.8.0 and torchvision 0.23.0 build for your machine, then run:

```bash
python -m pip install -r requirements.txt
python -m pip install -e ".[models,bench,test]"
```

Running `python -m sc2iqa` is equivalent to `sc2`. Run `sc2 score --help`, `sc2 calibrate --help` or `sc2 evaluate --help` for the complete options. Use one encoder instance per worker. Some models update their position grids as the input size changes.

## Checkpoints

The model ID selects both the preprocessing adapter and the direction file. A direction belongs to a **specific checkpoint**, not just an embedding dimension. Use `--weights` to bypass downloads. The argument is a file for the first three entries and a directory for the remaining five.

| Model ID | Source | Local input |
|:--|:--|:--|
| `RN50` | OpenAI CLIP RN50 | `RN50.pt` |
| `ViT-L-14` | OpenAI CLIP ViT-L/14 | `ViT-L-14.pt` |
| `OpenCLIP-B32-laion400m` | OpenCLIP ViT-B/32 QuickGELU, LAION-400M epoch 31 | `vit_b_32-quickgelu-laion400m_e31-d867053b.pt` |
| `SigLIP-B16-224` | [google/siglip-base-patch16-224](https://huggingface.co/google/siglip-base-patch16-224) | Transformers snapshot |
| `ViT-B-16-SigLIP2` | [timm/ViT-B-16-SigLIP2](https://huggingface.co/timm/ViT-B-16-SigLIP2) | OpenCLIP snapshot |
| `PE-Core-B-16` | [timm/PE-Core-B-16](https://huggingface.co/timm/PE-Core-B-16) | OpenCLIP snapshot |
| `EVA02-B-16` | [timm/eva02_base_patch16_clip_224.merged2b_s8b_b131k](https://huggingface.co/timm/eva02_base_patch16_clip_224.merged2b_s8b_b131k) | OpenCLIP snapshot |
| `MobileCLIP2-S2` | [timm/MobileCLIP2-S2-OpenCLIP](https://huggingface.co/timm/MobileCLIP2-S2-OpenCLIP) | OpenCLIP snapshot |

The [registry](../sc2iqa/encoders.py) pins SHA-256 digests for the three checkpoint files and immutable Hub revisions for the five snapshots. The RN50 and ViT-L/14 adapters construct the named OpenCLIP architectures and load the OpenAI files explicitly. The main experiment uses GELU in these model definitions. OpenAI weights were trained with [QuickGELU](https://github.com/mlfoundations/open_clip#usage). The activation check below recomputes the text direction for both models and the ViT-L/14 visual features. Do not score QuickGELU features with the bundled GELU axes. A local snapshot must include its configuration, tokenizer files and safetensors weights. Use the exact revision in the registry.

## Datasets

Obtain the datasets from their distributors and follow their terms of use. The repository does not include the benchmark datasets. Use their parent directory as `--root`. You only need the datasets for the commands you run.

```text
datasets/
├── TID2013/distorted_images/              # I01_01_1.bmp, ..., i25_24_5.bmp
├── TID2013/reference_images/              # for the reference control only
├── CSIQ/
│   ├── csiq.DMOS.xlsx
│   └── dst_imgs/                           # distortion subfolders
├── kadid10k/
│   ├── dmos.csv
│   └── images/
├── LIVEC/
│   ├── Data/
│   │   ├── AllImages_release.mat
│   │   └── AllMOS_release.mat
│   └── Images/
├── koniq10k/
│   ├── koniq10k_scores_and_distributions.csv
│   └── 1024x768/
└── SPAQ/
    ├── Annotations/MOS and Image attribute scores.xlsx
    └── TestImage/
```

| CLI dataset | Images | Protocol |
|:--|--:|:--|
| `tid2013` (calibration only) | 3,000 | 25 scenes × 24 distortion types × 5 versions. Group by scene and type. |
| `csiq` | 866 | Negate DMOS from the `all_by_distortion` sheet. |
| `kadid10k` | 10,125 | The published `dmos` field already assigns higher values to better images. |
| `live_challenge` | 1,162 | Exclude the seven practice images `t1.bmp` through `t7.bmp`. |
| `koniq10k` | 10,073 | Use `MOS_zscore` and the 1024 × 768 release. |
| `spaq` | 11,125 | Use `MOS`. `Dataset/TestImage` is also supported. |

The native loaders verify the image counts and reject missing files. The TID2013 filename index establishes a deterministic row order. High and low are selected **by the model**, not by the distortion level. If scores tie, the first occurrence wins. No calibration image is needed to use the supplied directions.

## Five-database evaluation

Example for RN50 on CUDA. For ViT-L/14, set `encoder=ViT-L-14`. The explicit `--fp16` flag selects the default on these two CUDA models. For CPU or the other six models, remove `--device cuda --fp16`. Use a new output directory for a new set of predictions.

```bash
encoder=RN50
for db in csiq kadid10k live_challenge koniq10k spaq
do
    sc2 evaluate --model "$encoder" --device cuda --fp16 \
        --root datasets --dataset "$db" \
        --cache "cache/$encoder-$db.npz" \
        --predictions "runs/$encoder-$db.csv"
done
```

Each command emits a JSON summary and optionally a CSV with `path,mos,initial,sc2`. Compute Spearman and Pearson correlations within each database without a fitted nonlinear mapping. Average the five coefficients per encoder. Do not pool MOS across databases. [Reference scores](../results/iqa.csv) are recorded to nine decimal places.

## Numerical details

- Convert to RGB. If the shorter side exceeds 448 pixels, reduce it to 448 using Lanczos, keeping the aspect ratio. Round both dimensions to the nearest integer. There is no upsampling, padding or center crop. Inputs must have a short side of at least 64 pixels. Very wide panoramas can require a smaller batch size.
- Split the resized image at the integer midpoint of each dimension. The bottom and right halves receive any extra pixel. Encode the full frame and four quadrants at their own sizes. For CLIP, interpolate the original spatial position table, not a previous resized table. Keep its class position unchanged.
- Normalize each embedding before averaging. The global image and each quadrant contribute one fifth. The norm of the mean is preserved. The initial and calibrated scores use the same mean feature.
- Each bundled NPZ contains only `model`, the unit text vector `t` and the unscaled correction `m`. The direction is `unit(t + m)`. Rebuilding it from raw images may change near-tied endpoint choices because of device, batch shape, image decoder or precision. Use the bundled direction to separate these effects from test-time inference.
- On CUDA, RN50 and ViT-L/14 use OpenCLIP's `pure_fp16` weights by default. Input normalization, embedding normalization, averaging and the final projection all use FP16. The calibrated direction is cast once for online scoring. The CLI stores FP16 pooled features and projects them against FP16 directions, including when reading an existing cache.
- `--fp32` (Python: `fp16=False`) selects FP32 encoding with NumPy reference pooling and projection. This is also the default on CPU and for the other six encoders. Explicit `--fp16` on an unsupported device or encoder is an error.
- Offline direction estimation and correlation statistics use double precision. The released results use the original experiment features and directions. Table C.2 times the CUDA FP16 path from image encoding through scoring on RN50 (48.27 FPS) and ViT-L/14 (38.55 FPS). Each run used an RTX 5880 Ada, 50 warm-up images and three passes over 500 decoded LIVE Challenge images, with per-image synchronization. Timings include preprocessing and transfers but exclude image decoding and calibration. FP16 can change near-ties, so the speed runs do not replace the original accuracy measurements.

## Custom data

Use a UTF-8 CSV. Relative image paths are interpreted relative to the CSV file, **not** the shell working directory. Use separate calibration and evaluation images.

**Calibration** (`groups.csv`): each group must contain at least two versions of a scene. IDs must distinguish distortion types within a scene. No level labels are required.

```csv
path,group
images/bridge-a.jpg,bridge-blur
images/bridge-b.jpg,bridge-blur
images/street-a.jpg,street-noise
images/street-b.jpg,street-noise
```

**Evaluation** (`test.csv`): use higher-is-better scores. Negate lower-is-better ratings before writing the manifest.

```csv
path,mos
test/first.jpg,72
test/second.jpg,45
test/third.jpg,64
```

```bash
sc2 calibrate --manifest groups.csv --model RN50 \
    --output runs/custom.npz --cache cache/source.npz
sc2 evaluate --manifest test.csv --model RN50 \
    --axis runs/custom.npz --cache cache/target.npz
sc2 evaluate --manifest test.csv --model RN50 --cache cache/target.npz
```

`--cache` stores pooled image features only. The example evaluates two directions with a single target extraction. The cache key includes the model, resolved device, precision, local weights path, and ordered image paths, sizes and modification times. Use a new cache path when switching precision or upgrading from the older mixed-precision encoder. The CLI refuses incompatible caches and never overwrites output files.

To rebuild only the correction using cached calibration features and the supplied text direction, use `--bundled-text` with `sc2 calibrate`. To design a new prompt set, use `Encoder.text(pairs)` with a list of positive/negative tuples and pass its result to `calibrate`. Always refit the endpoints after changing the text direction.

## Additional experiments

Run the two throughput jobs separately on an idle CUDA device. The input order is the original LIVE Challenge release order excluding the seven practice images. The benchmark samples 550 distinct indices with NumPy seed 20261223 and excludes the first 50 from timing.

```bash
python examples/throughput.py --root datasets --model RN50
python examples/throughput.py --root datasets --model ViT-L-14
python examples/controls.py --root datasets --model RN50 --cache cache/controls --output rn50.csv
```

The last command runs the public prompt test in Table E.2 and the angle-controlled diagnostic in Appendix G.2 on TID2013 and the five IQA benchmarks. It does not run the group-count sweep in Table E.4. Run once per encoder with a distinct output CSV. For each prompt pool, average over partitions within each encoder and database before averaging over the 40 cells. The public words in [public_pairs.tsv](../examples/public_pairs.tsv) come from [PyIQA](https://github.com/chaofengc/IQA-PyTorch/blob/main/pyiqa/archs/clipiqa_arch.py) and [TorchMetrics](https://github.com/Lightning-AI/torchmetrics/blob/v1.7.4/src/torchmetrics/functional/multimodal/clip_iqa.py). The single contrast uses the first TorchMetrics row. These are prompt controls, not the original methods. For the covariance comparison, `pca` and `cov` borrow the rotation angle from SC², and `range` verifies the reconstruction of `joint`.

For Table E.1(b), run the following with each encoder and a new output path:

```bash
python examples/controls.py --root datasets --model RN50 --cache cache/controls --output rn50_levels.csv --all-levels
```

Each TID2013 partition uses each image once. The five columns in a group now correspond to five different severity levels. The initial score still selects both endpoints. For `scene` and `type`, we keep the original scene and distortion type in each slot. For `random`, we shuffle the images at each level separately. For `distinct`, all five scenes and all five types differ. The original `joint` groups already contain each level once. Average over the 20 draws within each encoder and database before averaging across encoders and databases. The initial and joint rows are deterministic.

## Controlled comparisons

Run from the repository root after installing the model and benchmark extras. Use the dataset layout above and the 25 TID2013 originals in `datasets/TID2013/reference_images/I01.BMP` through `I25.BMP`. Only the reference-similarity control reads their features to choose endpoints. They are not needed for SC² itself.

```bash
python examples/mechanism.py --root datasets --model RN50 --cache cache/mechanism --output rn50.csv --grid --budget
```

Repeat with the other model IDs. The native path uses FP32 image encoding and can reuse compatible caches from `examples/controls.py`. Run without flags for the selection comparison and the all-group covariance rule. The first full run need not reproduce the last decimal in archived results: views, devices and precision can affect nearly tied scores. Do not mix feature caches across protocols.

- Table 3 and H.1: `type` mixes five scenes and preserves every level of one distortion. Average seeds 20261220–20261239 **within each dataset and encoder**. Compare it to `joint` (one scene, one distortion), `severity` and `reference`. The latter two replace only endpoint selection. Average the five database correlations equally, then the encoders. Do not average all CSV rows together.
- Figure 5 and Table F.1: `--grid` generates ten partitions for each of four severity gaps and five swap fractions. `pair` estimates its own angle. Only `fixed` uses the ordinary five-image SC² angle. Average seeds first. Subtract SRCC at swap fraction 1 from SRCC at 0, separately for gaps 1 and 4. Subtract the second loss from the first. `agreement` counts ties as agreement with the milder distortion, independently of test MOS.
- Table E.4: `--budget` runs both self-scaled updates at the same group counts. The first size exhausts 600 singletons. Intermediate sizes use nested prefixes of 600 permutations (seed 20261225), and the last uses all groups once. `range` uses one feature difference after scoring all five images. `covariance` weights all ten differences by their score gaps. Both estimate their own update norm. `gap_or_groups` is a gap for swaps, a group count for budgets and zero for selection. The default invocation skips intermediate budgets.

## Activation check

The main CLIP rows use OpenCLIP's GELU model definitions and OpenAI weights. To isolate the difference from the original QuickGELU nonlinearity, use two local checkpoints named `RN50.pt` and `ViT-L-14.pt`. The extractor verifies their digests. This is a separate paired CUDA experiment, not a replacement for the archived eight-encoder cells.

```bash
python examples/activation_control.py --root datasets --weights weights --cache cache/activation
python examples/mechanism.py --cache cache/activation --mode gelu --model ViT-L-14 --grid --output vit-gelu.csv
python examples/mechanism.py --cache cache/activation --mode quick --model ViT-L-14 --grid --output vit-quick.csv
```

Repeat the last two commands with `RN50` and new output paths. Each CSV has 2,130 rows including the swap controls. Omit `--grid` to compare only the selection rules and full-group estimates. Both arms use FP16 transformer inference. The activation changes in the text transformer only for RN50 and in both transformers for ViT-L/14. RN50 therefore shares vision features, including cached test features where available. Per-view vectors are averaged and scored in double precision for this analysis. Predictions use no target statistics. Resume an interrupted extraction with the same command. The shard cache is private: keep it separate from the native cache, start a fresh directory whenever inputs, checkpoints or code change, and do not redistribute it.

## Paired uncertainty

```bash
python examples/paired.py scores intervals.csv
```

Supply one CSV named after each dataset ID in `scores/`, with columns `scene,mos,sc2,qdebias,initial` aligned by image and oriented so higher means better. Use the original scene stem for CSIQ and KADID-10k and a unique image ID elsewhere. The third-party baseline predictions and human labels are not distributed. Use the same row order as the native loaders, including the original string scene IDs. The script recomputes both correlations in 3,000 paired draws (seed 20261227). `delta` means SC² minus the named comparator. `omitting_database` is the four-database mean excluding that row's database. These are conditional intervals, not resampling over model or database choices.

## Check the reported results

The repository includes the numerical summaries below. To check them on CPU without model weights or datasets, run these commands from the repository root:

```bash
python -m pip install -e ".[bench]"
python examples/verify_results.py
```

| File under `results/` | Contents |
|---|---|
| [mechanism.csv](../results/mechanism.csv) | Eight encoders, five datasets. Per-draw partner swaps, severity-balanced grouping and full-group covariance. |
| [activation.csv](../results/activation.csv) | The same diagnostics for both activations on RN50 and ViT-L/14. Do not merge these reruns with the main experiment. |
| [group_budget.csv](../results/group_budget.csv) | Per-encoder, per-dataset means for ten group counts. |
| [paired.csv](../results/paired.csv) | ViT-L/14 differences, paired percentile intervals and leave-one-database-out means. |

The [verification script](../examples/verify_results.py) compares the initial and calibrated correlations with [iqa.csv](../results/iqa.csv) for all 40 encoder–database combinations. With all 600 groups, `range` must reproduce `joint`. The agreement field is blank for experiments that do not swap partners. To recompute predictions from images, follow the [evaluation protocol](#five-database-evaluation).

## Transfer tasks

Install the model dependencies as above. Use a fresh cache if the checkpoint, image contents, or preprocessing changes. The runner uses the FP32 reference encoder, caches five-view image features, fits on the source groups and emits JSON lines for the initial, calibrated and eight-run random-sign control. Omitting `--tasks` runs all eight benchmarks. Repeat with each model ID and take an equal-weight mean of the eight values per metric.

```bash
python -m sc2iqa.transfer --model RN50 --root datasets --cache cache/transfer --tasks attributes SUNAttributes
python -m sc2iqa.transfer --model RN50 --root datasets --cache cache/transfer --tasks WhittleSearchShoes UT-Zappos50K
python -m sc2iqa.transfer --model RN50 --root datasets --cache cache/transfer --tasks count448 CountBench CARPK FSC147
```

The runner reads local releases below `--root`. It does not download or redistribute third-party images. Relative paths below are case sensitive.

| Task | Source groups and inputs | Test metric |
|---|---|---|
| `attributes` | TransientAttributes: `holdout_split/{training,test}.txt`, `annotations/{attributes.txt,annotations.tsv}`, and `aligned_images.tar` or `imageAlignedLD/`. Group training frames by camera. | mAP on test cameras. At least five votes, scores above 0.8 or below 0.2. |
| `SUNAttributes` | Same calibration frames. Put SUN images and `SUNAttributeDB/*.mat` below `SUNAttributes/extracted/`. | mAP, positives ≥ 0.5 and negatives equal to 0. |
| `WhittleSearchShoes` and `UT-Zappos50K` | Each uses the other collection for calibration, grouped by shoe type. Keep category folders. Use `WhittleSearchShoes/images/annotation_order.json`, images and `shoes_attributes.mat`. UT-Zappos uses `UT-Zappos50K/extracted/{ut-zap50k-data,ut-zap50k-images}/`. | Ordered-pair accuracy averaged over attributes, and over the ten test splits for UT-Zappos. |
| `count448` | Generated 448-pixel images, 32 source layouts total, then 64 test layouts per condition. | Accuracy within layouts, reported separately for fixed size and area. |
| `CountBench` | Calibrate on shapes. Provide `CountBench/index.csv` with columns `source,file,number`. Use source `parquet` or `webdataset` and paths relative to CountBench. | Pair accuracy on 513 photographs. |
| `CARPK` | Calibrate on shapes. Use `CARPK/extracted/carpk_coco/test_annotations.json` and `test/` in COCO format. | Pair accuracy on 459 test images. |
| `FSC147` | Put `Train_Test_Val_FSC_147.json`, `ImageClasses_FSC147.txt`, `annotation_FSC147_384.json` and the `images_384_VarV2` tree under `FSC147/`. Omit train image 3791.jpg, a duplicate of test image 3494.jpg. Group by class. | Pooled pair accuracy and the macro average over test classes. |

The two index files are optional. If the WhittleSearch JSON is absent, the loader aligns filenames with MATLAB `im_names` under `extracted/`. If present, each JSON row contains a single image path relative to `images/`, ordered by MATLAB ID. For raw CountBench, install `pyarrow` and put `countbench.parquet` and the local WebDataset tar shards under `CountBench/`. The loader joins on unique captions without requesting original URLs. The paper uses the 50,024 available UT-Zappos images (missing `8029595.574.jpg`). Ignore groups with fewer than five images. For counts, exclude equal-count pairs. A prediction tie earns half credit. AP thresholds include tied scores together.

### Single attribute from cached features

[examples/transfer.py](../examples/transfer.py) estimates one attribute or counting direction when you already have the image features and groups.

Prepare an NPZ with `model` (a scalar model ID), `source` (N × D image features), `groups` (N string or integer IDs) and `test` (M × D image features). Use non-object arrays. For instance, with features of camera frames grouped by camera:

```bash
python examples/transfer.py frames.npz --dataset "Transient Attributes" \
    --attribute winter --output winter.npz
```

For counting use `--dataset CountBench --attribute number`. The full [prompt list](../sc2iqa/assets/transfer_prompts.csv) includes the dataset and attribute keys. For each group of n images, subtract the mean feature of the lowest-scoring k images from that of the highest-scoring k images, with `k = max(1, n // 5)`. As in IQA, sum the raw differences and divide by the sum of their Euclidean norms. If all differences vanish, the update is zero. The resulting NPZ contains the two score arrays, the model identifier, `t` and `m`. Unlike IQA, counting is evaluated by relative order, not by treating the projection as an absolute count.
