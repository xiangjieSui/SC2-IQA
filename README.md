# SC² · Self-Calibration by Comparison

**[Can Frozen Vision-Language Models Improve Their Own Image Quality Rankings?](docs/SC2-arXiv.pdf)**

Xiangjie Sui, Jiansheng Ruan, Baoliang Chen

[Paper (PDF)](docs/SC2-arXiv.pdf) · [Quick start](#quick-start) · [Results](#results) · [Reproduction guide](docs/reproduction.md) · [Beyond IQA](#beyond-iqa) · [Citation](#citation) · [MIT license](LICENSE)

A frozen vision-language model can rank two photos differently because of their content. SC² uses comparisons between **versions of the same scene** to improve how the model ranks new photos. It keeps both encoders frozen. Calibration uses group membership, but needs no human quality scores, pristine references or distortion severity labels.

This repository contains the image quality assessment (IQA) implementation, the [16 prompt pairs](sc2iqa/assets/iqa_prompts.csv), and [calibrated directions](sc2iqa/assets/directions) for eight encoders. **To score one photo, you only need the corresponding pretrained model.** No calibration images or other test photos are needed.

## Quick start

Use Python 3.12 and a PyTorch build suitable for your hardware. If you already have a copy of the repository, start at the virtual environment step from its root.

```bash
git clone https://github.com/xiangjieSui/SC2-IQA.git
cd SC2-IQA
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[models,bench]"
sc2 score --model RN50 photo.jpg
```

Replace `photo.jpg` with a local image. The first call downloads the pretrained backbone. Pass `--weights /path/to/RN50.pt` for an offline run. The device defaults to CUDA when available, otherwise CPU. See [checkpoint formats and exact versions](docs/reproduction.md#checkpoints).

On CUDA, RN50 and ViT-L/14 default to FP16 for image encoding, per-view normalization, five-view averaging and scoring. Use `--fp32` or `Scorer("RN50", fp16=False)` for the reference path. CPU inference and the other six encoders keep their FP32 defaults.

The command prints one JSON object per image. `initial` is the score from the text direction and `sc2` is the calibrated score. **Higher means better predicted quality.** Compare photos using the same encoder and the same scoring rule. Scores are not MOS estimates, probabilities or values on a 1–5 scale.

### Python

```python
from sc2iqa import Scorer

score = Scorer("RN50")  # Load once, reuse for every image.
for path in ["photo_a.jpg", "photo_b.jpg"]:
    print(path, score(path))
```

`Scorer` also accepts a PIL image. To compute both scores from a single set of features:

```python
from PIL import Image

with Image.open("photo_a.jpg") as image:
    x = score.encoder.images([image])[0]
print("Initial:", score.direction.score(x, initial=True))
print("SC²:", score.direction.score(x))
```

For a **CPU-only example without model downloads**, install just the core package with `python -m pip install -e .` and run `python examples/toy.py`. It illustrates a ranking reversal with two-dimensional features.

## How it works

1. **Start with text.** Encode each positive and negative description, such as *an in-focus photo* and *a blurry photo*. Normalize their difference, sum the 16 unit contrasts, and normalize the sum to obtain the initial direction $t$.
2. **Compare within a group.** For each scene and distortion type in TID2013, the model selects its highest- and lowest-scoring versions. The difference $d_c$ points from the lower-scoring image feature to the higher-scoring one.
3. **Calibrate once.** Keep the full visual difference, including components that the initial score cannot see. Pool the differences and update the direction:

$$
m = \frac{\sum_c d_c}{\sum_c \lVert d_c\rVert_2},
\qquad v = \frac{t+m}{\lVert t+m\rVert_2},
\qquad Q(x) = f(x)^\top v.
$$

We do **not** normalize $m$ before adding it to $t$. Differences that disagree partially cancel, reducing the size of the correction. If all differences vanish, the direction stays unchanged.

At both stages, $f(x)$ is the mean of five individually normalized embeddings: the full photo and its four non-overlapping quadrants. The mean is **not** normalized again. [The calibration code](sc2iqa/core.py) is independent of the encoder.

## Results

Mean correlations over CSIQ, KADID-10k, LIVE Challenge, KonIQ-10k and SPAQ. Each database has equal weight. The two columns for each metric use identical image features. Bold indicates the higher mean within a row.

| Encoder ID | Initial SRCC | SC² SRCC | Initial PLCC | SC² PLCC |
|:--|--:|--:|--:|--:|
| `RN50` | 0.701 | **0.749** | 0.714 | **0.763** |
| `ViT-L-14` | 0.772 | **0.791** | 0.779 | **0.806** |
| `OpenCLIP-B32-laion400m` | 0.685 | **0.776** | 0.692 | **0.788** |
| `SigLIP-B16-224` | 0.641 | **0.728** | 0.645 | **0.749** |
| `ViT-B-16-SigLIP2` | 0.646 | **0.752** | 0.644 | **0.766** |
| `PE-Core-B-16` | 0.648 | **0.741** | 0.662 | **0.756** |
| `EVA02-B-16` | 0.648 | **0.732** | 0.642 | **0.743** |
| `MobileCLIP2-S2` | 0.628 | **0.697** | 0.645 | **0.726** |
| **Mean** | 0.671 | **0.746** | 0.678 | **0.762** |

SC² improves mean SRCC for all eight encoders. Across the 40 encoder–database combinations, SRCC increases in 36 and PLCC in 37. See the [complete results](results/iqa.csv), including the cases where calibration reduces accuracy.

## Reproduce the experiments

### Check the published numbers without a GPU

From the repository root, run:

```bash
python -m pip install -e ".[bench]"
python examples/verify_results.py
```

This checks the [per-database results](results/iqa.csv) against the [grouping and pairing experiments](results/mechanism.csv) and the [group-count sweep](results/group_budget.csv). It also summarizes the [activation checks](results/activation.csv) and [paired comparisons](results/paired.csv). The script reads the supplied measurements. It does not download images or run the encoders.

### Evaluate a released direction

Use the [dataset layout](docs/reproduction.md#datasets) below the directory passed to `--root`. Only the database being evaluated is required.

```bash
sc2 evaluate --model ViT-L-14 --root datasets --dataset csiq \
    --cache runs/vit-csiq.npz --predictions runs/vit-csiq.csv
```

The command reports the initial and calibrated SRCC and PLCC. Reuse a feature cache with another direction at the same precision. The table above reports the original experiments, not a new evaluation of the full FP16 path. See [numerical details](docs/reproduction.md#numerical-details) for the differences.

### Rebuild a direction

```bash
sc2 calibrate --model RN50 --root datasets \
    --cache runs/rn50-tid.npz --output runs/rn50-axis.npz
sc2 score --model RN50 --axis runs/rn50-axis.npz photo.jpg
```

The first command encodes the prompts and the 3,000 distorted TID2013 photos in 600 groups. It never opens a MOS file or a reference image. To calibrate on your own images, replace `--root datasets` with `--manifest groups.csv`. See [custom CSVs and cache reuse](docs/reproduction.md#custom-data).

### Use existing visual embeddings

```python
import numpy as np
from sc2iqa import Direction, calibrate

# Rows must use the same encoder and view pooling as the text direction.
source = np.load("calibration_features.npy")  # [N, D]
groups = np.load("group_ids.npy")             # [N]
test = np.load("test_features.npy")           # [M, D]
axis = calibrate(source, groups, Direction.load("RN50").t)
predictions = axis.score(test)
```

## Beyond IQA

The [transfer benchmarks](sc2iqa/transfer.py) use [task prompts](sc2iqa/assets/transfer_prompts.csv) and the same distance weighting as IQA. Try the controlled counting experiment first. It generates its images locally, so only the model weights are required.

```bash
python -m sc2iqa.transfer --tasks count448 --model RN50 --root datasets --cache cache/transfer
```

See [transfer data and metrics](docs/reproduction.md#transfer-tasks) for scene attributes, shoe attributes and counting in photographs. The [per-encoder results](results/transfer.csv) correspond to Tables 4 and I.1.

## Mechanism checks

[Additional experiments](docs/reproduction.md#additional-experiments) cover the [level-coverage control](results/group_levels.csv) in Table E.1(b), the [prompt and fixed-angle controls](results/controls.csv) in Table E.2 and Appendix G.2, and the timings in Table C.2.

[Selection, partner swaps and covariance](docs/reproduction.md#controlled-comparisons) use the same source groups and test features. The [activation check](docs/reproduction.md#activation-check) compares the two CLIP transformer activations with the same weights. [Paired uncertainty](docs/reproduction.md#paired-uncertainty) separates gains over each model's own text scores from comparisons to another system.

## Tests

```bash
python -m pip install -e ".[test]"
python -m pytest -q
```

The tests run without model downloads or benchmark images. They cover the calibration equations, view pooling, bundled directions, result summaries and cached evaluation.

## Acknowledgments

We use [OpenCLIP](https://github.com/mlfoundations/open_clip), [timm](https://github.com/huggingface/pytorch-image-models) and [Transformers](https://github.com/huggingface/transformers). The [public prompt controls](examples/public_pairs.tsv) use phrases from [PyIQA and TorchMetrics](docs/reproduction.md#additional-experiments).

## License

The SC² code is released under the [MIT License](LICENSE). The paper and third-party materials are not covered by this code license. Obtain pretrained backbone weights and benchmark datasets from their distributors under their respective terms.

## Citation

If you use SC² in your research, please cite the [paper](docs/SC2-arXiv.pdf):

```bibtex
@unpublished{sui2026sc2,
  title  = {Can Frozen Vision-Language Models Improve Their Own Image Quality Rankings?},
  author = {Sui, Xiangjie and Ruan, Jiansheng and Chen, Baoliang},
  year   = {2026},
  note   = {Preprint},
  url    = {https://github.com/xiangjieSui/SC2-IQA}
}
```
