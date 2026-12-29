# SC² · Self-Calibration by Comparison

**[Can Frozen Vision-Language Models Improve Their Own Image Quality Rankings?](docs/SC2-arXiv.pdf)**

Xiangjie Sui, Jiansheng Ruan, Baoliang Chen

[Paper (PDF)](docs/SC2-arXiv.pdf) · [Quick start](#quick-start) · [How it works](#how-it-works) · [Results](#results) · [Reproduction guide](docs/reproduction.md) · [Beyond IQA](#beyond-iqa) · [Citation](#citation)

SC² is a training-free method for image quality assessment (IQA). A frozen vision-language model ranks **different versions of the same photo** and uses their visual differences to refine its scoring direction.

![ViT-L/14 initially favors the blurrier bridge photo B. SC² uses the model’s own scores on other scenes to calibrate its ranking without training, human ratings or pristine references. It then favors A, as viewers do.](docs/figures/ranking-example.png)

*SC² calibrates ViT-L/14 on 600 groups from TID2013. The two bridge photos from KADID-10k are scored independently.*

## Quick start

The repository includes [calibrated directions for eight encoders](sc2iqa/assets/directions). **No calibration dataset is needed to score a photo.** Use Python 3.12 and a PyTorch build suitable for your hardware.

```bash
git clone https://github.com/xiangjieSui/SC2-IQA.git
cd SC2-IQA
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[models,bench]"
sc2 score --model RN50 photo.jpg
```

Replace `photo.jpg` with your image. The first run downloads the pretrained model. Each JSON result contains `initial` (text score) and `sc2` (calibrated score). **Higher means better predicted quality.** Compare images using the same model and score field. Neither score is a mean opinion score (MOS).

### Python

```python
from sc2iqa import Scorer

score = Scorer("RN50")  # Load once, reuse for every image.
for path in ["photo_a.jpg", "photo_b.jpg"]:
    print(path, score(path))
```

<details>
<summary>Offline use, precision and scoring a PIL image</summary>

Pass `--weights /path/to/RN50.pt` to use local weights. See [checkpoints](docs/reproduction.md#checkpoints) for other models. The device defaults to CUDA when available, otherwise CPU.

On CUDA, RN50 and ViT-L/14 default to FP16 for image encoding, per-view normalization, five-view averaging and scoring. Use `--fp32` or `Scorer("RN50", fp16=False)` for the reference path. CPU inference and the other six encoders default to FP32.

`Scorer` also accepts a PIL image. To compute both scores from one set of features, reuse the scorer above:

```python
from PIL import Image

with Image.open("photo_a.jpg") as image:
    x = score.encoder.images([image])[0]
print("Initial:", score.direction.score(x, initial=True))
print("SC²:", score.direction.score(x))
```

For a **CPU-only example without model downloads**, install the core package with `python -m pip install -e .` and run `python examples/toy.py`.

</details>

## How it works

**The text score selects the pair. The visual features tell us how the images differ.** Each row below holds the scene and distortion type constant. The model picks the lowest- and highest-scoring versions without human ratings, pristine references or severity labels.

![SigLIP ranks each row by text score. SC² pools the feature differences between the outlined images, rotates the text direction and scores a new photo.](docs/figures/calibration.png)

The score gap captures only the change along the text direction. Pooling the **full feature differences** across 600 TID2013 groups can recover cues that the initial score misses. Both encoders stay frozen.

<details>
<summary>Calibration equations and feature pooling</summary>

For each of the [16 prompt pairs](sc2iqa/assets/iqa_prompts.csv), subtract the negative text embedding from the positive one and normalize the difference. Normalize the sum of these unit vectors to obtain $t$. In group $c$, let $d_c$ be the feature of the highest-scoring image minus that of the lowest.

<p align="center">
  <img src="docs/figures/calibration-equations.svg" width="488" alt="m = (Σ_c d_c) / (Σ_c ‖d_c‖₂), v = (t + m) / ‖t + m‖₂, Q(x) = f(x)ᵀ v.">
</p>

We do **not** normalize $m$ before adding it to $t$. Differences that disagree partially cancel, reducing the size of the correction. If all differences vanish, the direction stays unchanged.

At both stages, $f(x)$ is the mean of five individually normalized embeddings: the full photo and its four non-overlapping quadrants. The mean is **not** normalized again. [The calibration code](sc2iqa/core.py) is independent of the encoder.

</details>

## Results

**All eight encoders improve in mean Spearman rank correlation (SRCC)** across five IQA databases. Each dot compares the same image features before and after calibration. The overall mean rises from **0.671 to 0.746**.

<p align="center">
  <img src="docs/figures/encoder-results.png" width="580" alt="Mean SRCC after calibration versus before. All eight encoders lie above the no-change line.">
</p>

Across the [40 encoder–database combinations](results/iqa.csv), SRCC increases in 36 and Pearson correlation (PLCC) in 37.

<details>
<summary>SRCC and PLCC by encoder, including model IDs for the CLI</summary>

CSIQ, KADID-10k, LIVE Challenge, KonIQ-10k and SPAQ have equal weight. Bold marks the higher mean for each metric.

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

</details>

## Reproduce the experiments

To check the published numbers **without a GPU or datasets**, run:

```bash
python -m pip install -e ".[bench]"
python examples/verify_results.py
```

The script checks the supplied [IQA results](results/iqa.csv) against the [pairing](results/mechanism.csv) and [group-count](results/group_budget.csv) experiments. To run the encoders yourself, see the [reproduction guide](docs/reproduction.md) or use the examples below.

<details>
<summary>Evaluate a released direction on CSIQ</summary>

Use the [dataset layout](docs/reproduction.md#datasets) below the directory passed to `--root`. Only the database being evaluated is required.

```bash
sc2 evaluate --model ViT-L-14 --root datasets --dataset csiq \
    --cache runs/vit-csiq.npz --predictions runs/vit-csiq.csv
```

The command reports the initial and calibrated SRCC and PLCC. You can reuse the cache with another direction at the same precision. For differences between the published results and the full FP16 path, see [numerical details](docs/reproduction.md#numerical-details).

</details>

<details>
<summary>Rebuild a direction from TID2013 or your own images</summary>

```bash
sc2 calibrate --model RN50 --root datasets \
    --cache runs/rn50-tid.npz --output runs/rn50-axis.npz
sc2 score --model RN50 --axis runs/rn50-axis.npz photo.jpg
```

The first command encodes the prompts and the 3,000 distorted TID2013 photos in 600 groups. It never opens a MOS file or a reference image. To calibrate on your own images, replace `--root datasets` with `--manifest groups.csv`. See [custom CSVs and cache reuse](docs/reproduction.md#custom-data).

</details>

<details>
<summary>Calibrate and score existing visual embeddings</summary>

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

</details>

## Beyond IQA

The [transfer benchmarks](sc2iqa/transfer.py) use [task prompts](sc2iqa/assets/transfer_prompts.csv) and the same distance weighting as IQA. Try the controlled counting experiment first. It generates its images locally, so only the model weights are required.

```bash
python -m sc2iqa.transfer --tasks count448 --model RN50 --root datasets --cache cache/transfer
```

See [transfer data and metrics](docs/reproduction.md#transfer-tasks) for scene attributes, shoe attributes and counting in photographs. The [per-encoder results](results/transfer.csv) correspond to Tables 4 and I.1.

## Mechanism checks

| Question | Experiments |
|:--|:--|
| Does it matter which images the model compares? | [Grouping and partner swaps](docs/reproduction.md#controlled-comparisons) · [Severity coverage](results/group_levels.csv) |
| How sensitive are the results to implementation choices? | [Prompts and rotation angle](results/controls.csv) · [CLIP activations](docs/reproduction.md#activation-check) |
| How reliable are the gains? | [Paired comparisons](docs/reproduction.md#paired-uncertainty) · [Results](results/paired.csv) |

## Tests

```bash
python -m pip install -e ".[test]"
python -m pytest -q
```

The tests run without model downloads or benchmark images. They cover the calibration equations, view pooling, bundled directions, result summaries and cached evaluation.

## Acknowledgments

We use [OpenCLIP](https://github.com/mlfoundations/open_clip), [timm](https://github.com/huggingface/pytorch-image-models) and [Transformers](https://github.com/huggingface/transformers). The [public prompt controls](examples/public_pairs.tsv) use phrases from [PyIQA and TorchMetrics](docs/reproduction.md#additional-experiments).

## License

The SC² code is released under the [MIT License](LICENSE). The paper, its figures and third-party materials are not covered by this code license. Obtain pretrained backbone weights and benchmark datasets from their distributors under their respective terms.

## Citation

If you use SC² in your research, please cite the [paper on arXiv](https://arxiv.org/abs/2612.43536):

```bibtex
@misc{sui2026frozenvisionlanguagemodelsimprove,
  title         = {Can Frozen Vision-Language Models Improve Their Own Image Quality Rankings?},
  author        = {Xiangjie Sui and Jiansheng Ruan and Baoliang Chen},
  year          = {2026},
  eprint        = {2612.43536},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.43536},
}
```
