"""Image lists, source groups and held-out labels for the transfer benchmarks."""
import csv
import io
import json
import tarfile
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.io import loadmat

from .core import ASSETS

NAMES = {"attributes": "Transient Attributes", "SUNAttributes": "SUN Attributes",
         "UT-Zappos50K": "UT-Zappos50K", "WhittleSearchShoes": "WhittleSearch",
         "count448": "Controlled shapes", "CountBench": "CountBench",
         "FSC147": "FSC147", "CARPK": "CARPK"}
levels = [4, 9, 16, 25, 36]


def banks(task):
    result = {}
    with (ASSETS / "transfer_prompts.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if NAMES[task] in row["dataset"].split(" / "):
                result.setdefault(row["attribute"], []).append((row["positive"], row["negative"]))
    return result


@dataclass
class Images:
    key: str
    ids: list
    load: object
    groups: object = None


def paths(key, files, groups=None):
    def load(i):
        with Image.open(files[i]) as im:
            return im.convert("RGB")
    return Images(key, [str(f) for f in files], load, groups)


def stimuli(seed, regime, side=224):
    # Nested, non-overlapping positions. Within a group, keep background,
    # color, shape and either element area or total continuous area fixed.
    if side not in (224, 448):
        raise ValueError("Use a native canvas of 224 or 448 pixels")
    scale = side // 224
    rng = np.random.default_rng(seed)
    centers = np.array([(22+36*i,22+36*j) for i in range(6) for j in range(6)])
    centers = rng.permutation(centers) + rng.integers(-2,3,centers.shape)
    bg, fg = rng.integers(205,256,3), rng.integers(0,110,3)
    if rng.random() < .5:
        bg, fg = fg, bg
    circle = rng.random() < .5
    radius = rng.uniform(5,9) if regime == "size" else rng.uniform(23,30)
    # Evaluate the continuous scene directly on the requested pixel grid.
    centers = centers * scale
    radius *= scale
    half = 16 * scale
    xy = (np.arange(8*half)+.5)/4-half
    dist = np.hypot(xy[:,None],xy) if circle else np.maximum(abs(xy[:,None]),abs(xy))
    images = []
    for n in levels:
        r = radius if regime == "size" else radius/np.sqrt(n)
        patch = np.clip(4*(r-dist)+.5,0,1).reshape(2*half,4,2*half,4).mean((1,3))
        patch *= min(1., (np.pi if circle else 4)*r**2/patch.sum())
        mask = np.zeros((side,side))
        for x,y in centers[:n]:
            mask[y-half:y+half,x-half:x+half] = patch
        images.append(Image.fromarray(np.rint(bg+mask[...,None]*(fg-bg)).astype("uint8")))
    return images


def shapes(train):
    layouts = ([(1000+i, ("size", "area")[i % 2]) for i in range(32)] if train else
               [(2000+i, mode) for mode in ("size", "area") for i in range(64)])
    ids = [f"{s}/{m}/{n}" for s, m in layouts for n in levels]

    @lru_cache(maxsize=2)
    def render(j):
        return stimuli(*layouts[j], side=448)

    return Images("count448_" + ("train" if train else "test"), ids,
                  lambda i: render(i//5)[i % 5].copy(), [k.rsplit("/", 1)[0] for k in ids])


def transient(root, train):
    base = root / "TransientAttributes"
    kind = "training" if train else "test"
    keys = (base / "holdout_split" / f"{kind}.txt").read_text().splitlines()
    if (base / "imageAlignedLD").is_dir():
        def load(i):
            with Image.open(base / "imageAlignedLD" / keys[i]) as im:
                return im.convert("RGB")
    else:
        archive = base / "aligned_images.tar"
        with tarfile.open(archive, "r:") as tar:
            offsets = {e.name.removeprefix("imageAlignedLD/"): (e.offset_data, e.size)
                       for e in tar if e.isfile()}
        if set(keys) - offsets.keys():
            raise ValueError("The aligned image archive is incomplete")

        def load(i):
            offset, size = offsets[keys[i]]
            with archive.open("rb") as f:
                f.seek(offset)
                with Image.open(io.BytesIO(f.read(size))) as im:
                    return im.convert("RGB")
    return Images("Transient_" + kind, keys, load, [k.split("/")[0] for k in keys])


def shoe_files(root, task):
    base = root / task
    if task == "WhittleSearchShoes":
        base = base / "images"
        if not (base / "annotation_order.json").exists():
            for mat in (base.parent / "extracted").rglob("*.mat"):
                data = loadmat(mat, variable_names=["im_names"], simplify_cells=True)
                if "im_names" in data:
                    return whittle_order(base, data["im_names"])
            raise FileNotFoundError("Need WhittleSearch im_names or annotation_order.json")
        order = json.loads((base / "annotation_order.json").read_text())
        if any(len(row) != 1 for row in order):
            raise ValueError("Expected one file per annotation row")
        return [base / row[0] for row in order]
    base = base / "extracted"
    names = loadmat(base / "ut-zap50k-data/image-path.mat", simplify_cells=True)["imagepath"]
    files = {p.name: p for p in (base / "ut-zap50k-images").rglob("*.jpg")}
    missing = {Path(p).name for p in names} - files.keys()
    if missing - {"8029595.574.jpg"}:
        raise ValueError(f"Missing {len(missing)} UT-Zappos50K images")
    return [files[Path(p).name] for p in names if Path(p).name in files]


def whittle_order(folder, names):
    by_name = {}
    for path in folder.rglob("*.jpg"):
        by_name.setdefault(path.name, []).append(path)
    files = []
    for name in names:
        (path,) = by_name[str(name)]
        files.append(path)
    return files


def countbench_archives(base):
    """Rebuild the evaluation subset without contacting original image hosts."""
    import pyarrow.parquet as pq

    rows = pq.read_table(base / "countbench.parquet").to_pylist()
    copies = {}
    for shard in sorted(base.glob("*.tar")):
        with tarfile.open(shard) as tar:
            for entry in tar:
                if not entry.isfile() or not entry.name.endswith(".npy"):
                    continue
                with io.BytesIO(tar.extractfile(entry).read()) as f:
                    text = str(np.load(f, allow_pickle=False)[0])
                if text in copies:
                    raise ValueError("Ambiguous CountBench caption")
                copies[text] = tar.extractfile(entry.name[:-4] + ".0.webp").read()
    items, ids, counts = [], [], []
    for i, row in enumerate(rows):
        pixels = row["image"]["bytes"] if row["image"] else copies.get(row["text"])
        if pixels:
            ids.append(f"countbench/{i:04d}")
            items.append(pixels)
            counts.append(row["number"])
    if len(items) != 513 or len({r["text"] for r in rows}) != 540:
        raise ValueError("Expected the 513 images from the 540-caption CountBench release")

    def load(i):
        with Image.open(io.BytesIO(items[i])) as im:
            return im.convert("RGB")
    return shapes(True), Images("CountBench", ids, load), np.array(counts)


def fsc(root, train):
    base = root / "FSC147"
    split = json.loads((base / "Train_Test_Val_FSC_147.json").read_text())
    classes = dict(line.split("\t", 1) for line in (base / "ImageClasses_FSC147.txt")
                   .read_text().splitlines() if line)
    names = split["train" if train else "test"]
    if train:
        # This training image is an RGB duplicate of test image 3494.jpg.
        names = [k for k in names if k != "3791.jpg"]
    folder = next(base.rglob("images_384_VarV2"))
    return paths("FSC147_" + ("train" if train else "test"), [folder / k for k in names],
                 [classes[k].strip() for k in names])


def benchmark(root, task):
    """Return source and test images, followed by evaluation metadata."""
    root = Path(root).resolve()
    base = root / task
    if task == "attributes":
        source, test = transient(root, True), transient(root, False)
        folder = root / "TransientAttributes/annotations"
        columns = (folder / "attributes.txt").read_text().splitlines()
        if columns != list(banks(task)) or set(source.groups) & set(test.groups):
            raise ValueError("Unexpected attribute order or overlapping cameras")
        annotations = {}
        for line in (folder / "annotations.tsv").read_text().splitlines():
            key, *pairs = line.split("\t")
            annotations[key] = [float(x) if int(v) >= 5 else np.nan
                                for x, v in (p.split(",") for p in pairs)]
        return source, test, np.array([annotations[k] for k in test.ids])
    if task == "SUNAttributes":
        base = base / "extracted"
        info = base / "SUNAttributeDB"
        names = loadmat(info / "images.mat", simplify_cells=True)["images"]
        attrs = loadmat(info / "attributes.mat", simplify_cells=True)["attributes"]
        if list(attrs) != list(banks(task)):
            raise ValueError("Unexpected SUN attribute order")
        folder = next(base.rglob(Path(names[0]).name)).parents[len(Path(names[0]).parts)-1]
        labels = loadmat(info / "attributeLabels_continuous.mat")["labels_cv"]
        return transient(root, True), paths(task, [folder / n for n in names]), labels
    if task in ("WhittleSearchShoes", "UT-Zappos50K"):
        other = "UT-Zappos50K" if task == "WhittleSearchShoes" else "WhittleSearchShoes"
        files = shoe_files(root, other)
        source = paths(other, files, [str(p.parents[1]) for p in files])
        test = paths(task, shoe_files(root, task))
        if task == "WhittleSearchShoes":
            pairs = loadmat(next(base.rglob("shoes_attributes.mat")), simplify_cells=True)["mturk_labels"]
            splits = [(j, pairs[pairs[:, 2] == j + 1]) for j in range(10)]
            index = np.arange(len(test.ids))
        else:
            info = base / "extracted/ut-zap50k-data"
            names = loadmat(info / "image-path.mat", simplify_cells=True)["imagepath"]
            lookup = {Path(p).name: j for j, p in enumerate(test.ids)}
            index = np.array([lookup.get(Path(n).name, -1) for n in names])
            folds = loadmat(info / "train-test-splits-pairs.mat", simplify_cells=True)["testPairsAll"]
            splits = [(j, fold) for j, attr in enumerate(folds) for fold in attr]
        ordered = []
        for j, s in splits:
            a, b = index[s[:, :2].astype(int)-1].T
            keep = (a >= 0) & (b >= 0) & np.isin(s[:, 3], [1, 2])
            ordered.append((j, a[keep], b[keep], np.where(s[keep, 3] == 1, 1, -1)))
        return source, test, ordered
    if task == "FSC147":
        test = fsc(root, False)
        annotations = json.loads((base / "annotation_FSC147_384.json").read_text())
        return fsc(root, True), test, np.array([len(annotations[Path(p).name]["points"]) for p in test.ids])
    if task == "count448":
        test = shapes(False)
        return shapes(True), test, np.array([int(k.rsplit("/", 1)[1]) for k in test.ids])
    if task == "CARPK":
        base = base / "extracted/carpk_coco"
        info = json.loads((base / "test_annotations.json").read_text())
        counts = Counter(row["image_id"] for row in info["annotations"])
        test = paths(task, [base / "test" / row["file_name"] for row in info["images"]])
        return shapes(True), test, np.array([counts[row["id"]] for row in info["images"]])
    if task == "CountBench":
        if not (base / "index.csv").exists():
            return countbench_archives(base)
        with (base / "index.csv").open(encoding="utf-8", newline="") as f:
            rows = [r for r in csv.DictReader(f) if r["source"] in ("parquet", "webdataset")]
        test = paths(task, [base / row["file"] for row in rows])
        return shapes(True), test, np.array([int(row["number"]) for row in rows])
    raise ValueError(f"Unknown benchmark {task}")
