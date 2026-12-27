"""Dataset metadata only. All test ratings are oriented higher-is-better."""
import csv
from itertools import product
from pathlib import Path
import re

import numpy as np

TESTS = {"csiq": 866, "kadid10k": 10125, "live_challenge": 1162,
         "koniq10k": 10073, "spaq": 11125}


def _checked(rows, *, source=False, size=None):
    if not rows or (size is not None and len(rows) != size):
        raise ValueError(f"Expected {size or 'nonempty'} rows, got {len(rows)}")
    paths, labels = zip(*rows)
    if len(set(paths)) != len(paths):
        raise ValueError("Duplicate image paths")
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    if source:
        if any(not str(group).strip() for group in labels):
            raise ValueError("Empty group ID")
        return list(paths), list(labels)
    ratings = np.asarray(labels, dtype=float)
    if not np.isfinite(ratings).all() or not np.ptp(ratings):
        raise ValueError("Expected finite, nonconstant ratings")
    return list(paths), ratings


def manifest(file, *, source=False):
    """Relative image paths are resolved against the manifest's parent."""
    file = Path(file)
    key = "group" if source else "mos"
    with file.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not {"path", key}.issubset(reader.fieldnames or []):
            raise ValueError(f"Expected CSV columns: path,{key}")
        rows = [(file.parent / r["path"], r[key].strip()) for r in reader]
    return _checked(rows, source=source)


def _tid(folder):
    # The last index determines reproducible row order, never the preference.
    files = {}
    for path in folder.iterdir():
        match = re.fullmatch(r"i(\d+)_(\d+)_(\d+)\.bmp", path.name, re.I)
        if match:
            key = tuple(map(int, match.groups()))
            if key in files:
                raise ValueError(f"Duplicate TID2013 index {key}")
            files[key] = path
    expected = list(product(range(1, 26), range(1, 25), range(1, 6)))
    if set(files) != set(expected):
        raise ValueError(f"Expected 3000 TID2013 distortions (25 × 24 × 5) in {folder}")
    return _checked([(files[key], key[:2]) for key in expected], source=True)


def _live(folder):
    from scipy.io import loadmat

    table = folder / "Data"

    def read(key):
        return loadmat(table / f"{key}.mat", simplify_cells=True)[key].ravel()

    names, scores = read("AllImages_release"), read("AllMOS_release")
    for name, score in zip(names, scores, strict=True):
        if not re.fullmatch(r"t[1-7]\.bmp", str(name), re.I):
            yield folder / "Images" / str(name), score


def _csiq(folder):
    import pandas as pd

    records = pd.read_excel(folder / "csiq.DMOS.xlsx", sheet_name="all_by_distortion", header=3)
    fields = ["image", "dst_type", "dst_lev", "dmos"]
    index = {p.name.lower(): p for p in (folder / "dst_imgs").rglob("*") if p.is_file()}
    for stem, kind, level, dmos in records[fields].dropna().itertuples(index=False, name=None):
        kind = str(kind).lower().strip().replace(" ", "")
        if kind == "noise":
            kind = "awgn"
        name = f"{str(stem).strip()}.{kind}.{int(level)}.png".lower()
        if name not in index:
            raise FileNotFoundError(name)
        yield index[name], -float(dmos)


def _spaq(folder):
    import pandas as pd

    images = next((folder / name for name in ("TestImage", "Dataset/TestImage", "images")
                   if (folder / name).is_dir()), None)
    sheet = next(folder.rglob("MOS and Image attribute scores.xlsx"), None)
    if images is None or sheet is None:
        raise FileNotFoundError(f"Missing SPAQ images or annotation spreadsheet under {folder}")
    for name, score in pd.read_excel(sheet)[["Image name", "MOS"]].itertuples(index=False, name=None):
        yield images / name, score


def native(dataset, root):
    """Read a complete native release and reject partial evaluations."""
    root = Path(root)
    if dataset == "tid2013":
        return _tid(root / "TID2013" / "distorted_images")
    if dataset == "csiq":
        rows = list(_csiq(root / "CSIQ"))
    elif dataset == "live_challenge":
        rows = list(_live(root / "LIVEC"))
    elif dataset == "spaq":
        rows = list(_spaq(root / "SPAQ"))
    elif dataset in ("kadid10k", "koniq10k"):
        if dataset == "kadid10k":
            table, subdir, name, score = "dmos.csv", "images", "dist_img", "dmos"
        else:
            table = "koniq10k_scores_and_distributions.csv"
            subdir, name, score = "1024x768", "image_name", "MOS_zscore"
        with (root / dataset / table).open(newline="", encoding="utf-8-sig") as f:
            rows = [(root / dataset / subdir / r[name], r[score]) for r in csv.DictReader(f)]
    else:
        raise ValueError(f"Unknown dataset: {dataset}")
    return _checked(rows, size=TESTS[dataset])
