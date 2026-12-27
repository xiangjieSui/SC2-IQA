"""SC² in NumPy. No encoder, GPU, ratings or test-set statistics required."""
import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ASSETS = Path(__file__).parent / "assets"


def iqa_pairs():
    """Return the 16 (positive, negative) pairs in the paper."""
    with (ASSETS / "iqa_prompts.csv").open(encoding="utf-8", newline="") as f:
        return [(r["positive"], r["negative"]) for r in csv.DictReader(f)]


def _array(x, ndim):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != ndim or not x.size or not np.isfinite(x).all():
        raise ValueError(f"Expected a finite, nonempty {ndim}D array")
    return x


def unit(x):
    """Normalize the last dimension, with U(0) = 0."""
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.divide(x, n, out=np.zeros_like(x, dtype=float), where=n > 0)


def text_direction(positive, negative):
    """Contrast aligned [pairs, dimensions] embeddings, then pool unit contrasts."""
    p, n = _array(positive, 2), _array(negative, 2)
    if p.shape != n.shape:
        raise ValueError("Expected the same shape for positive and negative embeddings")
    contrasts = unit(unit(p) - unit(n))
    t = unit(contrasts.sum(axis=0))
    if not t.any():
        raise ValueError("Prompt pairs give a zero text direction")
    return t


@dataclass(frozen=True)
class Direction:
    """Initial text direction and the unscaled visual correction."""
    t: np.ndarray
    m: np.ndarray

    def __post_init__(self):
        t, m = _array(self.t, 1), _array(self.m, 1)
        if t.shape != m.shape or not np.isclose(np.linalg.norm(t), 1):
            raise ValueError("Expected a unit text direction and equal vector sizes")
        if np.linalg.norm(m) > 1 + 1e-6 or t @ m < -1e-6:
            raise ValueError("Invalid visual correction")
        object.__setattr__(self, "t", t)
        object.__setattr__(self, "m", m)

    @property
    def v(self):
        return unit(self.t + self.m)

    def score(self, features, *, initial=False):
        """Project pooled features, keeping FP16 cache entries in half precision."""
        x = np.asarray(features)
        axis = self.t if initial else self.v
        if x.dtype == np.float16:
            axis = axis.astype(np.float16)
        return x @ axis

    def save(self, path, model):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as out:
            np.savez_compressed(out, model=model, t=self.t, m=self.m)

    @classmethod
    def load(cls, model, path=None):
        if path is None:
            from .encoders import MODELS

            if model not in MODELS:
                raise ValueError(f"Unknown model: {model}")
            path = ASSETS / "directions" / f"{model}.npz"
        with np.load(path, allow_pickle=False) as data:
            if data["model"].item() != model:
                raise ValueError("The direction and model do not match")
            return cls(data["t"], data["m"])


def calibrate(features, groups, text, *, transfer=False):
    """Fit from pooled [images, dimensions] features and one group ID per image.

    IQA: compare the model's highest and lowest scores within each group.
    Transfer: compare mean features from the two tails of each group.
    Both use the same distance-weighted update across groups.
    """
    x, t = _array(features, 2), unit(_array(text, 1))
    if x.shape[1] != len(t) or len(groups) != len(x) or not t.any():
        raise ValueError("Check group count, embedding dimensions and text direction")
    indices = defaultdict(list)
    for i, key in enumerate(groups):
        indices[key].append(i)

    scores = x @ t
    differences = []
    for key, ids in indices.items():
        if len(ids) < 2:
            raise ValueError(f"Group {key!r} needs at least two images")
        s = scores[ids]
        if transfer:
            k = max(1, len(ids) // 5)
            order = np.asarray(ids)[np.argsort(s, kind="stable")]
            delta = x[order[-k:]].mean(0) - x[order[:k]].mean(0)
        else:
            # Both argmax and argmin return the first occurrence on ties.
            delta = x[ids[s.argmax()]] - x[ids[s.argmin()]]
        differences.append(delta)

    d = np.stack(differences)
    total_distance = np.linalg.norm(d, axis=1).sum()
    m = d.sum(0) / total_distance if total_distance else np.zeros_like(t)
    return Direction(t, m)
