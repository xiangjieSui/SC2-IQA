"""Selection, pair swaps, and self-scaled covariance controls on five-view features."""
import argparse
import csv
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

if __package__:
    from .controls import fitted, level_partitions
else:
    from controls import fitted, level_partitions
from sc2iqa.core import unit
from sc2iqa.benchmarks import TESTS


def update(d):
    s = np.linalg.norm(d, axis=1).sum()
    return d.sum(0) / s if s else np.zeros(d.shape[1])


def selection(x, t, pristine):
    """Same 3,000 images for each rule. Pristine images only order the last arm."""
    if x.shape != (3000, t.size) or pristine.shape != (25, t.size):
        raise ValueError("Expected scene/type/level order and 25 pristine images")
    def partitions():
        for name, seed, ids in level_partitions():
            if name in ("joint", "type"):
                yield name, seed, ids
    for name, seed, axis in fitted(x, t, partitions):
        yield (name, seed, 0, 0), axis
    z = x.reshape(600, 5, -1)
    yield ("severity", -1, 0, 0), unit(t + update(z[:, 0] - z[:, -1]))
    s = (unit(z) * np.repeat(unit(pristine), 24, axis=0)[:, None, :]).sum(-1)
    rows = np.arange(600)
    d = z[rows, s.argmax(1)] - z[rows, s.argmin(1)]
    yield ("reference", -1, 0, 0), unit(t + update(d))


def budget(x, t, full):
    """Both estimators set their own norm. Neither borrows an angle."""
    z = x.reshape(600, 5, -1)
    s = z @ t
    r = np.arange(600)
    d = z[r, s.argmax(1)] - z[r, s.argmin(1)]
    a, b = np.zeros_like(d), np.zeros(len(d))
    for i, j in combinations(range(5), 2):
        delta, gap = z[:, i] - z[:, j], s[:, i] - s[:, j]
        a += gap[:, None] * delta
        b += np.abs(gap) * np.linalg.norm(delta, axis=1)
    h = z - z.mean(axis=1, keepdims=True)
    np.testing.assert_allclose(a, 5 * ((h @ t)[:, :, None] * h).sum(1), atol=1e-12)
    rng = np.random.default_rng(20261225)
    perm = np.stack([rng.permutation(600) for _ in range(600)])
    for n in ((1, 2, 4, 8, 16, 32, 64, 128, 256, 600) if full else (600,)):
        ids = r[:, None] if n == 1 else perm[:, :n] if n < 600 else r[None, :]
        mask = np.zeros((len(ids), 600))
        mask[np.arange(len(ids))[:, None], ids] = 1
        for name, num, den in (("range", d, np.linalg.norm(d, axis=1)), ("covariance", a, b)):
            total = (mask @ den)[:, None]
            m = np.divide(mask @ num, total, out=np.zeros((len(ids), t.size)), where=total > 0)
            for draw, axis in enumerate(unit(t + m)):
                yield (name, draw, n, 0), axis


def swaps(x, t, v):
    """Pair one mild and one severe image in each group, then exchange partners."""
    cube = np.arange(3000).reshape(25, 24, 5)
    step = np.linalg.norm(v - (v @ t) * t) / (v @ t)
    for seed in range(20261220, 20261230):
        rng = np.random.default_rng(seed)
        order = rng.random((24, 25)).argsort(1)
        extra = rng.permutation(24)
        for gap in range(1, 5):
            level = rng.permutation(np.arange(24) % (5 - gap))
            lo = cube[:, np.arange(24), level].T
            hi = lo + gap
            for j in range(5):
                other = hi.copy()
                for k in range(24):
                    ix = order[k, :6*j + int(extra[k] < 6*j)]
                    other[k, ix] = hi[k, np.roll(ix, 1)]
                assert (hi != other).sum() == 150*j
                delta = x[lo.ravel()] - x[other.ravel()]
                sign = np.where(delta @ t >= 0, 1., -1.)
                m = update(sign[:, None] * delta)
                residual = unit(m - (m @ t) * t)
                yield ("pair", seed, gap, j/4), unit(t + m), (sign > 0).mean()
                yield ("fixed", seed, gap, j/4), unit(t + step * residual), (sign > 0).mean()


def axes(x, t, pristine, grid=False, full=False):
    out = dict(selection(x, t, pristine))
    out.update(budget(x, t, full))
    v = out["joint", -1, 0, 0]
    np.testing.assert_allclose(v, out["range", 0, 600, 0], atol=1e-12)
    rates = {}
    if grid:
        for key, axis, agreement in swaps(x, t, v):
            out[key] = axis
            rates[key] = agreement
    return out, rates


def correlations(y, z, axes):
    def corr(a, b):
        return unit(a-a.mean()) @ unit((b-b.mean(0)).T).T
    y = np.asarray(y, dtype=float)
    ranks = rankdata(y)
    keys = list(axes)
    for start in range(0, len(keys), 64):
        block = keys[start:start+64]
        p = z @ np.stack([axes[k] for k in block]).T
        sr, pl = corr(ranks, rankdata(p, axis=0)), corr(y, p)
        if not np.isfinite([sr, pl]).all():
            raise ValueError("Non-finite predictions or ratings")
        yield from zip(block, sr, pl, strict=True)


def load_shards(folder, mode, expected):
    chunks, ys = [], []
    n = 0
    for p in sorted(folder.glob("[0-9][0-9][0-9][0-9][0-9].npz")):
        if int(p.stem) != n:
            raise ValueError(f"Missing shard before {p.name}")
        with np.load(p, allow_pickle=False) as f:
            z = f["shared" if "shared" in f else mode]
            n += len(z)
            chunks.append(z.mean(1, dtype=float))
            if "y" in f:
                ys.append(f["y"])
    if n != expected:
        raise ValueError(f"Incomplete {folder.name} cache ({n}/{expected})")
    return np.vstack(chunks), np.concatenate(ys) if ys else None


def input_reader(args):
    folder = args.cache / args.model
    if args.mode != "native":
        with np.load(folder/"text.npz") as data:
            t = data[args.mode].astype(float)
        return t, lambda name, n: load_shards(folder/name, args.mode, n)
    if not args.root:
        raise ValueError("Use --root for the eight-encoder experiment")
    from sc2iqa.benchmarks import native
    from sc2iqa.cli import _extract
    from sc2iqa.encoders import Encoder

    enc = Encoder(args.model, weights=args.weights, device=args.device, fp16=False)
    args.fp16, args.device = False, enc.device

    def read(name, expected):
        if name == "pristine":
            refs = {p.name.lower(): p for p in (args.root/"TID2013/reference_images").iterdir()}
            paths, y = [refs[f"i{i:02d}.bmp"] for i in range(1, 26)], None
        else:
            paths, y = native(name, args.root)
        if len(paths) != expected:
            raise ValueError(f"{name}: expected {expected} images")
        opts = argparse.Namespace(**vars(args))
        opts.cache = folder / f"{name}.npz"
        z = _extract(opts, paths, lambda: enc)
        return z.astype(float), y
    return enc.text(), read


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--root", type=Path)
    ap.add_argument("--device")
    ap.add_argument("--weights", type=Path)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--mode", choices=["quick", "gelu", "native"], default="native")
    ap.add_argument("--grid", action="store_true")
    ap.add_argument("--budget", action="store_true")
    args = ap.parse_args()
    if args.output.exists():
        ap.error("Choose a new output file")
    t, read = input_reader(args)
    x, _ = read("tid2013", 3000)
    refs, _ = read("pristine", 25)
    directions, rates = axes(x, t, refs, args.grid, args.budget)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for ds, n in TESTS.items():
        z, y = read(ds, n)
        if y is None or y.shape != (n,):
            raise ValueError("Missing ratings")
        for key, sr, pl in correlations(y, z, directions):
            rows.append([args.model, args.mode, ds, *key, rates.get(key, ""), sr, pl])
    with args.output.open("x", newline="") as f:
        w = csv.writer(f)
        w.writerow(["encoder", "activation", "dataset", "method", "seed_or_draw",
                    "gap_or_groups", "swap", "agreement", "srcc", "plcc"])
        w.writerows(rows)


if __name__ == "__main__":
    main()
