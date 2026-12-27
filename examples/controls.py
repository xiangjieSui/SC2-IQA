"""Appendices E.1 and G.2: compare grouping rules and rotations at the same angle."""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from scipy.stats import rankdata

from sc2iqa.core import unit, calibrate
from sc2iqa.encoders import Encoder, MODELS
from sc2iqa.benchmarks import native, TESTS
from sc2iqa.cli import _extract

SEEDS = range(20261220, 20261240)


def distinct(cube, rng):
    # Each block contains n groups from n categories with 5 variants per category.
    # Randomly assign variants to five slots. Distinct offsets avoid repeated categories.
    k, n, _ = cube.shape

    def perm(shape):
        return rng.random(shape).argsort(-1)

    variants = np.take_along_axis(cube, perm(cube.shape), axis=2)
    offsets = perm((k, n))[:, :5]
    cats = (np.arange(n)[None, :, None] + offsets[:, None, :]) % n
    cats = perm((k, n))[np.arange(k)[:, None, None], cats]
    return variants[np.arange(k)[:, None, None], cats, np.arange(5)].reshape(-1, 5)


def partitions():
    cube = np.arange(3000).reshape(25, 24, 5)
    yield "joint", -1, cube.reshape(-1, 5)
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        yield "random", seed, rng.permutation(3000).reshape(-1, 5)
        yield "type", seed, distinct(cube.swapaxes(0, 1), rng)
        yield "scene", seed, distinct(cube, rng)


def level_partitions():
    """One image of each nominal TID2013 severity per group, for diagnostics only."""
    cube = np.arange(3000).reshape(25, 24, 5)
    levels = np.arange(5)
    for name, seed, ids in partitions():
        if name != "random":
            # Each scene/type cell occurs once in each column. Keep every slot.
            yield name, seed, ids // 5 * 5 + levels
            continue
        rng = np.random.default_rng(seed)
        yield name, seed, np.column_stack([
            rng.permutation(cube[:, :, k].ravel()) for k in levels
        ])

        # Stricter control: cyclic offsets ensure a bijection at each level
        # and distinct scene IDs and distortion types within each group.
        def distinct_ids(n):
            offsets = rng.permutation(n)[:5]
            return rng.permutation(n)[(np.arange(n)[:, None] + offsets) % n]

        scenes, types = distinct_ids(25), distinct_ids(24)
        yield "distinct", seed, cube[scenes[:, None, :], types[None, :, :], levels].reshape(-1, 5)


def fitted(x, t, partition_fn=partitions):
    yield "initial", -1, t
    scores = x @ t
    for name, seed, ids in partition_fn():
        s = scores[ids]
        rows = np.arange(len(ids))
        d = x[ids[rows, s.argmax(1)]] - x[ids[rows, s.argmin(1)]]
        total = np.linalg.norm(d, axis=1).sum()
        m = d.sum(0) / total if total else np.zeros_like(t)
        v = unit(t + m)
        if seed in (-1, SEEDS[0]):
            z = x[ids].reshape(x.shape)
            ref = calibrate(z, np.repeat(rows, 5), t)
            np.testing.assert_allclose(ref.v, v, atol=1e-10)
        yield name, seed, v


def rotations(x, t, v):
    groups = x.reshape(600, 5, -1)
    h = (groups - groups.mean(1, keepdims=True)).reshape(x.shape)
    cov = h.T @ h / len(h)
    n = len(t)
    _, vectors = eigh(cov, subset_by_index=(n-1, n-1))
    pc = vectors[:, 0]
    if pc @ t < 0:
        pc = -pc
    cosine = t @ v
    sine = np.linalg.norm(v - cosine * t)
    for key, a in (("pca", pc), ("cov", cov @ t), ("range", v)):
        residual = a - t * (a @ t)
        assert np.linalg.norm(residual) > 1e-12
        axis = cosine * t + sine * unit(residual)
        np.testing.assert_allclose([axis @ t, axis @ axis], [cosine, 1], atol=1e-12)
        if key == "range":
            np.testing.assert_allclose(axis, v, atol=1e-12)
        yield key, axis


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--cache", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--weights", type=Path)
    p.add_argument("--device")
    p.add_argument("--all-levels", action="store_true",
                   help="Run the SC² severity-coverage control instead of the prompt/angle controls.")
    p.set_defaults(fp16=False, batch_size=8)
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose a new output file")
    folder = args.cache / args.model
    folder.mkdir(parents=True, exist_ok=True)
    encoder = Encoder(args.model, weights=args.weights, device=args.device, fp16=False)
    args.device = encoder.device

    def read(name):
        paths, y = native(name, args.root)
        args.cache = folder / f"{name}.npz"
        return _extract(args, paths, lambda: encoder), y

    pairs = {}
    with Path(__file__).with_name("public_pairs.tsv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            pairs.setdefault(r["pool"], []).append((r["first"], r["second"]))
    pairs["CLIP-IQA"] = pairs["TorchMetrics16"][:1]
    x, _ = read("tid2013")
    t = encoder.text()
    if args.all_levels:
        axes = {("SC2", key, seed): w for key, seed, w in fitted(x, t, level_partitions)}
    else:
        banks = {key: encoder.text(group) for key, group in pairs.items()}
        banks["SC2"] = t
        axes = {(key, mode, seed): w for key, text in banks.items()
                for mode, seed, w in fitted(x, text)}
        v = axes["SC2", "joint", -1]
        for key, w in rotations(x, t, v):
            axes["SC2", key, -1] = w
    results = []
    for name in TESTS:
        z, y = read(name)
        scores = np.column_stack((y, z @ np.stack(list(axes.values())).T))
        sr, pl = [np.corrcoef(a.T)[0, 1:] for a in (rankdata(scores, axis=0), scores)]
        for key, a, b in zip(axes, sr, pl, strict=True):
            results.append([args.model, name, *key, a, b])
    with args.output.open("x", newline="") as f:
        w = csv.writer(f)
        w.writerow(["encoder", "dataset", "bank", "method", "seed", "srcc", "plcc"])
        w.writerows(results)


if __name__ == "__main__":
    main()
