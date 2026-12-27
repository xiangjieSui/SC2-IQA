"""Paired uncertainty for fixed encoders and fixed evaluation databases."""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from sc2iqa.benchmarks import TESTS


def stats(a):
    def corr(x):
        x = x - x.mean(axis=1, keepdims=True)
        x = x / np.linalg.norm(x, axis=1, keepdims=True)
        return x[1:] @ x[0]
    return np.stack([corr(rankdata(a, axis=1)), corr(a)])


def sample(a, groups, rng, repetitions):
    if not np.isfinite(a).all() or len(groups) != a.shape[1]:
        raise ValueError("Invalid score/cluster matrix")
    distinct = np.unique(groups)
    if len(distinct) == len(groups):
        blocks = None
    else:
        blocks = [np.flatnonzero(groups == k) for k in distinct]
    draws = []
    for _ in range(repetitions):
        idx = rng.integers(len(distinct), size=len(distinct))
        if blocks is not None:
            idx = np.concatenate([blocks[k] for k in idx])
        r = stats(a[:, idx])
        draws.append(r[:, :1] - r[:, 1:])
    if not np.isfinite(draws).all():
        raise ValueError("A resample has constant ratings or scores")
    return stats(a), np.array(draws)


def summary(inputs, repetitions=3000, seed=20261227):
    rng = np.random.default_rng(seed)
    direct, draws = [], []
    for ds in TESTS:
        scores, groups = inputs[ds]
        result, boot = sample(scores, groups, rng, repetitions)
        direct.append(result)
        draws.append(boot)
    direct = np.array(direct)
    diffs = direct[:, :, :1] - direct[:, :, 1:]
    for i, ds in enumerate([*TESTS, "mean"]):
        point = diffs[i] if i < len(TESTS) else diffs.mean(0)
        dist = draws[i] if i < len(TESTS) else np.mean(draws, axis=0)
        ci = np.percentile(dist, [2.5, 97.5], axis=0)
        for k, metric in enumerate(("SRCC", "PLCC")):
            for j, baseline in enumerate(("Q-Debias", "Initial")):
                leave = np.delete(diffs, i, axis=0).mean(0)[k,j] if i < len(TESTS) else ""
                yield [ds, metric, baseline, point[k,j], *ci[:,k,j], leave]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    data = {}
    for name, n in TESTS.items():
        with (args.folder / f"{name}.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        groups = np.array([r["scene"] for r in rows])
        count = {"csiq": 30, "kadid10k": 81}.get(name, n)
        if len(rows) != n or len(np.unique(groups)) != count or "" in groups:
            raise ValueError(f"Check scene or image IDs in {name}")
        data[name] = np.array([[float(r[k]) for r in rows]
                               for k in ("mos", "sc2", "qdebias", "initial")]), groups
    rows = list(summary(data))
    with args.output.open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["database","metric","baseline","delta","low","high","omitting_database"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
