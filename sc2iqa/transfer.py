"""Distance-weighted transfer and the metrics in Tables 4 and I.1."""
from pathlib import Path

import numpy as np

from .core import unit
from .transfer_data import banks, benchmark, NAMES


def group_indices(groups):
    keys = np.asarray(groups)
    return [ix for name in np.unique(keys) if len(ix := np.flatnonzero(keys == name)) >= 5]


def directions(x, groups, text):
    """Attribute by direction by dimension. No test feature or label input."""
    x, text = np.asarray(x, float), np.asarray(text, float)
    indices = group_indices(groups)
    if not indices or len(groups) != len(x) or not np.isfinite(x).all():
        raise ValueError("Need finite features and a group with at least five images")
    scores = x @ text.T
    differences = []
    for ids in indices:
        k = max(1, len(ids)//5)
        order = ids[np.argsort(scores[ids], axis=0, kind="stable")]
        differences.append(x[order[-k:]].mean(0) - x[order[:k]].mean(0))
    d = np.stack(differences)
    total = np.linalg.norm(d, axis=-1).sum(0)[:, None]
    total[total == 0] = 1
    axes = [text, unit(text + d.sum(0)/total)]
    for seed in range(20261220, 20261228):
        sign = np.random.default_rng(seed).choice([-1., 1.], len(d))
        axes.append(unit(text + np.einsum("g,gad->ad", sign, d)/total))
    return np.stack(axes, axis=1)


def average_precision(positive, scores):
    """AP at distinct score thresholds, including all ties together."""
    order = np.argsort(-scores, kind="stable")
    ends = np.r_[scores[order][1:] != scores[order][:-1], True]
    tp = np.cumsum(positive[order])[ends]
    precision = tp / (1 + np.flatnonzero(ends))
    return np.dot(np.diff(tp, prepend=0), precision) / tp[-1]


def pair_accuracy(y, p):
    i, j = np.where(y[:, None] > y[None, :])
    if not len(i):
        return np.full(p.shape[1], np.nan)
    return .5 + .5 * np.sign(p[i] - p[j]).mean(0)


def metrics(task, test, labels, p):
    """p: [images, attributes, methods]. Return one vector per reported metric."""
    if len(test.ids) != len(p) or not np.isfinite(p).all():
        raise ValueError("Missing or nonfinite predictions")
    if task in ("attributes", "SUNAttributes"):
        if labels.shape != p.shape[:2]:
            raise ValueError("Attribute/prediction shape mismatch")
        pos, neg = ((labels > .8, labels < .2) if task == "attributes"
                    else (labels >= .5, labels == 0))
        ap = []
        for j in range(len(pos.T)):
            valid = pos[:, j] | neg[:, j]
            if pos[:, j].any() and neg[:, j].any():
                ap.append([average_precision(pos[valid, j], s) for s in p[valid, j].T])
        if not ap:
            raise ValueError("No attribute has both positive and negative examples")
        return {"AP": np.mean(ap, axis=0)}
    if task in ("WhittleSearchShoes", "UT-Zappos50K"):
        rows = [.5 + .5*np.sign((p[a, j]-p[b, j])*side[:, None]).mean(0)
                for j, a, b, side in labels if len(a)]
        key = "pair_acc_ordered" if task == "WhittleSearchShoes" else "pair_acc_10splits"
        return {key: np.mean(rows, axis=0)}
    s = p[:, 0, :]
    if task == "count448":
        by_mode = {"size": [], "area": []}
        for ix in group_indices(test.groups):
            mode = test.groups[ix[0]].split("/")[-1]
            by_mode[mode].append(pair_accuracy(labels[ix], s[ix]))
        return {"pair_acc_"+m: np.mean(v, axis=0) for m, v in by_mode.items()}
    out = {"pair_acc": pair_accuracy(labels, s)}
    if task == "FSC147":
        classes = np.asarray(test.groups)
        rows = [pair_accuracy(labels[classes == c], s[classes == c]) for c in np.unique(classes)]
        out["within_class_pair_acc"] = np.nanmean(rows, axis=0)
    return out


def evaluate(task, source, test, labels, x, z, text):
    axes = directions(x, source.groups, text)
    p = (np.asarray(z) @ axes.reshape(-1, axes.shape[-1]).T).reshape(len(z), *axes.shape[:2])
    for metric, scores in metrics(task, test, labels, p).items():
        yield dict(dataset=task, metric=metric, initial=float(scores[0]),
                   distance_weighted=float(scores[1]), random_signs=float(scores[2:].mean()))


def features(data, encoder, folder):
    file = folder / f"{data.key}.npz"
    if file.exists():
        with np.load(file, allow_pickle=False) as saved:
            if not np.array_equal(saved["ids"], data.ids):
                raise ValueError(f"Input list changed. Use a fresh cache: {file}")
            return saved["x"]
    parts = []
    for begin in range(0, len(data.ids), 8):
        images = [data.load(i) for i in range(begin, min(begin+8, len(data.ids)))]
        parts.append(encoder.images(images))
    x = np.concatenate(parts)
    with file.open("xb") as f:
        np.savez(f, ids=data.ids, x=x)
    return x


def run(encoder, root, cache, tasks):
    folder = Path(cache) / encoder.name
    folder.mkdir(parents=True, exist_ok=True)
    for task in tasks:
        source, test, labels = benchmark(root, task)
        text = np.stack([encoder.text(pairs) for pairs in banks(task).values()])
        x, z = [features(data, encoder, folder) for data in (source, test)]
        for row in evaluate(task, source, test, labels, x, z, text):
            yield dict(backbone=encoder.name, **row)


def main():
    import argparse
    import json
    from .encoders import Encoder, MODELS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, default="RN50")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", choices=NAMES, default=list(NAMES))
    parser.add_argument("--weights")
    parser.add_argument("--device")
    args = parser.parse_args()
    encoder = Encoder(args.model, device=args.device, weights=args.weights, fp16=False)
    for result in run(encoder, args.root, args.cache, args.tasks):
        print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
