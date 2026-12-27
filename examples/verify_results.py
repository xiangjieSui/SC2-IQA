"""Check the published SC² results on CPU without downloading images or weights."""
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def table(name):
    file = ROOT / "results" / (name + ".csv")
    if not file.is_file():
        raise FileNotFoundError(f"Missing results/{file.name}. Use the complete repository.")
    return pd.read_csv(file)


def cells(data, keys):
    form = data[data.method.isin(["initial", "joint", "type", "severity", "reference", "covariance"])]
    counts = form.groupby(keys + ["dataset", "method"]).size()
    assert (counts.xs("type", level="method") == 20).all()
    mean = form.groupby(keys + ["dataset", "method"])[["srcc", "plcc"]].mean()
    return mean.unstack("method")


def contrasts(data, keys, method="pair", audit=False):
    curve = data[data.method == method].groupby(keys + ["dataset", "gap_or_groups", "swap"])
    a = curve.srcc.mean().unstack(["gap_or_groups","swap"])
    assert a.shape[1] == 20 and (curve.size() == 10).all()
    if audit:
        direct = a[1,0] - a[4,1]
        nwins = int((direct.groupby(level="encoder").mean() > 0).sum())
        positive = int((direct > 0).sum())
        assert (nwins, positive) == {"fixed": (8, 26), "pair": (6, 25)}[method]
        print(f"{method}: same-scene adjacent above cross-scene extreme "
              f"on {nwins}/8 means and {positive}/40 cells.")
    return (a[1,0] - a[1,1]) - (a[4,0] - a[4,1])


def main():
    manifest = ROOT / "SHA256SUMS"
    if manifest.exists():
        for row in manifest.read_text().splitlines():
            checksum, name = row.split("  ", 1)
            assert sha256((ROOT/name).read_bytes()).hexdigest() == checksum, name
    original = table("mechanism")
    assert len(original) == 17040
    base = cells(original, ["encoder"])
    assert len(base) == 40
    expected = table("iqa").rename(columns={"model":"encoder"}).set_index(["encoder","dataset"])
    for metric in ("srcc","plcc"):
        for method, arm in (("joint","sc2"),("initial","initial")):
            np.testing.assert_allclose(base[metric, method], expected.loc[base.index,arm+"_"+metric],
                                       rtol=0, atol=1e-8)
    sr = base["srcc"]
    assert (sr.joint > sr.type).sum() == 38
    assert (sr.joint > sr.initial).sum() == 36
    assert (contrasts(original, ["encoder"], "fixed", audit=True) > 0).all()
    contrast = contrasts(original, ["encoder"], audit=True)
    assert len(contrast) == 40 and (contrast > 0).all()
    print("Main protocol: five-database means")
    print(base.groupby(level=0).mean().round(4).to_string())
    print("Difference of swap losses (adjacent minus extreme):")
    print(contrast.unstack().round(4).to_string())
    extra = table("activation")
    keys = ["encoder","activation"]
    stats = cells(extra, keys)
    assert len(extra) == 8520 and len(stats) == 20
    print("Activation controls: five-database means")
    print(stats.groupby(level=keys).mean().round(4).to_string())
    print("Activation controls: difference of swap losses")
    print(contrasts(extra, keys).unstack().round(4).to_string())
    budget = table("group_budget")
    assert len(budget) == 400
    assert not budget.duplicated(["bb", "dataset", "groups"]).any()
    assert (budget.groupby(["bb", "dataset"]).size() == 10).all()
    b = budget.query("groups==600").set_index(["bb","dataset"])
    for rule, method in [("sc2","joint"),("weighted_cov","covariance")]:
        for metric in ("srcc", "plcc"):
            np.testing.assert_allclose(b.loc[base.index,rule+"_"+metric], base[metric,method],
                                       rtol=0, atol=1e-8)
    paired = table("paired")
    assert len(paired) == 24
    assert not paired.duplicated(["database", "metric", "baseline"]).any()
    vit = expected.loc["ViT-L-14"]
    for metric in ("srcc", "plcc"):
        gains = vit["sc2_" + metric] - vit["initial_" + metric]
        rows = paired[(paired.metric == metric.upper()) & (paired.baseline == "Initial")]
        deltas = rows.set_index("database").delta
        np.testing.assert_allclose(deltas.loc[gains.index], gains, rtol=0, atol=1e-8)
        np.testing.assert_allclose(deltas["mean"], gains.mean(), rtol=0, atol=1e-8)
    print("Paired comparisons conditional on the five databases")
    summary = paired.query("database == 'mean'").drop(columns="omitting_database")
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
