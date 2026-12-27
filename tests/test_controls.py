import csv
from pathlib import Path

import numpy as np

from examples.controls import SEEDS, level_partitions, partitions, rotations
from sc2iqa.core import calibrate, unit

ROOT = Path(__file__).resolve().parents[1]


def test_comparison_groups():
    for name, seed, ids in partitions():
        np.testing.assert_array_equal(np.sort(ids.ravel()), np.arange(3000))
        scene, kind, _ = np.unravel_index(ids, (25, 24, 5))
        if name in ("joint", "scene"):
            assert (scene == scene[:, :1]).all()
        if name in ("joint", "type"):
            assert (kind == kind[:, :1]).all()
        if name in ("scene", "type"):
            other = kind if name == "scene" else scene
            assert (np.diff(np.sort(other, axis=1), axis=1) > 0).all()


def test_complete_severity_coverage():
    original = {(name, seed): ids for name, seed, ids in partitions()}
    seen = set()
    for name, seed, ids in level_partitions():
        assert (name, seed) not in seen
        seen.add((name, seed))
        np.testing.assert_array_equal(np.sort(ids.ravel()), np.arange(3000))
        scene, kind, level = np.unravel_index(ids, (25, 24, 5))
        np.testing.assert_array_equal(np.sort(level, axis=1), np.tile(np.arange(5), (600, 1)))
        if name in ("scene", "type", "joint"):
            np.testing.assert_array_equal(ids // 5, original[name, seed] // 5)
        if name == "distinct":
            for feature in (scene, kind):
                assert np.all(np.diff(np.sort(feature, axis=1), axis=1) > 0)
    assert seen == set(original) | {("distinct", seed) for seed in SEEDS}


def test_rotations():
    rng = np.random.default_rng(135)
    x = rng.normal(size=(3000, 5))
    t = unit(rng.normal(size=5))
    v = calibrate(x, np.repeat(np.arange(600), 5), t).v
    variants = dict(rotations(x, t, v))
    np.testing.assert_allclose(variants["range"], v)
    np.testing.assert_allclose(np.stack(list(variants.values())) @ t, t @ v)


def test_paper_cells():
    for name, expected in [("controls", 920), ("transfer", 80)]:
        with (ROOT / "results" / (name + ".csv")).open(newline="") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == expected
        if name == "controls":
            out = [r for r in rows if r["bank"] == "SC2" and r["method"] == "range"]
            assert len(out) == 40
            assert round(np.mean([float(r["srcc"]) for r in out]), 3) == .746
