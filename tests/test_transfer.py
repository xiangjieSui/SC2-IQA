from types import SimpleNamespace

import numpy as np

from sc2iqa.core import calibrate
from sc2iqa.transfer import directions, average_precision, metrics, pair_accuracy
from sc2iqa.transfer_data import benchmark, banks


def test_count_groups(tmp_path):
    source, test, y = benchmark(tmp_path, "count448")
    assert len(source.ids) == 160 and len(test.ids) == 640
    assert not set(test.groups) & set(source.groups)
    assert source.load(0).size == (448, 448)
    assert len(banks("count448")["number"]) == 16
    scores = np.column_stack([y, -y])[:, None]
    for result in metrics("count448", test, y, scores).values():
        np.testing.assert_allclose(result, [1., 0.])


def test_transfer_axis():
    x = np.random.default_rng(1).normal(size=(25, 3))
    groups = np.repeat(["left", "right", "omit"], [10, 12, 3])
    for j, t in enumerate(np.eye(3)):
        ref = calibrate(x[:22], groups[:22], t, transfer=True)
        np.testing.assert_allclose(directions(x, groups, np.eye(3))[j, 1], ref.v)


def test_metrics():
    assert average_precision(np.array([True, False]), np.array([1., 1.])) == .5
    y = np.array([1., 1., 2.])
    p = np.array([[0.], [1.], [1.]])
    np.testing.assert_allclose(pair_accuracy(y, p), [.75])
    test = SimpleNamespace(ids=["a", "b", "c"])
    assert metrics("attributes", test, np.array([[.1], [.8], [.9]]), p[:, None])["AP"][0] == 1
    assert metrics("SUNAttributes", test, np.array([[0], [.5], [1]]), p[:, None])["AP"][0] == 1
    pair = [(0, np.array([0, 1]), np.array([1, 2]), np.array([-1, 1]))]
    assert metrics("WhittleSearchShoes", test, pair, p[:, None])["pair_acc_ordered"][0] == .75
