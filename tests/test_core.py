import numpy as np
import pytest

from sc2iqa import Direction, calibrate, text_direction
from sc2iqa.core import iqa_pairs


def test_prompt_contrasts_are_unit_vectors_before_pooling():
    positive = [[5, 0], [1, 1]]
    negative = [[-1, 0], [1, -1]]
    np.testing.assert_allclose(text_direction(positive, negative), np.ones(2) / np.sqrt(2))
    with pytest.raises(ValueError):
        text_direction(positive, positive)


def test_comparisons_are_local_and_length_weighted(tmp_path):
    features = [[20, 0], [0, 2], [21, 0], [0, 0]]
    axis = calibrate(features, ["a", "b", "a", "b"], [1, 1])
    np.testing.assert_allclose(axis.m, [1/3, 2/3])
    expected = axis.t + axis.m
    np.testing.assert_allclose(axis.v, expected / np.linalg.norm(expected))
    axis.save(tmp_path / "axis.npz", "test")
    restored = Direction.load("test", tmp_path / "axis.npz")
    np.testing.assert_allclose(restored.score(features), np.array(features) @ axis.v)
    with pytest.raises(ValueError, match="model"):
        Direction.load("other", tmp_path / "axis.npz")


def test_ties_and_failures():
    tied = calibrate([[1, 0], [1, 1]], ["x", "x"], [1, 0])
    np.testing.assert_array_equal(tied.m, [0, 0])
    np.testing.assert_array_equal(tied.v, tied.t)
    with pytest.raises(ValueError):
        calibrate([[1, 2]], ["only"], [1, 0])
    with pytest.raises(ValueError):
        calibrate([[1, np.nan], [1, 1]], ["x", "x"], [1, 0])


@pytest.mark.parametrize("transfer", [False, True])
def test_shared_distance_weighting(transfer):
    x = [[0, 0], [3, 0], [0, 0], [0, 1]]
    np.testing.assert_allclose(calibrate(x, ["a", "a", "b", "b"], [1, 1],
                                        transfer=transfer).m, [.75, .25])
    zeros = calibrate(np.zeros((4,2)), [0,0,1,1], [1,1], transfer=transfer)
    np.testing.assert_array_equal(zeros.m, [0, 0])


def test_transfer_uses_tail_means_before_weighting():
    # The ten-image group contributes (8.5 - 0.5, 0), the other (0, 2).
    x = [[i, 0] for i in range(10)] + [[0, 0], [0, 2]]
    axis = calibrate(x, [0]*10 + [1]*2, [1, 1], transfer=True)
    np.testing.assert_allclose(axis.m, [.8, .2])


def test_release_assets():
    from sc2iqa.encoders import MODELS

    assert len(MODELS) == 8
    assert len(set(iqa_pairs())) == 16
    for model in MODELS:
        axis = Direction.load(model)
        assert np.isclose(np.linalg.norm(axis.v), 1)
        assert 0 < np.linalg.norm(axis.m) <= 1
        assert axis.t @ axis.m > 0
