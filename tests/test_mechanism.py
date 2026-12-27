"""Small CPU fixtures for the paper's calibration controls."""
import numpy as np
from scipy.stats import pearsonr, spearmanr

from examples.mechanism import axes, budget, correlations, selection
from examples.paired import sample
from sc2iqa.core import unit


def test_independent_norm_and_pair_swaps():
    rng = np.random.default_rng(712)
    x = rng.normal(size=(3000, 6))
    t = unit(rng.normal(size=6))
    refs = rng.normal(size=(25, 6))
    variants, rates = axes(x, t, refs, grid=True)
    assert len(rates) == 10 * 4 * 5 * 2
    assert len([k for k in variants if k[0] == "type"]) == 20
    v = variants["joint", -1, 0, 0]
    for key, w in variants.items():
        np.testing.assert_allclose(w @ w, 1, atol=1e-12)
        if key[0] == "fixed":
            np.testing.assert_allclose(w @ t, v @ t, atol=1e-12)
    z = x.reshape(600, 5, -1)
    diff = z[:, :, None] - z[:, None, :]
    dt = diff @ t
    m = (diff * dt[..., None]).sum((0,1,2)) / (np.linalg.norm(diff, axis=3) * abs(dt)).sum()
    np.testing.assert_allclose(variants["covariance", 0, 600, 0], unit(t + m))
    # The covariance arm really has its own angle.
    assert abs(unit(t+m) @ t - v @ t) > 1e-6


def test_reference_never_enters_self_calibration():
    rng = np.random.default_rng(577)
    x = rng.normal(size=(3000, 4))
    t = unit(rng.normal(size=4))
    refs = rng.normal(size=(25, 4))
    original = dict(selection(x, t, refs))
    swapped = dict(selection(x, t, -refs))
    for key in original:
        assert np.array_equal(original[key], swapped[key]) == (key[0] != "reference")
    for _, v in budget(np.ones_like(x), t, False):
        np.testing.assert_allclose(v, t)


def test_correlation_ties_and_clusters():
    rng = np.random.default_rng(85)
    z = rng.normal(size=(80, 4))
    y = np.arange(80) // 2
    t = np.array([1.,0,0,0])
    key, sr, pl = next(correlations(y, z, {"t": t}))
    assert key == "t"
    np.testing.assert_allclose([sr,pl], [spearmanr(y,z[:,0])[0], pearsonr(y,z[:,0])[0]])
    a = np.stack([y, z[:,0], z[:,0], z[:,1]])
    direct, draws = sample(a, np.arange(80)//4, rng, 20)
    assert draws.shape == (20, 2, 2)
    np.testing.assert_allclose(direct[:,0], [sr,pl])
    np.testing.assert_allclose(draws[:,:,0], 0)
