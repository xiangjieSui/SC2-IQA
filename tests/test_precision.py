"""Offline precision checks. No checkpoints or CUDA device are required."""
import numpy as np
import pytest
from PIL import Image

from sc2iqa import Direction, Scorer, cli
from sc2iqa.encoders import Encoder, inference_settings


@pytest.mark.parametrize("model", ["RN50", "ViT-L-14"])
def test_defaults_and_overrides(model):
    assert inference_settings(model, "cuda:1", None) == ("cuda:1", True)
    assert inference_settings(model, "cuda", False) == ("cuda", False)
    assert inference_settings(model, "cpu", None) == ("cpu", False)
    assert inference_settings("EVA02-B-16", "cuda", None) == ("cuda", False)
    with pytest.raises(ValueError, match="FP16"):
        inference_settings(model, "cpu", True)
    with pytest.raises(ValueError, match="FP16"):
        inference_settings("EVA02-B-16", "cuda", True)


def test_cached_half_features_keep_half_scores():
    axis = Direction.load("RN50")
    x = np.stack([axis.t, axis.v]).astype(np.float16)
    for initial, vector in ((True, axis.t), (False, axis.v)):
        actual = axis.score(x, initial=initial)
        assert actual.dtype == np.float16
        np.testing.assert_array_equal(actual, x @ vector.astype(np.float16))
        assert axis.score(x.astype(float), initial=initial).dtype == np.float64


def test_cli_cache_precision_and_csv(tmp_path, monkeypatch):
    class FakeEncoder:
        def __init__(self, name, *, device, weights, fp16):
            assert fp16 and device == "cuda"

        def images(self, images, batch_size):
            return np.array([[im.getpixel((0, 0))[0], 1] for im in images], dtype=np.float16)

    monkeypatch.setattr(cli, "Encoder", FakeEncoder)
    manifest, axis, cache = (tmp_path / n for n in ("data.csv", "axis.npz", "cache.npz"))
    Direction([1, 0], [0, 0.5]).save(axis, "RN50")
    for i in range(3):
        Image.new("RGB", (70, 70), (i, 0, 0)).save(tmp_path / f"{i}.png")
    manifest.write_text("path,mos\n0.png,0\n1.png,1\n2.png,2\n", encoding="utf-8")
    cmd = ["evaluate", "--device", "cuda", "--manifest", str(manifest),
           "--cache", str(cache), "--axis", str(axis)]
    cli.main(cmd)
    with np.load(cache) as data:
        assert data["features"].dtype == np.float16
        expected = Direction.load("RN50", axis).score(data["features"])
    monkeypatch.setattr(cli, "Encoder", None)
    output = tmp_path / "scores.csv"
    cli.main(cmd + ["--fp16", "--predictions", str(output)])
    actual = np.loadtxt(output, delimiter=",", skiprows=1, usecols=3)
    np.testing.assert_array_equal(actual, expected.astype(float))
    with pytest.raises(ValueError, match="cache"):
        cli.main(cmd + ["--fp32"])


def test_half_inference_including_zero_view(monkeypatch):
    torch = pytest.importorskip("torch")
    from sc2iqa import scorer

    class FakeEncoder(Encoder):
        def __init__(self, *args, **kwargs):
            self.fp16 = True
            self.device = torch.device("cpu")

        def _image_batch(self, pixels):
            z = torch.zeros((len(pixels), len(axis.t)), dtype=torch.float16)
            if pixels.shape[1] == 101:
                z[:, :2] = torch.tensor([3, 4])
            return z

    axis = Direction.load("RN50")
    monkeypatch.setattr(scorer, "Encoder", FakeEncoder)
    model = Scorer()
    image = Image.new("RGB", (143, 101))
    views = model.encoder.half_views([image])
    assert views.dtype == torch.float16 and views.shape == (1, 5, len(axis.t))
    assert torch.isfinite(views).all() and not views[:, 1:].any()
    pooled = model.encoder.images([image])
    assert pooled.dtype == np.float16
    np.testing.assert_allclose(pooled[0, :2], [.12, .16], atol=.0002)
    for initial in (False, True):
        result = model.predict([image], initial=initial)
        assert result.dtype == torch.float16
        assert model(image, initial=initial) == float(result[0])
        np.testing.assert_allclose(result.numpy(), axis.score(pooled, initial=initial), atol=1e-5)
