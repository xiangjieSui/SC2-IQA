import json

import numpy as np
import pytest
from PIL import Image

from sc2iqa import Direction
from sc2iqa import cli


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_calibrate_and_evaluate_offline(tmp_path, monkeypatch, capsys, device):
    class Toy:
        def __init__(self, *args, **kwargs):
            self.dtype = np.float16 if kwargs['fp16'] else np.float32

        def images(self, images, batch_size):
            return np.array([[im.getpixel((0, 0))[0], 1] for im in images], dtype=self.dtype)

        def text(self):
            return np.array([1., 0.])

    monkeypatch.setattr(cli, "Encoder", Toy)
    src = tmp_path / "source.csv"
    test = tmp_path / "test.csv"
    output = tmp_path / "axis.npz"
    cache = tmp_path / "features.npz"
    for i in range(3):
        Image.new("RGB", (70, 70), (i, 0, 0)).save(tmp_path / f"{i}.png")
    src.write_text("path,group\n0.png,a\n1.png,a\n", encoding="utf-8")
    test.write_text("path,mos\n0.png,0\n1.png,1\n2.png,2\n", encoding="utf-8")
    cli.main(["calibrate", "--device", device, "--manifest", str(src), "--output", str(output)])
    np.testing.assert_allclose(Direction.load("RN50", output).m, [1, 0])
    capsys.readouterr()
    cmd = ["evaluate", "--device", device, "--manifest", str(test), "--axis", str(output), "--cache", str(cache)]
    cli.main(cmd)
    with np.load(cache) as features:
        assert features["features"].dtype == (np.float16 if device == "cuda" else np.float32)
    results = json.loads(capsys.readouterr().out)
    assert results["sc2"]["srcc"] == pytest.approx(1)
    monkeypatch.setattr(cli, "Encoder", None)
    cli.main(cmd)
    assert json.loads(capsys.readouterr().out) == results
    test.write_text("path,mos\n1.png,1\n0.png,0\n2.png,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="cache"):
        cli.main(cmd)


def test_missing_data_is_not_silently_dropped(tmp_path):
    from sc2iqa.benchmarks import native

    (tmp_path / "TID2013" / "distorted_images").mkdir(parents=True)
    with pytest.raises(ValueError, match="3000"):
        native("tid2013", tmp_path)
