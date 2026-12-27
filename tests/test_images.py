import numpy as np
from PIL import Image

from sc2iqa.images import views, pooled_features


def test_no_upscaling_and_odd_quadrants():
    pixels = np.arange(101 * 143 * 3, dtype=np.uint8).reshape(101, 143, 3)
    whole, a, b, c, d = views(Image.fromarray(pixels))
    np.testing.assert_array_equal(whole, pixels)
    assert a.shape[:2] == (50, 71)
    np.testing.assert_array_equal(np.vstack([np.hstack([a, b]), np.hstack([c, d])]), pixels)
    assert views(Image.new("RGB", (1024, 768)))[0].shape == (448, 597, 3)


def test_normalize_views_not_their_average():
    def encode(batch):
        return np.tile([3, 0] if batch.shape[1] == 100 else [0, 9], (len(batch), 1))

    image = Image.new("RGB", (140, 100))
    np.testing.assert_allclose(pooled_features([image, image], encode), [[.2, .8]] * 2)
