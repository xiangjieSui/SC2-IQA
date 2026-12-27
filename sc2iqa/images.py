"""Five native-aspect views. Views of different shapes are never padded."""
from collections import defaultdict

import numpy as np
from PIL import Image

from .core import unit


def views(image):
    image = image.convert("RGB")
    short = min(image.size)
    if short > 448:
        size = tuple(round(d * 448 / short) for d in image.size)
        image = image.resize(size, Image.Resampling.LANCZOS)
    a = np.asarray(image)
    h, w = a.shape[0] // 2, a.shape[1] // 2
    if min(h, w) < 1:
        raise ValueError("Image is too small to split into quadrants")
    return a, a[:h, :w], a[:h, w:], a[h:, :w], a[h:, w:]


def ordered_views(images, encode, batch_size):
    """Group equal shapes for encoding, then restore image and quadrant order."""
    buckets = defaultdict(list)
    for i, image in enumerate(images):
        for j, view in enumerate(views(image)):
            buckets[view.shape].append((5 * i + j, view))
    if not buckets or batch_size < 1:
        raise ValueError("Expected images and a positive batch size")
    result = [None] * sum(map(len, buckets.values()))
    for bucket in buckets.values():
        for start in range(0, len(bucket), batch_size):
            indices, arrays = zip(*bucket[start:start + batch_size])
            z = encode(np.stack(arrays))
            if z.ndim != 2 or len(z) != len(indices):
                raise ValueError("Invalid encoder features")
            for idx, row in zip(indices, z):
                result[idx] = row
    return result


def pooled_features(images, encode, batch_size=8):
    """NumPy reference path for the non-FP16 encoders."""
    z = np.asarray(ordered_views(images, encode, batch_size), dtype=float)
    if not np.isfinite(z).all():
        raise ValueError("Invalid encoder features")
    # The mean is not renormalized. Its norm can differ across images.
    return unit(z).reshape(-1, 5, z.shape[1]).mean(axis=1)
