"""Single-image inference with one reusable encoder."""
import math
from pathlib import Path

from PIL import Image

from .core import Direction
from .encoders import Encoder


class Scorer:
    """Score a PIL image or path. Higher scores indicate higher predicted quality."""

    def __init__(self, model="RN50", *, axis=None, device=None, weights=None, fp16=None):
        self.direction = Direction.load(model, axis)
        self.encoder = Encoder(model, device=device, weights=weights, fp16=fp16)
        if self.encoder.fp16:
            import torch

            self._axes = tuple(torch.as_tensor(a, dtype=torch.float16, device=self.encoder.device)
                               for a in (self.direction.t, self.direction.v))

    def project(self, features, *, initial=False):
        """Project the encoder's pooled tensor or reference NumPy features."""
        if self.encoder.fp16:
            axis = self._axes[0 if initial else 1]
            if features.dtype != axis.dtype:
                raise TypeError("Expected FP16 features for FP16 scoring")
            return features @ axis
        return self.direction.score(features, initial=initial)

    def predict(self, images, *, initial=False, batch_size=8):
        """Return one score per image without moving FP16 features off the GPU."""
        encode = self.encoder.half_features if self.encoder.fp16 else self.encoder.images
        return self.project(encode(images, batch_size), initial=initial)

    def __call__(self, image, *, initial=False):
        if isinstance(image, (str, Path)):
            with Image.open(image) as im:
                return self(im, initial=initial)
        value = float(self.predict([image], initial=initial)[0])
        if not math.isfinite(value):
            raise ValueError("Non-finite quality score")
        return value
