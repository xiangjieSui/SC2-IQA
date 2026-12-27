"""Self-Calibration by Comparison (SC²)."""

from .core import Direction, calibrate, iqa_pairs, text_direction
from .scorer import Scorer

__all__ = ["Direction", "Scorer", "calibrate", "iqa_pairs", "text_direction"]
