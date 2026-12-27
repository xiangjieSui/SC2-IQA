"""A two-dimensional illustration, not a benchmark. No weights required."""
import numpy as np

from sc2iqa import calibrate

# A text model sees the first coordinate only. Within each scene, the second
# coordinate consistently increases from the lower to the higher text score.
source = np.array([[0., 0.], [.2, .7], [.1, -.3], [.4, .3]])
axis = calibrate(source, ["a", "a", "b", "b"], text=[1., 0.])

# Images A and B did not participate in calibration.
test = np.array([[.2, .6], [.3, 0.]])
before, after = axis.score(test, initial=True), axis.score(test)
print("Initial scores (A, B):", before.round(3))
print("SC² scores     (A, B):", after.round(3))
assert before[0] < before[1] and after[0] > after[1]
