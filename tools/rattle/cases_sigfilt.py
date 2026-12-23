import numpy as np

from scipy import signal

rng = np.random.default_rng(0)
sos = signal.butter(8, 0.2, output="sos")
x1 = rng.standard_normal(65536)
x8 = rng.standard_normal((8, 65536))
tiny = rng.standard_normal(64)

CASES = [
    ("signal.sosfilt", "8th order, 64", lambda: signal.sosfilt(sos, tiny)),
    ("signal.sosfilt", "8th order, 65536", lambda: signal.sosfilt(sos, x1)),
    ("signal.sosfilt", "8th order, 8 x 65536", lambda: signal.sosfilt(sos, x8)),
]
