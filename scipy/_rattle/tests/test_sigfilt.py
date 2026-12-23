import numpy as np
import pytest

from scipy import signal
from scipy._rattle.tests._parity import check_parity, needs_rattle

pytestmark = needs_rattle


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("order", [1, 4, 9])
@pytest.mark.parametrize("shape, axis", [((257,), -1), ((5, 64), -1), ((64, 5), 0),
                                         ((1, 1), -1), ((2, 9, 33), 1)])
def test_sosfilt(dtype, order, shape, axis):
    sos = signal.butter(order, 0.2, output="sos").astype(dtype)
    x = np.random.default_rng(1).standard_normal(shape).astype(dtype)
    zi = np.full([sos.shape[0]] + [2 if i == axis % x.ndim else n
                                   for i, n in enumerate(shape)], 0.25, dtype)
    check_parity("signal.sosfilt", lambda: signal.sosfilt(sos, x, axis=axis))
    check_parity("signal.sosfilt", lambda: signal.sosfilt(sos, x, axis=axis, zi=zi))


def test_sosfilt_complex_falls_through():
    sos = signal.butter(4, 0.2, output="sos")
    x = np.arange(50) * 1j
    check_parity("signal.sosfilt", lambda: signal.sosfilt(sos, x), served=False)
