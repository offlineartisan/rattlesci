"""NaN and infinity must land where SciPy's own kernels put them, and raise where those raise."""
import numpy as np
import pytest

from scipy import _rattle, ndimage, signal
from scipy._rattle.tests._parity import needs_rattle

pytestmark = needs_rattle

B, A = signal.butter(3, 0.2)
SOS = signal.butter(4, 0.2, output="sos")
FIR = signal.firwin(101, 0.3)
ANTISYMMETRIC = [-1.0, -0.5, 0.0, 0.5, 1.0]
POINTS = np.random.default_rng(3).uniform(0, 19, (2, 60))

LINES = {
    "lfilter": lambda x: signal.lfilter(B, A, x),
    "lfilter axis 0": lambda x: signal.lfilter(B, A, x.T, axis=0),
    "filtfilt": lambda x: signal.filtfilt(B, A, x),
    "sosfilt": lambda x: signal.sosfilt(SOS, x),
    "sosfiltfilt": lambda x: signal.sosfiltfilt(SOS, x),
    "savgol": lambda x: signal.savgol_filter(x, 7, 2),
    "savgol deriv": lambda x: signal.savgol_filter(x, 7, 3, deriv=1),
    "convolve": lambda x: signal.convolve(x[0], FIR, method="direct"),
    "correlate": lambda x: signal.correlate(x[0, :33], FIR, method="direct"),
    "correlate kernel": lambda x: signal.correlate(FIR, x[0], method="direct"),
    "fftconvolve": lambda x: signal.fftconvolve(x[0], FIR),
    "oaconvolve": lambda x: signal.oaconvolve(x[0], FIR),
    "resample_poly": lambda x: signal.resample_poly(x, 3, 2, axis=1),
    "detrend": lambda x: signal.detrend(x),
    "hilbert": lambda x: signal.hilbert(x),
    "welch": lambda x: signal.welch(x, nperseg=32)[1],
}
IMAGES = {
    "gaussian": lambda x, m: ndimage.gaussian_filter(x, 1.5, mode=m),
    "gaussian order 1": lambda x, m: ndimage.gaussian_filter(x, 1.5, order=1, mode=m),
    "gaussian1d order 3": lambda x, m: ndimage.gaussian_filter1d(x, 1.5, order=3, mode=m),
    "gradient": lambda x, m: ndimage.gaussian_gradient_magnitude(x, 1.5, mode=m),
    "gaussian_laplace": lambda x, m: ndimage.gaussian_laplace(x, 1.5, mode=m),
    "sobel 0": lambda x, m: ndimage.sobel(x, 0, mode=m),
    "sobel 1": lambda x, m: ndimage.sobel(x, 1, mode=m),
    "prewitt": lambda x, m: ndimage.prewitt(x, 1, mode=m),
    "laplace": lambda x, m: ndimage.laplace(x, mode=m),
    "correlate1d": lambda x, m: ndimage.correlate1d(x, ANTISYMMETRIC, axis=1, mode=m),
    "uniform": lambda x, m: ndimage.uniform_filter(x, (3, 6), mode=m),
    "maximum": lambda x, m: ndimage.maximum_filter(x, (4, 3), mode=m),
    "minimum": lambda x, m: ndimage.minimum_filter(x, (4, 3), mode=m),
    "median": lambda x, m: ndimage.median_filter(x, 3, mode=m),
    "affine": lambda x, m: ndimage.affine_transform(x, [[0.9, 0.1], [-0.1, 0.9]],
                                                    order=1, mode=m),
    "shift": lambda x, m: ndimage.shift(x, (1.3, -2.2), order=1, mode=m),
    "rotate": lambda x, m: ndimage.rotate(x, 20, order=1, mode=m),
    "zoom": lambda x, m: ndimage.zoom(x, 1.7, order=1, mode=m),
    "map_coordinates": lambda x, m: ndimage.map_coordinates(x, POINTS, order=1, mode=m),
}


def outcome(function, *args):
    try:
        return np.asarray(function(*args))
    except ValueError as error:
        return type(error)


def check(function, *args):
    with np.errstate(all="ignore"):
        with _rattle.mode("off"):
            expected = outcome(function, *args)
        for mode in ("auto", "all"):
            with _rattle.mode(mode):
                actual = outcome(function, *args)
            if isinstance(expected, type) or isinstance(actual, type):
                assert actual is expected
            else:
                np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-9)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("name", LINES)
def test_signal(name, value):
    rng = np.random.default_rng(1)
    for channel, sample in [(0, 0), (0, 20), (1, 150), (2, 299)]:
        x = rng.standard_normal((4, 300))
        x[channel, sample] = value
        check(LINES[name], x)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("mode", ["reflect", "constant", "nearest", "mirror", "wrap"])
@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("name", IMAGES)
def test_ndimage(name, value, mode):
    rng = np.random.default_rng(2)
    for shape in [(20, 30), (140, 20), (50, 1), (1, 50)]:
        if name == "map_coordinates" and min(shape) < 20:
            continue
        for _ in range(3):
            x = rng.standard_normal(shape)
            x.flat[rng.integers(x.size)] = value
            check(IMAGES[name], x, mode)
