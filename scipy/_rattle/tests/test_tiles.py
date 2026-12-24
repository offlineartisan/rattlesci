"""Sizes on both sides of the blocks that the kernels split long signals and large images into."""
import numpy as np
import pytest

from scipy import _rattle, ndimage, signal
from scipy._rattle.tests._parity import needs_rattle

pytestmark = needs_rattle

# A strip is 16384 // columns rows, rounded down to a multiple of 4, from 4 to 64.
SHAPES = [(63, 40), (64, 40), (65, 40), (129, 256), (130, 257), (33, 1000), (9, 4097), (3, 5000)]
FILTERS = {
    "gaussian": lambda x, **k: ndimage.gaussian_filter(x, 2.0, **k),
    "gaussian one axis": lambda x, **k: ndimage.gaussian_filter(x, (3.0, 0.0), **k),
    "gradient": lambda x, **k: ndimage.gaussian_gradient_magnitude(x, 1.5, **k),
    "gaussian_laplace": lambda x, **k: ndimage.gaussian_laplace(x, 1.5, **k),
    "sobel": lambda x, **k: ndimage.sobel(x, 0, **k),
    "prewitt": lambda x, **k: ndimage.prewitt(x, 1, **k),
    "laplace": lambda x, **k: ndimage.laplace(x, **k),
    "uniform": lambda x, **k: ndimage.uniform_filter(x, (5, 4), **k),
    "uniform long": lambda x, **k: ndimage.uniform_filter(x, (70, 1), **k),
    "maximum": lambda x, **k: ndimage.maximum_filter(x, (5, 4), **k),
    "minimum": lambda x, **k: ndimage.minimum_filter(x, (64, 3), **k),
    "median": lambda x, **k: ndimage.median_filter(x, (3, 5), **k),
}


def both(function):
    with _rattle.mode("off"):
        expected = function()
    with _rattle.mode("all"):
        actual = function()
    np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize("mode", ["reflect", "constant", "nearest", "mirror", "wrap"])
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("name", FILTERS)
def test_images(name, shape, mode):
    x = np.random.default_rng(5).standard_normal(shape)
    both(lambda: FILTERS[name](x, mode=mode, cval=0.7))


@pytest.mark.parametrize("name", FILTERS)
def test_images_in_place(name):
    x = np.random.default_rng(6).standard_normal((130, 257))

    def run():
        y = x.copy()
        FILTERS[name](y, output=y)
        return y
    both(run)


@pytest.mark.parametrize("shape", SHAPES)
def test_distance_transform(shape):
    mask = np.random.default_rng(7).random(shape) < 0.97
    both(lambda: ndimage.distance_transform_edt(mask))


@pytest.mark.parametrize("channels", [1, 3, 8, 9])
@pytest.mark.parametrize("samples", [127, 128, 1023, 1024, 1025, 4097, 8191, 8192, 8193, 20000])
@pytest.mark.parametrize("sections", [1, 2, 5])
def test_sections(channels, samples, sections):
    rng = np.random.default_rng(8)
    sos = signal.butter(2 * sections, 0.2, output="sos")
    x = rng.standard_normal((channels, samples))
    zi = rng.standard_normal((sections, channels, 2))
    both(lambda: signal.sosfilt(sos, x, zi=zi)[0])
    both(lambda: signal.sosfilt(sos, x, zi=zi)[1])
    both(lambda: signal.sosfiltfilt(sos, x))
