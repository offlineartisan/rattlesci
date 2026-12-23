import numpy as np
import pytest

from scipy import ndimage
from scipy._rattle.tests._parity import check_parity, needs_rattle

pytestmark = needs_rattle

MODES = ["reflect", "constant", "nearest", "mirror", "wrap"]


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("origin", [-1, 0, 1])
@pytest.mark.parametrize("shape, axis", [((64,), -1), ((8, 32), -1), ((12, 7), 0),
                                         ((2, 5, 9), 1)])
def test_correlate1d_and_convolve1d(mode, origin, shape, axis):
    rng = np.random.default_rng(101)
    x = rng.standard_normal(shape)
    w = rng.standard_normal(5)
    check_parity("ndimage.correlate1d",
                 lambda: ndimage.correlate1d(x, w, axis=axis, mode=mode,
                                             cval=1.5, origin=origin),
                 rtol=1e-13, atol=1e-13)
    check_parity("ndimage.correlate1d",
                 lambda: ndimage.convolve1d(x, w, axis=axis, mode=mode,
                                            cval=-0.5, origin=origin),
                 rtol=1e-13, atol=1e-13)


def test_correlate1d_edge_and_fallthroughs():
    rng = np.random.default_rng(102)
    x = rng.standard_normal((6, 30))
    w = np.array([0.25, 0.5, 0.25])

    # In-place aliasing, read-only input, non-contiguous strided views
    def inplace():
        a = x.copy()
        ndimage.correlate1d(a, w, axis=1, output=a)
        return a
    check_parity("ndimage.correlate1d", inplace, rtol=1e-14, atol=1e-14)

    x_ro = x.copy()
    x_ro.setflags(write=False)
    check_parity("ndimage.correlate1d", lambda: ndimage.correlate1d(x_ro, w))
    check_parity("ndimage.correlate1d", lambda: ndimage.correlate1d(x[:, ::2], w))
    check_parity("ndimage.correlate1d", lambda: ndimage.correlate1d(x[::-1, ::-1], w, axis=0))

    # Antisymmetric kernel
    check_parity("ndimage.correlate1d",
                 lambda: ndimage.correlate1d(x, [-1.0, 0.0, 1.0], axis=1))
    # Even kernel
    check_parity("ndimage.correlate1d",
                 lambda: ndimage.correlate1d(x, [1.0, 2.0, 3.0, 4.0], axis=1, origin=-1))

    # Fallthroughs: grid-* modes, non-f64, empty, 0-d, byte-swapped
    for gmode in ["grid-mirror", "grid-wrap", "grid-constant"]:
        check_parity("ndimage.correlate1d",
                     lambda m=gmode: ndimage.correlate1d(x, w, mode=m), served=False)
    check_parity("ndimage.correlate1d",
                 lambda: ndimage.correlate1d(x.astype(np.float32), w), served=False)
    check_parity("ndimage.correlate1d",
                 lambda: ndimage.correlate1d(np.empty((0, 4)), w), served=False)
    check_parity("ndimage.correlate1d",
                 lambda: ndimage.correlate1d(x.astype(x.dtype.newbyteorder()), w),
                 served=False)
    check_parity("ndimage.correlate1d",
                 lambda: ndimage.correlate1d(x, w, mode="constant", cval=np.nan),
                 served=False)
    check_parity("ndimage.correlate1d",
                 lambda: ndimage.correlate1d(x, [1.0, np.nan, 1.0]), served=False)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("kshape, origin", [((3, 3), (0, 0)), ((3, 4), (-1, 0)),
                                            ((5, 3), (1, -1))])
def test_correlate_convolve_2d(mode, kshape, origin):
    rng = np.random.default_rng(103)
    img = rng.standard_normal((16, 20))
    w = rng.standard_normal(kshape)
    check_parity("ndimage.correlate",
                 lambda: ndimage.correlate(img, w, mode=mode, cval=0.7, origin=origin),
                 rtol=1e-13, atol=1e-13)
    check_parity("ndimage.correlate",
                 lambda: ndimage.convolve(img, w, mode=mode, cval=0.7, origin=origin),
                 rtol=1e-13, atol=1e-13)


def test_correlate_2d_fallthroughs():
    rng = np.random.default_rng(104)
    img = rng.standard_normal((12, 14))
    w = rng.standard_normal((3, 3))

    def inplace():
        a = img.copy()
        ndimage.correlate(a, w, output=a)
        return a
    check_parity("ndimage.correlate", inplace, rtol=1e-13, atol=1e-13)

    check_parity("ndimage.correlate",
                 lambda: ndimage.correlate(img.T, w), served=False)
    check_parity("ndimage.correlate",
                 lambda: ndimage.correlate(img.astype(np.float32), w), served=False)
    check_parity("ndimage.correlate",
                 lambda: ndimage.correlate(img, w, mode="grid-constant"), served=False)
    check_parity("ndimage.correlate",
                 lambda: ndimage.correlate(np.empty((0, 4)), w), served=False)
    check_parity("ndimage.correlate",
                 lambda: ndimage.correlate(np.array(3.0), np.array(2.0)), served=False)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("order", [0, 1, 2])
def test_gaussian_filter1d(mode, order):
    rng = np.random.default_rng(105)
    x = rng.standard_normal((6, 48))
    check_parity("ndimage.gaussian_filter1d",
                 lambda: ndimage.gaussian_filter1d(x, sigma=1.8, order=order,
                                                   mode=mode, cval=0.3),
                 rtol=1e-13, atol=1e-13)


def test_gaussian_filter1d_fallthroughs():
    x = np.random.default_rng(106).standard_normal(40)
    check_parity("ndimage.gaussian_filter1d",
                 lambda: ndimage.gaussian_filter1d(x, 1.5, radius=3),
                 rtol=1e-13, atol=1e-13)
    check_parity("ndimage.gaussian_filter1d",
                 lambda: ndimage.gaussian_filter1d(x.astype(np.float32), 1.5), served=False)
    check_parity("ndimage.gaussian_filter1d",
                 lambda: ndimage.gaussian_filter1d(x, 1.5, mode="grid-wrap"), served=False)
    check_parity("ndimage.gaussian_filter1d",
                 lambda: ndimage.gaussian_filter1d(np.empty(0), 1.5), served=False)


@pytest.mark.parametrize("mode", MODES)
def test_gaussian_filter_2d_3d(mode):
    rng = np.random.default_rng(107)
    img = rng.standard_normal((20, 24))
    vol = rng.standard_normal((8, 10, 12))
    check_parity("ndimage.gaussian_filter2d",
                 lambda: ndimage.gaussian_filter(img, sigma=(1.2, 1.7), mode=mode, cval=0.5),
                 rtol=1e-13, atol=1e-13)
    check_parity("ndimage.gaussian_filter2d",
                 lambda: ndimage.gaussian_filter(img, sigma=(0.0, 1.5), mode=mode, cval=0.5),
                 rtol=1e-13, atol=1e-13)
    check_parity("ndimage.gaussian_filter3d",
                 lambda: ndimage.gaussian_filter(vol, sigma=(0.8, 1.2, 1.0),
                                                 mode=mode, cval=-0.2),
                 rtol=1e-13, atol=1e-13)

    # Aliasing in-place
    def inplace2d():
        a = img.copy()
        ndimage.gaussian_filter(a, sigma=1.3, output=a, mode=mode)
        return a
    check_parity("ndimage.gaussian_filter2d", inplace2d, rtol=1e-13, atol=1e-13)


def test_gaussian_filter_nd_fallthroughs():
    img = np.random.default_rng(108).standard_normal((12, 16))
    check_parity("ndimage.gaussian_filter2d",
                 lambda: ndimage.gaussian_filter(img, 1.2, order=(1, 0)), served=False)
    check_parity("ndimage.gaussian_filter2d",
                 lambda: ndimage.gaussian_filter(img, 1.2, radius=3), served=False)
    check_parity("ndimage.gaussian_filter2d",
                 lambda: ndimage.gaussian_filter(img, 1.2, mode=("reflect", "nearest")),
                 served=False)
    check_parity("ndimage.gaussian_filter2d",
                 lambda: ndimage.gaussian_filter(img, 1.2, mode="grid-mirror"), served=False)
    check_parity("ndimage.gaussian_filter2d",
                 lambda: ndimage.gaussian_filter(img.T, 1.2), served=False)
    check_parity("ndimage.gaussian_filter2d",
                 lambda: ndimage.gaussian_filter(img.astype(np.float32), 1.2), served=False)
    check_parity("ndimage.gaussian_filter2d",
                 lambda: ndimage.gaussian_filter(np.empty((0, 4)), 1.2), served=False)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("size", [1, 3, 4, 5])
def test_uniform_filters(mode, size):
    rng = np.random.default_rng(109)
    x = rng.standard_normal((5, 32))
    img = rng.standard_normal((18, 22))
    vol = rng.standard_normal((7, 9, 11))
    check_parity("ndimage.uniform_filter1d",
                 lambda: ndimage.uniform_filter1d(x, size, axis=-1, mode=mode, cval=0.4),
                 rtol=1e-13, atol=1e-13)
    if size > 1:
        check_parity("ndimage.uniform_filter2d",
                     lambda: ndimage.uniform_filter(img, size=(size, 3), mode=mode, cval=0.4),
                     rtol=1e-13, atol=1e-13)
        check_parity("ndimage.uniform_filter3d",
                     lambda: ndimage.uniform_filter(vol, size=size, mode=mode, cval=0.4),
                     rtol=1e-13, atol=1e-13)


def test_uniform_filter_edge_cases():
    img = np.random.default_rng(110).standard_normal((12, 16))
    check_parity("ndimage.uniform_filter1d",
                 lambda: ndimage.uniform_filter1d(img, 3, origin=1),
                 rtol=1e-13, atol=1e-13)
    check_parity("ndimage.uniform_filter2d",
                 lambda: ndimage.uniform_filter(img, 3, origin=1), served=False)
    check_parity("ndimage.uniform_filter2d",
                 lambda: ndimage.uniform_filter(img, 3, mode="grid-constant"), served=False)
    check_parity("ndimage.uniform_filter2d",
                 lambda: ndimage.uniform_filter(img.astype(np.float32), 3), served=False)


@pytest.mark.parametrize("mode", MODES)
def test_sobel_prewitt_laplace(mode):
    img = np.random.default_rng(111).standard_normal((20, 24))
    cval = 0.0 if mode == "constant" else 0.3
    for axis in (0, 1):
        check_parity("ndimage.sobel2d",
                     lambda a=axis: ndimage.sobel(img, axis=a, mode=mode, cval=cval),
                     rtol=1e-13, atol=1e-13)
        check_parity("ndimage.prewitt2d",
                     lambda a=axis: ndimage.prewitt(img, axis=a, mode=mode, cval=cval),
                     rtol=1e-13, atol=1e-13)
    check_parity("ndimage.laplace2d",
                 lambda: ndimage.laplace(img, mode=mode, cval=0.3),
                 rtol=1e-13, atol=1e-13)
    # Fallthroughs
    check_parity("ndimage.sobel2d",
                 lambda: ndimage.sobel(img, mode="constant", cval=0.3), served=False)
    check_parity("ndimage.prewitt2d",
                 lambda: ndimage.prewitt(img, mode="constant", cval=0.3), served=False)
    check_parity("ndimage.sobel2d",
                 lambda: ndimage.sobel(img, mode="grid-mirror"), served=False)
    check_parity("ndimage.prewitt2d",
                 lambda: ndimage.prewitt(img.T), served=False)
    check_parity("ndimage.laplace2d",
                 lambda: ndimage.laplace(img, axes=(0,)), served=False)


@pytest.mark.parametrize("mode", MODES)
def test_gaussian_laplace_and_grad_mag(mode):
    rng = np.random.default_rng(112)
    x1 = rng.standard_normal(40)
    x2 = rng.standard_normal((16, 20))
    x3 = rng.standard_normal((6, 8, 10))
    for x, sig in [(x1, 1.4), (x2, (1.1, 1.5)), (x3, (0.9, 1.1, 1.2))]:
        check_parity("ndimage.gaussian_laplace",
                     lambda a=x, s=sig: ndimage.gaussian_laplace(a, s, mode=mode, cval=0.2),
                     rtol=1e-12, atol=1e-12)
        check_parity("ndimage.gaussian_gradient_magnitude",
                     lambda a=x, s=sig: ndimage.gaussian_gradient_magnitude(
                         a, s, mode=mode, cval=0.2),
                     rtol=1e-12, atol=1e-12)
    check_parity("ndimage.gaussian_laplace",
                 lambda: ndimage.gaussian_laplace(x2, 1.2, mode="grid-constant"), served=False)
    check_parity("ndimage.gaussian_gradient_magnitude",
                 lambda: ndimage.gaussian_gradient_magnitude(x2, 1.2, radius=2), served=False)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("size", [1, 3, 4, 7])
def test_minmax_filters(mode, size):
    rng = np.random.default_rng(113)
    x = rng.standard_normal((6, 30))
    img = rng.standard_normal((16, 20))
    check_parity("ndimage.minimum_filter1d",
                 lambda: ndimage.minimum_filter1d(x, size, mode=mode, cval=0.1))
    check_parity("ndimage.maximum_filter1d",
                 lambda: ndimage.maximum_filter1d(x, size, mode=mode, cval=0.1))
    if size > 1:
        check_parity("ndimage.minimum_filter2d",
                     lambda: ndimage.minimum_filter(img, size=(size, 3), mode=mode, cval=0.1))
        check_parity("ndimage.maximum_filter2d",
                     lambda: ndimage.maximum_filter(img, size=(size, 3), mode=mode, cval=0.1))


def test_minmax_fallthroughs():
    rng = np.random.default_rng(114)
    x = rng.standard_normal((8, 12))
    x_nan = x.copy()
    x_nan[2, 3] = np.nan
    check_parity("ndimage.minimum_filter1d",
                 lambda: ndimage.minimum_filter1d(x, 3, origin=1), served=False)
    check_parity("ndimage.maximum_filter1d",
                 lambda: ndimage.maximum_filter1d(x_nan, 3), served=False)
    check_parity("ndimage.minimum_filter2d",
                 lambda: ndimage.minimum_filter(x_nan, 3), served=False)
    check_parity("ndimage.maximum_filter2d",
                 lambda: ndimage.maximum_filter(x, 3, origin=1), served=False)
    check_parity("ndimage.minimum_filter2d",
                 lambda: ndimage.minimum_filter(x, footprint=np.array([[0, 1, 0],
                                                                       [1, 1, 1],
                                                                       [0, 1, 0]])),
                 served=False)
    check_parity("ndimage.maximum_filter2d",
                 lambda: ndimage.maximum_filter(x, 3, mode="grid-wrap"), served=False)


@pytest.mark.parametrize("mode", MODES)
def test_median_percentile_rank(mode):
    rng = np.random.default_rng(115)
    x1 = rng.standard_normal(35)
    x2 = rng.standard_normal((14, 18))
    check_parity("ndimage.median_filter",
                 lambda: ndimage.median_filter(x1, size=5, mode=mode, cval=0.2))
    check_parity("ndimage.median_filter",
                 lambda: ndimage.median_filter(x2, size=(3, 5), mode=mode, cval=0.2))
    check_parity("ndimage.percentile_filter",
                 lambda: ndimage.percentile_filter(x1, 30, size=5, mode=mode, cval=0.2))
    check_parity("ndimage.percentile_filter",
                 lambda: ndimage.percentile_filter(x1, -40, size=5, mode=mode, cval=0.2))
    check_parity("ndimage.rank_filter",
                 lambda: ndimage.rank_filter(x1, 1, size=5, mode=mode, cval=0.2))
    check_parity("ndimage.rank_filter",
                 lambda: ndimage.rank_filter(x2, 3, size=(3, 3), mode=mode, cval=0.2))
    check_parity("ndimage.rank_filter",
                 lambda: ndimage.rank_filter(x2, -2, size=(3, 3), mode=mode, cval=0.2))


def test_rank_fallthroughs():
    rng = np.random.default_rng(116)
    x1 = rng.standard_normal(24)
    x2 = rng.standard_normal((10, 12))
    x2_nan = x2.copy()
    x2_nan[1, 1] = np.nan
    check_parity("ndimage.median_filter",
                 lambda: ndimage.median_filter(x2, size=3, origin=1), served=False)
    check_parity("ndimage.median_filter",
                 lambda: ndimage.median_filter(x2_nan, size=3), served=False)
    check_parity("ndimage.median_filter",
                 lambda: ndimage.median_filter(x2, size=3, mode="grid-constant"), served=False)
    check_parity("ndimage.percentile_filter",
                 lambda: ndimage.percentile_filter(x2, 50, size=3), served=False)
    check_parity("ndimage.rank_filter",
                 lambda: ndimage.rank_filter(x2, 2,
                                             footprint=np.array([[0, 1, 0],
                                                                 [1, 1, 1],
                                                                 [0, 1, 0]])),
                 served=False)
    check_parity("ndimage.rank_filter",
                 lambda: ndimage.rank_filter(x1, 2, size=5, mode="grid-wrap"), served=False)


def test_fourier_filters():
    rng = np.random.default_rng(117)
    z1 = rng.standard_normal(33) + 1j * rng.standard_normal(33)
    z2 = rng.standard_normal((17, 24)) + 1j * rng.standard_normal((17, 24))

    check_parity("ndimage.fourier_shift",
                 lambda: ndimage.fourier_shift(z1, 2.3), rtol=1e-13, atol=1e-13)
    check_parity("ndimage.fourier_shift",
                 lambda: ndimage.fourier_shift(z2, (1.5, -2.7)), rtol=1e-13, atol=1e-13)
    check_parity("ndimage.fourier_shift",
                 lambda: ndimage.fourier_shift(z2, 1.5, n=46, axis=1), served=False)

    check_parity("ndimage.fourier_gaussian",
                 lambda: ndimage.fourier_gaussian(z1, 2.5), rtol=1e-14, atol=1e-14)
    check_parity("ndimage.fourier_gaussian",
                 lambda: ndimage.fourier_gaussian(z1, 2.5, n=64), rtol=1e-14, atol=1e-14)
    check_parity("ndimage.fourier_gaussian",
                 lambda: ndimage.fourier_gaussian(z2, (1.5, 2.5)), rtol=1e-14, atol=1e-14)
    check_parity("ndimage.fourier_gaussian",
                 lambda: ndimage.fourier_gaussian(z2, (1.5, 2.5), n=46, axis=1),
                 rtol=1e-14, atol=1e-14)
    check_parity("ndimage.fourier_gaussian",
                 lambda: ndimage.fourier_gaussian(z2, (1.5, 2.5), n=32, axis=0),
                 served=False)

    check_parity("ndimage.fourier_uniform",
                 lambda: ndimage.fourier_uniform(z1, 3.0), rtol=1e-14, atol=1e-14)
    check_parity("ndimage.fourier_uniform",
                 lambda: ndimage.fourier_uniform(z1, 3.0, n=64), rtol=1e-14, atol=1e-14)
    check_parity("ndimage.fourier_uniform",
                 lambda: ndimage.fourier_uniform(z2, (2.0, 4.0)), rtol=1e-14, atol=1e-14)
    check_parity("ndimage.fourier_uniform",
                 lambda: ndimage.fourier_uniform(z2, (2.0, 4.0), n=46, axis=1),
                 rtol=1e-14, atol=1e-14)

    check_parity("ndimage.fourier_ellipsoid",
                 lambda: ndimage.fourier_ellipsoid(z2, (3.0, 5.0)), rtol=1e-13, atol=1e-13)
    check_parity("ndimage.fourier_ellipsoid",
                 lambda: ndimage.fourier_ellipsoid(z2, (3.0, 5.0), n=46, axis=1),
                 rtol=1e-13, atol=1e-13)
    check_parity("ndimage.fourier_ellipsoid",
                 lambda: ndimage.fourier_ellipsoid(z2[:1, :], 3.0), served=False)
    check_parity("ndimage.fourier_ellipsoid",
                 lambda: ndimage.fourier_ellipsoid(z1, 3.0), served=False)

    # In-place aliasing for fourier_shift
    def inplace_shift():
        a = z2.copy()
        ndimage.fourier_shift(a, (1.2, -0.8), output=a)
        return a
    check_parity("ndimage.fourier_shift", inplace_shift, rtol=1e-13, atol=1e-13)

    # Fallthroughs: real input, complex64, non-contiguous, empty
    check_parity("ndimage.fourier_gaussian",
                 lambda: ndimage.fourier_gaussian(z2.real, 2.0), served=False)
    check_parity("ndimage.fourier_shift",
                 lambda: ndimage.fourier_shift(z2.astype(np.complex64), 1.0), served=False)
    check_parity("ndimage.fourier_uniform",
                 lambda: ndimage.fourier_uniform(z2.T, 2.0), served=False)
    check_parity("ndimage.fourier_ellipsoid",
                 lambda: ndimage.fourier_ellipsoid(np.empty((0, 4), dtype=np.complex128), 2.0),
                 served=False)
