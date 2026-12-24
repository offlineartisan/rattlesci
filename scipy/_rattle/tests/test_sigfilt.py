import numpy as np
import pytest

from scipy import _rattle, signal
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


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("n_sections", range(1, 11))
@pytest.mark.parametrize("shape", [(1, 1), (3, 1100), (9, 600)])
def test_sosfilt_section_counts(dtype, n_sections, shape):
    sos = signal.butter(2 * n_sections, 0.3, output="sos").astype(dtype)
    x = np.random.default_rng(4).standard_normal(shape).astype(dtype)
    zi = np.random.default_rng(5).standard_normal((n_sections, shape[0], 2)).astype(dtype)
    check_parity("signal.sosfilt", lambda: signal.sosfilt(sos, x, zi=zi))


@pytest.mark.parametrize("dtype, n_sections, shape, served", [
    ("d", 2, (4, 64), True), ("d", 2, (3, 64), False), ("d", 8, (2, 1024), True),
    ("d", 9, (2, 1024), False), ("f", 5, (8, 64), True), ("f", 3, (7, 1024), True),
    ("f", 5, (7, 1024), False), ("f", 2, (1023,), False),
])
def test_sosfilt_auto_gate(dtype, n_sections, shape, served):
    sos = signal.butter(2 * n_sections, 0.3, output="sos").astype(dtype)
    route = _rattle.routes()["signal.sosfilt"]
    with _rattle.mode("auto"):
        before = route.hits
        signal.sosfilt(sos, np.ones(shape, dtype))
    assert (route.hits > before) == served


def test_sosfilt_complex_falls_through():
    sos = signal.butter(4, 0.2, output="sos")
    x = np.arange(50) * 1j
    check_parity("signal.sosfilt", lambda: signal.sosfilt(sos, x), served=False)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("ba_shape", [(3, 3), (5, 2), (2, 5), (2, 2)])
@pytest.mark.parametrize("shape, axis", [((257,), -1), ((5, 64), -1), ((64, 5), 0),
                                         ((1, 1), -1), ((2, 9, 33), 1)])
def test_lfilter(dtype, ba_shape, shape, axis):
    rng = np.random.default_rng(2)
    nb, na = ba_shape
    b = rng.standard_normal(nb).astype(dtype)
    a = np.concatenate([[dtype(1.5)], 0.1 * rng.standard_normal(na - 1).astype(dtype)])
    x = rng.standard_normal(shape).astype(dtype)
    ax = axis % x.ndim
    zi_shape = list(shape)
    zi_shape[ax] = max(nb, na) - 1
    zi = rng.standard_normal(zi_shape).astype(dtype)
    check_parity("signal.lfilter", lambda: signal.lfilter(b, a, x, axis=axis))
    check_parity("signal.lfilter", lambda: signal.lfilter(b, a, x, axis=axis, zi=zi))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("order", range(1, 13))
def test_lfilter_orders(dtype, order):
    b, a = (c.astype(dtype) for c in signal.butter(order, 0.3))
    rng = np.random.default_rng(6)
    x = rng.standard_normal((3, 300)).astype(dtype)
    zi = rng.standard_normal((3, order)).astype(dtype)
    check_parity("signal.lfilter", lambda: signal.lfilter(b, a, x, zi=zi))


@pytest.mark.parametrize("order", [2, 6])
@pytest.mark.parametrize("n", [2047, 2048, 2049, 5000])
def test_lfilter_strided_tiles(order, n):
    # Strided lines are filtered 2048 samples at a time.
    b, a = signal.butter(order, 0.3)
    rng = np.random.default_rng(7)
    x = rng.standard_normal((n, 2))
    zi = rng.standard_normal((order, 2))
    check_parity("signal.lfilter", lambda: signal.lfilter(b, a, x[:, 1]))
    check_parity("signal.lfilter", lambda: signal.lfilter(b, a, x[::-1, 0]))
    check_parity("signal.lfilter", lambda: signal.lfilter(b, a, x, axis=0, zi=zi))


def test_lfilter_edge_cases():
    rng = np.random.default_rng(3)
    b = np.array([0.2, 0.3, 0.1], dtype=np.float64)
    a = np.array([2.0, -0.5, 0.25], dtype=np.float64)

    # Read-only and non-contiguous inputs
    x = rng.standard_normal((6, 40))
    x_ro = x.copy()
    x_ro.setflags(write=False)
    check_parity("signal.lfilter", lambda: signal.lfilter(b, a, x_ro, axis=-1))
    check_parity("signal.lfilter", lambda: signal.lfilter(b, a, x[:, ::2], axis=-1))
    check_parity("signal.lfilter", lambda: signal.lfilter(b, a, x[::-1, ::-1], axis=0))

    # Broadcast zi along non-filter axis
    zi_bc = np.array([[0.1, -0.2]], dtype=np.float64)
    check_parity("signal.lfilter", lambda: signal.lfilter(b, a, x, axis=-1, zi=zi_bc))

    # Fallthroughs: complex, empty, byte-swapped, FIR len(a)==1, a[0]==0
    xc = x + 1j * x
    check_parity("signal.lfilter", lambda: signal.lfilter(b, a, xc), served=False)
    check_parity("signal.lfilter", lambda: signal.lfilter(b, a, np.empty(0)), served=False)
    x_sw = x.astype(x.dtype.newbyteorder())
    check_parity("signal.lfilter", lambda: signal.lfilter(b, a, x_sw), served=False)
    check_parity("signal.lfilter", lambda: signal.lfilter(b, [1.0], x[0]), served=False)
    with pytest.raises(ValueError, match="a\\[0\\] == 0"):
        signal.lfilter(b, [0.0, 1.0], x[0])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("up, down", [(1, 1), (3, 1), (1, 3), (2, 3), (5, 4)])
@pytest.mark.parametrize("shape, axis", [((129,), -1), ((6, 65), -1), ((33, 5), 0),
                                         ((2, 4, 19), 1)])
def test_upfirdn(dtype, up, down, shape, axis):
    rng = np.random.default_rng(4)
    h = rng.standard_normal(11).astype(dtype)
    x = rng.standard_normal(shape).astype(dtype)
    rtol = 1e-6 if dtype == np.float32 else 0.0
    atol = 1e-6 if dtype == np.float32 else 0.0
    check_parity("signal.upfirdn",
                 lambda: signal.upfirdn(h, x, up=up, down=down, axis=axis),
                 rtol=rtol, atol=atol)


def test_upfirdn_edge_cases():
    rng = np.random.default_rng(5)
    h = rng.standard_normal(7)
    x = rng.standard_normal((5, 32))
    x_ro = x.copy()
    x_ro.setflags(write=False)
    check_parity("signal.upfirdn", lambda: signal.upfirdn(h, x_ro, 2, 3))
    check_parity("signal.upfirdn", lambda: signal.upfirdn(h, x[:, ::2], 2, 3))
    # Non-zero cval / non-constant mode / complex / NaN in h fall through
    check_parity("signal.upfirdn",
                 lambda: signal.upfirdn(h, x, 2, 3, cval=1.0), served=False)
    check_parity("signal.upfirdn",
                 lambda: signal.upfirdn(h, x, 2, 3, mode="symmetric"), served=False)
    check_parity("signal.upfirdn",
                 lambda: signal.upfirdn(h, x + 1j, 2, 3), served=False)
    h_nan = h.copy()
    h_nan[0] = np.nan
    check_parity("signal.upfirdn",
                 lambda: signal.upfirdn(h_nan, x[0], 1, 1), served=False)


@pytest.mark.parametrize("padtype", ["odd", "even", "constant", None])
@pytest.mark.parametrize("shape", [(128,), (5, 128)])
def test_sosfiltfilt(padtype, shape):
    rng = np.random.default_rng(6)
    sos = signal.butter(4, 0.2, output="sos")
    x = rng.standard_normal(shape)
    check_parity("signal.sosfiltfilt",
                 lambda: signal.sosfiltfilt(sos, x, padtype=padtype))
    if padtype is not None:
        check_parity("signal.sosfiltfilt",
                     lambda: signal.sosfiltfilt(sos, x, padtype=padtype, padlen=10))


def test_sosfiltfilt_fallthroughs():
    rng = np.random.default_rng(7)
    sos = signal.butter(4, 0.2, output="sos")
    x = rng.standard_normal((32, 64))
    check_parity("signal.sosfiltfilt",
                 lambda: signal.sosfiltfilt(sos, x, axis=0), served=False)
    check_parity("signal.sosfiltfilt",
                 lambda: signal.sosfiltfilt(sos.astype(np.float32), x.astype(np.float32)),
                 served=False)
    check_parity("signal.sosfiltfilt",
                 lambda: signal.sosfiltfilt(sos, x + 1j), served=False)


def test_sepfir2d_via_spline_filter():
    rng = np.random.default_rng(8)
    img = rng.standard_normal((32, 48))
    check_parity("signal.sepfir2d", lambda: signal.spline_filter(img, lmbda=2.0))
    # Direct shim check (and fallthrough for f32 / complex / non-contiguous)
    from scipy.signal import _rattle_sigfilt
    h = np.array([1.0, 4.0, 1.0]) / 6.0
    h32 = h.astype(np.float32)
    check_parity("signal.sepfir2d", lambda: _rattle_sigfilt.sepfir2d(img, h, h))
    check_parity("signal.sepfir2d",
                 lambda: _rattle_sigfilt.sepfir2d(img.astype(np.float32), h32, h32),
                 served=False)
    check_parity("signal.sepfir2d",
                 lambda: _rattle_sigfilt.sepfir2d(img + 1j, h, h), served=False)
    check_parity("signal.sepfir2d",
                 lambda: _rattle_sigfilt.sepfir2d(img.T, h, h), served=False)


def test_symiirorder1_and_2():
    rng = np.random.default_rng(9)
    x1 = rng.standard_normal(128)
    x2 = rng.standard_normal((5, 128))
    r1 = -2.0 + np.sqrt(3.0)
    c0 = -r1 * 6.0
    check_parity("signal.symiirorder1", lambda: signal.symiirorder1(x1, c0, r1))
    check_parity("signal.symiirorder1", lambda: signal.symiirorder1(x2, c0, r1, 1e-8))
    check_parity("signal.symiirorder1",
                 lambda: signal.symiirorder1(x1.astype(np.float32), c0, r1), served=False)
    check_parity("signal.symiirorder1",
                 lambda: signal.symiirorder1(x1 + 1j, c0, r1), served=False)
    # Non-convergent short signal falls through and raises SciPy's ValueError
    with pytest.raises(ValueError, match="did not converge"):
        signal.symiirorder1(x1[:3], c0, 0.9)

    check_parity("signal.symiirorder2", lambda: signal.symiirorder2(x1, 0.5, 0.8),
                 rtol=1e-14, atol=1e-14)
    check_parity("signal.symiirorder2", lambda: signal.symiirorder2(x2, 0.4, 0.5, 1e-8),
                 rtol=1e-14, atol=1e-14)
    check_parity("signal.symiirorder2", lambda: signal.symiirorder2(x1, 0.3, 0.0),
                 rtol=1e-14, atol=1e-14)
    check_parity("signal.symiirorder2", lambda: signal.symiirorder2(x1, 0.3, np.pi),
                 rtol=1e-14, atol=1e-14)
    check_parity("signal.symiirorder2",
                 lambda: signal.symiirorder2(x1.astype(np.float32), 0.5, 0.8),
                 served=False)
    check_parity("signal.symiirorder2",
                 lambda: signal.symiirorder2(x1, -0.3, 0.8), served=False)


def test_spline1d_and_eval():
    rng = np.random.default_rng(10)
    x = rng.standard_normal(64)
    check_parity("signal.cspline1d", lambda: signal.cspline1d(x),
                 rtol=1e-13, atol=1e-13)
    check_parity("signal.cspline1d", lambda: signal.cspline1d(x, lamb=2.0),
                 rtol=1e-12, atol=1e-12)
    check_parity("signal.cspline1d", lambda: signal.cspline1d(x[:1]), served=False)
    check_parity("signal.cspline1d",
                 lambda: signal.cspline1d(x.astype(np.float32)), served=False)

    check_parity("signal.qspline1d", lambda: signal.qspline1d(x),
                 rtol=1e-13, atol=1e-13)
    check_parity("signal.qspline1d", lambda: signal.qspline1d(x[:1]), served=False)
    check_parity("signal.qspline1d",
                 lambda: signal.qspline1d(x.astype(np.float32)), served=False)

    cc = signal.cspline1d(x)
    qc = signal.qspline1d(x)
    newx = np.linspace(-10.0, 75.0, 200)
    check_parity("signal.cspline1d_eval",
                 lambda: signal.cspline1d_eval(cc, newx, dx=1.5, x0=-2.0),
                 rtol=1e-13, atol=1e-13)
    check_parity("signal.qspline1d_eval",
                 lambda: signal.qspline1d_eval(qc, newx, dx=1.5, x0=-2.0),
                 rtol=1e-13, atol=1e-13)
    with np.errstate(invalid="ignore"):
        check_parity("signal.cspline1d_eval",
                     lambda: signal.cspline1d_eval(cc, np.array([0.0, np.nan])),
                     served=False)
        check_parity("signal.qspline1d_eval",
                     lambda: signal.qspline1d_eval(qc, np.array([0.0, np.nan])),
                     served=False)
    check_parity("signal.cspline1d_eval",
                 lambda: signal.cspline1d_eval(cc, newx.astype(np.float32)),
                 served=False)
    check_parity("signal.qspline1d_eval",
                 lambda: signal.qspline1d_eval(qc, newx.astype(np.float32)),
                 served=False)


def test_spline2d_and_gauss_spline():
    rng = np.random.default_rng(11)
    img = rng.standard_normal((32, 48))
    check_parity("signal.cspline2d", lambda: signal.cspline2d(img),
                 rtol=1e-13, atol=1e-13)
    check_parity("signal.cspline2d", lambda: signal.cspline2d(img, lamb=2.0),
                 rtol=1e-12, atol=1e-12)
    check_parity("signal.cspline2d",
                 lambda: signal.cspline2d(img.astype(np.float32)), served=False)
    check_parity("signal.cspline2d",
                 lambda: signal.cspline2d(img.T), served=False)

    check_parity("signal.qspline2d", lambda: signal.qspline2d(img),
                 rtol=1e-13, atol=1e-13)
    check_parity("signal.qspline2d",
                 lambda: signal.qspline2d(img.astype(np.float32)), served=False)

    knots = np.linspace(-4.0, 4.0, 257)
    check_parity("signal.gauss_spline", lambda: signal.gauss_spline(knots, 3),
                 rtol=1e-14, atol=1e-14)
    check_parity("signal.gauss_spline",
                 lambda: signal.gauss_spline(knots.astype(np.float32), 3),
                 served=False)
    check_parity("signal.gauss_spline",
                 lambda: signal.gauss_spline(np.array(1.0), 3), served=False)
