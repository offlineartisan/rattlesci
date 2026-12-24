import numpy as np
import pytest

from scipy.interpolate import (
    LSQBivariateSpline,
    NdBSpline,
    RBFInterpolator,
    Rbf,
    RectBivariateSpline,
    RectSphereBivariateSpline,
    RegularGridInterpolator,
    SmoothBivariateSpline,
    interpn,
    make_interp_spline,
)
from scipy.interpolate._ndbspline import make_ndbspl
from scipy._rattle.tests._parity import check_parity, needs_rattle

pytestmark = needs_rattle


# ---------------------------------------------------------------------------
# RegularGridInterpolator (linear & nearest)
# ---------------------------------------------------------------------------

def test_rgi_linear_1d_2d_3d_4d():
    rng = np.random.default_rng(1)

    # 1-D
    x1 = np.linspace(0.0, 3.0, 12)
    v1 = np.sin(x1)
    rgi1 = RegularGridInterpolator((x1,), v1, bounds_error=False, fill_value=None)
    q1 = np.concatenate([np.linspace(-0.5, 3.5, 200), np.array([x1[0], x1[-1], np.nan])])
    check_parity("interpolate.rgi_linear", lambda: rgi1(q1), rtol=1e-13, atol=1e-13)

    # 2-D (including read-only, non-finite values, fill_value, extrapolation)
    x = np.linspace(-1.0, 2.0, 15)
    y = np.linspace(0.0, 4.0, 18)
    X, Y = np.meshgrid(x, y, indexing="ij")
    v2 = np.sin(X) * np.cos(Y)
    v2_ro = v2.copy()
    v2_ro.setflags(write=False)
    rgi2 = RegularGridInterpolator((x, y), v2_ro, bounds_error=False, fill_value=-99.0)
    rgi2_ext = RegularGridInterpolator((x, y), v2, bounds_error=False, fill_value=None)
    q2 = np.column_stack([rng.uniform(-1.5, 2.5, 300), rng.uniform(-0.5, 4.5, 300)])
    q2[0] = [np.nan, 1.0]
    q2[1] = [x[0], y[-1]]
    q2_ro = q2.copy()
    q2_ro.setflags(write=False)
    check_parity("interpolate.rgi_linear", lambda: rgi2(q2_ro), rtol=1e-13, atol=1e-13)
    check_parity("interpolate.rgi_linear", lambda: rgi2_ext(q2), rtol=1e-13, atol=1e-13)

    # 2-D singleton axes
    rgi2_s0 = RegularGridInterpolator((np.array([1.0]), y), v2[:1, :].copy(),
                                      bounds_error=False, fill_value=None)
    rgi2_s1 = RegularGridInterpolator((x, np.array([2.0])), v2[:, :1].copy(),
                                      bounds_error=False, fill_value=None)
    rgi2_s01 = RegularGridInterpolator((np.array([1.0]), np.array([2.0])), np.array([[5.0]]),
                                       bounds_error=False, fill_value=None)
    for obj in (rgi2_s0, rgi2_s1, rgi2_s01):
        check_parity("interpolate.rgi_linear", lambda o=obj: o(q2[:50]), rtol=1e-13, atol=1e-13)

    # 3-D (tiled trilinear_interp_f64 fast path + non-finite corner fallback)
    z = np.linspace(-2.0, 2.0, 10)
    Xg, Yg, Zg = np.meshgrid(x[:8], y[:9], z, indexing="ij")
    v3 = np.sin(Xg) + 0.5 * Yg**2 - Zg
    rgi3 = RegularGridInterpolator((x[:8], y[:9], z), v3, bounds_error=False, fill_value=None)
    q3 = np.column_stack([
        rng.uniform(-1.2, 1.0, 600),
        rng.uniform(-0.2, 2.5, 600),
        rng.uniform(-2.5, 2.5, 600),
    ])
    q3[10] = [0.0, np.nan, 0.0]
    check_parity("interpolate.rgi_linear", lambda: rgi3(q3), rtol=1e-13, atol=1e-13)

    v3_inf = v3.copy()
    v3_inf[2, 3, 4] = np.inf
    v3_inf[1, 1, 1] = np.nan
    rgi3_nf = RegularGridInterpolator((x[:8], y[:9], z), v3_inf,
                                      bounds_error=False, fill_value=None)
    with np.errstate(invalid="ignore"):
        check_parity("interpolate.rgi_linear", lambda: rgi3_nf(q3[:200]), rtol=1e-13, atol=1e-13)

    # 4-D (general hypercube path)
    ax = [np.linspace(0.0, 1.0, 5) for _ in range(4)]
    v4 = rng.standard_normal((5, 5, 5, 5))
    rgi4 = RegularGridInterpolator(tuple(ax), v4, bounds_error=False, fill_value=None)
    q4 = rng.uniform(-0.2, 1.2, (120, 4))
    check_parity("interpolate.rgi_linear", lambda: rgi4(q4), rtol=1e-13, atol=1e-13)

    # interpn convenience wrapper
    check_parity("interpolate.rgi_linear",
                 lambda: interpn((x, y), v2, q2, method="linear",
                                 bounds_error=False, fill_value=None),
                 rtol=1e-13, atol=1e-13)


def test_rgi_nearest():
    rng = np.random.default_rng(2)
    x = np.linspace(0.0, 4.0, 9)
    y = np.linspace(0.0, 3.0, 7)
    v2 = rng.standard_normal((9, 7))
    rgi = RegularGridInterpolator((x, y), v2, method="nearest",
                                  bounds_error=False, fill_value=None)
    # Include exact midpoints to verify half-point rounding down rule.
    mid_q = np.array([[0.25, 0.25], [0.75, 1.25], [x[0], y[-1]], [np.nan, 1.0]])
    q2 = np.vstack([rng.uniform(-0.5, 4.5, (200, 2)), mid_q])
    check_parity("interpolate.rgi_nearest", lambda: rgi(q2))

    # 3-D
    z = np.linspace(0.0, 2.0, 5)
    v3 = rng.standard_normal((9, 7, 5))
    rgi3 = RegularGridInterpolator((x, y, z), v3, method="nearest",
                                   bounds_error=False, fill_value=-1.0)
    q3 = rng.uniform(-0.5, 4.5, (150, 3))
    check_parity("interpolate.rgi_nearest", lambda: rgi3(q3))


def test_rgi_fallthrough():
    rng = np.random.default_rng(3)
    x = np.linspace(0.0, 2.0, 6)
    y = np.linspace(0.0, 2.0, 6)
    q = rng.uniform(0.0, 2.0, (20, 2))

    # Complex values
    vc = rng.standard_normal((6, 6)) + 1j * rng.standard_normal((6, 6))
    rgi_c = RegularGridInterpolator((x, y), vc, method="linear")
    check_parity("interpolate.rgi_linear", lambda: rgi_c(q), served=False)

    # Vector trailing dim
    vv = rng.standard_normal((6, 6, 3))
    rgi_v = RegularGridInterpolator((x, y), vv, method="linear")
    check_parity("interpolate.rgi_linear", lambda: rgi_v(q), served=False)
    rgi_vn = RegularGridInterpolator((x, y), vv, method="nearest")
    check_parity("interpolate.rgi_nearest", lambda: rgi_vn(q), served=False)

    # float32 values
    vf32 = rng.standard_normal((6, 6)).astype(np.float32)
    rgi_f32 = RegularGridInterpolator((x, y), vf32, method="linear")
    check_parity("interpolate.rgi_linear", lambda: rgi_f32(q), served=False)

    # Descending axis causes np.flip (non-contiguous values) -> falls through cleanly
    vr = rng.standard_normal((6, 6))
    rgi_desc = RegularGridInterpolator((x[::-1], y), vr, method="linear")
    check_parity("interpolate.rgi_linear", lambda: rgi_desc(q), served=False)

    # 7-D linear falls through (> MAX_RGI_LINEAR_DIMS)
    ax7 = tuple(np.linspace(0.0, 1.0, 2) for _ in range(7))
    v7 = rng.standard_normal((2,) * 7)
    rgi7 = RegularGridInterpolator(ax7, v7, method="linear")
    check_parity("interpolate.rgi_linear", lambda: rgi7(np.full((5, 7), 0.5)), served=False)

    # Empty query
    rgi_e = RegularGridInterpolator((x, y), vr, method="linear")
    check_parity("interpolate.rgi_linear", lambda: rgi_e(np.empty((0, 2))), served=False)


# ---------------------------------------------------------------------------
# NdBSpline (_dierckx.evaluate_ndbspline)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("k", [1, 3])
@pytest.mark.parametrize("extrapolate", [True, False])
def test_ndbspline_2d(k, extrapolate):
    rng = np.random.default_rng(10 + k)
    x = np.linspace(0.0, 3.0, 10)
    y = np.linspace(-1.0, 2.0, 12)
    X, Y = np.meshgrid(x, y, indexing="ij")
    vals = np.sin(X) * np.cos(Y)
    spl = make_ndbspl((x, y), vals, k=k)
    spl.extrapolate = extrapolate
    q = np.vstack([rng.uniform(-0.5, 3.5, (200, 2)), np.array([[0.0, -1.0], [3.0, 2.0], [np.nan, 0.0]])])
    check_parity("interpolate.ndbspline_eval", lambda: spl(q), rtol=1e-13, atol=1e-13)
    check_parity("interpolate.ndbspline_eval", lambda: spl(q, nu=(1, 0)), rtol=1e-12, atol=1e-12)
    check_parity("interpolate.ndbspline_eval", lambda: spl(q, nu=(0, 1)), rtol=1e-12, atol=1e-12)
    if k == 3:
        check_parity("interpolate.ndbspline_eval", lambda: spl(q, nu=(5, 0)), rtol=0.0, atol=0.0)


def test_ndbspline_3d_and_vector_and_complex():
    rng = np.random.default_rng(20)
    x = np.linspace(0.0, 2.0, 7)
    y = np.linspace(0.0, 2.0, 8)
    z = np.linspace(0.0, 2.0, 6)
    Xg, Yg, Zg = np.meshgrid(x, y, z, indexing="ij")
    vals = np.sin(Xg) + np.cos(Yg) * Zg
    spl3 = make_ndbspl((x, y, z), vals, k=3)
    q3 = rng.uniform(-0.2, 2.2, (150, 3))
    check_parity("interpolate.ndbspline_eval", lambda: spl3(q3), rtol=1e-13, atol=1e-13)
    check_parity("interpolate.ndbspline_eval", lambda: spl3(q3, nu=(1, 1, 0)), rtol=1e-12, atol=1e-12)

    # Vector trailing dim + complex (num_c_tr > 1 general path)
    tx = make_interp_spline(x, x, k=3).t
    ty = make_interp_spline(y, y, k=3).t
    c_vec = rng.standard_normal((len(x), len(y), 3))
    spl_v = NdBSpline((tx, ty), c_vec, (3, 3))
    q2 = rng.uniform(0.0, 2.0, (80, 2))
    check_parity("interpolate.ndbspline_eval", lambda: spl_v(q2), rtol=1e-13, atol=1e-13)

    c_cplx = rng.standard_normal((len(x), len(y))) + 1j * rng.standard_normal((len(x), len(y)))
    spl_c = NdBSpline((tx, ty), c_cplx, (3, 3))
    check_parity("interpolate.ndbspline_eval", lambda: spl_c(q2), rtol=1e-13, atol=1e-13)


# ---------------------------------------------------------------------------
# FITPACK 2-D: bispev / bispeu (RectBivariateSpline, Smooth/LSQ, RectSphere)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kx,ky", [(1, 1), (3, 3), (2, 4), (5, 3)])
def test_bispev_and_bispeu_rect_bivariate(kx, ky):
    rng = np.random.default_rng(30 + kx * 10 + ky)
    x = np.linspace(0.0, 4.0, 18)
    y = np.linspace(-1.0, 3.0, 20)
    X, Y = np.meshgrid(x, y, indexing="ij")
    Z = np.sin(X) * np.exp(-0.1 * Y**2)
    rbs = RectBivariateSpline(x, y, Z, kx=kx, ky=ky)

    xg = np.linspace(-0.3, 4.3, 40)
    yg = np.linspace(-1.3, 3.3, 35)
    check_parity("interpolate.bispev", lambda: rbs(xg, yg, grid=True), rtol=1e-13, atol=1e-13)

    xu = np.concatenate([rng.uniform(-0.3, 4.3, 120), np.array([x[0], x[-1], np.nan])])
    yu = np.concatenate([rng.uniform(-1.3, 3.3, 120), np.array([y[0], y[-1], 0.5])])
    check_parity("interpolate.bispeu", lambda: rbs.ev(xu, yu), rtol=1e-13, atol=1e-13)

    # dx/dy > 0 falls through
    if kx > 1:
        check_parity("interpolate.bispev", lambda: rbs(xg, yg, dx=1, grid=True), served=False)
        check_parity("interpolate.bispeu", lambda: rbs.ev(xu[:50], yu[:50], dx=1), served=False)


def test_bispev_smooth_lsq_and_sphere():
    rng = np.random.default_rng(40)
    x = rng.uniform(0.0, 1.0, 120)
    y = rng.uniform(0.0, 1.0, 120)
    z = np.sin(3.0 * x) + np.cos(3.0 * y)
    sbs = SmoothBivariateSpline(x, y, z, s=1.0)
    lsq = LSQBivariateSpline(x, y, z, [0.3, 0.7], [0.4, 0.6])
    xg = np.linspace(0.0, 1.0, 25)
    yg = np.linspace(0.0, 1.0, 25)
    for obj in (sbs, lsq):
        check_parity("interpolate.bispev", lambda o=obj: o(xg, yg, grid=True), rtol=1e-13, atol=1e-13)
        check_parity("interpolate.bispeu", lambda o=obj: o.ev(x[:40], y[:40]), rtol=1e-13, atol=1e-13)

    theta = np.linspace(0.0, np.pi, 14)[1:-1]
    phi = np.linspace(0.0, 2.0 * np.pi, 15)[:-1]
    tg, pg = np.meshgrid(theta, phi, indexing="ij")
    data = np.sin(tg) * np.cos(pg)
    rsbs = RectSphereBivariateSpline(theta, phi, data)
    ti = np.linspace(theta[0], theta[-1], 30)
    pi = np.linspace(phi[0], phi[-1], 30)
    check_parity("interpolate.bispev", lambda: rsbs(ti, pi, grid=True), rtol=1e-13, atol=1e-13)
    check_parity("interpolate.bispeu", lambda: rsbs.ev(ti, pi), rtol=1e-13, atol=1e-13)

    # NaN in grid=False served, NaN in bispev direct falls through
    from scipy.interpolate import _rattle_interpnd
    tx, ty, c = rsbs.tck
    kx, ky = rsbs.degrees
    check_parity("interpolate.bispev",
                 lambda: _rattle_interpnd.bispev(tx, ty, c, kx, ky,
                                                 np.array([0.5, np.nan]), np.array([0.5, 1.0])),
                 served=False)


# ---------------------------------------------------------------------------
# RBFInterpolator (compute_interpolation)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kernel", [
    "linear",
    "thin_plate_spline",
    "cubic",
    "quintic",
    "multiquadric",
    "inverse_multiquadric",
    "inverse_quadratic",
    "gaussian",
])
def test_rbf_interpolator_all_kernels(kernel):
    rng = np.random.default_rng(50)
    y = rng.uniform(-1.0, 1.0, (40, 2))
    d = np.sin(2.0 * y[:, 0]) * np.cos(2.0 * y[:, 1])
    eps = None if kernel in {"linear", "thin_plate_spline", "cubic", "quintic"} else 1.7
    rbf = RBFInterpolator(y, d, kernel=kernel, epsilon=eps)
    xq = np.vstack([rng.uniform(-1.2, 1.2, (80, 2)), y[:3]])
    check_parity("interpolate.rbf_eval", lambda: rbf(xq), rtol=1e-11, atol=1e-11)


def test_rbf_interpolator_multival_complex_and_fallthrough():
    rng = np.random.default_rng(60)
    y = rng.uniform(-1.0, 1.0, (35, 3))
    d_mv = np.column_stack([np.sin(y[:, 0]), np.cos(y[:, 1]) + y[:, 2]])
    d_c = np.sin(y[:, 0]) + 1j * np.cos(y[:, 1])
    xq = rng.uniform(-1.0, 1.0, (60, 3))

    for d in (d_mv, d_c):
        rbf = RBFInterpolator(y, d, kernel="thin_plate_spline")
        check_parity("interpolate.rbf_eval", lambda o=rbf: o(xq), rtol=1e-11, atol=1e-11)

    # degree=-1 (no polynomial terms)
    rbf_nop = RBFInterpolator(y, d_mv[:, 0], kernel="gaussian", epsilon=1.2, degree=-1)
    check_parity("interpolate.rbf_eval", lambda: rbf_nop(xq), rtol=1e-11, atol=1e-11)

    # Empty query falls through
    check_parity("interpolate.rbf_eval", lambda: rbf_nop(np.empty((0, 3))), served=False)


# ---------------------------------------------------------------------------
# Legacy Rbf
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("function", [
    "multiquadric",
    "inverse_multiquadric",
    "gaussian",
    "linear",
    "cubic",
    "quintic",
    "thin_plate",
])
def test_legacy_rbf_all_kernels(function):
    rng = np.random.default_rng(70)
    x = rng.uniform(-1.0, 1.0, 30)
    y = rng.uniform(-1.0, 1.0, 30)
    z = np.sin(2.0 * x) * np.cos(2.0 * y)
    rbf = Rbf(x, y, z, function=function)
    xq = np.concatenate([rng.uniform(-1.2, 1.2, 60), x[:3]])
    yq = np.concatenate([rng.uniform(-1.2, 1.2, 60), y[:3]])
    check_parity("interpolate.legacy_rbf_eval", lambda: rbf(xq, yq), rtol=1e-12, atol=1e-12)


def test_legacy_rbf_nd_and_fallthrough():
    rng = np.random.default_rng(80)
    x = rng.uniform(-1.0, 1.0, 25)
    y = rng.uniform(-1.0, 1.0, 25)
    z = np.column_stack([np.sin(x), np.cos(y)])
    rbf_nd = Rbf(x, y, z, mode="N-D", function="gaussian")
    xq = rng.uniform(-1.0, 1.0, 40)
    yq = rng.uniform(-1.0, 1.0, 40)
    check_parity("interpolate.legacy_rbf_eval", lambda: rbf_nd(xq, yq), rtol=1e-12, atol=1e-12)

    # Custom callable and non-euclidean norm fall through
    rbf_cb = Rbf(x, y, z[:, 0], function=lambda r: np.sqrt(r**2 + 1.0))
    check_parity("interpolate.legacy_rbf_eval", lambda: rbf_cb(xq, yq), served=False)
    rbf_cb_norm = Rbf(x, y, z[:, 0], norm="cityblock")
    check_parity("interpolate.legacy_rbf_eval", lambda: rbf_cb_norm(xq, yq), served=False)
    rbf_std = Rbf(x, y, z[:, 0], function="multiquadric")
    check_parity("interpolate.legacy_rbf_eval",
                 lambda: rbf_std(np.array([], dtype=np.float64), np.array([], dtype=np.float64)),
                 served=False)
