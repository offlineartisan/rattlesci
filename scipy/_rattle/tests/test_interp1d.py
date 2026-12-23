import numpy as np
import pytest

from scipy import interpolate
from scipy.interpolate import (
    AAA,
    Akima1DInterpolator,
    BPoly,
    BarycentricInterpolator,
    BSpline,
    CubicHermiteSpline,
    CubicSpline,
    FloaterHormannInterpolator,
    PchipInterpolator,
    PPoly,
    make_interp_spline,
    splev,
    splint,
    splrep,
)
from scipy.interpolate import _rattle_interp1d
from scipy._rattle.tests._parity import check_parity, needs_rattle

pytestmark = needs_rattle


def _make_cubic_ppoly():
    x = np.linspace(0.0, 4.0, 17)
    y = np.sin(x) + 0.1 * x**2
    return CubicSpline(x, y)


# ---------------------------------------------------------------------------
# PPoly / CubicSpline / Pchip / CubicHermite / Akima (_ppoly.evaluate)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("extrapolate", [True, False, "periodic"])
@pytest.mark.parametrize("nu", [0, 1, 2, 3, 4])
def test_ppoly_cubic_spline(extrapolate, nu):
    rng = np.random.default_rng(42)
    x = np.linspace(-1.0, 3.0, 15)
    y = np.sin(x)
    y[-1] = y[0]
    cs = CubicSpline(x, y, bc_type="periodic" if extrapolate == "periodic" else "not-a-knot",
                     extrapolate=extrapolate)
    extra = np.array([x[0], x[-1], x[5]]) if extrapolate == "periodic" else np.array(
        [x[0], x[-1], x[5], np.nan, -np.inf, np.inf]
    )
    xq = np.concatenate([
        np.linspace(-1.5, 3.5, 256),
        rng.uniform(-1.5, 3.5, 64),
        extra,
    ])
    rtol = 0.0 if nu >= 3 else 1e-13
    atol = 0.0 if nu >= 3 else 1e-13
    check_parity("interpolate.ppoly_eval", lambda: cs(xq, nu=nu), rtol=rtol, atol=atol)


@pytest.mark.parametrize("k", [1, 2, 3, 4, 5, 6])
@pytest.mark.parametrize("nu", [0, 1, 2])
def test_ppoly_general_orders(k, nu):
    rng = np.random.default_rng(7 + k)
    x = np.sort(rng.uniform(0.0, 5.0, 11))
    c = rng.standard_normal((k, len(x) - 1))
    pp = PPoly(c, x, extrapolate=False)
    xq = np.linspace(-0.5, 5.5, 300)
    check_parity("interpolate.ppoly_eval", lambda: pp(xq, nu=nu), rtol=1e-12, atol=1e-12)


def test_ppoly_cubic_family():
    x = np.linspace(0.0, 2.0 * np.pi, 12)
    y = np.cos(x)
    dy = -np.sin(x)
    xq = np.linspace(-0.2, 6.5, 300)
    for obj in [
        PchipInterpolator(x, y),
        CubicHermiteSpline(x, y, dy),
        Akima1DInterpolator(x, y),
        Akima1DInterpolator(x, y, method="makima"),
    ]:
        check_parity("interpolate.ppoly_eval", lambda o=obj: o(xq), rtol=1e-13, atol=1e-13)


def test_ppoly_fallthrough():
    x = np.linspace(0.0, 2.0, 6)
    y = np.sin(x)
    xq = np.linspace(-0.2, 2.2, 300)

    # Complex
    pp_c = PPoly(np.ones((4, 5), dtype=np.complex128), x)
    check_parity("interpolate.ppoly_eval", lambda: pp_c(xq), served=False)

    # float32 (native _ppoly rejects float32 with TypeError; verify shim falls through)
    pp_f32 = PPoly.construct_fast(np.ones((4, 5), dtype=np.float32), x)
    from scipy import _rattle
    with _rattle.mode("interpolate.ppoly_eval"):
        r = _rattle.routes()["interpolate.ppoly_eval"]
        before = r.hits
        with pytest.raises(TypeError):
            pp_f32(xq)
        assert r.hits == before

    # Small input below threshold falls through
    cs = CubicSpline(x, y)
    check_parity("interpolate.ppoly_eval", lambda: cs(xq[:64]), served=False)

    # Trailing dims (n > 1)
    pp_nd = PPoly(np.ones((4, 5, 3), dtype=np.float64), x)
    check_parity("interpolate.ppoly_eval", lambda: pp_nd(xq), served=False)

    # Descending breakpoints
    pp_desc = PPoly(np.ones((4, 5), dtype=np.float64), x[::-1].copy())
    check_parity("interpolate.ppoly_eval", lambda: pp_desc(xq), served=False)

    # Empty query
    cs = CubicSpline(x, y)
    check_parity("interpolate.ppoly_eval", lambda: cs(np.array([], dtype=np.float64)),
                 served=False)

    # Non-contiguous direct call (native _ppoly rejects with ValueError; verify fallthrough)
    c_nc = np.asfortranarray(cs.c[:, :, None])
    out = np.empty((len(xq), 1), dtype=np.float64)
    with _rattle.mode("interpolate.ppoly_eval"):
        r = _rattle.routes()["interpolate.ppoly_eval"]
        before = r.hits
        with pytest.raises(ValueError):
            _rattle_interp1d.evaluate(c_nc, cs.x, xq, 0, True, out)
        assert r.hits == before

    # Byte-swapped breakpoints (native _ppoly rejects with ValueError; verify fallthrough)
    x_bs = cs.x.astype(">f8")
    with _rattle.mode("interpolate.ppoly_eval"):
        r = _rattle.routes()["interpolate.ppoly_eval"]
        before = r.hits
        with pytest.raises(ValueError):
            _rattle_interp1d.evaluate(cs.c[:, :, None], x_bs, xq, 0, True, out)
        assert r.hits == before

    # Read-only query input IS served (not mutated)
    xq_ro = xq.copy()
    xq_ro.setflags(write=False)
    check_parity("interpolate.ppoly_eval", lambda: cs(xq_ro), rtol=1e-13, atol=1e-13, served=True)

    # Read-only output raises under both native and rattle
    out_ro = np.empty((len(xq), 1), dtype=np.float64)
    out_ro.setflags(write=False)
    with pytest.raises(ValueError):
        _rattle_interp1d.evaluate(cs.c[:, :, None], cs.x, xq, 0, True, out_ro)


# ---------------------------------------------------------------------------
# BPoly (_ppoly.evaluate_bernstein)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("k", [1, 2, 3, 4, 6])
@pytest.mark.parametrize("extrapolate", [True, False, "periodic"])
def test_bpoly_eval(k, extrapolate):
    rng = np.random.default_rng(100 + k)
    x = np.linspace(0.0, 3.0, 9)
    c = rng.standard_normal((k, len(x) - 1))
    bp = BPoly(c, x, extrapolate=extrapolate)
    xq = np.concatenate([np.linspace(-0.3, 3.3, 300), np.array([np.nan])])
    check_parity("interpolate.bpoly_eval", lambda: bp(xq), rtol=1e-13, atol=1e-13)


def test_bpoly_fallthrough():
    rng = np.random.default_rng(11)
    x = np.linspace(0.0, 2.0, 5)
    c = rng.standard_normal((4, 4))
    bp = BPoly(c, x)
    xq = np.linspace(0.0, 2.0, 300)

    # nu > 0 falls through
    check_parity("interpolate.bpoly_eval", lambda: bp(xq, nu=1), served=False)
    # complex
    bp_c = BPoly(c.astype(np.complex128), x)
    check_parity("interpolate.bpoly_eval", lambda: bp_c(xq), served=False)
    # float32 (native _ppoly rejects float32 with TypeError; verify shim falls through)
    bp_f32 = BPoly.construct_fast(c.astype(np.float32), x)
    from scipy import _rattle
    with _rattle.mode("interpolate.bpoly_eval"):
        r = _rattle.routes()["interpolate.bpoly_eval"]
        before = r.hits
        with pytest.raises(TypeError):
            bp_f32(xq)
        assert r.hits == before
    # Small input below threshold falls through
    check_parity("interpolate.bpoly_eval", lambda: bp(xq[:64]), served=False)
    # N-D trailing dims
    bp_nd = BPoly(rng.standard_normal((4, 4, 2)), x)
    check_parity("interpolate.bpoly_eval", lambda: bp_nd(xq), served=False)
    # Descending breakpoints
    bp_desc = BPoly(c, x[::-1].copy())
    check_parity("interpolate.bpoly_eval", lambda: bp_desc(xq), served=False)
    # Empty
    check_parity("interpolate.bpoly_eval", lambda: bp(np.array([], dtype=np.float64)),
                 served=False)
    # Read-only input is served
    xq_ro = xq.copy()
    xq_ro.setflags(write=False)
    check_parity("interpolate.bpoly_eval", lambda: bp(xq_ro), rtol=1e-13, atol=1e-13, served=True)


# ---------------------------------------------------------------------------
# BSpline (_dierckx.evaluate_spline)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("k", [0, 1, 2, 3, 5])
@pytest.mark.parametrize("extrapolate", [True, False, "periodic"])
def test_bspline_eval(k, extrapolate):
    x = np.linspace(0.0, 4.0, 15)
    y = np.sin(x)
    bs = make_interp_spline(x, y, k=k)
    bs.extrapolate = extrapolate
    xq = np.concatenate([np.linspace(-0.5, 4.5, 300), np.array([x[0], x[-1], np.nan])])
    check_parity("interpolate.bspline_eval", lambda: bs(xq), rtol=1e-13, atol=1e-13)


def test_bspline_fallthrough():
    x = np.linspace(0.0, 3.0, 10)
    bs = make_interp_spline(x, np.sin(x), k=3)
    xq = np.linspace(0.0, 3.0, 300)

    # Small input below threshold falls through
    check_parity("interpolate.bspline_eval", lambda: bs(xq[:64]), served=False)

    # nu > 0
    check_parity("interpolate.bspline_eval", lambda: bs(xq, nu=1), served=False)
    # complex
    bs_c = BSpline(bs.t, bs.c.astype(np.complex128), bs.k)
    check_parity("interpolate.bspline_eval", lambda: bs_c(xq), served=False)
    # N-D trailing dims
    bs_nd = make_interp_spline(x, np.column_stack([np.sin(x), np.cos(x)]), k=3)
    check_parity("interpolate.bspline_eval", lambda: bs_nd(xq), served=False)
    # Empty
    check_parity("interpolate.bspline_eval", lambda: bs(np.array([], dtype=np.float64)),
                 served=False)
    # Read-only input is served
    xq_ro = xq.copy()
    xq_ro.setflags(write=False)
    check_parity("interpolate.bspline_eval", lambda: bs(xq_ro), rtol=1e-13, atol=1e-13, served=True)


# ---------------------------------------------------------------------------
# FITPACK splev & splint
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("k", [1, 2, 3, 5])
@pytest.mark.parametrize("ext", [0, 1, 3])
def test_fitpack_splev(k, ext):
    x = np.linspace(0.0, 4.0, 20)
    y = np.sin(x)
    tck = splrep(x, y, k=k, s=0)
    xq = np.concatenate([np.linspace(-0.5, 4.5, 100), np.array([x[0], x[-1], np.nan])])
    check_parity("interpolate.splev", lambda: splev(xq, tck, der=0, ext=ext),
                 rtol=1e-13, atol=1e-13)


def test_fitpack_splev_fallthrough():
    x = np.linspace(0.0, 4.0, 15)
    tck = splrep(x, np.sin(x), k=3, s=0)
    xq = np.linspace(0.0, 4.0, 20)

    # der > 0 falls through
    check_parity("interpolate.splev", lambda: splev(xq, tck, der=1), served=False)
    # ext == 2 raises ValueError for out-of-domain
    with pytest.raises(ValueError):
        splev(np.array([-1.0, 1.0]), tck, ext=2)
    # ext == 2 falls through even in-domain
    check_parity("interpolate.splev", lambda: splev(xq, tck, ext=2), served=False)
    # empty falls through (SciPy raises ValueError)
    with pytest.raises(ValueError):
        splev(np.array([], dtype=np.float64), tck)
    # float32 falls through
    check_parity("interpolate.splev", lambda: splev(xq.astype(np.float32), tck), served=False)


@pytest.mark.parametrize("k", [1, 2, 3, 5])
@pytest.mark.parametrize("bounds", [(0.0, 4.0), (0.5, 2.7), (3.0, 1.0), (-1.0, 5.0), (2.0, 2.0)])
def test_fitpack_splint(k, bounds):
    x = np.linspace(0.0, 4.0, 20)
    tck = splrep(x, np.sin(x), k=k, s=0)
    a, b = bounds
    check_parity("interpolate.splint", lambda: splint(a, b, tck), rtol=1e-13, atol=1e-13)


def test_fitpack_splint_fallthrough():
    x = np.linspace(0.0, 4.0, 15)
    tck = splrep(x, np.sin(x), k=3, s=0)
    check_parity("interpolate.splint", lambda: splint(np.nan, 2.0, tck), served=False)
    check_parity("interpolate.splint", lambda: splint(0.0, np.inf, tck), served=False)


# ---------------------------------------------------------------------------
# BarycentricInterpolator & _BaryRational (AAA / FloaterHormann)
# ---------------------------------------------------------------------------

def test_barycentric_eval():
    rng = np.random.default_rng(12)
    xi = np.linspace(-1.0, 1.0, 15)
    yi = np.exp(xi)
    bi = BarycentricInterpolator(xi, yi, rng=rng)
    xq = np.concatenate([np.linspace(-1.0, 1.0, 81), np.array([xi[0], xi[7], np.nan, np.inf])])
    with np.errstate(invalid="ignore"):
        check_parity("interpolate.barycentric_eval", lambda: bi(xq), rtol=1e-13, atol=1e-13)


def test_barycentric_fallthrough():
    xi = np.linspace(-1.0, 1.0, 8)
    bi_c = BarycentricInterpolator(xi, np.exp(1j * xi))
    bi_nd = BarycentricInterpolator(xi, np.column_stack([np.sin(xi), np.cos(xi)]))
    bi_1d = BarycentricInterpolator(xi, np.sin(xi))
    xq = np.linspace(-1.0, 1.0, 10)
    check_parity("interpolate.barycentric_eval", lambda: bi_c(xq), served=False)
    check_parity("interpolate.barycentric_eval", lambda: bi_nd(xq), served=False)
    check_parity("interpolate.barycentric_eval", lambda: bi_1d(np.array([], dtype=np.float64)),
                 served=False)


def test_bary_rational_eval():
    x = np.linspace(-1.0, 1.0, 50)
    y = 1.0 / (1.0 + 25.0 * x**2)
    xq = np.concatenate([np.linspace(-1.2, 1.2, 100), np.array([x[0], x[25], np.nan])])
    xq_inf = np.array([-np.inf, 0.0, np.inf])
    with np.errstate(invalid="ignore"):
        for obj in [AAA(x, y), FloaterHormannInterpolator(x, y, d=3)]:
            check_parity("interpolate.bary_rational_eval", lambda o=obj: o(xq),
                         rtol=1e-12, atol=1e-12)
            check_parity("interpolate.bary_rational_eval", lambda o=obj: o(xq_inf),
                         served=False)


def test_bary_rational_fallthrough():
    x = np.linspace(-1.0, 1.0, 20)
    y = 1.0 / (1.0 + 25.0 * x**2)
    fh_nd = FloaterHormannInterpolator(x, np.column_stack([y, x * y]), d=3)
    aaa_c = AAA(x, y + 1j * x)
    fh = FloaterHormannInterpolator(x, y, d=3)
    xq = np.linspace(-1.0, 1.0, 10)
    check_parity("interpolate.bary_rational_eval", lambda: fh_nd(xq), served=False)
    check_parity("interpolate.bary_rational_eval", lambda: aaa_c(xq), served=False)
    check_parity("interpolate.bary_rational_eval", lambda: fh(np.array([], dtype=np.float64)),
                 served=False)
