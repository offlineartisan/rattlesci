import numpy as np

from scipy.interpolate import (
    AAA,
    BPoly,
    BarycentricInterpolator,
    CubicSpline,
    FloaterHormannInterpolator,
    make_interp_spline,
    splev,
    splint,
    splrep,
)

rng = np.random.default_rng(0)

# PPoly / CubicSpline (cubic, dx=0)
xk = np.linspace(0.0, 10.0, 257)
yk = np.sin(xk) + 0.2 * np.cos(3.0 * xk)
cs = CubicSpline(xk, yk)

xq_tiny = np.linspace(0.0, 10.0, 64)
xq_med = np.linspace(0.0, 10.0, 4096)
xq_big = np.linspace(0.0, 10.0, 65536)
xq_rand = rng.uniform(0.0, 10.0, 65536)

# BPoly
bp_c = rng.standard_normal((4, len(xk) - 1))
bp = BPoly(bp_c, xk)
bp6_c = rng.standard_normal((6, len(xk) - 1))
bp6 = BPoly(bp6_c, xk)

# BSpline
bs = make_interp_spline(xk, yk, k=3)

# FITPACK
tck = splrep(xk, yk, k=3, s=0)

# Barycentric / BaryRational
xb = np.linspace(-1.0, 1.0, 40)
yb = 1.0 / (1.0 + 25.0 * xb**2)
bi = BarycentricInterpolator(xb, yb, rng=rng)
xr = np.linspace(-1.0, 1.0, 200)
yr = 1.0 / (1.0 + 25.0 * xr**2)
fh = FloaterHormannInterpolator(xr, yr, d=3)
aaa = AAA(xr, yr)
xq_b = np.linspace(-1.0, 1.0, 4096)
xq_b_tiny = np.linspace(-1.0, 1.0, 64)

CASES = [
    ("interpolate.ppoly_eval", "CubicSpline, 64 sorted", lambda: cs(xq_tiny)),
    ("interpolate.ppoly_eval", "CubicSpline, 4096 sorted", lambda: cs(xq_med)),
    ("interpolate.ppoly_eval", "CubicSpline, 65536 sorted", lambda: cs(xq_big)),
    ("interpolate.ppoly_eval", "CubicSpline, 65536 random", lambda: cs(xq_rand)),
    ("interpolate.bpoly_eval", "BPoly deg3, 64 sorted", lambda: bp(xq_tiny)),
    ("interpolate.bpoly_eval", "BPoly deg3, 65536 sorted", lambda: bp(xq_big)),
    ("interpolate.bpoly_eval", "BPoly deg5, 65536 sorted", lambda: bp6(xq_big)),
    ("interpolate.bspline_eval", "BSpline k=3, 64 sorted", lambda: bs(xq_tiny)),
    ("interpolate.bspline_eval", "BSpline k=3, 65536 sorted", lambda: bs(xq_big)),
    ("interpolate.bspline_eval", "BSpline k=3, 65536 random", lambda: bs(xq_rand)),
    ("interpolate.splev", "splev k=3, 64 sorted", lambda: splev(xq_tiny, tck)),
    ("interpolate.splev", "splev k=3, 65536 sorted", lambda: splev(xq_big, tck)),
    ("interpolate.splev", "splev k=3, 65536 random", lambda: splev(xq_rand, tck)),
    ("interpolate.splint", "splint k=3, 257 knots", lambda: splint(1.2, 8.7, tck)),
    ("interpolate.barycentric_eval", "Barycentric 40 nodes, 64", lambda: bi(xq_b_tiny)),
    ("interpolate.barycentric_eval", "Barycentric 40 nodes, 4096", lambda: bi(xq_b)),
    ("interpolate.bary_rational_eval", "FloaterHormann 200 nodes, 64", lambda: fh(xq_b_tiny)),
    ("interpolate.bary_rational_eval", "FloaterHormann 200 nodes, 4096", lambda: fh(xq_b)),
    ("interpolate.bary_rational_eval", "AAA, 4096", lambda: aaa(xq_b)),
]
