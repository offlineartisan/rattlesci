"""Drop-in shims for 1-D ``scipy.interpolate`` kernels, served by ``rattle-signal``."""
import numpy as np

from scipy._rattle import AVAILABLE, Route
from . import _dierckx as _native_dierckx
from . import _fitpack as _native_fitpack
from . import _ppoly as _native_ppoly

if AVAILABLE:
    from scipy._rattle import _c_interp1d

_F64 = np.dtype(np.float64)

# Re-export untouched _ppoly entry points (evaluate_nd belongs to interpnd).
evaluate_nd = _native_ppoly.evaluate_nd
fix_continuity = _native_ppoly.fix_continuity
integrate = _native_ppoly.integrate
real_roots = _native_ppoly.real_roots
_croots_poly1 = _native_ppoly._croots_poly1

_PPOLY_EVAL = Route("interpolate.ppoly_eval")
_BPOLY_EVAL = Route("interpolate.bpoly_eval")
_BSPLINE_EVAL = Route("interpolate.bspline_eval")
_SPLEV = Route("interpolate.splev")
_SPLINT = Route(
    "interpolate.splint",
    default=False,
    note="0.49x on 257-knot k=3 (0.0028 ms vs SciPy 0.0014 ms) due to Cython/Vec copy overhead.",
)
_BARYCENTRIC_EVAL = Route("interpolate.barycentric_eval")
_BARY_RATIONAL_EVAL = Route("interpolate.bary_rational_eval")

_PPOLY_MIN_POINTS = 256
_BPOLY_MIN_POINTS = 256
_BSPLINE_MIN_POINTS = 256


def _is_f64_c(arr):
    return (isinstance(arr, np.ndarray)
            and arr.dtype == _F64
            and arr.flags.c_contiguous)


def evaluate(c, x, xp, dx, extrapolate, out):
    if (_PPOLY_EVAL.on
            and dx >= 0
            and _is_f64_c(xp) and xp.ndim == 1 and xp.shape[0] >= _PPOLY_MIN_POINTS
            and _is_f64_c(c) and c.ndim == 3 and c.shape[2] == 1
            and _is_f64_c(x) and x.ndim == 1
            and _is_f64_c(out) and out.ndim == 2 and out.flags.writeable
            and _c_interp1d.ppoly_eval(c, x, xp, int(dx), bool(extrapolate), out)):
        _PPOLY_EVAL.hits += 1
        return
    _native_ppoly.evaluate(c, x, xp, dx, extrapolate, out)


def evaluate_bernstein(c, x, xp, nu, extrapolate, out):
    if (_BPOLY_EVAL.on
            and nu == 0
            and _is_f64_c(xp) and xp.ndim == 1 and xp.shape[0] >= _BPOLY_MIN_POINTS
            and _is_f64_c(c) and c.ndim == 3 and c.shape[2] == 1
            and _is_f64_c(x) and x.ndim == 1
            and _is_f64_c(out) and out.ndim == 2 and out.flags.writeable
            and _c_interp1d.bpoly_eval(c, x, xp, bool(extrapolate), out)):
        _BPOLY_EVAL.hits += 1
        return
    _native_ppoly.evaluate_bernstein(c, x, xp, nu, extrapolate, out)


def evaluate_spline(t, c, k, xp, nu, extrapolate):
    if (_BSPLINE_EVAL.on
            and nu == 0
            and k >= 0
            and _is_f64_c(xp) and xp.ndim == 1 and xp.shape[0] >= _BSPLINE_MIN_POINTS
            and _is_f64_c(t) and t.ndim == 1
            and _is_f64_c(c) and c.ndim == 2 and c.shape[1] == 1):
        out = np.empty((xp.shape[0], 1), dtype=_F64)
        if _c_interp1d.bspline_eval(t, c, int(k), xp, bool(extrapolate), out):
            _BSPLINE_EVAL.hits += 1
            return out
    return _native_dierckx.evaluate_spline(t, c, k, xp, nu, extrapolate)


def fitpack_splev(t, c, k, x, ext):
    if (_SPLEV.on
            and ext in (0, 1, 3)
            and 1 <= k <= 5
            and _is_f64_c(t) and t.ndim == 1
            and _is_f64_c(c) and c.ndim == 1
            and _is_f64_c(x) and x.ndim == 1
            and x.shape[0] > 0):
        out = np.empty((x.shape[0],), dtype=_F64)
        if _c_interp1d.fitpack_splev(t, c, int(k), x, int(ext), out):
            _SPLEV.hits += 1
            return out, 0
    return _native_fitpack.splev(t, c, k, x, ext)


def fitpack_splint(t, c, k, a, b):
    if (_SPLINT.on
            and 1 <= k <= 5
            and _is_f64_c(t) and t.ndim == 1
            and _is_f64_c(c) and c.ndim == 1):
        res = _c_interp1d.fitpack_splint(t, c, int(k), float(a), float(b))
        if res is not None:
            _SPLINT.hits += 1
            return res
    return _native_fitpack.splint(t, c, k, a, b)


def barycentric_eval(xi, yi, wi, xq):
    if (_BARYCENTRIC_EVAL.on
            and _is_f64_c(xi) and xi.ndim == 1
            and _is_f64_c(yi) and yi.ndim == 2 and yi.shape[1] == 1
            and _is_f64_c(wi) and wi.ndim == 1
            and _is_f64_c(xq) and xq.ndim == 1
            and xi.shape[0] > 0 and xq.shape[0] > 0):
        out = np.empty((xq.shape[0], 1), dtype=_F64)
        if _c_interp1d.barycentric_eval(xi, yi, wi, xq, out):
            _BARYCENTRIC_EVAL.hits += 1
            return out
    return None


def bary_rational_eval(sp, sv, w, zq):
    if (_BARY_RATIONAL_EVAL.on
            and _is_f64_c(sp) and sp.ndim == 1
            and _is_f64_c(sv) and sv.ndim == 1
            and _is_f64_c(w) and w.ndim == 1
            and _is_f64_c(zq) and zq.ndim == 1
            and sp.shape[0] > 0 and zq.shape[0] > 0):
        out = np.empty((zq.shape[0],), dtype=_F64)
        if _c_interp1d.bary_rational_eval(sp, sv, w, zq, out):
            _BARY_RATIONAL_EVAL.hits += 1
            return out
    return None
