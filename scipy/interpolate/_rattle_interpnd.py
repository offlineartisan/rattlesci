"""Drop-in shims for N-D ``scipy.interpolate`` kernels, served by ``rattle-signal``."""
import numpy as np

from scipy._rattle import AVAILABLE, Route
from . import _dierckx as _native_dierckx
from . import _fitpack as _native_fitpack

if AVAILABLE:
    from scipy._rattle import _c_interpnd

_F64 = np.dtype(np.float64)
_I64 = np.dtype(np.int64)

_RGI_LINEAR = Route("interpolate.rgi_linear")
_RGI_NEAREST = Route("interpolate.rgi_nearest")
_NDBSPLINE_EVAL = Route("interpolate.ndbspline_eval")
_BISPEV = Route("interpolate.bispev")
_BISPEU = Route("interpolate.bispeu")
_RBF_EVAL = Route("interpolate.rbf_eval")
_LEGACY_RBF_EVAL = Route("interpolate.legacy_rbf_eval")

_RBF_KERNELS = {
    "linear": 0,
    "thin_plate_spline": 1,
    "cubic": 2,
    "quintic": 3,
    "multiquadric": 4,
    "inverse_multiquadric": 5,
    "inverse_quadratic": 6,
    "gaussian": 7,
}

_LEGACY_RBF_KERNELS = {
    "multiquadric": 0,
    "inverse_multiquadric": 1,
    "gaussian": 2,
    "linear": 3,
    "cubic": 4,
    "quintic": 5,
    "thin_plate": 6,
}


def _is_f64_c(arr):
    return (isinstance(arr, np.ndarray)
            and arr.dtype == _F64
            and arr.flags.c_contiguous)


def _is_f64_native(arr):
    return (isinstance(arr, np.ndarray)
            and arr.dtype == _F64)


def _is_i64_c(arr):
    return (isinstance(arr, np.ndarray)
            and arr.dtype == _I64
            and arr.flags.c_contiguous)


def rgi_linear(grid, values, xi):
    if (_RGI_LINEAR.on
            and 1 <= len(grid) <= 6
            and _is_f64_c(values) and values.ndim == len(grid)
            and _is_f64_c(xi) and xi.ndim == 2 and xi.shape[0] > 0
            and xi.shape[1] == len(grid)
            and all(_is_f64_c(g) and g.ndim == 1 for g in grid)):
        out = np.empty((xi.shape[0],), dtype=_F64)
        if _c_interpnd.rgi_linear(grid, values.ravel(), xi, out):
            _RGI_LINEAR.hits += 1
            return out
    return None


def rgi_nearest(grid, values, xi):
    if (_RGI_NEAREST.on
            and 1 <= len(grid) <= 8
            and _is_f64_c(values) and values.ndim == len(grid)
            and _is_f64_c(xi) and xi.ndim == 2 and xi.shape[0] > 0
            and xi.shape[1] == len(grid)
            and all(_is_f64_c(g) and g.ndim == 1 for g in grid)):
        out = np.empty((xi.shape[0],), dtype=_F64)
        if _c_interpnd.rgi_nearest(grid, values.ravel(), xi, out):
            _RGI_NEAREST.hits += 1
            return out
    return None


def evaluate_ndbspline(xi, t, len_t, k, nu, extrapolate, c1r, num_c_tr,
                       strides_c1, indices_k1d):
    if (_NDBSPLINE_EVAL.on
            and _is_f64_c(xi) and xi.ndim == 2 and xi.shape[0] > 0
            and 1 <= xi.shape[1] <= 8
            and _is_f64_c(t) and t.ndim == 2
            and _is_i64_c(len_t) and len_t.ndim == 1
            and _is_i64_c(k) and k.ndim == 1
            and _is_i64_c(nu) and nu.ndim == 1
            and _is_f64_c(c1r) and c1r.ndim == 1
            and _is_i64_c(strides_c1) and strides_c1.ndim == 1
            and num_c_tr > 0):
        out = np.empty((xi.shape[0], int(num_c_tr)), dtype=_F64)
        if _c_interpnd.ndbspline_eval(xi, t, len_t, k, nu, bool(extrapolate),
                                      c1r, int(num_c_tr), strides_c1, out):
            _NDBSPLINE_EVAL.hits += 1
            return out
    return _native_dierckx.evaluate_ndbspline(
        xi, t, len_t, k, nu, extrapolate, c1r, num_c_tr, strides_c1, indices_k1d
    )


def bispev(tx, ty, c, kx, ky, x, y):
    if (_BISPEV.on
            and 1 <= kx <= 5 and 1 <= ky <= 5
            and _is_f64_c(tx) and tx.ndim == 1
            and _is_f64_c(ty) and ty.ndim == 1
            and _is_f64_c(c) and c.ndim == 1
            and _is_f64_c(x) and x.ndim == 1 and x.shape[0] > 0
            and _is_f64_c(y) and y.ndim == 1 and y.shape[0] > 0):
        out = np.empty((x.shape[0], y.shape[0]), dtype=_F64)
        if _c_interpnd.bispev(tx, ty, c, int(kx), int(ky), x, y, out):
            _BISPEV.hits += 1
            return out, 0
    return _native_fitpack.bispev(tx, ty, c, kx, ky, x, y)


def bispeu(tx, ty, c, kx, ky, x, y):
    if (_BISPEU.on
            and 1 <= kx <= 5 and 1 <= ky <= 5
            and _is_f64_c(tx) and tx.ndim == 1
            and _is_f64_c(ty) and ty.ndim == 1
            and _is_f64_c(c) and c.ndim == 1
            and _is_f64_c(x) and x.ndim == 1 and x.shape[0] > 0
            and _is_f64_c(y) and y.ndim == 1 and y.shape[0] == x.shape[0]):
        out = np.empty((x.shape[0],), dtype=_F64)
        if _c_interpnd.bispeu(tx, ty, c, int(kx), int(ky), x, y, out):
            _BISPEU.hits += 1
            return out, 0
    return _native_fitpack.bispeu(tx, ty, c, kx, ky, x, y)


def rbf_eval(x, y, kernel, epsilon, powers, shift, scale, coeffs):
    kid = _RBF_KERNELS.get(kernel)
    if (_RBF_EVAL.on
            and kid is not None
            and _is_f64_c(x) and x.ndim == 2 and x.shape[0] > 0 and x.shape[1] > 0
            and _is_f64_c(y) and y.ndim == 2 and y.shape[0] > 0
            and _is_i64_c(powers) and powers.ndim == 2
            and _is_f64_c(shift) and shift.ndim == 1
            and _is_f64_c(scale) and scale.ndim == 1
            and _is_f64_native(coeffs) and coeffs.ndim == 2):
        out = np.empty((x.shape[0], coeffs.shape[1]), dtype=_F64)
        if _c_interpnd.rbf_eval(x, y, kid, float(epsilon), powers, shift, scale,
                                coeffs, out):
            _RBF_EVAL.hits += 1
            return out
    return None


def legacy_rbf_eval(xa, xi, nodes, function, epsilon):
    kid = _LEGACY_RBF_KERNELS.get(function)
    if (_LEGACY_RBF_EVAL.on
            and kid is not None
            and _is_f64_c(xa) and xa.ndim == 2 and xa.shape[0] > 0 and xa.shape[1] > 0
            and _is_f64_c(xi) and xi.ndim == 2 and xi.shape[1] > 0
            and _is_f64_native(nodes) and nodes.ndim in (1, 2)):
        nodes_2d = nodes[:, None] if nodes.ndim == 1 else nodes
        out = np.empty((xa.shape[1], nodes_2d.shape[1]), dtype=_F64)
        if _c_interpnd.legacy_rbf_eval(xa, xi, nodes_2d, kid, float(epsilon), out):
            _LEGACY_RBF_EVAL.hits += 1
            return out[:, 0] if nodes.ndim == 1 else out
    return None
