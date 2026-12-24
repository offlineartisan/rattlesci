"""Shims for ``sigfilt`` kernels, served by ``rattle-signal`` where covered."""
import numpy as np

from scipy._rattle import AVAILABLE, Route, get_mode
from . import _sigtools
from ._spline import sepfir2d as _native_sepfir2d

if AVAILABLE:
    from scipy._rattle import _c_sigfilt

_LFILTER = Route("signal.lfilter",
                 note="auto-gated to orders 1-10 and at least 1024 samples")
_UPFIRDN = Route("signal.upfirdn")
_SOSFILTFILT = Route("signal.sosfiltfilt")
_SEPFIR2D = Route("signal.sepfir2d")
_SYMIIR1 = Route("signal.symiirorder1")
_SYMIIR2 = Route("signal.symiirorder2")
_CSPLINE1D = Route("signal.cspline1d")
_QSPLINE1D = Route("signal.qspline1d")
_CSPLINE1D_EVAL = Route("signal.cspline1d_eval")
_QSPLINE1D_EVAL = Route("signal.qspline1d_eval")
_CSPLINE2D = Route("signal.cspline2d")
_QSPLINE2D = Route("signal.qspline2d")
_GAUSS_SPLINE = Route(
    "signal.gauss_spline",
    default=False,
    note="NumPy vectorized exp beats scalar Rust exp at large sizes (256: 2.05x, 65536: 0.45x)",
)

_PADTYPE_MAP = {"odd": 0, "even": 1, "constant": 2, None: 3}


def _is_real_scalar(v):
    return isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool)


def _linear_filter(b, a, x, axis=-1, zi=None):
    if _LFILTER.on:
        res = _try_linear_filter(b, a, x, axis, zi)
        if res is not None:
            _LFILTER.hits += 1
            return res
    if zi is None:
        return _sigtools._linear_filter(b, a, x, axis)
    return _sigtools._linear_filter(b, a, x, axis, zi)


def _try_linear_filter(b, a, x, axis, zi):
    b_arr = np.asarray(b)
    a_arr = np.asarray(a)
    x_arr = np.asarray(x)
    if b_arr.ndim != 1 or a_arr.ndim != 1 or x_arr.ndim == 0 or x_arr.size == 0:
        return None
    if b_arr.dtype.kind not in "biuf" or a_arr.dtype.kind not in "biuf":
        return None
    if x_arr.dtype.char not in "fd" or not x_arr.dtype.isnative:
        return None
    if axis < -x_arr.ndim or axis >= x_arr.ndim:
        return None
    ax = axis + x_arr.ndim if axis < 0 else axis
    n_samples = x_arr.shape[ax]
    if n_samples == 0:
        return None

    inputs = (b_arr, a_arr, x_arr)
    if zi is not None:
        zi_arr = np.asarray(zi)
        if zi_arr.dtype.kind not in "biuf" or zi_arr.ndim != x_arr.ndim:
            return None
        inputs = (b_arr, a_arr, x_arr, zi_arr)

    dtype = np.result_type(*inputs)
    if dtype.char not in "fd" or not dtype.isnative or x_arr.dtype != dtype:
        return None
    nfilt = max(b_arr.size, a_arr.size)
    if nfilt < 2:
        return None
    if get_mode() == "auto" and (nfilt > 11 or x_arr.size < 1024):
        return None

    b_c = np.ascontiguousarray(b_arr, dtype=dtype)
    a_c = np.ascontiguousarray(a_arr, dtype=dtype)
    if a_c[0] == 0:
        return None

    zi_size = nfilt - 1
    out = np.empty(x_arr.shape, dtype=dtype, order="C")
    zf = None
    zi_view = None
    zi_exact_contig = True
    if zi is not None:
        if zi_arr.dtype != dtype or not zi_arr.dtype.isnative:
            return None
        expected_shape = list(x_arr.shape)
        expected_shape[ax] = zi_size
        expected_shape = tuple(expected_shape)
        if zi_arr.shape == expected_shape:
            zi_view = zi_arr
            zi_exact_contig = zi_arr.flags.c_contiguous
        else:
            strides = [0] * zi_arr.ndim
            for k in range(zi_arr.ndim):
                if k == ax and zi_arr.shape[k] == zi_size:
                    strides[k] = zi_arr.strides[k]
                elif k != ax and zi_arr.shape[k] == expected_shape[k]:
                    strides[k] = zi_arr.strides[k]
                elif k != ax and zi_arr.shape[k] == 1:
                    strides[k] = 0
                else:
                    return None
            zi_view = np.lib.stride_tricks.as_strided(zi_arr, expected_shape, strides)
            zi_exact_contig = False
        zf = np.empty(expected_shape, dtype=dtype, order="C")

    if ax == x_arr.ndim - 1 and x_arr.flags.c_contiguous and zi_exact_contig:
        x_2d = x_arr.reshape(-1, n_samples)
        out_2d = out.reshape(-1, n_samples)
        if _c_sigfilt.lfilter_contig(b_c, a_c, x_2d, out_2d, zi_view, zf):
            return out if zi is None else (out, zf)
        return None

    if _c_sigfilt.lfilter_strided(b_c, a_c, x_arr, out, zi_view, zf, ax):
        return out if zi is None else (out, zf)
    return None


def _try_upfirdn(h_orig, h_finite, x_arr, output_shape, up, down, axis, mode, cval, output_type):
    if not _UPFIRDN.on or mode != 0 or not h_finite:
        return None
    if output_type.char not in "fd" or not output_type.isnative:
        return None
    if not _is_real_scalar(cval) or cval != 0:
        return None
    if x_arr.ndim == 0 or x_arr.size == 0 or not h_orig.flags.c_contiguous:
        return None
    len_out = int(output_shape[axis])
    len_x = x_arr.shape[axis]
    if len_x == 0 or len_out <= 0:
        return None
    if get_mode() == "auto":
        n_signals = x_arr.size // len_x
        if not ((up == 1 and down == 1 and len_x >= 128) or (n_signals >= 4 and len_x >= 512)):
            return None
    out = np.empty(output_shape, dtype=output_type, order="C")
    if axis == x_arr.ndim - 1 and x_arr.flags.c_contiguous:
        x_2d = x_arr.reshape(-1, len_x)
        out_2d = out.reshape(-1, len_out)
        if _c_sigfilt.upfirdn_contig(h_orig, x_2d, out_2d, up, down):
            _UPFIRDN.hits += 1
            return out
        return None
    if _c_sigfilt.upfirdn_strided(h_orig, x_arr, out, up, down, axis):
        _UPFIRDN.hits += 1
        return out
    return None


def _try_sosfiltfilt(sos, x, axis, padtype, padlen):
    if not _SOSFILTFILT.on:
        return None
    if sos.dtype.char != "d" or x.dtype.char != "d":
        return None
    if not sos.dtype.isnative or not x.dtype.isnative:
        return None
    if not sos.flags.c_contiguous or not x.flags.c_contiguous:
        return None
    if x.ndim == 0 or x.size == 0 or sos.shape[0] == 0:
        return None
    if padtype not in _PADTYPE_MAP:
        return None
    if axis < -x.ndim or axis >= x.ndim:
        return None
    ax = axis + x.ndim if axis < 0 else axis
    if ax != x.ndim - 1:
        return None
    has_padlen = 0
    padlen_val = 0
    if padlen is not None:
        if isinstance(padlen, bool) or not isinstance(padlen, (int, np.integer)):
            return None
        padlen_val = int(padlen)
        if padlen_val < 0:
            return None
        has_padlen = 1
    out = np.empty(x.shape, dtype=x.dtype, order="C")
    n_samples = x.shape[-1]
    if _c_sigfilt.sosfiltfilt_f64(
        sos, x.reshape(-1, n_samples), out.reshape(-1, n_samples),
        _PADTYPE_MAP[padtype], has_padlen, padlen_val
    ):
        _SOSFILTFILT.hits += 1
        return out
    return None


def sepfir2d(image, hrow, hcol):
    if _SEPFIR2D.on:
        res = _try_sepfir2d(image, hrow, hcol)
        if res is not None:
            _SEPFIR2D.hits += 1
            return res
    return _native_sepfir2d(image, hrow, hcol)


def _try_sepfir2d(image, hrow, hcol):
    a_in = np.asarray(image)
    if a_in.ndim != 2 or a_in.dtype.char != "d" or not a_in.dtype.isnative:
        return None
    if not a_in.flags.c_contiguous or a_in.size == 0:
        return None
    if get_mode() == "auto" and a_in.size < 16384:
        return None
    hr = np.asarray(hrow)
    hc = np.asarray(hcol)
    if hr.ndim != 1 or hc.ndim != 1:
        return None
    if hr.dtype.kind not in "biuf" or hc.dtype.kind not in "biuf":
        return None
    hr_c = np.ascontiguousarray(hr, dtype=np.float64)
    hc_c = np.ascontiguousarray(hc, dtype=np.float64)
    out = np.empty(a_in.shape, dtype=np.float64, order="C")
    if _c_sigfilt.sepfir2d_f64(a_in, out, hr_c, hc_c):
        return out
    return None


def _try_symiirorder1(signal, c0, z1, precision):
    if not _SYMIIR1.on:
        return None
    if signal.dtype.char != "d" or not signal.dtype.isnative or not signal.flags.c_contiguous:
        return None
    if signal.ndim != 2 or signal.size == 0:
        return None
    if not (_is_real_scalar(c0) and _is_real_scalar(z1) and _is_real_scalar(precision)):
        return None
    out = np.empty(signal.shape, dtype=np.float64, order="C")
    if _c_sigfilt.symiirorder1_f64(signal, out, float(c0), float(z1), float(precision)):
        _SYMIIR1.hits += 1
        return out
    return None


def _try_symiirorder2(inp, r, omega, precision):
    if not _SYMIIR2.on:
        return None
    if inp.dtype.char != "d" or not inp.dtype.isnative or not inp.flags.c_contiguous:
        return None
    if inp.ndim != 2 or inp.size == 0:
        return None
    if not (_is_real_scalar(r) and _is_real_scalar(omega) and _is_real_scalar(precision)):
        return None
    out = np.empty(inp.shape, dtype=np.float64, order="C")
    if _c_sigfilt.symiirorder2_f64(inp, out, float(r), float(omega), float(precision)):
        _SYMIIR2.hits += 1
        return out
    return None


def _try_cspline1d(signal, lamb):
    if not _CSPLINE1D.on or not _is_real_scalar(lamb):
        return None
    sig = np.asarray(signal)
    if sig.ndim != 1 or sig.dtype.char != "d" or not sig.dtype.isnative:
        return None
    if not sig.flags.c_contiguous or sig.size < 2:
        return None
    out = np.empty(sig.shape, dtype=np.float64, order="C")
    if _c_sigfilt.cspline1d_f64(sig, float(lamb), out):
        _CSPLINE1D.hits += 1
        return out
    return None


def _try_qspline1d(signal, lamb):
    if not _QSPLINE1D.on or not _is_real_scalar(lamb) or lamb != 0.0:
        return None
    sig = np.asarray(signal)
    if sig.ndim != 1 or sig.dtype.char != "d" or not sig.dtype.isnative:
        return None
    if not sig.flags.c_contiguous or sig.size < 2:
        return None
    out = np.empty(sig.shape, dtype=np.float64, order="C")
    if _c_sigfilt.qspline1d_f64(sig, 0.0, out):
        _QSPLINE1D.hits += 1
        return out
    return None


def _try_cspline1d_eval(cj, newx, dx, x0):
    if not _CSPLINE1D_EVAL.on:
        return None
    if not (_is_real_scalar(dx) and _is_real_scalar(x0)):
        return None
    cj_arr = np.asarray(cj)
    x_arr = np.asarray(newx)
    if cj_arr.ndim != 1 or cj_arr.dtype.char != "d" or not cj_arr.dtype.isnative:
        return None
    if not cj_arr.flags.c_contiguous or cj_arr.size == 0:
        return None
    if x_arr.ndim == 0 or x_arr.dtype.char != "d" or not x_arr.dtype.isnative:
        return None
    if not x_arr.flags.c_contiguous or x_arr.size == 0:
        return None
    out = np.empty(x_arr.shape, dtype=np.float64, order="C")
    if _c_sigfilt.cspline1d_eval_f64(
        cj_arr, x_arr.ravel(), float(dx), float(x0), out.ravel()
    ):
        _CSPLINE1D_EVAL.hits += 1
        return out
    return None


def _try_qspline1d_eval(cj, newx, dx, x0):
    if not _QSPLINE1D_EVAL.on:
        return None
    if not (_is_real_scalar(dx) and _is_real_scalar(x0)):
        return None
    cj_arr = np.asarray(cj)
    x_arr = np.asarray(newx)
    if cj_arr.ndim != 1 or cj_arr.dtype.char != "d" or not cj_arr.dtype.isnative:
        return None
    if not cj_arr.flags.c_contiguous or cj_arr.size == 0:
        return None
    if x_arr.ndim == 0 or x_arr.dtype.char != "d" or not x_arr.dtype.isnative:
        return None
    if not x_arr.flags.c_contiguous or x_arr.size == 0:
        return None
    out = np.empty(x_arr.shape, dtype=np.float64, order="C")
    if _c_sigfilt.qspline1d_eval_f64(
        cj_arr, x_arr.ravel(), float(dx), float(x0), out.ravel()
    ):
        _QSPLINE1D_EVAL.hits += 1
        return out
    return None


def _try_cspline2d(signal, lamb, precision):
    if not _CSPLINE2D.on:
        return None
    if not (_is_real_scalar(lamb) and _is_real_scalar(precision)):
        return None
    sig = np.asarray(signal)
    if sig.ndim != 2 or sig.dtype.char != "d" or not sig.dtype.isnative:
        return None
    if not sig.flags.c_contiguous or sig.size == 0:
        return None
    if get_mode() == "auto" and lamb > 1.0 / 144.0:
        return None
    out = np.empty(sig.shape, dtype=np.float64, order="C")
    if _c_sigfilt.cspline2d_f64(sig, float(lamb), float(precision), out):
        _CSPLINE2D.hits += 1
        return out
    return None


def _try_qspline2d(signal, lamb, precision):
    if not _QSPLINE2D.on:
        return None
    if not (_is_real_scalar(lamb) and _is_real_scalar(precision)):
        return None
    sig = np.asarray(signal)
    if sig.ndim != 2 or sig.dtype.char != "d" or not sig.dtype.isnative:
        return None
    if not sig.flags.c_contiguous or sig.size == 0:
        return None
    out = np.empty(sig.shape, dtype=np.float64, order="C")
    if _c_sigfilt.qspline2d_f64(sig, float(lamb), float(precision), out):
        _QSPLINE2D.hits += 1
        return out
    return None


def _try_gauss_spline(x, n):
    if not _GAUSS_SPLINE.on:
        return None
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 0:
        return None
    x_arr = np.asarray(x)
    if x_arr.ndim == 0 or x_arr.dtype.char != "d" or not x_arr.dtype.isnative:
        return None
    if not x_arr.flags.c_contiguous or x_arr.size == 0:
        return None
    out = np.empty(x_arr.shape, dtype=np.float64, order="C")
    if _c_sigfilt.gauss_spline_f64(x_arr.ravel(), int(n), out.ravel()):
        _GAUSS_SPLINE.hits += 1
        return out
    return None
