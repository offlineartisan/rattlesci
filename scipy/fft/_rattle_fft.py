"""Drop-in for ``scipy.fft._duccfft.pyduccfft`` and FFTLog hooks served by ``rattle-signal``."""
import math

import numpy as np

from scipy._rattle import AVAILABLE, Route

if AVAILABLE:
    from scipy._rattle import _c_fft

_native = None


def r2r_fftpack(*args, **kwargs):
    return _native.r2r_fftpack(*args, **kwargs)

_FFT = Route(
    "fft.fft",
    default=False,
    note="rust backend: 1.06x (64), 0.80x (1024), 1.17x (65536), 0.88x (1009 prime), "
    "0.42x (3584 7-smooth), 1.26x (f64 1024)",
)
_IFFT = Route(
    "fft.ifft",
    default=False,
    note="rust backend: 1.02x (64), 0.87x (1024), 1.15x (65536)",
)
_FFTN = Route(
    "fft.fftn",
    default=False,
    note="rust backend: 0.49x (64x64), 0.48x (256x256), 0.30x (32x32x32); full-array copy/transpose",
)
_IFFTN = Route(
    "fft.ifftn",
    default=False,
    note="rust backend: 0.51x (64x64), 0.42x (256x256); full-array copy/transpose",
)
_RFFT = Route(
    "fft.rfft",
    default=False,
    note="rust backend: 1.13x (64), 1.08x (1024), 0.94x (16384), 1.61x (65536), "
    "0.51x (1009 prime), 0.14x (1023 odd), 0.10x (3584 7-smooth)",
)
_IHFFT = Route(
    "fft.ihfft",
    default=False,
    note="rust backend: 1.13x (64), 1.09x (1024), 0.94x (16384), 1.60x (65536), "
    "0.52x (1009 prime), 0.14x (1023 odd), 0.11x (3584 7-smooth)",
)
_RFFTN = Route(
    "fft.rfftn",
    default=False,
    note="rust backend: 0.54x (64x64), 0.41x (256x256), 0.40x (32x32x32)",
)
_IHFFTN = Route(
    "fft.ihfftn",
    default=False,
    note="rust backend: 0.50x (256x256)",
)
_IRFFT = Route(
    "fft.irfft",
    default=False,
    note="rust backend: 1.02x (64), 0.51x (1024), 1.02x (65536)",
)
_HFFT = Route(
    "fft.hfft",
    default=False,
    note="rust backend: 0.72x (1024)",
)
_IRFFTN = Route(
    "fft.irfftn",
    default=False,
    note="rust backend: 0.40x (64x64), 0.38x (256x256)",
)
_HFFTN = Route(
    "fft.hfftn",
    default=False,
    note="rust backend: 0.39x (256x256)",
)
_DCT = Route(
    "fft.dct",
    default=False,
    note="rust backend: type 2 1.08x (64), 0.98x (1024), 0.64x (16384), 1.39x (65536), "
    "0.47x (1009 prime), 0.15x (1023 odd), 0.12x (3584 7-smooth); type 4 0.18x (1024)",
)
_DCTN = Route(
    "fft.dctn",
    default=False,
    note="rust backend: 0.59x (64x64), 0.48x (256x256)",
)
_DST = Route(
    "fft.dst",
    default=False,
    note="rust backend: type 2 0.98x (1024), 1.13x (65536)",
)
_DSTN = Route(
    "fft.dstn",
    default=False,
    note="rust backend: 0.37x (64x64)",
)
_FHT = Route(
    "fft.fht",
    default=False,
    note="rust backend: 2.68x (64), 2.12x (128), 1.19x (1024), 0.48x (4096), 0.97x (16384), "
    "0.80x (1009 prime), 0.58x (1023 odd), 0.60x (3584 7-smooth)",
)
_IFHT = Route(
    "fft.ifht",
    default=False,
    note="rust backend: 2.72x (64), 2.27x (128), 1.20x (1024), 0.95x (4096), 0.98x (16384), "
    "0.81x (1009 prime), 0.58x (1023 odd), 0.60x (3584 7-smooth)",
)
_FHTOFFSET = Route(
    "fft.fhtoffset",
    default=False,
    note="rust backend: 0.84x (scalar FFI overhead > SciPy special.loggamma call)",
)


def _norm_axes(axes, ndim):
    if ndim < 1:
        return None
    if axes is None:
        return tuple(range(ndim))
    res = []
    for ax in axes:
        if not isinstance(ax, (int, np.integer)):
            return None
        a = int(ax)
        if a < 0:
            a += ndim
        if a < 0 or a >= ndim:
            return None
        res.append(a)
    if not res or len(set(res)) != len(res):
        return None
    return tuple(res)


def _ok_input(a, chars):
    return (
        isinstance(a, np.ndarray)
        and a.dtype.char in chars
        and a.dtype.isnative
        and a.flags.aligned
        and a.ndim >= 1
        and a.size > 0
    )


def _ok_out(out, shape, char):
    if out is None:
        return True
    return (
        isinstance(out, np.ndarray)
        and out.dtype.char == char
        and out.dtype.isnative
        and out.flags.aligned
        and out.flags.writeable
        and out.shape == shape
    )


def _ok_f64_scalar(v):
    if isinstance(v, (bool, complex, np.complexfloating)):
        return None
    if np.ndim(v) != 0:
        return None
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return None
    return fv if math.isfinite(fv) else None


def c2c(a, axes=None, forward=True, inorm=0, out=None, nthreads=1):
    if nthreads == 1 and inorm in (0, 1, 2) and _ok_input(a, "dD"):
        norm_axes = _norm_axes(axes, a.ndim)
        if norm_axes is not None and _ok_out(out, a.shape, "D"):
            if len(norm_axes) == 1:
                route = _FFT if forward else _IFFT
                if route.on:
                    res = np.empty(a.shape, dtype=np.complex128) if out is None else out
                    if _c_fft.c2c_1d(a, res, norm_axes[0], bool(forward), inorm):
                        route.hits += 1
                        return res
            elif len(norm_axes) == a.ndim and a.flags.c_contiguous:
                route = _FFTN if forward else _IFFTN
                if route.on and (out is None or out.flags.c_contiguous):
                    res = np.empty(a.shape, dtype=np.complex128) if out is None else out
                    if _c_fft.c2c_nd(a, res, bool(forward), inorm):
                        route.hits += 1
                        return res
    return _native.c2c(a, axes, forward, inorm, out, nthreads)


def r2c(a, axes=None, forward=True, inorm=0, out=None, nthreads=1):
    if nthreads == 1 and inorm in (0, 1, 2) and _ok_input(a, "d"):
        norm_axes = _norm_axes(axes, a.ndim)
        if norm_axes is not None:
            last_ax = norm_axes[-1]
            out_shape = list(a.shape)
            out_shape[last_ax] = out_shape[last_ax] // 2 + 1
            out_shape = tuple(out_shape)
            if _ok_out(out, out_shape, "D"):
                if len(norm_axes) == 1:
                    route = _RFFT if forward else _IHFFT
                    if route.on:
                        res = np.empty(out_shape, dtype=np.complex128) if out is None else out
                        if _c_fft.r2c_1d(a, res, last_ax, bool(forward), inorm):
                            route.hits += 1
                            return res
                elif (
                    norm_axes == tuple(range(a.ndim))
                    and a.flags.c_contiguous
                    and (out is None or out.flags.c_contiguous)
                ):
                    route = _RFFTN if forward else _IHFFTN
                    if route.on:
                        res = np.empty(out_shape, dtype=np.complex128) if out is None else out
                        if _c_fft.r2c_nd(a, res, bool(forward), inorm):
                            route.hits += 1
                            return res
    return _native.r2c(a, axes, forward, inorm, out, nthreads)


def c2r(a, axes=None, lastsize=0, forward=True, inorm=0, out=None, nthreads=1):
    if nthreads == 1 and inorm in (0, 1, 2) and _ok_input(a, "D"):
        norm_axes = _norm_axes(axes, a.ndim)
        if norm_axes is not None:
            last_ax = norm_axes[-1]
            ls = 2 * a.shape[last_ax] - 1 if lastsize == 0 else int(lastsize)
            if ls >= 1 and (ls // 2) + 1 == a.shape[last_ax]:
                out_shape = list(a.shape)
                out_shape[last_ax] = ls
                out_shape = tuple(out_shape)
                if _ok_out(out, out_shape, "d"):
                    if len(norm_axes) == 1:
                        route = _HFFT if forward else _IRFFT
                        if route.on:
                            res = np.empty(out_shape, dtype=np.float64) if out is None else out
                            if _c_fft.c2r_1d(a, res, last_ax, ls, bool(forward), inorm):
                                route.hits += 1
                                return res
                    elif (
                        norm_axes == tuple(range(a.ndim))
                        and a.flags.c_contiguous
                        and (out is None or out.flags.c_contiguous)
                    ):
                        route = _HFFTN if forward else _IRFFTN
                        if route.on:
                            res = np.empty(out_shape, dtype=np.float64) if out is None else out
                            if _c_fft.c2r_nd(a, res, ls, bool(forward), inorm):
                                route.hits += 1
                                return res
    return _native.c2r(a, axes, lastsize, forward, inorm, out, nthreads)


def _r2r(is_dst, a, type, axes, inorm, out, nthreads, ortho):
    if (
        ortho is None
        and nthreads == 1
        and type in (1, 2, 3, 4)
        and inorm in (0, 1, 2)
        and _ok_input(a, "d")
    ):
        norm_axes = _norm_axes(axes, a.ndim)
        if norm_axes is not None and _ok_out(out, a.shape, "d"):
            if len(norm_axes) == 1:
                route = _DST if is_dst else _DCT
                if route.on:
                    res = np.empty(a.shape, dtype=np.float64) if out is None else out
                    if _c_fft.r2r_1d(a, res, norm_axes[0], is_dst, type, inorm):
                        route.hits += 1
                        return res
            elif len(norm_axes) == a.ndim and a.flags.c_contiguous:
                route = _DSTN if is_dst else _DCTN
                if route.on and (out is None or out.flags.c_contiguous):
                    res = np.empty(a.shape, dtype=np.float64) if out is None else out
                    if _c_fft.r2r_nd(a, res, is_dst, type, inorm):
                        route.hits += 1
                        return res
    native_fn = _native.dst if is_dst else _native.dct
    return native_fn(a, type, axes, inorm, out, nthreads, ortho)


def dct(a, type, axes=None, inorm=0, out=None, nthreads=1, ortho=None):
    return _r2r(False, a, type, axes, inorm, out, nthreads, ortho)


def dst(a, type, axes=None, inorm=0, out=None, nthreads=1, ortho=None):
    return _r2r(True, a, type, axes, inorm, out, nthreads, ortho)


def try_fht(a, dln, mu, offset, bias, inverse):
    route = _IFHT if inverse else _FHT
    if not route.on or not _ok_input(a, "d"):
        return None
    fdln = _ok_f64_scalar(dln)
    fmu = _ok_f64_scalar(mu)
    foffset = _ok_f64_scalar(offset)
    fbias = _ok_f64_scalar(bias)
    if fdln is None or fdln == 0.0 or fmu is None or foffset is None or fbias is None:
        return None
    res = np.empty(a.shape, dtype=np.float64)
    if _c_fft.fht(a, res, a.ndim - 1, fdln, fmu, foffset, fbias, bool(inverse)):
        route.hits += 1
        return res
    return None


def try_fhtoffset(dln, mu, initial, bias):
    if not _FHTOFFSET.on:
        return None
    fdln = _ok_f64_scalar(dln)
    fmu = _ok_f64_scalar(mu)
    finitial = _ok_f64_scalar(initial)
    fbias = _ok_f64_scalar(bias)
    if fdln is None or fdln == 0.0 or fmu is None or finitial is None or fbias is None:
        return None
    val = _c_fft.fhtoffset(fdln, fmu, finitial, fbias)
    if val is not None:
        _FHTOFFSET.hits += 1
        return np.float64(val)
    return None


from ._duccfft import pyduccfft as _native  # noqa: E402
good_size = _native.good_size
prev_good_size = _native.prev_good_size
