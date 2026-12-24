"""Routing shim for ``scipy.ndimage._filters`` and ``scipy.ndimage._fourier``.

Each function returns True when ``rattle-signal`` served the call and wrote ``output``,
or False when it declined without touching ``output``.
"""
import numpy as np

from scipy._rattle import AVAILABLE, Route, get_mode

if AVAILABLE:
    from scipy._rattle import _c_ndfilters

_F64 = np.dtype(np.float64)
_C128 = np.dtype(np.complex128)

_MODE_CODES = {
    "nearest": 0,
    "wrap": 1,
    "reflect": 2,
    "mirror": 3,
    "constant": 4,
}

_CORRELATE1D = Route(
    "ndimage.correlate1d", default=False,
    note="pure-Rust backend mixed vs SciPy (w=5 128: 0.90x, w=5 65536: 1.06x, w=15 65536: 0.94x, w=5 512x512: 0.97x)")
_CORRELATE2D = Route(
    "ndimage.correlate", default=False,
    note="3x3 512x512 regresses (3x3 64x64: 1.98x, 3x3 512x512: 0.66x, 5x5 512x512: 1.08x)")
_GAUSSIAN1D = Route("ndimage.gaussian_filter1d", default=True)
_GAUSSIAN2D = Route("ndimage.gaussian_filter2d", default=True)
_GAUSSIAN3D = Route("ndimage.gaussian_filter3d", default=True)
_UNIFORM1D = Route("ndimage.uniform_filter1d", default=True)
_UNIFORM2D = Route("ndimage.uniform_filter2d", default=True)
_UNIFORM3D = Route("ndimage.uniform_filter3d", default=True)
_SOBEL2D = Route("ndimage.sobel2d", default=True)
_PREWITT2D = Route("ndimage.prewitt2d", default=True)
_LAPLACE2D = Route("ndimage.laplace2d", default=True)
_GAUSS_LAPLACE = Route("ndimage.gaussian_laplace", default=True)
_GAUSS_GRAD_MAG = Route("ndimage.gaussian_gradient_magnitude", default=True)

_MIN1D = Route("ndimage.minimum_filter1d", default=True)
_MAX1D = Route("ndimage.maximum_filter1d", default=True)
_MIN2D = Route("ndimage.minimum_filter2d", default=True)
_MAX2D = Route("ndimage.maximum_filter2d", default=True)
_MEDIAN = Route("ndimage.median_filter", default=True)
_PERCENTILE = Route(
    "ndimage.percentile_filter", default=False,
    note="1D sz=7 65536: 0.69x vs SciPy _rank_filter_1d")
_RANK = Route("ndimage.rank_filter", default=True)

_FOURIER_SHIFT = Route("ndimage.fourier_shift", default=True)
_FOURIER_GAUSSIAN = Route("ndimage.fourier_gaussian", default=True)
_FOURIER_UNIFORM = Route("ndimage.fourier_uniform", default=True)
_FOURIER_ELLIPSOID = Route("ndimage.fourier_ellipsoid", default=True)


def _is_f64_pair(inp, out):
    return (inp.dtype == _F64 and out.dtype == _F64
            and inp.dtype.isnative and out.dtype.isnative
            and inp.shape == out.shape and inp.size > 0
            and out.flags.writeable)


def _is_f64_contig_pair(inp, out):
    return (_is_f64_pair(inp, out)
            and inp.flags.c_contiguous and out.flags.c_contiguous)


def _is_c128_contig_pair(inp, out):
    return (inp.dtype == _C128 and out.dtype == _C128
            and inp.dtype.isnative and out.dtype.isnative
            and inp.shape == out.shape and inp.size > 0
            and inp.flags.c_contiguous and out.flags.c_contiguous
            and out.flags.writeable)


def _mode_code(mode):
    if isinstance(mode, str):
        return _MODE_CODES.get(mode)
    return None


def _try_correlate1d(inp, weights, axis, out, mode, cval, origin):
    if (not _CORRELATE1D.on or mode not in (0, 1, 2, 3, 4)
            or inp.ndim == 0 or not _is_f64_pair(inp, out)):
        return False
    if (weights.dtype != _F64 or not weights.dtype.isnative
            or not weights.flags.c_contiguous):
        return False
    if _c_ndfilters.correlate1d_f64(inp, weights, axis, out, mode, float(cval),
                                    int(origin)):
        _CORRELATE1D.hits += 1
        return True
    return False


def _try_correlate_or_convolve_2d(inp, weights, out, mode, cval, origins, convolution):
    if (not _CORRELATE2D.on or inp.ndim != 2 or weights.ndim != 2
            or mode not in (0, 1, 2, 3, 4)
            or not _is_f64_contig_pair(inp, out)):
        return False
    if (weights.dtype != _F64 or not weights.dtype.isnative
            or not weights.flags.c_contiguous):
        return False
    fn = _c_ndfilters.convolve_2d_f64 if convolution else _c_ndfilters.correlate_2d_f64
    if fn(inp, out, weights, mode, float(cval), int(origins[0]), int(origins[1])):
        _CORRELATE2D.hits += 1
        return True
    return False


def _try_gaussian_filter1d(inp, out, sigma, axis, order, mode, cval, truncate, radius):
    if (not _GAUSSIAN1D.on or order < 0
            or inp.ndim == 0 or not _is_f64_pair(inp, out)):
        return False
    code = _mode_code(mode)
    if code is None:
        return False
    has_radius = 1 if radius is not None else 0
    rad = int(radius) if radius is not None else 0
    if _c_ndfilters.gaussian_filter1d_f64(inp, out, float(sigma), int(order),
                                          axis, code, float(cval),
                                          float(truncate), has_radius, rad):
        _GAUSSIAN1D.hits += 1
        return True
    return False


def _try_gaussian_filter_nd(inp, out, sigmas, orders, modes, radiuses, cval, truncate, axes):
    ndim = inp.ndim
    if ndim not in (2, 3) or not _is_f64_contig_pair(inp, out):
        return False
    if axes != tuple(range(ndim)):
        return False
    if any(o != 0 for o in orders) or any(r is not None for r in radiuses):
        return False
    if not isinstance(modes[0], str) or any(m != modes[0] for m in modes):
        return False
    code = _mode_code(modes[0])
    if code is None:
        return False
    if ndim == 2:
        if not _GAUSSIAN2D.on:
            return False
        if _c_ndfilters.gaussian_filter2d_f64(inp, out, float(sigmas[0]), float(sigmas[1]),
                                              code, float(cval), float(truncate)):
            _GAUSSIAN2D.hits += 1
            return True
        return False
    if not _GAUSSIAN3D.on:
        return False
    if _c_ndfilters.gaussian_filter3d_f64(inp, out, float(sigmas[0]), float(sigmas[1]),
                                          float(sigmas[2]), code, float(cval),
                                          float(truncate)):
        _GAUSSIAN3D.hits += 1
        return True
    return False


def _try_uniform_filter1d(inp, size, axis, out, mode, cval, origin):
    if (not _UNIFORM1D.on or mode not in (0, 1, 2, 3, 4)
            or inp.ndim == 0 or size < 1 or not _is_f64_pair(inp, out)):
        return False
    if get_mode() == "auto" and inp.size < 1024:
        return False
    if _c_ndfilters.uniform_filter1d_f64(inp, int(size), axis, out, mode,
                                         float(cval), int(origin)):
        _UNIFORM1D.hits += 1
        return True
    return False


def _try_uniform_filter_nd(inp, out, sizes, origins, modes, cval, axes):
    ndim = inp.ndim
    if ndim not in (2, 3) or not _is_f64_contig_pair(inp, out):
        return False
    if axes != tuple(range(ndim)) or any(o != 0 for o in origins):
        return False
    if not isinstance(modes[0], str) or any(m != modes[0] for m in modes):
        return False
    code = _mode_code(modes[0])
    if code is None:
        return False
    isizes = tuple(int(s) for s in sizes)
    if any(s < 1 for s in isizes):
        return False
    if ndim == 2:
        if not _UNIFORM2D.on:
            return False
        if _c_ndfilters.uniform_filter2d_f64(inp, out, isizes[0], isizes[1],
                                             code, float(cval)):
            _UNIFORM2D.hits += 1
            return True
        return False
    if not _UNIFORM3D.on:
        return False
    if _c_ndfilters.uniform_filter3d_f64(inp, out, isizes[0], isizes[1], isizes[2],
                                         code, float(cval)):
        _UNIFORM3D.hits += 1
        return True
    return False


def _try_sobel2d(inp, axis, out, mode, cval):
    if (not _SOBEL2D.on or inp.ndim != 2 or axis not in (0, 1)
            or not _is_f64_contig_pair(inp, out)):
        return False
    code = _mode_code(mode)
    if code is None or (code == 4 and cval != 0.0):
        return False
    if _c_ndfilters.sobel_2d_f64(inp, out, axis, code, float(cval)):
        _SOBEL2D.hits += 1
        return True
    return False


def _try_prewitt2d(inp, axis, out, mode, cval):
    if (not _PREWITT2D.on or inp.ndim != 2 or axis not in (0, 1)
            or not _is_f64_contig_pair(inp, out)):
        return False
    code = _mode_code(mode)
    if code is None or (code == 4 and cval != 0.0):
        return False
    if _c_ndfilters.prewitt_2d_f64(inp, out, axis, code, float(cval)):
        _PREWITT2D.hits += 1
        return True
    return False


def _in_place(inp, out):
    """Whether SciPy would read input that it has already overwritten.

    Its filters that sum a derivative along each axis do so when the output is the input, and the
    result differs from the one with a separate output.
    """
    return np.may_share_memory(inp, out)


def _try_laplace2d(inp, out, mode, cval, axes):
    if (not _LAPLACE2D.on or inp.ndim != 2
            or (axes is not None and axes != (0, 1))
            or not _is_f64_contig_pair(inp, out) or _in_place(inp, out)):
        return False
    code = _mode_code(mode)
    if code is None:
        return False
    if _c_ndfilters.laplace_2d_f64(inp, out, code, float(cval)):
        _LAPLACE2D.hits += 1
        return True
    return False


def _try_gaussian_laplace(inp, out, sigmas, mode, cval, axes, kwargs):
    ndim = inp.ndim
    if (not _GAUSS_LAPLACE.on or ndim not in (1, 2, 3)
            or axes != tuple(range(ndim))
            or not _is_f64_contig_pair(inp, out) or _in_place(inp, out)):
        return False
    if not set(kwargs).issubset({"truncate"}):
        return False
    truncate = float(kwargs.get("truncate", 4.0))
    code = _mode_code(mode)
    if code is None:
        return False
    if ndim == 1:
        ok = _c_ndfilters.gaussian_laplace_1d_f64(inp, out, float(sigmas[0]),
                                                  code, float(cval), truncate)
    elif ndim == 2:
        ok = _c_ndfilters.gaussian_laplace_2d_f64(inp, out, float(sigmas[0]),
                                                  float(sigmas[1]), code,
                                                  float(cval), truncate)
    else:
        ok = _c_ndfilters.gaussian_laplace_3d_f64(inp, out, float(sigmas[0]),
                                                  float(sigmas[1]), float(sigmas[2]),
                                                  code, float(cval), truncate)
    if ok:
        _GAUSS_LAPLACE.hits += 1
        return True
    return False


def _try_gaussian_gradient_magnitude(inp, out, sigmas, mode, cval, axes, kwargs):
    ndim = inp.ndim
    if (not _GAUSS_GRAD_MAG.on or ndim not in (1, 2, 3)
            or axes != tuple(range(ndim))
            or not _is_f64_contig_pair(inp, out) or _in_place(inp, out)):
        return False
    if not set(kwargs).issubset({"truncate"}):
        return False
    truncate = float(kwargs.get("truncate", 4.0))
    code = _mode_code(mode)
    if code is None:
        return False
    if ndim == 1:
        ok = _c_ndfilters.gaussian_gradient_magnitude_1d_f64(
            inp, out, float(sigmas[0]), code, float(cval), truncate)
    elif ndim == 2:
        ok = _c_ndfilters.gaussian_gradient_magnitude_2d_f64(
            inp, out, float(sigmas[0]), float(sigmas[1]), code, float(cval), truncate)
    else:
        ok = _c_ndfilters.gaussian_gradient_magnitude_3d_f64(
            inp, out, float(sigmas[0]), float(sigmas[1]), float(sigmas[2]),
            code, float(cval), truncate)
    if ok:
        _GAUSS_GRAD_MAG.hits += 1
        return True
    return False


def _try_minmax1d(inp, size, axis, out, mode, cval, origin, minimum):
    route = _MIN1D if minimum else _MAX1D
    if (not route.on or origin != 0 or mode not in (0, 1, 2, 3, 4)
            or inp.ndim == 0 or size < 1 or not _is_f64_pair(inp, out)):
        return False
    if get_mode() == "auto" and inp.size < 1024:
        return False
    fn = (_c_ndfilters.minimum_filter1d_f64 if minimum
          else _c_ndfilters.maximum_filter1d_f64)
    if fn(inp, int(size), axis, out, mode, float(cval)):
        route.hits += 1
        return True
    return False


def _try_minmax2d(inp, out, sizes, origins, modes, cval, axes, minimum):
    route = _MIN2D if minimum else _MAX2D
    if (not route.on or inp.ndim != 2 or axes != (0, 1)
            or any(o != 0 for o in origins)
            or not _is_f64_contig_pair(inp, out)):
        return False
    if not isinstance(modes[0], str) or any(m != modes[0] for m in modes):
        return False
    code = _mode_code(modes[0])
    if code is None:
        return False
    sr, sc = int(sizes[0]), int(sizes[1])
    if sr < 1 or sc < 1:
        return False
    fn = (_c_ndfilters.minimum_filter2d_f64 if minimum
          else _c_ndfilters.maximum_filter2d_f64)
    if fn(inp, out, sr, sc, code, float(cval)):
        route.hits += 1
        return True
    return False


def _try_median(inp, out, footprint, origins, mode, cval):
    ndim = inp.ndim
    if (not _MEDIAN.on or ndim not in (1, 2)
            or any(o != 0 for o in origins)
            or not _is_f64_contig_pair(inp, out)):
        return False
    if get_mode() == "auto" and ndim != 2:
        return False
    code = _mode_code(mode)
    if code is None or not footprint.all():
        return False
    if ndim == 1:
        ok = _c_ndfilters.median_filter1d_f64(inp, out, int(footprint.shape[0]),
                                              code, float(cval))
    else:
        ok = _c_ndfilters.median_filter2d_f64(inp, out, int(footprint.shape[0]),
                                              int(footprint.shape[1]), code, float(cval))
    if ok:
        _MEDIAN.hits += 1
        return True
    return False


def _try_percentile1d(inp, out, percentile, footprint, origins, mode, cval):
    if (not _PERCENTILE.on or inp.ndim != 1 or origins[0] != 0
            or not _is_f64_contig_pair(inp, out)):
        return False
    code = _mode_code(mode)
    if code is None or not footprint.all():
        return False
    if _c_ndfilters.percentile_filter1d_f64(inp, out, float(percentile),
                                            int(footprint.shape[0]), code, float(cval)):
        _PERCENTILE.hits += 1
        return True
    return False


def _try_rank(inp, out, rank, footprint, origins, mode, cval):
    ndim = inp.ndim
    if (not _RANK.on or ndim not in (1, 2)
            or any(o != 0 for o in origins)
            or not _is_f64_contig_pair(inp, out)):
        return False
    if get_mode() == "auto" and ndim != 2:
        return False
    code = _mode_code(mode)
    if code is None or not footprint.all():
        return False
    if ndim == 1:
        ok = _c_ndfilters.rank_filter1d_f64(inp, out, int(rank),
                                            int(footprint.shape[0]), code, float(cval))
    else:
        ok = _c_ndfilters.rank_filter2d_f64(inp, out, int(rank),
                                            int(footprint.shape[0]),
                                            int(footprint.shape[1]), code, float(cval))
    if ok:
        _RANK.hits += 1
        return True
    return False


def _try_fourier_shift(inp, out, shifts, n, axis):
    ndim = inp.ndim
    if (not _FOURIER_SHIFT.on or ndim not in (1, 2) or n >= 0
            or not _is_c128_contig_pair(inp, out)):
        return False
    if get_mode() == "auto" and ndim != 2:
        return False
    if ndim == 1:
        ok = _c_ndfilters.fourier_shift_1d_f64(inp, out, float(shifts[0]))
    else:
        ok = _c_ndfilters.fourier_shift_2d_f64(inp, out, float(shifts[0]), float(shifts[1]))
    if ok:
        _FOURIER_SHIFT.hits += 1
        return True
    return False


def _try_fourier_gaussian(inp, out, sigmas, n, axis):
    ndim = inp.ndim
    if (not _FOURIER_GAUSSIAN.on or ndim not in (1, 2) or n == 0
            or (n > 0 and axis != ndim - 1)
            or not _is_c128_contig_pair(inp, out)):
        return False
    if get_mode() == "auto" and ndim != 2:
        return False
    if ndim == 1:
        ok = _c_ndfilters.fourier_gaussian_1d_f64(inp, out, float(sigmas[0]), int(n))
    else:
        ok = _c_ndfilters.fourier_gaussian_2d_f64(inp, out, float(sigmas[0]),
                                                  float(sigmas[1]), int(n))
    if ok:
        _FOURIER_GAUSSIAN.hits += 1
        return True
    return False


def _try_fourier_uniform(inp, out, sizes, n, axis):
    ndim = inp.ndim
    if (not _FOURIER_UNIFORM.on or ndim not in (1, 2) or n == 0
            or (n > 0 and axis != ndim - 1)
            or not _is_c128_contig_pair(inp, out)):
        return False
    if get_mode() == "auto" and ndim != 2:
        return False
    if ndim == 1:
        ok = _c_ndfilters.fourier_uniform_1d_f64(inp, out, float(sizes[0]), int(n))
    else:
        ok = _c_ndfilters.fourier_uniform_2d_f64(inp, out, float(sizes[0]),
                                                 float(sizes[1]), int(n))
    if ok:
        _FOURIER_UNIFORM.hits += 1
        return True
    return False


def _try_fourier_ellipsoid(inp, out, sizes, n, axis):
    if (not _FOURIER_ELLIPSOID.on or inp.ndim != 2 or n == 0
            or (n > 0 and axis != 1)
            or not _is_c128_contig_pair(inp, out)):
        return False
    if _c_ndfilters.fourier_ellipsoid_2d_f64(inp, out, float(sizes[0]),
                                             float(sizes[1]), int(n)):
        _FOURIER_ELLIPSOID.hits += 1
        return True
    return False
