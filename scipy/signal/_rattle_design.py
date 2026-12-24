"""Shims for ``design`` kernels, served by ``rattle-signal`` where covered."""
import numpy as np

from scipy._rattle import AVAILABLE, Route, all_finite, get_mode

if AVAILABLE:
    from scipy._rattle import _c_design

_FREQZ = Route("signal.freqz", default=True, note="auto-gated to N <= 2048 (1.12x-2.26x; 0.91x at 4096)")
_FREQZ_SOS = Route("signal.freqz_sos", default=True)
_FREQZ_ZPK = Route("signal.freqz_zpk", default=True, note="auto-gated to N <= 4096 (1.25x-1.84x; 0.99x at 8192)")
_FREQS = Route("signal.freqs", default=True)
_FREQS_ZPK = Route("signal.freqs_zpk", default=True)
_GROUP_DELAY = Route("signal.group_delay", default=True)
_SAVGOL = Route("signal.savgol_filter", default=True)
_CHIRP = Route("signal.chirp", default=False, note="0.89x at 256, 1.14x linear 65536, 0.98x log complex 65536")
_GAUSSPULSE = Route("signal.gausspulse", default=True)
_SAWTOOTH = Route("signal.sawtooth", default=True)
_SQUARE = Route("signal.square", default=True)
_SWEEP_POLY = Route("signal.sweep_poly", default=True)
_DLSIM = Route("signal.dlsim", default=True)
_LSIM = Route("signal.lsim", default=True)
_WHITTAKER = Route("signal.whittaker_henderson", default=False, note="1.03x at 256, 0.97x at 65536 vs LAPACK pbsv")

_SAVGOL_MODES = {
    "interp": 0,
    "mirror": 1,
    "nearest": 2,
    "constant": 3,
    "wrap": 4,
}

_CHIRP_METHODS = {
    "linear": 0, "lin": 0, "li": 0,
    "quadratic": 1, "quad": 1, "q": 1,
    "logarithmic": 2, "log": 2, "lo": 2,
    "hyperbolic": 3, "hyp": 3,
}


def _is_f64_c(a):
    return (isinstance(a, np.ndarray) and a.dtype.char == "d"
            and a.dtype.isnative and a.flags.c_contiguous)


def _split_zpk_1d(z):
    if not (isinstance(z, np.ndarray) and z.ndim == 1 and z.dtype.isnative):
        return None
    if z.dtype.char == "d":
        zr = z if z.flags.c_contiguous else np.ascontiguousarray(z)
        zi = np.zeros(z.shape[0], dtype=np.float64)
        return zr, zi
    if z.dtype.char == "D":
        return (np.ascontiguousarray(z.real, dtype=np.float64),
                np.ascontiguousarray(z.imag, dtype=np.float64))
    return None


def try_freqz(b, a, N, whole, fs):
    if (not _FREQZ.on or N <= 0 or b.ndim != 1 or a.ndim != 1
            or not _is_f64_c(b) or not _is_f64_c(a)):
        return None
    if get_mode() == "auto" and N > 2048:
        return None
    w = np.empty(N, dtype=np.float64)
    h_re = np.empty(N, dtype=np.float64)
    h_im = np.empty(N, dtype=np.float64)
    if _c_design.freqz_f64(b, a, N, whole, float(fs), w, h_re, h_im):
        _FREQZ.hits += 1
        return w, h_re + 1j * h_im
    return None


def try_freqz_sos(sos, N, whole, fs):
    if (not _FREQZ_SOS.on or N <= 0 or sos.ndim != 2 or sos.shape[1] != 6
            or not _is_f64_c(sos)):
        return None
    w = np.empty(N, dtype=np.float64)
    h_re = np.empty(N, dtype=np.float64)
    h_im = np.empty(N, dtype=np.float64)
    if _c_design.sosfreqz_f64(sos, N, whole, float(fs), w, h_re, h_im):
        _FREQZ_SOS.hits += 1
        return w, h_re + 1j * h_im
    return None


def try_freqz_zpk(z, p, k, N, whole, fs):
    if not _FREQZ_ZPK.on or N <= 0:
        return None
    if get_mode() == "auto" and N > 4096:
        return None
    if not (np.ndim(k) == 0 and np.isrealobj(k)):
        return None
    zp = _split_zpk_1d(z)
    pp = _split_zpk_1d(p)
    if zp is None or pp is None:
        return None
    w = np.empty(N, dtype=np.float64)
    h_re = np.empty(N, dtype=np.float64)
    h_im = np.empty(N, dtype=np.float64)
    if _c_design.freqz_zpk_f64(zp[0], zp[1], pp[0], pp[1], float(k),
                               N, whole, float(fs), w, h_re, h_im):
        _FREQZ_ZPK.hits += 1
        return w, h_re + 1j * h_im
    return None


def try_freqs(b, a, w):
    if (not _FREQS.on or not _is_f64_c(b) or not _is_f64_c(a)
            or not _is_f64_c(w) or b.ndim != 1 or a.ndim != 1 or w.ndim != 1):
        return None
    n = w.shape[0]
    if n == 0:
        return None
    h_re = np.empty(n, dtype=np.float64)
    h_im = np.empty(n, dtype=np.float64)
    if _c_design.freqs_f64(b, a, w, h_re, h_im):
        _FREQS.hits += 1
        return w, h_re + 1j * h_im
    return None


def try_freqs_zpk(z, p, k, w):
    if not _FREQS_ZPK.on or not _is_f64_c(w) or w.ndim != 1 or w.shape[0] == 0:
        return None
    if not (np.ndim(k) == 0 and np.isrealobj(k)):
        return None
    zp = _split_zpk_1d(z)
    pp = _split_zpk_1d(p)
    if zp is None or pp is None:
        return None
    n = w.shape[0]
    h_re = np.empty(n, dtype=np.float64)
    h_im = np.empty(n, dtype=np.float64)
    if _c_design.freqs_zpk_f64(zp[0], zp[1], pp[0], pp[1], float(k),
                               w, h_re, h_im):
        _FREQS_ZPK.hits += 1
        return w, h_re + 1j * h_im
    return None


def try_group_delay(b, a, w_or_n, whole, fs):
    if (not _GROUP_DELAY.on or not _is_f64_c(b) or not _is_f64_c(a)
            or b.ndim != 1 or a.ndim != 1):
        return None
    if w_or_n is None or isinstance(w_or_n, (int, np.integer)):
        n = 512 if w_or_n is None else int(w_or_n)
        if n <= 0:
            return None
        w_in = None
    elif _is_f64_c(w_or_n) and w_or_n.ndim == 1 and w_or_n.shape[0] > 0:
        n = w_or_n.shape[0]
        w_in = w_or_n
    else:
        return None
    w_out = np.empty(n, dtype=np.float64)
    gd_out = np.empty(n, dtype=np.float64)
    if _c_design.group_delay_f64(b, a, w_in, n, whole, float(fs), w_out, gd_out):
        _GROUP_DELAY.hits += 1
        return w_out, gd_out
    return None


def try_savgol_filter(x, window_length, polyorder, deriv, delta, axis, mode, cval):
    if (not _SAVGOL.on or not isinstance(x, np.ndarray)
            or x.dtype.char != "d" or not x.dtype.isnative or x.ndim == 0
            or x.size == 0 or not all_finite(x)):
        return None
    mode_code = _SAVGOL_MODES.get(mode)
    if mode_code is None:
        return None
    if (not isinstance(window_length, (int, np.integer))
            or not isinstance(polyorder, (int, np.integer))
            or not isinstance(deriv, (int, np.integer))):
        return None
    if window_length <= 0 or polyorder < 0 or deriv < 0:
        return None
    if not np.isscalar(delta) or not np.isrealobj(delta):
        return None
    if not np.isscalar(cval) or not np.isrealobj(cval):
        return None
    ax = axis % x.ndim
    out = np.empty(x.shape, dtype=np.float64)
    if _c_design.savgol_filter_f64(x, out, ax, int(window_length), int(polyorder),
                                   int(deriv), float(delta), mode_code, float(cval)):
        _SAVGOL.hits += 1
        return out
    return None


def try_chirp(t, f0, t1, f1, method, phi, vertex_zero, is_complex):
    if not _CHIRP.on or not _is_f64_c(t) or t.size == 0:
        return None
    m_code = _CHIRP_METHODS.get(method)
    if m_code is None:
        return None
    if not (np.isscalar(f0) and np.isrealobj(f0)
            and np.isscalar(t1) and np.isrealobj(t1)
            and np.isscalar(f1) and np.isrealobj(f1)
            and np.isscalar(phi) and np.isrealobj(phi)):
        return None
    t_flat = t.ravel()
    n = t_flat.shape[0]
    if is_complex:
        re = np.empty(n, dtype=np.float64)
        im = np.empty(n, dtype=np.float64)
        if _c_design.chirp_complex_f64(t_flat, float(f0), float(t1), float(f1),
                                       m_code, float(phi), bool(vertex_zero), re, im):
            _CHIRP.hits += 1
            return (re + 1j * im).reshape(t.shape)
    else:
        out = np.empty(n, dtype=np.float64)
        if _c_design.chirp_f64(t_flat, float(f0), float(t1), float(f1),
                               m_code, float(phi), bool(vertex_zero), out):
            _CHIRP.hits += 1
            return out.reshape(t.shape)
    return None


def try_gausspulse(t, fc, bw, bwr, retquad, retenv):
    if not _GAUSSPULSE.on or not _is_f64_c(t) or t.size == 0:
        return None
    if not (np.isscalar(fc) and np.isrealobj(fc)
            and np.isscalar(bw) and np.isrealobj(bw)
            and np.isscalar(bwr) and np.isrealobj(bwr)):
        return None
    t_flat = t.ravel()
    n = t_flat.shape[0]
    yi = np.empty(n, dtype=np.float64)
    yq = np.empty(n, dtype=np.float64) if retquad else None
    yenv = np.empty(n, dtype=np.float64) if retenv else None
    if _c_design.gausspulse_f64(t_flat, float(fc), float(bw), float(bwr), yi, yq, yenv):
        _GAUSSPULSE.hits += 1
        yi = yi.reshape(t.shape)
        if not retquad and not retenv:
            return yi
        if not retquad and retenv:
            return yi, yenv.reshape(t.shape)
        if retquad and not retenv:
            return yi, yq.reshape(t.shape)
        return yi, yq.reshape(t.shape), yenv.reshape(t.shape)
    return None


def try_sawtooth(t, width):
    if not _SAWTOOTH.on or not _is_f64_c(t) or t.size == 0:
        return None
    if not (np.ndim(width) == 0 and np.isrealobj(width)):
        return None
    t_flat = t.ravel()
    out = np.empty(t_flat.shape[0], dtype=np.float64)
    if _c_design.sawtooth_f64(t_flat, float(width), out):
        _SAWTOOTH.hits += 1
        return out.reshape(t.shape)
    return None


def try_square(t, duty):
    if not _SQUARE.on or not _is_f64_c(t) or t.size == 0:
        return None
    if not (np.ndim(duty) == 0 and np.isrealobj(duty)):
        return None
    t_flat = t.ravel()
    out = np.empty(t_flat.shape[0], dtype=np.float64)
    if _c_design.square_f64(t_flat, float(duty), out):
        _SQUARE.hits += 1
        return out.reshape(t.shape)
    return None


def try_sweep_poly(t, poly, phi):
    if not _SWEEP_POLY.on or not _is_f64_c(t) or t.size == 0:
        return None
    if not (np.isscalar(phi) and np.isrealobj(phi)):
        return None
    if isinstance(poly, np.poly1d):
        p = np.asarray(poly.coeffs, dtype=np.float64)
    elif isinstance(poly, np.ndarray) and poly.dtype.isnative and np.isrealobj(poly):
        p = np.ascontiguousarray(poly, dtype=np.float64)
    else:
        return None
    if p.ndim != 1 or p.shape[0] == 0:
        return None
    t_flat = t.ravel()
    out = np.empty(t_flat.shape[0], dtype=np.float64)
    if _c_design.sweep_poly_f64(t_flat, p, float(phi), out):
        _SWEEP_POLY.hits += 1
        return out.reshape(t.shape)
    return None


def try_dlsim(a, b, c, d, u, x0):
    if (not _DLSIM.on or not _is_f64_c(a) or not _is_f64_c(b)
            or not _is_f64_c(c) or not _is_f64_c(d) or not _is_f64_c(u)):
        return None
    if a.ndim != 2 or b.ndim != 2 or c.ndim != 2 or d.ndim != 2 or u.ndim != 2:
        return None
    n, m, p = a.shape[0], b.shape[1], c.shape[0]
    n_steps = u.shape[0]
    if n == 0 or m == 0 or p == 0 or n_steps == 0 or u.shape[1] != m:
        return None
    if x0 is not None:
        if not (_is_f64_c(x0) and x0.ndim == 1 and x0.shape[0] == n):
            return None
    y_out = np.empty((n_steps, p), dtype=np.float64)
    x_out = np.empty((n_steps, n), dtype=np.float64)
    if _c_design.dlsim_f64(a, b, c, d, u, x0, y_out, x_out):
        _DLSIM.hits += 1
        return y_out, x_out
    return None


def try_lsim(a, b, c, d, u, t, x0):
    if (not _LSIM.on or not _is_f64_c(a) or not _is_f64_c(b)
            or not _is_f64_c(c) or not _is_f64_c(d) or not _is_f64_c(t)):
        return None
    if a.ndim != 2 or b.ndim != 2 or c.ndim != 2 or d.ndim != 2 or t.ndim != 1:
        return None
    n, m, p = a.shape[0], b.shape[1], c.shape[0]
    n_steps = t.shape[0]
    if n == 0 or m == 0 or p == 0 or n_steps < 2:
        return None
    if u is not None:
        if not (_is_f64_c(u) and u.ndim == 2 and u.shape == (n_steps, m)):
            return None
    if x0 is not None:
        if not (_is_f64_c(x0) and x0.ndim == 1 and x0.shape[0] == n):
            return None
    y_out = np.empty((n_steps, p), dtype=np.float64)
    x_out = np.empty((n_steps, n), dtype=np.float64)
    if _c_design.lsim_f64(a, b, c, d, u, t, x0, y_out, x_out):
        _LSIM.hits += 1
        return y_out, x_out
    return None


def try_whittaker_henderson(y, lamb, order, weights):
    if not _WHITTAKER.on or not _is_f64_c(y) or y.ndim != 1:
        return None
    if not (np.isscalar(lamb) and np.isrealobj(lamb)):
        return None
    if weights is not None:
        if not (_is_f64_c(weights) and weights.shape == y.shape):
            return None
    out = np.empty(y.shape[0], dtype=np.float64)
    if _c_design.whittaker_henderson_f64(y, float(lamb), int(order), weights, out):
        _WHITTAKER.hits += 1
        return out
    return None
