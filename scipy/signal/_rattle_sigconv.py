"""Shims for ``sigconv`` kernels, served by ``rattle-signal`` where covered."""
import math
import warnings

import numpy as np

from scipy._rattle import AVAILABLE, Route, all_finite, get_mode
from .windows import get_window as _get_window

if AVAILABLE:
    from scipy._rattle import _c_sigconv

_CONVOLVE2D = Route("signal.convolve2d")
_CORRELATE2D = Route("signal.correlate2d")
_CONVOLVE1D = Route("signal.convolve")
_CORRELATE1D = Route("signal.correlate")
_FFTCONVOLVE = Route("signal.fftconvolve")
_OACONVOLVE = Route("signal.oaconvolve")
_DETREND = Route("signal.detrend")
_HILBERT = Route("signal.hilbert")
_HILBERT2 = Route(
    "signal.hilbert2",
    default=False,
    note="256x256: 0.52x (scipy.fft 2D beats pure-Rust fft2)",
)
_ENVELOPE = Route(
    "signal.envelope",
    default=False,
    note="4096: 1.09x, 65536: 0.97x (slight regression at large N)",
)
_RESAMPLE = Route("signal.resample")
_WIENER = Route("signal.wiener")
_MEDFILT = Route(
    "signal.medfilt",
    default=False,
    note="1d 16384 k=5: 0.59x (ndimage C rank_filter is faster)",
)
_MEDFILT2D = Route("signal.medfilt2d")
_DECONVOLVE = Route("signal.deconvolve")
_FILTFILT = Route("signal.filtfilt")
_CZT = Route("signal.czt")
_ZOOM_FFT = Route(
    "signal.zoom_fft",
    default=False,
    note="4096->1024: 0.96x (slower than SciPy FFT backend)",
)
_WELCH = Route("signal.welch")
_CSD = Route("signal.csd")
_COHERENCE = Route("signal.coherence")
_SPECTROGRAM = Route(
    "signal.spectrogram",
    default=False,
    note="65536 n=512: 0.96x (slightly slower than SciPy _spectral_helper)",
)
_STFT = Route(
    "signal.stft",
    default=False,
    note="65536 n=512: 0.67x (slower than SciPy _spectral_helper)",
)
_ISTFT = Route("signal.istft")
_MAX_LEN_SEQ = Route("signal.max_len_seq")
_ARGREL = Route("signal.argrel")
_FIND_PEAKS_CWT = Route("signal.find_peaks_cwt")

_MODE_MAP = {"full": 0, "same": 1, "valid": 2}
_METHOD_MAP = {"auto": 0, "direct": 1, "fft": 2}
_BOUNDARY_MAP = {
    "fill": 0,
    "symm": 1,
    "symmetric": 1,
    "wrap": 2,
    "circular": 2,
}
_PADTYPE_MAP = {"odd": 0, "even": 1, "constant": 2, None: 3}
_DETREND_MAP = {
    False: 0,
    None: 0,
    "constant": 1,
    "c": 1,
    "linear": 2,
    "l": 2,
}
_SCALING_MAP = {"density": 0, "spectrum": 1}

_WIN_NO_PARAM = {
    "boxcar": 0,
    "rect": 0,
    "rectangular": 0,
    "hann": 1,
    "hanning": 1,
    "hamming": 2,
    "blackman": 3,
    "blackmanharris": 4,
    "bartlett": 5,
    "flattop": 6,
    "triang": 10,
    "parzen": 11,
    "bohman": 12,
    "barthann": 13,
    "nuttall": 14,
    "cosine": 15,
    "lanczos": 17,
}
_WIN_ONE_PARAM = {
    "kaiser": 7,
    "tukey": 8,
    "gaussian": 9,
    "general_hamming": 16,
}


def _is_real_scalar(v):
    return isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool)


def _is_strict_int(v):
    return isinstance(v, (int, np.integer)) and not isinstance(v, bool)


def _is_native_f64_contig(a):
    return (
        type(a) is np.ndarray
        and a.dtype.char == "d"
        and a.dtype.isnative
        and a.flags.c_contiguous
    )


def _is_native_real_contig(a):
    return (
        type(a) is np.ndarray
        and a.dtype.char in "fd"
        and a.dtype.isnative
        and a.flags.c_contiguous
    )


def _parse_window(window):
    if isinstance(window, str):
        name = window[:-9] if window.endswith("_periodic") else window
        if name.endswith("_symmetric"):
            return None
        wid = _WIN_NO_PARAM.get(name)
        if wid is not None:
            return wid, 0.0
        if name == "tukey":
            return 8, 0.5
        return None
    if isinstance(window, tuple) and len(window) == 2 and isinstance(window[0], str):
        raw_name, p1 = window
        name = raw_name[:-9] if raw_name.endswith("_periodic") else raw_name
        if name.endswith("_symmetric"):
            return None
        wid = _WIN_ONE_PARAM.get(name)
        if wid is not None and _is_real_scalar(p1):
            p1f = float(p1)
            if math.isfinite(p1f):
                return wid, p1f
    return None


def _conv1d_out_len(n1, n2, mode_id):
    if mode_id == 0:
        return n1 + n2 - 1
    if mode_id == 1:
        return n1
    return abs(n1 - n2) + 1


def _try_convolve2d(in1, in2, mode, boundary, fillvalue, is_convolve):
    route = _CONVOLVE2D if is_convolve else _CORRELATE2D
    if not route.on:
        return None
    if mode not in _MODE_MAP or boundary not in _BOUNDARY_MAP:
        return None
    if not _is_real_scalar(fillvalue):
        return None
    if not (_is_native_real_contig(in1) and _is_native_real_contig(in2)):
        return None
    if in1.dtype != in2.dtype or in1.ndim != 2 or in2.ndim != 2:
        return None
    if in1.size == 0 or in2.size == 0:
        return None
    h, w = in1.shape
    kh, kw = in2.shape
    mode_id = _MODE_MAP[mode]
    b_id = _BOUNDARY_MAP[boundary]
    if mode_id == 0:
        out_shape = (h + kh - 1, w + kw - 1)
    elif mode_id == 1:
        out_shape = (h, w)
    else:
        if h < kh or w < kw:
            return None
        out_shape = (h - kh + 1, w - kw + 1)
    out = np.empty(out_shape, dtype=in1.dtype, order="C")
    if _c_sigconv.convolve2d(in1, in2, 1 if is_convolve else 0, mode_id, b_id,
                             float(fillvalue), out):
        route.hits += 1
        return out
    return None


def _try_convolve_1d(in1, in2, mode, method, is_convolve):
    route = _CONVOLVE1D if is_convolve else _CORRELATE1D
    if not route.on:
        return None
    if mode not in _MODE_MAP or method not in _METHOD_MAP:
        return None
    if not (_is_native_f64_contig(in1) and _is_native_f64_contig(in2)):
        return None
    if in1.ndim != 1 or in2.ndim != 1 or in1.size == 0 or in2.size == 0:
        return None
    if get_mode() == "auto":
        n_short = min(in1.shape[0], in2.shape[0])
        n_long = max(in1.shape[0], in2.shape[0])
        if n_short * 32 < n_long:
            return None
        if not is_convolve and (n_short < 15 or n_long < 128):
            return None
    mode_id = _MODE_MAP[mode]
    method_id = _METHOD_MAP[method]
    out_len = _conv1d_out_len(in1.shape[0], in2.shape[0], mode_id)
    out = np.empty(out_len, dtype=np.float64, order="C")
    fn = _c_sigconv.convolve_1d_f64 if is_convolve else _c_sigconv.correlate_1d_f64
    if fn(in1, in2, mode_id, method_id, out):
        if is_convolve and method == "fft" and (math.isnan(out[0]) or math.isinf(out[0])):
            warnings.warn(
                "Use of fft convolution on input with NAN or inf"
                " results in NAN or inf output. Consider using"
                " method='direct' instead.",
                category=RuntimeWarning,
                stacklevel=3,
            )
        route.hits += 1
        return out
    return None


def _try_fftconvolve(in1, in2, mode, axes):
    if not _FFTCONVOLVE.on or axes is not None or mode not in _MODE_MAP:
        return None
    if not (_is_native_f64_contig(in1) and _is_native_f64_contig(in2)):
        return None
    if in1.ndim != in2.ndim or in1.size == 0 or in2.size == 0:
        return None
    if get_mode() == "auto" and in1.ndim != 1:
        return None
    mode_id = _MODE_MAP[mode]
    if in1.ndim == 1:
        out_len = _conv1d_out_len(in1.shape[0], in2.shape[0], mode_id)
        out = np.empty(out_len, dtype=np.float64, order="C")
        if _c_sigconv.fftconvolve_1d_f64(in1, in2, mode_id, out):
            _FFTCONVOLVE.hits += 1
            return out
        return None
    if in1.ndim == 2:
        ah, aw = in1.shape
        bh, bw = in2.shape
        if mode_id == 0:
            out_shape = (ah + bh - 1, aw + bw - 1)
        elif mode_id == 1:
            out_shape = (ah, aw)
        else:
            ok1 = ah >= bh and aw >= bw
            ok2 = bh >= ah and bw >= aw
            if not (ok1 or ok2):
                return None
            out_shape = (abs(ah - bh) + 1, abs(aw - bw) + 1)
        out = np.empty(out_shape, dtype=np.float64, order="C")
        if _c_sigconv.fftconvolve_2d_f64(in1, in2, mode_id, out):
            _FFTCONVOLVE.hits += 1
            return out
        return None
    return None


def _try_oaconvolve(in1, in2, mode, axes):
    if not _OACONVOLVE.on or axes is not None or mode not in _MODE_MAP:
        return None
    if not (_is_native_f64_contig(in1) and _is_native_f64_contig(in2)):
        return None
    if in1.ndim != 1 or in2.ndim != 1 or in1.size == 0 or in2.size == 0:
        return None
    if get_mode() == "auto":
        n_short = min(in1.shape[0], in2.shape[0])
        n_long = max(in1.shape[0], in2.shape[0])
        if n_short * 32 < n_long:
            return None
    mode_id = _MODE_MAP[mode]
    out_len = _conv1d_out_len(in1.shape[0], in2.shape[0], mode_id)
    out = np.empty(out_len, dtype=np.float64, order="C")
    if _c_sigconv.oaconvolve_1d_f64(in1, in2, mode_id, out):
        _OACONVOLVE.hits += 1
        return out
    return None


def _try_detrend(data, axis, dtype_name, bp, overwrite_data):
    if not _DETREND.on or overwrite_data:
        return None
    if not (type(data) is np.ndarray and data.dtype.char == "d" and data.dtype.isnative):
        return None
    if data.ndim == 0 or data.size == 0:
        return None
    if not _is_strict_int(axis) or axis < -data.ndim or axis >= data.ndim:
        return None
    if not (_is_strict_int(bp) and bp == 0):
        if isinstance(bp, (list, tuple, np.ndarray)):
            bp_arr = np.asarray(bp)
            if bp_arr.size != 0 and not (bp_arr.size == 1 and bp_arr.item() == 0):
                return None
        else:
            return None
    if dtype_name in ("constant", "c"):
        if get_mode() == "auto":
            return None
        dt_mode = 0
    elif dtype_name in ("linear", "l"):
        # SciPy raises ValueError for these.
        if not all_finite(data):
            return None
        dt_mode = 1
    else:
        return None
    ax = axis + data.ndim if axis < 0 else axis
    out = np.empty(data.shape, dtype=np.float64, order="C")
    if _c_sigconv.detrend_strided_f64(data, out, ax, dt_mode):
        _DETREND.hits += 1
        return out
    return None


def _try_hilbert(x, N, axis):
    if not _HILBERT.on or N is not None:
        return None
    if not (type(x) is np.ndarray and x.dtype.char == "d" and x.dtype.isnative):
        return None
    if x.ndim == 0 or x.size == 0:
        return None
    if not _is_strict_int(axis) or axis < -x.ndim or axis >= x.ndim:
        return None
    if not all_finite(x):
        return None
    ax = axis + x.ndim if axis < 0 else axis
    out = np.empty(x.shape, dtype=np.complex128, order="C")
    if _c_sigconv.hilbert_strided_f64(x, out, ax):
        _HILBERT.hits += 1
        return out
    return None


def _try_hilbert2(x, N, axes):
    if not _HILBERT2.on or N is not None:
        return None
    if not _is_native_f64_contig(x) or x.ndim != 2 or x.size == 0:
        return None
    ax0, ax1 = axes
    if not (_is_strict_int(ax0) and _is_strict_int(ax1)):
        return None
    ax0 = ax0 + 2 if ax0 < 0 else ax0
    ax1 = ax1 + 2 if ax1 < 0 else ax1
    if (ax0, ax1) != (0, 1):
        return None
    out = np.empty(x.shape, dtype=np.complex128, order="C")
    if _c_sigconv.hilbert2_f64(x, out):
        _HILBERT2.hits += 1
        return out
    return None


def _try_envelope(z, bp_in, n_out, squared, residual, axis):
    if not _ENVELOPE.on or squared or residual not in ("lowpass", "all"):
        return None
    if not _is_native_f64_contig(z) or z.ndim != 1 or z.size == 0:
        return None
    if axis not in (-1, 0):
        return None
    bp0, bp1 = bp_in
    if bp0 is None or bp0 < 0:
        return None
    has_bp1 = 0 if bp1 is None else 1
    bp1_val = 0 if bp1 is None else int(bp1)
    n_out_val = z.shape[0] if n_out is None else int(n_out)
    out = np.empty((2, n_out_val), dtype=np.float64, order="C")
    res_all = 1 if residual == "all" else 0
    if _c_sigconv.envelope_f64(
        z, int(bp0), has_bp1, bp1_val, n_out_val, res_all, out[0], out[1]
    ):
        _ENVELOPE.hits += 1
        return out
    return None


def _try_resample(x, num, t, axis, window, domain):
    if not _RESAMPLE.on or t is not None or window is not None or domain != "time":
        return None
    if not (type(x) is np.ndarray and x.dtype.char == "d" and x.dtype.isnative):
        return None
    if x.ndim == 0 or x.size == 0:
        return None
    if not _is_strict_int(num) or num <= 0:
        return None
    if not _is_strict_int(axis) or axis < -x.ndim or axis >= x.ndim:
        return None
    ax = axis + x.ndim if axis < 0 else axis
    if get_mode() == "auto" and int(num) > x.shape[ax]:
        return None
    out_shape = list(x.shape)
    out_shape[ax] = int(num)
    out = np.empty(out_shape, dtype=np.float64, order="C")
    if _c_sigconv.resample_strided_f64(x, out, ax):
        _RESAMPLE.hits += 1
        return out
    return None


def _try_wiener(im, mysize, noise):
    if not _WIENER.on:
        return None
    if not _is_native_f64_contig(im) or im.size == 0 or im.ndim not in (1, 2):
        return None
    if noise is None:
        has_noise, noise_val = 0, 0.0
    elif _is_real_scalar(noise) and math.isfinite(float(noise)):
        has_noise, noise_val = 1, float(noise)
    else:
        return None
    if im.ndim == 1:
        if len(mysize) != 1 or not _is_strict_int(mysize[0]) or mysize[0] <= 0:
            return None
        out = np.empty(im.shape, dtype=np.float64, order="C")
        if _c_sigconv.wiener_1d_f64(im, int(mysize[0]), has_noise, noise_val, out):
            _WIENER.hits += 1
            return out
        return None
    if len(mysize) != 2 or not (_is_strict_int(mysize[0]) and _is_strict_int(mysize[1])):
        return None
    mr, mc = int(mysize[0]), int(mysize[1])
    if mr <= 0 or mc <= 0:
        return None
    out = np.empty(im.shape, dtype=np.float64, order="C")
    if _c_sigconv.wiener_2d_f64(im, mr, mc, has_noise, noise_val, out):
        _WIENER.hits += 1
        return out
    return None


def _try_medfilt_1d(volume, kernel_size):
    if not _MEDFILT.on:
        return None
    if not _is_native_f64_contig(volume) or volume.ndim != 1 or volume.size == 0:
        return None
    k = int(kernel_size[0])
    if k <= 0 or k % 2 == 0:
        return None
    out = np.empty(volume.shape, dtype=np.float64, order="C")
    if _c_sigconv.medfilt_1d_f64(volume, k, out):
        _MEDFILT.hits += 1
        return out
    return None


def _try_medfilt2d(image, kernel_size):
    if not _MEDFILT2D.on:
        return None
    if not _is_native_f64_contig(image) or image.ndim != 2 or image.size == 0:
        return None
    kr, kc = int(kernel_size[0]), int(kernel_size[1])
    if kr <= 0 or kc <= 0 or kr % 2 == 0 or kc % 2 == 0:
        return None
    if get_mode() == "auto" and image.size < 16384 and kr * kc < 25:
        return None
    out = np.empty(image.shape, dtype=np.float64, order="C")
    if _c_sigconv.medfilt2d_f64(image, kr, kc, out):
        _MEDFILT2D.hits += 1
        return out
    return None


def _try_deconvolve(num, den):
    if not _DECONVOLVE.on:
        return None
    if not (_is_native_f64_contig(num) and _is_native_f64_contig(den)):
        return None
    if num.ndim != 1 or den.ndim != 1 or num.size == 0 or den.size == 0:
        return None
    if den.shape[0] > num.shape[0]:
        return None
    quot = np.empty(num.shape[0] - den.shape[0] + 1, dtype=np.float64, order="C")
    rem = np.empty(num.shape[0], dtype=np.float64, order="C")
    if _c_sigconv.deconvolve_f64(num, den, quot, rem):
        _DECONVOLVE.hits += 1
        return quot, rem
    return None


def _try_filtfilt(b, a, zi_unit, x, axis, padtype, padlen):
    if not _FILTFILT.on or padtype not in _PADTYPE_MAP:
        return None
    if not (
        _is_native_f64_contig(b)
        and _is_native_f64_contig(a)
        and type(zi_unit) is np.ndarray
        and zi_unit.dtype.char == "d"
        and zi_unit.dtype.isnative
        and _is_native_f64_contig(x)
    ):
        return None
    if b.ndim != 1 or a.ndim != 1 or zi_unit.ndim != 1 or x.ndim == 0 or x.size == 0:
        return None
    if not zi_unit.flags.c_contiguous:
        zi_unit = np.ascontiguousarray(zi_unit, dtype=np.float64)
    if not _is_strict_int(axis) or axis < -x.ndim or axis >= x.ndim:
        return None
    ax = axis + x.ndim if axis < 0 else axis
    if ax != x.ndim - 1:
        return None
    has_padlen = 0
    padlen_val = 0
    if padlen is not None:
        if not _is_strict_int(padlen) or padlen < 0:
            return None
        has_padlen = 1
        padlen_val = int(padlen)
    out = np.empty(x.shape, dtype=np.float64, order="C")
    n_samples = x.shape[-1]
    if _c_sigconv.filtfilt_f64(
        b, a, zi_unit, x.reshape(-1, n_samples), out.reshape(-1, n_samples),
        _PADTYPE_MAP[padtype], has_padlen, padlen_val
    ):
        _FILTFILT.hits += 1
        return out
    return None


def _try_czt(x, m, w, a, axis):
    if not _CZT.on:
        return None
    if type(x) is not np.ndarray or not x.dtype.isnative or x.dtype.char not in "dD":
        return None
    if x.ndim == 0 or x.size == 0 or not x.flags.c_contiguous:
        return None
    if not _is_strict_int(axis) or axis < -x.ndim or axis >= x.ndim:
        return None
    ax = axis + x.ndim if axis < 0 else axis
    if ax != x.ndim - 1:
        return None
    n = x.shape[-1]
    m_val = n if m is None else (int(m) if _is_strict_int(m) else -1)
    if n <= 0 or m_val <= 0:
        return None
    if w is None:
        has_w, wr, wi = 0, 0.0, 0.0
    elif isinstance(w, (int, float, complex, np.number)) and not isinstance(w, bool):
        wc = complex(w)
        has_w, wr, wi = 1, wc.real, wc.imag
    else:
        return None
    if a is None:
        has_a, ar, ai = 0, 0.0, 0.0
    elif isinstance(a, (int, float, complex, np.number)) and not isinstance(a, bool):
        ac = complex(a)
        if ac == 1.0 + 0.0j:
            has_a, ar, ai = 0, 0.0, 0.0
        else:
            has_a, ar, ai = 1, ac.real, ac.imag
    else:
        return None
    xc = x if x.dtype.char == "D" else x.astype(np.complex128)
    out_shape = x.shape[:-1] + (m_val,)
    out = np.empty(out_shape, dtype=np.complex128, order="C")
    if _c_sigconv.czt_c128(
        xc.reshape(-1, n), m_val, has_w, wr, wi, has_a, ar, ai,
        out.reshape(-1, m_val)
    ):
        _CZT.hits += 1
        return out
    return None


def _try_zoom_fft(x, fn, m, fs, endpoint, axis):
    if not _ZOOM_FFT.on:
        return None
    if type(x) is not np.ndarray or not x.dtype.isnative or x.dtype.char not in "dD":
        return None
    if x.ndim == 0 or x.size == 0 or not x.flags.c_contiguous:
        return None
    if not _is_strict_int(axis) or axis < -x.ndim or axis >= x.ndim:
        return None
    ax = axis + x.ndim if axis < 0 else axis
    if ax != x.ndim - 1:
        return None
    if not _is_real_scalar(fs):
        return None
    fs_f = float(fs)
    if np.size(fn) == 2:
        f1, f2 = fn[0], fn[1]
    elif np.size(fn) == 1:
        f1, f2 = 0.0, float(np.asarray(fn).item())
    else:
        return None
    if not (_is_real_scalar(f1) and _is_real_scalar(f2)):
        return None
    n = x.shape[-1]
    m_val = n if m is None else (int(m) if _is_strict_int(m) else -1)
    if n <= 0 or m_val <= 0 or (endpoint and m_val <= 1):
        return None
    xc = x if x.dtype.char == "D" else x.astype(np.complex128)
    out_shape = x.shape[:-1] + (m_val,)
    out = np.empty(out_shape, dtype=np.complex128, order="C")
    if _c_sigconv.zoom_fft_c128(
        xc.reshape(-1, n), m_val, float(f1), float(f2), fs_f,
        1 if endpoint else 0, out.reshape(-1, m_val)
    ):
        _ZOOM_FFT.hits += 1
        return out
    return None


def _try_welch(x, fs, window, nperseg, noverlap, nfft, detrend,
               return_onesided, scaling, axis, average):
    if not _WELCH.on or not return_onesided or average != "mean":
        return None
    if scaling not in _SCALING_MAP or detrend not in _DETREND_MAP:
        return None
    if not _is_real_scalar(fs) or float(fs) <= 0.0:
        return None
    if type(x) is not np.ndarray or x.dtype.char != "d" or not x.dtype.isnative:
        return None
    if x.ndim == 0 or x.size == 0:
        return None
    if not _is_strict_int(axis) or axis < -x.ndim or axis >= x.ndim:
        return None
    ax = axis + x.ndim if axis < 0 else axis
    n = x.shape[ax]
    warn_clamp = None
    if isinstance(window, (str, tuple)):
        npers = 256 if nperseg is None else (int(nperseg) if _is_strict_int(nperseg) else -1)
        if npers <= 0:
            return None
        if npers > n:
            warn_clamp = (
                f"nperseg={npers} is greater than signal length max(len(x), "
                f"len(y)) = {n}, using nperseg = {n}"
            )
            npers = n
        win_arr = np.asarray(_get_window(window, npers), dtype=np.float64)
        if not win_arr.flags.c_contiguous:
            win_arr = np.ascontiguousarray(win_arr, dtype=np.float64)
    else:
        win_arr = np.asarray(window)
        if win_arr.ndim != 1 or win_arr.dtype.char != "d" or not win_arr.dtype.isnative:
            return None
        if not win_arr.flags.c_contiguous:
            return None
        npers = win_arr.shape[0]
        if npers <= 0 or npers > n or (nperseg is not None and (
            not _is_strict_int(nperseg) or int(nperseg) != npers
        )):
            return None
    if noverlap is None:
        nov = npers // 2
    elif _is_strict_int(noverlap) and 0 <= int(noverlap) < npers:
        nov = int(noverlap)
    else:
        return None
    if nfft is None:
        nf = npers
    elif _is_strict_int(nfft) and int(nfft) >= npers:
        nf = int(nfft)
    else:
        return None
    n_bins = nf // 2 + 1
    out_shape = list(x.shape)
    out_shape[ax] = n_bins
    freqs = np.empty(n_bins, dtype=np.float64, order="C")
    pxx = np.empty(out_shape, dtype=np.float64, order="C")
    if _c_sigconv.welch_strided_f64(
        x, pxx, ax, float(fs), win_arr, nov, nf,
        _DETREND_MAP[detrend], _SCALING_MAP[scaling], freqs
    ):
        if warn_clamp is not None:
            warnings.warn(warn_clamp, UserWarning, stacklevel=3)
        _WELCH.hits += 1
        return freqs, pxx
    return None


def _try_csd(x, y, fs, window, nperseg, noverlap, nfft, detrend,
             return_onesided, scaling, axis, average):
    if not _CSD.on or not return_onesided or average != "mean":
        return None
    if scaling not in _SCALING_MAP or detrend not in _DETREND_MAP:
        return None
    if not _is_real_scalar(fs) or float(fs) <= 0.0:
        return None
    if not (_is_native_f64_contig(x) and _is_native_f64_contig(y)):
        return None
    if x.ndim != 1 or y.ndim != 1 or x.shape != y.shape or x.size == 0:
        return None
    if axis not in (-1, 0):
        return None
    win = _parse_window(window)
    if win is None:
        return None
    n = x.shape[0]
    npers = 256 if nperseg is None else (int(nperseg) if _is_strict_int(nperseg) else -1)
    if npers <= 0 or npers > n:
        return None
    if noverlap is None:
        has_nov, nov = 0, 0
    elif _is_strict_int(noverlap) and 0 <= int(noverlap) < npers:
        has_nov, nov = 1, int(noverlap)
    else:
        return None
    if nfft is None:
        has_nf, nf = 0, npers
    elif _is_strict_int(nfft) and int(nfft) >= npers:
        has_nf, nf = 1, int(nfft)
    else:
        return None
    n_bins = nf // 2 + 1
    freqs = np.empty(n_bins, dtype=np.float64, order="C")
    pxy = np.empty(n_bins, dtype=np.complex128, order="C")
    if _c_sigconv.csd_f64(
        x, y, float(fs), win[0], win[1], npers, has_nov, nov, has_nf, nf,
        _DETREND_MAP[detrend], _SCALING_MAP[scaling], freqs, pxy
    ):
        _CSD.hits += 1
        return freqs, pxy
    return None


def _try_coherence(x, y, fs, window, nperseg, noverlap, nfft, detrend, axis):
    if not _COHERENCE.on or detrend not in _DETREND_MAP:
        return None
    if not _is_real_scalar(fs) or float(fs) <= 0.0:
        return None
    if not (_is_native_f64_contig(x) and _is_native_f64_contig(y)):
        return None
    if x.ndim != 1 or y.ndim != 1 or x.shape != y.shape or x.size == 0:
        return None
    if axis not in (-1, 0):
        return None
    win = _parse_window(window)
    if win is None:
        return None
    n = x.shape[0]
    npers = 256 if nperseg is None else (int(nperseg) if _is_strict_int(nperseg) else -1)
    if npers <= 0 or npers > n:
        return None
    if noverlap is None:
        has_nov, nov = 0, 0
    elif _is_strict_int(noverlap) and 0 <= int(noverlap) < npers:
        has_nov, nov = 1, int(noverlap)
    else:
        return None
    if nfft is None:
        has_nf, nf = 0, npers
    elif _is_strict_int(nfft) and int(nfft) >= npers:
        has_nf, nf = 1, int(nfft)
    else:
        return None
    n_bins = nf // 2 + 1
    freqs = np.empty(n_bins, dtype=np.float64, order="C")
    cxy = np.empty(n_bins, dtype=np.float64, order="C")
    if _c_sigconv.coherence_f64(
        x, y, float(fs), win[0], win[1], npers, has_nov, nov, has_nf, nf,
        _DETREND_MAP[detrend], freqs, cxy
    ):
        _COHERENCE.hits += 1
        return freqs, cxy
    return None


def _try_spectrogram(x, fs, window, nperseg, noverlap, nfft, detrend,
                     return_onesided, scaling, axis, mode):
    if not _SPECTROGRAM.on or mode != "psd" or not return_onesided:
        return None
    if scaling not in _SCALING_MAP or detrend not in _DETREND_MAP:
        return None
    if not _is_real_scalar(fs) or float(fs) <= 0.0:
        return None
    if not _is_native_f64_contig(x) or x.ndim != 1 or x.size == 0:
        return None
    if axis not in (-1, 0):
        return None
    win = _parse_window(window)
    if win is None:
        return None
    n = x.shape[0]
    npers = 256 if nperseg is None else (int(nperseg) if _is_strict_int(nperseg) else -1)
    if npers <= 0 or npers > n:
        return None
    nov = npers // 8 if noverlap is None else (int(noverlap) if _is_strict_int(noverlap) else -1)
    if nov < 0 or nov >= npers:
        return None
    nf = npers if nfft is None else (int(nfft) if _is_strict_int(nfft) else -1)
    if nf < npers:
        return None
    step = npers - nov
    n_freq = nf // 2 + 1
    n_frames = (n - npers) // step + 1
    freqs = np.empty(n_freq, dtype=np.float64, order="C")
    times = np.empty(n_frames, dtype=np.float64, order="C")
    sxx = np.empty((n_freq, n_frames), dtype=np.float64, order="C")
    if _c_sigconv.spectrogram_f64(
        x, float(fs), win[0], win[1], npers, nov, nf,
        _DETREND_MAP[detrend], _SCALING_MAP[scaling], freqs, times, sxx
    ):
        _SPECTROGRAM.hits += 1
        return freqs, times, sxx
    return None


def _try_stft(x, fs, window, nperseg, noverlap, nfft, detrend,
              return_onesided, boundary, padded, axis, scaling):
    if not _STFT.on or scaling != "spectrum" or not return_onesided:
        return None
    if boundary not in ("zeros", None) or detrend not in _DETREND_MAP:
        return None
    if not _is_real_scalar(fs) or float(fs) <= 0.0:
        return None
    if not _is_native_f64_contig(x) or x.ndim != 1 or x.size == 0:
        return None
    if axis not in (-1, 0):
        return None
    win = _parse_window(window)
    if win is None:
        return None
    n = x.shape[0]
    npers = 256 if nperseg is None else (int(nperseg) if _is_strict_int(nperseg) else -1)
    if npers <= 0 or npers > n or npers % 2 != 0:
        return None
    nov = npers // 2 if noverlap is None else (int(noverlap) if _is_strict_int(noverlap) else -1)
    if nov < 0 or nov >= npers:
        return None
    nf = npers if nfft is None else (int(nfft) if _is_strict_int(nfft) else -1)
    if nf < npers:
        return None
    bnd = 1 if boundary == "zeros" else 0
    pad = 1 if padded else 0
    step = npers - nov
    ext_len = n + (npers if bnd else 0)
    if pad:
        ext_len += (-(ext_len - npers)) % step
    if ext_len < npers:
        return None
    n_freq = nf // 2 + 1
    n_frames = (ext_len - npers) // step + 1
    freqs = np.empty(n_freq, dtype=np.float64, order="C")
    times = np.empty(n_frames, dtype=np.float64, order="C")
    zxx = np.empty((n_freq, n_frames), dtype=np.complex128, order="C")
    if _c_sigconv.stft_f64(
        x, float(fs), win[0], win[1], npers, nov, nf,
        _DETREND_MAP[detrend], bnd, pad, freqs, times, zxx
    ):
        _STFT.hits += 1
        return freqs, times, zxx
    return None


def _try_istft_ola(xsubs, win, nperseg, nstep, scale, boundary, fs):
    if not _ISTFT.on:
        return None
    if (
        type(xsubs) is not np.ndarray
        or xsubs.dtype.char != "d"
        or not xsubs.dtype.isnative
        or xsubs.ndim != 2
        or xsubs.size == 0
    ):
        return None
    if not _is_native_f64_contig(win) or win.ndim != 1 or win.shape[0] != nperseg:
        return None
    if not _is_real_scalar(fs) or float(fs) <= 0.0:
        return None
    n_samp, n_frames = xsubs.shape
    if n_samp != nperseg or nstep <= 0 or nstep > nperseg:
        return None
    full_len = nperseg + (n_frames - 1) * nstep
    bnd = 1 if boundary else 0
    pad = nperseg // 2 if bnd else 0
    out_len = full_len - 2 * pad if bnd else full_len
    if out_len <= 0:
        return None
    x = np.empty(out_len, dtype=np.float64, order="C")
    nola_ok = _c_sigconv.istft_ola_f64(
        xsubs, nperseg, n_frames, xsubs.strides[0], xsubs.strides[1],
        win, nstep, float(scale), bnd, x
    )
    if nola_ok is not None:
        if not nola_ok:
            warnings.warn(
                "NOLA condition failed, STFT may not be invertible."
                + (" Possibly due to missing boundary" if not boundary else ""),
                stacklevel=3,
            )
        _ISTFT.hits += 1
        time = np.arange(out_len) / float(fs)
        return time, x
    return None


def _try_istft(Zxx, fs, window, nperseg, noverlap, nfft, input_onesided,
               boundary, time_axis, freq_axis, scaling):
    if not _ISTFT.on or scaling != "spectrum" or not input_onesided:
        return None
    if not _is_real_scalar(fs) or float(fs) <= 0.0:
        return None
    if (
        type(Zxx) is not np.ndarray
        or Zxx.dtype.char != "D"
        or not Zxx.dtype.isnative
        or Zxx.ndim != 2
        or Zxx.size == 0
    ):
        return None
    t_ax = time_axis + 2 if time_axis < 0 else time_axis
    f_ax = freq_axis + 2 if freq_axis < 0 else freq_axis
    if (f_ax, t_ax) not in ((0, 1), (1, 0)):
        return None
    win = _parse_window(window)
    if win is None:
        return None
    n_freq, n_frames = Zxx.shape[f_ax], Zxx.shape[t_ax]
    s_freq, s_time = Zxx.strides[f_ax], Zxx.strides[t_ax]
    n_default = 2 * (n_freq - 1)
    npers = n_default if nperseg is None else (int(nperseg) if _is_strict_int(nperseg) else -1)
    if npers <= 0 or npers % 2 != 0:
        return None
    nf = (npers if npers == n_default + 1 else n_default) if nfft is None else (
        int(nfft) if _is_strict_int(nfft) else -1
    )
    if nf < npers or nf // 2 + 1 != n_freq:
        return None
    nov = npers // 2 if noverlap is None else (int(noverlap) if _is_strict_int(noverlap) else -1)
    if nov < 0 or nov >= npers:
        return None
    step = npers - nov
    full_len = npers + (n_frames - 1) * step
    bnd = 1 if boundary else 0
    out_len = full_len - npers if bnd else full_len
    if out_len <= 0:
        return None
    times = np.empty(out_len, dtype=np.float64, order="C")
    x = np.empty(out_len, dtype=np.float64, order="C")
    nola_ok = _c_sigconv.istft_f64(
        Zxx, n_freq, n_frames, s_freq, s_time,
        float(fs), win[0], win[1], npers, nov, nf, bnd, times, x
    )
    if nola_ok is not None:
        if not nola_ok:
            warnings.warn(
                "NOLA condition failed, STFT may not be invertible."
                + (" Possibly due to missing boundary" if not boundary else ""),
                stacklevel=3,
            )
        _ISTFT.hits += 1
        return times, x
    return None


def _try_max_len_seq_inner(taps, state, nbits, length, seq):
    if not _MAX_LEN_SEQ.on:
        return None
    if taps.dtype != np.intp or state.dtype != np.int8 or seq.dtype != np.int8:
        return None
    if not (taps.flags.c_contiguous and state.flags.c_contiguous and seq.flags.c_contiguous):
        return None
    if _c_sigconv.max_len_seq_inner(taps, state, nbits, length, seq):
        _MAX_LEN_SEQ.hits += 1
        return state
    return None


def _try_argrel(data, axis, order, mode, is_max):
    if not _ARGREL.on or mode not in ("clip", "wrap"):
        return None
    if not _is_native_f64_contig(data) or data.ndim != 1 or data.size == 0:
        return None
    if axis not in (-1, 0) or not _is_strict_int(order) or order < 1:
        return None
    out = np.empty(data.shape[0], dtype=np.intp, order="C")
    count = _c_sigconv.argrel_f64(
        data, 1 if is_max else 0, int(order), 0 if mode == "clip" else 1, out
    )
    if count is None:
        return None
    _ARGREL.hits += 1
    return (out[:count].copy(),)


def _try_find_peaks_cwt(vector, widths, wavelet, max_distances, gap_thresh,
                        min_length, min_snr, noise_perc, window_size):
    if not _FIND_PEAKS_CWT.on:
        return None
    if (
        wavelet is not None
        or max_distances is not None
        or gap_thresh is not None
        or min_length is not None
        or window_size is not None
    ):
        return None
    if not _is_real_scalar(min_snr) or not _is_real_scalar(noise_perc):
        return None
    vec = np.asarray(vector)
    ws = np.atleast_1d(np.asarray(widths))
    if not (_is_native_f64_contig(vec) and vec.ndim == 1 and vec.size > 0):
        return None
    if not (ws.ndim == 1 and ws.size > 0 and ws.dtype.kind in "iuf"):
        return None
    ws_c = np.ascontiguousarray(ws, dtype=np.float64)
    out = np.empty(vec.shape[0], dtype=np.intp, order="C")
    count = _c_sigconv.find_peaks_cwt_f64(
        vec, ws_c, float(min_snr), float(noise_perc), out
    )
    if count is None:
        return None
    _FIND_PEAKS_CWT.hits += 1
    return out[:count].copy()
