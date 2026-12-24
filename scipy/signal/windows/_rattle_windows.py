"""Shims for ``scipy.signal.windows``, served by ``rattle-signal`` where covered."""
import numbers
import numpy as np

from scipy._rattle import AVAILABLE, Route, get_mode

if AVAILABLE:
    from scipy._rattle import _c_design

_HANN = Route("signal.windows.hann", default=True)
_HAMMING = Route("signal.windows.hamming", default=True)
_BLACKMAN = Route("signal.windows.blackman", default=True)
_BLACKMANHARRIS = Route("signal.windows.blackmanharris", default=True)
_FLATTOP = Route("signal.windows.flattop", default=True)
_NUTTALL = Route("signal.windows.nuttall", default=True)
_BARTLETT = Route("signal.windows.bartlett", default=True)
_TRIANG = Route("signal.windows.triang", default=False, note="0.61x at 65536 vs NumPy")
_PARZEN = Route("signal.windows.parzen", default=False, note="0.53x at 65536 vs NumPy")
_BOHMAN = Route("signal.windows.bohman", default=True)
_BARTHANN = Route("signal.windows.barthann", default=False, note="0.66x at 65536 vs NumPy")
_COSINE = Route("signal.windows.cosine", default=False, note="0.77x at 65536 vs NumPy")
_LANCZOS = Route("signal.windows.lanczos", default=False, note="0.61x at 65536 vs NumPy")
_GENERAL_COSINE = Route("signal.windows.general_cosine", default=True)
_GENERAL_HAMMING = Route("signal.windows.general_hamming", default=True)
_KAISER = Route("signal.windows.kaiser", default=False, note="0.82x at 256, 0.59x at 65536 vs scipy.special.i0")
_KBD = Route("signal.windows.kaiser_bessel_derived", default=True)
_TUKEY = Route("signal.windows.tukey", default=True)
_GAUSSIAN = Route("signal.windows.gaussian", default=False, note="0.43x at 65536 vs NumPy exp")
_GENERAL_GAUSSIAN = Route("signal.windows.general_gaussian", default=False, note="0.34x at 65536 vs NumPy")
_EXPONENTIAL = Route("signal.windows.exponential", default=False, note="0.43x at 65536 vs NumPy exp")
_TAYLOR = Route("signal.windows.taylor", default=True)
_CHEBWIN = Route("signal.windows.chebwin", default=True, note="auto-gated to M <= 4096 (1.06x-2.66x; 0.98x at 8192)")
_DPSS = Route("signal.windows.dpss", default=False, note="0.89x at 256, 0.81x at 1024 vs LAPACK eigh_tridiagonal")

_NO_ARG_ROUTES = {
    0: _HANN,
    1: _HAMMING,
    2: _BLACKMAN,
    3: _BLACKMANHARRIS,
    4: _FLATTOP,
    5: _NUTTALL,
    6: _BARTLETT,
    7: _TRIANG,
    8: _PARZEN,
    9: _BOHMAN,
    10: _BARTHANN,
    11: _COSINE,
    12: _LANCZOS,
}


def _ok_m(m):
    return isinstance(m, numbers.Integral) and not isinstance(m, bool) and m >= 2


def try_no_arg(kind, m, sym):
    route = _NO_ARG_ROUTES[kind]
    if not route.on or not _ok_m(m):
        return None
    out = np.empty(int(m), dtype=np.float64)
    if _c_design.win_no_arg(kind, int(m), bool(sym), out):
        route.hits += 1
        return out
    return None


def try_general_cosine(m, a, sym):
    if not _GENERAL_COSINE.on or not _ok_m(m):
        return None
    if not (isinstance(a, np.ndarray) and a.ndim == 1 and a.dtype.char == "d"
            and a.dtype.isnative and a.flags.c_contiguous and a.shape[0] > 0):
        return None
    out = np.empty(int(m), dtype=np.float64)
    if _c_design.win_general_cosine(int(m), a, bool(sym), out):
        _GENERAL_COSINE.hits += 1
        return out
    return None


def try_general_hamming(m, alpha, sym):
    if not _GENERAL_HAMMING.on or not _ok_m(m):
        return None
    if not (np.ndim(alpha) == 0 and np.isrealobj(alpha)):
        return None
    out = np.empty(int(m), dtype=np.float64)
    if _c_design.win_general_hamming(int(m), float(alpha), bool(sym), out):
        _GENERAL_HAMMING.hits += 1
        return out
    return None


def try_kaiser(m, beta, sym):
    if not _KAISER.on or not _ok_m(m):
        return None
    if not (np.ndim(beta) == 0 and np.isrealobj(beta)):
        return None
    out = np.empty(int(m), dtype=np.float64)
    if _c_design.win_kaiser(int(m), float(beta), bool(sym), out):
        _KAISER.hits += 1
        return out
    return None


def try_kaiser_bessel_derived(m, beta, sym):
    if not _KBD.on or not _ok_m(m) or not sym:
        return None
    if not (np.ndim(beta) == 0 and np.isrealobj(beta)):
        return None
    out = np.empty(int(m), dtype=np.float64)
    if _c_design.win_kaiser_bessel_derived(int(m), float(beta), bool(sym), out):
        _KBD.hits += 1
        return out
    return None


def try_tukey(m, alpha, sym):
    if not _TUKEY.on or not _ok_m(m):
        return None
    if not (np.ndim(alpha) == 0 and np.isrealobj(alpha)):
        return None
    out = np.empty(int(m), dtype=np.float64)
    if _c_design.win_tukey(int(m), float(alpha), bool(sym), out):
        _TUKEY.hits += 1
        return out
    return None


def try_gaussian(m, std, sym):
    if not _GAUSSIAN.on or not _ok_m(m):
        return None
    if not (np.ndim(std) == 0 and np.isrealobj(std)):
        return None
    out = np.empty(int(m), dtype=np.float64)
    if _c_design.win_gaussian(int(m), float(std), bool(sym), out):
        _GAUSSIAN.hits += 1
        return out
    return None


def try_general_gaussian(m, p, sig, sym):
    if not _GENERAL_GAUSSIAN.on or not _ok_m(m):
        return None
    if not (np.ndim(p) == 0 and np.isrealobj(p)
            and np.ndim(sig) == 0 and np.isrealobj(sig)):
        return None
    out = np.empty(int(m), dtype=np.float64)
    if _c_design.win_general_gaussian(int(m), float(p), float(sig), bool(sym), out):
        _GENERAL_GAUSSIAN.hits += 1
        return out
    return None


def try_exponential(m, center, tau, sym):
    if not _EXPONENTIAL.on or not _ok_m(m):
        return None
    if not (np.ndim(tau) == 0 and np.isrealobj(tau)):
        return None
    has_center = center is not None
    if has_center and not (np.ndim(center) == 0 and np.isrealobj(center)):
        return None
    out = np.empty(int(m), dtype=np.float64)
    c_val = float(center) if has_center else 0.0
    if _c_design.win_exponential(int(m), has_center, c_val, float(tau), bool(sym), out):
        _EXPONENTIAL.hits += 1
        return out
    return None


def try_taylor(m, nbar, sll, norm, sym):
    if not _TAYLOR.on or not _ok_m(m):
        return None
    if not (isinstance(nbar, numbers.Integral) and not isinstance(nbar, bool) and nbar >= 1):
        return None
    if not (np.ndim(sll) == 0 and np.isrealobj(sll)):
        return None
    out = np.empty(int(m), dtype=np.float64)
    if _c_design.win_taylor(int(m), int(nbar), float(sll), bool(norm), bool(sym), out):
        _TAYLOR.hits += 1
        return out
    return None


def try_chebwin(m, at, sym):
    if not _CHEBWIN.on or not _ok_m(m):
        return None
    if get_mode() == "auto" and m > 4096:
        return None
    if not (np.ndim(at) == 0 and np.isrealobj(at)):
        return None
    out = np.empty(int(m), dtype=np.float64)
    if _c_design.win_chebwin(int(m), float(at), bool(sym), out):
        _CHEBWIN.hits += 1
        return out
    return None


def try_dpss(m, nw, kmax, sym, norm, return_ratios, singleton):
    if not _DPSS.on or not _ok_m(m):
        return None
    if norm not in (2, "approximate"):
        return None
    if norm == "approximate" and not sym:
        return None
    if not (np.ndim(nw) == 0 and np.isrealobj(nw)):
        return None
    m_i = int(m)
    k_i = int(kmax)
    nw_f = float(nw)
    if k_i <= 0 or k_i > m_i or nw_f <= 0.0 or nw_f >= m_i / 2.0:
        return None
    wins = np.empty((k_i, m_i), dtype=np.float64)
    ratios = np.empty(k_i, dtype=np.float64) if return_ratios else None
    if not _c_design.win_dpss(m_i, nw_f, k_i, bool(sym), wins, ratios):
        return None
    _DPSS.hits += 1
    if norm == "approximate":
        wins /= wins.max()
        if m_i % 2 == 0:
            wins *= (m_i * m_i) / float(m_i * m_i + nw_f)
    if singleton:
        wins = wins[0]
        if return_ratios:
            ratios = ratios[0]
    return (wins, ratios) if return_ratios else wins
