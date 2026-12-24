"""Drop-in for the ``_sosfilt`` extension, served by ``rattle-signal`` where it can be."""
from scipy._rattle import AVAILABLE, Route, backend, get_mode
from ._sosfilt import _sosfilt as _native_sosfilt

if AVAILABLE:
    from scipy._rattle import _c_sigfilt

_SOSFILT = Route(
    "signal.sosfilt",
    note="auto-gated to full banks (4 channels in f64, 8 in f32), or lines of at least 1024 "
         "samples with up to 8 sections in f64 and 3 in f32 (4 with the proved kernels)",
)
_PROVED = backend() == "proved-avx2"


def _is_faster(sos, x):
    n_signals, n_samples = x.shape
    single = x.dtype.char == "f"
    if n_signals >= (8 if single else 4):
        return n_samples >= 64
    n_sections = sos.shape[0]
    limit = 8 if not single else 4 if _PROVED else 3
    return n_samples >= 1024 and n_sections <= limit


def _sosfilt(sos, x, zi):
    if (_SOSFILT.on and x.dtype.char in "fd"
            and (get_mode() != "auto" or _is_faster(sos, x))
            and _c_sigfilt.sosfilt(sos, x, zi)):
        _SOSFILT.hits += 1
        return
    _native_sosfilt(sos, x, zi)
