"""Drop-in for the ``_sosfilt`` extension, served by ``rattle-signal`` where it can be."""
from scipy._rattle import AVAILABLE, Route
from ._sosfilt import _sosfilt as _native_sosfilt

if AVAILABLE:
    from scipy._rattle import _c_sigfilt

_SOSFILT = Route(
    "signal.sosfilt",
    default=False,
    note="pure-Rust backend slower at 64 (0.97x) and 8x65536 (0.88x); 1.05x at 65536",
)


def _sosfilt(sos, x, zi):
    if _SOSFILT.on and x.dtype.char in "fd" and _c_sigfilt.sosfilt(sos, x, zi):
        _SOSFILT.hits += 1
        return
    _native_sosfilt(sos, x, zi)
