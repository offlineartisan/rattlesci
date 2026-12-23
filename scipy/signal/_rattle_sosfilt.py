"""Drop-in for the ``_sosfilt`` extension, served by ``rattle-signal`` where it can be."""
from scipy._rattle import AVAILABLE, Route
from ._sosfilt import _sosfilt as _native_sosfilt

if AVAILABLE:
    from scipy._rattle import _c_sigfilt

_SOSFILT = Route("signal.sosfilt")


def _sosfilt(sos, x, zi):
    if _SOSFILT.on and x.dtype.char in "fd" and _c_sigfilt.sosfilt(sos, x, zi):
        _SOSFILT.hits += 1
        return
    _native_sosfilt(sos, x, zi)
