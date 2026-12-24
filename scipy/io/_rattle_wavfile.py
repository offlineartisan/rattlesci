"""Shims for ``scipy.io.wavfile``, served by ``rattle-signal`` where covered."""
import os
import numpy as np

from scipy._rattle import AVAILABLE, Route, get_mode

if AVAILABLE:
    from scipy._rattle import _c_design

_READ = Route(
    "io.wavfile_read",
    default=True,
    note="auto-gated to 24-bit PCM (3.05x); 16-bit is 0.20x vs zero-copy np.fromfile",
)
_WRITE = Route(
    "io.wavfile_write",
    default=False,
    note="0.90x at i16 2ch 65536 vs zero-copy fid.write",
)

_DTYPE_KINDS = {
    "uint8": 0,
    "int16": 1,
    "int32": 2,
    "float32": 3,
    "float64": 4,
}


def try_read(filename, mmap):
    if not _READ.on or mmap or not isinstance(filename, (str, os.PathLike)):
        return None
    try:
        path_b = os.fsencode(filename)
    except TypeError:
        return None
    res = _c_design.wav_read_path(path_b, only_24bit=(get_mode() == "auto"))
    if res is not None:
        _READ.hits += 1
        return res
    return None


def try_write(filename, rate, data):
    if not _WRITE.on or not isinstance(filename, (str, os.PathLike)):
        return False
    if not isinstance(data, np.ndarray) or data.ndim not in (1, 2):
        return False
    if not (data.flags.c_contiguous and data.dtype.isnative):
        return False
    kind = _DTYPE_KINDS.get(data.dtype.name)
    if kind is None:
        return False
    if not (isinstance(rate, (int, np.integer)) and 0 <= int(rate) <= 0xFFFFFFFF):
        return False
    channels = 1 if data.ndim == 1 else int(data.shape[1])
    if channels == 0 or channels > 0xFFFF:
        return False
    try:
        path_b = os.fsencode(filename)
    except TypeError:
        return False
    if _c_design.wav_write_path(path_b, int(rate), channels, kind, data):
        _WRITE.hits += 1
        return True
    return False
