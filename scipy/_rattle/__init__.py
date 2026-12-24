"""Routing between SciPy's compiled kernels and the in-tree ``rattle-signal`` crate.

Each kernel that ``rattle-signal`` can take over is a `Route`. A shim module next to
SciPy's own extension (for example ``scipy/ndimage/_rattle_nd_image.py``) has the same
names and signatures as that extension, asks the route whether it is on, checks that the
arguments are ones the crate covers, and otherwise calls SciPy's kernel.

``SCIPY_RATTLE`` selects the mode at import time:

``auto`` (default)
    Routes that measured at least as fast as SciPy's kernel are on.
``all``
    Every route is on, including the slower ones. Used to test parity.
``off``
    SciPy's own kernels only.
comma-separated patterns
    Only the matching routes are on, e.g. ``ndimage.*,signal.sosfilt``.
"""
import contextlib
import fnmatch
import math
import os

import numpy as np

__all__ = ["AVAILABLE", "Route", "all_finite", "backend", "get_mode", "mode", "routes", "set_mode"]

try:
    from . import _c_sigfilt as _probe
    AVAILABLE = True
except ImportError:
    AVAILABLE = False

_routes = {}


class Route:
    """One kernel the crate can take over.

    Attributes
    ----------
    name : str
        ``<subpackage>.<kernel>``, unique.
    default : bool
        Whether ``auto`` mode uses it.
    note : str
        For ``default=False``, the measurement or limitation behind that choice.
    on : bool
        Whether shims should use the crate right now.
    hits : int
        Number of calls the crate served. Diagnostic; not synchronized between threads.
    """
    __slots__ = ("name", "default", "note", "on", "hits")

    def __init__(self, name, *, default=True, note=""):
        if name in _routes:
            raise ValueError(f"route {name!r} is already registered")
        if not default and not note:
            raise ValueError(f"route {name!r} is off by default and needs a note")
        self.name = name
        self.default = default
        self.note = note
        self.hits = 0
        self.on = _wanted(self, _mode)
        _routes[name] = self

    def __repr__(self):
        return f"<Route {self.name} {'on' if self.on else 'off'} hits={self.hits}>"


def _wanted(route, mode):
    if not AVAILABLE or mode == "off":
        return False
    if mode == "all":
        return True
    if mode == "auto":
        return route.default
    return any(fnmatch.fnmatchcase(route.name, p.strip()) for p in mode.split(","))


def all_finite(*arrays):
    """Whether the real arrays have no NaN or infinity.

    For kernels where the reach of a NaN depends on block sizes or on which zero weights get
    multiplied, so that only SciPy's own kernel gives SciPy's answer. False as well when the sum
    of finite values overflows, which costs speed only.
    """
    with np.errstate(all="ignore"):
        return all(math.isfinite(a.sum()) for a in arrays)


def set_mode(mode):
    """Set the routing mode for the whole process. See the module docstring."""
    global _mode
    _mode = mode
    for route in _routes.values():
        route.on = _wanted(route, mode)


def get_mode():
    return _mode


@contextlib.contextmanager
def mode(mode):
    """Temporarily set the routing mode. Process-wide, so not for concurrent use."""
    previous = _mode
    set_mode(mode)
    try:
        yield
    finally:
        set_mode(previous)


def routes():
    """All registered routes by name. A route registers when its subpackage is imported."""
    return dict(_routes)


def backend():
    """``'proved-avx2'``, ``'rust'`` or ``'unavailable'``."""
    if not AVAILABLE:
        return "unavailable"
    return "proved-avx2" if _probe.proved_kernels_active() else "rust"


_mode = os.environ.get("SCIPY_RATTLE", "auto").strip() or "auto"
