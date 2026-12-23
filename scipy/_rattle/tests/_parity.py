"""Runs a public SciPy call on both kernels and compares the results."""
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from scipy import _rattle

needs_rattle = pytest.mark.skipif(not _rattle.AVAILABLE, reason="built without rattle")


def _flatten(result):
    if isinstance(result, (tuple, list)):
        return [leaf for item in result for leaf in _flatten(item)]
    return [np.asarray(result)]


def check_parity(route, call, *, rtol=0.0, atol=0.0, served=True):
    """Compare ``call()`` under ``off`` and with only `route` on.

    With the default tolerances the results must be bit-identical. `served` states whether
    the crate is expected to take the call, so a shim that silently falls through fails.
    """
    with _rattle.mode("off"):
        expected = _flatten(call())
    with _rattle.mode(route):
        r = _rattle.routes()[route]
        before = r.hits
        actual = _flatten(call())
        assert (r.hits > before) == served, f"{route}: served={r.hits > before}"
    assert len(actual) == len(expected)
    for a, e in zip(actual, expected):
        assert a.dtype == e.dtype
        assert a.shape == e.shape
        if rtol == 0 and atol == 0:
            assert_array_equal(a, e)
        else:
            assert_allclose(a, e, rtol=rtol, atol=atol)
