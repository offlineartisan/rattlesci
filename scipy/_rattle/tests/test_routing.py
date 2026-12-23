import subprocess
import sys

import pytest

import scipy.signal  # noqa: F401
from scipy import _rattle
from scipy._rattle.tests._parity import needs_rattle


@needs_rattle
def test_modes():
    name = "signal.sosfilt"
    with _rattle.mode("off"):
        assert not any(r.on for r in _rattle.routes().values())
    with _rattle.mode("all"):
        assert all(r.on for r in _rattle.routes().values())
    with _rattle.mode("auto"):
        assert all(r.on == r.default for r in _rattle.routes().values())
    with _rattle.mode("fft.*, signal.sos*"):
        assert _rattle.routes()[name].on
        assert not _rattle.routes()["signal.lfilter"].on \
            if "signal.lfilter" in _rattle.routes() else True


@needs_rattle
def test_environment_variable():
    code = ("import scipy.signal; from scipy import _rattle; "
            "print(_rattle.get_mode(), _rattle.routes()['signal.sosfilt'].on)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         check=True, env={**__import__("os").environ,
                                          "SCIPY_RATTLE": "off"})
    assert out.stdout.split() == ["off", "False"]


def test_off_by_default_needs_a_note():
    with pytest.raises(ValueError, match="needs a note"):
        _rattle.Route("test.unregistered", default=False)
