import numpy as np
import pytest

from scipy import io, signal
from scipy.signal import windows
from scipy._rattle.tests._parity import check_parity, needs_rattle

pytestmark = needs_rattle


def test_freqz_family():
    rng = np.random.default_rng(1)
    b, a = signal.butter(6, 0.25)
    sos = signal.butter(6, 0.25, output="sos")
    z, p, k = signal.butter(6, 0.25, output="zpk")

    # freqz (uniform grid, non-FFT because len(a) > 1)
    check_parity("signal.freqz", lambda: signal.freqz(b, a, worN=512), rtol=1e-13, atol=1e-13)
    check_parity("signal.freqz", lambda: signal.freqz(b, a, worN=257, whole=True, fs=1000.0),
                 rtol=1e-13, atol=1e-13)
    # Fallthroughs: include_nyquist, array worN, complex, FFT path (len(a)==1)
    check_parity("signal.freqz", lambda: signal.freqz(b, a, worN=64, include_nyquist=True),
                 served=False)
    check_parity("signal.freqz", lambda: signal.freqz(b, a, worN=np.linspace(0, 1, 16)),
                 served=False)
    check_parity("signal.freqz", lambda: signal.freqz(b + 1j, a, worN=64), served=False)
    fir15 = rng.standard_normal(15)
    check_parity("signal.freqz", lambda: signal.freqz(fir15, [1.0], worN=512),
                 served=False)

    # freqz_sos
    check_parity("signal.freqz_sos", lambda: signal.freqz_sos(sos, worN=512),
                 rtol=1e-13, atol=1e-13)
    check_parity("signal.freqz_sos", lambda: signal.freqz_sos(sos, worN=257, whole=True, fs=48000.0),
                 rtol=1e-13, atol=1e-13)
    check_parity("signal.freqz_sos", lambda: signal.freqz_sos(sos, worN=np.linspace(0, 1, 16)),
                 served=False)

    # freqz_zpk
    check_parity("signal.freqz_zpk", lambda: signal.freqz_zpk(z, p, k, worN=512),
                 rtol=1e-13, atol=1e-13)
    check_parity("signal.freqz_zpk", lambda: signal.freqz_zpk(z, p, k, worN=257, whole=True, fs=200.0),
                 rtol=1e-13, atol=1e-13)
    check_parity("signal.freqz_zpk", lambda: signal.freqz_zpk(z, p, k, worN=np.linspace(0, 1, 16)),
                 served=False)

    # freqs & freqs_zpk
    ba, aa = signal.butter(4, [1.0, 10.0], btype="bandpass", analog=True)
    za, pa, ka = signal.butter(4, [1.0, 10.0], btype="bandpass", analog=True, output="zpk")
    w = np.logspace(-1, 2, 256)
    check_parity("signal.freqs", lambda: signal.freqs(ba, aa, worN=w),
                 rtol=1e-13, atol=1e-13)
    check_parity("signal.freqs", lambda: signal.freqs(ba, aa, worN=200), served=False)
    check_parity("signal.freqs_zpk", lambda: signal.freqs_zpk(za, pa, ka, worN=w),
                 rtol=1e-13, atol=1e-13)
    check_parity("signal.freqs_zpk", lambda: signal.freqs_zpk(za, pa, ka, worN=200), served=False)

    # group_delay
    b4, a4 = signal.butter(4, 0.3)
    check_parity("signal.group_delay", lambda: signal.group_delay((b4, a4), w=256),
                 rtol=1e-12, atol=1e-12, served=False)
    check_parity("signal.group_delay",
                 lambda: signal.group_delay((b4, a4), w=np.linspace(0.0, 2.5, 256)),
                 rtol=1e-12, atol=1e-12)
    check_parity("signal.group_delay",
                 lambda: signal.group_delay((b, a), w=np.linspace(0.05, 0.8, 128), fs=2.0),
                 rtol=1e-12, atol=1e-12)
    with pytest.warns(UserWarning, match="extremely small"):
        check_parity("signal.group_delay", lambda: signal.group_delay((b, a), w=512),
                     served=False)
    check_parity("signal.group_delay", lambda: signal.group_delay((b + 1j, a), w=64),
                 served=False)


@pytest.mark.parametrize("mode", ["interp", "mirror", "nearest", "constant", "wrap"])
def test_savgol_filter(mode):
    rng = np.random.default_rng(2)
    x1 = rng.standard_normal(128)
    x2 = rng.standard_normal((5, 64))
    check_parity("signal.savgol_filter",
                 lambda: signal.savgol_filter(x1, 11, 3, mode=mode, cval=0.5),
                 rtol=1e-11, atol=1e-11)
    check_parity("signal.savgol_filter",
                 lambda: signal.savgol_filter(x1, 11, 3, deriv=1, delta=0.5, mode=mode),
                 rtol=1e-10, atol=1e-10)
    check_parity("signal.savgol_filter",
                 lambda: signal.savgol_filter(x2, 9, 2, axis=1, mode=mode),
                 rtol=1e-11, atol=1e-11)
    check_parity("signal.savgol_filter",
                 lambda: signal.savgol_filter(x2[:, ::2], 7, 2, axis=1, mode=mode),
                 rtol=1e-11, atol=1e-11)


def test_savgol_filter_fallthroughs():
    rng = np.random.default_rng(3)
    x = rng.standard_normal(64)
    check_parity("signal.savgol_filter",
                 lambda: signal.savgol_filter(x.astype(np.float32), 7, 2), served=False)
    check_parity("signal.savgol_filter",
                 lambda: signal.savgol_filter(x, 8, 2), served=False)
    check_parity("signal.savgol_filter",
                 lambda: signal.savgol_filter(np.empty(0), 5, 2, mode="nearest"), served=False)


def test_waveforms():
    t = np.linspace(0.0, 2.0, 1024)
    t_neg = np.linspace(-1.0, 1.0, 1024)
    # chirp
    for method in ["linear", "quadratic", "logarithmic", "hyperbolic"]:
        check_parity("signal.chirp",
                     lambda m=method: signal.chirp(t, 5.0, 2.0, 20.0, method=m, phi=30.0),
                     rtol=1e-13, atol=1e-13)
        check_parity("signal.chirp",
                     lambda m=method: signal.chirp(t, 5.0, 2.0, 20.0, method=m, complex=True),
                     rtol=1e-13, atol=1e-13)
    check_parity("signal.chirp",
                 lambda: signal.chirp(t, 5.0, 2.0, 20.0, method="quadratic", vertex_zero=False),
                 rtol=1e-13, atol=1e-13)
    check_parity("signal.chirp",
                 lambda: signal.chirp(t.astype(np.float32), 5.0, 2.0, 20.0), served=False)

    # gausspulse
    check_parity("signal.gausspulse", lambda: signal.gausspulse(t_neg, fc=5.0),
                 rtol=1e-14, atol=1e-14)
    check_parity("signal.gausspulse",
                 lambda: signal.gausspulse(t_neg, fc=5.0, retquad=True, retenv=True),
                 rtol=1e-14, atol=1e-14)
    check_parity("signal.gausspulse", lambda: signal.gausspulse("cutoff", fc=5.0), served=False)

    # sawtooth
    check_parity("signal.sawtooth", lambda: signal.sawtooth(2 * np.pi * t, width=0.5),
                 rtol=1e-14, atol=1e-14)
    check_parity("signal.sawtooth", lambda: signal.sawtooth(2 * np.pi * t, width=1.0),
                 served=False)
    check_parity("signal.sawtooth", lambda: signal.sawtooth(2 * np.pi * t, width=np.full_like(t, 0.5)),
                 served=False)

    # square
    check_parity("signal.square", lambda: signal.square(2 * np.pi * t, duty=0.3),
                 rtol=1e-14, atol=1e-14)
    check_parity("signal.square", lambda: signal.square(2 * np.pi * t, duty=np.full_like(t, 0.5)),
                 served=False)

    # sweep_poly
    poly = np.array([0.025, -0.36, 1.25, 2.0])
    check_parity("signal.sweep_poly", lambda: signal.sweep_poly(t, poly, phi=15.0),
                 rtol=1e-13, atol=1e-13)
    check_parity("signal.sweep_poly", lambda: signal.sweep_poly(t, np.poly1d(poly)),
                 rtol=1e-13, atol=1e-13)
    check_parity("signal.sweep_poly", lambda: signal.sweep_poly(t.astype(np.float32), poly),
                 served=False)


def test_lti_and_whittaker():
    rng = np.random.default_rng(4)
    # dlsim
    Ad = np.array([[0.8, 0.1], [-0.1, 0.9]])
    Bd = np.array([[1.0], [0.5]])
    Cd = np.array([[1.0, 0.0]])
    Dd = np.array([[0.0]])
    u = rng.standard_normal((512, 1))
    sys_d = signal.StateSpace(Ad, Bd, Cd, Dd, dt=0.1)
    check_parity("signal.dlsim", lambda: signal.dlsim(sys_d, u), rtol=1e-12, atol=1e-12)
    check_parity("signal.dlsim", lambda: signal.dlsim(sys_d, u, x0=[0.1, -0.2]),
                 rtol=1e-12, atol=1e-12)
    check_parity("signal.dlsim",
                 lambda: signal.dlsim(sys_d, u, t=np.arange(512) * 0.1), served=False)

    # lsim
    Ac = np.array([[-0.5, 1.0], [-1.0, -0.5]])
    Bc = np.array([[0.0], [1.0]])
    Cc = np.array([[1.0, 0.0]])
    Dc = np.array([[0.0]])
    t = np.linspace(0.0, 5.0, 512)
    uc = np.sin(2.0 * t)
    sys_c = signal.StateSpace(Ac, Bc, Cc, Dc)
    check_parity("signal.lsim", lambda: signal.lsim(sys_c, uc, t), rtol=1e-11, atol=1e-11)
    check_parity("signal.lsim", lambda: signal.lsim(sys_c, 0.0, t, X0=[1.0, 0.0]),
                 rtol=1e-11, atol=1e-11)
    check_parity("signal.lsim", lambda: signal.lsim(sys_c, uc, t, interp=False), served=False)

    # whittaker_henderson
    y = rng.standard_normal(512)
    w = rng.uniform(0.1, 2.0, 512)
    check_parity("signal.whittaker_henderson",
                 lambda: signal.whittaker_henderson(y, lamb=100.0, order=2).x,
                 rtol=1e-11, atol=1e-11)
    check_parity("signal.whittaker_henderson",
                 lambda: signal.whittaker_henderson(y, lamb=10.0, order=3, weights=w).x,
                 rtol=1e-11, atol=1e-11)
    check_parity("signal.whittaker_henderson",
                 lambda: signal.whittaker_henderson(y, lamb="reml", order=2).x,
                 served=False)


@pytest.mark.parametrize("sym", [True, False])
@pytest.mark.parametrize("m", [64, 65])
def test_windows_no_arg(sym, m):
    for name in [
        "hann", "hamming", "blackman", "blackmanharris", "flattop", "nuttall",
        "bartlett", "triang", "parzen", "bohman", "barthann", "cosine", "lanczos",
    ]:
        fn = getattr(windows, name)
        check_parity(f"signal.windows.{name}", lambda f=fn: f(m, sym=sym),
                     rtol=1e-14, atol=1e-14)
        check_parity(f"signal.windows.{name}", lambda f=fn: f(1, sym=sym), served=False)


@pytest.mark.parametrize("sym", [True, False])
@pytest.mark.parametrize("m", [64, 65])
def test_windows_param(sym, m):
    coeffs = np.array([0.5, 0.4, 0.1])
    check_parity("signal.windows.general_cosine",
                 lambda: windows.general_cosine(m, coeffs, sym=sym), rtol=1e-14, atol=1e-14)
    check_parity("signal.windows.general_hamming",
                 lambda: windows.general_hamming(m, 0.6, sym=sym), rtol=1e-14, atol=1e-14)
    check_parity("signal.windows.kaiser",
                 lambda: windows.kaiser(m, 14.0, sym=sym), rtol=1e-13, atol=1e-13)
    if sym and m % 2 == 0:
        check_parity("signal.windows.kaiser_bessel_derived",
                     lambda: windows.kaiser_bessel_derived(m, 8.0), rtol=1e-13, atol=1e-13)
    check_parity("signal.windows.tukey",
                 lambda: windows.tukey(m, 0.4, sym=sym), rtol=1e-14, atol=1e-14)
    check_parity("signal.windows.gaussian",
                 lambda: windows.gaussian(m, 7.0, sym=sym), rtol=1e-14, atol=1e-14)
    check_parity("signal.windows.general_gaussian",
                 lambda: windows.general_gaussian(m, 1.5, 7.0, sym=sym), rtol=1e-14, atol=1e-14)
    check_parity("signal.windows.exponential",
                 lambda: windows.exponential(m, None, 3.0, sym=sym), rtol=1e-14, atol=1e-14)
    if not sym:
        check_parity("signal.windows.exponential",
                     lambda: windows.exponential(m, 10.0, 3.0, sym=False), rtol=1e-14, atol=1e-14)
    check_parity("signal.windows.taylor",
                 lambda: windows.taylor(m, nbar=4, sll=30.0, norm=True, sym=sym),
                 rtol=1e-13, atol=1e-13)
    check_parity("signal.windows.chebwin",
                 lambda: windows.chebwin(m, 100.0, sym=sym), rtol=1e-11, atol=1e-11)
    # get_window delegates cleanly
    check_parity("signal.windows.kaiser",
                 lambda: windows.get_window(("kaiser", 8.0), m, fftbins=not sym),
                 rtol=1e-13, atol=1e-13)


def test_windows_dpss():
    for sym in (True, False):
        check_parity("signal.windows.dpss",
                     lambda s=sym: windows.dpss(64, 3.0, Kmax=4, sym=s, norm=2,
                                                return_ratios=True),
                     rtol=1e-11, atol=1e-11)
    check_parity("signal.windows.dpss",
                 lambda: windows.dpss(64, 3.0, norm="approximate"),
                 rtol=1e-11, atol=1e-11)
    check_parity("signal.windows.dpss",
                 lambda: windows.dpss(64, 3.0, norm="subsample"),
                 served=False)
    check_parity("signal.windows.dpss",
                 lambda: windows.dpss(64, 3.0, sym=False, norm="approximate"),
                 served=False)


def test_wavfile_roundtrip(tmp_path):
    rng = np.random.default_rng(5)
    for dtype, data in [
        (np.uint8, rng.integers(0, 256, (1024,), dtype=np.uint8)),
        (np.int16, rng.integers(-30000, 30000, (1024, 2), dtype=np.int16)),
        (np.int32, rng.integers(-100000, 100000, (1024,), dtype=np.int32)),
        (np.float32, rng.standard_normal((1024, 2)).astype(np.float32)),
        (np.float64, rng.standard_normal((512,)).astype(np.float64)),
    ]:
        p_off = tmp_path / f"off_{dtype.__name__}.wav"
        p_on = tmp_path / f"on_{dtype.__name__}.wav"
        io.wavfile.write(p_off, 44100, data)
        check_parity("io.wavfile_read", lambda p=p_off: io.wavfile.read(p))
        with pytest.MonkeyPatch.context():
            from scipy import _rattle
            with _rattle.mode("io.wavfile_write"):
                r = _rattle.routes()["io.wavfile_write"]
                before = r.hits
                io.wavfile.write(p_on, 44100, data)
                assert r.hits > before
        assert p_on.read_bytes() == p_off.read_bytes()

    # Fallthrough: int64 write, big-endian write
    p_i64 = tmp_path / "i64.wav"
    data_i64 = rng.integers(-10, 10, 64, dtype=np.int64)
    from scipy import _rattle
    with _rattle.mode("io.wavfile_write"):
        r = _rattle.routes()["io.wavfile_write"]
        before = r.hits
        io.wavfile.write(p_i64, 8000, data_i64)
        assert r.hits == before
