import numpy as np
import pytest

from scipy import signal
from scipy._rattle.tests._parity import check_parity, needs_rattle

pytestmark = needs_rattle


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("mode", ["full", "same", "valid"])
@pytest.mark.parametrize("boundary", ["fill", "symm", "wrap"])
def test_convolve2d_correlate2d(dtype, mode, boundary):
    rng = np.random.default_rng(1)
    a = rng.standard_normal((17, 23)).astype(dtype)
    b = rng.standard_normal((5, 7)).astype(dtype)
    fv = 0.0 if boundary != "fill" else 1.5
    tol = 1e-5 if dtype == np.float32 else 1e-12
    check_parity("signal.convolve2d",
                 lambda: signal.convolve2d(a, b, mode=mode, boundary=boundary, fillvalue=fv),
                 rtol=tol, atol=tol)
    check_parity("signal.correlate2d",
                 lambda: signal.correlate2d(a, b, mode=mode, boundary=boundary, fillvalue=fv),
                 rtol=tol, atol=tol)


def test_convolve2d_fallthroughs():
    rng = np.random.default_rng(2)
    a = rng.standard_normal((12, 14))
    b = rng.standard_normal((3, 5))
    check_parity("signal.convolve2d", lambda: signal.convolve2d(a + 1j, b), served=False)
    check_parity("signal.convolve2d", lambda: signal.convolve2d(a.T, b), served=False)
    check_parity("signal.convolve2d",
                 lambda: signal.convolve2d(a, b.astype(np.float32)), served=False)
    check_parity("signal.correlate2d", lambda: signal.correlate2d(a, b + 1j), served=False)
    check_parity("signal.convolve2d",
                 lambda: signal.convolve2d(a.copy(), b, mode="same", boundary="fill", fillvalue=0.0),
                 rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("mode", ["full", "same", "valid"])
@pytest.mark.parametrize("method", ["auto", "direct", "fft"])
def test_convolve_correlate_1d(mode, method):
    rng = np.random.default_rng(3)
    a = rng.standard_normal(129)
    b = rng.standard_normal(31)
    tol = 1e-12
    check_parity("signal.convolve",
                 lambda: signal.convolve(a, b, mode=mode, method=method),
                 rtol=tol, atol=tol)
    check_parity("signal.correlate",
                 lambda: signal.correlate(a, b, mode=mode, method=method),
                 rtol=tol, atol=tol)
    # b longer than a for same/valid
    check_parity("signal.convolve",
                 lambda: signal.convolve(b, a, mode=mode, method=method),
                 rtol=tol, atol=tol)
    check_parity("signal.correlate",
                 lambda: signal.correlate(b, a, mode=mode, method=method),
                 rtol=tol, atol=tol)


def test_convolve_correlate_fallthroughs():
    rng = np.random.default_rng(4)
    a = rng.standard_normal(32)
    b = rng.standard_normal(7)
    check_parity("signal.convolve", lambda: signal.convolve(a + 1j, b), served=False)
    check_parity("signal.convolve", lambda: signal.convolve(a[::2], b), served=False)
    check_parity("signal.convolve",
                 lambda: signal.convolve(a.astype(np.float32), b.astype(np.float32)),
                 served=False)
    check_parity("signal.correlate", lambda: signal.correlate(a + 1j, b), served=False)
    with pytest.raises(ValueError, match="cannot be empty"):
        signal.convolve(a, np.empty(0))


@pytest.mark.parametrize("mode", ["full", "same", "valid"])
def test_fftconvolve_and_oaconvolve(mode):
    rng = np.random.default_rng(5)
    a1 = rng.standard_normal(1000)
    b1 = rng.standard_normal(33)
    check_parity("signal.fftconvolve",
                 lambda: signal.fftconvolve(a1, b1, mode=mode), rtol=1e-12, atol=1e-12)
    check_parity("signal.oaconvolve",
                 lambda: signal.oaconvolve(a1, b1, mode=mode), rtol=1e-12, atol=1e-12)
    check_parity("signal.oaconvolve",
                 lambda: signal.oaconvolve(b1, a1, mode=mode), rtol=1e-12, atol=1e-12)
    # 2D fftconvolve
    a2 = rng.standard_normal((32, 48))
    b2 = rng.standard_normal((7, 9))
    check_parity("signal.fftconvolve",
                 lambda: signal.fftconvolve(a2, b2, mode=mode), rtol=1e-12, atol=1e-12)
    # Fallthroughs
    check_parity("signal.fftconvolve",
                 lambda: signal.fftconvolve(a2, np.ones((7, 48)), mode=mode, axes=(0,)),
                 served=False)
    check_parity("signal.fftconvolve",
                 lambda: signal.fftconvolve(a1 + 1j, b1), served=False)
    check_parity("signal.oaconvolve",
                 lambda: signal.oaconvolve(a2, b2), served=False)


@pytest.mark.parametrize("dtype_name", ["constant", "linear"])
@pytest.mark.parametrize("shape, axis", [((257,), -1), ((8, 64), -1), ((64, 8), 0),
                                         ((2, 5, 33), 1)])
def test_detrend(dtype_name, shape, axis):
    rng = np.random.default_rng(6)
    x = rng.standard_normal(shape) + np.linspace(0.0, 5.0, shape[axis]).reshape(
        [shape[axis] if i == axis % len(shape) else 1 for i in range(len(shape))]
    )
    check_parity("signal.detrend",
                 lambda: signal.detrend(x, axis=axis, type=dtype_name),
                 rtol=1e-12, atol=1e-12)


def test_detrend_fallthroughs():
    rng = np.random.default_rng(7)
    x = rng.standard_normal(64)
    check_parity("signal.detrend", lambda: signal.detrend(x, bp=[16, 32]), served=False)
    check_parity("signal.detrend", lambda: signal.detrend(x.copy(), overwrite_data=True),
                 served=False)
    check_parity("signal.detrend", lambda: signal.detrend(x.astype(np.float32)), served=False)
    check_parity("signal.detrend", lambda: signal.detrend(x + 1j), served=False)


@pytest.mark.parametrize("shape, axis", [((256,), -1), ((257,), -1), ((5, 64), -1),
                                         ((64, 5), 0)])
def test_hilbert(shape, axis):
    rng = np.random.default_rng(8)
    x = rng.standard_normal(shape)
    check_parity("signal.hilbert", lambda: signal.hilbert(x, axis=axis),
                 rtol=1e-12, atol=1e-12)


def test_hilbert_and_hilbert2():
    rng = np.random.default_rng(9)
    x = rng.standard_normal(64)
    check_parity("signal.hilbert", lambda: signal.hilbert(x, N=128), served=False)
    check_parity("signal.hilbert", lambda: signal.hilbert(x.astype(np.float32)), served=False)

    img = rng.standard_normal((32, 33))
    check_parity("signal.hilbert2", lambda: signal.hilbert2(img), rtol=1e-12, atol=1e-12)
    check_parity("signal.hilbert2", lambda: signal.hilbert2(img, N=(40, 40)), served=False)
    check_parity("signal.hilbert2", lambda: signal.hilbert2(img.T), served=False)


@pytest.mark.parametrize("bp_in", [(1, None), (0, None), (2, 20)])
@pytest.mark.parametrize("n_out", [None, 64, 129])
@pytest.mark.parametrize("residual", ["lowpass", "all"])
def test_envelope(bp_in, n_out, residual):
    rng = np.random.default_rng(10)
    x = rng.standard_normal(128)
    check_parity("signal.envelope",
                 lambda: signal.envelope(x, bp_in=bp_in, n_out=n_out, residual=residual),
                 rtol=1e-11, atol=1e-11)


def test_envelope_fallthroughs():
    rng = np.random.default_rng(11)
    x = rng.standard_normal(64)
    check_parity("signal.envelope", lambda: signal.envelope(x, squared=True), served=False)
    check_parity("signal.envelope", lambda: signal.envelope(x, residual=None), served=False)
    check_parity("signal.envelope", lambda: signal.envelope(x, bp_in=(-5, 10)), served=False)


@pytest.mark.parametrize("nx, num", [(128, 64), (128, 256), (127, 64), (127, 255), (128, 128)])
def test_resample(nx, num):
    rng = np.random.default_rng(12)
    x = rng.standard_normal(nx)
    check_parity("signal.resample", lambda: signal.resample(x, num),
                 rtol=1e-12, atol=1e-12)


def test_resample_fallthroughs():
    rng = np.random.default_rng(13)
    x = rng.standard_normal((4, 32))
    check_parity("signal.resample", lambda: signal.resample(x, 48, axis=0),
                 rtol=1e-12, atol=1e-12)
    t = np.linspace(0, 1, 32)
    check_parity("signal.resample", lambda: signal.resample(x[0], 48, t=t), served=False)
    check_parity("signal.resample", lambda: signal.resample(x[0], 48, window="hann"), served=False)
    check_parity("signal.resample", lambda: signal.resample(x[0], 48, domain="freq"), served=False)


def test_wiener_medfilt_deconvolve():
    rng = np.random.default_rng(14)
    x1 = rng.standard_normal(128)
    x2 = rng.standard_normal((24, 32))
    check_parity("signal.wiener", lambda: signal.wiener(x1, 5), rtol=1e-12, atol=1e-12)
    check_parity("signal.wiener", lambda: signal.wiener(x1, 5, noise=0.5), rtol=1e-12, atol=1e-12)
    check_parity("signal.wiener", lambda: signal.wiener(x2, (3, 5)), rtol=1e-12, atol=1e-12)
    check_parity("signal.wiener", lambda: signal.wiener(x1.astype(np.float32), 5), served=False)

    check_parity("signal.medfilt", lambda: signal.medfilt(x1, 5))
    check_parity("signal.medfilt2d", lambda: signal.medfilt2d(x2, (3, 5)))
    x_nan = x2.copy()
    x_nan[2, 3] = np.nan
    check_parity("signal.medfilt", lambda: signal.medfilt(x_nan[2], 3), served=False)
    check_parity("signal.medfilt2d", lambda: signal.medfilt2d(x_nan, 3), served=False)
    check_parity("signal.medfilt2d", lambda: signal.medfilt2d(x2.astype(np.float32), 3),
                 served=False)

    div = np.array([2.0, -0.5, 0.25])
    sig = rng.standard_normal(64)
    check_parity("signal.deconvolve", lambda: signal.deconvolve(sig, div),
                 rtol=1e-11, atol=1e-11)
    check_parity("signal.deconvolve", lambda: signal.deconvolve(div, sig), served=False)


@pytest.mark.parametrize("padtype", ["odd", "even", "constant", None])
@pytest.mark.parametrize("shape", [(128,), (5, 128)])
def test_filtfilt(padtype, shape):
    rng = np.random.default_rng(15)
    b, a = signal.butter(4, 0.2)
    x = rng.standard_normal(shape)
    check_parity("signal.filtfilt", lambda: signal.filtfilt(b, a, x, padtype=padtype))
    if padtype is not None:
        check_parity("signal.filtfilt",
                     lambda: signal.filtfilt(b, a, x, padtype=padtype, padlen=10))


@pytest.mark.parametrize("padtype", ["odd", "even", "constant", None])
@pytest.mark.parametrize("order", [1, 2, 3, 6, 12])
@pytest.mark.parametrize("n_signals, n", [(1, 40), (1, 4056), (1, 4075), (1, 4096), (1, 9000),
                                          (8, 495), (8, 512), (11, 1200)])
def test_filtfilt_tiles(padtype, order, n_signals, n):
    # Passes run in tiles of 4096 samples over all channels; the lengths put a tile's end in
    # the signal, in either extension and exactly on their boundaries.
    b, a = signal.butter(order, 0.3)
    x = np.random.default_rng(17).standard_normal((n_signals, n))
    check_parity("signal.filtfilt", lambda: signal.filtfilt(b, a, x, padtype=padtype))
    if padtype is not None:
        check_parity("signal.filtfilt",
                     lambda: signal.filtfilt(b, a, x, padtype=padtype, padlen=n - 1))


def test_filtfilt_fallthroughs():
    rng = np.random.default_rng(16)
    b, a = signal.butter(4, 0.2)
    x = rng.standard_normal((32, 64))
    check_parity("signal.filtfilt", lambda: signal.filtfilt(b, a, x, axis=0), served=False)
    check_parity("signal.filtfilt", lambda: signal.filtfilt(b, a, x, method="gust"), served=False)
    check_parity("signal.filtfilt",
                 lambda: signal.filtfilt(b, a, x.astype(np.float32)), served=False)


def test_czt_and_zoom_fft():
    rng = np.random.default_rng(17)
    x = rng.standard_normal(129) + 1j * rng.standard_normal(129)
    xr = rng.standard_normal((3, 64))
    check_parity("signal.czt", lambda: signal.czt(x, m=100), rtol=1e-11, atol=1e-11)
    check_parity("signal.czt",
                 lambda: signal.czt(xr, m=80, w=np.exp(-1j * np.pi / 40), a=0.98 + 0.05j),
                 rtol=1e-11, atol=1e-11)
    check_parity("signal.czt", lambda: signal.czt(xr, axis=0), served=False)

    check_parity("signal.zoom_fft", lambda: signal.zoom_fft(x, [0.1, 0.5], m=64),
                 rtol=1e-11, atol=1e-11)
    check_parity("signal.zoom_fft",
                 lambda: signal.zoom_fft(xr, [5, 20], m=50, fs=128, endpoint=True),
                 rtol=1e-11, atol=1e-11)
    check_parity("signal.zoom_fft", lambda: signal.zoom_fft(xr, 0.5, axis=0), served=False)


def test_spectral_family():
    rng = np.random.default_rng(18)
    x = rng.standard_normal(2048)
    y = rng.standard_normal(2048)
    for scaling in ("density", "spectrum"):
        for detrend in ("constant", "linear", False):
            check_parity("signal.welch",
                         lambda: signal.welch(x, fs=100.0, nperseg=256,
                                              detrend=detrend, scaling=scaling),
                         rtol=1e-12, atol=1e-12)
            check_parity("signal.csd",
                         lambda: signal.csd(x, y, fs=100.0, nperseg=256,
                                            detrend=detrend, scaling=scaling),
                         rtol=1e-12, atol=1e-12)
            check_parity("signal.spectrogram",
                         lambda: signal.spectrogram(x, fs=100.0, nperseg=256,
                                                    detrend=detrend, scaling=scaling),
                         rtol=1e-12, atol=1e-12)
    check_parity("signal.coherence",
                 lambda: signal.coherence(x, y, fs=100.0, nperseg=256),
                 rtol=1e-12, atol=1e-12)
    check_parity("signal.welch",
                 lambda: signal.welch(x, window="hann_symmetric", nperseg=256),
                 rtol=1e-12, atol=1e-12)
    check_parity("signal.welch",
                 lambda: signal.welch(x.reshape(4, 512), axis=1, nperseg=256),
                 rtol=1e-12, atol=1e-12)
    check_parity("signal.welch",
                 lambda: signal.welch(x, nperseg=256, average="median"), served=False)
    check_parity("signal.spectrogram",
                 lambda: signal.spectrogram(x, nperseg=256, mode="magnitude"), served=False)

    f, t, z = signal.stft(x, fs=100.0, nperseg=128, scaling="spectrum")
    check_parity("signal.stft",
                 lambda: signal.stft(x, fs=100.0, nperseg=128, scaling="spectrum"),
                 rtol=1e-12, atol=1e-12)
    check_parity("signal.stft",
                 lambda: signal.stft(x, fs=100.0, nperseg=128, scaling="psd"), served=False)
    check_parity("signal.istft",
                 lambda: signal.istft(z, fs=100.0, nperseg=128, scaling="spectrum"),
                 rtol=0.0, atol=0.0)
    check_parity("signal.istft",
                 lambda: signal.istft(np.asfortranarray(z), fs=100.0, nperseg=128,
                                      scaling="spectrum"),
                 rtol=0.0, atol=0.0)
    check_parity("signal.istft",
                 lambda: signal.istft(z.T, fs=100.0, nperseg=128, scaling="spectrum",
                                      time_axis=0, freq_axis=1),
                 rtol=0.0, atol=0.0)
    check_parity("signal.istft",
                 lambda: signal.istft(z, fs=100.0, nperseg=128, scaling="psd"),
                 rtol=1e-14, atol=1e-14)
    check_parity("signal.istft",
                 lambda: signal.istft(np.zeros((128, 33), dtype=np.complex128),
                                      fs=100.0, nperseg=128, scaling="spectrum",
                                      input_onesided=False),
                 served=False)


def test_mls_argrel_find_peaks_cwt():
    check_parity("signal.max_len_seq", lambda: signal.max_len_seq(10))
    check_parity("signal.max_len_seq", lambda: signal.max_len_seq(8, length=100, taps=[8, 6, 1]))

    rng = np.random.default_rng(19)
    x = rng.standard_normal(500)
    for mode in ("clip", "wrap"):
        check_parity("signal.argrel", lambda: signal.argrelmin(x, order=3, mode=mode))
        check_parity("signal.argrel", lambda: signal.argrelmax(x, order=3, mode=mode))
    check_parity("signal.argrel", lambda: signal.argrelmax(x.reshape(10, 50), axis=1),
                 served=False)

    xs = np.arange(0, 6 * np.pi, 0.05)
    sig = np.sin(xs) + 0.5 * np.sin(3 * xs)
    check_parity("signal.find_peaks_cwt", lambda: signal.find_peaks_cwt(sig, np.arange(1, 12)))
    check_parity("signal.find_peaks_cwt",
                 lambda: signal.find_peaks_cwt(sig, np.arange(1, 12), gap_thresh=2),
                 served=False)
