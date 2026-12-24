import numpy as np

from scipy import signal

rng = np.random.default_rng(0)

# 2D direct conv/corr
img_64 = rng.standard_normal((64, 64))
img_256 = rng.standard_normal((256, 256))
ker_5 = rng.standard_normal((5, 5))
ker_11 = rng.standard_normal((11, 11))
img_256_32 = img_256.astype(np.float32)
ker_5_32 = ker_5.astype(np.float32)

# 1D conv/corr/fftconv/oaconv
a_256 = rng.standard_normal(256)
b_15 = rng.standard_normal(15)
a_8k = rng.standard_normal(8192)
b_63 = rng.standard_normal(63)
a_64k = rng.standard_normal(65536)
b_257 = rng.standard_normal(257)
a_64k_2 = rng.standard_normal(65536)
b_64k_2 = rng.standard_normal(4096)

# Detrend, hilbert, hilbert2, envelope, resample
x_128 = rng.standard_normal(128)
x_64k = rng.standard_normal(65536)
x_batch = rng.standard_normal((16, 1024))
h2_img = rng.standard_normal((256, 256))

# Wiener, medfilt, medfilt2d, deconvolve, filtfilt
mf_1d = rng.standard_normal(16384)
mf_2d = rng.standard_normal((128, 128))
b_4, a_4 = signal.butter(4, 0.2)
b_6, a_6 = signal.butter(6, 0.2)
x_150k = rng.standard_normal(150_000)
div_5 = np.array([2.0, -0.5, 0.25, -0.1, 0.05])

# CZT / ZoomFFT
czt_256 = rng.standard_normal(256) + 1j * rng.standard_normal(256)
czt_4k = rng.standard_normal(4096) + 1j * rng.standard_normal(4096)

# Spectral
sp_4k = rng.standard_normal(4096)
sp_64k = rng.standard_normal(65536)
sp_64k_y = rng.standard_normal(65536)
_, _, z_64k = signal.stft(sp_64k, fs=1000.0, nperseg=512, scaling="spectrum")

# MLS / argrel / cwt
arg_16k = rng.standard_normal(16384)
xs = np.arange(0, 20 * np.pi, 0.05)
cwt_sig = np.sin(xs) + 0.5 * np.sin(3 * xs)
cwt_w = np.arange(1, 20)

CASES = [
    ("signal.convolve2d", "f64 64x64 * 5x5 same", lambda: signal.convolve2d(img_64, ker_5, "same")),
    ("signal.convolve2d", "f64 256x256 * 5x5 same", lambda: signal.convolve2d(img_256, ker_5, "same")),
    ("signal.convolve2d", "f64 256x256 * 11x11 same", lambda: signal.convolve2d(img_256, ker_11, "same")),
    ("signal.convolve2d", "f32 256x256 * 5x5 same", lambda: signal.convolve2d(img_256_32, ker_5_32, "same")),
    ("signal.correlate2d", "f64 256x256 * 5x5 same", lambda: signal.correlate2d(img_256, ker_5, "same")),

    ("signal.convolve", "1d direct 256*15", lambda: signal.convolve(a_256, b_15, method="direct")),
    ("signal.convolve", "1d direct 8192*63", lambda: signal.convolve(a_8k, b_63, method="direct")),
    ("signal.convolve", "1d fft 65536*257", lambda: signal.convolve(a_64k, b_257, method="fft")),
    ("signal.correlate", "1d direct 8192*63", lambda: signal.correlate(a_8k, b_63, method="direct")),
    ("signal.correlate", "1d fft 65536*257", lambda: signal.correlate(a_64k, b_257, method="fft")),

    ("signal.fftconvolve", "1d 8192*63", lambda: signal.fftconvolve(a_8k, b_63)),
    ("signal.fftconvolve", "1d 65536*257", lambda: signal.fftconvolve(a_64k, b_257)),
    ("signal.fftconvolve", "2d 256x256 * 11x11", lambda: signal.fftconvolve(img_256, ker_11)),

    ("signal.oaconvolve", "1d 65536*257", lambda: signal.oaconvolve(a_64k, b_257)),
    ("signal.oaconvolve", "1d 65536*4096", lambda: signal.oaconvolve(a_64k_2, b_64k_2)),

    ("signal.detrend", "constant 65536", lambda: signal.detrend(x_64k, type="constant")),
    ("signal.detrend", "linear 128", lambda: signal.detrend(x_128, type="linear")),
    ("signal.detrend", "linear 65536", lambda: signal.detrend(x_64k, type="linear")),
    ("signal.detrend", "linear 16x1024", lambda: signal.detrend(x_batch, type="linear")),

    ("signal.hilbert", "128", lambda: signal.hilbert(x_128)),
    ("signal.hilbert", "65536", lambda: signal.hilbert(x_64k)),
    ("signal.hilbert", "16x1024", lambda: signal.hilbert(x_batch)),
    ("signal.hilbert2", "256x256", lambda: signal.hilbert2(h2_img)),

    ("signal.envelope", "4096", lambda: signal.envelope(sp_4k)),
    ("signal.envelope", "65536", lambda: signal.envelope(sp_64k)),

    ("signal.resample", "4096->1024", lambda: signal.resample(sp_4k, 1024)),
    ("signal.resample", "4096->8192", lambda: signal.resample(sp_4k, 8192)),
    ("signal.resample", "65536->32768", lambda: signal.resample(sp_64k, 32768)),

    ("signal.wiener", "1d 65536 k=5", lambda: signal.wiener(sp_64k, 5)),
    ("signal.wiener", "2d 256x256 k=5x5", lambda: signal.wiener(img_256, (5, 5))),

    ("signal.medfilt", "1d 16384 k=5", lambda: signal.medfilt(mf_1d, 5)),
    ("signal.medfilt2d", "2d 128x128 k=3x3", lambda: signal.medfilt2d(mf_2d, 3)),
    ("signal.medfilt2d", "2d 128x128 k=5x5", lambda: signal.medfilt2d(mf_2d, 5)),

    ("signal.deconvolve", "4096 / 5", lambda: signal.deconvolve(sp_4k, div_5)),

    ("signal.filtfilt", "4th order, 128", lambda: signal.filtfilt(b_4, a_4, x_128)),
    ("signal.filtfilt", "4th order, 65536", lambda: signal.filtfilt(b_4, a_4, x_64k)),
    ("signal.filtfilt", "6th order, 150000", lambda: signal.filtfilt(b_6, a_6, x_150k)),
    ("signal.filtfilt", "4th order, 16x1024", lambda: signal.filtfilt(b_4, a_4, x_batch)),

    ("signal.czt", "256 -> 256", lambda: signal.czt(czt_256)),
    ("signal.czt", "4096 -> 1024", lambda: signal.czt(czt_4k, m=1024)),
    ("signal.zoom_fft", "4096 -> 1024", lambda: signal.zoom_fft(czt_4k, [0.1, 0.3], m=1024)),

    ("signal.welch", "4096 n=256", lambda: signal.welch(sp_4k, fs=1000.0, nperseg=256)),
    ("signal.welch", "65536 n=1024", lambda: signal.welch(sp_64k, fs=1000.0, nperseg=1024)),
    ("signal.csd", "65536 n=1024", lambda: signal.csd(sp_64k, sp_64k_y, fs=1000.0, nperseg=1024)),
    ("signal.coherence", "65536 n=1024", lambda: signal.coherence(sp_64k, sp_64k_y, fs=1000.0, nperseg=1024)),
    ("signal.spectrogram", "65536 n=512", lambda: signal.spectrogram(sp_64k, fs=1000.0, nperseg=512)),
    ("signal.stft", "65536 n=512", lambda: signal.stft(sp_64k, fs=1000.0, nperseg=512, scaling="spectrum")),
    ("signal.istft", "65536 n=512 (F-contig stft)", lambda: signal.istft(z_64k, fs=1000.0, nperseg=512, scaling="spectrum")),

    ("signal.max_len_seq", "nbits=14", lambda: signal.max_len_seq(14)),
    ("signal.argrel", "argrelmax 16384 order=3", lambda: signal.argrelmax(arg_16k, order=3)),
    ("signal.find_peaks_cwt", "1257 x 19", lambda: signal.find_peaks_cwt(cwt_sig, cwt_w)),
]
