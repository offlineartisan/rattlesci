import os
import tempfile
import numpy as np

from scipy import io, signal
from scipy.signal import windows

rng = np.random.default_rng(0)

# Filter design & frequency response
b6, a6 = signal.butter(6, 0.25)
sos6 = signal.butter(6, 0.25, output="sos")
z6, p6, k6 = signal.butter(6, 0.25, output="zpk")
ba4, aa4 = signal.butter(4, [1.0, 10.0], btype="bandpass", analog=True)
za4, pa4, ka4 = signal.butter(4, [1.0, 10.0], btype="bandpass", analog=True, output="zpk")
w_log_s = np.logspace(-1, 2, 256)
w_log_l = np.logspace(-1, 2, 16384)
w_lin_s = np.linspace(0.05, 0.9, 256)
w_lin_l = np.linspace(0.05, 0.9, 16384)

# Savitzky-Golay
sg_s = rng.standard_normal(256)
sg_l = rng.standard_normal(65536)

# Waveforms
t_s = np.linspace(0.0, 2.0, 256)
t_l = np.linspace(0.0, 2.0, 65536)
t_ns = np.linspace(-1.0, 1.0, 256)
t_nl = np.linspace(-1.0, 1.0, 65536)
poly = np.array([0.025, -0.36, 1.25, 2.0])

# LTI & Whittaker
Ad = np.array([[0.8, 0.1], [-0.1, 0.9]])
Bd = np.array([[1.0], [0.5]])
Cd = np.array([[1.0, 0.0]])
Dd = np.array([[0.0]])
sys_d = signal.StateSpace(Ad, Bd, Cd, Dd, dt=0.1)
u_s = rng.standard_normal((256, 1))
u_l = rng.standard_normal((16384, 1))

Ac = np.array([[-0.5, 1.0], [-1.0, -0.5]])
Bc = np.array([[0.0], [1.0]])
Cc = np.array([[1.0, 0.0]])
Dc = np.array([[0.0]])
sys_c = signal.StateSpace(Ac, Bc, Cc, Dc)
lt_s = np.linspace(0.0, 5.0, 256)
lt_l = np.linspace(0.0, 5.0, 16384)
lu_s = np.sin(2.0 * lt_s)
lu_l = np.sin(2.0 * lt_l)

wh_s = rng.standard_normal(256)
wh_l = rng.standard_normal(65536)

# Windows
gen_cos_a = np.array([0.35875, 0.48829, 0.14128, 0.01168])

# WAV I/O
_wav_dir = tempfile.mkdtemp(prefix="rsci_wav_bench_")
wav_data_i16 = rng.integers(-30000, 30000, (65536, 2), dtype=np.int16)
wav_path_i16 = os.path.join(_wav_dir, "bench_i16.wav")
wav_path_out = os.path.join(_wav_dir, "bench_out.wav")
io.wavfile.write(wav_path_i16, 44100, wav_data_i16)

# Build a 24-bit WAV file for read benchmarking
def _make_24bit_wav(path, n_frames):
    import struct
    raw = rng.integers(0, 256, n_frames * 3, dtype=np.uint8).tobytes()
    with open(path, "wb") as f:
        fmt = struct.pack("<HHIIHH", 1, 1, 44100, 44100 * 3, 3, 24)
        size = 4 + 8 + len(fmt) + 8 + len(raw)
        f.write(b"RIFF" + struct.pack("<I", size) + b"WAVEfmt " + struct.pack("<I", len(fmt)) + fmt)
        f.write(b"data" + struct.pack("<I", len(raw)) + raw)

wav_path_24 = os.path.join(_wav_dir, "bench_24.wav")
_make_24bit_wav(wav_path_24, 65536)

CASES = [
    ("signal.freqz", "6th order, 512", lambda: signal.freqz(b6, a6, worN=512)),
    ("signal.freqz", "6th order, 16384", lambda: signal.freqz(b6, a6, worN=16384)),

    ("signal.freqz_sos", "6th order, 512", lambda: signal.freqz_sos(sos6, worN=512)),
    ("signal.freqz_sos", "6th order, 16384", lambda: signal.freqz_sos(sos6, worN=16384)),

    ("signal.freqz_zpk", "6th order, 512", lambda: signal.freqz_zpk(z6, p6, k6, worN=512)),
    ("signal.freqz_zpk", "6th order, 16384", lambda: signal.freqz_zpk(z6, p6, k6, worN=16384)),

    ("signal.freqs", "8th order, 256", lambda: signal.freqs(ba4, aa4, worN=w_log_s)),
    ("signal.freqs", "8th order, 16384", lambda: signal.freqs(ba4, aa4, worN=w_log_l)),

    ("signal.freqs_zpk", "8th order, 256", lambda: signal.freqs_zpk(za4, pa4, ka4, worN=w_log_s)),
    ("signal.freqs_zpk", "8th order, 16384", lambda: signal.freqs_zpk(za4, pa4, ka4, worN=w_log_l)),

    ("signal.group_delay", "6th order, 512", lambda: signal.group_delay((b6, a6), w=w_lin_s)),
    ("signal.group_delay", "6th order, 16384", lambda: signal.group_delay((b6, a6), w=w_lin_l)),

    ("signal.savgol_filter", "interp wl=11, 256", lambda: signal.savgol_filter(sg_s, 11, 3)),
    ("signal.savgol_filter", "interp wl=11, 65536", lambda: signal.savgol_filter(sg_l, 11, 3)),
    ("signal.savgol_filter", "mirror wl=11, 65536", lambda: signal.savgol_filter(sg_l, 11, 3, mode="mirror")),

    ("signal.chirp", "linear, 256", lambda: signal.chirp(t_s, 5.0, 2.0, 20.0)),
    ("signal.chirp", "linear, 65536", lambda: signal.chirp(t_l, 5.0, 2.0, 20.0)),
    ("signal.chirp", "log complex, 65536", lambda: signal.chirp(t_l, 5.0, 2.0, 20.0, method="log", complex=True)),

    ("signal.gausspulse", "real, 256", lambda: signal.gausspulse(t_ns, fc=5.0)),
    ("signal.gausspulse", "real, 65536", lambda: signal.gausspulse(t_nl, fc=5.0)),
    ("signal.gausspulse", "quad+env, 65536", lambda: signal.gausspulse(t_nl, fc=5.0, retquad=True, retenv=True)),

    ("signal.sawtooth", "w=0.5, 256", lambda: signal.sawtooth(2 * np.pi * t_s, 0.5)),
    ("signal.sawtooth", "w=0.5, 65536", lambda: signal.sawtooth(2 * np.pi * t_l, 0.5)),

    ("signal.square", "d=0.3, 256", lambda: signal.square(2 * np.pi * t_s, 0.3)),
    ("signal.square", "d=0.3, 65536", lambda: signal.square(2 * np.pi * t_l, 0.3)),

    ("signal.sweep_poly", "deg3, 256", lambda: signal.sweep_poly(t_s, poly)),
    ("signal.sweep_poly", "deg3, 65536", lambda: signal.sweep_poly(t_l, poly)),

    ("signal.dlsim", "2-state, 256", lambda: signal.dlsim(sys_d, u_s)),
    ("signal.dlsim", "2-state, 16384", lambda: signal.dlsim(sys_d, u_l)),

    ("signal.lsim", "2-state, 256", lambda: signal.lsim(sys_c, lu_s, lt_s)),
    ("signal.lsim", "2-state, 16384", lambda: signal.lsim(sys_c, lu_l, lt_l)),

    ("signal.whittaker_henderson", "ord=2, 256", lambda: signal.whittaker_henderson(wh_s, lamb=100.0, order=2)),
    ("signal.whittaker_henderson", "ord=2, 65536", lambda: signal.whittaker_henderson(wh_l, lamb=100.0, order=2)),

    ("signal.windows.hann", "256", lambda: windows.hann(256)),
    ("signal.windows.hann", "65536", lambda: windows.hann(65536)),
    ("signal.windows.hamming", "65536", lambda: windows.hamming(65536)),
    ("signal.windows.blackman", "65536", lambda: windows.blackman(65536)),
    ("signal.windows.blackmanharris", "65536", lambda: windows.blackmanharris(65536)),
    ("signal.windows.flattop", "65536", lambda: windows.flattop(65536)),
    ("signal.windows.nuttall", "65536", lambda: windows.nuttall(65536)),
    ("signal.windows.bartlett", "65536", lambda: windows.bartlett(65536)),
    ("signal.windows.triang", "65536", lambda: windows.triang(65536)),
    ("signal.windows.parzen", "65536", lambda: windows.parzen(65536)),
    ("signal.windows.bohman", "65536", lambda: windows.bohman(65536)),
    ("signal.windows.barthann", "65536", lambda: windows.barthann(65536)),
    ("signal.windows.cosine", "65536", lambda: windows.cosine(65536)),
    ("signal.windows.lanczos", "65536", lambda: windows.lanczos(65536)),
    ("signal.windows.general_cosine", "65536", lambda: windows.general_cosine(65536, gen_cos_a)),
    ("signal.windows.general_hamming", "65536", lambda: windows.general_hamming(65536, 0.6)),
    ("signal.windows.kaiser", "256", lambda: windows.kaiser(256, 14.0)),
    ("signal.windows.kaiser", "65536", lambda: windows.kaiser(65536, 14.0)),
    ("signal.windows.kaiser_bessel_derived", "256", lambda: windows.kaiser_bessel_derived(256, 8.0)),
    ("signal.windows.kaiser_bessel_derived", "65536", lambda: windows.kaiser_bessel_derived(65536, 8.0)),
    ("signal.windows.tukey", "65536", lambda: windows.tukey(65536, 0.4)),
    ("signal.windows.gaussian", "65536", lambda: windows.gaussian(65536, 100.0)),
    ("signal.windows.general_gaussian", "65536", lambda: windows.general_gaussian(65536, 1.5, 100.0)),
    ("signal.windows.exponential", "65536", lambda: windows.exponential(65536, tau=100.0)),
    ("signal.windows.taylor", "256", lambda: windows.taylor(256, nbar=4, sll=30.0)),
    ("signal.windows.taylor", "65536", lambda: windows.taylor(65536, nbar=4, sll=30.0)),
    ("signal.windows.chebwin", "256", lambda: windows.chebwin(256, 100.0)),
    ("signal.windows.chebwin", "16384", lambda: windows.chebwin(16384, 100.0)),
    ("signal.windows.dpss", "256, Kmax=4", lambda: windows.dpss(256, 3.0, Kmax=4, norm=2)),
    ("signal.windows.dpss", "1024, Kmax=4", lambda: windows.dpss(1024, 3.0, Kmax=4, norm=2)),

    ("io.wavfile_read", "i16 2ch 65536", lambda: io.wavfile.read(wav_path_i16)),
    ("io.wavfile_read", "24bit 1ch 65536", lambda: io.wavfile.read(wav_path_24)),
    ("io.wavfile_write", "i16 2ch 65536", lambda: io.wavfile.write(wav_path_out, 44100, wav_data_i16)),
]
