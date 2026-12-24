import numpy as np

from scipy import signal
from scipy.signal import _rattle_sigfilt

rng = np.random.default_rng(0)
sos = signal.butter(8, 0.2, output="sos")
sos10 = signal.butter(10, 0.2, output="sos")
x1 = rng.standard_normal(65536)
x8 = rng.standard_normal((8, 65536))
tiny = rng.standard_normal(64)

b2, a2 = signal.butter(2, 0.2)
b6, a6 = signal.butter(6, 0.2)
b2_32, a2_32 = b2.astype(np.float32), a2.astype(np.float32)
x1_32 = x1.astype(np.float32)
x8_32 = x8.astype(np.float32)

h31 = rng.standard_normal(31)
h31_32 = h31.astype(np.float32)
stereo = rng.standard_normal((4_000_000, 2))
xu1 = rng.standard_normal(8192)
xu8 = rng.standard_normal((8, 4096))
xu8_32 = xu8.astype(np.float32)

sos4 = signal.butter(4, 0.2, output="sos")
img_s = rng.standard_normal((64, 64))
img_l = rng.standard_normal((512, 512))
h3 = np.array([1.0, 4.0, 1.0]) / 6.0

r1 = -2.0 + np.sqrt(3.0)
c0 = -r1 * 6.0
s1_small = rng.standard_normal(128)
s1_large = rng.standard_normal(65536)
s2_batch = rng.standard_normal((64, 1024))

cc_l = signal.cspline1d(rng.standard_normal(4096))
qc_l = signal.qspline1d(rng.standard_normal(4096))
newx_s = np.linspace(0.0, 4095.0, 256)
newx_l = np.linspace(0.0, 4095.0, 65536)

knots_s = np.linspace(-4.0, 4.0, 256)
knots_l = np.linspace(-4.0, 4.0, 65536)

CASES = [
    ("signal.sosfilt", "8th order, 64", lambda: signal.sosfilt(sos, tiny)),
    ("signal.sosfilt", "8th order, 65536", lambda: signal.sosfilt(sos, x1)),
    ("signal.sosfilt", "8th order, 8 x 65536", lambda: signal.sosfilt(sos, x8)),

    ("signal.sosfilt", "10th order, 65536", lambda: signal.sosfilt(sos10, x1)),
    ("signal.sosfilt", "8th order f32, 65536", lambda: signal.sosfilt(sos.astype("f"), x1_32)),
    ("signal.sosfilt", "8th order f32, 8 x 65536", lambda: signal.sosfilt(sos.astype("f"), x8_32)),

    ("signal.lfilter", "biquad f64, 64", lambda: signal.lfilter(b2, a2, tiny)),
    ("signal.lfilter", "biquad f64, 65536", lambda: signal.lfilter(b2, a2, x1)),
    ("signal.lfilter", "biquad f64, 8 x 65536", lambda: signal.lfilter(b2, a2, x8)),
    ("signal.lfilter", "biquad f32, 8 x 65536", lambda: signal.lfilter(b2_32, a2_32, x8_32)),
    ("signal.lfilter", "6th order f64, 65536", lambda: signal.lfilter(b6, a6, x1)),
    ("signal.lfilter", "6th order f64, 8 x 65536", lambda: signal.lfilter(b6, a6, x8)),
    ("signal.lfilter", "biquad f64, column of 4e6 x 2", lambda: signal.lfilter(b2, a2, stereo[:, 0])),

    ("signal.upfirdn", "h=31 2/3 f64, 64", lambda: signal.upfirdn(h31, tiny, 2, 3)),
    ("signal.upfirdn", "h=31 2/3 f64, 8192", lambda: signal.upfirdn(h31, xu1, 2, 3)),
    ("signal.upfirdn", "h=31 2/3 f64, 8 x 4096", lambda: signal.upfirdn(h31, xu8, 2, 3)),
    ("signal.upfirdn", "h=31 2/3 f32, 8 x 4096", lambda: signal.upfirdn(h31_32, xu8_32, 2, 3)),
    ("signal.upfirdn", "h=31 1/1 f64, 8192", lambda: signal.upfirdn(h31, xu1, 1, 1)),

    ("signal.sosfiltfilt", "4th order, 64", lambda: signal.sosfiltfilt(sos4, tiny)),
    ("signal.sosfiltfilt", "4th order, 65536", lambda: signal.sosfiltfilt(sos4, x1)),
    ("signal.sosfiltfilt", "4th order, 8 x 65536", lambda: signal.sosfiltfilt(sos4, x8)),

    ("signal.sepfir2d", "3x3, 64x64", lambda: _rattle_sigfilt.sepfir2d(img_s, h3, h3)),
    ("signal.sepfir2d", "3x3, 512x512", lambda: _rattle_sigfilt.sepfir2d(img_l, h3, h3)),

    ("signal.symiirorder1", "1D, 128", lambda: signal.symiirorder1(s1_small, c0, r1)),
    ("signal.symiirorder1", "1D, 65536", lambda: signal.symiirorder1(s1_large, c0, r1)),
    ("signal.symiirorder1", "2D, 64 x 1024", lambda: signal.symiirorder1(s2_batch, c0, r1)),

    ("signal.symiirorder2", "1D, 128", lambda: signal.symiirorder2(s1_small, 0.5, 0.8)),
    ("signal.symiirorder2", "1D, 65536", lambda: signal.symiirorder2(s1_large, 0.5, 0.8)),
    ("signal.symiirorder2", "2D, 64 x 1024", lambda: signal.symiirorder2(s2_batch, 0.5, 0.8)),

    ("signal.cspline1d", "lam=0, 128", lambda: signal.cspline1d(s1_small)),
    ("signal.cspline1d", "lam=0, 65536", lambda: signal.cspline1d(s1_large)),
    ("signal.cspline1d", "lam=2, 4096", lambda: signal.cspline1d(s1_large[:4096], lamb=2.0)),

    ("signal.qspline1d", "lam=0, 128", lambda: signal.qspline1d(s1_small)),
    ("signal.qspline1d", "lam=0, 65536", lambda: signal.qspline1d(s1_large)),

    ("signal.cspline1d_eval", "n=4096, q=256", lambda: signal.cspline1d_eval(cc_l, newx_s)),
    ("signal.cspline1d_eval", "n=4096, q=65536", lambda: signal.cspline1d_eval(cc_l, newx_l)),

    ("signal.qspline1d_eval", "n=4096, q=256", lambda: signal.qspline1d_eval(qc_l, newx_s)),
    ("signal.qspline1d_eval", "n=4096, q=65536", lambda: signal.qspline1d_eval(qc_l, newx_l)),

    ("signal.cspline2d", "lam=0, 64x64", lambda: signal.cspline2d(img_s)),
    ("signal.cspline2d", "lam=0, 512x512", lambda: signal.cspline2d(img_l)),
    ("signal.cspline2d", "lam=2, 512x512", lambda: signal.cspline2d(img_l, lamb=2.0)),

    ("signal.qspline2d", "lam=0, 64x64", lambda: signal.qspline2d(img_s)),
    ("signal.qspline2d", "lam=0, 512x512", lambda: signal.qspline2d(img_l)),

    ("signal.gauss_spline", "256", lambda: signal.gauss_spline(knots_s, 3)),
    ("signal.gauss_spline", "65536", lambda: signal.gauss_spline(knots_l, 3)),
]
