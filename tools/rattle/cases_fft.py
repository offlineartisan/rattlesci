import numpy as np

from scipy import fft

rng = np.random.default_rng(0)

c_64 = rng.standard_normal(64) + 1j * rng.standard_normal(64)
c_1024 = rng.standard_normal(1024) + 1j * rng.standard_normal(1024)
c_65536 = rng.standard_normal(65536) + 1j * rng.standard_normal(65536)
c_prime = rng.standard_normal(1009) + 1j * rng.standard_normal(1009)
c_7s = rng.standard_normal(3584) + 1j * rng.standard_normal(3584)
c_2d_64 = rng.standard_normal((64, 64)) + 1j * rng.standard_normal((64, 64))
c_2d_256 = rng.standard_normal((256, 256)) + 1j * rng.standard_normal((256, 256))
c_3d_32 = rng.standard_normal((32, 32, 32)) + 1j * rng.standard_normal((32, 32, 32))

r_64 = rng.standard_normal(64)
r_1024 = rng.standard_normal(1024)
r_65536 = rng.standard_normal(65536)
r_2d_64 = rng.standard_normal((64, 64))
r_2d_256 = rng.standard_normal((256, 256))
r_3d_32 = rng.standard_normal((32, 32, 32))

h_64 = fft.rfft(r_64)
h_1024 = fft.rfft(r_1024)
h_65536 = fft.rfft(r_65536)
h_2d_64 = fft.rfft2(r_2d_64)
h_2d_256 = fft.rfft2(r_2d_256)
h_3d_32 = fft.rfftn(r_3d_32)

fht_128 = rng.standard_normal(128)
fht_4096 = rng.standard_normal(4096)

CASES = [
    ("fft.fft", "c128, 64", lambda: fft.fft(c_64)),
    ("fft.fft", "c128, 1024", lambda: fft.fft(c_1024)),
    ("fft.fft", "c128, 65536", lambda: fft.fft(c_65536)),
    ("fft.fft", "c128, 1009 (prime)", lambda: fft.fft(c_prime)),
    ("fft.fft", "c128, 3584 (7-smooth)", lambda: fft.fft(c_7s)),
    ("fft.fft", "f64, 1024", lambda: fft.fft(r_1024)),
    ("fft.ifft", "c128, 64", lambda: fft.ifft(c_64)),
    ("fft.ifft", "c128, 1024", lambda: fft.ifft(c_1024)),
    ("fft.ifft", "c128, 65536", lambda: fft.ifft(c_65536)),
    ("fft.fftn", "c128, 64x64", lambda: fft.fft2(c_2d_64)),
    ("fft.fftn", "c128, 256x256", lambda: fft.fft2(c_2d_256)),
    ("fft.fftn", "c128, 32x32x32", lambda: fft.fftn(c_3d_32)),
    ("fft.ifftn", "c128, 64x64", lambda: fft.ifft2(c_2d_64)),
    ("fft.ifftn", "c128, 256x256", lambda: fft.ifft2(c_2d_256)),
    ("fft.rfft", "f64, 64", lambda: fft.rfft(r_64)),
    ("fft.rfft", "f64, 1024", lambda: fft.rfft(r_1024)),
    ("fft.rfft", "f64, 65536", lambda: fft.rfft(r_65536)),
    ("fft.ihfft", "f64, 1024", lambda: fft.ihfft(r_1024)),
    ("fft.rfftn", "f64, 64x64", lambda: fft.rfft2(r_2d_64)),
    ("fft.rfftn", "f64, 256x256", lambda: fft.rfft2(r_2d_256)),
    ("fft.rfftn", "f64, 32x32x32", lambda: fft.rfftn(r_3d_32)),
    ("fft.ihfftn", "f64, 256x256", lambda: fft.ihfft2(r_2d_256)),
    ("fft.irfft", "c128, 64", lambda: fft.irfft(h_64)),
    ("fft.irfft", "c128, 1024", lambda: fft.irfft(h_1024)),
    ("fft.irfft", "c128, 65536", lambda: fft.irfft(h_65536)),
    ("fft.hfft", "c128, 1024", lambda: fft.hfft(h_1024)),
    ("fft.irfftn", "c128, 64x64", lambda: fft.irfft2(h_2d_64)),
    ("fft.irfftn", "c128, 256x256", lambda: fft.irfft2(h_2d_256)),
    ("fft.hfftn", "c128, 256x256", lambda: fft.hfft2(h_2d_256)),
    ("fft.dct", "type 2, 64", lambda: fft.dct(r_64)),
    ("fft.dct", "type 2, 1024", lambda: fft.dct(r_1024)),
    ("fft.dct", "type 2, 65536", lambda: fft.dct(r_65536)),
    ("fft.dct", "type 4, 1024", lambda: fft.dct(r_1024, type=4)),
    ("fft.dctn", "type 2, 64x64", lambda: fft.dctn(r_2d_64)),
    ("fft.dctn", "type 2, 256x256", lambda: fft.dctn(r_2d_256)),
    ("fft.dst", "type 2, 1024", lambda: fft.dst(r_1024)),
    ("fft.dst", "type 2, 65536", lambda: fft.dst(r_65536)),
    ("fft.dstn", "type 2, 64x64", lambda: fft.dstn(r_2d_64)),
    ("fft.fht", "128", lambda: fft.fht(fht_128, 0.1, 0.5)),
    ("fft.fht", "4096", lambda: fft.fht(fht_4096, 0.01, 0.5)),
    ("fft.ifht", "128", lambda: fft.ifht(fht_128, 0.1, 0.5)),
    ("fft.ifht", "4096", lambda: fft.ifht(fht_4096, 0.01, 0.5)),
    ("fft.fhtoffset", "scalar", lambda: fft.fhtoffset(0.1, 2.0, 0.5, 0.0)),
]
