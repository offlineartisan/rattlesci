import numpy as np

from scipy import ndimage

rng = np.random.default_rng(0)

x1_s = rng.standard_normal(128)
x1_l = rng.standard_normal(65536)
img_s = rng.standard_normal((64, 64))
img_m = rng.standard_normal((128, 128))
img_l = rng.standard_normal((512, 512))
vol = rng.standard_normal((32, 64, 64))

w5 = rng.standard_normal(5)
w15 = rng.standard_normal(15)
k3 = rng.standard_normal((3, 3))
k5 = rng.standard_normal((5, 5))

z1_l = rng.standard_normal(65536) + 1j * rng.standard_normal(65536)
z2_s = rng.standard_normal((64, 64)) + 1j * rng.standard_normal((64, 64))
z2_l = rng.standard_normal((512, 512)) + 1j * rng.standard_normal((512, 512))

CASES = [
    ("ndimage.correlate1d", "w=5, 128", lambda: ndimage.correlate1d(x1_s, w5)),
    ("ndimage.correlate1d", "w=5, 65536", lambda: ndimage.correlate1d(x1_l, w5)),
    ("ndimage.correlate1d", "w=15, 65536", lambda: ndimage.correlate1d(x1_l, w15)),
    ("ndimage.correlate1d", "w=5, 512x512", lambda: ndimage.correlate1d(img_l, w5)),

    ("ndimage.correlate", "3x3, 64x64", lambda: ndimage.correlate(img_s, k3)),
    ("ndimage.correlate", "3x3, 512x512", lambda: ndimage.correlate(img_l, k3)),
    ("ndimage.correlate", "5x5, 512x512", lambda: ndimage.correlate(img_l, k5)),

    ("ndimage.gaussian_filter1d", "s=2, 128", lambda: ndimage.gaussian_filter1d(x1_s, 2.0)),
    ("ndimage.gaussian_filter1d", "s=2, 65536", lambda: ndimage.gaussian_filter1d(x1_l, 2.0)),
    ("ndimage.gaussian_filter1d", "s=2, 512x512", lambda: ndimage.gaussian_filter1d(img_l, 2.0)),

    ("ndimage.gaussian_filter2d", "s=2, 64x64", lambda: ndimage.gaussian_filter(img_s, 2.0)),
    ("ndimage.gaussian_filter2d", "s=2, 512x512", lambda: ndimage.gaussian_filter(img_l, 2.0)),
    ("ndimage.gaussian_filter3d", "s=1.5, 32x64x64",
     lambda: ndimage.gaussian_filter(vol, 1.5)),

    ("ndimage.uniform_filter1d", "sz=5, 128", lambda: ndimage.uniform_filter1d(x1_s, 5)),
    ("ndimage.uniform_filter1d", "sz=5, 65536", lambda: ndimage.uniform_filter1d(x1_l, 5)),
    ("ndimage.uniform_filter2d", "sz=5, 64x64", lambda: ndimage.uniform_filter(img_s, 5)),
    ("ndimage.uniform_filter2d", "sz=5, 512x512", lambda: ndimage.uniform_filter(img_l, 5)),
    ("ndimage.uniform_filter3d", "sz=5, 32x64x64", lambda: ndimage.uniform_filter(vol, 5)),

    ("ndimage.sobel2d", "64x64", lambda: ndimage.sobel(img_s)),
    ("ndimage.sobel2d", "512x512", lambda: ndimage.sobel(img_l)),
    ("ndimage.prewitt2d", "64x64", lambda: ndimage.prewitt(img_s)),
    ("ndimage.prewitt2d", "512x512", lambda: ndimage.prewitt(img_l)),
    ("ndimage.laplace2d", "64x64", lambda: ndimage.laplace(img_s)),
    ("ndimage.laplace2d", "512x512", lambda: ndimage.laplace(img_l)),

    ("ndimage.gaussian_laplace", "s=2, 64x64", lambda: ndimage.gaussian_laplace(img_s, 2.0)),
    ("ndimage.gaussian_laplace", "s=2, 512x512", lambda: ndimage.gaussian_laplace(img_l, 2.0)),
    ("ndimage.gaussian_gradient_magnitude", "s=2, 64x64",
     lambda: ndimage.gaussian_gradient_magnitude(img_s, 2.0)),
    ("ndimage.gaussian_gradient_magnitude", "s=2, 512x512",
     lambda: ndimage.gaussian_gradient_magnitude(img_l, 2.0)),

    ("ndimage.minimum_filter1d", "sz=7, 65536", lambda: ndimage.minimum_filter1d(x1_l, 7)),
    ("ndimage.maximum_filter1d", "sz=7, 65536", lambda: ndimage.maximum_filter1d(x1_l, 7)),
    ("ndimage.minimum_filter2d", "sz=5, 64x64", lambda: ndimage.minimum_filter(img_s, 5)),
    ("ndimage.minimum_filter2d", "sz=5, 512x512", lambda: ndimage.minimum_filter(img_l, 5)),
    ("ndimage.maximum_filter2d", "sz=5, 64x64", lambda: ndimage.maximum_filter(img_s, 5)),
    ("ndimage.maximum_filter2d", "sz=5, 512x512", lambda: ndimage.maximum_filter(img_l, 5)),

    ("ndimage.median_filter", "1D sz=5, 65536", lambda: ndimage.median_filter(x1_l, 5)),
    ("ndimage.median_filter", "2D 3x3, 128x128", lambda: ndimage.median_filter(img_m, 3)),
    ("ndimage.median_filter", "2D 5x5, 128x128", lambda: ndimage.median_filter(img_m, 5)),
    ("ndimage.percentile_filter", "1D sz=7, 65536",
     lambda: ndimage.percentile_filter(x1_l, 30, 7)),
    ("ndimage.rank_filter", "1D sz=7, 65536", lambda: ndimage.rank_filter(x1_l, 2, 7)),
    ("ndimage.rank_filter", "2D 3x3, 128x128", lambda: ndimage.rank_filter(img_m, 2, 3)),

    ("ndimage.fourier_shift", "1D, 65536", lambda: ndimage.fourier_shift(z1_l, 3.5)),
    ("ndimage.fourier_shift", "2D, 64x64", lambda: ndimage.fourier_shift(z2_s, (2.3, -1.7))),
    ("ndimage.fourier_shift", "2D, 512x512", lambda: ndimage.fourier_shift(z2_l, (2.3, -1.7))),
    ("ndimage.fourier_gaussian", "1D, 65536", lambda: ndimage.fourier_gaussian(z1_l, 3.0)),
    ("ndimage.fourier_gaussian", "2D, 512x512",
     lambda: ndimage.fourier_gaussian(z2_l, (2.0, 3.0))),
    ("ndimage.fourier_uniform", "1D, 65536", lambda: ndimage.fourier_uniform(z1_l, 5.0)),
    ("ndimage.fourier_uniform", "2D, 512x512",
     lambda: ndimage.fourier_uniform(z2_l, (3.0, 5.0))),
    ("ndimage.fourier_ellipsoid", "2D, 64x64",
     lambda: ndimage.fourier_ellipsoid(z2_s, (3.0, 5.0))),
    ("ndimage.fourier_ellipsoid", "2D, 512x512",
     lambda: ndimage.fourier_ellipsoid(z2_l, (3.0, 5.0))),
]
