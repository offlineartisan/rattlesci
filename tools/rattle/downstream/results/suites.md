# Downstream package test suites

Nine downstream packages' own test suites run against the PyPI SciPy 1.18.1 wheel, the plain Rust build, and the Rattle (`--proved`) build via [`../suites.sh`](../suites.sh) and compared test by test with [`../compare_suites.py`](../compare_suites.py).

| Suite | Build | Passed | Failed | Skipped | Fails here, passes on PyPI | Passes here, fails on PyPI |
|---|---|--:|--:|--:|--:|--:|
| mne | pypi | 527 | 0 | 72 | 0 | 0 |
| mne | rust | 527 | 0 | 72 | 0 | 0 |
| mne | proved | 527 | 0 | 72 | 0 | 0 |
| nilearn | pypi | 858 | 10 | 2 | 0 | 0 |
| nilearn | rust | 858 | 10 | 2 | 1 | 1 |
| nilearn | proved | 858 | 10 | 2 | 1 | 1 |
| obspy | pypi | 388 | 2 | 1 | 0 | 0 |
| obspy | rust | 388 | 2 | 1 | 0 | 0 |
| obspy | proved | 388 | 2 | 1 | 0 | 0 |
| photutils | pypi | 11273 | 0 | 241 | 0 | 0 |
| photutils | rust | 11273 | 0 | 241 | 0 | 0 |
| photutils | proved | 11273 | 0 | 241 | 0 | 0 |
| pybaselines | pypi | 6910 | 3 | 155 | 0 | 0 |
| pybaselines | rust | 6912 | 1 | 155 | 0 | 2 |
| pybaselines | proved | 6912 | 1 | 155 | 0 | 2 |
| scikit-image | pypi | 9379 | 8 | 9 | 0 | 0 |
| scikit-image | rust | 9379 | 8 | 9 | 0 | 0 |
| scikit-image | proved | 9379 | 8 | 9 | 0 | 0 |
| statsmodels | pypi | 11990 | 1 | 302 | 0 | 0 |
| statsmodels | rust | 11990 | 1 | 302 | 0 | 0 |
| statsmodels | proved | 11990 | 1 | 302 | 0 | 0 |
| trackpy | pypi | 952 | 1 | 35 | 0 | 0 |
| trackpy | rust | 952 | 1 | 35 | 0 | 0 |
| trackpy | proved | 952 | 1 | 35 | 0 | 0 |
| xarray | pypi | 149 | 0 | 222 | 0 | 0 |
| xarray | rust | 149 | 0 | 222 | 0 | 0 |
| xarray | proved | 149 | 0 | 222 | 0 | 0 |

Across 42,426 tests that pass on the PyPI wheel, 42,425 pass on both the Rust and Rattle builds.

## The one failure

- `nilearn` (`rust` and `proved`): `test_resampling::test_reorder_img_non_native_endianness[True]`

The test resamples an identical 10×10×10 volume stored as little-endian (`<f8`) and big-endian (`>f8`), and compares the two outputs with `assert_equal` (zero tolerance). Native `<f8` takes the `ndimage.spline_filter3d` route, which filters axes in order 2→1→0 for cache locality; big-endian `>f8` is declined by the native-byteorder check and runs SciPy's 0→1→2 order instead. Because separable floating-point passes do not commute to the last bit, the two outputs differ by at most `1.11e-15`.
