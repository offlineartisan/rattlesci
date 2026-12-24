# Apple M4 (MacBook Air, macOS)

8 complete randomized rounds, 4 builds (`pypi`, `pypi-b`, `off`, `rust` — plain Rust only; Rattle AVX2 kernels are x86-64 only). Plugged into AC power for all 120 load-sampler ticks with zero thermal throttling (`pmset -g therm` reported `no warning` on 120/120 samples). The detached run was stopped externally right after round 8 (`round 9: pypi` never finished). Three processes had `load > 3.0` (`3.1`, `3.2`, `3.5`), and 8 narrow-band IIR / float32 calls differed from the PyPI wheel by `3e-12` to `1e-7` of peak while `off` matched PyPI bit-for-bit (Apple Clang enables FMA contraction in SciPy's C/C++ code while Rust does not; rebuilding SciPy C with `-ffp-contract=off` eliminates all 350 ARM64 test diffs).

```text
started 2026-12-24T03:53:01Z
commit f64af73efb5c5cf9c74fae31159d26264b664c18 (modified)
not pinned, Apple M4
kernel Darwin 25.6.0, Python 3.14.2
```

8 rounds. The PyPI wheel against itself: median ratio 1.004x, 95% of calls within 3.9%, worst 6.2%.
Highest load average at the end of a process 3.5, most preemptions in one 8380.
A call counts as faster or slower if its 95% interval excludes 1 and its median is beyond 3.9%.

| Calls | Build | Geometric mean | Median | Faster | Same | Slower |
|---|---|--:|--:|--:|--:|--:|
| all calls (83) | fork, kernels off | 0.98x [0.95, 1.02] | 0.99x [0.97, 1.00] | 6 | 52 | 25 |
| all calls (83) | Rust | 1.36x [1.24, 1.49] | 1.14x [1.04, 1.38] | 48 | 27 | 8 |
| holdout 2 (28) | fork, kernels off | 1.01x [0.96, 1.07] | 0.99x [0.97, 1.01] | 3 | 19 | 6 |
| holdout 2 (28) | Rust | 1.32x [1.13, 1.56] | 1.11x [1.00, 1.48] | 16 | 8 | 4 |
| holdout (31) | fork, kernels off | 0.95x [0.90, 0.99] | 0.99x [0.95, 1.01] | 1 | 20 | 10 |
| holdout (31) | Rust | 1.33x [1.17, 1.53] | 1.09x [1.02, 1.48] | 18 | 10 | 3 |
| first (24) | fork, kernels off | 0.99x [0.94, 1.08] | 0.99x [0.95, 1.00] | 2 | 13 | 9 |
| first (24) | Rust | 1.44x [1.22, 1.73] | 1.31x [1.02, 1.87] | 14 | 9 | 1 |

| Set | Package | Call | PyPI ms | fork, kernels off ms | Rust ms | Rust speedup, 95% interval | Verdict | vs kernels off | Output vs PyPI |
|---|---|---|--:|--:|--:|--:|---|--:|---|
| first | scikit-image | `white_tophat(15x15)`, 1024x1024 | 23.6 | 24.88 | 4.644 | 5.05x [4.93, 5.37] | faster | 5.35x | identical |
| holdout | scikit-image | `gaussian(sigma=1)`, 512x512 uint8 | 1.962 | 2.16 | 0.5282 | 3.83x [3.20, 4.22] | faster | 4.15x | 3e-16 of peak |
| holdout 2 | photutils | `find_peaks()`, 1024x1024 | 18.79 | 18.89 | 4.888 | 3.80x [3.72, 3.86] | faster | 3.85x | identical |
| holdout 2 | scikit-image | `corner_shi_tomasi()`, 1024x1024 | 41.99 | 45.09 | 11.7 | 3.61x [3.40, 3.85] | faster | 3.88x | 7e-16 of peak |
| holdout | librosa | `feature.delta()`, 30 s | 0.1968 | 0.1904 | 0.06758 | 2.92x [2.07, 3.12] | faster | 2.70x | 5e-15 of peak |
| holdout 2 | scikit-image | `structural_similarity()`, 1024x1024 | 45.26 | 45.41 | 17.34 | 2.69x [2.52, 2.76] | faster | 2.67x | 1e-11 of peak |
| first | scikit-image | `canny(sigma=2)`, 1024x1024 | 42.52 | 39.85 | 15.86 | 2.66x [2.64, 2.75] | faster | 2.51x | identical |
| holdout | scikit-image | `resize()` to 400x400, anti-aliased | 9.332 | 10.1 | 3.608 | 2.57x [2.49, 2.60] | faster | 2.78x | 4e-16 of peak |
| first | HeartPy | `filter_signal(bandpass)`, 10 min PPG | 2.184 | 2.19 | 0.8833 | 2.41x [2.37, 2.67] | faster | 2.38x | 1e-07 of peak |
| first | scikit-image | `median(5x5)`, 1024x1024 | 176.8 | 184.4 | 77.67 | 2.27x [2.25, 2.31] | faster | 2.36x | identical |
| holdout 2 | scikit-image | `difference_of_gaussians()`, 1024x1024 | 36.2 | 33.99 | 16.33 | 2.19x [2.15, 2.25] | faster | 2.08x | 2e-15 of peak |
| first | MNE-Python | `resample(method='polyphase')`, 64 ch, 5 min | 80.53 | 37.59 | 37.53 | 2.14x [2.12, 2.15] | faster | 1.00x | 3e-16 of peak |
| holdout | photutils | `DAOStarFinder()`, 1024x1024 | 54.24 | 54.33 | 25.76 | 2.13x [2.09, 2.15] | faster | 2.11x | identical |
| holdout 2 | scikit-image | `pyramid_reduce()`, 1024x1024 | 10.23 | 11.38 | 4.86 | 2.12x [2.04, 2.19] | faster | 2.35x | 3e-16 of peak |
| holdout 2 | nilearn | `butterworth()`, 300x5000 | 28.24 | 29.76 | 14.28 | 2.01x [1.53, 2.06] | faster | 2.12x | 6e-15 of peak |
| first | ObsPy | detrend, taper, resample, 1 h | 13.22 | 12.52 | 6.735 | 2.00x [1.71, 2.23] | faster | 1.93x | 6e-16 of peak |
| holdout | scikit-image | `threshold_local(35)`, 1024x1024 | 16.39 | 16.38 | 8.14 | 2.00x [1.97, 2.02] | faster | 1.99x | 5e-16 of peak |
| first | MNE-Python | `filter_data(method='iir')`, 64 ch, 5 min | 121.4 | 153 | 61.89 | 1.96x [1.91, 2.01] | faster | 2.47x | 1e-13 of peak |
| holdout | MNE-Python | `notch_filter(method='iir')`, 16 ch, 5 min | 30.83 | 38.89 | 15.54 | 1.96x [1.94, 2.03] | faster | 2.48x | 5e-15 of peak |
| first | scikit-image | `unsharp_mask(radius=5)`, 1024x1024 | 15.77 | 15.58 | 8.119 | 1.93x [1.91, 1.95] | faster | 1.90x | 7e-16 of peak |
| holdout 2 | librosa | `resample(polyphase)`, 30 s | 5.433 | 2.974 | 2.97 | 1.83x [1.80, 1.89] | faster | 1.00x | 4e-16 of peak |
| holdout | statsmodels | `ArmaProcess.generate_sample()`, 100k | 0.3733 | 0.3863 | 0.2141 | 1.78x [1.63, 1.86] | faster | 1.85x | 2e-16 of peak |
| holdout | BioSPPy | `resp.resp()`, 5 min | 1.304 | 1.314 | 0.7456 | 1.77x [1.66, 1.84] | faster | 1.76x | 8e-08 of peak |
| holdout | antropy | `spectral_entropy(welch)`, 16 ch, 5 min | 30.95 | 32.44 | 18.37 | 1.71x [1.66, 1.75] | faster | 1.79x | 6e-16 of peak |
| holdout 2 | NeuroKit2 | `eog_clean()`, 2 min | 0.7374 | 0.7508 | 0.4603 | 1.61x [1.58, 1.62] | faster | 1.64x | 4e-14 of peak |
| holdout | HeartPy | `remove_baseline_wander()`, 1 min | 0.1624 | 0.1556 | 0.1001 | 1.60x [1.57, 1.70] | faster | 1.56x | 2e-13 of peak |
| first | SpikeInterface | `bandpass_filter()`, 64 ch float32, 10 s | 283.3 | 335.9 | 178.2 | 1.58x [1.54, 1.63] | faster | 1.89x | 9e-09 of peak |
| holdout 2 | scikit-image | `meijering()`, 1024x1024 | 393.8 | 387.6 | 253.7 | 1.54x [1.54, 1.58] | faster | 1.52x | 8e-16 of peak |
| holdout | scikit-image | `frangi()`, 512x512 uint8 | 205.1 | 203.2 | 139.3 | 1.48x [1.45, 1.48] | faster | 1.46x | 1e-15 of peak |
| holdout 2 | MNE-Python | `Raw.apply_hilbert(envelope)`, 8 ch, 5 min | 19.41 | 18.83 | 14.05 | 1.43x [1.25, 1.46] | faster | 1.35x | 1e-15 of peak |
| first | ObsPy | `Stream.filter(bandpass, zerophase)`, 3 ch, 1 h | 14.2 | 17.52 | 9.907 | 1.43x [1.39, 1.49] | faster | 1.79x | 1e-14 of peak |
| holdout 2 | MNE-Python | `psd_array_multitaper()`, 8 ch, 30 s | 36.53 | 25.93 | 25.76 | 1.42x [1.35, 1.45] | faster | 1.00x | 3e-13 of peak |
| first | scikit-image | Harris corners, 1024x1024 | 135.2 | 141.1 | 98.03 | 1.37x [1.36, 1.38] | faster | 1.43x | identical |
| holdout | SpikeInterface | `highpass_filter()`, 32 ch float32, 5 s | 48.61 | 76.11 | 35.53 | 1.36x [1.36, 1.61] | faster | 2.15x | 8e-11 of peak |
| holdout | ObsPy | `Trace.decimate(5)`, 1 h | 3.704 | 3.978 | 2.737 | 1.35x [1.32, 1.41] | faster | 1.45x | 3e-15 of peak |
| first | librosa | `iirt()`, 30 s | 374.1 | 423.6 | 285.1 | 1.34x [1.29, 1.37] | faster | 1.51x | 2e-14 of peak |
| holdout | NeuroKit2 | `rsp_process()`, 2 min | 32.9 | 33.48 | 25.42 | 1.30x [1.27, 1.32] | faster | 1.32x | 3e-12 of peak |
| first | pyloudnorm | `integrated_loudness()`, 3 min stereo | 202.1 | 198.6 | 157.9 | 1.28x [1.25, 1.29] | faster | 1.25x | identical |
| holdout 2 | scikit-image | `shape_index()`, 1024x1024 | 26.99 | 27.11 | 21.18 | 1.26x [1.18, 1.40] | faster | 1.24x | 8e-12 of peak |
| first | scikit-image | distance transform + watershed, 1024x1024 | 135.3 | 136.6 | 106.8 | 1.26x [1.24, 1.29] | faster | 1.27x | identical |
| holdout 2 | ObsPy | Chebyshev low-pass and `envelope()`, 30 min | 3.621 | 3.84 | 3.16 | 1.16x [1.09, 1.24] | faster | 1.21x | 7e-15 of peak |
| holdout 2 | wfdb | `XQRS.detect()`, 1 min | 2.415 | 2.422 | 2.106 | 1.14x [1.11, 1.22] | faster | 1.15x | identical |
| holdout | statsmodels | `bkfilter()`, 100k | 1.586 | 1.6 | 1.373 | 1.09x [1.07, 1.11] | faster | 1.05x | 3e-14 of peak |
| holdout | ObsPy | `Trace.filter(highpass)`, 1 h | 1.801 | 2.635 | 1.561 | 1.09x [0.90, 1.23] | same | 1.76x | 9e-15 of peak |
| holdout | MNE-Python | `tfr_array_morlet()`, 8 ch, 10 s | 5.911 | 5.571 | 5.298 | 1.09x [1.02, 1.18] | faster | 1.01x | identical |
| holdout | scikit-image | `gaussian(sigma=3)`, 1024x1024 float32 | 10.96 | 10.13 | 10.05 | 1.09x [1.07, 1.12] | faster | 1.01x | identical |
| holdout 2 | pybaselines | `mor()`, 5000 points | 0.1092 | 0.1134 | 0.1015 | 1.08x [1.04, 1.12] | faster | 1.14x | identical |
| holdout | librosa | `pcen()`, 30 s | 2.425 | 2.382 | 2.277 | 1.07x [1.01, 1.10] | faster | 1.05x | 3e-15 of peak |
| holdout 2 | librosa | `effects.deemphasis()`, 30 s | 4.962 | 5.026 | 4.643 | 1.07x [1.05, 1.12] | faster | 1.10x | identical |
| first | BioSPPy | `ecg.ecg()`, 10 min | 124.2 | 124 | 120 | 1.04x [1.03, 1.05] | same | 1.03x | 3e-16 of peak |
| holdout 2 | librosa | `beat_track()`, 30 s | 21.18 | 20.51 | 20.53 | 1.04x [0.97, 1.17] | same | 1.01x | identical |
| first | NeuroKit2 | `eda_process()`, 10 min | 38.96 | 41.48 | 37.7 | 1.03x [1.00, 1.04] | same | 1.09x | 1e-11 of peak |
| first | MNE-Python | `psd_array_welch()`, 64 ch, 5 min | 37.84 | 37.51 | 36.34 | 1.03x [0.98, 1.13] | same | 1.03x | 5e-16 of peak |
| holdout | NeuroKit2 | `ppg_process()`, 2 min | 37.83 | 37.56 | 37.05 | 1.02x [0.99, 1.05] | same | 1.02x | 1e-13 of peak |
| holdout | scikit-image | `sobel()`, 1024x1024 | 9.792 | 10.06 | 9.581 | 1.02x [0.98, 1.05] | same | 1.04x | identical |
| holdout 2 | pybaselines | `rolling_ball()`, 5000 points | 0.1636 | 0.1695 | 0.1637 | 1.02x [0.92, 1.10] | same | 1.03x | 2e-16 of peak |
| first | noisereduce | `reduce_noise()`, 30 s | 222.4 | 232.3 | 217.9 | 1.01x [1.00, 1.03] | same | 1.06x | 4e-16 of peak |
| holdout | scikit-image | `opening(disk(5))`, 512x512 uint8 | 43.15 | 42.86 | 42.43 | 1.01x [0.99, 1.03] | same | 1.00x | identical |
| first | NeuroKit2 | `ecg_process()`, 10 min | 1279 | 1276 | 1264 | 1.01x [1.00, 1.01] | same | 1.01x | 2e-13 of peak |
| holdout | NeuroKit2 | `emg_process()`, 2 min | 1374 | 1375 | 1359 | 1.01x [1.00, 1.02] | same | 1.01x | 4e-15 of peak |
| first | librosa | `effects.hpss()`, 30 s | 785.8 | 786.6 | 780.2 | 1.00x [0.99, 1.02] | same | 1.00x | identical |
| holdout 2 | SpikeInterface | `gaussian_filter()`, 32 ch float32, 5 s | 135.3 | 136.9 | 136.2 | 1.00x [0.99, 1.02] | same | 1.01x | identical |
| holdout | xarray | 2-D `interp()`, 180x360 to 720x1440 | 4.443 | 4.53 | 4.601 | 1.00x [0.89, 1.07] | same | 0.98x | identical |
| holdout 2 | yasa | `bandpower()`, 8 ch, 5 min | 21.19 | 21.52 | 21.53 | 1.00x [0.97, 1.03] | same | 1.00x | 3e-16 of peak |
| holdout 2 | scikit-image | `optical_flow_ilk()`, 256x256 | 225.6 | 227.6 | 226.8 | 1.00x [0.98, 1.01] | same | 1.01x | identical |
| holdout | SpikeInterface | `notch_filter(60)`, 32 ch float32, 5 s | 74 | 73.71 | 75.05 | 0.99x [0.98, 1.01] | same | 0.98x | 2e-08 of peak |
| holdout 2 | wfdb | `resample_sig()`, 10 min | 2.295 | 2.329 | 2.299 | 0.99x [0.94, 1.20] | same | 1.04x | identical |
| holdout 2 | yasa | `moving_transform()`, 10 min | 0.5014 | 0.5012 | 0.5123 | 0.98x [0.83, 1.05] | same | 1.00x | identical |
| holdout | nilearn | `signal.clean()` band-pass, 300x5000 | 853.2 | 857.2 | 865.8 | 0.98x [0.97, 0.99] | same | 0.99x | identical |
| holdout | trackpy | `locate()`, 512x512 | 12.48 | 12.53 | 12.73 | 0.98x [0.96, 1.00] | same | 0.98x | identical |
| holdout 2 | statsmodels | `seasonal_decompose()`, 100k | 1.009 | 1.006 | 1.021 | 0.98x [0.89, 1.08] | same | 1.00x | identical |
| first | scikit-image | `blob_log()`, 1024x1024 | 416.4 | 418.7 | 428.5 | 0.97x [0.96, 0.98] | same | 0.98x | identical |
| first | MNE-Python | `filter_data()` (default FIR), 64 ch, 5 min | 86.2 | 89.9 | 89.82 | 0.96x [0.96, 0.97] | same | 1.00x | 6e-16 of peak |
| first | librosa | `feature.mfcc()`, 30 s | 9.39 | 9.822 | 9.464 | 0.94x [0.88, 1.08] | same | 0.95x | identical |
| holdout | librosa | `effects.preemphasis()`, 30 s | 0.2402 | 0.3162 | 0.3338 | 0.92x [0.79, 1.07] | same | 1.00x | identical |
| holdout 2 | pybaselines | `noise_median()`, 5000 points | 0.366 | 0.3654 | 0.3967 | 0.92x [0.89, 0.97] | slower | 0.93x | 1e-15 of peak |
| holdout | trackpy | `bandpass()`, 512x512 | 3.403 | 3.561 | 3.649 | 0.91x [0.88, 0.94] | slower | 0.98x | 5e-16 of peak |
| holdout 2 | scikit-image | `rescale(1.5, order=3)`, 1024x1024 | 81.39 | 96.37 | 88.43 | 0.91x [0.91, 0.92] | slower | 1.09x | 6e-16 of peak |
| holdout | nilearn | `smooth_img(6)`, 64x64x36x10 float32 | 9 | 10.04 | 10.01 | 0.90x [0.88, 0.92] | slower | 1.01x | identical |
| holdout | photutils | `Background2D()`, 1024x1024 | 65.28 | 73.81 | 73.62 | 0.89x [0.88, 0.90] | slower | 1.00x | 7e-16 of peak |
| holdout 2 | NeuroKit2 | `hrv_frequency()`, 5 min | 3.752 | 3.76 | 4.686 | 0.81x [0.77, 0.83] | slower | 0.80x | 2e-16 of peak |
| first | scikit-image | `blob_dog()`, 1024x1024 | 221 | 226.5 | 276.5 | 0.80x [0.79, 0.81] | slower | 0.82x | identical |
| holdout 2 | scikit-image | `blob_doh()`, 1024x1024 | 138.7 | 145.1 | 236.3 | 0.59x [0.58, 0.60] | slower | 0.61x | identical |

31 of 83 outputs are identical to the PyPI wheel's, bit for bit. The rest must be within 1e-12 of peak.

Exception: `structural_similarity()` may differ by 1e-10, because it divides by local variances near 0, which magnifies the last bit of `uniform_filter` (SciPy divides by the window size, the new kernel multiplies by its reciprocal). Against a long double reference SciPy's error is 1.2e-11 and the new one 1.3e-11.

- first BioSPPy `ecg.ecg()`, 10 min: signal.windows.hamming, signal.filtfilt
- first HeartPy `filter_signal(bandpass)`, 10 min PPG: signal.filtfilt
- first MNE-Python `filter_data()` (default FIR), 64 ch, 5 min: signal.windows.hamming
- first MNE-Python `filter_data(method='iir')`, 64 ch, 5 min: signal.sosfiltfilt
- first MNE-Python `psd_array_welch()`, 64 ch, 5 min: signal.windows.hamming
- first MNE-Python `resample(method='polyphase')`, 64 ch, 5 min: no new kernel used
- first NeuroKit2 `ecg_process()`, 10 min: signal.fftconvolve, signal.sosfiltfilt, interpolate.ppoly_eval, ndimage.uniform_filter1d, ndimage.spline_filter1d
- first NeuroKit2 `eda_process()`, 10 min: signal.sosfiltfilt
- first ObsPy `Stream.filter(bandpass, zerophase)`, 3 ch, 1 h: signal.sosfilt
- first ObsPy detrend, taper, resample, 1 h: signal.windows.hann, signal.detrend
- first SpikeInterface `bandpass_filter()`, 64 ch float32, 10 s: signal.sosfilt
- first librosa `effects.hpss()`, 30 s: signal.windows.hann
- first librosa `feature.mfcc()`, 30 s: signal.windows.hann
- first librosa `iirt()`, 30 s: signal.sosfiltfilt
- first noisereduce `reduce_noise()`, 30 s: signal.windows.hann, signal.istft, signal.lfilter
- first pyloudnorm `integrated_loudness()`, 3 min stereo: signal.lfilter
- first scikit-image Harris corners, 1024x1024: ndimage.gaussian_filter2d, ndimage.sobel2d, ndimage.maximum_filter2d
- first scikit-image `blob_dog()`, 1024x1024: ndimage.gaussian_filter2d, ndimage.maximum_filter1d
- first scikit-image `blob_log()`, 1024x1024: ndimage.gaussian_laplace, ndimage.maximum_filter1d
- first scikit-image `canny(sigma=2)`, 1024x1024: ndimage.gaussian_filter2d, ndimage.sobel2d
- first scikit-image `median(5x5)`, 1024x1024: ndimage.median_filter
- first scikit-image `unsharp_mask(radius=5)`, 1024x1024: ndimage.gaussian_filter2d
- first scikit-image `white_tophat(15x15)`, 1024x1024: ndimage.minimum_filter2d, ndimage.maximum_filter2d
- first scikit-image distance transform + watershed, 1024x1024: ndimage.maximum_filter2d, ndimage.distance_transform_edt
- holdout 2 MNE-Python `Raw.apply_hilbert(envelope)`, 8 ch, 5 min: signal.hilbert
- holdout 2 MNE-Python `psd_array_multitaper()`, 8 ch, 30 s: no new kernel used
- holdout 2 NeuroKit2 `eog_clean()`, 2 min: signal.sosfiltfilt
- holdout 2 NeuroKit2 `hrv_frequency()`, 5 min: signal.windows.hann, signal.welch, interpolate.bspline_eval
- holdout 2 ObsPy Chebyshev low-pass and `envelope()`, 30 min: signal.sosfilt
- holdout 2 SpikeInterface `gaussian_filter()`, 32 ch float32, 5 s: no new kernel used
- holdout 2 librosa `beat_track()`, 30 s: signal.windows.hann
- holdout 2 librosa `effects.deemphasis()`, 30 s: signal.lfilter
- holdout 2 librosa `resample(polyphase)`, 30 s: no new kernel used
- holdout 2 nilearn `butterworth()`, 300x5000: signal.sosfilt
- holdout 2 photutils `find_peaks()`, 1024x1024: ndimage.maximum_filter2d
- holdout 2 pybaselines `mor()`, 5000 points: ndimage.minimum_filter1d, ndimage.maximum_filter1d
- holdout 2 pybaselines `noise_median()`, 5000 points: signal.convolve
- holdout 2 pybaselines `rolling_ball()`, 5000 points: ndimage.uniform_filter1d, ndimage.minimum_filter1d, ndimage.maximum_filter1d
- holdout 2 scikit-image `blob_doh()`, 1024x1024: ndimage.maximum_filter1d
- holdout 2 scikit-image `corner_shi_tomasi()`, 1024x1024: ndimage.gaussian_filter2d, ndimage.sobel2d
- holdout 2 scikit-image `difference_of_gaussians()`, 1024x1024: ndimage.gaussian_filter2d
- holdout 2 scikit-image `meijering()`, 1024x1024: ndimage.gaussian_filter1d
- holdout 2 scikit-image `optical_flow_ilk()`, 256x256: no new kernel used
- holdout 2 scikit-image `pyramid_reduce()`, 1024x1024: ndimage.gaussian_filter2d
- holdout 2 scikit-image `rescale(1.5, order=3)`, 1024x1024: ndimage.spline_filter2d
- holdout 2 scikit-image `shape_index()`, 1024x1024: ndimage.gaussian_filter2d
- holdout 2 scikit-image `structural_similarity()`, 1024x1024: ndimage.uniform_filter2d
- holdout 2 statsmodels `seasonal_decompose()`, 100k: no new kernel used
- holdout 2 wfdb `XQRS.detect()`, 1 min: signal.filtfilt, ndimage.maximum_filter1d
- holdout 2 wfdb `resample_sig()`, 10 min: no new kernel used
- holdout 2 yasa `bandpower()`, 8 ch, 5 min: signal.windows.hamming
- holdout 2 yasa `moving_transform()`, 10 min: no new kernel used
- holdout BioSPPy `resp.resp()`, 5 min: signal.filtfilt
- holdout HeartPy `remove_baseline_wander()`, 1 min: signal.filtfilt
- holdout MNE-Python `notch_filter(method='iir')`, 16 ch, 5 min: signal.sosfiltfilt
- holdout MNE-Python `tfr_array_morlet()`, 8 ch, 10 s: no new kernel used
- holdout NeuroKit2 `emg_process()`, 2 min: signal.filtfilt, signal.sosfiltfilt
- holdout NeuroKit2 `ppg_process()`, 2 min: signal.sosfiltfilt, interpolate.ppoly_eval, ndimage.uniform_filter1d
- holdout NeuroKit2 `rsp_process()`, 2 min: signal.hilbert, signal.sosfiltfilt, interpolate.ppoly_eval
- holdout ObsPy `Trace.decimate(5)`, 1 h: signal.sosfilt
- holdout ObsPy `Trace.filter(highpass)`, 1 h: signal.sosfilt
- holdout SpikeInterface `highpass_filter()`, 32 ch float32, 5 s: signal.sosfilt
- holdout SpikeInterface `notch_filter(60)`, 32 ch float32, 5 s: signal.lfilter
- holdout antropy `spectral_entropy(welch)`, 16 ch, 5 min: signal.windows.hann, signal.welch
- holdout librosa `effects.preemphasis()`, 30 s: no new kernel used
- holdout librosa `feature.delta()`, 30 s: signal.savgol_filter
- holdout librosa `pcen()`, 30 s: signal.lfilter
- holdout nilearn `signal.clean()` band-pass, 300x5000: no new kernel used
- holdout nilearn `smooth_img(6)`, 64x64x36x10 float32: no new kernel used
- holdout photutils `Background2D()`, 1024x1024: ndimage.spline_filter2d
- holdout photutils `DAOStarFinder()`, 1024x1024: ndimage.maximum_filter2d
- holdout scikit-image `frangi()`, 512x512 uint8: ndimage.gaussian_filter1d
- holdout scikit-image `gaussian(sigma=1)`, 512x512 uint8: ndimage.gaussian_filter2d
- holdout scikit-image `gaussian(sigma=3)`, 1024x1024 float32: no new kernel used
- holdout scikit-image `opening(disk(5))`, 512x512 uint8: no new kernel used
- holdout scikit-image `resize()` to 400x400, anti-aliased: ndimage.gaussian_filter2d
- holdout scikit-image `sobel()`, 1024x1024: no new kernel used
- holdout scikit-image `threshold_local(35)`, 1024x1024: ndimage.gaussian_filter2d
- holdout statsmodels `ArmaProcess.generate_sample()`, 100k: signal.lfilter
- holdout statsmodels `bkfilter()`, 100k: signal.fftconvolve
- holdout trackpy `bandpass()`, 512x512: ndimage.uniform_filter1d
- holdout trackpy `locate()`, 512x512: ndimage.uniform_filter1d
- holdout xarray 2-D `interp()`, 180x360 to 720x1440: no new kernel used

PROBLEMS
- pypi round 1: the machine was busy, load average 3.1
- pypi round 5: the machine was busy, load average 3.2
- rust round 1: the machine was busy, load average 3.5
- rust: first|HeartPy|`filter_signal(bandpass)`, 10 min PPG: differs from PyPI by 1e-07 of peak
- rust: first|NeuroKit2|`eda_process()`, 10 min: differs from PyPI by 1e-11 of peak
- rust: first|SpikeInterface|`bandpass_filter()`, 64 ch float32, 10 s: differs from PyPI by 9e-09 of peak
- rust: holdout 2|scikit-image|`shape_index()`, 1024x1024: differs from PyPI by 8e-12 of peak
- rust: holdout|BioSPPy|`resp.resp()`, 5 min: differs from PyPI by 8e-08 of peak
- rust: holdout|NeuroKit2|`rsp_process()`, 2 min: differs from PyPI by 3e-12 of peak
- rust: holdout|SpikeInterface|`highpass_filter()`, 32 ch float32, 5 s: differs from PyPI by 8e-11 of peak
- rust: holdout|SpikeInterface|`notch_filter(60)`, 32 ch float32, 5 s: differs from PyPI by 2e-08 of peak
