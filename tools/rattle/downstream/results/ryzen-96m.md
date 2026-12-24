# Ryzen 9 7900X3D — 96 MiB 3D V-Cache CCD (cpu 2)

10 randomized rounds, 5 builds (`pypi`, `pypi-b`, `off`, `rust`, `proved`), pinned to `cpu 2` (96 MiB 3D V-Cache CCD). Three processes in rounds 2–3 caught brief background load spikes (`load > 3.0`), flagged under `PROBLEMS`; excluding rounds 2–3 gives identical medians and geometric means within `0.01x` (`1.52x` all-calls, `1.48x` holdout 2).

```text
started 2026-12-24T04:21:28Z
commit 9bfaf1c6804c79b60c94020e9e5a316191ae92be
pinned to cpu 2, AMD Ryzen 9 7900X3D 12-Core Processor
L3 98304K, governor performance
kernel Linux 7.3.6-11-omarchy, Python 3.14.2
```

10 rounds. The PyPI wheel against itself: median ratio 1.001x, 95% of calls within 1.5%, worst 2.1%.
Highest load average at the end of a process 15.8, most preemptions in one 3137.
A call counts as faster or slower if its 95% interval excludes 1 and its median is beyond 1.5%.

| Calls | Build | Geometric mean | Median | Faster | Same | Slower |
|---|---|--:|--:|--:|--:|--:|
| all calls (83) | fork, kernels off | 0.98x [0.96, 1.00] | 1.00x [0.99, 1.00] | 9 | 55 | 19 |
| all calls (83) | Rust | 1.46x [1.30, 1.65] | 1.10x [1.04, 1.37] | 55 | 17 | 11 |
| all calls (83) | Rattle | 1.52x [1.34, 1.74] | 1.15x [1.04, 1.37] | 57 | 15 | 11 |
| holdout 2 (28) | fork, kernels off | 0.96x [0.92, 1.00] | 1.00x [0.99, 1.00] | 2 | 18 | 8 |
| holdout 2 (28) | Rust | 1.42x [1.14, 1.84] | 1.03x [0.99, 1.38] | 14 | 8 | 6 |
| holdout 2 (28) | Rattle | 1.48x [1.17, 1.93] | 1.03x [0.99, 1.40] | 15 | 7 | 6 |
| holdout (31) | fork, kernels off | 0.99x [0.97, 1.01] | 1.00x [0.99, 1.01] | 5 | 21 | 5 |
| holdout (31) | Rust | 1.48x [1.24, 1.80] | 1.12x [1.02, 1.69] | 20 | 8 | 3 |
| holdout (31) | Rattle | 1.54x [1.26, 1.91] | 1.15x [1.02, 1.69] | 21 | 7 | 3 |
| first (24) | fork, kernels off | 0.99x [0.98, 1.00] | 1.00x [0.99, 1.01] | 2 | 16 | 6 |
| first (24) | Rust | 1.47x [1.22, 1.82] | 1.36x [1.04, 1.46] | 21 | 1 | 2 |
| first (24) | Rattle | 1.54x [1.26, 1.96] | 1.37x [1.04, 1.55] | 21 | 1 | 2 |

| Set | Package | Call | PyPI ms | fork, kernels off ms | Rust ms | Rattle ms | Rattle speedup, 95% interval | Verdict | vs kernels off | Output vs PyPI |
|---|---|---|--:|--:|--:|--:|--:|---|--:|---|
| holdout 2 | scikit-image | `corner_shi_tomasi()`, 1024x1024 | 80.78 | 80.02 | 10.05 | 8.974 | 8.91x [8.13, 9.43] | faster | 8.85x | 7e-16 of peak |
| first | scikit-image | `white_tophat(15x15)`, 1024x1024 | 36.24 | 36.64 | 5.227 | 4.366 | 8.35x [8.14, 8.51] | faster | 8.43x | identical |
| holdout | scikit-image | `gaussian(sigma=1)`, 512x512 uint8 | 4.024 | 3.754 | 0.6208 | 0.5065 | 7.77x [7.24, 8.27] | faster | 7.50x | identical |
| holdout 2 | photutils | `find_peaks()`, 1024x1024 | 25.82 | 25.86 | 4.718 | 4.163 | 6.18x [6.03, 6.35] | faster | 6.19x | identical |
| holdout | scikit-image | `resize()` to 400x400, anti-aliased | 17.59 | 17.2 | 3.678 | 3.31 | 5.37x [5.06, 5.43] | faster | 5.29x | 4e-16 of peak |
| first | scikit-image | `canny(sigma=2)`, 1024x1024 | 75.12 | 73.79 | 16.02 | 14.25 | 5.21x [4.66, 5.30] | faster | 5.11x | identical |
| holdout | librosa | `feature.delta()`, 30 s | 0.2963 | 0.2964 | 0.06604 | 0.06124 | 4.81x [4.78, 4.88] | faster | 4.81x | 5e-15 of peak |
| holdout 2 | scikit-image | `difference_of_gaussians()`, 1024x1024 | 64.8 | 64.05 | 17.97 | 14.06 | 4.57x [4.51, 5.01] | faster | 4.51x | 1e-15 of peak |
| holdout | scikit-image | `threshold_local(35)`, 1024x1024 | 29.22 | 29.19 | 8.604 | 6.442 | 4.51x [4.31, 4.56] | faster | 4.49x | 3e-16 of peak |
| first | scikit-image | `unsharp_mask(radius=5)`, 1024x1024 | 27.9 | 27.8 | 8.27 | 6.363 | 4.44x [4.31, 4.51] | faster | 4.46x | 7e-16 of peak |
| holdout 2 | scikit-image | `structural_similarity()`, 1024x1024 | 88.33 | 88.68 | 21.51 | 20.56 | 4.28x [3.75, 6.80] | faster | 4.30x | 1e-11 of peak |
| holdout 2 | scikit-image | `pyramid_reduce()`, 1024x1024 | 19.08 | 18.7 | 4.927 | 4.69 | 4.10x [3.91, 4.38] | faster | 3.96x | identical |
| holdout | photutils | `DAOStarFinder()`, 1024x1024 | 68.6 | 69.03 | 24.51 | 23.5 | 2.91x [2.88, 2.95] | faster | 2.92x | identical |
| holdout | MNE-Python | `notch_filter(method='iir')`, 16 ch, 5 min | 27.77 | 27.41 | 13.47 | 10.4 | 2.55x [2.53, 2.77] | faster | 2.55x | identical |
| holdout 2 | scikit-image | `meijering()`, 1024x1024 | 714.6 | 713.6 | 338.3 | 289.5 | 2.47x [2.45, 2.49] | faster | 2.46x | 7e-16 of peak |
| holdout 2 | scikit-image | `shape_index()`, 1024x1024 | 26.27 | 25.78 | 10.86 | 10.6 | 2.40x [2.20, 2.75] | faster | 2.41x | identical |
| first | scikit-image | `median(5x5)`, 1024x1024 | 188 | 184.4 | 80.74 | 86.67 | 2.18x [2.16, 2.21] | faster | 2.15x | identical |
| holdout | statsmodels | `ArmaProcess.generate_sample()`, 100k | 0.4451 | 0.4492 | 0.2093 | 0.2097 | 2.11x [2.10, 2.15] | faster | 2.16x | identical |
| first | MNE-Python | `filter_data(method='iir')`, 64 ch, 5 min | 117.2 | 116.4 | 72.04 | 58.22 | 2.02x [1.97, 2.06] | faster | 2.01x | identical |
| holdout 2 | nilearn | `butterworth()`, 300x5000 | 20.56 | 20.96 | 12.49 | 10.52 | 1.96x [1.86, 2.09] | faster | 1.98x | identical |
| holdout | SpikeInterface | `highpass_filter()`, 32 ch float32, 5 s | 54.61 | 55.04 | 31.3 | 27.64 | 1.94x [1.87, 2.04] | faster | 1.96x | identical |
| holdout | scikit-image | `frangi()`, 512x512 uint8 | 385.8 | 386.6 | 227.5 | 200.1 | 1.93x [1.92, 1.94] | faster | 1.92x | 1e-15 of peak |
| holdout | HeartPy | `remove_baseline_wander()`, 1 min | 0.1879 | 0.1867 | 0.1075 | 0.1083 | 1.74x [1.70, 1.76] | faster | 1.73x | identical |
| first | scikit-image | Harris corners, 1024x1024 | 207.6 | 212.1 | 120.3 | 118.4 | 1.74x [1.70, 1.76] | faster | 1.75x | identical |
| first | SpikeInterface | `bandpass_filter()`, 64 ch float32, 10 s | 281.6 | 281.3 | 191.6 | 167 | 1.69x [1.66, 1.88] | faster | 1.68x | identical |
| holdout | antropy | `spectral_entropy(welch)`, 16 ch, 5 min | 30.46 | 31.57 | 17.21 | 18.14 | 1.69x [1.64, 1.71] | faster | 1.74x | 6e-16 of peak |
| holdout 2 | NeuroKit2 | `eog_clean()`, 2 min | 0.9445 | 0.941 | 0.6096 | 0.6026 | 1.57x [1.54, 1.61] | faster | 1.56x | identical |
| first | scikit-image | distance transform + watershed, 1024x1024 | 128.9 | 131.6 | 87.9 | 87.86 | 1.46x [1.42, 1.50] | faster | 1.50x | identical |
| first | scikit-image | `blob_log()`, 1024x1024 | 623.3 | 625.3 | 442.2 | 432.3 | 1.45x [1.43, 1.47] | faster | 1.45x | identical |
| first | HeartPy | `filter_signal(bandpass)`, 10 min PPG | 1.55 | 1.546 | 1.094 | 1.088 | 1.43x [1.42, 1.43] | faster | 1.42x | identical |
| holdout | BioSPPy | `resp.resp()`, 5 min | 1.125 | 1.128 | 0.799 | 0.7975 | 1.42x [1.40, 1.43] | faster | 1.42x | identical |
| first | pyloudnorm | `integrated_loudness()`, 3 min stereo | 244.1 | 243.8 | 177.5 | 177.3 | 1.38x [1.37, 1.38] | faster | 1.37x | identical |
| first | ObsPy | detrend, taper, resample, 1 h | 14.35 | 14.63 | 10.48 | 10.44 | 1.37x [1.37, 1.38] | faster | 1.40x | 6e-16 of peak |
| first | scikit-image | `blob_dog()`, 1024x1024 | 332.8 | 333.5 | 247.2 | 244.5 | 1.37x [1.32, 1.38] | faster | 1.37x | identical |
| holdout | ObsPy | `Trace.filter(highpass)`, 1 h | 2.131 | 2.136 | 1.568 | 1.57 | 1.35x [1.34, 1.36] | faster | 1.35x | identical |
| holdout | librosa | `pcen()`, 30 s | 1.457 | 1.463 | 1.148 | 1.161 | 1.27x [1.24, 1.33] | faster | 1.27x | identical |
| holdout 2 | scikit-image | `rescale(1.5, order=3)`, 1024x1024 | 105.3 | 102.2 | 84.63 | 84.55 | 1.24x [1.24, 1.25] | faster | 1.21x | 3e-16 of peak |
| first | ObsPy | `Stream.filter(bandpass, zerophase)`, 3 ch, 1 h | 12.49 | 12.46 | 11.98 | 10.03 | 1.24x [1.24, 1.25] | faster | 1.24x | identical |
| first | librosa | `iirt()`, 30 s | 315.4 | 315.8 | 287.2 | 259.2 | 1.21x [1.20, 1.23] | faster | 1.21x | identical |
| holdout 2 | MNE-Python | `Raw.apply_hilbert(envelope)`, 8 ch, 5 min | 17.65 | 30.57 | 15.04 | 14.71 | 1.20x [1.19, 1.22] | faster | 2.07x | 8e-16 of peak |
| holdout | NeuroKit2 | `rsp_process()`, 2 min | 40.5 | 41.61 | 34.21 | 33.89 | 1.19x [1.18, 1.20] | faster | 1.23x | identical |
| holdout | ObsPy | `Trace.decimate(5)`, 1 h | 3.77 | 3.695 | 3.32 | 3.244 | 1.15x [1.15, 1.18] | faster | 1.14x | identical |
| holdout 2 | pybaselines | `noise_median()`, 5000 points | 0.5624 | 0.5565 | 0.5496 | 0.5113 | 1.11x [1.09, 1.13] | faster | 1.09x | 1e-15 of peak |
| holdout | SpikeInterface | `notch_filter(60)`, 32 ch float32, 5 s | 48.85 | 49.52 | 44.17 | 44.05 | 1.11x [1.10, 1.13] | faster | 1.12x | identical |
| holdout 2 | wfdb | `XQRS.detect()`, 1 min | 3.03 | 3.044 | 2.758 | 2.751 | 1.10x [1.09, 1.11] | faster | 1.11x | identical |
| holdout | scikit-image | `sobel()`, 1024x1024 | 11.34 | 10.27 | 10.36 | 10.42 | 1.08x [1.06, 1.10] | faster | 0.98x | identical |
| holdout | nilearn | `smooth_img(6)`, 64x64x36x10 float32 | 12.86 | 12.41 | 12.37 | 12.28 | 1.05x [1.03, 1.05] | faster | 1.01x | identical |
| first | NeuroKit2 | `eda_process()`, 10 min | 44.82 | 45.51 | 43.11 | 42.89 | 1.05x [1.03, 1.06] | faster | 1.06x | identical |
| first | NeuroKit2 | `ecg_process()`, 10 min | 1490 | 1521 | 1434 | 1423 | 1.05x [1.03, 1.06] | faster | 1.05x | identical |
| first | noisereduce | `reduce_noise()`, 30 s | 227.9 | 233.3 | 219 | 218.7 | 1.04x [1.02, 1.05] | faster | 1.07x | identical |
| first | MNE-Python | `psd_array_welch()`, 64 ch, 5 min | 43.8 | 43.68 | 42.54 | 42.25 | 1.04x [1.02, 1.05] | faster | 1.02x | 4e-16 of peak |
| holdout | trackpy | `bandpass()`, 512x512 | 7.855 | 7.689 | 7.88 | 7.788 | 1.04x [0.96, 1.07] | same | 1.02x | 4e-16 of peak |
| holdout | librosa | `effects.preemphasis()`, 30 s | 0.1705 | 0.1688 | 0.1696 | 0.1669 | 1.03x [1.00, 1.09] | faster | 1.02x | identical |
| holdout 2 | librosa | `effects.deemphasis()`, 30 s | 39.47 | 39.51 | 38.34 | 38.35 | 1.03x [1.03, 1.03] | faster | 1.03x | identical |
| holdout 2 | SpikeInterface | `gaussian_filter()`, 32 ch float32, 5 s | 127.8 | 126.3 | 123 | 122.3 | 1.03x [1.01, 1.06] | faster | 1.03x | identical |
| first | MNE-Python | `resample(method='polyphase')`, 64 ch, 5 min | 77.2 | 75.43 | 75.65 | 75.21 | 1.02x [1.02, 1.03] | faster | 1.00x | identical |
| holdout | trackpy | `locate()`, 512x512 | 17.03 | 16.77 | 17.07 | 16.86 | 1.02x [0.98, 1.03] | same | 0.99x | identical |
| holdout | NeuroKit2 | `ppg_process()`, 2 min | 46.95 | 47 | 46.08 | 45.9 | 1.02x [1.00, 1.04] | faster | 1.02x | identical |
| first | BioSPPy | `ecg.ecg()`, 10 min | 140.2 | 137.8 | 137.4 | 137.6 | 1.02x [1.01, 1.05] | faster | 1.02x | 9e-16 of peak |
| first | librosa | `effects.hpss()`, 30 s | 865.7 | 855.3 | 855.2 | 853.1 | 1.01x [1.01, 1.02] | same | 1.00x | identical |
| holdout 2 | yasa | `moving_transform()`, 10 min | 0.6172 | 0.6197 | 0.6158 | 0.6065 | 1.01x [1.00, 1.02] | same | 1.02x | identical |
| holdout | scikit-image | `gaussian(sigma=3)`, 1024x1024 float32 | 21.95 | 21.86 | 21.91 | 21.66 | 1.00x [0.99, 1.04] | same | 1.01x | identical |
| holdout 2 | statsmodels | `seasonal_decompose()`, 100k | 1.131 | 1.146 | 1.141 | 1.135 | 1.00x [0.97, 1.02] | same | 1.01x | identical |
| holdout 2 | librosa | `beat_track()`, 30 s | 20.77 | 20.69 | 20.76 | 20.83 | 1.00x [0.99, 1.01] | same | 1.00x | identical |
| holdout 2 | librosa | `resample(polyphase)`, 30 s | 5.789 | 5.762 | 5.783 | 5.785 | 1.00x [0.99, 1.02] | same | 1.00x | identical |
| holdout | photutils | `Background2D()`, 1024x1024 | 72.41 | 73.13 | 73.1 | 72.99 | 1.00x [0.99, 1.00] | same | 1.00x | identical |
| holdout | xarray | 2-D `interp()`, 180x360 to 720x1440 | 3.319 | 3.337 | 3.321 | 3.33 | 0.99x [0.99, 1.01] | same | 1.00x | identical |
| holdout 2 | scikit-image | `optical_flow_ilk()`, 256x256 | 164.4 | 165.5 | 166 | 166.1 | 0.99x [0.98, 1.00] | same | 1.00x | identical |
| holdout | NeuroKit2 | `emg_process()`, 2 min | 1492 | 1521 | 1499 | 1503 | 0.99x [0.98, 1.00] | same | 1.01x | identical |
| holdout 2 | yasa | `bandpower()`, 8 ch, 5 min | 22.04 | 22.47 | 22.37 | 22.36 | 0.99x [0.96, 0.99] | same | 1.00x | 3e-16 of peak |
| holdout 2 | pybaselines | `rolling_ball()`, 5000 points | 0.2291 | 0.2426 | 0.2335 | 0.2327 | 0.98x [0.95, 1.00] | slower | 1.06x | 2e-16 of peak |
| holdout | nilearn | `signal.clean()` band-pass, 300x5000 | 992.5 | 1001 | 1009 | 1011 | 0.98x [0.97, 1.00] | slower | 0.99x | identical |
| first | librosa | `feature.mfcc()`, 30 s | 11.19 | 11.42 | 11.34 | 11.45 | 0.98x [0.97, 0.98] | slower | 1.00x | identical |
| holdout | MNE-Python | `tfr_array_morlet()`, 8 ch, 10 s | 6.673 | 6.916 | 6.882 | 6.866 | 0.97x [0.96, 1.04] | same | 1.01x | identical |
| holdout | statsmodels | `bkfilter()`, 100k | 1.655 | 2.225 | 1.55 | 1.72 | 0.97x [0.94, 0.98] | slower | 1.30x | 3e-14 of peak |
| holdout 2 | MNE-Python | `psd_array_multitaper()`, 8 ch, 30 s | 29.67 | 30.75 | 30.73 | 30.76 | 0.96x [0.96, 0.97] | slower | 1.00x | 3e-16 of peak |
| first | MNE-Python | `filter_data()` (default FIR), 64 ch, 5 min | 120.2 | 131.7 | 138.5 | 130.8 | 0.92x [0.91, 0.93] | slower | 1.00x | 5e-16 of peak |
| holdout 2 | ObsPy | Chebyshev low-pass and `envelope()`, 30 min | 4.279 | 4.762 | 4.707 | 4.636 | 0.92x [0.91, 0.94] | slower | 1.04x | identical |
| holdout 2 | pybaselines | `mor()`, 5000 points | 0.1057 | 0.1187 | 0.1153 | 0.1166 | 0.92x [0.87, 1.01] | same | 1.02x | identical |
| holdout | scikit-image | `opening(disk(5))`, 512x512 uint8 | 26.77 | 30.47 | 30.6 | 30.26 | 0.88x [0.85, 0.94] | slower | 1.00x | identical |
| holdout 2 | scikit-image | `blob_doh()`, 1024x1024 | 199.9 | 200 | 223.4 | 232.7 | 0.86x [0.85, 0.88] | slower | 0.87x | identical |
| holdout 2 | wfdb | `resample_sig()`, 10 min | 2.409 | 3.054 | 3.11 | 3.071 | 0.78x [0.77, 0.80] | slower | 1.00x | identical |
| holdout 2 | NeuroKit2 | `hrv_frequency()`, 5 min | 5.151 | 5.27 | 7.635 | 7.062 | 0.73x [0.72, 0.73] | slower | 0.75x | 6e-17 of peak |

60 of 83 outputs are identical to the PyPI wheel's, bit for bit. The rest must be within 1e-12 of peak.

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
- off round 3: the machine was busy, load average 9.0
- rust round 2: the machine was busy, load average 15.8
- pypi round 2: the machine was busy, load average 3.4
