# Ryzen 9 7900X3D — 32 MiB L3 CCD (cpu 6)

10 randomized rounds, 5 builds (`pypi`, `pypi-b`, `off`, `rust`, `proved`), pinned to `cpu 6` (standard 32 MiB L3 CCD). `report.py` exited 0 with no problems.

```text
started 2026-12-24T06:02:00Z
commit 9bfaf1c6804c79b60c94020e9e5a316191ae92be
pinned to cpu 6, AMD Ryzen 9 7900X3D 12-Core Processor
L3 32768K, governor performance
kernel Linux 7.3.6-11-omarchy, Python 3.14.2
```

10 rounds. The PyPI wheel against itself: median ratio 1.000x, 95% of calls within 1.2%, worst 2.5%.
Highest load average at the end of a process 1.4, most preemptions in one 1391.
A call counts as faster or slower if its 95% interval excludes 1 and its median is beyond 1.2%.

| Calls | Build | Geometric mean | Median | Faster | Same | Slower |
|---|---|--:|--:|--:|--:|--:|
| all calls (83) | fork, kernels off | 0.98x [0.96, 1.00] | 1.00x [0.99, 1.00] | 8 | 58 | 17 |
| all calls (83) | Rust | 1.43x [1.28, 1.62] | 1.10x [1.03, 1.35] | 56 | 16 | 11 |
| all calls (83) | Rattle | 1.49x [1.32, 1.70] | 1.12x [1.03, 1.36] | 54 | 17 | 12 |
| holdout 2 (28) | fork, kernels off | 0.96x [0.91, 0.99] | 1.00x [0.99, 1.00] | 3 | 17 | 8 |
| holdout 2 (28) | Rust | 1.38x [1.12, 1.75] | 1.02x [0.99, 1.34] | 15 | 6 | 7 |
| holdout 2 (28) | Rattle | 1.42x [1.14, 1.84] | 1.03x [0.99, 1.36] | 14 | 7 | 7 |
| holdout (31) | fork, kernels off | 0.99x [0.96, 1.01] | 1.00x [0.99, 1.01] | 2 | 24 | 5 |
| holdout (31) | Rust | 1.47x [1.24, 1.80] | 1.12x [1.01, 1.60] | 20 | 8 | 3 |
| holdout (31) | Rattle | 1.52x [1.25, 1.90] | 1.12x [1.01, 1.76] | 19 | 8 | 4 |
| first (24) | fork, kernels off | 0.99x [0.99, 1.00] | 1.00x [0.99, 1.00] | 3 | 17 | 4 |
| first (24) | Rust | 1.45x [1.21, 1.81] | 1.31x [1.03, 1.43] | 21 | 2 | 1 |
| first (24) | Rattle | 1.52x [1.25, 1.94] | 1.32x [1.04, 1.49] | 21 | 2 | 1 |

| Set | Package | Call | PyPI ms | fork, kernels off ms | Rust ms | Rattle ms | Rattle speedup, 95% interval | Verdict | vs kernels off | Output vs PyPI |
|---|---|---|--:|--:|--:|--:|--:|---|--:|---|
| first | scikit-image | `white_tophat(15x15)`, 1024x1024 | 35.24 | 36 | 4.657 | 3.977 | 8.80x [8.40, 9.30] | faster | 9.11x | identical |
| holdout | scikit-image | `gaussian(sigma=1)`, 512x512 uint8 | 3.367 | 3.537 | 0.4942 | 0.4032 | 8.70x [8.04, 9.10] | faster | 8.97x | identical |
| holdout 2 | photutils | `find_peaks()`, 1024x1024 | 25.19 | 25.29 | 4.043 | 3.711 | 6.78x [6.63, 6.98] | faster | 6.84x | identical |
| holdout 2 | scikit-image | `corner_shi_tomasi()`, 1024x1024 | 75.54 | 74.69 | 13.28 | 12.16 | 6.13x [5.98, 6.50] | faster | 6.12x | 7e-16 of peak |
| holdout | scikit-image | `resize()` to 400x400, anti-aliased | 15.73 | 15.63 | 3.236 | 2.923 | 5.35x [5.21, 5.50] | faster | 5.37x | 4e-16 of peak |
| holdout | librosa | `feature.delta()`, 30 s | 0.2654 | 0.2703 | 0.06272 | 0.05769 | 4.58x [4.55, 4.67] | faster | 4.65x | 5e-15 of peak |
| first | scikit-image | `canny(sigma=2)`, 1024x1024 | 70.1 | 69.78 | 17.3 | 15.44 | 4.55x [4.02, 4.66] | faster | 4.50x | identical |
| holdout 2 | scikit-image | `difference_of_gaussians()`, 1024x1024 | 61.05 | 60.7 | 18.04 | 13.28 | 4.54x [4.40, 4.95] | faster | 4.56x | 1e-15 of peak |
| holdout | scikit-image | `threshold_local(35)`, 1024x1024 | 27.04 | 27.17 | 8.256 | 5.94 | 4.51x [4.34, 4.71] | faster | 4.55x | 3e-16 of peak |
| first | scikit-image | `unsharp_mask(radius=5)`, 1024x1024 | 25.92 | 25.95 | 7.887 | 5.833 | 4.48x [4.20, 4.68] | faster | 4.52x | 7e-16 of peak |
| holdout 2 | scikit-image | `pyramid_reduce()`, 1024x1024 | 17.16 | 16.62 | 4.319 | 4.035 | 4.20x [4.13, 4.38] | faster | 4.11x | identical |
| holdout 2 | scikit-image | `structural_similarity()`, 1024x1024 | 89.64 | 89.19 | 24.81 | 25.08 | 3.55x [3.29, 5.37] | faster | 3.59x | 1e-11 of peak |
| holdout | photutils | `DAOStarFinder()`, 1024x1024 | 64.47 | 64.63 | 23.07 | 22.45 | 2.85x [2.72, 2.89] | faster | 2.85x | identical |
| holdout 2 | scikit-image | `meijering()`, 1024x1024 | 677.2 | 675.1 | 326.6 | 283.5 | 2.39x [2.36, 2.44] | faster | 2.38x | 7e-16 of peak |
| first | scikit-image | `median(5x5)`, 1024x1024 | 184.7 | 181.6 | 78.8 | 84.6 | 2.18x [2.18, 2.21] | faster | 2.14x | identical |
| holdout | statsmodels | `ArmaProcess.generate_sample()`, 100k | 0.4296 | 0.4382 | 0.2022 | 0.2016 | 2.13x [2.11, 2.14] | faster | 2.17x | identical |
| holdout | antropy | `spectral_entropy(welch)`, 16 ch, 5 min | 35.56 | 36.55 | 15.66 | 16.65 | 2.13x [2.11, 2.15] | faster | 2.17x | 6e-16 of peak |
| holdout | MNE-Python | `notch_filter(method='iir')`, 16 ch, 5 min | 29.47 | 28.78 | 16.93 | 13.81 | 2.07x [2.04, 2.31] | faster | 2.08x | identical |
| first | MNE-Python | `filter_data(method='iir')`, 64 ch, 5 min | 121 | 121.1 | 75.99 | 62.79 | 1.92x [1.89, 1.95] | faster | 1.93x | identical |
| holdout | scikit-image | `frangi()`, 512x512 uint8 | 365.5 | 364.9 | 217.9 | 192.2 | 1.90x [1.87, 1.93] | faster | 1.89x | 1e-15 of peak |
| holdout 2 | scikit-image | `shape_index()`, 1024x1024 | 28.85 | 28.75 | 15.85 | 15.62 | 1.80x [1.72, 1.88] | faster | 1.81x | identical |
| holdout | HeartPy | `remove_baseline_wander()`, 1 min | 0.1794 | 0.1806 | 0.1027 | 0.1013 | 1.77x [1.75, 1.81] | faster | 1.79x | identical |
| holdout | SpikeInterface | `highpass_filter()`, 32 ch float32, 5 s | 56.23 | 55.87 | 35.11 | 32.32 | 1.73x [1.64, 1.86] | faster | 1.70x | identical |
| holdout 2 | nilearn | `butterworth()`, 300x5000 | 22.07 | 22.09 | 15.17 | 13.01 | 1.71x [1.68, 1.75] | faster | 1.71x | identical |
| first | scikit-image | Harris corners, 1024x1024 | 199.8 | 201.7 | 117.1 | 115.6 | 1.69x [1.67, 1.75] | faster | 1.71x | identical |
| first | SpikeInterface | `bandpass_filter()`, 64 ch float32, 10 s | 278.4 | 277.1 | 205.1 | 179.7 | 1.56x [1.54, 1.58] | faster | 1.54x | identical |
| holdout 2 | NeuroKit2 | `eog_clean()`, 2 min | 0.8827 | 0.8912 | 0.5861 | 0.5906 | 1.50x [1.47, 1.52] | faster | 1.51x | identical |
| first | ObsPy | detrend, taper, resample, 1 h | 14.01 | 14.04 | 9.731 | 9.731 | 1.44x [1.42, 1.46] | faster | 1.44x | 6e-16 of peak |
| first | HeartPy | `filter_signal(bandpass)`, 10 min PPG | 1.488 | 1.487 | 1.033 | 1.031 | 1.44x [1.42, 1.46] | faster | 1.44x | identical |
| first | scikit-image | `blob_log()`, 1024x1024 | 595.2 | 596.4 | 424.6 | 413.8 | 1.44x [1.42, 1.45] | faster | 1.44x | identical |
| first | scikit-image | distance transform + watershed, 1024x1024 | 133.6 | 137.5 | 94.35 | 93.68 | 1.43x [1.41, 1.45] | faster | 1.47x | identical |
| holdout | BioSPPy | `resp.resp()`, 5 min | 1.061 | 1.056 | 0.7463 | 0.7403 | 1.43x [1.42, 1.44] | faster | 1.43x | identical |
| holdout | ObsPy | `Trace.filter(highpass)`, 1 h | 2.066 | 2.069 | 1.519 | 1.525 | 1.36x [1.35, 1.36] | faster | 1.36x | identical |
| first | scikit-image | `blob_dog()`, 1024x1024 | 321.7 | 323.2 | 245.6 | 242.5 | 1.33x [1.31, 1.33] | faster | 1.33x | identical |
| first | pyloudnorm | `integrated_loudness()`, 3 min stereo | 245.4 | 245.7 | 185.8 | 185.8 | 1.32x [1.32, 1.32] | faster | 1.32x | identical |
| holdout | librosa | `pcen()`, 30 s | 1.312 | 1.326 | 1.041 | 1.04 | 1.27x [1.25, 1.27] | faster | 1.27x | identical |
| holdout 2 | scikit-image | `rescale(1.5, order=3)`, 1024x1024 | 98.81 | 94.93 | 80.12 | 80.27 | 1.23x [1.22, 1.24] | faster | 1.18x | 3e-16 of peak |
| first | librosa | `iirt()`, 30 s | 325.6 | 326.4 | 292.7 | 265.2 | 1.23x [1.21, 1.25] | faster | 1.23x | identical |
| first | ObsPy | `Stream.filter(bandpass, zerophase)`, 3 ch, 1 h | 12.41 | 12.4 | 12.2 | 10.32 | 1.20x [1.19, 1.23] | faster | 1.21x | identical |
| holdout | NeuroKit2 | `rsp_process()`, 2 min | 37.94 | 39.23 | 32.31 | 32.33 | 1.17x [1.17, 1.18] | faster | 1.22x | identical |
| holdout 2 | MNE-Python | `Raw.apply_hilbert(envelope)`, 8 ch, 5 min | 16.5 | 28.5 | 14.79 | 14.55 | 1.13x [1.10, 1.15] | faster | 1.95x | 8e-16 of peak |
| holdout | scikit-image | `sobel()`, 1024x1024 | 11.17 | 9.825 | 9.923 | 9.914 | 1.12x [1.09, 1.15] | faster | 0.99x | identical |
| holdout 2 | pybaselines | `noise_median()`, 5000 points | 0.5341 | 0.5335 | 0.5194 | 0.4797 | 1.11x [1.09, 1.14] | faster | 1.10x | 1e-15 of peak |
| holdout 2 | wfdb | `XQRS.detect()`, 1 min | 2.839 | 2.847 | 2.573 | 2.571 | 1.10x [1.10, 1.11] | faster | 1.10x | identical |
| holdout | ObsPy | `Trace.decimate(5)`, 1 h | 3.398 | 3.396 | 3.239 | 3.125 | 1.09x [1.07, 1.10] | faster | 1.08x | identical |
| first | MNE-Python | `psd_array_welch()`, 64 ch, 5 min | 42.69 | 42.25 | 41.53 | 41.03 | 1.04x [1.03, 1.05] | faster | 1.04x | 4e-16 of peak |
| first | NeuroKit2 | `ecg_process()`, 10 min | 1466 | 1474 | 1399 | 1403 | 1.04x [1.03, 1.05] | faster | 1.05x | identical |
| first | NeuroKit2 | `eda_process()`, 10 min | 44.04 | 44.43 | 42.04 | 42.23 | 1.04x [1.03, 1.06] | faster | 1.05x | identical |
| holdout 2 | librosa | `effects.deemphasis()`, 30 s | 39.06 | 39 | 37.89 | 37.91 | 1.03x [1.03, 1.03] | faster | 1.03x | identical |
| holdout 2 | librosa | `beat_track()`, 30 s | 21.48 | 21.03 | 21.29 | 21.09 | 1.02x [1.00, 1.04] | same | 1.00x | identical |
| first | BioSPPy | `ecg.ecg()`, 10 min | 129.8 | 134.3 | 127.3 | 128.8 | 1.02x [0.99, 1.04] | same | 1.03x | 9e-16 of peak |
| holdout | xarray | 2-D `interp()`, 180x360 to 720x1440 | 4.564 | 4.576 | 4.502 | 4.531 | 1.02x [0.96, 1.04] | same | 0.99x | identical |
| first | MNE-Python | `resample(method='polyphase')`, 64 ch, 5 min | 73.95 | 72.4 | 71.95 | 72.78 | 1.02x [1.01, 1.03] | faster | 1.00x | identical |
| holdout | nilearn | `smooth_img(6)`, 64x64x36x10 float32 | 10.84 | 10.61 | 10.61 | 10.63 | 1.02x [1.01, 1.03] | faster | 1.00x | identical |
| first | librosa | `effects.hpss()`, 30 s | 842.5 | 827.2 | 825.2 | 824.8 | 1.02x [1.01, 1.02] | faster | 1.00x | identical |
| first | noisereduce | `reduce_noise()`, 30 s | 265.2 | 274.3 | 262.7 | 261.5 | 1.01x [1.00, 1.04] | faster | 1.04x | identical |
| holdout | NeuroKit2 | `ppg_process()`, 2 min | 45.64 | 45.2 | 44.53 | 44.78 | 1.01x [1.00, 1.04] | faster | 1.01x | identical |
| holdout | photutils | `Background2D()`, 1024x1024 | 69.62 | 69.01 | 68.98 | 68.92 | 1.01x [1.00, 1.02] | same | 1.00x | identical |
| holdout 2 | SpikeInterface | `gaussian_filter()`, 32 ch float32, 5 s | 167.4 | 166.5 | 164.7 | 167.8 | 1.00x [0.99, 1.03] | same | 1.01x | identical |
| holdout | librosa | `effects.preemphasis()`, 30 s | 0.1593 | 0.1555 | 0.1534 | 0.1582 | 1.00x [0.98, 1.03] | same | 1.00x | identical |
| holdout | NeuroKit2 | `emg_process()`, 2 min | 1424 | 1419 | 1428 | 1431 | 1.00x [0.98, 1.02] | same | 1.00x | identical |
| holdout 2 | yasa | `moving_transform()`, 10 min | 0.568 | 0.5684 | 0.5652 | 0.5675 | 1.00x [0.99, 1.00] | same | 1.00x | identical |
| holdout | scikit-image | `gaussian(sigma=3)`, 1024x1024 float32 | 19.75 | 19.61 | 19.67 | 19.69 | 1.00x [0.96, 1.05] | same | 0.98x | identical |
| holdout 2 | librosa | `resample(polyphase)`, 30 s | 5.341 | 5.348 | 5.337 | 5.345 | 1.00x [0.99, 1.01] | same | 1.00x | identical |
| holdout | trackpy | `locate()`, 512x512 | 15.69 | 15.65 | 15.97 | 15.91 | 1.00x [0.98, 1.01] | same | 0.99x | identical |
| first | librosa | `feature.mfcc()`, 30 s | 10.6 | 10.68 | 10.7 | 10.64 | 0.99x [0.97, 1.01] | same | 1.00x | identical |
| holdout | nilearn | `signal.clean()` band-pass, 300x5000 | 952.4 | 968.1 | 970.2 | 972.6 | 0.99x [0.95, 1.00] | same | 0.99x | identical |
| holdout 2 | yasa | `bandpower()`, 8 ch, 5 min | 23.82 | 24.09 | 24.05 | 24.04 | 0.99x [0.98, 1.01] | same | 1.00x | 3e-16 of peak |
| holdout 2 | statsmodels | `seasonal_decompose()`, 100k | 0.9989 | 1.002 | 1 | 1.007 | 0.99x [0.98, 1.00] | same | 0.99x | identical |
| holdout 2 | scikit-image | `optical_flow_ilk()`, 256x256 | 153 | 155.1 | 155.2 | 155.6 | 0.98x [0.97, 0.99] | slower | 1.00x | identical |
| holdout | trackpy | `bandpass()`, 512x512 | 7.184 | 6.987 | 7.077 | 7.188 | 0.98x [0.95, 1.04] | same | 0.98x | 4e-16 of peak |
| holdout | SpikeInterface | `notch_filter(60)`, 32 ch float32, 5 s | 65.91 | 64.59 | 67.36 | 67.4 | 0.97x [0.95, 0.98] | slower | 0.96x | identical |
| holdout | MNE-Python | `tfr_array_morlet()`, 8 ch, 10 s | 5.971 | 6.171 | 6.208 | 6.158 | 0.97x [0.97, 0.98] | slower | 1.00x | identical |
| holdout | statsmodels | `bkfilter()`, 100k | 1.417 | 1.894 | 1.307 | 1.469 | 0.97x [0.95, 0.99] | slower | 1.29x | 3e-14 of peak |
| holdout 2 | pybaselines | `rolling_ball()`, 5000 points | 0.2126 | 0.2288 | 0.2226 | 0.2196 | 0.97x [0.96, 0.98] | slower | 1.05x | 2e-16 of peak |
| holdout 2 | MNE-Python | `psd_array_multitaper()`, 8 ch, 30 s | 27.69 | 28.77 | 28.74 | 28.78 | 0.96x [0.96, 0.97] | slower | 1.00x | 3e-16 of peak |
| holdout | scikit-image | `opening(disk(5))`, 512x512 uint8 | 25.95 | 30.32 | 28.52 | 27.62 | 0.94x [0.85, 0.99] | slower | 1.05x | identical |
| first | MNE-Python | `filter_data()` (default FIR), 64 ch, 5 min | 113.2 | 125.9 | 123.2 | 128.4 | 0.93x [0.92, 0.95] | slower | 1.00x | 5e-16 of peak |
| holdout 2 | ObsPy | Chebyshev low-pass and `envelope()`, 30 min | 3.786 | 4.352 | 4.272 | 4.213 | 0.90x [0.89, 0.90] | slower | 1.03x | identical |
| holdout 2 | pybaselines | `mor()`, 5000 points | 0.09525 | 0.1112 | 0.1091 | 0.1089 | 0.88x [0.85, 1.01] | same | 1.02x | identical |
| holdout 2 | scikit-image | `blob_doh()`, 1024x1024 | 198.6 | 202.1 | 220.2 | 226.4 | 0.88x [0.86, 0.89] | slower | 0.89x | identical |
| holdout 2 | wfdb | `resample_sig()`, 10 min | 1.94 | 2.518 | 2.521 | 2.501 | 0.78x [0.77, 0.79] | slower | 1.01x | identical |
| holdout 2 | NeuroKit2 | `hrv_frequency()`, 5 min | 4.771 | 4.861 | 7.122 | 6.647 | 0.72x [0.71, 0.72] | slower | 0.73x | 6e-17 of peak |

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
