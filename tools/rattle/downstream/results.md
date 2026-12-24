| Package | Call | PyPI ms | off ms | Rust ms | Rattle ms | vs PyPI | vs off | output | all ms | spread |
|---|---|--:|--:|--:|--:|--:|--:|---|--:|--:|
| MNE-Python | `filter_data(method='iir')`, 64 ch, 5 min | 118.00 | 118.59 | 88.15 | 75.45 | 1.56x | 1.57x | identical; pypi identical | 73.53 | 6% |
| MNE-Python | `filter_data()` (default FIR), 64 ch, 5 min | 142.41 | 151.36 | 150.55 | 152.69 | 0.93x | 0.99x | 5e-16; pypi 5e-16 | 177.68 | 6% |
| MNE-Python | `resample(method='polyphase')`, 64 ch, 5 min | 74.41 | 74.72 | 74.71 | 74.28 | 1.00x | 1.01x | identical; pypi identical | 74.46 | 2% |
| MNE-Python | `psd_array_welch()`, 64 ch, 5 min | 43.14 | 44.42 | 41.67 | 42.42 | 1.02x | 1.05x | 4e-16; pypi 4e-16 | 48.41 | 5% |
| SpikeInterface | `bandpass_filter()`, 64 ch float32, 10 s | 281.39 | 280.20 | 192.38 | 170.45 | 1.65x | 1.64x | identical; pypi identical | 170.44 | 1% |
| NeuroKit2 | `ecg_process()`, 10 min | 1490.51 | 1496.22 | 1457.34 | 1439.35 | 1.04x | 1.04x | identical; pypi identical | 1383.77 | 2% |
| NeuroKit2 | `eda_process()`, 10 min | 45.21 | 44.62 | 43.51 | 43.66 | 1.04x | 1.02x | identical; pypi identical | 42.97 | 4% |
| BioSPPy | `ecg.ecg()`, 10 min | 141.80 | 134.45 | 132.93 | 139.96 | 1.01x | 0.96x | 9e-16; pypi 9e-16 | 137.59 | 6% |
| HeartPy | `filter_signal(bandpass)`, 10 min PPG | 1.54 | 1.54 | 1.10 | 1.09 | 1.42x | 1.41x | identical; pypi identical | 1.09 | 2% |
| ObsPy | `Stream.filter(bandpass, zerophase)`, 3 ch, 1 h | 12.53 | 12.43 | 11.83 | 9.84 | 1.27x | 1.26x | identical; pypi identical | 9.74 | 1% |
| ObsPy | detrend, taper, resample, 1 h | 14.30 | 14.67 | 10.60 | 10.54 | 1.36x | 1.39x | 6e-16; pypi 6e-16 | 10.51 | 1% |
| pyloudnorm | `integrated_loudness()`, 3 min stereo | 243.95 | 244.38 | 180.36 | 179.47 | 1.36x | 1.36x | identical; pypi identical | 178.86 | 7% |
| noisereduce | `reduce_noise()`, 30 s | 226.79 | 235.05 | 175.82 | 174.62 | 1.30x | 1.35x | identical; pypi identical | 225.20 | 34% |
| librosa | `effects.hpss()`, 30 s | 865.43 | 849.86 | 849.16 | 849.46 | 1.02x | 1.00x | identical; pypi identical | 856.40 | 1% |
| librosa | `iirt()`, 30 s | 316.15 | 314.31 | 288.63 | 260.76 | 1.21x | 1.21x | identical; pypi identical | 262.10 | 3% |
| librosa | `feature.mfcc()`, 30 s | 11.28 | 11.51 | 11.47 | 11.45 | 0.99x | 1.01x | identical; pypi identical | 16.46 | 4% |
| scikit-image | `blob_log()`, 1024x1024 | 615.08 | 613.94 | 482.59 | 461.76 | 1.33x | 1.33x | identical; pypi identical | 456.18 | 6% |
| scikit-image | `blob_dog()`, 1024x1024 | 331.19 | 325.03 | 244.83 | 242.34 | 1.37x | 1.34x | identical; pypi identical | 239.48 | 2% |
| scikit-image | `canny(sigma=2)`, 1024x1024 | 73.63 | 72.60 | 17.35 | 15.64 | 4.71x | 4.64x | identical; pypi identical | 14.32 | 4% |
| scikit-image | `unsharp_mask(radius=5)`, 1024x1024 | 27.42 | 27.59 | 8.43 | 6.38 | 4.30x | 4.32x | 7e-16; pypi 7e-16 | 6.37 | 13% |
| scikit-image | Harris corners, 1024x1024 | 205.68 | 205.10 | 122.04 | 120.36 | 1.71x | 1.70x | identical; pypi identical | 120.33 | 2% |
| scikit-image | `white_tophat(15x15)`, 1024x1024 | 35.83 | 35.59 | 6.04 | 5.14 | 6.97x | 6.93x | identical; pypi identical | 5.12 | 3% |
| scikit-image | `median(5x5)`, 1024x1024 | 188.44 | 184.88 | 88.39 | 83.09 | 2.27x | 2.23x | identical; pypi identical | 83.12 | 1% |
| scikit-image | distance transform + watershed, 1024x1024 | 128.68 | 131.54 | 91.22 | 90.69 | 1.42x | 1.45x | identical; pypi identical | 91.60 | 3% |

geometric mean vs PyPI: 1.51x, median 1.34x
- MNE-Python|`filter_data(method='iir')`, 64 ch, 5 min: {'signal.sosfiltfilt': 3}
- MNE-Python|`filter_data()` (default FIR), 64 ch, 5 min: {'signal.windows.hamming': 2}
- MNE-Python|`resample(method='polyphase')`, 64 ch, 5 min: {}
- MNE-Python|`psd_array_welch()`, 64 ch, 5 min: {'signal.windows.hamming': 64}
- SpikeInterface|`bandpass_filter()`, 64 ch float32, 10 s: {'signal.sosfilt': 8}
- NeuroKit2|`ecg_process()`, 10 min: {'signal.fftconvolve': 2, 'signal.sosfiltfilt': 1, 'interpolate.ppoly_eval': 3, 'ndimage.uniform_filter1d': 2, 'ndimage.spline_filter1d': 1}
- NeuroKit2|`eda_process()`, 10 min: {'signal.sosfiltfilt': 3}
- BioSPPy|`ecg.ecg()`, 10 min: {'signal.windows.hamming': 2, 'signal.filtfilt': 2}
- HeartPy|`filter_signal(bandpass)`, 10 min PPG: {'signal.filtfilt': 1}
- ObsPy|`Stream.filter(bandpass, zerophase)`, 3 ch, 1 h: {'signal.sosfilt': 6}
- ObsPy|detrend, taper, resample, 1 h: {'signal.windows.hann': 2, 'signal.detrend': 1}
- pyloudnorm|`integrated_loudness()`, 3 min stereo: {'signal.lfilter': 4}
- noisereduce|`reduce_noise()`, 30 s: {'signal.windows.hann': 6, 'signal.istft': 3, 'signal.lfilter': 6}
- librosa|`effects.hpss()`, 30 s: {'signal.windows.hann': 5}
- librosa|`iirt()`, 30 s: {'signal.sosfiltfilt': 85}
- librosa|`feature.mfcc()`, 30 s: {'signal.windows.hann': 1}
- scikit-image|`blob_log()`, 1024x1024: {'ndimage.gaussian_laplace': 5, 'ndimage.maximum_filter1d': 3}
- scikit-image|`blob_dog()`, 1024x1024: {'ndimage.gaussian_filter2d': 6, 'ndimage.maximum_filter1d': 3}
- scikit-image|`canny(sigma=2)`, 1024x1024: {'ndimage.gaussian_filter2d': 2, 'ndimage.sobel2d': 2}
- scikit-image|`unsharp_mask(radius=5)`, 1024x1024: {'ndimage.gaussian_filter2d': 1}
- scikit-image|Harris corners, 1024x1024: {'ndimage.gaussian_filter2d': 3, 'ndimage.sobel2d': 2, 'ndimage.maximum_filter2d': 1}
- scikit-image|`white_tophat(15x15)`, 1024x1024: {'ndimage.minimum_filter2d': 1, 'ndimage.maximum_filter2d': 1}
- scikit-image|`median(5x5)`, 1024x1024: {'ndimage.median_filter': 1}
- scikit-image|distance transform + watershed, 1024x1024: {'ndimage.maximum_filter2d': 1, 'ndimage.distance_transform_edt': 1}
