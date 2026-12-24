# One process per call, before and after the memory fix

Pure-Rust build on one core of a Ryzen 9 7900X3D (96 MB L3 half), three calls each after two warm-up calls. The ratio is SciPy's own kernels in the same build against the new ones. Single runs: read differences under 10% as noise.

| Package | Call | Before | After |
|---|---|--:|--:|
| MNE-Python | `filter_data(method='iir')`, 64 ch, 5 min | 1.33x | 3.10x |
| MNE-Python | `filter_data()` (default FIR), 64 ch, 5 min | 1.03x | 1.01x |
| MNE-Python | `resample(method='polyphase')`, 64 ch, 5 min | 1.00x | 0.98x |
| MNE-Python | `psd_array_welch()`, 64 ch, 5 min | 1.03x | 0.85x |
| SpikeInterface | `bandpass_filter()`, 64 ch float32, 10 s | 1.27x | 1.61x |
| NeuroKit2 | `ecg_process()`, 10 min | 1.04x | 1.05x |
| NeuroKit2 | `eda_process()`, 10 min | 1.04x | 1.05x |
| BioSPPy | `ecg.ecg()`, 10 min | 1.02x | 1.01x |
| HeartPy | `filter_signal(bandpass)`, 10 min PPG | 1.53x | 1.57x |
| ObsPy | `Stream.filter(bandpass, zerophase)`, 3 ch, 1 h | 0.85x | 1.00x |
| ObsPy | detrend, taper, resample, 1 h | 1.96x | 1.97x |
| pyloudnorm | `integrated_loudness()`, 3 min stereo | 1.36x | 1.37x |
| noisereduce | `reduce_noise()`, 30 s | 1.05x | 0.94x |
| librosa | `effects.hpss()`, 30 s | 1.00x | 1.02x |
| librosa | `iirt()`, 30 s | 1.08x | 1.13x |
| librosa | `feature.mfcc()`, 30 s | 1.03x | 1.18x |
| scikit-image | `blob_log()`, 1024x1024 | 1.16x | 1.08x |
| scikit-image | `blob_dog()`, 1024x1024 | 1.20x | 1.26x |
| scikit-image | `canny(sigma=2)`, 1024x1024 | 3.19x | 3.76x |
| scikit-image | `unsharp_mask(radius=5)`, 1024x1024 | 2.07x | 2.82x |
| scikit-image | Harris corners, 1024x1024 | 1.41x | 1.33x |
| scikit-image | `white_tophat(15x15)`, 1024x1024 | 1.57x | 4.45x |
| scikit-image | `median(5x5)`, 1024x1024 | 1.99x | 2.04x |
| scikit-image | distance transform + watershed, 1024x1024 | 1.30x | 1.53x |
| scikit-image | `gaussian(sigma=1)`, 512x512 uint8 | 1.83x | 3.36x |
| scikit-image | `gaussian(sigma=3)`, 1024x1024 float32 | 1.02x | 1.01x |
| scikit-image | `sobel()`, 1024x1024 | 1.05x | 1.05x |
| scikit-image | `threshold_local(35)`, 1024x1024 | 2.08x | 3.14x |
| scikit-image | `frangi()`, 512x512 uint8 | 1.72x | 1.59x |
| scikit-image | `resize()` to 400x400, anti-aliased | 2.10x | 4.43x |
| scikit-image | `opening(disk(5))`, 512x512 uint8 | 1.00x | 0.97x |
| librosa | `effects.preemphasis()`, 30 s | 1.16x | 1.33x |
| librosa | `pcen()`, 30 s | 1.50x | 1.40x |
| librosa | `feature.delta()`, 30 s | 5.33x | 4.36x |
| MNE-Python | `notch_filter(method='iir')`, 16 ch, 5 min | 1.30x | 2.57x |
| MNE-Python | `tfr_array_morlet()`, 8 ch, 10 s | 1.05x | 1.05x |
| ObsPy | `Trace.filter(highpass)`, 1 h | 1.03x | 1.05x |
| ObsPy | `Trace.decimate(5)`, 1 h | 0.74x | 1.17x |
| NeuroKit2 | `rsp_process()`, 2 min | 1.22x | 1.30x |
| NeuroKit2 | `ppg_process()`, 2 min | 1.08x | 1.05x |
| NeuroKit2 | `emg_process()`, 2 min | 1.02x | 1.05x |
| SpikeInterface | `highpass_filter()`, 32 ch float32, 5 s | 1.40x | 1.68x |
| SpikeInterface | `notch_filter(60)`, 32 ch float32, 5 s | 1.13x | 1.12x |
| BioSPPy | `resp.resp()`, 5 min | 1.55x | 1.53x |
| HeartPy | `remove_baseline_wander()`, 1 min | 1.76x | 1.84x |
| nilearn | `signal.clean()` band-pass, 300x5000 | 1.00x | 0.94x |
| nilearn | `smooth_img(6)`, 64x64x36x10 float32 | 1.09x | 1.03x |
| photutils | `Background2D()`, 1024x1024 | 1.02x | 1.00x |
| photutils | `DAOStarFinder()`, 1024x1024 | 1.51x | 2.56x |
| trackpy | `bandpass()`, 512x512 | 0.99x | 0.97x |
| trackpy | `locate()`, 512x512 | 1.00x | 0.99x |
| statsmodels | `ArmaProcess.generate_sample()`, 100k | 1.77x | 1.77x |
| statsmodels | `bkfilter()`, 100k | 2.04x | 2.03x |
| xarray | 2-D `interp()`, 180x360 to 720x1440 | 1.04x | 1.05x |
| antropy | `spectral_entropy(welch)`, 16 ch, 5 min | 1.95x | 3.87x |
