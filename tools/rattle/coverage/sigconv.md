# `sigconv` coverage

One row per public crate item owned by this area (from `signal_conv`, `spectral`, `spectral_ext`,
2D direct conv/corr from `rattle_ffi`, `design::filtfilt_f64`, and `waveforms::max_len_seq`).

| Crate item | Route | Notes |
|---|---|---|
| `convolve2d_f64`, `convolve2d_f32`, `convolve2d_same_f64`, `convolve2d_same_f32` | `signal.convolve2d` | `default=True`, declines non-finite input (f64 16x16x3x3: 1.47x, 64x64x5x5: 9.15x, 256x256x5x5: 10.98x, 256x256x11x11: 10.77x, f32 256x256x5x5: 24.80x); 2D real native `f32`/`f64`, C-contiguous, `mode` in `full`/`same`/`valid`, `boundary` in `fill`/`symm`/`wrap`, real scalar `fillvalue` |
| `correlate2d_f64`, `correlate2d_f32` | `signal.correlate2d` | `default=True` (f64 256x256x5x5: 10.78x); same coverage as `signal.convolve2d` |
| `convolve_1d_f64` | `signal.convolve` | `default=True`, declines non-finite input (1d direct 32x5: 2.11x, 256x15: 1.74x, 8192x63: 2.63x, fft 1024x64: 2.34x, fft 65536x257: 1.30x); 1D real native `f64`, C-contiguous, `mode` in `full`/`same`/`valid`, `method` in `auto`/`direct`/`fft` |
| `correlate_1d_f64` | `signal.correlate` | `default=True`, auto-gated to kernels of 15+ and signals of 128+ samples, declines non-finite input (1d direct 8192x63: 2.74x, fft 65536x257: 1.30x); same coverage as `signal.convolve` |
| `choose_conv_method_1d`, `ConvMethod` | — | Skipped: tiny closed-form arithmetic/log estimate (a few NumPy/Python ops); `ConvMethod` is used inside `signal.convolve`/`signal.correlate` |
| `correlation_lags` | — | Skipped: trivial `np.arange` index construction |
| `fftconvolve_1d_f64`, `fftconvolve_2d_f64` | `signal.fftconvolve` | `default=True` (auto-gated to `in1.ndim == 1`: 1d 1024x64 1.99x, 8192x63 1.11x, 65536x257 1.27x; 2d 256x256x11x11 is 0.69x and served only in `all`); real native `f64`, C-contiguous, `axes=None` |
| `oaconvolve_1d_f64` | `signal.oaconvolve` | `default=True` (auto-gated to `min(n1, n2) * 32 >= max(n1, n2)`: 1024x64 4.11x, 16384x1024 1.37x, 65536x4096 1.98x; 65536x257 is 0.71x and served only in `all`); 1D real native `f64`, C-contiguous, `axes=None` |
| `DetrendType`, `detrend_f64` | `signal.detrend` | `default=True`, declines non-finite input for `linear`, where SciPy raises (auto-gated to `type` in `linear`/`l`: 32 17.81x, 128 23.83x, 65536 7.16x, 16x1024 6.25x; `constant` 65536 is 0.37x and served only in `all`); strided N-D real native `f64`, `bp=0`, `overwrite_data=False` |
| `hilbert_f64` | `signal.hilbert` | `default=True`, declines non-finite input (32: 5.83x, 128: 5.85x, 1024: 2.52x, 65536: 1.66x, 16x1024: 1.09x); strided N-D real native `f64`, `N=None` |
| `hilbert2_f64` | `signal.hilbert2` | `default=False` (256x256: 0.52x; `scipy.fft` 2D beats pure-Rust `fft2`); 2D real native `f64`, C-contiguous, `N=None`, `axes=(-2, -1)` |
| `envelope_f64` | `signal.envelope` | `default=False` (4096: 1.09x, 65536: 0.97x; slight regression at large `N`); 1D real native `f64`, C-contiguous, `squared=False`, `residual` in `lowpass`/`all`, `bp_in[0] >= 0` |
| `resample_f64` | `signal.resample` | `default=True` (auto-gated to downsampling `num <= x.shape[axis]`: 128->64 4.22x, 4096->1024 1.58x, 65536->16384 1.37x, 65536->32768 1.28x; upsampling 4096->8192 is 0.91x and served only in `all`); strided N-D real native `f64`, `t=None`, `window=None`, `domain='time'` |
| `wiener_1d_f64`, `wiener_2d_f64` | `signal.wiener` | `default=True` (1d 128 k=3: 8.47x, 1d 65536 k=5: 1.01x, 2d 32x32 k=3x3: 17.67x, 2d 256x256 k=5x5: 4.39x); 1D/2D real native `f64`, C-contiguous |
| `medfilt_1d_f64` | `signal.medfilt` | `default=False` (1d 16384 k=5: 0.59x; `ndimage` C `rank_filter` is faster); 1D real native `f64`, C-contiguous, odd `kernel_size`, declines NaN |
| `medfilt2d_f64` | `signal.medfilt2d` | `default=True` (auto-gated to `image.size >= 16384 or kr * kc >= 25`: 128x128 k=3x3 1.24x, 128x128 k=5x5 1.94x; 32x32 k=3x3 is 0.83x and served only in `all`); 2D real native `f64`, C-contiguous, odd `kernel_size`, declines NaN |
| `order_filter_1d_f64` | — | Skipped: SciPy's `order_filter` calls `ndimage.rank_filter` directly; crate docstring also notes a legacy hole-ignoring quirk |
| `deconvolve_f64` | `signal.deconvolve` | `default=True` (64/5: 2.79x, 4096/5: 2.38x); 1D real native `f64`, C-contiguous, `1 <= len(divisor) <= len(signal)`, `divisor[0] != 0` |
| `decimate_f64`, `DecimateType` | — | Skipped: `decimate` delegates directly to `sosfiltfilt`/`sosfilt`/`upfirdn`/`resample_poly`, already routed in `sigfilt`; crate uses `cheby1_sos`/`firwin` |
| `filtfilt_f64` (`design`) | `signal.filtfilt` | `default=True` (orders 1-16: 128 1.42x-1.47x, 1024 1.33x-1.54x, 150000 1.10x-3.25x, 16x1024 1.15x-2.75x); C ABI takes `zi_unit` from SciPy's `lfilter_zi(b, a)` for bit-exact parity even on high-order steep filters and runs both passes through `rattle_signal::lfilter_f64` in blocks of 4096 samples with carried state (`method='pad'`, real native `f64`, C-contiguous last-axis) |
| `czt_f64`, `CztPlan` | `signal.czt` | `default=True` (64->64: 2.42x, 256->256: 2.00x, 4096->1024: 1.16x); real/complex128 C-contiguous last-axis |
| `zoom_fft_f64`, `ZoomFftPlan` | `signal.zoom_fft` | `default=False` (4096->1024: 0.96x; slightly slower than SciPy FFT backend); real/complex128 C-contiguous last-axis |
| `czt_points` | — | Skipped: trivial one-line exponential grid helper |
| `sepfir2d_f64`, `symiirorder1_f64`, `symiirorder2_f64`, `lfiltic_f64` | — | Owned/documented by `sigfilt` (see `tools/rattle/coverage/sigfilt.md`) |
| `welch_f64`, `periodogram_f64`, `SpectralScaling` | `signal.welch` | `default=True` (512 n=128: 15.53x, 4096 n=256: 10.21x, 65536 n=1024: 4.08x); `periodogram` delegates to `welch`; C ABI `rsci_welch_strided_f64` accepts strided N-D inputs and caller window arrays via `rattle_signal::{rfft_f64, rfftfreq, psd_accum_f64, window_mul_f64, window_sub_mul_f64}` for 0-ULP consistency with 1D/ND and external windows |
| `csd_f64` | `signal.csd` | `default=True` (512 n=128: 22.71x, 65536 n=1024: 4.22x); 1D real native `f64`, C-contiguous, one-sided, `average='mean'`, periodic named windows |
| `coherence_f64` | `signal.coherence` | `default=True` (512 n=128: 48.42x, 65536 n=1024: 8.13x); same coverage as `signal.csd` |
| `spectrogram_f64` | `signal.spectrogram` | `default=False` (65536 n=512: 0.96x; slightly slower than SciPy `_spectral_helper`); 1D real native `f64`, `mode='psd'`, one-sided |
| `stft_f64`, `StftOutput` | `signal.stft` | `default=False` (65536 n=512: 0.67x; slower than SciPy `_spectral_helper`); 1D real native `f64`, one-sided, `scaling='spectrum'` |
| `istft_f64` | `signal.istft` | `default=True` (F-contig `stft()` output: 2048 n=128: 2.60x, 16384 n=256: 2.87x, 65536 n=512: 1.38x-1.42x); uses `scipy.fft.irfft` + strided `rsci_istft_ola_f64` (`rattle_signal::{window_accum_f64, gradmag_sq_accum_f64}`) for exact parity on `TestSTFT.test_roundtrip_scaling`, supporting `spectrum`/`psd` scaling, C-/F-contiguous and transposed 2D inputs, and NOLA `UserWarning` |
| `lombscargle_f64` | — | Skipped: SciPy 1.18.1 generalized Lomb-Scargle supports `weights`, `floating_mean`, and `normalize='amplitude'` with `epsneg` clamping; crate implements legacy uniform-recurrence real power only |
| `find_peaks_f64`, `FindPeaksOptions`, `peak_prominences_f64`, `PeakProminences`, `peak_widths_f64`, `PeakWidths` | — | Skipped: SciPy's `_peak_finding_utils` kernels are already Cython `nogil` loops with exact `PeakPropertyWarning` handling |
| `argrelmin_f64`, `argrelmax_f64`, `argrelextrema_f64`, `ExtremaMode` | `signal.argrel` | `default=True` (256 order=1: 2.75x, 16384 order=3: 2.20x); 1D real native `f64`, C-contiguous, `mode` in `clip`/`wrap`; arbitrary callable `argrelextrema` stays in Python |
| `find_peaks_cwt_f64` | `signal.find_peaks_cwt` | `default=True` (200x10: 16.84x, 1257x19: 5.31x); 1D real native `f64`, C-contiguous, default wavelet/distances/gap/min_length/window_size |
| `ShortTimeFFT`, `StftFftMode`, `StftScaling`, `closest_stft_dual_window` | — | Skipped: `ShortTimeFFT` class wraps SciPy FFT/window state with many padding/phase/dual modes; `closest_stft_dual_window` is a one-shot design-time calculation |
| `check_cola`, `check_nola`, `vectorstrength` | — | Skipped: tiny one-shot NumPy reductions |
| `max_len_seq` (`waveforms`) | `signal.max_len_seq` | `default=True` (nbits=8: 1.01x, nbits=14: 1.85x); hooks `_max_len_seq_inner` with identical circular-buffer LFSR loop |
