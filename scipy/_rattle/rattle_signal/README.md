# rattle-signal

A standalone, zero-dependency, BSD-3-Clause Rust alternative to SciPy's DSP and DSP-adjacent surface across six subpackages (**23 modules**, **520 public items**, validated against **905 frozen SciPy 1.18.1 oracle vectors**):

- **`scipy.signal` (`dsp`, `signal_conv`, `windows`, `windows_ext`, `design`, `design_ext`, `spectral`, `spectral_ext`, `waveforms`, `lti`):** **100% of upstream `scipy.signal` (157/157) & `scipy.signal.windows` (26/26)**
  - Filtering, convolution & resampling: `sosfilt`, `sosfiltfilt`, `sosfilt_zi`, `lfilter`, `lfilter_zi`, `lfiltic`, `filtfilt`, `upfirdn`, `resample_poly`, `resample`, `decimate`, `deconvolve`, `convolve_1d`, `correlate_1d`, `oaconvolve_1d`, `choose_conv_method_1d`, `correlation_lags`, `convolve2d`, `correlate2d`, `fftconvolve` (1D & 2D), `sepfir2d`, `symiirorder1`, `symiirorder2`, `medfilt`, `medfilt2d`, `order_filter`, `wiener` (1D & 2D), `hilbert`, `hilbert2`, `envelope`, `detrend`, `savgol_coeffs`, `savgol_filter`
  - Filter design, responses & conversions: `butter`, `cheby1`, `cheby2`, `ellip`, `bessel`, `iirnotch`, `iirpeak`, `iircomb`, `iirfilter`, `iirdesign`, `buttord`, `cheb1ord`, `cheb2ord`, `ellipord`, `band_stop_obj`, `buttap`, `cheb1ap`, `cheb2ap`, `ellipap`, `besselap`, `lp2{lp,hp,bp,bs}_{zpk,tf}`, `bilinear_{zpk,tf}`, `zpk2sos`, `zpk2tf`, `sos2tf`, `tf2zpk`, `tf2sos`, `sos2zpk`, `normalize_tf`, `unique_roots`, `residue`, `residuez`, `invres`, `invresz`, `freqz`, `sosfreqz`, `freqz_zpk`, `freqs`, `freqs_zpk`, `findfreqs`, `group_delay`, `firwin`, `firwin_kaiser`, `firwin2`, `firwin_2d_{separable,circular}`, `firls`, `remez`, `minimum_phase`, `gammatone_{fir,iir}`, `kaiser_{atten,beta,ord}`
  - All 25 windows + `get_window`: `boxcar`, `hann`, `hamming`, `blackman`, `blackmanharris`, `bartlett`, `flattop`, `kaiser`, `tukey`, `gaussian`, `general_cosine`, `general_hamming`, `general_gaussian`, `triang`, `parzen`, `bohman`, `barthann`, `nuttall`, `cosine`, `exponential`, `lanczos`, `kaiser_bessel_derived`, `taylor`, `chebwin`, `dpss`
  - Spectral, time-frequency, CZT, peaks & waveforms: `welch`, `periodogram`, `csd`, `coherence`, `spectrogram`, `stft`, `istft`, `ShortTimeFFT`, `closest_stft_dual_window`, `check_cola`, `check_nola`, `vectorstrength`, `lombscargle`, `CztPlan`/`czt`, `ZoomFftPlan`/`zoom_fft`, `czt_points`, `find_peaks`, `peak_prominences`, `peak_widths`, `argrelmin`/`argrelmax`/`argrelextrema`, `find_peaks_cwt`, `chirp`, `gausspulse`, `max_len_seq`, `sawtooth`, `square`, `sweep_poly`, `unit_impulse`
  - Signal B-splines, smoothing & LTI/control: `gauss_spline`, `cspline{1d,2d}`, `qspline{1d,2d}`, `{cspline,qspline}1d_eval`, `whittaker_henderson`, `StateSpace`, `abcd_normalize`, `tf2ss`, `zpk2ss`, `ss2tf`, `cont2discrete_ss`, `dlsim`, `dimpulse`, `dstep`, `dfreqresp`, `dbode`, `lsim`, `impulse`, `step`, `freqresp`, `bode`
- **`scipy.ndimage` (`ndimage`, `ndimage_ext`, `ndimage_more`, `ndimage_vec`):** **100% of upstream `scipy.ndimage` (75/75)**
  - Separable, N-D & generic filters: `correlate1d`, `convolve1d`, `correlate_2d_nd`, `convolve_2d_nd`, `gaussian_kernel1d`, `gaussian_filter{1d,2d,3d}`, `gaussian_laplace_{1d,2d,3d}`, `gaussian_gradient_magnitude_{1d,2d,3d}`, `uniform_filter{1d,2d,3d}`, `sobel_2d`, `prewitt_2d`, `laplace_2d`, `generic_filter{1d,2d}`, `generic_{laplace,gradient_magnitude}_2d`, `vectorized_filter_{1d,2d}`
  - Fourier filters & geometric transforms: `fourier_{shift,gaussian,uniform}_{1d,2d}`, `fourier_ellipsoid_2d`, `spline_filter{1d,2d,3d}`, `map_coordinates_{2d,3d}`, `zoom_2d`, `shift_2d`, `affine_transform_2d`, `rotate_2d`, `geometric_transform_2d`
  - Rank, morphology, distance transforms, watershed & measurements: O(N) van Herk `minimum_filter{1d,2d}` / `maximum_filter{1d,2d}`, `median_filter{1d,2d}`, `percentile_filter1d`, `rank_filter{1d,2d}`, `generate_binary_structure_2d`, `iterate_structure_2d`, `binary_{erosion,dilation,opening,closing,fill_holes,hit_or_miss,propagation}_2d`, `grey_{erosion,dilation,opening,closing}`, `{white,black}_tophat_2d`, `morphological_{gradient,laplace}_2d`, `label_2d`, `distance_transform_{edt,cdt,bf}_2d`, `watershed_ift_2d`, `find_objects_2d`, `center_of_mass_2d`, `{sum,mean,variance,standard_deviation,minimum,maximum,median,extrema,histogram}_labels`, `value_indices_2d`, `labeled_comprehension`
- **`scipy.fft` (`fft`, `fft_ext`):** **100% of upstream `scipy.fft` math & helpers (35/35)**
  - 1D/2D/N-D complex, real & Hermitian transforms: `fft`, `ifft`, `rfft`, `irfft`, `hfft`, `ihfft` (1D, 2D, N-D), mixed-radix 2/3/4/5/7/8 Stockham + Bluestein
  - Complete DCT/DST (Types I, II, III, IV × Backward/Ortho/Forward, 1D & N-D): `dct`/`idct`/`dst`/`idst`, `dctn`/`idctn`/`dstn`/`idstn`
  - Fast Hankel & helpers: `fht`, `ifht`, `fhtoffset`, `fftfreq`, `rfftfreq`, `fftshift`, `ifftshift`, `next_fast_len`, `next_fast_len_scipy`, `prev_fast_len`, `is_5smooth`, `is_7smooth`
- **`scipy.interpolate` (`interpolate`, `interpolate_ext`, `interp_bivar`, `interp_delaunay`):**
  - 1D splines & rational: `PPoly`, `BPoly`, `CubicSpline`, `CubicHermiteSpline`, `PchipInterpolator`, `pchip_interpolate`, `Akima1DInterpolator` (Akima & Makima), `BSpline` (+ `derivative`/`antiderivative`/`integrate`/`basis_element`), `make_{interp,lsq,smoothing}_spline`, `Tck`/`splrep`/`splev`/`splint`/`splder`/`splantider`/`spalde`/`insert_knot`/`sproot`/`make_splrep`/`make_splprep`, `UnivariateSpline`/`InterpolatedUnivariateSpline`/`LsqUnivariateSpline`, `generate_knots`, `interp1d_linear`, `BarycentricInterpolator`, `FloaterHormannInterpolator`, `KroghInterpolator`, `lagrange_poly`, `pade_approx`, `AaaInterpolator`, `approximate_taylor_polynomial`
  - N-D grid, bivariate, spherical & scattered: `RegularGridInterpolator`, `interpn`, `NdPPoly`, `NdBSpline`, `RectBivariateSpline`, `RectSphereBivariateSpline`, `bisplrep`/`bisplev`/`SmoothBivariateSpline`/`LsqBivariateSpline`, `RbfInterpolator`, `LegacyRbf`, `NearestNdInterpolator`, `Delaunay2d`, `LinearNdInterpolator2d`, `CloughTocher2dInterpolator`, `griddata_2d`
- **`scipy.io.wavfile` (`wavfile`):** **100% (`read_wav`, `write_wav`, `read_wav_bytes`, `write_wav_bytes`)** — PCM 8/16/24/32-bit int & 32/64-bit IEEE float RIFF I/O

### Backends & Verification Scope

- **Default build (`std` only, zero external crates, zero `unsafe`):** Pure-Rust implementations across `src/*.rs` validated empirically against **905 frozen SciPy 1.18.1 oracle vectors** in `oracle/`.
- **Optional `--features rattle`:** Links AVX2 kernels built from the proved Rattle source in `rattle_opt/` (**`69` exported `rs_*` kernels**, `0` axioms, Regime B `0 ULP` exact against non-contracted scalar recurrences), selectable at runtime via `RATTLE_SIGNAL_RATTLE=rust|sosfilt|lfilter|fir|ndimage|fft|interp|spectral|all|opt`. Formal Rattle proofs cover `rattle_opt/` (`--features rattle`) only; the pure-Rust engine is validated empirically against the frozen oracle.

## Usage

```rust
use rattle_signal::{
    ConvBoundary, ConvMode, CubicBcType, CubicSpline, DctNorm, NdMode, convolve2d_f64, dct_f64,
    fft_f64, fourier_shift_2d_f64, gaussian_filter2d_f64, lfilter_f64, lfilter_zi,
    resample_poly_f64, sosfilt_f64, sosfiltfilt_f64, spline_filter2d_f64,
};

// scipy.signal: cascaded SOS filtering & zero-phase sosfiltfilt
let sos = [[0.06745527_f64, 0.13491055, 0.06745527, 1.0, -1.1429805, 0.4128016]];
let x = vec![1.0_f64; 8 * 1024];
let mut out = vec![0.0_f64; x.len()];
let mut zi = vec![0.0_f64; 8 * sos.len() * 2];
sosfilt_f64(&sos, &x, &mut out, &mut zi, 8, 1024);
let _y_zp = sosfiltfilt_f64(&sos, &x, 8, 1024, None);

// scipy.ndimage: separable 2D Gaussian, B-spline prefilter, and Fourier shift
let img = vec![0.0_f64; 64 * 64];
let _blurred = gaussian_filter2d_f64(&img, 64, 64, 2.5, 2.5, NdMode::Reflect, 4.0);
let _spline = spline_filter2d_f64(&img, 64, 64, 3, NdMode::Mirror);
let (mut sr, mut si) = (vec![0.0; 64 * 64], vec![0.0; 64 * 64]);
fourier_shift_2d_f64(&img, &img, 64, 64, 3.75, -5.25, &mut sr, &mut si);

// scipy.fft: 1D FFT & Type-II DCT
let (fr, fi) = fft_f64(&x[..1024], &vec![0.0; 1024]);
let _dct = dct_f64(&x[..1024], DctNorm::Ortho);

// scipy.interpolate: C^2 CubicSpline + batched cubic Horner evaluation
let knots: Vec<f64> = (0..16).map(|i| i as f64).collect();
let vals: Vec<f64> = knots.iter().map(|&v| v.sin()).collect();
let cs = CubicSpline::new(&knots, &vals, CubicBcType::NotAKnot);
let _evals = cs.eval(&[0.5, 1.5, 2.5]);
```

## Proved Rattle AVX2 Kernels (`rattle_opt/`)

The proofs cover the kernels' source. `rattle_join` links them into the shared library as an ordinary optimized build, and no theorem covers its machine code or the Rust that calls it.

All **56 optimized kernels** and **13 scalar baselines** (**`69` exported `rs_*` C ABI symbols**, `0` `ud2` traps in kernel bodies, `0` axioms, `0` `dup_scan.py` duplicates) verify uncached in `rattle_opt/`:

- **`scipy.signal` (`sosfilt`, `lfilter`, `upfirdn`, `convolve2d`):**
  - `sos_section_{f32,f64}_opt`, `sos_cascade{2,4}_{f32,f64}_opt`, `sos_section_bank{8_f32,4_f64}_opt`, `sos_cascade2_bank{8_f32,4_f64}_opt`
  - ILP-saturated multi-stream IIR banks: `sos_cascade2_bank{4x2_f64,8x2_f32}_opt`, `lfilter_biquad_bank{4x4_f64,8x4_f32}_opt`
  - `lfilter_biquad_{f32,f64}_opt`, `lfilter_biquad_bank{8_f32,4_f64}_opt`
  - 4-accumulator FIR row accumulators: `fir_row_accum_f32_opt` (`4 × f32x8` = 32-wide), `fir_row_accum_f64_opt` (`4 × f64x4` = 16-wide)
- **`scipy.ndimage`, `scipy.fft`, `scipy.interpolate`:**
  - `correlate1d_sym_f64_opt` (`4 × f64x4` = 16-wide folded symmetric 1D correlation)
  - Transpose-free 2D column passes: `sym_pair_mac_f64_opt` (`4 × f64x4`), `uniform_col_step_f64_opt` (`4 × f64x4`)
  - 4-line & 16-line ILP-saturated B-spline IIR passes: `spline_{causal,anticausal}_bank{4,4x4}_f64_opt`
  - Phase shift: `cmul_split_f64_opt` (`f64x4`), fused 2D row pass `fourier_shift_row_f64_opt` (`2 × f64x4`)
  - Stockham mixed radix-8/4 FFT: `fft_stockham_radix8_m1_f64_opt` (Stage-0 `m = 1` AVX2), `fft_stockham_radix4_group_f64_opt`, `fft_stockham_radix8_group_f64_opt`, `fft_radix2_bfly_f64_opt`
  - Cubic Horner: `horner_cubic_f64_opt` (`f64x4`), zero-gather run evaluator `horner_cubic_const_f64_opt` (`4 × f64x4`)
- **Section 3 Spectral, Windowing & Lomb-Scargle (Wave 5):**
  - `window_mul_f64_opt` (`4 × f64x4` 16-wide window multiplication)
  - `window_sub_mul_f64_opt` (`4 × f64x4` 16-wide fused constant-detrend + windowing)
  - `psd_accum_f64_opt` (`4 × f64x4` 16-wide Welch/periodogram PSD accumulation)
  - `csd_accum_f64_opt` (`2 × f64x4` 8-wide cross-spectral `conj(X)*Y` accumulation via `dsp_core::conj_cmul_f64x4`)
  - `lombscargle_step_f64_opt` (`f64x4` fused trig recurrence via `dsp_core::cmul_f64x4` + 4-way dot accumulation)
- **Section 4 Mixed-Radix 5-Smooth Stockham FFT (Wave 6):**
  - `fft_stockham_radix3_group_f64_opt` (`f64x4` AVX2 Stockham radix-3 group pass, `ymm=47, fma=0, ud2=0`)
  - `fft_stockham_radix5_group_f64_opt` (`f64x4` AVX2 Stockham radix-5 group pass, `ymm=126, fma=0, ud2=0`)
- **Section 5 Full Roadmap Surface Kernels (Wave 7):**
  - `add_slice_f64_opt` (`4 × f64x4` 16-wide vector add for `gaussian_laplace` & `oaconvolve` overlap-add)
  - `sub_slice_f64_opt` (`4 × f64x4` 16-wide vector subtract for `white_tophat`, `black_tophat`, `morphological_gradient`)
  - `scale_complex_real_f64_opt` (`2 × f64x4` split-complex real gain for `fourier_gaussian`, `fourier_uniform`, `fourier_ellipsoid`)
  - `correlate1d_antisym_f64_opt` (`4 × f64x4` 16-wide folded antisymmetric 1D correlation for `gaussian_gradient_magnitude`)
  - `gradmag_sq_accum_f64_opt` (`4 × f64x4` 16-wide squared-gradient accumulation)
  - `horner_complex_step_f64_opt` (`f64x4` complex Horner step via `dsp_core::cmul_f64x4` for `group_delay` & `freqs`)
- **Section 5 Extended Proofs (Wave 8):**
  - `fft_stockham_radix7_group_f64_opt` (`f64x4` AVX2 Stockham radix-7 group pass, `ymm=515, fma=0, ud2=0`)
  - `window_accum_f64_opt` (`4 × f64x4` 16-wide weighted overlap-add for `ShortTimeFFT::istft` & `istft_f64`)
  - `poly_root_mul_step_f64_opt` (`2 × f64x4` complex root-product step via `dsp_core::cmul_f64x4` for `freqz_zpk` & `freqs_zpk`)
  - `min_slice_f64_opt` & `max_slice_f64_opt` (`4 × f64x4` IEEE `minNum`/`maxNum` for van Herk `minimum`/`maximum`/`grey_*`)
  - `trilinear_interp_f64_opt` (`f64x4` trilinear interpolation for tiled 3D `RegularGridInterpolator`)
  - `sqdist_accum_f64_opt` (`4 × f64x4` squared-distance accumulation for batched `RbfInterpolator`)

## Pinned CPU-0 Benchmarks & Zen 4 Roofline Floor vs. Shipped SciPy 1.18.1

Measured on AMD Ryzen 9 7900X3D (Zen 4, Linux x86-64, `taskset -c 0`, `rustc 1.100.1`, `lto = "fat"`, SciPy `1.18.1`, NumPy `2.5.5`). Calibrated CPU-0 streaming bandwidth: **71.9 GB/s L1D**, **141.5 GB/s L2**, **118.3 GB/s L3 (96 MiB 3D V-Cache)**, **43.7 GB/s DRAM**; dual 256-bit FP pipes (non-FMA Regime B: 8 `f64` or 16 `f32` FMACs/cycle, 3c `vadd`/`vmul` latency).

### `scipy.signal` (Section 1)

| Workload                                     | Shipped SciPy | Pure Rust | `--features rattle` | Pure Rust vs SciPy | Rattle vs SciPy | Bottleneck / Floor |
|----------------------------------------------|--------------:|----------:|--------------------:|-------------------:|----------------:|--------------------|
| `convolve2d` 512×512 * 11×11 (`same`, f32)   |     31.570 ms |  1.323 ms |            0.924 ms |         **23.86×** |      **34.17×** | Compute (`4×f32x8` 32-wide) |
| `convolve2d` 512×512 * 11×11 (`same`, f64)   |     31.729 ms |  3.307 ms |            1.755 ms |          **9.59×** |      **18.08×** | Compute (`4×f64x4` 16-wide) |
| `lfilter` biquad 64ch × 65536 (f32)          |     17.244 ms |  2.320 ms |            2.278 ms |          **7.43×** |       **7.57×** | L3 BW + 4-chain IIR (`bank8x4`) |
| `upfirdn` 16ch × 32768 (65 taps, 1/1, f64)   |     13.549 ms |  3.002 ms |            1.794 ms |          **4.51×** |       **7.55×** | Compute (`4×f64x4` 16-wide) |
| `sosfilt` 64ch × 65536 (8-sec, f32)          |     32.174 ms |  7.262 ms |            4.630 ms |          **4.43×** |       **6.95×** | 4-chain IIR (`bank8x2` fused 2s) |
| `lfilter` biquad 64ch × 65536 (f64)          |     18.508 ms |  3.781 ms |            2.882 ms |          **4.89×** |       **6.42×** | L3 BW + 4-chain IIR (`bank4x4`) |
| `sosfilt` 64ch × 65536 (8-sec, f64)          |     33.430 ms | 13.382 ms |           10.375 ms |          **2.50×** |       **3.22×** | 4-chain IIR (`bank4x2` fused 2s) |
| `sosfilt` 1ch × 262144 (4-sec, f64)          |      1.239 ms |  1.062 ms |            0.835 ms |          **1.17×** |       **1.48×** | 12c DF2T feedback latency |

### `scipy.ndimage`, `scipy.fft`, `scipy.interpolate` (Section 2 & Cache-Aware Stockham FFT)

| Workload                                      | Shipped SciPy | Pure Rust | `--features rattle` | Pure Rust vs SciPy | Rattle vs SciPy | Bottleneck / Floor |
|-----------------------------------------------|--------------:|----------:|--------------------:|-------------------:|----------------:|--------------------|
| `ndimage.fourier_shift` 512×512 (`c128`)      |      3.211 ms |  0.266 ms |            0.133 ms |         **12.07×** |      **24.14×** | L3 BW (61.7 GB/s fused row) |
| `ndimage.uniform_filter` 512×512 (`sz=9`, f64)|      3.005 ms |  0.253 ms |            0.220 ms |         **11.88×** |      **13.66×** | L3 BW + 4-row running sum |
| `interpolate.CubicSpline` eval 200k (f64)     |      1.337 ms |  0.138 ms |            0.134 ms |          **9.69×** |       **9.98×** | L2/L3 BW (zero-gather run) |
| `ndimage.spline_filter` 512×512 (`ord=3`, f64)|      4.229 ms |  0.536 ms |            0.514 ms |          **7.89×** |       **8.23×** | 4-chain IIR (`bank4x4`, 16-line) |
| `ndimage.gaussian_filter` 512×512 (`s=2.5`)   |      4.953 ms |  1.098 ms |            0.777 ms |          **4.51×** |       **6.37×** | Transpose-free 16-wide sym FIR |
| `fft.fft` 1024 (`c128`)                       |      0.0065 ms|  0.0037 ms|           0.0024 ms |          **1.76×** |       **2.71×** | L1D (`[8, 8, 4, 4]` AVX2) |
| `fft.rfft` 1024 (f64)                         |      0.0051 ms|  0.0023 ms|           0.0018 ms |          **2.22×** |       **2.83×** | L1D (fused half-size Stockham) |
| `fft.dct` 1024 (f64, `ortho`)                 |      0.0060 ms|  0.0032 ms|           0.0026 ms |          **1.88×** |       **2.31×** | L1D (Makhoul + fused RFFT) |
| `fft.fft` 16384 (`c128`)                      |      0.1260 ms|  0.1345 ms|           0.0806 ms |              0.94× |       **1.56×** | L2 (`[8, 8, 4, 4, 4, 4]` AVX2) |
| `fft.rfft` 16384 (f64)                        |      0.0646 ms|  0.0535 ms|           0.0407 ms |          **1.21×** |       **1.59×** | L2 (fused half-size Stockham) |
| `fft.dct` 16384 (f64, `ortho`)                |      0.0814 ms|  0.0649 ms|           0.0548 ms |          **1.25×** |       **1.49×** | L2 (Makhoul + fused RFFT) |
| `fft.fft` 65536 (`c128`)                      |      1.1466 ms|  0.5726 ms|           0.3838 ms |          **2.00×** |       **2.99×** | L2/L3 (no `r8` with `m >= 512`) |
| `fft.rfft` 65536 (f64)                        |      0.3458 ms|  0.2467 ms|           0.1783 ms |          **1.40×** |       **1.94×** | L2/L3 (fused half-size Stockham) |
| `fft.dct` 65536 (f64, `ortho`)                |      0.3874 ms|  0.3135 ms|           0.2300 ms |          **1.24×** |       **1.68×** | L2/L3 (Makhoul + fused RFFT) |
| `fft.fft` 262144 (`c128`)                     |      3.5776 ms|  2.7828 ms|           1.7768 ms |          **1.29×** |       **2.01×** | L3 3D V-Cache (all-AVX2 stages) |
| `fft.rfft` 262144 (f64)                       |      1.4191 ms|  1.0820 ms|           0.8124 ms |          **1.31×** |       **1.75×** | L3 3D V-Cache |
| `fft.dct` 262144 (f64, `ortho`)               |      1.7058 ms|  1.3096 ms|           1.0173 ms |          **1.30×** |       **1.68×** | L3 3D V-Cache |

### Section 3: Filter Design, Spectral, STFT, Hilbert, Peaks & Lomb-Scargle

| Workload                                      | Shipped SciPy | Pure Rust | `--features rattle` | Pure Rust vs SciPy | Rattle vs SciPy | Notes / Bottleneck |
|-----------------------------------------------|--------------:|----------:|--------------------:|-------------------:|----------------:|--------------------|
| `signal.lombscargle` 1024 × 1024 (f64)        |     63.7344 ms|  1.5718 ms|           1.0478 ms |         **40.55×** |      **60.83×** | Fused AVX2 trig recurrence + 4-dot |
| `signal.detrend` linear 262144 (f64)          |      9.8696 ms|  0.4604 ms|           0.4539 ms |         **21.44×** |      **21.74×** | Closed-form O(N) centered LSQ |
| `signal.butter(8, bp)` + `sosfreqz(4096)`     |      2.1434 ms|  0.1648 ms|           0.1640 ms |         **13.01×** |      **13.07×** | Zero-alloc ZPK + Horner `sosfreqz` |
| `signal.csd` 262144 (`nperseg=1024`, f64)     |     31.5957 ms|  3.4200 ms|           2.7573 ms |          **9.24×** |      **11.46×** | Fused detrend+win + Stockham RFFT + `csd_accum` |
| `signal.welch` 262144 (`nperseg=1024`, f64)   |     15.1844 ms|  1.7273 ms|           1.3777 ms |          **8.79×** |      **11.02×** | Fused detrend+win + Stockham RFFT + `psd_accum` |
| `signal.savgol_filter` 262144 (`w=21,p=3`)    |      1.9721 ms|  0.4734 ms|           0.3418 ms |          **4.17×** |       **5.77×** | Proved symmetric `correlate1d_sym_f64` |
| `signal.stft` 262144 (`nperseg=1024`, f64)    |      6.7125 ms|  2.1422 ms|           1.8287 ms |          **3.13×** |       **3.67×** | Proved `window_mul` + Stockham RFFT |
| `signal.hilbert` 65536 (f64)                  |      1.4769 ms|  0.6730 ms|           0.5173 ms |          **2.19×** |       **2.85×** | Half-size forward RFFT + Stockham IFFT |
| `signal.find_peaks` 262144 (`prom+dist`)      |     12.5083 ms|  6.9708 ms|           6.9417 ms |          **1.79×** |       **1.80×** | Native plateau scan + priority distance |
| `signal.fftconvolve` 1D 65536 * 257 (`same`)  |      1.6745 ms|  0.9436 ms|           0.9336 ms |          **1.77×** |       **1.79×** | 5-smooth `65792->67500` + AVX2 r3/r5 |
| `signal.fftconvolve` 2D 256×256 * 31×31       |      1.1991 ms|  1.0228 ms|           0.9180 ms |          **1.17×** |       **1.31×** | 5-smooth `286->288` + AVX2 r3/r5 |

### Section 4: 5-Smooth Mixed-Radix FFT, 3D `ndimage`, Van Herk Min/Max, Median, EDT & Labeling

| Workload                                      | Shipped SciPy | Pure Rust | `--features rattle` | Pure Rust vs SciPy | Rattle vs SciPy | Notes / Bottleneck |
|-----------------------------------------------|--------------:|----------:|--------------------:|-------------------:|----------------:|--------------------|
| `ndimage.minimum_filter` 512×512 (`sz=9`)     |      5.4432 ms|  0.4524 ms|           0.4505 ms |         **12.03×** |      **12.08×** | O(1)/px van Herk + transpose-free col |
| `ndimage.uniform_filter` 3D 64³ (`sz=5`)      |      2.8768 ms|  0.3641 ms|           0.3838 ms |          **7.90×** |       **7.50×** | Transpose-free AVX2 Y/Z boxcar |
| `ndimage.gaussian_filter` 3D 64³ (`s=1.5`)    |      4.6307 ms|  1.1814 ms|           1.1697 ms |          **3.92×** |       **3.96×** | Zero-alloc X + transpose-free Y/Z sym FIR |
| `ndimage.spline_filter` 3D 64³ (`ord=3`)      |      4.8244 ms|  1.5984 ms|           1.3855 ms |          **3.02×** |       **3.48×** | AVX2 `bank4x4` (16-line) Y/Z IIR passes |
| `ndimage.distance_transform_edt` 512×512      |     11.7429 ms|  4.9537 ms|           4.9340 ms |          **2.37×** |       **2.38×** | O(H·W) Felzenszwalb-Huttenlocher EDT |
| `ndimage.median_filter` 256×256 (`sz=5`)      |     16.6639 ms|  8.1805 ms|           7.4437 ms |          **2.04×** |       **2.24×** | Zero-bounds-check padded 5×5 quickselect |
| `fft.rfft` 48000 (5-smooth, f64)              |      0.2472 ms|  0.1852 ms|           0.1320 ms |          **1.33×** |       **1.87×** | Wave 6 AVX2 radix-5 & radix-3 Stockham |
| `ndimage.label` 512×512 (`8-conn`)            |      1.1966 ms|  0.8076 ms|           0.8041 ms |          **1.48×** |       **1.49×** | Wu decision tree + pre-flattened Pass 2 |

### Section 5 / Wave 7: Full SciPy DSP Roadmap Workloads

| Workload                                      | Shipped SciPy | Pure Rust | `--features rattle` | Pure Rust vs SciPy | Rattle vs SciPy | Notes / Kernel |
|-----------------------------------------------|--------------:|----------:|--------------------:|-------------------:|----------------:|----------------|
| `ndimage.grey_opening` 512×512 (`sz=7`)       |      9.8341 ms|  1.0557 ms|           1.0017 ms |          **9.32×** |       **9.82×** | O(1)/px van Herk erosion + dilation |
| `interpolate.Akima1D` eval 100k               |      0.6823 ms|  0.0796 ms|           0.0983 ms |          **8.57×** |       **6.94×** | Zero-gather `PPoly` cubic Horner |
| `signal.firls` 101 taps BP                    |      0.1459 ms|  0.0193 ms|           0.0192 ms |          **7.56×** |       **7.60×** | Toeplitz+Hankel + Cholesky SPD |
| `ndimage.fourier_gaussian` 512×512 (`c128`)   |      0.6048 ms|  0.1756 ms|           0.1417 ms |          **3.44×** |       **4.27×** | Proved `scale_complex_real_f64_opt` |
| `signal.ShortTimeFFT.stft` 262k (`1024/256`)  |     12.0671 ms|  3.7020 ms|           3.1232 ms |          **3.26×** |       **3.86×** | Proved `window_mul` + Stockham RFFT |
| `ndimage.rotate` 512×512 (`30°, ord=3`)       |     14.8390 ms|  3.9959 ms|           3.9332 ms |          **3.71×** |       **3.77×** | Proved spline bank + cubic gather |
| `ndimage.gaussian_laplace` 512×512 (`s=2.0`)  |      9.2642 ms|  3.1794 ms|           2.7338 ms |          **2.91×** |       **3.39×** | Proved `correlate1d_sym` + `add_slice` |
| `ndimage.gaussian_gradient_mag` 512×512       |      9.5340 ms|  3.3833 ms|           3.0477 ms |          **2.82×** |       **3.13×** | Proved `correlate1d_antisym` + `gradmag_sq` |
| `signal.decimate` 65536 (`q=4, iir`)          |      1.1831 ms|  0.5922 ms|           0.4635 ms |          **2.00×** |       **2.55×** | `cheby1_sos` + proved `sosfiltfilt` |
| `signal.oaconvolve` 100k * 512 (`same`)       |      1.9996 ms|  1.0506 ms|           0.9727 ms |          **1.90×** |       **2.06×** | Proved `cmul_split` + `add_slice` |
| `signal.group_delay` ord=8 (`w=4096`)         |      0.2388 ms|  0.1430 ms|           0.1197 ms |          **1.67×** |       **1.99×** | Proved `horner_complex_step_f64_opt` |
| `signal.czt` 4096 → 1024                      |      0.2581 ms|  0.1796 ms|           0.1512 ms |          **1.44×** |       **1.71×** | Proved `cmul_split` + Stockham FFT |
| `signal.whittaker_henderson` 10k (`ord=2`)    |      0.3398 ms|  0.2502 ms|           0.2506 ms |          **1.36×** |       **1.36×** | Banded SPD Cholesky |
| `interpolate.RGI` 3D 32³ eval 100k            |     12.5864 ms|  7.0584 ms|           6.9688 ms |          **1.78×** |       **1.81×** | Tiled proved `trilinear_interp_f64_opt` |
| `signal.zoom_fft` 4096 → 1024                 |      0.2578 ms|  0.2236 ms|           0.1932 ms |          **1.15×** |       **1.33×** | Proved `cmul_split` + Stockham FFT |

Run the standalone Rust benchmark example:

```sh
taskset -c 0 cargo run --offline --release --example bench
RATTLE_SIGNAL_RATTLE=opt taskset -c 0 cargo run --offline --release --features rattle --example bench
```

## Verification

The proofs need the Rattle toolchain. From the top of the repository, run `tools/rattle/dev toolchain`.

Run the full local gate (uncached Rattle proofs + 0-axiom check + `dup_scan.py` + `cargo fmt` + `cargo clippy` + pure-Rust SciPy 1.18.1 oracle parity + `--features rattle` selector sweep + oracle SHA-256 manifest):

```sh
./scripts/check.sh
```
