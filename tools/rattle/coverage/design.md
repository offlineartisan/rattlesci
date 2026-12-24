# `design` coverage

One row per public crate item owned by this area (`design`, `design_ext`, `lti`, `waveforms`, `wavfile`, `windows`, `windows_ext`, plus `firwin_kaiser`).

## Wired routes (benchmarked on pure-Rust backend)

| Crate item | Route | Default | Benchmark | Notes |
|---|---|---|---|---|
| `freqz` | `signal.freqz` | `True` (`N <= 2048`) | 256: 2.26x, 512: 1.80x, 1024: 1.39x, 2048: 1.12x, 4096: 0.91x, 16384: 0.80x | Real native `f64` 1-D `b, a`, uniform `worN`, `!include_nyquist`, non-FFT path (`len(a) > 1` or `n_fft < len(b)`), `plot is None` |
| `sosfreqz` | `signal.freqz_sos` | `True` | 512: 6.40x, 16384: 3.57x | Real native `f64` `(n_sections, 6)`, uniform `worN` |
| `freqz_zpk` | `signal.freqz_zpk` | `True` (`N <= 4096`) | 256: 1.84x, 512: 1.60x, 1024: 1.47x, 2048: 1.42x, 4096: 1.25x, 8192: 0.99x | 1-D real/complex128 `z, p`, real scalar `k`, uniform `worN` |
| `freqs` | `signal.freqs` | `True` | 256: 3.18x, 512: 2.64x, 1024: 2.21x, 2048: 1.80x, 4096: 1.59x, 8192: 1.41x, 16384: 1.48x | Real native `f64` 1-D `b, a`, explicit `worN` array, `plot is None` |
| `freqs_zpk` | `signal.freqs_zpk` | `True` | 256: 1.55x, 16384: 1.12x | 1-D real/complex128 `z, p`, real scalar `k`, explicit `worN` array |
| `group_delay`, `group_delay_n` | `signal.group_delay` | `True` | 256: 5.08x, 512: 3.73x, 1024: 2.58x, 2048: 1.97x, 4096: 1.59x, 8192: 1.46x, 16384: 1.35x | Real native `f64` 1-D `b, a`; C ABI uses `horner_complex_step_f64` directly and declines singular/ill-conditioned bins (`|den| < max(10*EPSILON, 1e-3*||c||_1)`) so SciPy emits exact warnings and avoids unit-circle cancellation |
| `savgol_filter_f64`, `SavgolMode` | `signal.savgol_filter` | `True` | interp 256: 38.18x, interp 65536: 2.94x, mirror 65536: 1.97x | Real native `f64` N-D along any axis, odd `window_length`, `polyorder <= 10`, modes `interp`/`mirror`/`nearest`/`constant`/`wrap`; declines non-finite inputs for `interp` |
| `chirp_f64`, `chirp_complex_f64`, `ChirpMethod` | `signal.chirp` | `False` | linear 256: 0.89x, linear 65536: 1.14x, log complex 65536: 0.98x | Real native `f64` `t`, all 4 methods + aliases, real & complex; slower at 256 and log complex |
| `gausspulse_f64` | `signal.gausspulse` | `True` | real 256: 1.03x, real 65536: 1.13x, quad+env 65536: 1.28x | Real native `f64` `t` (not `'cutoff'`), supports all `retquad`/`retenv` combos |
| `sawtooth_f64` | `signal.sawtooth` | `True` | 256: 2.43x, 65536: 3.24x | Real native `f64` `t`, scalar `0 < width < 1` (declines `0`/`1` boundary rounding) |
| `square_f64` | `signal.square` | `True` | 256: 1.93x, 65536: 2.60x | Real native `f64` `t`, scalar `0 <= duty <= 1` |
| `sweep_poly_f64` | `signal.sweep_poly` | `True` | 256: 2.38x, 65536: 1.13x | Real native `f64` `t`, 1-D real `poly` or `np.poly1d` |
| `dlsim` | `signal.dlsim` | `True` | 256: 71.73x, 16384: 194.70x | Discrete `StateSpace`, `t is None`, real native `f64` `A, B, C, D, u, x0` |
| `lsim` | `signal.lsim` | `True` | 256: 28.43x, 16384: 128.24x | Continuous `StateSpace`, `interp=True`, uniform `T >= 0`, `n_steps >= 2`, `n + 2*m <= 64`, real native `f64` |
| `whittaker_henderson` | `signal.whittaker_henderson` | `False` | 256: 1.03x, 65536: 0.97x | Hooked in `_solve_WH_banded` for `!calc_logdet`, fixed `0 < lamb <= 1e10`, `order <= 8`; slightly slower than LAPACK `pbsv` at 65536 |
| `hann` | `signal.windows.hann` | `True` | 256: 2.95x, 65536: 1.17x | NumPy `xp`, `device is None`, `M >= 2` |
| `hamming` | `signal.windows.hamming` | `True` | 256: 2.92x, 65536: 1.16x | NumPy `xp`, `device is None`, `M >= 2` |
| `blackman` | `signal.windows.blackman` | `True` | 256: 2.64x, 65536: 1.15x | NumPy `xp`, `device is None`, `M >= 2` |
| `blackmanharris` | `signal.windows.blackmanharris` | `True` | 256: 2.47x, 65536: 1.15x | NumPy `xp`, `device is None`, `M >= 2` |
| `flattop` | `signal.windows.flattop` | `True` | 256: 2.39x, 65536: 1.14x | NumPy `xp`, `device is None`, `M >= 2` |
| `nuttall` | `signal.windows.nuttall` | `True` | 256: 2.43x, 65536: 1.12x | NumPy `xp`, `device is None`, `M >= 2` |
| `bartlett` | `signal.windows.bartlett` | `True` | 256: 3.67x, 65536: 1.78x | NumPy `xp`, `device is None`, `M >= 2` |
| `bohman` | `signal.windows.bohman` | `True` | 256: 3.87x, 65536: 1.51x | NumPy `xp`, `device is None`, `M >= 2` |
| `general_cosine` | `signal.windows.general_cosine` | `True` | 256: 2.26x, 65536: 1.44x | NumPy `xp`, 1-D real `f64` `a`, `M >= 2` |
| `general_hamming` | `signal.windows.general_hamming` | `True` | 256: 2.18x, 65536: 1.09x | NumPy `xp`, `device is None`, `M >= 2` |
| `tukey` | `signal.windows.tukey` | `True` | 256: 3.34x, 65536: 1.13x | NumPy `xp`, `device is None`, `M >= 2` |
| `kaiser_bessel_derived` | `signal.windows.kaiser_bessel_derived` | `True` | 256: 2.21x, 65536: 1.02x | NumPy `xp`, `device is None`, `sym=True`, even `M >= 2`, `|beta| <= 700` |
| `taylor` | `signal.windows.taylor` | `True` | 256: 5.20x, 65536: 1.65x | NumPy `xp`, `device is None`, `nbar >= 1`, `sll > 0`, `M >= 2` |
| `chebwin` | `signal.windows.chebwin` | `True` (`M <= 4096`) | 256: 2.66x, 512: 1.91x, 1024: 1.44x, 2048: 1.20x, 4096: 1.06x, 8192: 0.98x | NumPy `xp`, `device is None`, warning for `|at| < 45` preserved in Python |
| `triang` | `signal.windows.triang` | `False` | 65536: 0.61x | Slower than NumPy |
| `parzen` | `signal.windows.parzen` | `False` | 65536: 0.53x | Slower than NumPy |
| `barthann` | `signal.windows.barthann` | `False` | 65536: 0.66x | Slower than NumPy |
| `cosine_window` | `signal.windows.cosine` | `False` | 65536: 0.77x | Slower than NumPy |
| `lanczos` | `signal.windows.lanczos` | `False` | 65536: 0.61x | Slower than NumPy |
| `kaiser` | `signal.windows.kaiser` | `False` | 256: 0.82x, 65536: 0.59x | `scipy.special.i0` beats power-series Rust `I_0` |
| `gaussian_window` | `signal.windows.gaussian` | `False` | 65536: 0.43x | NumPy vectorized `exp` is faster |
| `general_gaussian` | `signal.windows.general_gaussian` | `False` | 65536: 0.34x | NumPy vectorized `pow`/`exp` is faster |
| `exponential_window` | `signal.windows.exponential` | `False` | 65536: 0.43x | NumPy vectorized `exp` is faster |
| `dpss` | `signal.windows.dpss` | `False` | 256 Kmax=4: 0.89x, 1024 Kmax=4: 0.81x | LAPACK `eigh_tridiagonal` beats Sturm bisection; serves `norm=2` and `norm='approximate'` (`sym=True`) |
| `read_wav`, `read_wav_bytes`, `WavFile`, `WavSamples` | `io.wavfile_read` | `True` (24-bit PCM only) | 24-bit 1ch 65536: 3.05x, i16 2ch 65536: 0.20x | Clean `RIFF`/`WAVE` only (preserves `WavFileWarning`); `auto` fast-checks header for 24-bit PCM so 8/16/32/float stay on zero-copy `np.fromfile` |
| `write_wav`, `write_wav_bytes` | `io.wavfile_write` | `False` | i16 2ch 65536: 0.90x | SciPy writes via zero-copy buffer view; Rust copies into `Vec` |

`get_window` and `WindowType`: accelerated automatically because `scipy.signal.windows.get_window` dispatches to the hooked window functions above.

## Skipped crate items (design-time / trivial / owned elsewhere)

| Crate item | Reason |
|---|---|
| `boxcar` | Trivial `np.ones(M)` allocation |
| `unit_impulse_f64` | Trivial `np.zeros` + single index write |
| `max_len_seq` | Owned by `sigconv` (`_max_len_seq_inner` Cython extension) |
| `BesselNorm`, `C64`, `FilterType`, `Zpk`, `CombType`, `IirFamily`, `MinPhaseMethod`, `RemezType`, `DiscretizeMethod`, `StateSpace` | Data types / enums |
| `bessel_sos`, `besselap`, `bilinear_zpk`, `buttap`, `butter_ba`, `butter_sos`, `buttord_lp_hp`, `cheb1ap`, `cheb1ord_lp_hp`, `cheb2ap`, `cheb2ord_lp_hp`, `cheby1_sos`, `cheby2_sos`, `ellip_sos`, `ellipap`, `lp2bp_zpk`, `lp2bs_zpk`, `lp2hp_zpk`, `lp2lp_zpk`, `sos2tf`, `zpk2tf`, `zpk2sos` | Small one-shot design-time IIR coefficient construction / conversion helpers (few NumPy ops at filter setup) |
| `band_stop_obj`, `bilinear_tf`, `buttord`, `cheb1ord`, `cheb2ord`, `ellipord`, `findfreqs`, `firls`, `firwin`, `firwin_kaiser`, `firwin_2d_circular`, `firwin_2d_separable`, `firwin2`, `gammatone_fir`, `gammatone_iir`, `iircomb`, `iirdesign_sos`, `iirfilter_sos`, `iirfilter_zpk`, `iirnotch`, `iirpeak`, `invres`, `invresz`, `kaiser_atten`, `kaiser_beta`, `kaiserord`, `lp2bp_tf`, `lp2bs_tf`, `lp2hp_tf`, `lp2lp_tf`, `minimum_phase`, `normalize_tf`, `polyroots`, `remez`, `residue`, `residuez`, `sos2zpk`, `tf2sos`, `tf2zpk`, `unique_roots` | One-shot design-time filter construction / conversion helpers (few NumPy ops or delegates to BLAS/LAPACK) |
| `savgol_coeffs` | One-shot design-time coefficient computation (small Vandermonde lstsq) |
| `filtfilt_f64` | Owned by `sigconv` (`scipy/signal/_signaltools.py`) |
| `abcd_normalize`, `cont2discrete_ss`, `ss2tf`, `tf2ss`, `zpk2ss` | One-shot small-matrix LTI setup / conversion helpers |
| `dimpulse`, `dstep`, `impulse`, `step` | Thin wrappers around `dlsim` / `lsim` (accelerated automatically via `dlsim` / `lsim` hooks) |
| `dfreqresp`, `dbode`, `freqresp`, `bode` | Thin wrappers around `freqz` / `freqs` / `freqs_zpk` (accelerated automatically via those hooks) |
| `cspline1d`, `cspline1d_eval`, `cspline2d`, `gauss_spline`, `qspline1d`, `qspline1d_eval`, `qspline2d` | Owned and routed by `sigfilt` (see `tools/rattle/coverage/sigfilt.md`) |
