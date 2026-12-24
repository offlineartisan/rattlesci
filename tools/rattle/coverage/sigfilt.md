# `sigfilt` coverage

| Crate item | Route | Notes |
|---|---|---|
| `sosfilt_f64`, `sosfilt_f32` | `signal.sosfilt` | `default=True` (auto-gated to full banks, `channels >= 4` in `f64` or `>= 8` in `f32` with `n_samples >= 64`: 1.05x-6.08x; or `n_samples >= 1024` with at most 8 sections in `f64`, 3 in `f32`, 4 in `f32` with the proved kernels: 1.00x-1.76x on the pure-Rust build. Longer single-channel cascades run at 0.94x-0.96x and are served only in `all`); real native `f32`/`f64`, non-empty |
| `lfilter_f64`, `lfilter_f32` | `signal.lfilter` | `default=True` (auto-gated to orders 1-10 and `x.size >= 1024`: 0.99x or better, up to 8.2x for `f32` biquad banks; strided lines are filtered in blocks of 2048 samples, biquad column of 8640000x2: 1.74x; `all` serves all orders & strided/broadcast `zi`, real native `f32`/`f64`, `len >= 2`, `a[0] != 0`) |
| `lfilter_zi`, `lfilter_zi_biquad` | — | Skipped: runs once at filter setup; also `lfilter_zi_biquad` differs by ~1e-14 vs SciPy's recurrence on steep Butterworth sections (e.g., `butter(8, 0.125)` section 2) |
| `sosfilt_zi` | — | Skipped: runs once at filter setup; calls `lfilter_zi_biquad` (see above) |
| `lfiltic_f64` | — | Skipped: tiny one-shot state setup call (few NumPy ops) |
| `sosfiltfilt_f64`, `sosfiltfilt_f64_ext` | `signal.sosfiltfilt` | `default=True` (64: 19.50x, 65536: 1.90x, 8x65536: 1.81x); C ABI computes `zi` in SciPy's exact `lfilter_zi` recurrence order and delegates both passes to `rattle_signal::sosfilt_f64` for bit-exact parity (`f64`, C-contiguous last-axis, `padtype` in `odd`/`even`/`constant`/`None`) |
| `upfirdn_f64`, `upfirdn_f32` | `signal.upfirdn` | `default=True` (auto-gated to `up==down==1, len_x>=128` (1.07x-2.47x) or `n_signals>=4, len_x>=512` (1.19x-1.53x); `all` serves all covered sizes, `mode='constant'`, `cval=0`, finite `h`, real native `f32`/`f64`, arbitrary axis/strides) |
| `upfirdn_out_len` | `signal.upfirdn` | Used as validation guard in `rsci_upfirdn_*` |
| `pad_h_scipy_f64`, `pad_h_scipy_f32` | — | Internal helper called inside `rattle_signal::upfirdn_*` |
| `firwin_kaiser` | — | Skipped: design-time filter construction helper (not in `sigfilt` hot path; also belongs to `design` area) |
| `resample_poly_f64` | — | Served indirectly via `signal.upfirdn` for `padtype` in `constant` (`cval=0`), `mean`, `median`, `minimum`, `maximum`; direct route skipped since `resample_poly_f64` only covers `f64`, `window=('kaiser', 5.0)`, `padtype='constant'`, `cval=0`, and uses `firwin_kaiser` instead of SciPy's `firwin` |
| `sepfir2d_f64` | `signal.sepfir2d` | `default=True` (auto-gated to `rows * cols >= 16384`: 128x128 1.09x, 256x256 1.77x, 512x512 3.92x); hooked inside `_spline_filters.py` (used by `spline_filter`). Public `scipy.signal.sepfir2d` is re-exported directly in `_signal_api.py` (outside `sigfilt` owned files). Declines `f32`, complex, non-contiguous, even/empty filters, and images smaller than filter along either axis |
| `symiirorder1_f64` | `signal.symiirorder1` | `default=True` (128: 4.64x, 65536: 2.85x, 64x1024: 3.08x); real native `f64`, C-contiguous 1D/2D, `n_samples >= 2`, `|z1| < 1`, convergence pre-checked to decline before panicking |
| `symiirorder2_f64` | `signal.symiirorder2` | `default=True` (128: 4.33x, 65536: 1.77x, 64x1024: 1.26x); real native `f64`, C-contiguous 1D/2D, `n_samples >= 3`, `0 <= r < 1` (declines `r < 0` due to Rust `f64::powf`), convergence pre-checked |
| `cspline1d` | `signal.cspline1d` | `default=True` (lam=0 128: 22.34x, 65536: 18.69x, lam=2 4096: 1.94x); real native `f64` 1D C-contiguous, `n >= 2` (SciPy omits `* 6.0` for `n == 1`), `lamb == 0` or (`lamb > 1/144` and `n >= 3`) |
| `qspline1d` | `signal.qspline1d` | `default=True` (lam=0 128: 20.96x, 65536: 16.51x); real native `f64` 1D C-contiguous, `n >= 2` (SciPy omits `* 8.0` for `n == 1`), `lamb == 0` |
| `cspline1d_eval` | `signal.cspline1d_eval` | `default=True` (256: 23.01x, 65536: 11.59x); real native `f64` C-contiguous, finite `dx != 0`, finite `x0`, all scaled query coordinates pre-checked finite (prevents `mirror_coord` non-termination) |
| `qspline1d_eval` | `signal.qspline1d_eval` | `default=True` (256: 12.68x, 65536: 7.65x); same guards as `cspline1d_eval` |
| `cspline2d` | `signal.cspline2d` | `default=True` (auto-gated to `lamb <= 1/144`: 64x64 4.35x, 512x512 2.37x; `lamb > 1/144` at 512x512 is 0.89x); C ABI calls `rattle_signal::symiirorder1_f64` / `symiirorder2_f64` separably with SciPy's exact default precision (`1e-6`) and convergence pre-checks (avoids `lti.rs::cspline2d`'s non-convergent/stopping-condition mismatch) |
| `qspline2d` | `signal.qspline2d` | `default=True` (64x64: 8.12x, 512x512: 2.26x); C ABI calls `rattle_signal::symiirorder1_f64` separably with SciPy's exact default precision (`1e-6`) and convergence pre-checks; declines `lamb > 0` |
| `gauss_spline` | `signal.gauss_spline` | `default=False` (NumPy vectorized `exp` beats scalar Rust `exp` on large arrays: 256: 2.05x, 65536: 0.45x) |
