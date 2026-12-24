# Flow Ledger — `rattle-signal` Section 2 & Stockham Mixed Radix-4/8 FFT

## Step 1: Oracle & Shipped Baseline Freeze
- **Date:** 2026-12-22
- **Oracle version:** SciPy `1.18.1`, NumPy `2.5.5`, seed `20261222`.
- **Oracle files:** 66 files in `oracle/` (28 Section 1 `scipy.signal` + 38 Section 2 `ndimage`/`fft`/`interpolate`), SHA-256 manifest in `oracle/SHA256SUMS`.
- **Machine:** AMD Ryzen 9 7900X3D (Linux x86-64, AVX2), pinned CPU-0 (`taskset -c 0`), `rustc 1.100.1`.

### `dsp_core` Reuse Audit
- `cmul_split_f64_{base,opt}`: calls `@rattle_dsp_proofs//dsp_core::{cmul64, cmul_f64x4}` directly.
- `fft_radix2_bfly_f64_{base,opt}`: calls `@rattle_dsp_proofs//dsp_core::{cmul64, cmul_f64x4, add64, sub64}` directly.
- `correlate1d_sym_f64_{base,opt}`: calls `@rattle_dsp_proofs//dsp_core::{add64, mul64, fir_mac64, fir_mac_f64x4}` + `SimdLanes::splat_lane_eq`.
- `spline_causal_bank4_f64_opt`, `spline_anticausal_bank4_f64_opt`: calls `@rattle_dsp_proofs//dsp_core::{add64, sub64, mul64}` + `SimdLanes::splat_lane_eq`.
- `horner_cubic_f64_{base,opt}`: calls `@rattle_dsp_proofs//dsp_core::{add64, mul64}` + `SimdLanes64::{simd_mul64, simd_add64_cr}`.
- `fft_stockham_radix4_group_f64_{base,opt}` & `fft_stockham_radix8_group_f64_{base,opt}`: call `@rattle_dsp_proofs//dsp_core::{cmul64, cmul_f64x4, add64, sub64, mul64}` + `SimdLanes64::{simd_add64_cr, simd_sub64_cr, simd_mul64}` + `SimdLanes::splat_lane_eq`.

## Step 2–3: Proved Rattle Kernels (`rattle_opt/`)
- **Uncached proof run:** `bazel test --nocache_test_results` passed **3 / 3** (`@rattle_dsp_proofs//dsp_core:dsp_core_test`, `//base:rattle_signal_base_test`, `//opt:rattle_signal_opt_test`).
- **Axioms & duplicates:** `0` `axiom`/`sorry`/`admit`/`postulate`, `0` duplicates from `dup_scan.py --min 2`.
- **Planted-bug checks:**
  - Mutating `vc0 * vt + vc1` to `vc0 * vt - vc1` in `horner_cubic_f64_opt` caused `//opt:rattle_signal_opt_test` to fail; restored cleanly.
  - Mutating `vc8 * (vns * o3i - o3r)` to `vc8 * (vns * o3i + o3r)` in `radix8_notwiddle_f64x4` caused `//opt:rattle_signal_opt_test` to fail; restored cleanly.
- **Disassembly audit (`librattle_signal_rattle.so`):**
  - **36** exported `rs_*` C ABI symbols (`14` scalar baselines + `22` AVX2 optimized kernels).
  - **2,198** AVX/SIMD float instructions (`36` AVX2 double insns in `fft_stockham_radix4_group_f64_opt`, `108` in `fft_stockham_radix8_group_f64_opt`).
  - **0** `ud2` traps inside any kernel body (only 2 total in `.so`, inside runtime `_overflow` / `_panic` stubs).

## Step 4: Pure-Rust Implementation, Parity & Pinned CPU-0 Benchmarks
- **Pure-Rust modules (`std` only, zero external crates, zero `unsafe`):** `src/ndimage.rs`, `src/fft.rs` (Stockham auto-sort mixed radix-8/4/2 with cache-set anti-aliased scratch, zero-copy out-of-place `fft_f64`, zero-intermediate fused `rfft_f64`/`dct_f64`, Bluestein chirp-Z for non-power-of-two), `src/interpolate.rs`.
- **Runtime `--features rattle` dispatch:** `src/rattle_ffi.rs` (`OnceLock`-cached `RATTLE_SIGNAL_RATTLE=rust|sosfilt|lfilter|fir|ndimage|fft|interp|all|opt`, stage-level hoisted dispatch for Stockham radix-4/8).
- **Parity tests:** **28 / 28** tests pass (`12` Section 1 + `16` Section 2 including `stockham_pow2_all_schedules_match_naive_and_roundtrip` across `N = 2..65536`) across default pure-Rust build and every `--features rattle` selector; exact `0 ULP` bit-equality confirmed between pure Rust and Rattle AVX2 across all primitives including `fft_stockham_radix4_group_f64` and `fft_stockham_radix8_group_f64`.
- **Pinned CPU-0 median timings (ms, AMD Ryzen 9 7900X3D, `taskset -c 0`):**

| Workload | SciPy 1.18.1 | Pure Rust | `--features rattle` | Rattle vs SciPy |
|---|---:|---:|---:|---:|
| `ndimage.fourier_shift` 512×512 (`c128`) | 3.211 | 0.330 | 0.249 | **12.90×** |
| `ndimage.spline_filter` 512×512 (`ord=3`, f64) | 4.229 | 0.992 | 1.010 | **4.19×** |
| `ndimage.gaussian_filter` 512×512 (`s=2.5`, f64) | 4.953 | 3.338 | 2.066 | **2.40×** |
| `interpolate.CubicSpline` eval 200k (f64) | 1.337 | 0.579 | 0.508 | **2.63×** |
| `ndimage.uniform_filter` 512×512 (`sz=9`, f64) | 3.005 | 1.648 | 1.671 | **1.80×** |

### Stockham Mixed Radix-8/4 FFT vs. Shipped SciPy 1.18.1 PocketFFT (pinned CPU-0)

| Workload | SciPy 1.18.1 (PocketFFT) | Pure Rust | `--features rattle` | Rattle vs PocketFFT |
|---|---:|---:|---:|---:|
| `fft.fft` 1024 (`c128`) | 0.0065 | 0.0040 | 0.0033 | **1.97×** |
| `fft.rfft` 1024 (f64) | 0.0051 | 0.0026 | 0.0023 | **2.22×** |
| `fft.dct` 1024 (f64, `ortho`) | 0.0060 | 0.0035 | 0.0032 | **1.88×** |
| `fft.fft` 16384 (`c128`) | 0.1260 | 0.1577 | 0.1409 | 0.89× |
| `fft.rfft` 16384 (f64) | 0.0646 | 0.0586 | 0.0499 | **1.29×** |
| `fft.dct` 16384 (f64, `ortho`) | 0.0814 | 0.0741 | 0.0632 | **1.29×** |
| `fft.fft` 65536 (`c128`) | 1.1466 | 0.6383 | 0.5208 | **2.20×** |
| `fft.rfft` 65536 (f64) | 0.3458 | 0.3821 | 0.2879 | **1.20×** |
| `fft.dct` 65536 (f64, `ortho`) | 0.3874 | 0.4537 | 0.3476 | **1.11×** |
| `fft.fft` 262144 (`c128`) | 3.5776 | 3.4493 | 2.7661 | **1.29×** |
| `fft.rfft` 262144 (f64) | 1.4191 | 1.3531 | 1.1075 | **1.28×** |
| `fft.dct` 262144 (f64, `ortho`) | 1.7058 | 1.5518 | 1.3042 | **1.31×** |

*(Note: At `N = 16384`, `fft.fft` allocates two fresh 128 KiB `Vec<f64>`s that cross glibc's `M_MMAP_THRESHOLD` and incur kernel page faults each call, whereas NumPy caches 128 KiB arrays in `npy_alloc_cache`.)*

- **Verification boundary:** Formal Rattle proofs cover `rattle_opt/` (`--features rattle`) only; pure-Rust code in `src/` is verified empirically against the frozen SciPy 1.18.1 oracle.

## Step 5: Performance-Floor Roofline Optimization (Waves 1–4)
- **Date:** 2026-12-22
- **Zen 4 Hardware Roofline Calibration (AMD Ryzen 9 7900X3D, CPU-0):**
  - Streaming bandwidth: **71.9 GB/s L1D** (16 KB), **141.5 GB/s L2** (256 KB), **118.3 GB/s L3 3D V-Cache** (8 MB), **43.7 GB/s DRAM** (128 MB).
  - Enabled `lto = "fat"` in `Cargo.toml`.
- **Wave 1 (FFT / RFFT / DCT):**
  - Native C microprofiling revealed `fft_stockham_radix8_group_f64_opt` degraded from `3.88 cyc/elem` (`m = 64`) to `9.16 cyc/elem` (`m >= 512`) due to 8-way L1D cache thrashing across 23 concurrent streams (`m * 8 >= 4096 B`), while `radix-4` held `2.85 cyc/elem` (`1.42 cyc/bit`).
  - Proved AVX2 Stage-0 (`m = 1`) kernel `fft_stockham_radix8_m1_f64_opt` (`rs_fft_stockham_radix8_m1_f64_opt`), switched `StockhamPlan::new` to a cache-aware schedule (`[8, 8, 4...]` / `[8, 8, 8, 4...]`, zero radix-8 stages with `m >= 512`, 100% AVX2 across every stage for `N >= 32`), and added non-allocating `fft_into_f64`.
  - Result: Rattle AVX2 beats Shipped SciPy 1.18.1 PocketFFT on **12 / 12** FFT/RFFT/DCT workloads (`1.49×`–`2.99×`).
- **Wave 2 (IIR: `sosfilt`, `lfilter`, `spline_filter`):**
  - Proved 6 multi-stream ILP-saturated AVX2 kernels (`sos_cascade2_bank4x2_f64_opt`, `sos_cascade2_bank8x2_f32_opt`, `lfilter_biquad_bank4x4_f64_opt`, `lfilter_biquad_bank8x4_f32_opt`, `spline_causal_bank4x4_f64_opt`, `spline_anticausal_bank4x4_f64_opt`) saturating 4 concurrent feedback chains to hide Zen 4's 12-cycle DF2T / 6-cycle 1-pole loop latency; matched `ni_splines.c` horizon truncation (`|z|^k < 1e-17`) to avoid subnormal stalls and tuned anti-aliased `TILE_SOS = TILE_BANK = 120` (fitting 8 tiles within 32 KiB L1D).
  - Result: `spline_filter` `1.010 → 0.514 ms` (**8.23×** SciPy), `sosfilt f32` `6.282 → 4.630 ms` (**6.95×**), `lfilter f64` `3.466 → 2.882 ms` (**6.42×**), `sosfilt f64` `11.518 → 10.375 ms` (**3.22×**).
- **Wave 3 (FIR & Transpose-Free 2D: `convolve2d`, `upfirdn`, `gaussian_filter`, `uniform_filter`):**
  - Disassembly of `fir_row_accum_f64_opt` exposed serial 3-cycle `vaddpd` latency on a single `ymm0` accumulator. Upgraded `fir_row_accum_f32_opt` (`4 × f32x8` = 32-wide), `fir_row_accum_f64_opt` (`4 × f64x4` = 16-wide), and `correlate1d_sym_f64_opt` (`4 × f64x4` = 16-wide), backported to pure Rust.
  - Proved `sym_pair_mac_f64_opt` (`4 × f64x4`) and `uniform_col_step_f64_opt` (`4 × f64x4`) and eliminated `transpose_2d` completely across `gaussian_filter2d`, `uniform_filter2d` (plus 4-row simultaneous row pass), `sobel_2d`, `prewitt_2d`, and `laplace_2d`.
  - Result: `convolve2d f32` `1.612 → 0.924 ms` (**34.17×** SciPy), `convolve2d f64` `5.013 → 1.755 ms` (**18.08×**), `upfirdn` `3.528 → 1.794 ms` (**7.55×**), `gaussian_filter` `2.066 → 0.777 ms` (**6.37×**), `uniform_filter` `1.671 → 0.220 ms` (**13.66×**).
- **Wave 4 (`fourier_shift` & `CubicSpline`):**
  - Proved `fourier_shift_row_f64_opt` (`2 × f64x4` fusing row/column phase with complex multiply, eliminating intermediate `pr`/`pi` buffers) and `horner_cubic_const_f64_opt` (`4 × f64x4` zero-gather evaluator dispatched on coherent interval runs `>= 8` in `PPoly::eval_into`).
  - Result: `fourier_shift` `0.249 → 0.133 ms` (**24.14×** SciPy, 61.7 GB/s), `CubicSpline eval 200k` `0.508 → 0.134 ms` (**9.98×** SciPy; pure Rust `0.138 ms`).
- **Updated Audit & Planted-Bug Verification:**
  - **47** exported `rs_*` symbols (`13` baselines + `34` AVX2 optimized kernels), **2,532** AVX/SIMD float instructions, **0** `ud2` traps in kernel bodies, **0** axioms, **0** `dup_scan.py` duplicates.
  - Planted bug (`vxq - vx0` → `vxq + vx0` in `horner_cubic_const_f64x4`) rejected by `//opt:rattle_signal_opt_test`; restored cleanly.
  - Direct `0 ULP` bit-exact unit tests added in `tests/section2_parity.rs` covering every Wave 1–4 primitive.
- **Wave 7 (slice arithmetic, antisymmetric correlation, complex Horner):**
  - Proved `add_slice_f64_opt`, `sub_slice_f64_opt`, `gradmag_sq_accum_f64_opt`, `correlate1d_antisym_f64_opt` (`4 × f64x4`), `scale_complex_real_f64_opt`, and `horner_complex_step_f64_opt` (`2 × f64x4`). **60** exported `rs_*` symbols, **0** `ud2` traps and **0** FMA instructions in the new kernel bodies.
  - `correlate1d_antisym_f64_opt` starts its accumulator at `+0.0` and does not read the centre tap. SciPy starts from `x[centre] * 0.0`, so an all-`-0.0` sum can differ in the sign of zero, and a non-finite centre sample does not propagate.
  - One planted bug per kernel (six in total) was rejected by the `//opt:rattle_signal_opt_test` build; the source was restored byte for byte.
  - `0 ULP` tests: `tests/w7_rattle_kernels_parity.rs`.
- **Wave 8 (Stockham radix-7, weighted overlap-add, ZPK root-product, min/max slice, trilinear interpolation & squared-distance accumulation):**
  - Proved `fft_stockham_radix7_group_f64_opt` (`f64x4`), `window_accum_f64_opt` (`4 × f64x4`), `poly_root_mul_step_f64_opt` (`2 × f64x4`), `min_slice_f64_opt` (`4 × f64x4`), `max_slice_f64_opt` (`4 × f64x4`), `trilinear_interp_f64_opt` (`f64x4`), and `sqdist_accum_f64_opt` (`4 × f64x4`). **67** exported `rs_*` symbols, **0** `ud2` traps and **0** FMA instructions in all new kernel bodies (`120`–`515` `%ymm` references per kernel).
  - Also wired three existing proved kernels into Wave 7 modules (`fir_row_accum_f64` into `correlate_2d_nd_f64`, `cmul_split_f64` into `fht_f64`, and `spline_causal_f64` / `spline_anticausal_f64` into `cspline1d` / `qspline1d` / `symiirorder1`).
  - One planted bug per kernel (seven in total) was rejected by `//opt:rattle_signal_opt_test`; the source was restored byte for byte.
  - `0 ULP` tests: `tests/w8_rattle_kernels_parity.rs`.
- **Wave 9 (IIR regressions found by downstream packages):**
  - **Date:** 2026-12-23. Three gaps in the size classes behind the `auto` routes, found by timing unmodified packages (`tools/rattle/downstream/`): `filtfilt` above second order (HeartPy, 0.77x), `lfilter` on long interleaved input (pyloudnorm, 0.87x), and `sosfilt` off by default (SpikeInterface, ObsPy).
  - **Native Rust:** one const-generic loop per `lfilter` order (1, 3-10); fused single-channel SOS cascades (up to 8 sections in `f64`, 3 in `f32`); strided `lfilter` in 2048-sample blocks and `filtfilt` in 4096-sample blocks, both with carried state. LLVM packs the `f32` state of a four-section cascade badly (0.66x), so pure Rust keeps the runtime loop there and the route declines it.
  - **Proved:** `sos_cascade2_f32_opt` and `sos_cascade4_f32_opt`, because the proved build ran single-channel `f32` cascades of four or more sections one section per pass (0.42x-0.48x). All four `f32`/`f64` cascades now also have a `final_state` contract, which blockwise filtering depends on. **69** exported `rs_*` symbols; the only 2 `ud2` traps in the library are in the runtime `_overflow` and `_panic` stubs.
  - **Not proved, by decision:** an order-N `lfilter` kernel. A single channel is bound by the latency of its feedback chain, and the native loop already beats SciPy. Strided blocks reuse the proved biquad kernel.
  - Three planted Rattle bugs (swapped coefficients in `sos_cascade4_f32_opt`, swapped states in `sos_cascade2_f32_opt` and `sos_cascade4_f64_opt`) were rejected; the source was restored byte for byte. Eleven planted Rust bugs were caught by `scipy/_rattle/tests`.
  - `scipy.signal` and `scipy._rattle`: 17,099 passed on both builds, in `auto` and `all`.
  - **Timings against SciPy's own kernels in the same build** (`taskset -c 2`, Ryzen 9 7900X3D, proved build):

| Workload | Before | After |
|---|---:|---:|
| `filtfilt` order 6, 150,000 | 0.55x | 1.49x |
| `lfilter` biquad, column of 8640000x2 (f64) | 0.79x | 1.74x |
| `sosfilt` 4 sections, 1x1000000 (f32) | 0.46x (off by default) | 1.40x |
| `sosfilt` 4 sections, 64x30000 (f32) | 4.58x (off by default) | 4.56x |

  - Matrix of 308 cases per build in `auto`: outputs all bit-identical; worst served case 0.99x; a declined call costs up to 0.5 us (0.96x on the shortest `sosfilt` calls).
  - Downstream against the PyPI 1.18.1 wheel: geometric mean 1.40x to 1.51x (pure Rust 1.35x to 1.44x), median 1.12x to 1.34x. HeartPy 1.42x, pyloudnorm 1.36x, SpikeInterface 1.65x, ObsPy filter 1.27x.
  - **Known failure, older than this wave:** `istft_reuses_scratch_with_unchanged_bits` in `tests/w7_rattle_kernels_parity.rs` differs in the last bit in both feature modes.
- **Wave 10 (allocator dependence, non-finite input, order-1 geometry):**
  - **Date:** 2026-12-23. All three were found while making the downstream benchmark repeatable. No Rattle kernel changed. All of it is in the Rust around the kernels and in the Python routes, so the proofs are the ones of Wave 9.
  - **Allocator dependence:** `sosfilt`, `sosfiltfilt`, the 2-D `ndimage` filters and `distance_transform_edt` allocated temporaries as long as the signal or image on every call (`white_tophat`: 64 MB and 16,264 page faults). The timing then depended on what had run earlier in the process: with a fixed order `white_tophat` measured 7.0x, in a fresh process 1.57x, and ObsPy `decimate` 0.74x. They now work in tiles or strips with carried state and write into the caller's output.
  - Old against new library through the C ABI: 300,000 random finite cases on both builds, sizes on both sides of every block boundary, aliased buffers included. Bit-identical.
  - **Wrong answers with NaN or infinity, published in Waves 7-9:** `correlate1d_antisym_f64` skips the center tap, whose weight is 0. SciPy multiplies by it, so NaN gives NaN. Wave 7 recorded that limit, and the `sobel`, `prewitt`, `gaussian_filter(order=1, 3)` and `gaussian_gradient_magnitude` routes were on by default anyway. The center term is now added in Rust. `detrend` answered where SciPy raises `ValueError`. `correlate`, `convolve`, `oaconvolve`, `hilbert`, `savgol_filter` and the geometric transforms put NaN in other samples; these decline non-finite input now. `test_nonfinite.py` has 104 failures on the old code and none on the new.
  - **In place:** SciPy's `laplace`, `gaussian_laplace` and `gaussian_gradient_magnitude` read input they have overwritten when `output` is the input. The routes gave the result of a separate output. They decline now, so the answer is SciPy's.
  - **Slower by default:** `shift`, `zoom`, `rotate` and `affine_transform` at order 0 and 1 were 0.2x-1.4x, because only order 3 had been measured. `auto` keeps SciPy's kernels there, and for `correlate` with kernels under 15 or signals under 128 samples.
  - `scipy.signal`, `scipy.ndimage`, `scipy.interpolate`, `scipy.fft` and `scipy._rattle`: 30,812 passed on both builds, in `auto` and `all`.
  - Fresh process per call, one CPU, SciPy's kernels in the same build against `auto` (pure Rust), before and after: `tools/rattle/downstream/results/fresh-process.md`.
