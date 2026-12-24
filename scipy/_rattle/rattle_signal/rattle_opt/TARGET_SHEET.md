# Target Sheet — `rattle-signal` (SciPy Section 1 + Section 2 DSP Standalone Rust Crate)

## 1. Repository & Integration Rules
- **Crate:** `rattle-signal` (`scipy/_rattle/rattle_signal` in this SciPy tree), zero-dependency Rust edition 2024 crate.
- **Branch:** `main` (standalone crate; no upstream SciPy PR target).
- **CI policy:** `agent.ci = local` (local-first; `./scripts/check.sh` is the merge gate).
- **Formatter & lints:** `cargo fmt --check` and `cargo clippy --offline --all-targets -- -D warnings` (both default pure-Rust and `--features rattle`).
- **Oracle:** Frozen SciPy `1.18.1` / NumPy `2.5.5` reference vectors in `oracle/` verified by `oracle/SHA256SUMS` (66 binary `.f64`/`.f32` files, seed `20261222`).

## 2. Execution Targets & Backends
- **Default build (`cargo build --release`):** Portable pure Rust (`std` only, zero external crates, zero `unsafe`). Runs on any Rust target (`x86_64`, `aarch64`, `wasm32`, etc.). No FP contraction (`mul_add` is never called).
- **Optional `--features rattle` (`x86_64-linux` AVX2):** Links the kernels proved at source level, `rattle_opt/bazel-bin/librattle_signal_rattle.so` (`o3 = True`, `whole_program = True`, `0` axioms). Runtime selector via `RATTLE_SIGNAL_RATTLE=rust|sosfilt|lfilter|fir|ndimage|fft|interp|all|opt`.
- **Proof boundary:** Formal Rattle/AnTT proofs cover `rattle_opt/` (`--features rattle`) only. The pure-Rust backport in `src/` is validated empirically against the frozen SciPy 1.18.1 oracle and against `librattle_signal_rattle.so`.

## 3. Section 2 Shipped SciPy Impact Map
| Subpackage | SciPy Native Source | Hot Kernel | Rattle Proved Kernel (`rattle_opt/`) | Contract |
|---|---|---|---|---|
| `scipy.ndimage` | `ni_filters.c:102-108` (`NI_Correlate1D`) | Symmetric folded 1D correlation (`gaussian_filter`, `correlate1d`) | `correlate1d_sym_f64_{base,opt}` (`f64x4`) | Regime B (`0 ULP` exact to `NI_Correlate1D` symmetric order) |
| `scipy.ndimage` | `ni_fourier.c:460-464, 539-592` (`NI_FourierShift`) | Per-element complex phase multiply | `cmul_split_f64_{base,opt}` (`dsp_core::cmul_f64x4`) | Regime B (`0 ULP` on complex multiply); Regime C (`≤ 1e-12` for separable trig vs `sin(a+b)`) |
| `scipy.ndimage` | `ni_splines.c:252-265` (`_apply_filter`) | Causal + anticausal 1-pole B-spline IIR | `spline_causal_bank4_f64_opt`, `spline_anticausal_bank4_f64_opt` (`f64x4`) | Regime B (`0 ULP` exact to `_apply_filter`) |
| `scipy.fft` | `_duccfft` / Cooley-Tukey radix-2 + Bluestein | Split-complex radix-2 butterfly stage & chirp multiply | `fft_radix2_bfly_f64_{base,opt}`, `cmul_split_f64_opt` (`dsp_core::cmul_f64x4`) | Regime B (`0 ULP` on butterfly); Regime C (`≤ 1e-11` end-to-end FFT/DCT vs PocketFFT/duccfft) |
| `scipy.interpolate` | `_ppoly.pyx:evaluate` | Piecewise cubic Horner evaluation (`CubicSpline`, `Pchip`, `PPoly`) | `horner_cubic_f64_{base,opt}` (`f64x4`) | Regime B (`0 ULP` on cubic Horner evaluation); Regime C (`≤ 1e-12` end-to-end spline solve) |

## 4. Pinned CPU-0 Shipped SciPy 1.18.1 Baselines (AMD Ryzen 9 7900X3D, `taskset -c 0`)
- `ndimage.gaussian_filter` `512×512` `sigma=2.5` (`f64`): **4.953 ms**
- `ndimage.uniform_filter` `512×512` `size=9` (`f64`): **3.005 ms**
- `ndimage.fourier_shift` `512×512` (`complex128`): **3.211 ms**
- `ndimage.spline_filter` `512×512` `order=3` (`f64`): **4.229 ms**
- `fft.fft` `65536` (`complex128`): **0.622 ms**
- `fft.dct` `65536` (`f64`, type-II): **0.384 ms**
- `interpolate.CubicSpline` eval `200,000` pts (`f64`): **1.337 ms**
