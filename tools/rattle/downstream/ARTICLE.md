# I replaced SciPy's DSP kernels and benchmarked 19 packages that depend on them

I maintain an experimental SciPy 1.18.1 fork that swaps many of its compiled DSP loops for an in-tree Rust
crate, plus optional AVX2 kernels written in [Rattle](https://github.com/anthropics/rattle), a Rust-like
language with machine-checked proofs. The public API is unchanged. If the new kernel doesn't cover a call,
the call goes to SciPy's own code.

Kernel microbenchmarks looked good, but nobody calls a kernel. People call `mne.filter.filter_data` or
`skimage.feature.canny`. To measure what actually happens — and to keep myself from overfitting to the calls
I already tuned — I ended up with 83 ordinary calls from 19 unmodified packages in three sets committed to
git in order:

- **first (24 calls, 10 packages):** chosen before timing, then tuned against four calls after the first run.
- **holdout (31 calls, +6 packages):** chosen before timing; exposed an allocator/page-fault bug that led to
  a strip/tile rewrite.
- **holdout 2 (28 calls, +3 packages):** chosen and committed *after* the kernels were frozen
  (`011ccc149f`), and never tuned against.

I ran all 83 calls against the official PyPI SciPy 1.18.1 wheel across three hardware configurations: both
cache designs on a Ryzen 9 7900X3D (the 32 MiB L3 half and the 96 MiB 3D V-Cache half, 10 randomized rounds
each, pinned to one core, with a second copy of the PyPI wheel timed as an A/A noise control) and an Apple M4
MacBook Air (8 rounds, plain Rust only, on AC power with zero thermal throttling).

| Machine | Set | Build | Geometric mean | Median | Faster / Same / Slower |
|---|---|---|--:|--:|---|
| Ryzen 9 7900X3D, 32 MiB L3 | all calls (83) | Rust | **1.43x** [1.28, 1.62] | 1.10x [1.03, 1.35] | 56 / 16 / 11 |
| Ryzen 9 7900X3D, 32 MiB L3 | all calls (83) | Rattle | **1.49x** [1.32, 1.70] | 1.12x [1.03, 1.36] | 54 / 17 / 12 |
| Ryzen 9 7900X3D, 32 MiB L3 | **holdout 2 (28, blind)** | Rust | **1.38x** [1.12, 1.75] | 1.02x [0.99, 1.34] | 15 / 6 / 7 |
| Ryzen 9 7900X3D, 32 MiB L3 | **holdout 2 (28, blind)** | Rattle | **1.42x** [1.14, 1.84] | 1.03x [0.99, 1.36] | 14 / 7 / 7 |
| Ryzen 9 7900X3D, 96 MiB 3D V-Cache | all calls (83) | Rattle | **1.52x** [1.34, 1.74] | 1.15x [1.04, 1.37] | 57 / 15 / 11 |
| Ryzen 9 7900X3D, 96 MiB 3D V-Cache | **holdout 2 (28, blind)** | Rattle | **1.48x** [1.17, 1.93] | 1.03x [0.99, 1.40] | 15 / 7 / 6 |
| Apple M4 (MacBook Air) | all calls (83) | Rust | **1.36x** [1.24, 1.49] | 1.14x [1.04, 1.38] | 48 / 27 / 8 |
| Apple M4 (MacBook Air) | **holdout 2 (28, blind)** | Rust | **1.32x** [1.13, 1.56] | 1.11x [1.00, 1.48] | 16 / 8 / 4 |

Intervals are 95% bootstraps resampling both rounds and calls. On the 32 MiB Ryzen half (max load `1.4`,
zero busy rounds), timing the PyPI wheel against itself gives a median of `1.000x` with 95% of calls within
`1.2%` (`1.5%` on the 96 MiB half, `3.9%` on M4).

Notice why the blind holdout's median (`1.03x` on Ryzen, `1.11x` on M4) is much lower than its geometric mean
(`1.42x–1.48x` on Ryzen, `1.32x` on M4): 11 of the 28 blind calls either hit no new kernel at all (8 calls)
or only a tiny window function (3 calls), and two genuinely got slower. The remaining calls that actually
land on the new kernels still deliver large speedups — up to **6.78x** (`photutils.detection.find_peaks`) and
**8.91x** (`skimage.feature.corner_shi_tomasi`) on calls the kernels were never tuned for.

The biggest wins are still 2-D image filters, and most of that speed comes from memory layout rather than
from the proved SIMD code.

## Three demos

The fork can switch kernels at run time, so each demo makes the same library call twice in one process.

```python
from scipy import _rattle
import numpy as np, mne

eeg = 1e-5 * np.random.default_rng(0).standard_normal((64, 500 * 300))  # 64 channels, 5 min

with _rattle.mode("off"):    # SciPy's kernels
    a = mne.filter.filter_data(eeg, 500, 1, 40, method="iir")
with _rattle.mode("auto"):   # the default
    b = mne.filter.filter_data(eeg, 500, 1, 40, method="iir")

assert np.array_equal(a, b)
```

[`demo.py`](demo.py) runs this for one MNE call and two scikit-image calls, and prints the kernels that
served each one (pinned to the 32 MiB L3 Ryzen core):

```text
backend: proved-avx2
MNE: 64-channel EEG, 1-40 Hz Butterworth, zero phase
  off 121.5 ms, on 62.5 ms, 1.9x
  routes: signal.sosfiltfilt
  max difference: 0.0e+00 of peak
scikit-image: Canny edges on 1024x1024
  off 69.8 ms, on 16.1 ms, 4.3x
  routes: ndimage.gaussian_filter2d, ndimage.sobel2d
  max difference: 0.0e+00 of peak
scikit-image: white top-hat on 1024x1024
  off 36.0 ms, on 4.3 ms, 8.4x
  routes: ndimage.maximum_filter2d, ndimage.minimum_filter2d
  max difference: 0.0e+00 of peak
```

## The 28 blind holdout results

These calls ([`holdout2.py`](holdout2.py)) were committed after the kernels were frozen and never tuned
against. Times in milliseconds are medians across 10 rounds on the 32 MiB L3 Ryzen core (`cpu 6`); speedups
are PyPI over Rattle on Ryzen, and PyPI over plain Rust on Apple M4. The full 83-call tables for all three
machines are in [`results/ryzen-32m.md`](results/ryzen-32m.md),
[`results/ryzen-96m.md`](results/ryzen-96m.md), and [`results/apple-m4.md`](results/apple-m4.md).

| Package | Call | PyPI ms | Rust ms | Rattle ms | Ryzen 32M | Ryzen 96M | Apple M4 (Rust) |
|---|---|--:|--:|--:|--:|--:|--:|
| photutils | `find_peaks()`, 1024x1024 | 25.19 | 4.04 | 3.71 | **6.78x** | **6.18x** | **3.80x** |
| scikit-image | `corner_shi_tomasi()`, 1024x1024 | 75.54 | 13.28 | 12.16 | **6.13x** | **8.91x** | **3.61x** |
| scikit-image | `difference_of_gaussians()`, 1024x1024 | 61.05 | 18.04 | 13.28 | **4.54x** | **4.57x** | **2.19x** |
| scikit-image | `pyramid_reduce()`, 1024x1024 | 17.16 | 4.32 | 4.04 | **4.20x** | **4.10x** | **2.12x** |
| scikit-image | `structural_similarity()`, 1024x1024 | 89.64 | 24.81 | 25.08 | **3.55x** | **4.28x** | **2.69x** |
| scikit-image | `meijering()`, 1024x1024 | 677.2 | 326.6 | 283.5 | **2.39x** | **2.47x** | **1.54x** |
| scikit-image | `shape_index()`, 1024x1024 | 28.85 | 15.85 | 15.62 | **1.80x** | **2.40x** | **1.26x** |
| nilearn | `butterworth()`, 300x5000 | 22.07 | 15.17 | 13.01 | **1.71x** | **1.96x** | **2.01x** |
| NeuroKit2 | `eog_clean()`, 2 min | 0.883 | 0.586 | 0.591 | **1.50x** | **1.57x** | **1.61x** |
| scikit-image | `rescale(1.5, order=3)`, 1024x1024 | 98.81 | 80.12 | 80.27 | **1.23x** | **1.24x** | 0.91x |
| MNE-Python | `Raw.apply_hilbert(envelope)`, 8 ch, 5 min | 16.50 | 14.79 | 14.55 | **1.13x** | **1.20x** | **1.43x** |
| pybaselines | `noise_median()`, 5000 points | 0.534 | 0.519 | 0.480 | **1.11x** | **1.11x** | 0.92x |
| wfdb | `XQRS.detect()`, 1 min | 2.839 | 2.573 | 2.571 | **1.10x** | **1.10x** | **1.14x** |
| librosa | `effects.deemphasis()`, 30 s | 39.06 | 37.89 | 37.91 | 1.03x | 1.03x | 1.07x |
| librosa | `beat_track()`, 30 s | 21.48 | 21.29 | 21.09 | 1.02x | 1.00x | 1.04x |
| SpikeInterface | `gaussian_filter()`, 32 ch float32, 5 s | 167.4 | 164.7 | 167.8 | 1.00x | 1.03x | 1.00x |
| yasa | `moving_transform()`, 10 min | 0.568 | 0.565 | 0.568 | 1.00x | 1.01x | 0.98x |
| librosa | `resample(polyphase)`, 30 s | 5.341 | 5.337 | 5.345 | 1.00x | 1.00x | 1.83x |
| yasa | `bandpower()`, 8 ch, 5 min | 23.82 | 24.05 | 24.04 | 0.99x | 0.99x | 1.00x |
| statsmodels | `seasonal_decompose()`, 100k | 0.999 | 1.000 | 1.007 | 0.99x | 1.00x | 0.98x |
| scikit-image | `optical_flow_ilk()`, 256x256 | 153.0 | 155.2 | 155.6 | 0.98x | 0.99x | 1.00x |
| pybaselines | `rolling_ball()`, 5000 points | 0.213 | 0.223 | 0.220 | 0.97x | 0.98x | 1.02x |
| MNE-Python | `psd_array_multitaper()`, 8 ch, 30 s | 27.69 | 28.74 | 28.78 | 0.96x | 0.96x | 1.42x |
| ObsPy | Chebyshev low-pass and `envelope()`, 30 min | 3.786 | 4.272 | 4.213 | 0.90x | 0.92x | 1.16x |
| pybaselines | `mor()`, 5000 points | 0.095 | 0.109 | 0.109 | 0.88x | 0.92x | 1.08x |
| scikit-image | `blob_doh()`, 1024x1024 | 198.6 | 220.2 | 226.4 | **0.88x** | **0.86x** | **0.59x** |
| wfdb | `resample_sig()`, 10 min | 1.940 | 2.521 | 2.501 | 0.78x | 0.78x | 0.99x |
| NeuroKit2 | `hrv_frequency()`, 5 min | 4.771 | 7.122 | 6.647 | **0.72x** | **0.73x** | **0.81x** |

Across all 83 calls, `fork, kernels off` has a geometric mean of `0.98x` against the PyPI wheel on both
machines (median `1.00x` on Ryzen, `0.99x` on M4). A handful of calls reflect differences between the local
SciPy build and the PyPI wheel rather than the new kernels: on Ryzen, `wfdb.resample_sig` (`0.78x` vs PyPI,
`1.01x` vs `off`), `ObsPy Chebyshev + envelope` (`0.90x` vs PyPI, `1.03x` vs `off`), `MNE filter_data` FIR
(`0.93x` vs PyPI, `1.00x` vs `off`), and `MNE psd_array_multitaper` (`0.96x` vs PyPI, `1.00x` vs `off`)
behave the same with the new kernels switched off. On Apple M4, the reverse happens on `MNE resample`
(`2.14x` vs PyPI, `1.00x` vs `off`) and `librosa resample(polyphase)` (`1.83x` vs PyPI, `1.00x` vs `off`).

Measured strictly against `fork, kernels off` (the exact same SciPy binary, isolating only the new kernels),
the geometric mean across all 83 calls is **1.46x** (Rust) / **1.52x** (Rattle) on the 32 MiB Ryzen core and
**1.49x** (Rust) / **1.55x** (Rattle) on the 96 MiB V-Cache core.

## What the stricter benchmark caught

Randomizing workload order, running fresh processes, and adding blind holdouts exposed real defects that my
earlier benchmark hid.

### 1. An allocator illusion in the original image and IIR kernels

In an earlier draft of this article, `white_tophat(15x15)` measured `7.0x`. When I randomized the order of
workloads, it dropped to `2.1x`, and in a fresh process it dropped to `1.57x`. The culprit was memory
allocation: my 2-D filters and `sosfilt`/`sosfiltfilt` allocated full-image or full-signal temporary buffers
on every call, page-faulting tens of megabytes in a fresh process and looking fast only when earlier
workloads happened to leave recycled heap pages behind.

I rewrote the 2-D filters, distance transform, `sosfilt`, and `sosfiltfilt` to work in small strips or tiles
straight into SciPy's output buffer (copying only when input and output alias). After that fix,
[`results/fresh-process.md`](results/fresh-process.md) jumped `white_tophat` from `1.57x` to `4.45x` in a
fresh process (`8.80x` in the 10-round 32 MiB Ryzen run, `5.05x` on Apple M4), MNE's IIR filter from `1.33x`
to `3.10x` fresh (`1.92x` in the 10-round run), and ObsPy's `Trace.decimate` from `0.74x` to `1.17x`.

### 2. Two genuine regressions caught by the blind holdout (still unfixed)

Because `holdout2.py` stays frozen as a blind test, I did not touch any kernel after timing it. It caught two
real kernel regressions across all three machines:

- **`NeuroKit2 hrv_frequency()` (`0.72x` on Ryzen 32M, `0.73x` on Ryzen 96M, `0.81x` on M4; `0.73x–0.80x` vs `off`):**
  isolated to `signal.welch` (`4.85 ms` off vs `7.63 ms` on). Even though `scipy.fft` is off by default,
  `signal.welch` calls the crate's internal FFT, which loses to SciPy's pocketfft at NeuroKit2's long Welch
  segment length.
- **`scikit-image blob_doh()` (`0.88x` on Ryzen 32M, `0.86x` on Ryzen 96M, `0.59x` on M4; `0.89x–0.61x` vs `off`):**
  isolated to `ndimage.maximum_filter1d` (3 calls across the 3-D `(5, 1024, 1024)` scale-space cube, where
  strided 1-D max filtering loses to SciPy). On Apple M4, the same `maximum_filter1d` route also pulls
  `blob_dog()` down to `0.80x` (`0.82x` vs `off`).

On the 32 MiB Ryzen half, `SpikeInterface notch_filter(60)` also nudges below parity at `0.97x` (`0.96x` vs
`off`), though it is `1.11x` on the 96 MiB half.

### 3. Earlier first-run regressions (fixed before the kernel freeze)

In my very first 24-call run, HeartPy ran at `0.77x` and pyloudnorm at `0.87x`, while SpikeInterface and
ObsPy's filter didn't move:

- **HeartPy** calls `filtfilt` with a sixth-order transfer function. Specializing orders up to ten with state
  in registers and processing in tiles took it from `0.77x` to `1.44x` (`2.41x` on M4).
- **pyloudnorm** filters one channel at a time out of an interleaved stereo array. Copying 2,048 samples at a
  time with carried state instead of copying the whole 3-minute column took it from `0.87x` to `1.32x`
  (`1.28x` on M4).
- **SpikeInterface and ObsPy** use `sosfilt`, which I enabled where it wins and declined elsewhere, plus two
  more proved AVX2 kernels for single-channel float32 signals.
- **Low-order geometric transforms** (`shift`, `zoom`, `rotate`, `affine_transform` at orders 0 and 1) turned
  out to be up to 2x slower than SciPy when checked by order, so `auto` mode now hands them back to SciPy.

## Where the image speedups come from

`scipy.ndimage` handles any number of dimensions. For each axis it copies a line into a buffer, filters the
line, and copies it back. When the axis is vertical, consecutive samples of a line are a whole row apart in
memory.

The crate has a 2-D version that never walks down a column. It treats the vertical pass as arithmetic on
whole rows: add this row, times this weight, to that row. Every access is sequential, and compilers vectorize
that well.

You can see this in the numbers. On the 32 MiB Ryzen half, plain Rust takes `canny` from `70.1 ms` to
`17.3 ms`, and Rattle takes it from `17.3 ms` to `15.4 ms`. Across all 83 calls, plain Rust has a geometric
mean of `1.43x` and Rattle brings it to `1.49x`. If you only want the speed, you could get most of it by
changing the loop order in C.

## Correctness: outputs, NaN bugs, ARM64 FMA, and 42,426 package tests

Auditing the outputs and running downstream test suites caught real bugs before this went out:

- **NaN and infinity handling (fixed before the freeze):** `sobel`, `prewitt`, Gaussian derivatives, and
  gradient magnitude could return a finite number where SciPy returns `NaN` because the antisymmetric 1-D
  loop skipped the zero centre tap (`0 * NaN = NaN`). `detrend` returned a value where SciPy raises
  `ValueError`. Several convolutions and geometric routes placed `NaN` in different samples than SciPy, and
  now decline non-finite input. All 30,812 SciPy tests in the touched modules pass on x86-64 Linux across
  all four configurations (`rust`/`proved` × `auto`/`all`), and 300,000 random finite C-ABI fuzz cases match
  bit for bit across the strip/tile rewrite.
- **Benchmark outputs on x86-64:** **60 of 83** outputs match the PyPI wheel bit for bit. Twenty-two more are
  within `1e-12` of peak. One call exceeds that limit: `skimage.metrics.structural_similarity()` differs by
  `1e-11` of peak, because it divides by local variances near zero and magnifies a 1-ULP difference in
  `uniform_filter` (SciPy divides by the window size; the new kernel multiplies by its reciprocal). Against a
  `long double` reference, SciPy's error is `1.2e-11` and the new kernel's is `1.3e-11`, so `report.py`
  carries a named exception for it.
- **Benchmark outputs on Apple Silicon (ARM64):** 31 of 83 outputs match the PyPI wheel bit for bit, and 8
  narrow-band IIR or float32 calls differ by `3e-12` to `1e-7` of peak (`HeartPy` `1.08e-7`, `BioSPPy`
  `8.37e-8`, `SpikeInterface` up to `2.13e-8`). With the new kernels switched off, `off` matches the PyPI
  wheel bit for bit on all 8 calls. The cause is FMA contraction: Apple Clang compiles SciPy's C/C++ code
  with `-ffp-contract=fast` by default, while Rust does not contract separate multiply-adds. On SciPy's own
  test suite on Apple M4, the default build had 350 FMA-related diffs (6 in `scipy.interpolate` plus 344
  parity tests); rebuilding SciPy's C/C++ code with `-ffp-contract=off` passed all 30,809 tests.
- **Downstream package test suites ([`results/suites.md`](results/suites.md)):** I ran the test suites of 9
  unmodified packages (`mne`, `nilearn`, `obspy`, `photutils`, `pybaselines`, `scikit-image`, `statsmodels`,
  `trackpy`, `xarray`) against PyPI, Rust, and Rattle on Linux. Out of **42,426** tests that pass on the PyPI
  wheel, **42,425** pass on both the Rust and Rattle builds. The single failure is `nilearn`'s
  `test_resampling::test_reorder_img_non_native_endianness[True]`, which asserts zero-tolerance
  `assert_equal` between an identical 3-D volume stored as `<f8` (routed to `ndimage.spline_filter3d`, which
  filters axes 2→1→0 for cache locality) and `>f8` (declined by the native-byteorder check and filtered by
  SciPy in 0→1→2 order), producing a `1.11e-15` difference.

## What is proved, and what isn't

Each optimized Rattle kernel has a contract saying that its output equals a scalar reference recurrence,
element by element. This is the heart of the one for a second-order filter section:

```text
ensures samples {
    (k : ℕ) → k < min (length input.now) (length output.old) →
        canonicalize (get_or output.new k canonical_nan)
        ≡ specs.sos_sample64 ... k
}
```

That is an exact statement about IEEE floating point, with NaNs treated as equal. It has no error tolerance.
It says the unrolled and vectorized loops round in the same places as the simple one.

It is easy to read too much into that, so here are the limits:

- **The shared library is not a verified binary.** The proofs cover the kernels' source. The step that links
  Rattle code into a C library produces an ordinary optimized build, and no theorem covers its machine code.
- **The Rust, Cython and Python layers aren't proved.** They are tested. They also have to respect each
  kernel's preconditions, and nothing checks that they do.
- **The reference is my transcription of SciPy's arithmetic.** The proof doesn't know what SciPy does. The
  parity tests make that connection.
- **Rattle is a research preview,** and its own documentation lists known holes.

The benefit I get in practice is narrower: I can unroll, interleave and vectorize a recursive filter, and the
build fails if I change a rounding step.

## Before you get excited

- Tested on two machines: a Ryzen 9 7900X3D (Linux, Python 3.14.2, both the 32 MiB L3 and 96 MiB 3D V-Cache
  CCDs) and an Apple M4 MacBook Air (macOS, plain Rust only). No Intel numbers yet. The Rattle kernels need
  x86-64 with AVX2.
- One thread (`OMP_NUM_THREADS=1`, pinned to one core on Linux). Packages that already run in parallel may
  see less.
- The 2-D image filters cover float64 only. A float32 or uint8 image goes to SciPy's code unless the package
  casts it to float64 first.
- `scipy.fft` is off by default, because the plain Rust FFT loses to SciPy's at many sizes — and as
  `hrv_frequency()` showed, `signal.welch` still leaks that internal FFT on long Welch segments.
- On the 96 MiB V-Cache Ryzen run, 3 of the 50 processes caught brief background load spikes (`load > 3.0`),
  and on the Apple M4 run 3 of 32 processes had `load` between `3.1` and `3.5` and the run stopped after 8 of
  10 rounds. The 32 MiB Ryzen run completed all 10 rounds with max load `1.4` and zero warnings; excluding
  the two noisy rounds on the 96 MiB half changes every summary by at most `0.01x`.
- This is an experimental fork, unaffiliated with the SciPy project. Don't put it in production.

## Run it yourself

You need `pixi`, `uv` and `cargo`. This builds the plain Rust version (works on Linux and macOS), which has
most of the speedup, and runs the 10-round 83-call benchmark and 9-package test suite comparison:

```bash
git clone -b rattle https://github.com/offlineartisan/rattlesci && cd rattlesci
tools/rattle/dev setup
tools/rattle/dev build
tools/rattle/downstream/run.sh
tools/rattle/downstream/suites.sh
```

The Rattle build (x86-64 Linux with AVX2) also needs Bazel, 32 GiB of memory and patience, because the
compiler has to be bootstrapped. That takes 4 to 6 hours. The first command downloads the pinned sources and
prints the bootstrap commands:

```bash
tools/rattle/dev toolchain
SPIN_BUILD_DIR=build-proved tools/rattle/dev build --proved
```

The three workload sets are in [`workloads.py`](workloads.py), [`holdout.py`](holdout.py), and
[`holdout2.py`](holdout2.py). All full machine reports and package test-suite comparisons are under
[`results.md`](results.md). If your package leans on `scipy.signal` or `scipy.ndimage`, send me a call that
matters to you — especially the ones that get slower.
