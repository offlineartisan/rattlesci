# I replaced SciPy's DSP kernels and benchmarked ten packages that depend on them

I have a SciPy 1.18.1 fork that swaps many of its compiled DSP loops for a Rust crate, plus optional
AVX2 kernels written in [Rattle](https://github.com/anthropics/rattle), a Rust-like language with
machine-checked proofs. The public API is unchanged. If the new kernel doesn't cover a call, the call goes
to SciPy's own code.

Kernel microbenchmarks looked good, but nobody calls a kernel. People call `mne.filter.filter_data` or
`skimage.feature.canny`. So I picked 24 ordinary calls from ten packages, before timing any of them, and ran
those packages unmodified.

- 16 of the 24 got at least 1.21x faster. The best was 7.0x.
- 8 landed within 7% of stock SciPy, which mostly means they spend their time somewhere else.
- The geometric mean is 1.51x and the median is 1.34x. The median is closer to what you should expect.
- My first run had two real regressions, at 0.77x and 0.87x. I fixed them, and explain both below.

The five biggest wins are all image filters, and most of that speed comes from memory layout rather than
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

[`demo.py`](demo.py) does this for one MNE call and two scikit-image calls, and prints the kernels that
served each one:

```text
backend: proved-avx2
MNE: 64-channel EEG, 1-40 Hz Butterworth, zero phase
  off 117.2 ms, on 76.2 ms, 1.5x
  routes: signal.sosfiltfilt
  max difference: 0.0e+00 of peak
scikit-image: Canny edges on 1024x1024
  off 70.6 ms, on 15.4 ms, 4.6x
  routes: ndimage.gaussian_filter2d, ndimage.sobel2d
  max difference: 0.0e+00 of peak
scikit-image: white top-hat on 1024x1024
  off 37.1 ms, on 6.5 ms, 5.7x
  routes: ndimage.maximum_filter2d, ndimage.minimum_filter2d
  max difference: 0.0e+00 of peak
```

## All 24 results

"PyPI" is the official SciPy 1.18.1 wheel. "Rust" is the fork's default build. "Rattle" adds the AVX2
kernels. Times are in milliseconds, and the speedup is PyPI over Rattle.

| Package | Call | PyPI | Rust | Rattle | Speedup |
|---|---|--:|--:|--:|--:|
| scikit-image | `white_tophat`, 15x15 | 35.8 | 6.0 | 5.1 | **6.97x** |
| scikit-image | `canny(sigma=2)` | 73.6 | 17.4 | 15.6 | **4.71x** |
| scikit-image | `unsharp_mask(radius=5)` | 27.4 | 8.4 | 6.4 | **4.30x** |
| scikit-image | `median`, 5x5 | 188 | 88.4 | 83.1 | **2.27x** |
| scikit-image | Harris corners | 206 | 122 | 120 | **1.71x** |
| SpikeInterface | `bandpass_filter` | 281 | 192 | 170 | **1.65x** |
| MNE-Python | `filter_data(method="iir")` | 118 | 88.2 | 75.5 | **1.56x** |
| scikit-image | distance transform + watershed | 129 | 91.2 | 90.7 | **1.42x** |
| HeartPy | `filter_signal(bandpass)` | 1.54 | 1.10 | 1.09 | **1.42x** |
| scikit-image | `blob_dog` | 331 | 245 | 242 | **1.37x** |
| pyloudnorm | `integrated_loudness` | 244 | 180 | 179 | **1.36x** |
| ObsPy | detrend, taper, resample | 14.3 | 10.6 | 10.5 | **1.36x** |
| scikit-image | `blob_log` | 615 | 483 | 462 | **1.33x** |
| noisereduce | `reduce_noise` | 227 | 176 | 175 | **1.30x** |
| ObsPy | `Stream.filter`, zero-phase bandpass | 12.5 | 11.8 | 9.8 | **1.27x** |
| librosa | `iirt` | 316 | 289 | 261 | **1.21x** |
| NeuroKit2 | `ecg_process` | 1491 | 1457 | 1439 | 1.04x |
| NeuroKit2 | `eda_process` | 45.2 | 43.5 | 43.7 | 1.04x |
| librosa | `effects.hpss` | 865 | 849 | 849 | 1.02x |
| MNE-Python | `psd_array_welch` | 43.1 | 41.7 | 42.4 | 1.02x |
| BioSPPy | `ecg.ecg` | 142 | 133 | 140 | 1.01x |
| MNE-Python | `resample(method="polyphase")` | 74.4 | 74.7 | 74.3 | 1.00x |
| librosa | `feature.mfcc` | 11.3 | 11.5 | 11.5 | 0.99x |
| MNE-Python | `filter_data()`, default FIR | 142 | 151 | 153 | 0.93x |

EEG is 64 channels by 5 minutes at 500 Hz. Spike data is 64 channels by 10 seconds at 30 kHz, in float32.
ECG, EDA and PPG are 10 minutes. ObsPy gets an hour at 100 Hz. Audio is 30 seconds, or 3 minutes of 48 kHz
stereo for loudness. Images are 1024x1024 float64. All of it is synthetic except the image, which is
scikit-image's `camera` picture tiled 2x2.

With the new kernels switched off, the fork's geometric mean is 1.00x of the PyPI wheel, so the comparison
isn't against a badly compiled SciPy. MNE's FIR filter is the exception: it takes 151 ms in the fork even with
the new kernels off, so the new kernels aren't what slows it down.

## Where the image speedups come from

`scipy.ndimage` handles any number of dimensions. For each axis it copies a line into a buffer, filters the
line, and copies it back. When the axis is vertical, consecutive samples of a line are a whole row apart in
memory.

The crate has a 2-D version that never walks down a column. It treats the vertical pass as arithmetic on
whole rows: add this row, times this weight, to that row. Every access is sequential, and compilers vectorize
that well.

You can see this in the table. Plain Rust takes `canny` from 74 ms to 17 ms. The Rattle kernels take it from
17 to 16. Across all 24 calls, plain Rust has a geometric mean of 1.44x and Rattle brings it to 1.51x. If you
only want the speed, you could get most of it by changing the loop order in C.

## My first run had two regressions

The table above is my second run. In the first, HeartPy ran at 0.77x and pyloudnorm at 0.87x, and
SpikeInterface and ObsPy's filter showed no change. My rule was that a kernel is on by default only if no size
class is slower. My own benchmarks said that rule held. They had missed three cases.

**HeartPy** calls `filtfilt` with a sixth-order transfer function. The crate had a fast loop for second-order
filters and a generic one for everything else, which ran at 0.55x to 0.73x of SciPy's speed on long signals of
order 3 to 10. Now each order up to ten gets its own compiled loop, with the filter state held in registers.
`filtfilt` also works through the signal in blocks, without a scratch copy as long as the signal. The
sixth-order case went from 0.55x to 1.49x.

**pyloudnorm** filters one channel at a time out of an interleaved stereo array. The wrapper copied the whole
column out, filtered it, and copied it back. On three minutes of audio, those copies cost more than the filter
saved. Now it copies 2,048 samples at a time and carries the filter state across blocks. A column that long
went from 0.79x to 1.74x.

**SpikeInterface and ObsPy** use `sosfilt`, which I had left off because it lost at some float64 sizes. It is
now on where it measured faster and declines the rest. On a 64-channel float32 block with four filter
sections, it takes 1.9 ms against SciPy's 8.7 ms. Turning it on also exposed a bad path in the Rattle build:
long single-channel float32 signals with four or more sections ran at less than half of SciPy's speed. I wrote and proved
two more kernels for that.

I then measured 308 combinations of filter, size and layout on each of the two builds. Where a new kernel
runs, the worst result is 0.99x. Where the wrapper declines, the check costs about 0.5 microseconds, which is
4% of the shortest calls.

The 24 calls are the same ones as before, but I tuned against four of them. For those four, this table is no
longer a blind test. The same calls gave a geometric mean of 1.40x before the fixes.

## Are the answers the same?

For 19 of the 24 calls, the output was bit-for-bit identical to the PyPI wheel's. For the other five, the
largest difference was below 1e-15 of the peak value. The fork's 1,204 kernel tests pass on both builds.

My first run disagreed. HeartPy's output was off by 1e-7, which would have been a real bug. The filter turned
out to be fine. NeuroKit2's signal simulator uses SciPy's interpolation, so each build had generated a slightly
different *input*. The filter's narrow passband then amplified a rounding difference by many orders of
magnitude. The benchmark now generates every input with SciPy's kernels.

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

- One machine: a Ryzen 9 7900X3D running Linux, with Python 3.14 and NumPy 2.3.5. I haven't tested Intel or
  ARM. The Rattle kernels need x86-64 with AVX2.
- One thread, pinned to one core. Packages that already run in parallel may see less.
- The 2-D image filters cover float64 only. A float32 or uint8 image goes to SciPy's code and gets no faster.
- FFTs are off by default. The plain Rust FFT loses to SciPy's at many sizes, badly for some of them, so
  FFT-bound code such as MFCCs and MNE's FIR filter gains nothing.
- Each time is the median of three rounds in separate processes, with 3 to 7 calls per round. In the PyPI,
  Rust and Rattle columns, rounds agreed within 7%, apart from one 301 ms noisereduce round on PyPI. BioSPPy
  flips between about 132 and 140 ms from one round to the next, so treat its result as no change.
- This is an experimental fork, unaffiliated with the SciPy project. Don't put it in production.

## Run it yourself

You need `pixi`, `uv` and `cargo`. This builds the plain Rust version, which has most of the speedup:

```bash
git clone -b rattle https://github.com/offlineartisan/rattlesci && cd rattlesci
tools/rattle/dev setup
tools/rattle/dev build
tools/rattle/downstream/run.sh
```

The Rattle build also needs Bazel, 32 GiB of memory and patience, because the compiler has to be bootstrapped.
That takes 4 to 6 hours. The first command downloads the pinned sources and prints the bootstrap commands:

```bash
tools/rattle/dev toolchain
SPIN_BUILD_DIR=build-proved tools/rattle/dev build --proved
```

The workloads are in [`workloads.py`](workloads.py), at about five lines each. The merged output of my run is in
[`results.md`](results.md). If your package leans on
`scipy.signal` or `scipy.ndimage`, send me a call that matters to you. I'd most like to see the ones that get
slower.
