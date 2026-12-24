# rattle-signal in this fork

This fork is SciPy 1.18.1 with the [`rattle-signal`](../../scipy/_rattle/rattle_signal) crate and its
[`rattle_opt`](../../scipy/_rattle/rattle_signal/rattle_opt) proofs kept in-tree and wired in behind
SciPy's public API. Validation, error messages, docstrings and array-API handling stay SciPy's. The
crate replaces the kernels underneath.

## How a call is routed

1. An upstream module imports a shim instead of the compiled extension. The diff is one import line:
   `from ._sosfilt import _sosfilt` became `from ._rattle_sosfilt import _sosfilt`.
2. The shim (`scipy/<pkg>/_rattle_*.py`) has the extension's names and signatures. Each kernel has a
   `Route`. If the route is on and the arguments are covered, the shim calls the Cython binding. In every
   other case it calls SciPy's own kernel with the arguments untouched.
3. The binding (`scipy/_rattle/_c_<area>.pyx`) releases the GIL and calls a `rsci_*` function.
4. `scipy/_rattle/rattle_signal/capi/src/<area>.rs` turns pointers into slices and calls the crate.

`SCIPY_RATTLE` picks the routes: `auto` (default), `all`, `off`, or patterns such as `ndimage.*`. See
`scipy/_rattle/__init__.py`. Without `cargo` at build time, SciPy builds and runs on its own kernels.

Upstream functions with no compiled kernel (written in Python) have no extension to stand in for. For
those, put the shim call inside the function, after its validation.

## Proved build

The default build needs only `cargo`. `build --proved` also needs x86-64 Linux with AVX2, Bazelisk installed as
`bazel`, and the Rattle compiler:

```sh
tools/rattle/dev toolchain                # download the pinned sources into .rattle/ (1 GB)
tools/rattle/dev toolchain ~/rattlecage   # or link a rattlecage checkout you already have
tools/rattle/dev build --proved
```

There is no prebuilt compiler. After a download, `toolchain` prints the commands that build one, which takes 4
to 6 hours and needs 32 GiB of memory. Set `RATTLE_ROOT` to use a checkout for one command without linking it.

## Areas

| Area | Upstream kernels |
|---|---|
| `sigfilt` | `_sosfilt`, `_sigtools._linear_filter`, `_upfirdn_apply`, `_spline`, `signal/_spline_filters.py` |
| `sigconv` | the rest of `_sigtools`, `_peak_finding_utils`, `_max_len_seq_inner`, `_czt.py`, `_spectral_py.py`, `_short_time_fft.py`, `_wavelets.py` |
| `design` | `_filter_design.py`, `_fir_filter_design.py`, `_savitzky_golay.py`, `_waveforms.py`, `_ltisys.py`, `_lti_conversion.py`, `_whittaker.py`, `windows/`, `io/wavfile.py` |
| `fft` | `fft/_duccfft/pyduccfft`, `fft/_fftlog_backend.py`, `fft/_helper.py` |
| `ndfilters` | `_nd_image` as used by `ndimage/_filters.py` and `_fourier.py`, `_rank_filter_1d` |
| `ndgeom` | `_nd_image` as used by `ndimage/_interpolation.py`, `_measurements.py` and `_morphology.py`, `_ni_label` |
| `interp1d` | `_ppoly` (1-D), `_dierckx` (1-D), `_fitpack` (1-D), `_cubic.py`, `_polyint.py`, `_bary_rational.py`, `_pade.py` |
| `interpnd` | `_rgi_cython`, `_interpnd`, `_rbfinterp_pythran`, `_ppoly.evaluate_nd`, `_dierckx.evaluate_ndbspline`, `_fitpack` (2-D) |

`sigfilt` holds the worked example: `signal.sosfilt`, end to end.

## Rules

- **Never return a different answer.** A shim serves only the dtypes, shapes, modes, origins, NaN handling
  and parameter ranges the crate reproduces. Everything else falls through. Read the C, C++ or Cython
  kernel being replaced before deciding what is covered.
- **Decline before writing.** A `rsci_*` function that returns `DECLINED` has not touched any output.
- **Do not weaken tests.** Upstream tests and tolerances stay as they are. If one fails with a route on,
  narrow the route or fix the crate.
- **`default=True` needs a measurement** showing no size class is slower than SciPy's kernel. Use a size
  threshold in the shim if only small inputs lose. If a route is slower, set `default=False` and put the
  numbers in `note`.
- **Do not copy whole arrays in the wrapper.** Copying the input first made `sosfilt` slower than SciPy.
  Write into the caller's buffer, or reuse one cache-sized scratch buffer.
- **Skip pointless routes.** If the crate would replace a few NumPy calls that run once at design time,
  leave SciPy's code alone and say so in the coverage file.
- **Overlap is legal.** ndimage lets `output` alias `input`. `nd::map_lines` handles it.
- Shims must work with read-only, non-contiguous, byte-swapped, empty and 0-d inputs, by serving them or by
  falling through.

Each area keeps `tools/rattle/coverage/<area>.md`: one row per public crate item (the re-exports in
`scipy/_rattle/rattle_signal/src/lib.rs`) with the route that uses it, or the reason it has none.

## Working on it

```
tools/rattle/dev setup            # once per checkout
tools/rattle/dev build            # pure-Rust backend (default)
tools/rattle/dev build --proved   # verify proofs and link proved AVX2 kernels
tools/rattle/dev prove            # run Bazel proof checks & build proved .so directly
tools/rattle/dev test --pyargs scipy._rattle -n 4 -q
SCIPY_RATTLE=all tools/rattle/dev test --pyargs scipy.ndimage -n 4 -q
tools/rattle/dev bench ndfilters
tools/rattle/dev crate            # fmt, clippy, and unit tests (add --proved for rattle feature)
```

Fortran, OpenBLAS and the compilers come from SciPy's own `pixi` environments, so nothing needs root.

The proved AVX2 kernels are optional: pass `--proved` (or configure with `-Drattle-proved=true`).
That runs Bazel on `scipy/_rattle/rattle_signal/rattle_opt/`, checks the proofs, and installs
`librattle_signal_rattle.so` next to `libscipy_rattle.so`. It needs the Rattle toolchain at the
path in `rattle_opt/MODULE.bazel` (overridable via `RATTLE_ROOT`). `scipy._rattle.backend()`
reports which build is running.
