# `fft` coverage

Status of every public `fft`, `fft_ext`, and FFT-related `rattle_ffi` item re-exported in
`scipy/_rattle/rattle_signal/src/lib.rs`.

All routes are currently `default=False` on the `rust` backend because `pyduccfft` beats
`rattle-signal` on at least one common size class (non-5-smooth / 7-smooth / prime / odd lengths,
16384, or 2D/N-D transforms). All routes pass parity and the full `scipy.fft` + `scipy.fftpack`
suites in `SCIPY_RATTLE=all` mode.

## Routed items

| Crate item | Route(s) | Notes |
|---|---|---|
| `fft_into_f64` | `fft.fft`, `fft.ifft` | Used for 5-smooth & Bluestein 1D `c2c` (and conjugate-dual inverse for `inorm` 0/1) |
| `ifft_inplace_f64` | `fft.ifft` | Used for 5-smooth & Bluestein 1D `c2c` inverse (`inorm == 2`) |
| `fft_7smooth_f64` | `fft.fft`, `fft.ifft` | Used for 7-smooth non-5-smooth 1D `c2c` (and conjugate-dual inverse for `inorm` 0/1) |
| `ifft_7smooth_f64` | `fft.ifft` | Used for 7-smooth non-5-smooth 1D `c2c` inverse (`inorm == 2`) |
| `fft2_f64` | `fft.fftn`, `fft.ifftn` | C-contiguous 2D `c2c` over all axes (and conjugate-dual inverse for `inorm` 0/1) |
| `ifft2_f64` | `fft.ifftn` | C-contiguous 2D `c2c` inverse (`inorm == 2`) |
| `fftn_f64` | `fft.fftn`, `fft.ifftn` | C-contiguous N-D (`ndim >= 3`) `c2c` over all axes |
| `ifftn_f64` | `fft.ifftn` | C-contiguous N-D (`ndim >= 3`) `c2c` inverse (`inorm == 2`) |
| `rfft_f64` | `fft.rfft`, `fft.ihfft`, `fft.fft`, `fft.ifft` | 1D `r2c` forward (and conjugate-dual `ihfft` for `inorm` 0/1; real-input `c2c` with Hermitian mirror) |
| `ihfft_f64` | `fft.ihfft` | 1D `r2c` inverse (`inorm == 2`) |
| `rfft2_f64` | `fft.rfftn`, `fft.ihfftn` | C-contiguous 2D `r2c` ascending axes `(0, 1)` |
| `ihfft2_f64` | `fft.ihfftn` | C-contiguous 2D `r2c` inverse (`inorm == 2`) |
| `rfftn_f64` | `fft.rfftn`, `fft.ihfftn` | C-contiguous N-D (`ndim >= 3`) `r2c` ascending axes |
| `ihfftn_f64` | `fft.ihfftn` | C-contiguous N-D (`ndim >= 3`) `r2c` inverse (`inorm == 2`) |
| `irfft_f64` | `fft.irfft`, `fft.hfft` | 1D `c2r` (`inorm == 2`, conjugate-dual for `hfft`) |
| `hfft_f64` | `fft.hfft`, `fft.irfft` | 1D `c2r` (`inorm` 0/1, conjugate-dual for `irfft`) |
| `irfft2_f64` | `fft.irfftn`, `fft.hfftn` | C-contiguous 2D `c2r` ascending axes `(0, 1)` (`inorm == 2`) |
| `hfft2_f64` | `fft.hfftn`, `fft.irfftn` | C-contiguous 2D `c2r` ascending axes `(0, 1)` (`inorm` 0/1) |
| `irfftn_f64` | `fft.irfftn`, `fft.hfftn` | C-contiguous N-D (`ndim >= 3`) `c2r` ascending axes (`inorm == 2`) |
| `hfftn_f64` | `fft.hfftn`, `fft.irfftn` | C-contiguous N-D (`ndim >= 3`) `c2r` ascending axes (`inorm` 0/1) |
| `DctNorm` | `fft.dct`, `fft.dst` | Normalization enum for Type-II/III fast paths |
| `dct_f64` | `fft.dct` | 1D DCT-II (`Backward`, `Ortho`) with `orthogonalize=None` |
| `idct_f64` | `fft.dct` | 1D DCT-III (`Forward`, `Ortho`, i.e., `idct` Type-II) with `orthogonalize=None` |
| `dst_f64` | `fft.dst` | 1D DST-II (`Backward`, `Ortho`) with `orthogonalize=None` |
| `idst_f64` | `fft.dst` | 1D DST-III (`Forward`, `Ortho`, i.e., `idst` Type-II) with `orthogonalize=None` |
| `DctType` | `fft.dct`, `fft.dctn`, `fft.dst`, `fft.dstn` | Transform type enum (Types I–IV) |
| `DctNormExt` | `fft.dct`, `fft.dctn`, `fft.dst`, `fft.dstn` | Extended normalization enum (`Backward`, `Ortho`, `Forward`) |
| `dct_type_f64` | `fft.dct` | 1D DCT Types I, II (`Forward`), IV |
| `idct_type_f64` | `fft.dct` | 1D DCT Type III (`Backward`) |
| `dst_type_f64` | `fft.dst` | 1D DST Types I, II (`Forward`), IV |
| `idst_type_f64` | `fft.dst` | 1D DST Type III (`Backward`) |
| `dctn_f64` | `fft.dctn` | C-contiguous N-D DCT Types I, II, IV |
| `idctn_f64` | `fft.dctn` | C-contiguous N-D DCT Type III |
| `dstn_f64` | `fft.dstn` | C-contiguous N-D DST Types I, II, IV |
| `idstn_f64` | `fft.dstn` | C-contiguous N-D DST Type III |
| `fht_f64` | `fft.fht` | 1D (or batched along last axis) FFTLog; declines on singular `u[0]` so SciPy emits its warning |
| `ifht_f64` | `fft.ifht` | 1D (or batched along last axis) inverse FFTLog; declines on singular `u[0]` |
| `fhtoffset` | `fft.fhtoffset` | Scalar optimal low-ringing offset |
| `is_5smooth` | `fft.fft`, `fft.ifft` | Selects `fft_into_f64` vs `fft_7smooth_f64` |
| `is_7smooth` | `fft.fft`, `fft.ifft` | Selects `fft_7smooth_f64` / `ifft_7smooth_f64` vs Bluestein |

## Unrouted items

| Crate item | Reason |
|---|---|
| `fft_f64` | Superseded by non-allocating `fft_into_f64` in C ABI |
| `ifft_f64` | Superseded by reused-buffer `ifft_inplace_f64` in C ABI |
| `fft_inplace_f64` | Superseded by `fft_into_f64` (keeps input slice immutable and avoids extra copy on out-of-place calls) |
| `next_fast_len` | 5-smooth-only subset superseded by `next_fast_len_scipy` |
| `next_fast_len_scipy` | Skipped: `pyduccfft.good_size` is already a raw C-API function wrapped in `functools.lru_cache` in `scipy/fft/_helper.py`; routing adds FFI overhead |
| `prev_fast_len` | Skipped: `pyduccfft.prev_good_size` is already a raw C-API function wrapped in `functools.lru_cache` in `scipy/fft/_helper.py`; routing adds FFI overhead |
| `fftfreq` | Skipped: single `np.fft.fftfreq` call with array-API `xp`/`device` dispatch; routing adds FFI overhead and loses non-NumPy support |
| `rfftfreq` | Skipped: single `np.fft.rfftfreq` call with array-API `xp`/`device` dispatch; routing adds FFI overhead and loses non-NumPy support |
| `fftshift` | Skipped: trivial `np.fft.fftshift` call supporting arbitrary dtypes, multi-axis shifts, and array-API namespaces |
| `ifftshift` | Skipped: trivial `np.fft.ifftshift` call supporting arbitrary dtypes, multi-axis shifts, and array-API namespaces |
| `fft_radix2_bfly_f64` | Internal FFT butterfly building block used by `rattle_signal::fft` |
| `fft_stockham_radix3_group_f64` | Internal Stockham radix-3 building block used by `rattle_signal::fft` |
| `fft_stockham_radix4_group_f64` | Internal Stockham radix-4 building block used by `rattle_signal::fft` |
| `fft_stockham_radix5_group_f64` | Internal Stockham radix-5 building block used by `rattle_signal::fft` |
| `fft_stockham_radix7_group_f64` | Internal Stockham radix-7 building block used by `rattle_signal::fft_ext` |
| `fft_stockham_radix8_group_f64` | Internal Stockham radix-8 building block used by `rattle_signal::fft` |
| `fft_stockham_radix8_m1_f64` | Internal Stockham radix-8 `m=1` building block used by `rattle_signal::fft` |

## Deliberate fallthroughs

- Low-precision & extended-precision dtypes (`float32`, `complex64`, `longdouble`, `clongdouble`)
- Multi-worker calls (`workers != 1`)
- Non-null `plan` arguments
- Explicit `orthogonalize=True` / `orthogonalize=False` in `dct`/`dst`/`dctn`/`dstn` (`rattle-signal` couples orthogonalization to `norm="ortho"`)
- `dct` Type-I with length `< 2` (lets SciPy raise its error)
- Non-contiguous N-D arrays and partial/permuted `axes` subsets for N-D transforms (1D strided views, including 1D complex `dct`/`dst` real/imag views, are served via `nd::map_lines`)
- Empty arrays (`size == 0`)
- Read-only `out` buffers (read-only inputs with `out=None` are served)
- Singular `fht`/`ifht` parameters (lets SciPy emit its standard warning)
- `r2r_fftpack` (half-complex FFTPACK format has no crate equivalent)
