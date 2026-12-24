# `interp1d` coverage

One row per 1-D public item re-exported from `scipy/_rattle/rattle_signal/src/lib.rs` (excluding
2-D/N-D items owned by `interpnd`).

| Crate item | Route | Default | Notes |
|---|---|---|---|
| `horner_cubic_f64` | `interpolate.ppoly_eval` | on (`len(xp) >= 256`) | Used directly by `rsci_ppoly_eval_f64` tiled gather path for cubic (`k == 4, dx == 0`); 1.20x on 65536 random |
| `horner_cubic_const_f64` | `interpolate.ppoly_eval` | on (`len(xp) >= 256`) | Used directly by `rsci_ppoly_eval_f64` run-detection path (runs >= 8); 3.62x (4096 sorted), 6.98x (65536 sorted) |
| `PPoly` | `interpolate.ppoly_eval` | on (`len(xp) >= 256`) | Zero-copy slice evaluation over `(k, m, 1)` real `f64` (`dx >= 0`, ascending `x`); covers `CubicSpline`, `PchipInterpolator`, `CubicHermiteSpline`, `Akima1DInterpolator` calls; falls through for complex, `n > 1`, descending `x`, non-contiguous, `len(xp) < 256`; ascending-power fallback on `±inf` matches SciPy |
| `BPoly` | `interpolate.bpoly_eval` | on (`len(xp) >= 256`) | Zero-copy 1-D real `f64` evaluation (`nu == 0`, ascending `x`); closed-form degree 0–3 for exact parity and de Casteljau for degree >= 4; 2.47x (deg3 65536 sorted), 4.25x (deg5 65536 sorted); `nu > 0` falls through |
| `BSpline` | `interpolate.bspline_eval` | on (`len(xp) >= 256`) | Zero-copy 1-D real `f64` de Boor evaluation (`nu == 0`) with cursor-hint binary search and `__fitpack.cc`-exact knot-span / repeated-knot semantics; 2.46x (k=3 65536 sorted), 1.42x (k=3 65536 random) |
| `splev` | `interpolate.splev` | on | Zero-copy 1-D FITPACK `splev` (`der == 0`, `1 <= k <= 5`, `ext in (0, 1, 3)`); `ext == 2` falls through because SciPy raises `ValueError`; 1.10x (64 sorted), 3.47x (65536 sorted), 1.72x (65536 random) |
| `splint` | `interpolate.splint` | off | Calls `rattle_signal::splint`; 0.50x on 257-knot k=3 (0.0028 ms vs SciPy 0.0014 ms) due to Cython/`Vec` copy overhead vs scalar FITPACK C |
| `BarycentricInterpolator` | `interpolate.barycentric_eval` | on | Fused zero-allocation 1-D real `f64` evaluation (avoids `(len(x), len(xi))` outer matrix); 3.28x (40 nodes, 64), 7.41x (40 nodes, 4096) |
| `AaaInterpolator`, `FloaterHormannInterpolator` | `interpolate.bary_rational_eval` | on | Fused zero-allocation `_BaryRational.__call__` for 1-D real `f64` finite/`NaN` queries (`±inf` falls through to avoid cancellation mismatch in `np.sum`); 1.81x (FH 200 nodes, 64), 2.53x (FH 200 nodes, 4096), 2.58x (AAA, 4096) |
| `CubicSpline`, `CubicBcType` | — (eval via `interpolate.ppoly_eval`) | — | Construction runs once at setup using LAPACK `solve_banded`; hot evaluation routes through `interpolate.ppoly_eval` |
| `PchipInterpolator`, `pchip_interpolate` | — (eval via `interpolate.ppoly_eval`) | — | Construction runs once at setup in NumPy; hot evaluation routes through `interpolate.ppoly_eval` |
| `CubicHermiteSpline` | — (eval via `interpolate.ppoly_eval`) | — | Construction runs once at setup in NumPy; hot evaluation routes through `interpolate.ppoly_eval` |
| `Akima1DInterpolator`, `AkimaMethod` | — (eval via `interpolate.ppoly_eval`) | — | Construction runs once at setup in NumPy; hot evaluation routes through `interpolate.ppoly_eval` |
| `interp1d_linear` | — | — | `interp1d(kind='linear')` already uses `np.searchsorted` + vectorized NumPy; minimal setup/call win |
| `bspline_derivative`, `bspline_antiderivative`, `bspline_integrate`, `bspline_basis_element` | — | — | Setup/small Python wrappers over short knot loops and `splint` |
| `make_interp_spline`, `make_lsq_spline`, `make_smoothing_spline` | — | — | Construction runs once at setup using LAPACK banded solvers (`solve_banded`, `cho_solve_banded`); hot evaluation routes through `interpolate.bspline_eval` |
| `splrep`, `make_splrep`, `make_splprep`, `generate_knots` | — | — | `splrep` maintains mutable `_curfit_cache` state for `task=1` and FITPACK `ier`/`fp`/`msg` warnings; `make_splrep`/`make_splprep` call `_dierckx` QR routines once at setup |
| `splder`, `splantider`, `spalde`, `sproot`, `insert_knot`, `Tck` | — | — | Pure Python array-API wrappers (`splder`/`splantider`), single-point eval (`spalde`), or infrequent setup/root-finding calls (`sproot`/`insert_knot`) |
| `UnivariateSpline`, `InterpolatedUnivariateSpline`, `LsqUnivariateSpline` | — | — | Legacy FITPACK wrappers; evaluation/integration delegate to `splev`/`splint` |
| `KroghInterpolator`, `approximate_taylor_polynomial`, `lagrange_poly`, `pade_approx` | — | — | Infrequent setup-time/deprecated (`lagrange`, `pade`) routines with small arrays |
