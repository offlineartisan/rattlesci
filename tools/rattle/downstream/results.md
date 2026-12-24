# Downstream benchmark results

All 83 calls across 19 unmodified downstream packages, split into three sets committed in order:

- **first (24 calls, 10 packages):** [`workloads.py`](workloads.py) — tuned against four calls after the first run and after the memory-layout fix.
- **holdout (31 calls, +6 packages):** [`holdout.py`](holdout.py) — chosen before timing; exposed the allocator/page-fault issue that motivated the strip/tile rewrite.
- **holdout 2 (28 calls, +3 packages):** [`holdout2.py`](holdout2.py) — chosen and committed after the kernels were frozen (`011ccc149f`), never tuned against.

## Summary across machines

Every number is the speedup over the official PyPI SciPy 1.18.1 wheel, with 95% bootstrap intervals resampling both rounds and calls. `fork, kernels off` is the same compiled fork with `SCIPY_RATTLE=off`.

| Machine | Rounds | A/A 95% floor | Calls | Build | Geometric mean | Median | Faster / Same / Slower |
|---|--:|--:|---|---|--:|--:|---|
| Ryzen 9 7900X3D, 32 MiB L3 (`cpu 6`) | 10 | 1.2% | all calls (83) | fork, kernels off | 0.98x [0.96, 1.00] | 1.00x [0.99, 1.00] | 8 / 58 / 17 |
| Ryzen 9 7900X3D, 32 MiB L3 (`cpu 6`) | 10 | 1.2% | all calls (83) | Rust | 1.43x [1.28, 1.62] | 1.10x [1.03, 1.35] | 56 / 16 / 11 |
| Ryzen 9 7900X3D, 32 MiB L3 (`cpu 6`) | 10 | 1.2% | all calls (83) | Rattle | 1.49x [1.32, 1.70] | 1.12x [1.03, 1.36] | 54 / 17 / 12 |
| Ryzen 9 7900X3D, 32 MiB L3 (`cpu 6`) | 10 | 1.2% | holdout 2 (28, blind) | Rust | 1.38x [1.12, 1.75] | 1.02x [0.99, 1.34] | 15 / 6 / 7 |
| Ryzen 9 7900X3D, 32 MiB L3 (`cpu 6`) | 10 | 1.2% | holdout 2 (28, blind) | Rattle | 1.42x [1.14, 1.84] | 1.03x [0.99, 1.36] | 14 / 7 / 7 |
| Ryzen 9 7900X3D, 96 MiB 3D V-Cache (`cpu 2`) | 10 | 1.5% | all calls (83) | Rust | 1.46x [1.30, 1.65] | 1.10x [1.04, 1.37] | 55 / 17 / 11 |
| Ryzen 9 7900X3D, 96 MiB 3D V-Cache (`cpu 2`) | 10 | 1.5% | all calls (83) | Rattle | 1.52x [1.34, 1.74] | 1.15x [1.04, 1.37] | 57 / 15 / 11 |
| Ryzen 9 7900X3D, 96 MiB 3D V-Cache (`cpu 2`) | 10 | 1.5% | holdout 2 (28, blind) | Rust | 1.42x [1.14, 1.84] | 1.03x [0.99, 1.38] | 14 / 8 / 6 |
| Ryzen 9 7900X3D, 96 MiB 3D V-Cache (`cpu 2`) | 10 | 1.5% | holdout 2 (28, blind) | Rattle | 1.48x [1.17, 1.93] | 1.03x [0.99, 1.40] | 15 / 7 / 6 |
| Apple M4 (MacBook Air, macOS) | 8 | 3.9% | all calls (83) | fork, kernels off | 0.98x [0.95, 1.02] | 0.99x [0.97, 1.00] | 6 / 52 / 25 |
| Apple M4 (MacBook Air, macOS) | 8 | 3.9% | all calls (83) | Rust | 1.36x [1.24, 1.49] | 1.14x [1.04, 1.38] | 48 / 27 / 8 |
| Apple M4 (MacBook Air, macOS) | 8 | 3.9% | holdout 2 (28, blind) | Rust | 1.32x [1.13, 1.56] | 1.11x [1.00, 1.48] | 16 / 8 / 4 |

## Full reports

- [Ryzen 9 7900X3D — 32 MiB L3 CCD (`cpu 6`, 10 rounds, exit 0)](results/ryzen-32m.md)
- [Ryzen 9 7900X3D — 96 MiB 3D V-Cache CCD (`cpu 2`, 10 rounds)](results/ryzen-96m.md)
- [Apple M4 MacBook Air (macOS, plain Rust, 8 rounds)](results/apple-m4.md)
- [One process per call, before and after the strip/tile memory fix](results/fresh-process.md)
- [Downstream package test suites (9 packages, 42,426 PyPI-passing tests)](results/suites.md)
