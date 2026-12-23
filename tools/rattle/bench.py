"""Times public SciPy calls on SciPy's kernels and on rattle-signal.

``bench.py <area>`` imports ``cases_<area>``, whose ``CASES`` is a list of
``(route name, label, zero-argument callable)``. Prints one Markdown row per case with the
minimum over repeats, and the speedup (above 1 means rattle-signal is faster).
"""
import importlib
import sys
import timeit

from scipy import _rattle


def best(call):
    timer = timeit.Timer(call)
    number, elapsed = timer.autorange(lambda n, t: None)
    number = max(1, int(number * 0.05 / elapsed))
    return min(timer.repeat(9, number)) / number


areas = sys.argv[1:]
print(f"backend: {_rattle.backend()}\n")
print("| Route | Case | SciPy ms | rattle ms | Speedup | auto |")
print("|---|---|---:|---:|---:|---|")
for area in areas:
    for name, label, call in importlib.import_module(f"cases_{area}").CASES:
        route = _rattle.routes()[name]
        with _rattle.mode("off"):
            call()
            native = best(call)
        with _rattle.mode(name):
            before = route.hits
            call()
            served = route.hits > before
            ours = best(call)
        # A second native pass guards against drift between the two measurements.
        with _rattle.mode("off"):
            native = min(native, best(call))
        if not served:
            print(f"| {name} | {label} | {native * 1e3:.4f} | not served | | |")
            continue
        print(f"| {name} | {label} | {native * 1e3:.4f} | {ours * 1e3:.4f} "
              f"| {native / ours:.2f}x | {'on' if route.default else 'off'} |", flush=True)
