"""Merge the JSON files from ``workloads.py`` into Markdown. ``report.py <results dir>``."""
import json
import pathlib
import statistics
import sys

import numpy as np

root = pathlib.Path(sys.argv[1])
CONFIGS = ["pypi", "off", "rust", "proved", "all"]
if not list(root.glob("proved.[0-9].json")):
    CONFIGS.remove("proved")
BEST = "proved" if "proved" in CONFIGS else "rust"
COLUMNS = {"pypi": "PyPI ms", "off": "off ms", "rust": "Rust ms", "proved": "Rattle ms"}
shown = [c for c in COLUMNS if c in CONFIGS]
rounds = {c: [json.loads(p.read_text()) for p in sorted(root.glob(f"{c}.[0-9].json"))]
          for c in CONFIGS}
arrays = {c: np.load(root / f"{c}.npz") for c in CONFIGS}


def median(config, key):
    """Median of the per-round medians, in ms."""
    return 1e3 * statistics.median(statistics.median(r["times"][key]) for r in rounds[config])


def spread(config, key):
    each = [statistics.median(r["times"][key]) for r in rounds[config]]
    return max(each) / min(each) - 1


def difference(a, b, i):
    """Largest absolute difference relative to the largest absolute value."""
    x, y = arrays[a][str(i)], arrays[b][str(i)]
    if x.shape != y.shape:
        return "shape"
    if np.array_equal(x, y, equal_nan=True):
        return "identical"
    if not np.array_equal(np.isnan(x), np.isnan(y)):
        return "nan"
    return f"{np.nanmax(np.abs(x - y)) / np.nanmax(np.abs(x)):.0e}"


print("| Package | Call | " + " | ".join(COLUMNS[c] for c in shown)
      + " | vs PyPI | vs off | output | all ms | spread |")
print("|---|---|" + "--:|" * (len(shown) + 2) + "---|--:|--:|")
keys = list(rounds["pypi"][0]["times"])
speedups = []
for i, key in enumerate(keys):
    t = {c: median(c, key) for c in CONFIGS}
    speedups.append(t["pypi"] / t[BEST])
    package, label = key.split("|")
    print(f"| {package} | {label} | " + " | ".join(f"{t[c]:.2f}" for c in shown)
          + f" | {t['pypi'] / t[BEST]:.2f}x | {t['off'] / t[BEST]:.2f}x"
          f" | {difference('off', BEST, i)}; pypi {difference('pypi', BEST, i)}"
          f" | {t['all']:.2f} | {max(spread(c, key) for c in CONFIGS):.0%} |")
print(f"\ngeometric mean vs PyPI: {statistics.geometric_mean(speedups):.2f}x, "
      f"median {statistics.median(speedups):.2f}x")
for key, hits in rounds[BEST][0]["routes"].items():
    print(f"- {key}: {hits}")
for c in CONFIGS:
    for r in rounds[c]:
        for k, e in r["errors"].items():
            print("ERROR", c, k, e)
