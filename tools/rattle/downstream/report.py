"""Turn the JSON files from ``run.sh`` into Markdown. ``report.py <results dir>``.

Exits with 1 if a workload failed, an output changed between rounds, or an output differs from the PyPI
wheel's by more than ``TOLERANCE`` of its peak.
"""
import json
import pathlib
import sys

import numpy as np

TOLERANCE = 1e-12
# Set after the limit above had failed the run. The reason is printed with the results.
EXCEPTIONS = {"`structural_similarity()`": (1e-10, (
    "it divides by local variances near 0, which magnifies the last bit of `uniform_filter` (SciPy divides by the "
    "window size, the new kernel multiplies by its reciprocal). Against a long double reference SciPy's error is "
    "1.2e-11 and the new one 1.3e-11"))}
NAMES = {"off": "fork, kernels off", "rust": "Rust", "proved": "Rattle"}

root = pathlib.Path(sys.argv[1])
runs = {}
for path in root.glob("*.json"):
    config, number = path.stem.rsplit(".", 1)
    runs.setdefault(config, {})[int(number)] = json.loads(path.read_text())
problems = [f"{c} round {n}: {k}: {e}" for c, rounds in runs.items() for n, r in rounds.items()
            for k, e in r["errors"].items()]
numbers = sorted(set.intersection(*(set(r) for r in runs.values())))
if any(len(r) != len(numbers) for r in runs.values()):
    problems.append("some rounds are missing")
MAX_LOAD = 3.0
problems += [f"{c} round {n}: the machine was busy, load average {r['load']:.1f}"
             for c, rounds in runs.items() for n, r in rounds.items() if r["load"] > MAX_LOAD]
arrays = {c: np.load(root / f"{c}.npz") for c in runs}
keys = sorted(set.intersection(*(set(r["times"]) for rounds in runs.values() for r in rounds.values())))
order = [c for c in ("rust", "proved") if c in runs]
rng = np.random.default_rng(0)
picks = rng.integers(0, len(numbers), (10_000, len(numbers)))  # the same rounds for every workload


def times(config, key):
    """Median call per round, in ms."""
    return np.array([1e3 * np.median(runs[config][n]["times"][key]) for n in numbers])


def log_speedup(config, key, baseline="pypi"):
    """Log speedup over the PyPI wheel, or another build, in each round."""
    return np.log(times(baseline, key) / times(config, key))


def interval(samples):
    return np.exp(np.percentile(samples, [2.5, 97.5]))


def difference(config, key):
    name = key.replace("/", "%")
    a, b = arrays["pypi"][name], arrays[config][name]
    if a.shape != b.shape:
        return np.inf
    if np.array_equal(a, b, equal_nan=True):
        return 0.0
    if not np.array_equal(np.isfinite(a), np.isfinite(b)):
        return np.inf
    ok = np.isfinite(a)
    return np.abs(a[ok] - b[ok]).max() / np.abs(a[ok]).max()


for config, rounds in runs.items():
    for key in keys:
        if len({r["digests"][key] for r in rounds.values()}) > 1:
            problems.append(f"{config}: {key}: output changes between rounds")
        limit = next((e[0] for name, e in EXCEPTIONS.items() if name in key), TOLERANCE)
        if difference(config, key) > limit:
            problems.append(f"{config}: {key}: differs from PyPI by {difference(config, key):.0e} of peak")

control = np.array([np.median(log_speedup("pypi-b", k)) for k in keys])
floor = np.exp(np.percentile(np.abs(control), 95))
print(f"{len(numbers)} rounds. The PyPI wheel against itself: median ratio {np.exp(np.median(control)):.3f}x, "
      f"95% of calls within {floor - 1:.1%}, worst {np.exp(np.abs(control).max()) - 1:.1%}.")
every = [r for rounds in runs.values() for r in rounds.values()]
print(f"Highest load average at the end of a process {max(r['load'] for r in every):.1f}, "
      f"most preemptions in one {max(r['preempted'] for r in every)}.")
print("A call counts as faster or slower if its 95% interval excludes 1 and its median is beyond "
      f"{floor - 1:.1%}.\n")


def verdict(config, key):
    logs = log_speedup(config, key)
    low, high = interval(np.median(logs[picks], axis=1))
    middle = np.exp(np.median(logs))
    if low > 1 and middle > floor:
        return "faster"
    if high < 1 and middle < 1 / floor:
        return "slower"
    return "same"


def group(key):
    return key.split("|")[0]


GROUPS = {"all calls": keys, **{g: [k for k in keys if group(k) == g] for g in ("holdout 2", "holdout", "first")}}
print("| Calls | Build | Geometric mean | Median | Faster | Same | Slower |")
print("|---|---|--:|--:|--:|--:|--:|")
for title, members in GROUPS.items():
    for config in [c for c in ("off", *order) if c in runs]:
        logs = np.array([log_speedup(config, k) for k in members])
        per_call = np.median(logs[:, picks], axis=2)  # calls x resamples of the rounds
        # Resample the calls too: the interval covers which calls were picked, not only timing noise.
        calls = rng.integers(0, len(members), (len(picks), len(members)))
        boot = per_call[calls, np.arange(len(picks))[:, None]]
        gl, gh = interval(boot.mean(axis=1))
        ml, mh = interval(np.median(boot, axis=1))
        middle = np.median(logs, axis=1)
        found = [verdict(config, k) for k in members]
        print(f"| {title} ({len(members)}) | {NAMES[config]} | {np.exp(middle.mean()):.2f}x [{gl:.2f}, {gh:.2f}] "
              f"| {np.exp(np.median(middle)):.2f}x [{ml:.2f}, {mh:.2f}] | " +
              " | ".join(str(found.count(v)) for v in ("faster", "same", "slower")) + " |")

best = order[-1]
print("\n| Set | Package | Call | PyPI ms | " + " | ".join(f"{NAMES[c]} ms" for c in ("off", *order)) +
      f" | {NAMES[best]} speedup, 95% interval | Verdict | vs kernels off | Output vs PyPI |")
print("|---|---|---|--:|" + "--:|" * (len(order) + 2) + "---|--:|---|")
for key in sorted(keys, key=lambda k: -np.median(log_speedup(best, k))):
    kind, package, label = key.split("|")
    logs = log_speedup(best, key)
    low, high = interval(np.median(logs[picks], axis=1))
    error = max(difference(c, key) for c in order)
    print(f"| {group(key)} | {package} | {label} | " +
          " | ".join(f"{np.median(times(c, key)):.4g}" for c in ("pypi", "off", *order)) +
          f" | {np.exp(np.median(logs)):.2f}x [{low:.2f}, {high:.2f}] | {verdict(best, key)} | "
          f"{np.exp(np.median(log_speedup(best, key, 'off'))):.2f}x | "
          f"{'identical' if error == 0 else f'{error:.0e} of peak'} |")
same = sum(max(difference(c, k) for c in order) == 0 for k in keys)
print(f"\n{same} of {len(keys)} outputs are identical to the PyPI wheel's, bit for bit. "
      f"The rest must be within {TOLERANCE:.0e} of peak.\n")
for name, (limit, reason) in EXCEPTIONS.items():
    print(f"Exception: {name} may differ by {limit:.0e}, because {reason}.\n")
for key in keys:
    print(f"- {key.replace('|', ' ', 2)}: {', '.join(runs[best][numbers[0]]['routes'][key]) or 'no new kernel used'}")
if problems:
    print("\nPROBLEMS\n" + "\n".join(f"- {p}" for p in problems))
    sys.exit(1)
