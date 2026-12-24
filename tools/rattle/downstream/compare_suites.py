"""Compare the JUnit files from ``suites.sh`` test by test. Exits with 1 if the fork fails a test PyPI passes."""
import collections
import pathlib
import sys
import xml.etree.ElementTree as ET


def outcomes(path):
    found = collections.defaultdict(list)
    for case in ET.parse(path).iter("testcase"):
        kinds = {child.tag for child in case} & {"failure", "error", "skipped"}
        found[case.get("classname", "") + "::" + case.get("name", "")].append(min(kinds, default="passed"))
    return {k: "passed" if set(v) == {"passed"} else sorted(set(v) - {"passed"})[0] for k, v in found.items()}


root = pathlib.Path(sys.argv[1])
bad = False
print("| Suite | Build | Passed | Failed | Skipped | Fails here, passes on PyPI | Passes here, fails on PyPI |")
print("|---|---|--:|--:|--:|--:|--:|")
details = []
for base in sorted(root.glob("*.pypi.xml")):
    name = base.name.removesuffix(".pypi.xml")
    reference = outcomes(base)
    for config in ("pypi", "rust", "proved"):
        path = root / f"{name}.{config}.xml"
        if not path.exists():
            continue
        result = outcomes(path)
        count = collections.Counter(result.values())
        broken = [k for k in reference if reference[k] == "passed" and result.get(k) != "passed"]
        mended = [k for k in reference if reference[k] in ("failure", "error") and result.get(k) == "passed"]
        bad |= bool(broken)
        details += [f"- {name}, {config}: `{k}` ({result.get(k, 'missing')})" for k in broken]
        print(f"| {name} | {config} | {count['passed']} | {count['failure'] + count['error']} | {count['skipped']} "
              f"| {len(broken)} | {len(mended)} |")
if details:
    print("\nFails on the fork and passes on PyPI:\n" + "\n".join(details))
sys.exit(bad)
