#!/usr/bin/env bash
# Time unmodified downstream packages on several SciPy builds, one process per build and round.
# Needs `tools/rattle/dev build`. `SPIN_BUILD_DIR=build-proved tools/rattle/dev build --proved` adds a column.
# Waits for a quiet machine before each process, for up to QUIET_HOURS (12).
# usage: [ROUNDS=10] [BENCH_CPU=2] run.sh [scratch dir] [results name]
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
here="$root/tools/rattle/downstream"
work="${1:-$HOME/scratch/rattle-downstream}"
results="$work/${2:-results}"
cpu="${BENCH_CPU:-2}"
pin=(taskset -c "$cpu")
[[ "$(uname)" == Linux ]] || pin=()  # macOS cannot pin a process to a core
py="$root/.pixi/envs/test/bin/python"
[[ ! -e "$results" ]] || { echo "error: '$results' exists; choose another results name" >&2; exit 1; }
mkdir -p "$results"
"$root/tools/rattle/dev" python -c pass  # installs the test environment on a fresh checkout
if [[ ! -d "$work/site" ]]; then
  # The packages must import the SciPy under test, so none is installed next to them.
  echo 'scipy ; python_version < "3"' > "$work/override.txt"
  uv pip install -q --python "$py" --target "$work/site" --override "$work/override.txt" \
    -r "$here/requirements.txt"
fi
[[ -d "$work/pypi" ]] || uv pip install -q --python "$py" --target "$work/pypi" --no-deps scipy==1.18.1
# A development build has no package metadata, and packages look up SciPy's version there.
if [[ ! -d "$work/meta" ]]; then
  mkdir "$work/meta"
  cp -r "$work/pypi/"scipy-*.dist-info "$work/meta/"
fi
# pypi-b is the same wheel again. Its difference from pypi is what this setup reports for no change.
configs=(pypi pypi-b off rust)
[[ ! -d "$root/build-proved-install" ]] || configs+=(proved)
rust="$(find "$root/build-install" -name site-packages -print -quit)"
{
  echo "started $(date -u +%FT%TZ)"
  echo "commit $(git -C "$root" rev-parse HEAD)$([[ -z "$(git -C "$root" status --porcelain)" ]] || echo ' (modified)')"
  if [[ ${#pin[@]} -gt 0 ]]; then
    echo "pinned to cpu $cpu, $(sed -n 's/^model name.*: //p' /proc/cpuinfo | head -1)"
    echo "L3 $(cat "/sys/devices/system/cpu/cpu$cpu/cache/index3/size"), governor $(cat "/sys/devices/system/cpu/cpu$cpu/cpufreq/scaling_governor")"
  else
    echo "not pinned, $(sysctl -n machdep.cpu.brand_string)"
  fi
  echo "kernel $(uname -sr), $("$py" -V)"
  "$py" -c 'import importlib.metadata as m, sys; print("\n".join(sorted((d.metadata["Name"] + "==" + d.version for d in m.distributions(path=[sys.argv[1]])), key=str.lower)))' "$work/site"
} > "$results/environment.txt"
status=0
for ((round = 1; round <= ${ROUNDS:-10}; round++)); do
  for config in $("$py" -c 'import random, sys; c = sys.argv[2:]; random.Random(int(sys.argv[1])).shuffle(c); print(*c)' "$round" "${configs[@]}"); do
    mode=auto
    case "$config" in
      pypi*) scipy="$work/pypi" ;;
      off) scipy="$rust" mode=off ;;
      rust) scipy="$rust" ;;
      proved) scipy="$(find "$root/build-proved-install" -name site-packages -print -quit)" ;;
    esac
    "$py" "$here/quiet.py" "${QUIET_HOURS:-12}"
    echo "round $round: $config"
    SCIPY_RATTLE="$mode" PYTHONPATH="$scipy:$work/meta:$work/site:$here" PYTHONSAFEPATH=1 PYTHONHASHSEED=0 \
      PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
      NUMBA_CACHE_DIR="$work/numba" VECLIB_MAXIMUM_THREADS=1 ${pin[@]+"${pin[@]}"} \
      "$py" "$here/workloads.py" "$config" "$scipy" "$round" "$results/$config.$round" || status=1
  done
done
PYTHONPATH="$work/site" "$py" "$here/report.py" "$results" > "$results/report.md" || status=1
cat "$results/report.md"
exit "$status"
