#!/usr/bin/env bash
# Time the downstream workloads on five SciPy configurations, in three interleaved rounds.
# Needs `tools/rattle/dev build`. Without `SPIN_BUILD_DIR=build-proved tools/rattle/dev build --proved`,
# the Rattle column is left out and "off" and "all" use the Rust build.
# usage: run.sh [scratch dir]
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
work="${1:-$HOME/scratch/rattle-downstream}"
py="$root/.pixi/envs/test/bin/python"
mkdir -p "$work/results"
configs=(pypi off rust proved all)
other="$root/build-proved-install"
if [[ ! -d "$other" ]]; then
  configs=(pypi off rust all)
  other="$root/build-install"
  rm -f "$work"/results/proved.*
fi
"$root/tools/rattle/dev" python -c pass  # installs the test environment on a fresh checkout
if [[ ! -d "$work/site" ]]; then
  # The packages must import the SciPy under test, so none is installed next to them.
  echo 'scipy ; python_version < "3"' > "$work/override.txt"
  uv pip install -q --python "$py" --target "$work/site" --override "$work/override.txt" numpy==2.3.5 \
    mne==1.13.2 spikeinterface==0.106.2 neurokit2==0.3.0 biosppy==2.2.4 peakutils heartpy==1.2.7 \
    obspy==1.5.2 pyloudnorm==0.2.0 noisereduce==3.0.3 librosa==1.1.0 scikit-image==0.26.0
fi
[[ -d "$work/pypi" ]] || uv pip install -q --python "$py" --target "$work/pypi" --no-deps scipy==1.18.1
one() {
  local config="$1" round="$2" scipy mode=auto
  case "$config" in
    pypi) scipy="$work/pypi" ;;
    rust) scipy="$(find "$root/build-install" -name site-packages -print -quit)" ;;
    *) scipy="$(find "$other" -name site-packages -print -quit)" ;;
  esac
  case "$config" in off | all) mode="$config" ;; esac
  SCIPY_RATTLE="$mode" PYTHONPATH="$scipy:$work/site" PYTHONSAFEPATH=1 OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 NUMBA_CACHE_DIR="$work/numba" \
    taskset -c "${BENCH_CPU:-2}" "$py" "$root/tools/rattle/downstream/workloads.py" \
    "$config" "$work/results/$config.$round.json" "$work/results/$config.npz"
}
REPEATS=3 one pypi warm > /dev/null
for config in "${configs[@]}"; do one "$config" 1; done
for ((i = ${#configs[@]} - 1; i >= 0; i--)); do one "${configs[i]}" 2; done
for config in "${configs[@]}"; do one "$config" 3; done
PYTHONPATH="$work/site" "$py" "$root/tools/rattle/downstream/report.py" "$work/results" | tee "$work/report.md"
