#!/usr/bin/env bash
# Run downstream packages' own test suites on the PyPI wheel and on the fork, and compare test by test.
# Needs the scratch directory of run.sh. Timing does not matter here, so the machine may be busy.
# usage: [JOBS=8] suites.sh [scratch dir]
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
here="$root/tools/rattle/downstream"
work="${1:-$HOME/scratch/rattle-downstream}"
py="$root/.pixi/envs/test/bin/python"
out="$work/suites"
mkdir -p "$out" "$work/src"
if [[ ! -d "$work/testing" ]]; then
  uv pip install -q --python "$py" --target "$work/testing" --no-deps pytest-astropy-header pytest-doctestplus \
    pytest-remotedata pytest-localserver werkzeug pytest-timeout pytest-xdist execnet pytest-mpl pytest-rerunfailures pooch \
    platformdirs pytest-arraydiff pytest-filter-subpackage pytest-astropy pytest-cov coverage pytest-mock pytest-json-report \
    pytest-metadata asdf asdf-standard asdf-transform-schemas asdf-astropy asdf-coordinates-schemas asdf-wcs-schemas gwcs \
    semantic-version attrs hypothesis sortedcontainers beautifulsoup4 soupsieve \
    polars polars-runtime-32 refleak
  # nilearn logs differently, and fails, when rich is installed. Only scikit-image needs it.
  uv pip install -q --python "$py" --target "$work/testing-skimage" --no-deps pytest-pretty rich markdown-it-py mdurl pygments
fi
fetch() {  # name, repository, tag: suites that are not in the wheels
  [[ -d "$work/src/$1" ]] || git -c advice.detachedHead=false clone -q --depth 1 --branch "$3" "https://github.com/$2.git" "$work/src/$1"
}
fetch scikit-image scikit-image/scikit-image v0.26.0
fetch trackpy soft-matter/trackpy v0.7
fetch pybaselines derb12/pybaselines v1.2.1
fetch mne mne-tools/mne-python v1.13.2
site="$work/site"
# The projects' own options ask for plugins that change nothing here, so they are left out.
printf '[pytest]\n' > "$out/pytest.ini"
suites=(
  "scikit-image|$work/src/scikit-image/tests/skimage"
  "nilearn|$site/nilearn/tests $site/nilearn/image/tests $site/nilearn/glm/tests"
  "photutils|$site/photutils"
  "statsmodels|$site/statsmodels/tsa $site/statsmodels/nonparametric"
  "obspy|$site/obspy/signal/tests $site/obspy/core/tests/test_trace.py $site/obspy/core/tests/test_stream.py"
  "xarray|$site/xarray/tests/test_interp.py $site/xarray/tests/test_missing.py"
  "trackpy|$work/src/trackpy/trackpy/tests --ignore=$work/src/trackpy/trackpy/tests/locate/test_brightfield_ring.py"  # imports the tests from the package
  "pybaselines|$work/src/pybaselines/tests"
  "mne|$work/src/mne/mne/tests/test_filter.py $work/src/mne/mne/time_frequency/tests"
)
configs=(pypi rust)
[[ ! -d "$root/build-proved-install" ]] || configs+=(proved)
for config in "${configs[@]}"; do
  case "$config" in
    pypi) scipy="$work/pypi" ;;
    rust) scipy="$(find "$root/build-install" -name site-packages -print -quit)" ;;
    proved) scipy="$(find "$root/build-proved-install" -name site-packages -print -quit)" ;;
  esac
  for suite in "${suites[@]}"; do
    name="${suite%%|*}"
    xml="$out/$name.$config.xml"
    [[ ! -e "$xml" ]] || continue
    run="$out/run/$name.$config"
    mkdir -p "$run"
    extra="$work/testing"
    [[ "$name" != scikit-image ]] || extra+=":$work/testing-skimage"
    jobs="${JOBS:-8}"
    # obspy and trackpy mutate class/module state between tests, so xdist workers break them.
    [[ "$name" != obspy && "$name" != trackpy ]] || jobs=0
    # shellcheck disable=SC2086
    (cd "$run" && PYTHONPATH="$scipy:$work/meta:$site:$extra" PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 \
      OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=2 MPLBACKEND=Agg NUMBA_CACHE_DIR="$work/numba" \
      "$py" -m pytest ${suite#*|} -q -n "$jobs" -c "$out/pytest.ini" -p no:cacheprovider --import-mode=importlib --timeout 600 \
      -W ignore --junitxml="$xml") > "$out/$name.$config.log" 2>&1 || true
    echo "$config $name: $(tail -1 "$out/$name.$config.log")"
  done
done
"$py" "$here/compare_suites.py" "$out" | tee "$out/suites.md"
