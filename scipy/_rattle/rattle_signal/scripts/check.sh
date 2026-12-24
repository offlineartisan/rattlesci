#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RATTLE_ROOT="${RATTLE_ROOT:-$(cd "$ROOT/../../.." && pwd)/.rattle}"
CACHE="${RATTLE_BAZEL_DISK_CACHE:-$HOME/.cache/rattle-bazel-disk-cache}"

echo "=== 1. Uncached Rattle proof verification ==="
(
  cd "$ROOT/rattle_opt"
  bazel test --nocache_test_results --disk_cache="$CACHE" \
    --override_module=rattle="$RATTLE_ROOT/rattle" \
    --override_module=rattle_dsp_proofs="$RATTLE_ROOT/proofs" \
    @rattle_dsp_proofs//dsp_core:dsp_core_test \
    //base:rattle_signal_base_test \
    //opt:rattle_signal_opt_test
)

echo "=== 2. Zero-axiom & duplicate scan ==="
if grep -rnE '^\s*(axiom|sorry|admit|postulate)\b' "$ROOT/rattle_opt" "$RATTLE_ROOT/proofs/dsp_core" --include='*.antt' --include='*.rt'; then
  echo "ERROR: axiom found!" >&2
  exit 1
fi
python3 "$RATTLE_ROOT/docs/dsp/tools/dup_scan.py" --min 2 --extra "$ROOT/rattle_opt"

echo "=== 3. Cargo formatting & clippy checks ==="
(cd "$ROOT" && cargo fmt --check)
(cd "$ROOT" && cargo clippy --offline --all-targets -- -D warnings)
(cd "$ROOT" && cargo clippy --offline --all-targets --features rattle -- -D warnings)

echo "=== 4. Pure-Rust zero-dependency test suite (SciPy 1.18.1 oracle parity) ==="
(cd "$ROOT" && cargo test --offline --release)

echo "=== 5. --features rattle test suite across every selector ==="
for sel in rust sosfilt lfilter fir ndimage fft interp spectral all opt; do
  echo "  -> RATTLE_SIGNAL_RATTLE=$sel"
  (cd "$ROOT" && RATTLE_SIGNAL_RATTLE="$sel" cargo test --offline --release --features rattle --quiet)
done

echo "=== 6. Oracle SHA-256 manifest integrity ==="
(cd "$ROOT/oracle" && sha256sum -c SHA256SUMS --quiet)

echo "ALL RUST + RATTLE CHECKS PASSED."
