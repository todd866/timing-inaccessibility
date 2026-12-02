#!/usr/bin/env bash
# Regenerates every result file for biosystems/2_maxwell deterministically from fixed seeds.
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$HOME/.cargo/bin:$PATH"
cargo build --release
BIN=target/release/timing_inaccessibility_sim
OUT="../results"
mkdir -p "$OUT"
for assay in trb_benchmarks path_degeneracy projection_bound stochastic_resonance kuramoto; do
  echo "== $assay $(date -u +%H:%M:%SZ)"
  "$BIN" "$assay" "out=$OUT"
done
echo "== done $(date -u +%H:%M:%SZ)"
