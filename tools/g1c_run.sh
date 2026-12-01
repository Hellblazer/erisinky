#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Hal Hildebrand

# G1c: prefix-reuse exactness. Builds examples/g1c_prefix_check and runs every arm once on one model, one engine at a
# time: the default arm (incremental prefill through the prefix cache with one forced rollback, against a cold prefill of
# the same final prompt), the swap arm (a parked context swapped back in, append and rollback), the pinned-head arm
# (live and swapped), and for each a control that breaks the restore or the exchange and must be seen. One more arm is
# a negative control of the poison the swap arm writes between the decoy and the swap: with the poison off, the exchange
# control must NOT be seen (the harness exits 1), which the driver expects.
#
#   tools/g1c_run.sh OUTDIR
#
# Environment:
#   GGUF       the model (required unless G1C_REPORT_ONLY; pass the manifested file)
#   G1C_BIN    the built harness; when set the build step is skipped (default $CARGO_TARGET_DIR or target, then
#              release/examples/g1c_prefix_check)
#   G1C_CARGO  cargo command for the build, default `cargo +1.95.0`
#   G1C_ARMS   the arms to run, space separated, default all of them (names in the table below); a subset ends in
#              `G1C PASS (n of N arms)`, never the bare `G1C PASS`
#   G1C_REPORT_ONLY=1  run nothing: judge the ARM.{rc,secs,out,err} already in OUTDIR
#
# The harness runs on tests/fixtures/qwen-code-0.15.6/run-2.jsonl (10 requests, final prompt about 48.7K tokens, edit
# before request 6) and, for the pinned-head arm, run-3.jsonl as the second session; 64 greedy tokens, context 131072.
#
# Rule (fixed in examples/g1c_prefix_check.rs, which exits 0 only when its arm's expectation holds): the default arm is
# met when at most 1 of 64 argmax positions disagrees and the worst KL is at most 0.01; the swap and pin arms when every
# argmax is equal and the KL is 0; a control when the comparison sees its fault. The run passes iff every arm exits as
# the table says (`want`: 0, or 1 for the negative control), prints every verdict line its row names (`;`-separated),
# and prints no replay failure. A real arm also checks its own shape (the rollback happened, the swap or the pin restore
# was served as intended) and a control fails when its arm's shape is wrong, so none of them can pass by running nothing.
# Engines run one at a time: before each, no phlegethon, ref_logits or g1c_prefix_check process may be running.
set -euo pipefail
OUT=${1:?usage: tools/g1c_run.sh OUTDIR}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
[ -n "${G1C_REPORT_ONLY:-}" ] || : "${GGUF:?set GGUF}"
BIN=${G1C_BIN:-${CARGO_TARGET_DIR:-$ROOT/target}/release/examples/g1c_prefix_check}

# name:wanted exit status:harness flags:verdict lines (`;`-separated regexes, each must match the arm's stdout)
ARMS=(
  "default:0::^G1c criterion .*: MET"
  "control:0:--control:^control: corruption SEEN \(criterion not met\)"
  "swap:0:--swap:^swap: MET in both arms"
  "swap-control:0:--swap-control:^swap control: both arms show the corruption"
  "swap-control-exchange:0:--swap-control-exchange:^swap control: both arms show the corruption"
  "pin:0:--pin:^pin: MET"
  "pin-control:0:--pin-control:^pin control: every arm shows the corruption"
  "exchange-no-poison-MUST-FAIL:1:--swap-control-exchange --no-preswap-poison:^swap append: control: corruption NOT SEEN;^swap rollback: control: corruption NOT SEEN"
)
mkdir -p "$OUT"

if [ -z "${G1C_REPORT_ONLY:-}" ] && [ -z "${G1C_BIN:-}" ]; then
  ${G1C_CARGO:-cargo +1.95.0} build --release --locked --manifest-path "$ROOT/Cargo.toml" --example g1c_prefix_check
fi

wait_engines() {
  while ps -Ao command= | grep -Eq '^([^ ]*/)?(phlegethon|ref_logits|g1c_prefix_check)( |$)'; do sleep 10; done
}

# the argmax agreement and worst KL of every comparison the arm printed, as `64/64 0.000e0; ...`
metrics() {
  awk '/: argmax [0-9]+\/[0-9]+$/ { a = $NF } /: KL worst / { printf "%s%s %s", sep, a, $(NF-3); sep = "; " }' "$1"
}

fail=0; ran=0
printf '%-28s %4s %3s %6s  %s\n' arm want rc secs "argmax and worst KL of each comparison"
for e in "${ARMS[@]}"; do
  IFS=: read -r name want flags verdict <<< "$e"
  if [ -n "${G1C_ARMS:-}" ] && [[ " $G1C_ARMS " != *" $name "* ]]; then continue; fi
  rc=0
  if [ -z "${G1C_REPORT_ONLY:-}" ]; then
    wait_engines
    start=$SECONDS
    # shellcheck disable=SC2086
    "$BIN" -m "$GGUF" $flags > "$OUT/$name.out" 2> "$OUT/$name.err" || rc=$?
    echo $((SECONDS - start)) > "$OUT/$name.secs"
    echo "$rc" > "$OUT/$name.rc"
  else
    rc=$(cat "$OUT/$name.rc")
  fi
  secs=$(cat "$OUT/$name.secs" 2>/dev/null || echo -)
  ran=$((ran + 1))
  ok=1
  [ "$rc" = "$want" ] || ok=0
  IFS=';' read -ra checks <<< "$verdict"
  for c in "${checks[@]}"; do grep -Eq "$c" "$OUT/$name.out" || ok=0; done
  if grep -Eq '^harness invalid| shape WRONG|: the replay failed' "$OUT/$name.out"; then ok=0; fi
  printf '%-28s %4s %3s %6s  %s%s\n' "$name" "$want" "$rc" "$secs" "$(metrics "$OUT/$name.out")" "$([ $ok = 1 ] || echo '  <-- FAILED')"
  [ $ok = 1 ] || fail=1
done
[ "$ran" -gt 0 ] || { echo "no arm ran" >&2; fail=1; }
if [ $fail != 0 ]; then echo "G1C FAIL"
elif [ "$ran" = "${#ARMS[@]}" ]; then echo "G1C PASS"
else echo "G1C PASS ($ran of ${#ARMS[@]} arms)"; fi
exit $fail
