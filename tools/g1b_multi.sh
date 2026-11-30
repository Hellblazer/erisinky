#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Multi-prompt G1b: the fp16 tensor prefill (pair or quad layout, the default) against the fallback prefill
# (INK_NO_HGEMM=1), both measured against llama.cpp reference logits, over a fixed prompt set (bead
# qwen-coprocessor-stack-rdm2).
#
#   tools/g1b_multi.sh OUTDIR
#
# Environment:
#   GGUF       the model (required; pass the manifested file)
#   REF_LOGITS tools/ref_logits.cpp built against llama.cpp b12649 (required unless every dump exists in OUTDIR)
#   INKLING    the inkling binary (default target/release/inkling)
#
# Building ref_logits (llama.cpp b12649, provenance-admitted): extract the headers of llama.cpp@b12649-xcframework
# (llama-b12649-xcframework.zip, Headers under build-apple/llama.xcframework/macos-arm64_x86_64/llama.framework/
# Versions/A/) and the dylibs of llama.cpp@b12649-macos-arm64 (llama-b12649-bin-macos-arm64.tar.gz), check both with
# `provenance.py verify --id <id> --root <dir> --manifest <a copy of models/MANIFEST.json>` (verify records
# verified_at in the manifest it reads), then
#   clang++ -std=c++17 -O2 -I<Headers> tools/ref_logits.cpp -L<dyl>/llama-b12649 -lllama -lggml -lggml-base \
#       -Wl,-rpath,<dyl>/llama-b12649 -o ref_logits
#
# Protocol per prompt (as the original G1b): `ref_logits GGUF "$(cat PROMPT)" 24 OUTDIR/NAME 1` (batch prefill, 24
# greedy tokens; `$(cat)` drops trailing newlines, as the original dump did), then `inkling check --ref OUTDIR/NAME
# -c 4096` with INK_PF = (reference tokens - 24), once with the default path and once with INK_NO_HGEMM=1: 25
# counted positions (the last prefill token and 24 decodes). An existing OUTDIR/NAME.logits is reused.
#
# Rule (fixed before any run, Sam 2026-11-30): PASS iff on every prompt the default path's argmax agreement is at
# least the fallback's, and the default path's summed KL over all prompts is at most the fallback's.
# Engines run one at a time: before each, no inkling or ref_logits process may be running.
set -euo pipefail
OUT=${1:?usage: tools/g1b_multi.sh OUTDIR}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
GGUF=${GGUF:?set GGUF}
INKLING=${INKLING:-$ROOT/target/release/inkling}
PROMPTS=(
  "g1b-long:ref/long_prompt.txt"
  "readme:ref/g1b/readme.txt"
  "agentic:ref/g1b/agentic.txt"
  "source:ref/g1b/source.txt"
  "prose:ref/g1b/prose.txt"
)
mkdir -p "$OUT"

wait_engines() {
  while ps -Ao command= | grep -Eq '^([^ ]*/)?(inkling|ref_logits)( |$)'; do sleep 10; done
}

# summary of one check output: argmax-ok count, worst KL, summed KL over the counted positions
summ() { awk '/^pos/{n++; if ($0 ~ / OK /) ok++; s+=$NF; if ($NF>w) w=$NF} END{printf "%d/%d %.6f %.6f", ok, n, w, s}' "$1"; }

fail=0; tp=0; tf=0
printf '%-9s %6s | %-8s %-9s %-9s | %-8s %-9s %-9s\n' prompt pf pair_arg pair_worst pair_sum fb_arg fb_worst fb_sum
for e in "${PROMPTS[@]}"; do
  name=${e%%:*}; file=$ROOT/${e#*:}
  if [ ! -s "$OUT/$name.logits" ]; then
    wait_engines
    "${REF_LOGITS:?set REF_LOGITS}" "$GGUF" "$(cat "$file")" 24 "$OUT/$name" 1 > "$OUT/$name.dump.log" 2>&1
  fi
  pf=$(( $(wc -l < "$OUT/$name.tokens") - 24 ))
  for mode in pair fb; do
    wait_engines
    if [ $mode = fb ]; then extra=(INK_NO_HGEMM=1); else extra=(); fi
    env ${extra[@]+"${extra[@]}"} INK_PF=$pf "$INKLING" check --ref "$OUT/$name" -m "$GGUF" -c 4096 > "$OUT/$name.$mode.out" 2> "$OUT/$name.$mode.err"
  done
  read -r pa pw ps <<< "$(summ "$OUT/$name.pair.out")"
  read -r fa fw fs <<< "$(summ "$OUT/$name.fb.out")"
  printf '%-9s %6d | %-8s %-9s %-9s | %-8s %-9s %-9s\n' "$name" "$pf" "$pa" "$pw" "$ps" "$fa" "$fw" "$fs"
  [ "${pa%/*}" -ge "${fa%/*}" ] || fail=1
  tp=$(awk -v a="$tp" -v b="$ps" 'BEGIN{printf "%.6f", a+b}'); tf=$(awk -v a="$tf" -v b="$fs" 'BEGIN{printf "%.6f", a+b}')
done
echo "summed KL over all prompts: default $tp fallback $tf"
awk -v a="$tp" -v b="$tf" 'BEGIN{exit !(a <= b)}' || fail=1
if [ $fail = 0 ]; then echo "G1B-MULTI PASS"; else echo "G1B-MULTI FAIL"; fi
exit $fail
