#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Hal Hildebrand

# G1a harness: reference render of T (transformers) vs the Rust renderer, compared as token ids.
#
#   G1A_PYTHON=/path/to/venv/bin/python tools/g1a_compare.sh -m MODEL.gguf --out DIR [--mode MODE] [FIXTURE...]
#
# -m      the manifested GGUF (RDR-016); read for its header only, never loaded as an engine.
# --out   scratch directory (created): reference texts go to DIR/ref, the non-vacuity copy to DIR/nonvacuity.
# --mode  request (default): every tests/fixtures/g1a/*.json through the request path the server uses.
#         direct: every tests/fixtures/g1a-direct/*.json through the reference mapper straight to the renderer
#         (the constructs the request layer refuses: image and audio parts, numeric effort, ...).
#         both: the two in turn, under DIR/request and DIR/direct; exit 1 if either fails.
# FIXTURE names (no .json) restrict the full run (one mode only); default is every fixture of the mode.
# G1A_PYTHON   python of the throwaway venv with transformers + jinja2 (tests/fixtures/g1a/README.md).
# G1A_CARGO    cargo command, default `cargo +1.95.0`.
#
# Tokenization (RDR-017: message bodies are plain text). The Rust side tokenizes its render by segment:
# template text with control tokens parsed, message text without (render::tokenize_segments). Transformers
# renders one string, so the reference ids come from the reference text cut at the Rust segment boundaries,
# which examples/g1a_tokens.rs allows only when the two texts are byte-equal; see its header for the two
# further conditions a fixture must meet to PASS. The fixtures syn-29 and syn-30 carry control literals in
# message text, and the script requires the compare to report them ("hostile") on a full request-mode run.
# A fixture named `refused` is one T raises on: the reference is T's message and the Rust side must refuse with
# the same one; a full run must have compared at least one such refusal.
#
# Step 1, before anything else counts: the non-vacuity case. One fixture is compared against its own
# reference text (must PASS), then against a copy with one character changed (must FAIL). If either
# is wrong the script exits 3 and the full run is not trusted. Then the full run: exit 1 on any FAIL.
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
model= out= mode=request
only=()
while [ $# -gt 0 ]; do
  case $1 in
    -m) model=${2:?-m needs a path}; shift 2 ;;
    --out) out=${2:?--out needs a directory}; shift 2 ;;
    --mode) mode=${2:?--mode needs request, direct or both}; shift 2 ;;
    -*) echo "unknown option $1" >&2; exit 2 ;;
    *) only+=("$1"); shift ;;
  esac
done
[ -n "$model" ] && [ -n "$out" ] || { echo "usage: g1a_compare.sh -m MODEL.gguf --out DIR [--mode request|direct|both] [FIXTURE...]" >&2; exit 2; }
[ -f "$model" ] || { echo "no such GGUF: $model" >&2; exit 2; }
: "${G1A_PYTHON:?set G1A_PYTHON to the venv python (see tests/fixtures/g1a/README.md)}"
# shellcheck disable=SC2206  # intentional word splitting: `cargo +1.95.0`
cargo=(${G1A_CARGO:-cargo +1.95.0})

case $mode in
  request) fixtures=$root/tests/fixtures/g1a NV_FIXTURE=syn-19-no-tools-empty-array ;;
  direct) fixtures=$root/tests/fixtures/g1a-direct NV_FIXTURE=dir-01-image-parts-user ;;
  both)
    [ ${#only[@]} -eq 0 ] || { echo "--mode both takes no fixture names" >&2; exit 2; }
    rc=0
    for m in request direct; do
      echo "== mode $m =="
      "${BASH_SOURCE[0]}" -m "$model" --out "$out/$m" --mode "$m" || rc=1
    done
    exit "$rc" ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac

mkdir -p "$out/ref" "$out/nonvacuity"
cd "$root"
"${cargo[@]}" build --release --locked --example g1a_tokens >&2
tokens() { "${cargo[@]}" run --release --locked --quiet --example g1a_tokens -- -m "$model" --fixtures "$fixtures" --mode "$mode" "$@"; }

# ---- non-vacuity (written first) ------------------------------------------------------------
"$G1A_PYTHON" -I tools/g1a_reference_render.py -m "$model" --fixtures "$fixtures" --out "$out/ref" "$NV_FIXTURE"
"$G1A_PYTHON" -I - "$out/ref/$NV_FIXTURE.txt" "$out/nonvacuity/$NV_FIXTURE.txt" <<'PY'
import sys
src, dst = sys.argv[1:3]
t = open(src, encoding="utf-8", newline="").read()
tag = "<|content_text|>"
i = t.rindex(tag) + len(tag)  # first character of the last text body
c = t[i]
m = "Z" if c != "Z" else "Y"
assert m != c
open(dst, "w", encoding="utf-8", newline="").write(t[:i] + m + t[i + 1:])
PY
if cmp -s "$out/ref/$NV_FIXTURE.txt" "$out/nonvacuity/$NV_FIXTURE.txt"; then
  echo "non-vacuity check failed: the mutated reference equals the original" >&2; exit 3
fi
tokens --ref "$out/ref" "$NV_FIXTURE" | grep -q "^$NV_FIXTURE PASS$" ||
  { echo "non-vacuity check failed: $NV_FIXTURE does not PASS against its own reference" >&2; exit 3; }
nv=$(tokens --ref "$out/nonvacuity" "$NV_FIXTURE" || true)
if ! grep -q "^$NV_FIXTURE FAIL first_diff=" <<<"$nv"; then
  echo "non-vacuity check failed: a reference with one changed character did not report FAIL:" >&2
  echo "$nv" >&2
  exit 3
fi
echo "non-vacuity: $(grep "^$NV_FIXTURE FAIL" <<<"$nv") (expected FAIL)"

# ---- full run -------------------------------------------------------------------------------
rm -f "$out"/ref/*.txt "$out"/ref/*.err
render_status=0
"$G1A_PYTHON" -I tools/g1a_reference_render.py -m "$model" --fixtures "$fixtures" --out "$out/ref" ${only[@]+"${only[@]}"} || render_status=$?
status=0
tokens --ref "$out/ref" ${only[@]+"${only[@]}"} | tee "$out/tokens.txt" || status=${PIPESTATUS[0]}
[ "$render_status" -eq 0 ] || status=1
# non-vacuity of the special cases: a full run must have compared control literals in message text (request
# mode) and at least one refusal by T
if [ ${#only[@]} -eq 0 ]; then
  if [ "$mode" = request ] && ! grep -Eq '^SUMMARY .* hostile=[1-9]' "$out/tokens.txt"; then
    echo "no fixture with a control literal in message text was compared (hostile=0)" >&2; status=1
  fi
  if ! grep -Eq '^SUMMARY .* refused=[1-9]' "$out/tokens.txt"; then
    echo "no refusal by T was compared (refused=0)" >&2; status=1
  fi
fi
exit "$status"
