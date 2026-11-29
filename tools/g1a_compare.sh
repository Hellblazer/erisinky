#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# G1a harness: reference render of T (transformers) vs the Rust renderer, compared as token ids.
#
#   G1A_PYTHON=/path/to/venv/bin/python tools/g1a_compare.sh -m MODEL.gguf --out DIR [FIXTURE...]
#
# -m      the manifested GGUF (RDR-016); read for its header only, never loaded as an engine.
# --out   scratch directory (created): reference texts go to DIR/ref, the non-vacuity copy to DIR/nonvacuity.
# FIXTURE names (no .json) restrict the full run; default is every tests/fixtures/g1a/*.json.
# G1A_PYTHON   python of the throwaway venv with transformers + jinja2 (tests/fixtures/g1a/README.md).
# G1A_CARGO    cargo command, default `cargo +1.95.0`.
#
# Tokenization (RDR-017: message bodies are plain text). The Rust side tokenizes its render by segment:
# template text with control tokens parsed, message text without (render::tokenize_segments). Transformers
# renders one string, so the reference ids come from the reference text cut at the Rust segment boundaries,
# which examples/g1a_tokens.rs allows only when the two texts are byte-equal; see its header for the two
# further conditions a fixture must meet to PASS. The fixtures syn-29 and syn-30 carry control literals in
# message text, and the script requires the compare to report them ("hostile") on a full run.
#
# Step 1, before anything else counts: the non-vacuity case. One fixture is compared against its own
# reference text (must PASS), then against a copy with one character changed (must FAIL). If either
# is wrong the script exits 3 and the full run is not trusted. Then the full run: exit 1 on any FAIL.
set -euo pipefail

NV_FIXTURE=syn-19-no-tools-empty-array
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
fixtures=$root/tests/fixtures/g1a
model= out=
only=()
while [ $# -gt 0 ]; do
  case $1 in
    -m) model=${2:?-m needs a path}; shift 2 ;;
    --out) out=${2:?--out needs a directory}; shift 2 ;;
    -*) echo "unknown option $1" >&2; exit 2 ;;
    *) only+=("$1"); shift ;;
  esac
done
[ -n "$model" ] && [ -n "$out" ] || { echo "usage: g1a_compare.sh -m MODEL.gguf --out DIR [FIXTURE...]" >&2; exit 2; }
[ -f "$model" ] || { echo "no such GGUF: $model" >&2; exit 2; }
: "${G1A_PYTHON:?set G1A_PYTHON to the venv python (see tests/fixtures/g1a/README.md)}"
# shellcheck disable=SC2206  # intentional word splitting: `cargo +1.95.0`
cargo=(${G1A_CARGO:-cargo +1.95.0})

mkdir -p "$out/ref" "$out/nonvacuity"
cd "$root"
"${cargo[@]}" build --release --locked --example g1a_tokens >&2
tokens() { "${cargo[@]}" run --release --locked --quiet --example g1a_tokens -- -m "$model" --fixtures "$fixtures" "$@"; }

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
rm -f "$out"/ref/*.txt
render_status=0
"$G1A_PYTHON" -I tools/g1a_reference_render.py -m "$model" --fixtures "$fixtures" --out "$out/ref" ${only[@]+"${only[@]}"} || render_status=$?
status=0
tokens --ref "$out/ref" ${only[@]+"${only[@]}"} | tee "$out/tokens.txt" || status=${PIPESTATUS[0]}
[ "$render_status" -eq 0 ] || status=1
# non-vacuity of the hostile cases: a full run must have seen the fixtures with control literals in message text
if [ ${#only[@]} -eq 0 ] && ! grep -Eq '^SUMMARY .* hostile=[1-9]' "$out/tokens.txt"; then
  echo "no fixture with a control literal in message text was compared (hostile=0)" >&2; status=1
fi
exit "$status"
