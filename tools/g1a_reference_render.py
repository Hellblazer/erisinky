#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Hal Hildebrand

"""G1a reference render: T (the GGUF's chat template) through transformers' Jinja support.

Reads `tokenizer.chat_template` from the GGUF header with plain struct parsing (stops after
the kv section, never touches tensor data), renders every `<fixtures>/*.json` with
`transformers.utils.chat_template_utils.render_jinja_template` (which registers the
`{% generation %}` tag T uses), and writes `<out>/<fixture>.txt`. No tokenizer is loaded:
token ids come only from the Rust `Tokenizer`, in `examples/g1a_tokens.rs`.

Run with `python -I` from the throwaway venv (tests/fixtures/g1a/README.md, "Reference render").

    python -I tools/g1a_reference_render.py -m MODEL.gguf --fixtures tests/fixtures/g1a --out DIR

Exit 1 if any fixture fails to render (T raising counts); the failures are listed on stderr
and the other fixtures are still written.

Inputs to T, per fixture (all of it documented in tests/fixtures/g1a/README.md):
  * `messages`: keys whose value is JSON null are dropped, as transformers' own
    `apply_chat_template` does, and as the Rust request parser does (null == absent).
  * `tool_calls[].function.arguments` is a JSON string in an OpenAI body. T refuses a
    string, so each non-empty one is json.loads()ed into a dict first. The Rust request
    path does the same parse (src/openai/request.rs).
  * `tools`: passed unchanged (T reads `tool.function` or the bare form itself).
  * `reasoning_effort`: passed as a template variable only when the fixture has a non-null one, else
    `reasoning.effort` when that is a non-null string (the request parser's alias).
  * an assistant message's `reasoning` is `reasoning_content` when it has no non-null
    `reasoning_content` (the request parser's alias; T reads only `reasoning_content`).
  * `add_generation_prompt=False`: T has no generation prompt.

A fixture whose name contains `refused` is one T must refuse (`raise_exception`): its reference is the
message, written to `<fixture>.err` (no `.txt`), and the Rust side must refuse with the same message. A
`refused` fixture that renders, or any other fixture that raises, is a failure.
"""
import argparse
import hashlib
import json
import os
import struct
import sys

# ---- GGUF header: kv section only -------------------------------------------------------

_SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def _rd(f, fmt):
    return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]


def _rstr(f):
    return f.read(_rd(f, "Q")).decode("utf-8")


def _skip_or_read(f, t):
    """Read a value of GGUF type t; arrays are skipped (None)."""
    if t in _SCALAR:
        return _rd(f, _SCALAR[t])
    if t == 8:
        return _rstr(f)
    if t == 9:
        et = _rd(f, "I")
        n = _rd(f, "Q")
        if et in _SCALAR:
            f.seek(struct.calcsize("<" + _SCALAR[et]) * n, 1)
            return None
        if et == 8:
            for _ in range(n):
                f.seek(_rd(f, "Q"), 1)
            return None
        raise ValueError(f"array of GGUF type {et} is not supported")
    raise ValueError(f"GGUF value type {t}")


def read_chat_template(path):
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise SystemExit(f"{path}: not a GGUF file")
        _rd(f, "I")  # version
        _rd(f, "Q")  # tensor count
        nkv = _rd(f, "Q")
        for _ in range(nkv):
            key = _rstr(f)
            t = _rd(f, "I")
            val = _skip_or_read(f, t)
            if key == "tokenizer.chat_template":
                return val
    raise SystemExit(f"{path}: no tokenizer.chat_template")


# ---- rendering --------------------------------------------------------------------------


def drop_nulls(msg):
    return {k: v for k, v in msg.items() if v is not None}


def prepare_messages(messages):
    out = []
    for m in messages:
        m = drop_nulls(m)
        if "reasoning" in m:
            alias = m.pop("reasoning")
            if "reasoning_content" not in m:
                m["reasoning_content"] = alias
        calls = m.get("tool_calls")
        if calls:
            fixed = []
            for tc in calls:
                tc = json.loads(json.dumps(tc))  # private copy
                fn = tc.get("function")
                if isinstance(fn, dict) and isinstance(fn.get("arguments"), str) and fn["arguments"].strip():
                    fn["arguments"] = json.loads(fn["arguments"])
                fixed.append(tc)
            m["tool_calls"] = fixed
        out.append(m)
    return out


def render(template, body):
    from transformers.utils.chat_template_utils import render_jinja_template

    kwargs = {}
    effort = body.get("reasoning_effort")
    if effort is None and isinstance(body.get("reasoning"), dict):
        effort = body["reasoning"].get("effort")
    if effort is not None:
        kwargs["reasoning_effort"] = effort
    tools = body.get("tools")
    rendered, _generation_indices = render_jinja_template(
        conversations=[prepare_messages(body["messages"])],
        tools=tools if tools else None,
        chat_template=template,
        add_generation_prompt=False,
        **kwargs,
    )
    return rendered[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("-m", "--model", required=True, help="the manifested GGUF (read for its header only)")
    ap.add_argument("--fixtures", required=True, help="directory of G1a fixture JSON files")
    ap.add_argument("--out", required=True, help="directory for <fixture>.txt")
    ap.add_argument("fixture", nargs="*", help="fixture names (no .json); default all")
    a = ap.parse_args()

    template = read_chat_template(a.model)
    print(f"T: {len(template)} chars, sha256 {hashlib.sha256(template.encode()).hexdigest()}", file=sys.stderr)
    import jinja2
    import transformers

    print(f"transformers {transformers.__version__}, jinja2 {jinja2.__version__}", file=sys.stderr)

    names = sorted(n[:-5] for n in os.listdir(a.fixtures) if n.endswith(".json"))
    if a.fixture:
        missing = [n for n in a.fixture if n not in names]
        if missing:
            raise SystemExit(f"no such fixture: {missing}")
        names = sorted(a.fixture)
    if not names:
        raise SystemExit(f"{a.fixtures}: no fixtures")
    os.makedirs(a.out, exist_ok=True)

    failed = []
    refused = 0
    for n in names:
        with open(os.path.join(a.fixtures, n + ".json"), encoding="utf-8") as f:
            body = json.load(f)
        want_refusal = "refused" in n
        try:
            text = render(template, body)
        except Exception as e:  # T raising is a reportable result, not a crash
            if want_refusal:
                with open(os.path.join(a.out, n + ".err"), "w", encoding="utf-8", newline="") as f:
                    f.write(str(e))
                refused += 1
            else:
                failed.append((n, f"{type(e).__name__}: {e}"))
            continue
        if want_refusal:
            failed.append((n, "named `refused` but T rendered it"))
            continue
        with open(os.path.join(a.out, n + ".txt"), "w", encoding="utf-8", newline="") as f:
            f.write(text)
    print(f"rendered {len(names) - len(failed) - refused} of {len(names)} fixtures into {a.out}, {refused} refused by T", file=sys.stderr)
    for n, why in failed:
        print(f"{n}: reference render failed: {why}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
