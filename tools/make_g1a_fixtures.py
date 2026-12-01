#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Hal Hildebrand

"""Generate the G1a template-parity fixtures (RDR-017, bead gj36.2.5).

Reads the P0 request captures under tests/fixtures/qwen-code-0.15.6/ and writes
tests/fixtures/g1a/*.json plus tests/fixtures/g1a/README.md.

  p0-*.json   one per captured request body (messages, tools, reasoning fields
              only; nothing else is changed).
  syn-*.json  synthetic: a prefix of a real conversation with a minimal edit.
              Synthetic fixtures carry only the three tools the conversation
              uses (read_file, edit, run_shell_command), in capture order.

Every fixture holds `messages`, `tools` (absent or empty in the no-tools
fixtures) and an optional `reasoning_effort`. No expected token ids.
Standard library only; output is deterministic. Exits non-zero if a category
has fewer than two fixtures, a file is not valid JSON, or a forbidden string
appears.

Usage: python3 tools/make_g1a_fixtures.py [--check]

--check regenerates into a scratch directory, starting from the hand-written files (HAND_FILES) only, and exits
non-zero if any file under tests/fixtures/g1a or tests/fixtures/g1a-direct (README.md included) differs from what is
committed, or is missing or extra. It changes nothing in the tree.
"""
import copy
import json
import re
import shutil
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "tests/fixtures/qwen-code-0.15.6"
OUT = ROOT / "tests/fixtures/g1a"
OUT_DIRECT = ROOT / "tests/fixtures/g1a-direct"

RUNS = {
    "run1": SRC / "run-1.jsonl",
    "run2": SRC / "run-2.jsonl",
    "run3": SRC / "run-3.jsonl",
    "think": SRC / "thinking/run-1.jsonl",
}
CORE_TOOLS = ("read_file", "edit", "run_shell_command")
FORBIDDEN = ["SanHell", "hal.hildebrand", "hellblazer@", "sk-", "Bearer", "qwentescence"]
# The README is prose about this repo, so it also names no path on a machine; the fixtures quote captured sessions, which do.
README_FORBIDDEN = FORBIDDEN + ["/Volumes/", "/Users/", "/home/"]
# Files in tests/fixtures/g1a that the generator does not write: the README's hand-written tail is read back, and T is the
# template extracted from the GGUF. --check starts from these two and treats any other file there as extra.
HAND_FILES = ["README.md", "chat-template-T.jinja"]
EFFORTS = ["none", "low", "medium", "high", "xhigh"]

CATEGORIES = [
    ("reasoning", "reasoning_content on an assistant turn"),
    ("calls2", "two tool calls in one assistant turn"),
    ("calls3", "three tool calls in one assistant turn"),
    ("tool_error", "a tool result that is an error message"),
    ("cjk_args", "CJK characters in tool-call arguments"),
    ("emoji_args", "astral-plane emoji (surrogate pairs) in tool-call arguments"),
    ("cjk_content", "CJK characters in message content"),
    ("emoji_content", "astral-plane emoji in message content"),
    ("repeated_id", "a tool_call_id that appears on more than one call (residual ht6q S5)"),
    ("effort_none", "reasoning_effort = none"),
    ("effort_low", "reasoning_effort = low"),
    ("effort_medium", "reasoning_effort = medium"),
    ("effort_high", "reasoning_effort = high"),
    ("effort_xhigh", "reasoning_effort = xhigh"),
    ("effort_default", "reasoning_effort absent"),
    ("array_content", "a message whose content is an array of parts"),
    ("array_system", "system message content in array form"),
    ("array_assistant", "assistant message content in array form"),
    ("no_tools", "tools absent or empty"),
    ("control_literals", "a control-token literal such as <|end_message|> inside message text, tool arguments or a tool declaration"),
    ("string_user", "a user message whose content is a plain string"),
    ("empty_text_turn", "an assistant, tool or user message with empty or null content (T:75 branches)"),
    ("empty_text_part", "a text part with empty text, or an empty parts array"),
    ("empty_args", "a tool call whose arguments are {}"),
    ("nested_args", "arguments with nested objects or arrays, booleans, null, empty containers"),
    ("args_key_order", "top-level argument keys whose code point order differs from insertion order (case, digits, non-ASCII)"),
    ("bare_tool", "a tool declared in the bare form (name, description, parameters at the top level)"),
    ("tool_defaults", "a tool with no or empty type, description or parameters"),
    ("effort_at_end", "only system messages, so the effort message is last"),
    ("system_after_nonsystem", "a system message after a non-system one"),
    ("effort_minimal", "reasoning_effort = minimal"),
    ("effort_max", "reasoning_effort = max"),
    ("effort_null", "reasoning_effort present and null"),
    ("effort_nested", "reasoning.effort"),
    ("effort_trimmed", "a reasoning_effort name with whitespace around it"),
    ("name_assistant", "a name on an assistant message"),
    ("name_tool", "a name on a tool message"),
    ("name_ignored", "a name on a user or system message (T ignores it)"),
    ("repeated_id_same_name", "one tool_call_id on two calls with the same tool name"),
    ("tool_id_unmatched", "a tool result whose id matches no call, or is empty"),
    ("tool_id_missing", "a tool message with no or null tool_call_id"),
    ("reasoning_alias", "the `reasoning` field used for an assistant turn's reasoning"),
    ("number_args", "float, exponent, large-int or negative-zero lexemes in tool-call arguments"),
    ("number_schema", "float, exponent, large-int or overflowing lexemes in a tool schema"),
    ("refused", "T refuses the conversation (raise_exception); the reference is its message"),
]
# Categories every set must carry at least twice, also among synthetics alone.
REQUIRED = [c for c, _ in CATEGORIES]

CTRL_RE = re.compile(r"<\|[a-z_0-9]+\|>")
CJK_RE = re.compile("[぀-ヿ㐀-鿿豈-﫿가-힯]")


# ---------------------------------------------------------------- loading


def load_bodies(path):
    return [json.loads(line)["body"] for line in path.read_text().splitlines() if line.strip()]


def reduce_body(body):
    out = {"messages": body["messages"]}
    if "tools" in body:
        out["tools"] = body["tools"]
    for k in ("reasoning_effort", "reasoning"):
        if k in body:
            out[k] = body[k]
    return out


# ------------------------------------------------------- conversation edit


class Conv:
    """head (system, user, assistant ack, user task) + tool turns."""

    def __init__(self, body, turns=None):
        msgs = copy.deepcopy(body["messages"])
        assert [m["role"] for m in msgs[:4]] == ["system", "user", "assistant", "user"]
        self.tools_full = copy.deepcopy(body["tools"])
        self.head = msgs[:4]
        self.turns = []  # list of [assistant, [tool, ...]]
        i = 4
        while i < len(msgs):
            a = msgs[i]
            assert a["role"] == "assistant" and a.get("tool_calls"), (i, a["role"])
            i += 1
            ts = []
            while i < len(msgs) and msgs[i]["role"] == "tool":
                ts.append(msgs[i])
                i += 1
            assert len(ts) == len(a["tool_calls"])
            self.turns.append([a, ts])
        if turns is not None:
            self.turns = self.turns[:turns]

    def take(self, n):
        self.turns = self.turns[:n]
        return self

    def find_call(self, name):
        for ti, (a, ts) in enumerate(self.turns):
            for ci, tc in enumerate(a["tool_calls"]):
                if tc["function"]["name"] == name:
                    return ti, ci
        raise LookupError(name)

    def args(self, ti, ci):
        return json.loads(self.turns[ti][0]["tool_calls"][ci]["function"]["arguments"])

    def set_args(self, ti, ci, args, ascii_only=False):
        self.turns[ti][0]["tool_calls"][ci]["function"]["arguments"] = json.dumps(
            args, separators=(",", ":"), ensure_ascii=ascii_only
        )

    def merge(self, i, n):
        """Merge turns i..i+n-1 (each one call) into one turn with n calls."""
        if i is None:  # first run of n consecutive one-call turns
            i = next(k for k in range(len(self.turns) - n + 1)
                     if all(len(a["tool_calls"]) == 1 for a, _ in self.turns[k : k + n]))
        group = self.turns[i : i + n]
        assert len(group) == n and all(len(a["tool_calls"]) == 1 for a, _ in group)
        a = copy.deepcopy(group[0][0])
        for other, _ in group[1:]:
            a["tool_calls"].extend(other["tool_calls"])
        if "reasoning_content" not in a:
            for other, _ in group[1:]:
                if "reasoning_content" in other:
                    a["reasoning_content"] = other["reasoning_content"]
                    break
        ts = [t for _, tt in group for t in tt]
        self.turns[i : i + n] = [[a, ts]]

    def messages(self):
        out = list(self.head)
        for a, ts in self.turns:
            out.append(a)
            out.extend(ts)
        return copy.deepcopy(out)

    def tools(self):
        return [t for t in self.tools_full if t["function"]["name"] in CORE_TOOLS]

    def body(self, **extra):
        d = {"messages": self.messages(), "tools": self.tools()}
        d.update(extra)
        return d


def text_part(msg):
    c = msg["content"]
    if isinstance(c, list):
        return c[0]
    return None


def append_user_text(conv, suffix):
    part = conv.head[3]["content"]
    if isinstance(part, list):
        part[-1]["text"] += suffix
    else:
        conv.head[3]["content"] += suffix


def set_result_text(tool_msg, text, as_string=False):
    if as_string:
        tool_msg["content"] = text
    else:
        tool_msg["content"][0]["text"] = text


def result_text(tool_msg):
    c = tool_msg["content"]
    return c if isinstance(c, str) else c[0]["text"]


# ---------------------------------------------------------- synthetic set


def build_synthetics(last):
    """Return [(name, fixture dict, ascii_file, source, edit)]."""
    syn = []

    def add(slug, d, source, edit, ascii_file=False):
        syn.append((f"syn-{len(syn) + 1:02d}-{slug}", d, ascii_file, source, edit))

    # tool errors ----------------------------------------------------------
    c = Conv(last["run2"])
    ti, ci = c.find_call("edit")
    c.take(ti + 1)
    p = c.args(ti, ci)["file_path"]
    set_result_text(
        c.turns[ti][1][ci],
        f"Error: Failed to edit, 0 occurrences found for old_string in {p}. No edits made. "
        "The exact text in old_string was not found. Ensure you're not escaping content "
        "incorrectly and check whitespace, indentation, and context. Use read_file tool to verify.",
    )
    add("tool-error-edit", c.body(), "run-2, first edit turn",
        "tool result of the edit call replaced by an 'Error: Failed to edit' message")

    c = Conv(last["run3"])
    ti, ci = c.find_call("read_file")
    c.take(ti + 1)
    a = c.args(ti, ci)
    a["file_path"] = a["file_path"].rsplit("/", 1)[0] + "/helpers.py"
    c.set_args(ti, ci, a)
    set_result_text(c.turns[ti][1][ci], f"Error: File not found: {a['file_path']}", as_string=True)
    add("tool-error-read-missing", c.body(), "run-3, first read_file turn",
        "read_file path changed to a missing file; its result is the string 'Error: File not found: ...' (string-form tool content)")

    # non-ASCII arguments ---------------------------------------------------
    c = Conv(last["run1"])
    ti, ci = c.find_call("edit")
    c.take(ti + 1)
    a = c.args(ti, ci)
    a["new_string"] += "  # 平均值（算术平均）"
    c.set_args(ti, ci, a)
    append_user_text(c, "\n请用中文简短回答。")
    add("cjk-args-literal", c.body(), "run-1, first edit turn",
        "CJK comment appended to the edit new_string (UTF-8 literal in the arguments string); CJK sentence appended to the user task")

    c = Conv(last["run2"])
    ti, ci = c.find_call("run_shell_command")
    c.take(ti + 1)
    a = c.args(ti, ci)
    old = a["command"]
    a["command"] = "echo '测试通过' && " + old
    a["description"] = "运行测试"
    c.set_args(ti, ci, a, ascii_only=True)
    tm = c.turns[ti][1][ci]
    t = result_text(tm).replace(old, a["command"], 1).replace("Output: ", "Output: 测试通过\n", 1)
    set_result_text(tm, t)
    add("cjk-args-escaped", c.body(), "run-2, first shell turn",
        "command prefixed with echo of a CJK string and description set to CJK; the arguments string uses \\uXXXX escapes; tool result updated to match")

    c = Conv(last["run3"])
    ti, ci = c.find_call("run_shell_command")
    c.take(ti + 1)
    a = c.args(ti, ci)
    a["description"] = "Run tests \U0001F9EA"
    c.set_args(ti, ci, a)
    append_user_text(c, " \U0001F600")
    add("emoji-args-literal", c.body(), "run-3, first shell turn",
        "description gets an emoji outside the BMP (U+1F9EA) as UTF-8 literal; U+1F600 appended to the user task")

    c = Conv(last["think"])
    ti, ci = c.find_call("edit")
    c.take(ti + 1)
    a = c.args(ti, ci)
    a["new_string"] += "  # fixed \U0001F680 \U0001F600"
    c.set_args(ti, ci, a, ascii_only=True)
    c.head[2]["content"] = "Got it. Thanks for the context! \U0001F600"
    add("emoji-args-escaped", c.body(), "thinking run, up to the first edit turn",
        "comment with U+1F680 U+1F600 appended to the first edit new_string; arguments string AND the file use \\ud83d\\ude80 style surrogate-pair escapes; U+1F600 added to the assistant ack",
        ascii_file=True)

    # repeated tool_call_id (residual ht6q S5) ------------------------------
    c = Conv(last["run1"]).take(1)
    a0 = c.turns[0][0]
    assert len(a0["tool_calls"]) == 3
    dup = a0["tool_calls"][0]["id"]
    a0["tool_calls"][1]["id"] = dup
    c.turns[0][1][1]["tool_call_id"] = dup
    add("repeated-id-same-turn", c.body(), "run-1, first turn (three parallel calls)",
        "second call and its result take the id of the first: one id on two calls and two results in one turn")

    c = Conv(last["think"]).take(4)
    first = c.turns[0][0]["tool_calls"][0]["id"]
    c.turns[2][0]["tool_calls"][0]["id"] = first
    c.turns[2][1][0]["tool_call_id"] = first
    add("repeated-id-across-turns", c.body(), "thinking run, first 4 turns",
        "the third turn's call and result reuse the id of the first turn's call (different tool name and result)")

    # effort values: one on a plain conversation, one on a reasoning one ----
    for v in EFFORTS:
        c = Conv(last["run2"]).take(2)
        add(f"effort-{v}-plain", c.body(reasoning_effort=v), "run-2, first 2 turns",
            f"reasoning_effort = {v}")
        c = Conv(last["think"]).take(3)
        add(f"effort-{v}-reasoning", c.body(reasoning_effort=v), "thinking run, first 3 turns",
            f"reasoning_effort = {v}; assistant turns carry reasoning_content")

    # no tools --------------------------------------------------------------
    c = Conv(last["run3"]).take(0)
    msgs = c.messages() + [
        {"role": "assistant", "content": "I will start by looking at the module and its tests."},
        {"role": "user", "content": [{"type": "text", "text": "Go ahead, and keep the change small."}]},
    ]
    add("no-tools-empty-array", {"messages": msgs, "tools": []}, "run-3 head (4 messages)",
        "tools set to []; one assistant text turn and one user follow-up added")

    c = Conv(last["think"]).take(0)
    msgs = c.messages() + [
        {"role": "assistant", "content": "Understood. Which function should I look at first?",
         "reasoning_content": "The user has not named a starting point, so ask."},
    ]
    add("no-tools-key-absent", {"messages": msgs}, "thinking-run head (4 messages)",
        "tools key removed; an assistant text turn with reasoning_content added")

    # array content ---------------------------------------------------------
    c = Conv(last["run3"]).take(2)
    sysmsg = c.head[0]
    s = sysmsg["content"]
    half = s.index("\n\n") if "\n\n" in s else len(s) // 2
    sysmsg["content"] = [{"type": "text", "text": s[:half]}, {"type": "text", "text": s[half:]}]
    c.head[2]["content"] = [{"type": "text", "text": c.head[2]["content"]}]
    add("array-system-two-parts", c.body(), "run-3, first 2 turns",
        "system content split into two text parts; the assistant ack turned into a one-part array")

    c = Conv(last["run2"]).take(2)
    c.head[0]["content"] = [{"type": "text", "text": c.head[0]["content"]}]
    c.head[2]["content"] = [{"type": "text", "text": c.head[2]["content"]}]
    ut = c.head[3]["content"][-1]["text"]
    cut = len(ut) // 2
    c.head[3]["content"] = [{"type": "text", "text": ut[:cut]}, {"type": "text", "text": ut[cut:]}]
    add("array-system-assistant-user", c.body(), "run-2, first 2 turns",
        "system content as a one-part array, assistant ack as a one-part array, user task split into two parts")

    # reasoning on assistant turns -----------------------------------------
    c = Conv(last["run2"]).take(3)
    notes = [
        "Run the tests first to see which functions fail.",
        "The edit must match the file text exactly, so use the old_string from the read.",
        "Run the tests again to confirm this change before moving on.",
    ]
    for (a, _), n in zip(c.turns, notes):
        a["reasoning_content"] = n
    add("reasoning-every-turn", c.body(), "run-2, first 3 turns",
        "reasoning_content added to every assistant turn")

    c = Conv(last["run3"]).take(3)
    c.turns[0][0]["reasoning_content"] = (
        "Check `stats.py` first.\nThe tests say \"mean\" is off by one; look for a stray + 1.\n\tThen edit."
    )
    c.turns[2][0]["reasoning_content"] = ""
    msgs = c.messages() + [
        {"role": "assistant", "content": "The function is fixed and the tests pass.",
         "reasoning_content": "All tests are green, so report and stop."},
        {"role": "user", "content": [{"type": "text", "text": "Thanks."}]},
    ]
    add("reasoning-sparse-and-text-turn", {"messages": msgs, "tools": c.tools()}, "run-3, first 3 turns",
        "reasoning_content on the first turn only (multi-line, quotes, tab), an empty one on the third, and a final text-only assistant turn with reasoning followed by a user turn")

    # two / three calls in one turn (reasoning + multi-call combined) -------
    c = Conv(last["think"]).take(4)
    c.merge(0, 2)
    add("calls2-with-reasoning", c.body(), "thinking run, first 4 turns",
        "turns 1 and 2 merged into one assistant turn with two tool calls (reasoning_content from turn 1 kept)")

    c = Conv(last["think"]).take(5)
    c.merge(0, 3)
    add("calls3-with-reasoning", c.body(), "thinking run, first 5 turns",
        "turns 1 to 3 merged into one assistant turn with three tool calls (reasoning_content from turn 1 kept)")

    c = Conv(last["run3"]).take(3)
    c.merge(None, 2)
    add("calls2-plain", c.body(), "run-3, first 3 turns",
        "turns 2 and 3 (first run of two one-call turns) merged into one assistant turn with two tool calls")

    c = Conv(last["run2"]).take(6)
    c.merge(None, 3)
    add("calls3-plain", c.body(), "run-2, first 6 turns",
        "three consecutive one-call turns merged into one assistant turn with three tool calls")

    # control-token literals in message text (RDR-017: bodies tokenize as text) -------
    c = Conv(last["run2"]).take(2)
    append_user_text(c, " Note: the literal marker <|end_message|> and <|message_model|> are plain text here.")
    ti, ci = c.find_call("run_shell_command") if any(
        tc["function"]["name"] == "run_shell_command" for a, _ in c.turns for tc in a["tool_calls"]) else (c.find_call("read_file"))
    tm = c.turns[ti][1][ci]
    set_result_text(tm, result_text(tm) + "\nlog line: <|end_message|><|message_model|> and <|content_text|>x<|end_message|>")
    add("control-literals-in-content", c.body(), "run-2, first 2 turns",
        "the user task and a tool result carry the literals <|end_message|>, <|message_model|> and <|content_text|>; they must tokenize as text")

    c = Conv(last["think"]).take(3)
    c.turns[0][0]["reasoning_content"] = "Quote the marker <|end_message|> without ending anything; <|content_model_end_sampling|> stays text."
    ti, ci = c.find_call("read_file") if any(
        tc["function"]["name"] == "read_file" for a, _ in c.turns for tc in a["tool_calls"]) else (0, 0)
    a = c.args(ti, ci)
    key = next(k for k, v in a.items() if isinstance(v, str))
    a[key] = a[key] + " <|message_user|>"
    c.set_args(ti, ci, a)
    body = c.body()
    body["tools"][0]["function"]["description"] += " Never emit <|end_message|>."
    add("control-literals-in-args-reasoning-tools", body, "thinking run, first 3 turns",
        "reasoning_content, one tool argument string and the first tool's description carry control literals; they must tokenize as text")

    hand_written(add)
    return syn



# ----------------------------------------------------- hand-written fixtures
#
# Small conversations written for one T construct each (RDR-017 critique A, finding C1). Tool-call
# `arguments` are JSON strings, so their number lexemes are the text written here. A number lexeme in the
# fixture's own JSON (a tool schema) is written as RawNum, spliced into the file after json.dumps.


class RawNum(str):
    """A number written exactly as given into the fixture file."""


def _raw_encode(obj):
    """json.dumps, with RawNum values written verbatim (placeholder strings replaced afterwards)."""
    raws = []

    def walk(x):
        if isinstance(x, RawNum):
            raws.append(str(x))
            return f"@@RAW{len(raws) - 1}@@"
        if isinstance(x, dict):
            return {k: walk(v) for k, v in x.items()}
        if isinstance(x, list):
            return [walk(v) for v in x]
        return x

    return walk(obj), raws


def U(t):
    return {"role": "user", "content": t}


def SYS(t):
    return {"role": "system", "content": t}


def AS(t=None, calls=None, **kw):
    m = {"role": "assistant", "content": t}
    if calls is not None:
        m["tool_calls"] = calls
    m.update(kw)
    return m


def CALL(cid, name, args):
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": args}}


def TR(cid, text, **kw):
    m = {"role": "tool", "content": text}
    if cid is not None:
        m["tool_call_id"] = cid
    m.update(kw)
    return m


def fn(name, desc="Does " + "it.", params=None):
    f = {"name": name, "description": desc}
    f["parameters"] = params if params is not None else {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}
    return {"type": "function", "function": f}


READ = fn("read_file", "Reads a file.")
LS = fn("list_dir", "Lists a directory.", {"type": "object", "properties": {"path": {"type": "string"}}})


def hand_written(add):
    """Request-path fixtures for the T constructs the captured conversations do not reach."""
    src = "hand-written"

    # string content ----------------------------------------------------------------------
    add("string-content-plain", {"messages": [SYS("Be brief."), U("What is 2+2?"), AS("4"), U("And 3+3?")]},
        src, "system, user and assistant content as plain strings; no tools")
    add("string-content-tool-roundtrip", {"messages": [
        SYS("You are a coder."), U("Read a.py."),
        AS(None, [CALL("c1", "read_file", '{"path":"a.py"}')]), TR("c1", "print('a')"), AS("It prints a."), U("Thanks.")],
        "tools": [READ]}, src, "plain string content on every role, one call and its string result")

    # empty-text assistant, tool and user turns (T:75) ------------------------------------
    add("empty-text-assistant-alone", {"messages": [
        U("hi"), AS(""), U("next"), AS(None), U("again")], "tools": [READ]},
        src, "an assistant turn with empty string content and one with null content, neither with calls or reasoning (the first renders an empty text block, the second only the end-of-sampling token)")
    add("empty-text-with-calls-or-reasoning", {"messages": [
        U("go"), AS("", [CALL("c1", "read_file", '{"path":"x"}')]), TR("c1", ""),
        AS("", reasoning_content="why"), U(""), AS("done", reasoning_content="")], "tools": [READ]},
        src, "empty assistant text with calls (dropped) and with reasoning (dropped), an empty tool result and an empty user turn (both render an empty block), an empty reasoning_content")

    # empty text parts --------------------------------------------------------------------
    add("empty-text-part-user-assistant", {"messages": [
        {"role": "user", "content": [{"type": "text", "text": ""}]},
        {"role": "assistant", "content": [{"type": "text", "text": ""}]},
        {"role": "user", "content": []}, U("end")]},
        src, "a user and an assistant message whose only part has empty text (an empty block each), and a user message with an empty parts array (no block)")
    add("empty-text-part-between-parts", {"messages": [
        {"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": ""}, {"type": "text", "text": "b"}]},
        AS(None, [CALL("c1", "read_file", '{"path":"p"}')]),
        {"role": "tool", "tool_call_id": "c1", "content": [{"type": "text", "text": ""}]}], "tools": [READ]},
        src, "an empty text part between two non-empty ones, and a tool result that is one empty part")

    # arguments ---------------------------------------------------------------------------
    add("args-empty-object", {"messages": [
        U("list"), AS(None, [CALL("c1", "list_dir", "{}"), CALL("c2", "read_file", '{"path":"q"}')]),
        TR("c1", "a b"), TR("c2", "text")], "tools": [READ, LS]}, src, "a call whose arguments string is {} next to one with an argument")
    add("args-nested-mixed", {"messages": [
        U("go"), AS(None, [CALL("c1", "read_file",
            '{"zeta":{"b":[1,2.5,{"y":true,"x":null}],"a":false},"alpha":[[],{},"\\u00e9"],"Mid":null,"b":1}')]),
        TR("c1", "ok")], "tools": [READ]},
        src, "nested objects and arrays in arguments: member order below the top level is kept, only the top level is sorted")
    add("args-key-order-case-and-unicode", {"messages": [
        U("go"), AS(None, [CALL("c1", "read_file", '{"b":1,"B":2,"a":3,"A":4,"_x":5,"\\u00e9":6,"Z":7,"10":8,"9":9}'),
                           CALL("c2", "read_file", '{"k":1,"j":0,"k":2}')]),
        TR("c1", "ok"), TR("c2", "ok")], "tools": [READ]},
        src, "top-level argument keys of mixed case, digits, underscore and a non-ASCII letter (code point order, case-sensitive); a repeated key keeps its first slot and last value")
    add("args-bool-null-array-scalars", {"messages": [
        U("go"), AS(None, [CALL("c1", "read_file", '{"flag":true,"off":false,"none":null,"list":[true,false,null,"s",3],"empty":[],"obj":{}}')]),
        TR("c1", "ok")], "tools": [READ]},
        src, "booleans, null, a mixed array, an empty array and an empty object as argument values")

    # tool declarations: the bare form and the defaults (T:26-31) ---------------------------
    add("tool-bare-form-mixed", {"messages": [U("hi")], "tools": [
        {"name": "bare_a", "description": "Bare form.", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}}},
        READ,
        {"name": "bare_b", "description": "Another.", "parameters": {"type": "object"}}]},
        src, "tools in the bare form ({name, description, parameters} at the top level) between a nested one")
    add("tool-bare-form-custom-type", {"messages": [U("hi")], "tools": [
        {"type": "custom", "name": "bare_c", "description": "Typed.", "parameters": {"type": "object"}},
        {"type": "custom", "function": {"name": "nested_c", "description": "Typed nested."}}]},
        src, "a bare tool and a nested tool whose outer type is custom (kept as given)")
    add("tool-defaults-missing-fields", {"messages": [U("hi")], "tools": [
        {"type": "function", "function": {"name": "only_name"}},
        {"name": "bare_only_name"},
        {"name": "empties", "description": "", "parameters": {}},
        {"name": "nulls", "description": None, "parameters": None, "type": None}]},
        src, "tools with no type, description or parameters, and with empty or null ones: description defaults to an empty string, parameters to {}, type to function")
    add("tool-defaults-falsy-values", {"messages": [U("hi")], "tools": [
        {"type": "", "function": {"name": "empty_type", "description": "d", "parameters": {"type": "object"}}},
        {"name": "list_params", "description": "d", "parameters": [1, {"b": 1, "a": 2}]},
        {"name": "zero_params", "parameters": 0}]},
        src, "an empty outer type (defaults to function), array-valued parameters (kept, sorted inside) and a falsy numeric parameters value ({})")

    # effort placement (T:40-48, 135-137) ---------------------------------------------------
    add("effort-at-end-system-only", {"messages": [SYS("only a system message")], "tools": [READ]},
        src, "only system messages, so the effort message is emitted last")
    add("effort-at-end-two-systems", {"messages": [SYS("one"), SYS("two")], "reasoning_effort": "low"},
        src, "two system messages and reasoning_effort low, effort last")
    add("system-after-user", {"messages": [U("first"), SYS("late system"), U("second"), AS("ok"), SYS("later system"), U("third")]},
        src, "system messages after a user turn: the effort message goes before the first non-system message only")
    add("system-after-tool-turn", {"messages": [
        SYS("start"), U("go"), AS(None, [CALL("c1", "read_file", '{"path":"z"}')]), TR("c1", "ok"),
        SYS("reminder"), U("next")], "tools": [READ]},
        src, "a system message between a tool result and the next user turn")

    # effort values and spellings -----------------------------------------------------------
    conv_plain = lambda tag="": [SYS("S"), U("Question?" + tag), AS("Answer.")]
    conv_reason = lambda: [SYS("S"), U("Question?"), AS("Answer.", reasoning_content="think"), U("More?")]
    for v in ("minimal", "max"):
        add(f"effort-{v}-plain", {"messages": conv_plain(), "reasoning_effort": v}, src, f"reasoning_effort = {v}")
        add(f"effort-{v}-reasoning", {"messages": conv_reason(), "reasoning_effort": v}, src, f"reasoning_effort = {v}; an assistant turn carries reasoning_content")
    add("effort-explicit-null", {"messages": conv_plain(" (null)"), "reasoning_effort": None}, src,
        "reasoning_effort present and null: the default effort")
    add("effort-null-falls-through-to-nested", {"messages": conv_plain(" (null then nested)"), "reasoning_effort": None, "reasoning": {"effort": "low"}}, src,
        "top-level reasoning_effort null and reasoning.effort low: low")
    add("effort-nested-only", {"messages": conv_plain(" (nested)"), "reasoning": {"effort": "medium"}}, src,
        "reasoning.effort medium and no top-level reasoning_effort")
    add("effort-top-level-wins-over-nested", {"messages": conv_plain(" (both)"), "reasoning_effort": "high", "reasoning": {"effort": "none"}}, src,
        "reasoning_effort high and reasoning.effort none: high")
    add("effort-trimmed-spaces", {"messages": conv_plain(" (spaces)"), "reasoning_effort": "  low  "}, src,
        "reasoning_effort with spaces around the name")
    add("effort-trimmed-tab-newline", {"messages": conv_reason(), "reasoning_effort": "\tmedium\n"}, src,
        "reasoning_effort with a tab and a newline around the name")


    # T's refusals reachable from a request: the reference is T's message (see g1a_reference_render.py) -----
    add("refused-effort-unknown-name", {"messages": conv_plain(), "reasoning_effort": "extreme"}, src,
        "reasoning_effort extreme: T raises 'Unknown reasoning_effort: extreme'")
    add("refused-effort-unknown-name-with-spaces", {"messages": conv_plain(), "reasoning_effort": " bogus "}, src,
        "reasoning_effort ' bogus ': T raises with the untrimmed value in its message")
    add("refused-assistant-name-mismatch", {"messages": [
        U("go"), AS(None, [CALL("c1", "read_file", '{"path":"a"}')], name="other_name")], "tools": [READ]}, src,
        "an assistant name that differs from its tool call: T raises 'assistant name ... does not match its tool call ...'")

    # message names (T:52-53, 65-66, 103-105) ------------------------------------------------
    add("name-assistant-text", {"messages": [
        {"role": "system", "content": "s", "name": "sysname"}, {"role": "user", "content": "u", "name": "bob"},
        AS("hello", name="bot"), U("more")]},
        src, "an assistant name appended to its header; a name on the system and the user message is ignored")
    add("name-assistant-matches-call", {"messages": [
        U("go"), AS("calling", [CALL("c1", "read_file", '{"path":"a"}')], name="read_file"),
        TR("c1", "ok", name="custom_tool"), U("next")], "tools": [READ]},
        src, "an assistant name equal to its tool call name (accepted), and a tool result with an explicit name")
    add("name-tool-wins-over-call-id", {"messages": [
        U("go"), AS(None, [CALL("c1", "read_file", '{"path":"a"}'), CALL("c2", "list_dir", "{}")]),
        TR("c1", "r1", name="explicit"), TR("c2", "r2"), {"role": "user", "content": "u", "name": 7}], "tools": [READ, LS]},
        src, "one tool result named explicitly beside one named by its call id; a non-string name on a user message is ignored")

    # repeated, unmatched and missing tool_call_id -------------------------------------------
    add("repeated-id-same-name-same-turn", {"messages": [
        U("go"), AS(None, [CALL("dup", "read_file", '{"path":"a"}'), CALL("dup", "read_file", '{"path":"b"}')]),
        TR("dup", "ra"), TR("dup", "rb")], "tools": [READ]},
        src, "two calls with one id and one tool name: the tool result header names it twice")
    add("repeated-id-same-name-across-turns", {"messages": [
        U("go"), AS(None, [CALL("dup", "read_file", '{"path":"a"}')]), TR("dup", "ra"),
        AS(None, [CALL("dup", "read_file", '{"path":"b"}')]), TR("dup", "rb")], "tools": [READ]},
        src, "one id and one tool name on calls in two turns: both results name it twice")
    add("tool-call-id-unmatched", {"messages": [
        U("go"), AS(None, [CALL("c1", "read_file", '{"path":"a"}')]), TR("c1", "ok"), TR("no-such-call", "orphan")], "tools": [READ]},
        src, "a tool result whose id matches no call: empty name suffix")
    add("tool-call-id-empty-string", {"messages": [
        U("go"), AS(None, [CALL("c1", "read_file", '{"path":"a"}')]), TR("c1", "ok"), TR("", "empty id")], "tools": [READ]},
        src, "a tool result with an empty tool_call_id")
    add("tool-call-id-missing", {"messages": [U("go"), TR(None, "no id at all"), U("next")]},
        src, "a tool message with no tool_call_id and no name")
    add("tool-call-id-null-array-content", {"messages": [
        U("go"), {"role": "tool", "tool_call_id": None, "content": [{"type": "text", "text": "x"}, {"type": "text", "text": "y"}]}]},
        src, "a tool message with a null tool_call_id and two text parts")

    # reasoning alias --------------------------------------------------------------------------
    add("reasoning-alias-on-text-turn", {"messages": [U("q"), AS("a", reasoning="alias thought"), U("q2")]},
        src, "the `reasoning` field on an assistant turn, read as reasoning_content")
    add("reasoning-alias-with-calls", {"messages": [
        U("go"), AS(None, [CALL("c1", "read_file", '{"path":"a"}')], reasoning="alias thought", reasoning_content=None),
        TR("c1", "ok"), AS("x", reasoning="ignored alias", reasoning_content="real one")], "tools": [READ]},
        src, "`reasoning` beside a null reasoning_content, then both present: reasoning_content wins")

    # number lexemes (T:117 tojson of json.loads values) ------------------------------------------------
    add("numbers-args-lexemes", {"messages": [
        U("go"), AS(None, [CALL("c1", "read_file",
            '{"a":1.0,"b":1e2,"c":100.0,"d":-0.0,"e":123456789012345678,"f":1e16,"g":0.5,"h":-7,"i":1E+2,"j":100000000000000000000,"k":0.1,"l":1.50,"m":-0,"n":[1.0,2,3e0],"o":0.00001,"p":1e-400}')]),
        TR("c1", "ok")], "tools": [READ]},
        src, "argument numbers: float lexemes stay floats (1.0, 1e2 -> 100.0, -0.0, 1e+16), ints stay exact at any size, -0 is 0")
    add("numbers-args-id-and-ratio", {"messages": [
        U("go"), AS(None, [CALL("c1", "read_file", '{"id":9007199254740993,"ratio":2.0,"big":-9223372036854775809,"exp":2.5E3}'),
                           CALL("c2", "list_dir", '{"ids":[1,2.0,18446744073709551616]}')]),
        TR("c1", "ok"), TR("c2", "ok")], "tools": [READ, LS]},
        src, "a 64-bit id above 2^53, an int below i64, a float ratio and a 20-digit int in an array")
    add("numbers-tool-schema-floats", {"messages": [U("hi")], "tools": [fn("tune", "Tunes.", {
        "type": "object", "properties": {"rate": {"type": "number", "minimum": RawNum("0"), "maximum": RawNum("1.0"), "default": RawNum("1e2"), "multipleOf": RawNum("0.5")},
                                          "n": {"type": "integer", "default": RawNum("3"), "minimum": RawNum("-0")}}})]},
        src, "number lexemes in a tool schema: 1.0 stays 1.0, 1e2 prints as 100.0, ints stay ints")
    add("numbers-tool-schema-large-and-overflow", {"messages": [U("hi")], "tools": [fn("limits", "Limits.", {
        "type": "object", "exclusiveMaximum": RawNum("9007199254740993"), "x": RawNum("-0.0"), "y": RawNum("1e16"), "z": RawNum("1.5e-7"),
        "w": RawNum("100000000000000000000"), "over": RawNum("1e400"), "under": RawNum("-1e400")})]},
        src, "an int above 2^53, -0.0, 1e16, a 21-digit int, and floats that overflow (Infinity, -Infinity as json.dumps writes them)")

    # later additions, last so the numbers above stay put
    add("args-empty-string", {"messages": [
        U("go"), AS(None, [CALL("c1", "list_dir", ""), CALL("c2", "read_file", '{"path":"q"}')]),
        TR("c1", "a b"), TR("c2", "text")], "tools": [READ, LS]},
        src, "a call whose arguments string is empty: T reads it as {} (a falsy value is replaced)")
    add("effort-trimmed-separator-controls", {"messages": conv_plain(" (separators)"), "reasoning_effort": "\u001flow\u001c"}, src,
        "reasoning_effort with U+001F and U+001C around the name: Python's strip() removes them, Rust's trim() does not")
    # empty-string names and ids: T tests `message.name` and `message.tool_call_id` for truthiness (T:52, 54, 65, 103)
    add("name-assistant-empty-with-call", {"messages": [
        U("go"), AS(None, [CALL("c1", "read_file", '{"path":"a"}')], name=""), TR("c1", "ok"),
        AS("done", name=""), U("next")], "tools": [READ]},
        src, "an assistant name that is an empty string, on a turn with a tool call (not a mismatch: T:103 sees a falsy name) and on a text turn (no name in the header)")
    add("name-tool-empty-falls-to-call-id", {"messages": [
        U("go"), AS(None, [CALL("c1", "read_file", '{"path":"a"}')]), TR("c1", "ok", name=""), U("next")], "tools": [READ]},
        src, "a tool result with an empty-string name: T:52 is falsy, so the header is named by its call id")
    add("tool-call-id-empty-matches-empty-call-id", {"messages": [
        U("go"), AS(None, [CALL("", "read_file", '{"path":"a"}')]), TR("", "ok"), U("next")], "tools": [READ]},
        src, "a call id of \"\" and a tool result whose tool_call_id is \"\": T:54 is falsy for the id, so the result header carries no name")


# ------------------------------------------------------ renderer-direct fixtures
#
# Constructs of T the request layer refuses (src/openai/request.rs reads only text parts and a string effort),
# so no HTTP body reaches them. They go through the test-only reference mapper (tests/common) straight to
# the renderer: `g1a_tokens --mode direct`. A name containing `refused` is a conversation T raises on.

DIRECT_CATEGORIES = [
    ("image_part", "an image part (image, input_image, image_url) on a user or tool message"),
    ("string_part", "a part that is a bare string"),
    ("untyped_part", "a part with no type, or a text part with no or a non-string text"),
    ("effort_numeric", "reasoning_effort given as a number"),
    ("args_object", "tool-call arguments given as an object, not a JSON string"),
    ("args_falsy", "tool-call arguments that are null, 0, false, [] or an empty string"),
    ("call_no_id", "a tool call with no id"),
    ("refused", "T refuses the conversation (raise_exception); the reference is its message"),
]

IMG = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}


def build_direct():
    """[(name, fixture, source, edit)] for the renderer-direct set."""
    out = []

    def add(slug, d, edit):
        out.append((f"dir-{len(out) + 1:02d}-{slug}", d, "hand-written", edit))

    add("image-parts-user", {"messages": [SYS("S"), {"role": "user", "content": [
        {"type": "text", "text": "What is in this?"}, IMG, {"type": "input_image", "image_url": "x"}, {"type": "image"}]},
        AS("A cat."), U("ok")]}, "a user message with image_url, input_image and image parts between text, and a plain turn after")
    add("image-part-tool-result", {"messages": [
        U("shot"), AS(None, [CALL("c1", "screenshot", "{}")]),
        {"role": "tool", "tool_call_id": "c1", "content": [{"type": "image", "source": {}}, {"type": "text", "text": "caption"}]}],
        "tools": [fn("screenshot", "Takes a screenshot.", {"type": "object"})]}, "an image part and a text part in a tool result")
    add("string-parts-and-untyped", {"messages": [{"role": "user", "content": [
        "bare string", {"text": "untyped"}, {"type": "input_text", "text": "input"}, {"type": "text", "text": "typed"},
        {"type": "text"}, {"type": "text", "text": 5}]}]},
        "bare-string, untyped, input_text and typed parts, a text part with no text and one with a non-string text (an empty block each)")
    add("string-parts-assistant-and-system", {"messages": [
        {"role": "system", "content": ["s1", "s2"]}, U("go"),
        {"role": "assistant", "content": ["thinking aloud", {"text": "untyped"}], "tool_calls": [CALL("c1", "read_file", '{"path":"a"}')]},
        TR("c1", "ok")], "tools": [READ]}, "bare-string and untyped parts in a system message and an assistant message that also carries a call")
    for slug, v in (("half", 0.5), ("top", 0.99), ("tiny", 0.00001), ("sum", 0.30000000000000004)):
        add(f"effort-numeric-{slug}", {"messages": [SYS("S"), U("q")], "reasoning_effort": v},
            f"numeric reasoning_effort {v!r}: printed as Python's float repr")
    add("effort-numeric-zero-int", {"messages": [U("q")], "reasoning_effort": 0}, "numeric reasoning_effort 0 (an int): prints 0")
    add("effort-numeric-negative-zero", {"messages": [U("q")], "reasoning_effort": RawNum("-0.0")}, "numeric reasoning_effort -0.0: prints 0")
    add("args-object-not-string", {"messages": [
        U("go"), AS(None, [CALL("c1", "read_file", {"b": 1, "a": {"z": [2.5, None], "y": True}})]), TR("c1", "ok")], "tools": [READ]},
        "arguments given as a JSON object: top-level keys sorted, nested order kept")
    add("args-object-large-ints", {"messages": [
        U("go"), AS(None, [CALL("c1", "read_file", {"id": RawNum("123456789012345678"), "r": RawNum("1e2")})]), TR("c1", "ok")], "tools": [READ]},
        "arguments given as an object holding a 64-bit int and an exponent float")
    add("args-falsy-forms", {"messages": [U("go"), AS(None, [
        CALL("c1", "read_file", None), CALL("c2", "read_file", 0), CALL("c3", "read_file", False),
        CALL("c4", "read_file", []), CALL("c5", "read_file", ""), CALL("c6", "read_file", {})]),
        TR("c1", "a"), TR("c2", "b"), TR("c3", "c"), TR("c4", "d"), TR("c5", "e"), TR("c6", "f")], "tools": [READ]},
        "arguments null, 0, false, [], an empty string and {}: each renders as {}")
    add("call-without-id", {"messages": [
        U("go"), AS(None, [{"type": "function", "function": {"name": "read_file", "arguments": '{"path":"a"}'}},
                           {"id": None, "type": "function", "function": {"name": "list_dir", "arguments": "{}"}}]),
        TR("x", "orphan"), TR(None, "no id")], "tools": [READ, LS]},
        "calls with no id and a null id: no name reaches a tool result header")
    add("refused-audio-part", {"messages": [{"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": "AA"}}]}]},
        "an audio part: T raises 'Inkling 2 does not accept audio input'")
    add("refused-audio-url-part", {"messages": [U("a"), {"role": "user", "content": [{"type": "text", "text": "x"}, {"type": "audio_url", "audio_url": {"url": "u"}}]}]},
        "an audio_url part after a text part")
    add("refused-image-in-assistant", {"messages": [U("a"), {"role": "assistant", "content": [IMG]}]},
        "an image part on an assistant message: only user and tool messages may carry one")
    add("refused-image-in-system", {"messages": [{"role": "system", "content": [IMG]}, U("a")]},
        "an image part on a system message")
    add("refused-unsupported-part-type", {"messages": [{"role": "user", "content": [{"type": "video", "video": "v"}]}]},
        "a part of type video: T raises 'Unsupported content part type: video'")
    add("refused-effort-numeric-too-high", {"messages": [U("q")], "reasoning_effort": 1.0},
        "numeric reasoning_effort 1.0 is above 0.99")
    add("refused-effort-numeric-negative", {"messages": [U("q")], "reasoning_effort": -0.1},
        "numeric reasoning_effort -0.1 is below 0")
    add("refused-args-array", {"messages": [U("go"), AS(None, [CALL("c1", "read_file", [1, 2])])], "tools": [READ]},
        "arguments given as a non-empty array: T raises 'tool call arguments must be an object'")
    add("refused-args-number", {"messages": [U("go"), AS(None, [CALL("c1", "read_file", 5)])], "tools": [READ]},
        "arguments given as the number 5")
    add("refused-args-blank-string", {"messages": [U("go"), AS(None, [CALL("c1", "read_file", "  ")])], "tools": [READ]},
        "arguments given as a blank, non-empty string: T raises (a string is refused before it is parsed)")
    # later additions, last so the numbers above stay put
    add("args-null-call-without-id", {"messages": [
        U("go"), AS(None, [{"type": "function", "function": {"name": "read_file", "arguments": None}}]),
        TR(None, "no id, no name"), U("next")], "tools": [READ]},
        "a call with no id and null arguments, and its result with no tool_call_id: {} arguments, an empty result header")
    add("args-false-call-with-null-id", {"messages": [
        U("go"), AS("calling", [{"id": None, "type": "function", "function": {"name": "list_dir", "arguments": False}},
                                {"id": "c2", "type": "function", "function": {"name": "read_file", "arguments": 0}}]),
        TR("c2", "ok"), TR(None, "orphan", name="list_dir")], "tools": [READ, LS]},
        "false arguments on a call with a null id, 0 on a call with an id, and a result named explicitly with no tool_call_id")
    return out


def categorise_direct(name, fx):
    cats = set()
    if "refused" in name:
        cats.add("refused")
    for m in fx["messages"]:
        c = m.get("content")
        if isinstance(c, list):
            for p in c:
                if isinstance(p, str):
                    cats.add("string_part")
                elif p.get("type") in ("image", "input_image", "image_url"):
                    cats.add("image_part")
                elif "type" not in p or ("text" not in p) or not isinstance(p.get("text"), str):
                    cats.add("untyped_part")
        for tc in m.get("tool_calls") or []:
            a = tc["function"]["arguments"]
            if isinstance(a, dict) and a:
                cats.add("args_object")
            if not isinstance(a, dict) and not a:
                cats.add("args_falsy")
            if tc.get("id") is None:
                cats.add("call_no_id")
    if isinstance(fx.get("reasoning_effort"), (int, float)) and not isinstance(fx.get("reasoning_effort"), bool):
        cats.add("effort_numeric")
    return cats

# ---------------------------------------------------------- categorisation


def _strings(x):
    if isinstance(x, str):
        yield x
    elif isinstance(x, list):
        for y in x:
            yield from _strings(y)
    elif isinstance(x, dict):
        for y in x.values():
            yield from _strings(y)


def _numbers(x):
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        yield x
    elif isinstance(x, list):
        for y in x:
            yield from _numbers(y)
    elif isinstance(x, dict):
        for y in x.values():
            yield from _numbers(y)


def categorise(fx, refused=False):
    cats = set()
    msgs = fx["messages"]
    tc_ids = Counter()
    for m in msgs:
        role = m["role"]
        if isinstance(m.get("content"), list):
            cats.add("array_content")
            if role == "system":
                cats.add("array_system")
            if role == "assistant":
                cats.add("array_assistant")
        if m.get("reasoning_content"):
            cats.add("reasoning")
        # The system prompt quotes a CJK example, so it is left out here.
        content_text = [] if role == "system" else list(_strings(m.get("content")))
        content_text += list(_strings(m.get("reasoning_content")))
        if any(CJK_RE.search(s) for s in content_text):
            cats.add("cjk_content")
        if any(ord(ch) > 0xFFFF for s in content_text for ch in s):
            cats.add("emoji_content")
        calls = m.get("tool_calls") or []
        if role == "assistant":
            if len(calls) == 2:
                cats.add("calls2")
            if len(calls) == 3:
                cats.add("calls3")
        for tc in calls:
            tc_ids[tc["id"]] += 1
            raw_args = tc["function"]["arguments"]
            args = json.loads(raw_args) if raw_args.strip() else {}  # an empty string is T's {}
            arg_text = list(_strings(args))
            if any(CJK_RE.search(s) for s in arg_text):
                cats.add("cjk_args")
            if any(ord(ch) > 0xFFFF for s in arg_text for ch in s):
                cats.add("emoji_args")
        if role == "tool":
            txt = "\n".join(_strings(m["content"]))
            # qwen-code's shell tool prints "Error: (none)" on success.
            if re.match(r"\s*Error\b", txt) or re.search(r"(^|\n)Error:(?! \(none\))", txt):
                cats.add("tool_error")
    if any(n > 1 for n in tc_ids.values()):
        cats.add("repeated_id")
    eff = fx.get("reasoning_effort")
    nested = (fx.get("reasoning") or {}).get("effort") if isinstance(fx.get("reasoning"), dict) else None
    if "reasoning_effort" in fx and eff is None:
        cats.add("effort_null")
    if nested is not None:
        cats.add("effort_nested")
    shown = eff if eff is not None else nested
    if isinstance(shown, str):
        if shown != shown.strip():
            cats.add("effort_trimmed")
        cats.add(f"effort_{shown.strip()}")
    else:
        cats.add("effort_default")
    if not fx.get("tools"):
        cats.add("no_tools")
    tools = fx.get("tools") or []
    if any(isinstance(m.get("content"), str) and m["role"] == "user" for m in msgs):
        cats.add("string_user")
    for m in msgs:
        c = m.get("content")
        asst_or_tool_user = m["role"] in ("assistant", "tool", "user")
        if asst_or_tool_user and (c == "" or (c is None and m["role"] == "assistant")):
            cats.add("empty_text_turn")
        if isinstance(c, list) and (not c or any(isinstance(p, dict) and p.get("text") == "" for p in c)):
            cats.add("empty_text_part")
        if m["role"] == "assistant" and m.get("name"):
            cats.add("name_assistant")
        if m["role"] == "tool" and m.get("name"):
            cats.add("name_tool")
        if m["role"] in ("user", "system") and "name" in m:
            cats.add("name_ignored")
        if m["role"] == "tool" and not m.get("tool_call_id"):
            cats.add("tool_id_missing" if "tool_call_id" not in m or m["tool_call_id"] is None else "tool_id_unmatched")
        if m["role"] == "assistant" and "reasoning" in m:
            cats.add("reasoning_alias")
    call_names = {}
    for m in msgs:
        for tc in m.get("tool_calls") or []:
            call_names.setdefault(tc["id"], []).append(tc["function"]["name"])
            raw = tc["function"]["arguments"]
            if raw.strip() in ("{}", ""):
                cats.add("empty_args")
            elif raw.strip():
                a = json.loads(raw)
                if any(isinstance(v, (dict, list)) or v is None or isinstance(v, bool) for v in a.values()):
                    cats.add("nested_args")
                keys = list(a)
                if keys != sorted(keys):
                    cats.add("args_key_order")
                if re.search(r"(?<![\w\"])(-?\d+\.\d|-?\d+[eE]|-0\b|\d{17,})", raw):
                    cats.add("number_args")
    if any(len(set(v)) == 1 and len(v) > 1 for v in call_names.values()):
        cats.add("repeated_id_same_name")
    for m in msgs:
        if m["role"] == "tool" and m.get("tool_call_id") is not None and m["tool_call_id"] not in call_names:
            cats.add("tool_id_unmatched")
    for t in tools:
        f = t.get("function", t)
        if "function" not in t:
            cats.add("bare_tool")
        if not f.get("description") or not f.get("parameters") or not t.get("type"):
            cats.add("tool_defaults")
    if re.search(r'"(?:minimum|maximum|default|multipleOf|exclusiveMaximum|x|y|z|w|over|under)":-?\d', json.dumps(tools, separators=(",", ":"))) and any(
            isinstance(v, (float, int)) and not isinstance(v, bool) for t in tools for v in _numbers(t)):
        cats.add("number_schema")
    if all(m["role"] == "system" for m in msgs):
        cats.add("effort_at_end")
    if refused:
        cats.add("refused")
    if any(m["role"] == "system" for m in msgs[1:]) and msgs[0]["role"] != "system" or any(
            m["role"] == "system" and any(x["role"] != "system" for x in msgs[:i]) for i, m in enumerate(msgs)):
        cats.add("system_after_nonsystem")
    if any(CTRL_RE.search(x) for x in _strings(msgs)) or any(CTRL_RE.search(x) for x in _strings(fx.get("tools") or [])):
        cats.add("control_literals")
    return cats


# ---------------------------------------------------------------- output


def dump(fx, ascii_file):
    fx, raws = _raw_encode(fx)
    text = json.dumps(fx, separators=(",", ":"), ensure_ascii=ascii_file) + "\n"
    for i, lex in enumerate(raws):
        assert text.count(f'"@@RAW{i}@@"') == 1
        text = text.replace(f'"@@RAW{i}@@"', lex)
    return text


def generate():
    for old in OUT.glob("*.json"):
        old.unlink()
    OUT.mkdir(parents=True, exist_ok=True)

    bodies = {k: load_bodies(p) for k, p in RUNS.items()}
    last = {k: v[-1] for k, v in bodies.items()}

    entries = []  # (name, fixture, ascii_file, kind, source, edit)
    for key, label in (("run1", "run1"), ("run2", "run2"), ("run3", "run3"), ("think", "think")):
        for i, b in enumerate(bodies[key], 1):
            name = f"p0-{label}-req{i:02d}"
            entries.append((name, reduce_body(b), False, "real", f"{RUNS[key].relative_to(SRC)} request {i}", ""))
    for name, fx, ascii_file, source, edit in build_synthetics(last):
        entries.append((name, fx, ascii_file, "synthetic", source, edit))

    problems = []
    rows = []
    counts_all = Counter()
    counts_syn = Counter()
    for name, fx, ascii_file, kind, source, edit in entries:
        text = dump(fx, ascii_file)
        json.loads(text)  # validity
        for bad in FORBIDDEN:
            if bad in text:
                problems.append(f"{name}: contains {bad!r}")
        (OUT / f"{name}.json").write_text(text, encoding="utf-8")
        cats = categorise(json.loads(text), refused="refused" in name)
        counts_all.update(cats)
        if kind == "synthetic":
            counts_syn.update(cats)
        rows.append((name, kind, source, edit, sorted(cats), len(text)))

    for c in REQUIRED:
        if counts_all[c] < 2:
            problems.append(f"category {c}: {counts_all[c]} fixtures overall (need 2)")
        if counts_syn[c] < 2:
            problems.append(f"category {c}: {counts_syn[c]} synthetic fixtures (need 2)")

    # renderer-direct set
    for old_f in OUT_DIRECT.glob("*.json"):
        old_f.unlink()
    OUT_DIRECT.mkdir(parents=True, exist_ok=True)
    drows = []
    dcounts = Counter()
    for name, fx, source, edit in build_direct():
        text = dump(fx, False)
        json.loads(text)
        for bad in FORBIDDEN:
            if bad in text:
                problems.append(f"{name}: contains {bad!r}")
        (OUT_DIRECT / f"{name}.json").write_text(text, encoding="utf-8")
        cats = categorise_direct(name, json.loads(text))
        dcounts.update(cats)
        drows.append((name, source, edit, sorted(cats)))
    for c, _ in DIRECT_CATEGORIES:
        if dcounts[c] < 2:
            problems.append(f"direct category {c}: {dcounts[c]} fixtures (need 2)")

    # README
    L = []
    L.append("# G1a template-parity fixtures\n")
    L.append(
        "Conversation data for gate G1a of RDR-017: for each file, the token ids from the Rust "
        "renderer must equal the token ids from rendering the reference chat template and "
        "tokenizing. Files hold only `messages`, `tools` (absent or `[]` in the no-tools "
        "fixtures), an optional `reasoning_effort` and, in a few, `reasoning` (`reasoning.effort`); no "
        "expected token ids, so the set stays valid across GGUF changes. A request-path fixture is a body "
        "the HTTP layer accepts; the constructs it refuses are in the renderer-direct set below.\n"
    )
    L.append(
        "Regenerate with `python3 tools/make_g1a_fixtures.py` (standard library only, "
        "deterministic). The script rewrites every file here, computes the category table below "
        "from the file contents, and exits non-zero if a category has fewer than two fixtures, a "
        "file is not valid JSON, or a forbidden string (host, user and credential markers, listed in "
        "the script) appears.\n"
    )
    n_real = sum(1 for r in rows if r[1] == "real")
    n_syn = len(rows) - n_real
    L.append(f"## Files ({len(rows)}: {n_real} real, {n_syn} synthetic)\n")
    L.append(
        "`p0-*` files are the request bodies of `tests/fixtures/qwen-code-0.15.6/` "
        "(`run-1`, `run-2`, `run-3`, `thinking/run-1`), one file per request, with `messages`, "
        "`tools` and the reasoning fields kept verbatim and everything else (`model`, `stream`, "
        "`stream_options`, `max_tokens`) dropped. They carry the capture's 63-entry `tools` array. "
        "The captures hold no top-level `reasoning_effort`, so every real file counts as the "
        "default effort.\n"
    )
    L.append(
        "`syn-*` files are a prefix of the last body of one capture (so the earlier turns are "
        "real), with the edit named in the table. They carry only the three tools the "
        "conversation uses (`read_file`, `edit`, `run_shell_command`), in capture order, to keep "
        "the set small; the real files cover the full 63-tool declaration.\n"
    )
    L.append("| File | Kind | Derived from | Edit | Categories |")
    L.append("|---|---|---|---|---|")
    for name, kind, source, edit, cats, size in rows:
        L.append(f"| `{name}.json` | {kind} | {source} | {edit or '-'} | {', '.join(cats)} |")
    L.append("")
    L.append("## Category counts\n")
    L.append("Computed from the files by the generator. `synthetic` counts the `syn-*` files alone.\n")
    L.append("| Category | Meaning | All | Synthetic |")
    L.append("|---|---|---|---|")
    for c, meaning in CATEGORIES:
        L.append(f"| `{c}` | {meaning} | {counts_all[c]} | {counts_syn[c]} |")
    L.append("")
    L.append(
        "Notes: `cjk_*`/`emoji_*` are computed on decoded strings, so a `\\uXXXX` escape counts like "
        "the literal. `emoji_*` means a code point above U+FFFF (a surrogate pair in UTF-16). "
        "`syn-06-emoji-args-escaped` is written with `ensure_ascii`, so the file itself holds "
        "`\\ud83d\\ude80` escapes, and its arguments string carries them a second time. "
        "`tool_error` matches a tool result that starts with `Error` or has an `Error:` line other than the shell tool's `Error: (none)`. `cjk_content`/`emoji_content` skip the system message, which quotes a CJK example. "
        "`repeated_id` means two calls in one conversation share a `tool_call_id`.\n"
    )
    L.append(f"## Renderer-direct set ({len(drows)}, `tests/fixtures/g1a-direct/`)\n")
    L.append(
        "T constructs no HTTP body reaches, because the request layer refuses them: image and audio parts, "
        "bare-string and untyped parts, numeric `reasoning_effort`, `arguments` given as an object or as a "
        "falsy value, and a call with no id. They go through `tests/common`'s reference mapper straight to "
        "`render_segments` (`g1a_tokens --mode direct`, `g1a_compare.sh --mode direct`). A name containing "
        "`refused` is a conversation T raises on: the reference is T's message and the Rust side must refuse with "
        "the same one.\n"
    )
    L.append("| File | Derived from | Edit | Categories |")
    L.append("|---|---|---|---|")
    for name, source, edit, cats in drows:
        L.append(f"| `{name}.json` | {source} | {edit} | {', '.join(cats)} |")
    L.append("")
    L.append("| Category | Meaning | Fixtures |")
    L.append("|---|---|---|")
    for c, meaning in DIRECT_CATEGORIES:
        L.append(f"| `{c}` | {meaning} | {dcounts[c]} |")
    L.append("")
    # Hand-written tail (the reference-render harness record) survives regeneration.
    old = OUT / "README.md"
    tail_at = old.read_text(encoding="utf-8").find("\n## Reference render and token compare") if old.exists() else -1
    tail = old.read_text(encoding="utf-8")[tail_at:] if tail_at >= 0 else ""
    readme = "\n".join(L) + tail
    for bad in README_FORBIDDEN:   # the hand-written tail too
        if bad in readme:
            problems.append(f"README.md: contains {bad!r}")
    (OUT / "README.md").write_text(readme, encoding="utf-8")

    print(f"{len(drows)} direct fixtures -> {OUT_DIRECT}")
    print(f"{len(rows)} fixtures ({n_real} real, {n_syn} synthetic) -> {OUT}")
    print(f"{'category':<18}{'all':>5}{'syn':>5}")
    for c, _ in CATEGORIES:
        print(f"{c:<18}{counts_all[c]:>5}{counts_syn[c]:>5}")
    total = sum(r[5] for r in rows)
    print(f"total size {total/1e6:.1f} MB")
    if problems:
        print("PROBLEMS:", *problems, sep="\n  ")
        return 1
    return 0


def differences(committed, fresh):
    out = []
    for a, b in ((committed[0], fresh[0]), (committed[1], fresh[1])):
        names = {p.name for p in a.iterdir()} | {p.name for p in b.iterdir()}
        for n in sorted(names):
            pa, pb = a / n, b / n
            if not pa.exists():
                out.append(f"{a.name}/{n}: generated, not committed")
            elif not pb.exists():
                out.append(f"{a.name}/{n}: committed, not generated")
            elif pa.read_bytes() != pb.read_bytes():
                out.append(f"{a.name}/{n}: differs")
    return out


def main(argv):
    global OUT, OUT_DIRECT
    if "--check" not in argv:
        return generate()
    committed = (OUT, OUT_DIRECT)
    scratch = Path(tempfile.mkdtemp(prefix="g1a-check-"))
    try:
        OUT, OUT_DIRECT = scratch / OUT.name, scratch / OUT_DIRECT.name
        OUT.mkdir()
        for name in HAND_FILES:
            shutil.copy(committed[0] / name, OUT / name)
        rc = generate()
        diffs = differences(committed, (OUT, OUT_DIRECT))
    finally:
        OUT, OUT_DIRECT = committed
        shutil.rmtree(scratch, ignore_errors=True)
    for d in diffs:
        print("CHECK FAILED:", d)
    if rc or diffs:
        return 1
    print("CHECK OK: the committed fixtures are what the generator writes")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
