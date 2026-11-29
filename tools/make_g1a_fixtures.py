#!/usr/bin/env python3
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

Usage: python3 tools/make_g1a_fixtures.py
"""
import copy
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "tests/fixtures/qwen-code-0.15.6"
OUT = ROOT / "tests/fixtures/g1a"

RUNS = {
    "run1": SRC / "run-1.jsonl",
    "run2": SRC / "run-2.jsonl",
    "run3": SRC / "run-3.jsonl",
    "think": SRC / "thinking/run-1.jsonl",
}
CORE_TOOLS = ("read_file", "edit", "run_shell_command")
FORBIDDEN = ["SanHell", "hal.hildebrand", "hellblazer@", "sk-", "Bearer", "qwentescence"]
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

    return syn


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


def categorise(fx):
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
            args = json.loads(tc["function"]["arguments"])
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
    cats.add(f"effort_{eff}" if eff else "effort_default")
    if not fx.get("tools"):
        cats.add("no_tools")
    if any(CTRL_RE.search(x) for x in _strings(msgs)) or any(CTRL_RE.search(x) for x in _strings(fx.get("tools") or [])):
        cats.add("control_literals")
    return cats


# ---------------------------------------------------------------- output


def dump(fx, ascii_file):
    return json.dumps(fx, separators=(",", ":"), ensure_ascii=ascii_file) + "\n"


def main():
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
        cats = categorise(json.loads(text))
        counts_all.update(cats)
        if kind == "synthetic":
            counts_syn.update(cats)
        rows.append((name, kind, source, edit, sorted(cats), len(text)))

    for c in REQUIRED:
        if counts_all[c] < 2:
            problems.append(f"category {c}: {counts_all[c]} fixtures overall (need 2)")
        if counts_syn[c] < 2:
            problems.append(f"category {c}: {counts_syn[c]} synthetic fixtures (need 2)")

    # README
    L = []
    L.append("# G1a template-parity fixtures\n")
    L.append(
        "Conversation data for gate G1a of RDR-017: for each file, the token ids from the Rust "
        "renderer must equal the token ids from rendering the reference chat template and "
        "tokenizing. Files hold only `messages`, `tools` (absent or `[]` in the no-tools "
        "fixtures) and an optional `reasoning_effort`; no expected token ids, so the set stays "
        "valid across GGUF changes.\n"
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
    # Hand-written tail (the reference-render harness record) survives regeneration.
    old = OUT / "README.md"
    tail_at = old.read_text(encoding="utf-8").find("\n## Reference render and token compare") if old.exists() else -1
    tail = old.read_text(encoding="utf-8")[tail_at:] if tail_at >= 0 else ""
    (OUT / "README.md").write_text("\n".join(L) + tail, encoding="utf-8")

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


if __name__ == "__main__":
    sys.exit(main())
