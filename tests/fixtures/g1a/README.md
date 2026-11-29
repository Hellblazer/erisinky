# G1a template-parity fixtures

Conversation data for gate G1a of RDR-017: for each file, the token ids from the Rust renderer must equal the token ids from rendering the reference chat template and tokenizing. Files hold only `messages`, `tools` (absent or `[]` in the no-tools fixtures) and an optional `reasoning_effort`; no expected token ids, so the set stays valid across GGUF changes.

Regenerate with `python3 tools/make_g1a_fixtures.py` (standard library only, deterministic). The script rewrites every file here, computes the category table below from the file contents, and exits non-zero if a category has fewer than two fixtures, a file is not valid JSON, or a forbidden string (host, user and credential markers, listed in the script) appears.

## Files (78: 48 real, 30 synthetic)

`p0-*` files are the request bodies of `tests/fixtures/qwen-code-0.15.6/` (`run-1`, `run-2`, `run-3`, `thinking/run-1`), one file per request, with `messages`, `tools` and the reasoning fields kept verbatim and everything else (`model`, `stream`, `stream_options`, `max_tokens`) dropped. They carry the capture's 63-entry `tools` array. The captures hold no top-level `reasoning_effort`, so every real file counts as the default effort.

`syn-*` files are a prefix of the last body of one capture (so the earlier turns are real), with the edit named in the table. They carry only the three tools the conversation uses (`read_file`, `edit`, `run_shell_command`), in capture order, to keep the set small; the real files cover the full 63-tool declaration.

| File | Kind | Derived from | Edit | Categories |
|---|---|---|---|---|
| `p0-run1-req01.json` | real | run-1.jsonl request 1 | - | array_content, effort_default |
| `p0-run1-req02.json` | real | run-1.jsonl request 2 | - | array_content, calls3, effort_default |
| `p0-run1-req03.json` | real | run-1.jsonl request 3 | - | array_content, calls3, effort_default |
| `p0-run1-req04.json` | real | run-1.jsonl request 4 | - | array_content, calls3, effort_default |
| `p0-run1-req05.json` | real | run-1.jsonl request 5 | - | array_content, calls3, effort_default |
| `p0-run1-req06.json` | real | run-1.jsonl request 6 | - | array_content, calls3, effort_default |
| `p0-run1-req07.json` | real | run-1.jsonl request 7 | - | array_content, calls3, effort_default |
| `p0-run1-req08.json` | real | run-1.jsonl request 8 | - | array_content, calls3, effort_default |
| `p0-run2-req01.json` | real | run-2.jsonl request 1 | - | array_content, effort_default |
| `p0-run2-req02.json` | real | run-2.jsonl request 2 | - | array_content, calls2, effort_default |
| `p0-run2-req03.json` | real | run-2.jsonl request 3 | - | array_content, calls2, effort_default |
| `p0-run2-req04.json` | real | run-2.jsonl request 4 | - | array_content, calls2, effort_default |
| `p0-run2-req05.json` | real | run-2.jsonl request 5 | - | array_content, calls2, effort_default |
| `p0-run2-req06.json` | real | run-2.jsonl request 6 | - | array_content, calls2, effort_default |
| `p0-run2-req07.json` | real | run-2.jsonl request 7 | - | array_content, calls2, effort_default |
| `p0-run2-req08.json` | real | run-2.jsonl request 8 | - | array_content, calls2, effort_default |
| `p0-run2-req09.json` | real | run-2.jsonl request 9 | - | array_content, calls2, effort_default |
| `p0-run2-req10.json` | real | run-2.jsonl request 10 | - | array_content, calls2, effort_default |
| `p0-run3-req01.json` | real | run-3.jsonl request 1 | - | array_content, effort_default |
| `p0-run3-req02.json` | real | run-3.jsonl request 2 | - | array_content, calls2, effort_default |
| `p0-run3-req03.json` | real | run-3.jsonl request 3 | - | array_content, calls2, effort_default |
| `p0-run3-req04.json` | real | run-3.jsonl request 4 | - | array_content, calls2, effort_default |
| `p0-think-req01.json` | real | thinking/run-1.jsonl request 1 | - | array_content, effort_default |
| `p0-think-req02.json` | real | thinking/run-1.jsonl request 2 | - | array_content, effort_default, reasoning |
| `p0-think-req03.json` | real | thinking/run-1.jsonl request 3 | - | array_content, effort_default, reasoning |
| `p0-think-req04.json` | real | thinking/run-1.jsonl request 4 | - | array_content, effort_default, reasoning |
| `p0-think-req05.json` | real | thinking/run-1.jsonl request 5 | - | array_content, effort_default, reasoning |
| `p0-think-req06.json` | real | thinking/run-1.jsonl request 6 | - | array_content, effort_default, reasoning |
| `p0-think-req07.json` | real | thinking/run-1.jsonl request 7 | - | array_content, effort_default, reasoning |
| `p0-think-req08.json` | real | thinking/run-1.jsonl request 8 | - | array_content, effort_default, reasoning |
| `p0-think-req09.json` | real | thinking/run-1.jsonl request 9 | - | array_content, effort_default, reasoning |
| `p0-think-req10.json` | real | thinking/run-1.jsonl request 10 | - | array_content, effort_default, reasoning |
| `p0-think-req11.json` | real | thinking/run-1.jsonl request 11 | - | array_content, effort_default, reasoning |
| `p0-think-req12.json` | real | thinking/run-1.jsonl request 12 | - | array_content, effort_default, reasoning |
| `p0-think-req13.json` | real | thinking/run-1.jsonl request 13 | - | array_content, effort_default, reasoning |
| `p0-think-req14.json` | real | thinking/run-1.jsonl request 14 | - | array_content, effort_default, reasoning |
| `p0-think-req15.json` | real | thinking/run-1.jsonl request 15 | - | array_content, effort_default, reasoning |
| `p0-think-req16.json` | real | thinking/run-1.jsonl request 16 | - | array_content, effort_default, reasoning |
| `p0-think-req17.json` | real | thinking/run-1.jsonl request 17 | - | array_content, effort_default, reasoning |
| `p0-think-req18.json` | real | thinking/run-1.jsonl request 18 | - | array_content, effort_default, reasoning |
| `p0-think-req19.json` | real | thinking/run-1.jsonl request 19 | - | array_content, effort_default, reasoning |
| `p0-think-req20.json` | real | thinking/run-1.jsonl request 20 | - | array_content, effort_default, reasoning |
| `p0-think-req21.json` | real | thinking/run-1.jsonl request 21 | - | array_content, effort_default, reasoning |
| `p0-think-req22.json` | real | thinking/run-1.jsonl request 22 | - | array_content, effort_default, reasoning |
| `p0-think-req23.json` | real | thinking/run-1.jsonl request 23 | - | array_content, effort_default, reasoning |
| `p0-think-req24.json` | real | thinking/run-1.jsonl request 24 | - | array_content, effort_default, reasoning |
| `p0-think-req25.json` | real | thinking/run-1.jsonl request 25 | - | array_content, effort_default, reasoning |
| `p0-think-req26.json` | real | thinking/run-1.jsonl request 26 | - | array_content, effort_default, reasoning |
| `syn-01-tool-error-edit.json` | synthetic | run-2, first edit turn | tool result of the edit call replaced by an 'Error: Failed to edit' message | array_content, calls2, effort_default, tool_error |
| `syn-02-tool-error-read-missing.json` | synthetic | run-3, first read_file turn | read_file path changed to a missing file; its result is the string 'Error: File not found: ...' (string-form tool content) | array_content, calls2, effort_default, tool_error |
| `syn-03-cjk-args-literal.json` | synthetic | run-1, first edit turn | CJK comment appended to the edit new_string (UTF-8 literal in the arguments string); CJK sentence appended to the user task | array_content, calls3, cjk_args, cjk_content, effort_default |
| `syn-04-cjk-args-escaped.json` | synthetic | run-2, first shell turn | command prefixed with echo of a CJK string and description set to CJK; the arguments string uses \uXXXX escapes; tool result updated to match | array_content, calls2, cjk_args, cjk_content, effort_default |
| `syn-05-emoji-args-literal.json` | synthetic | run-3, first shell turn | description gets an emoji outside the BMP (U+1F9EA) as UTF-8 literal; U+1F600 appended to the user task | array_content, calls2, effort_default, emoji_args, emoji_content |
| `syn-06-emoji-args-escaped.json` | synthetic | thinking run, up to the first edit turn | comment with U+1F680 U+1F600 appended to the first edit new_string; arguments string AND the file use \ud83d\ude80 style surrogate-pair escapes; U+1F600 added to the assistant ack | array_content, effort_default, emoji_args, emoji_content, reasoning |
| `syn-07-repeated-id-same-turn.json` | synthetic | run-1, first turn (three parallel calls) | second call and its result take the id of the first: one id on two calls and two results in one turn | array_content, calls3, effort_default, repeated_id |
| `syn-08-repeated-id-across-turns.json` | synthetic | thinking run, first 4 turns | the third turn's call and result reuse the id of the first turn's call (different tool name and result) | array_content, effort_default, reasoning, repeated_id |
| `syn-09-effort-none-plain.json` | synthetic | run-2, first 2 turns | reasoning_effort = none | array_content, calls2, effort_none |
| `syn-10-effort-none-reasoning.json` | synthetic | thinking run, first 3 turns | reasoning_effort = none; assistant turns carry reasoning_content | array_content, effort_none, reasoning |
| `syn-11-effort-low-plain.json` | synthetic | run-2, first 2 turns | reasoning_effort = low | array_content, calls2, effort_low |
| `syn-12-effort-low-reasoning.json` | synthetic | thinking run, first 3 turns | reasoning_effort = low; assistant turns carry reasoning_content | array_content, effort_low, reasoning |
| `syn-13-effort-medium-plain.json` | synthetic | run-2, first 2 turns | reasoning_effort = medium | array_content, calls2, effort_medium |
| `syn-14-effort-medium-reasoning.json` | synthetic | thinking run, first 3 turns | reasoning_effort = medium; assistant turns carry reasoning_content | array_content, effort_medium, reasoning |
| `syn-15-effort-high-plain.json` | synthetic | run-2, first 2 turns | reasoning_effort = high | array_content, calls2, effort_high |
| `syn-16-effort-high-reasoning.json` | synthetic | thinking run, first 3 turns | reasoning_effort = high; assistant turns carry reasoning_content | array_content, effort_high, reasoning |
| `syn-17-effort-xhigh-plain.json` | synthetic | run-2, first 2 turns | reasoning_effort = xhigh | array_content, calls2, effort_xhigh |
| `syn-18-effort-xhigh-reasoning.json` | synthetic | thinking run, first 3 turns | reasoning_effort = xhigh; assistant turns carry reasoning_content | array_content, effort_xhigh, reasoning |
| `syn-19-no-tools-empty-array.json` | synthetic | run-3 head (4 messages) | tools set to []; one assistant text turn and one user follow-up added | array_content, effort_default, no_tools |
| `syn-20-no-tools-key-absent.json` | synthetic | thinking-run head (4 messages) | tools key removed; an assistant text turn with reasoning_content added | array_content, effort_default, no_tools, reasoning |
| `syn-21-array-system-two-parts.json` | synthetic | run-3, first 2 turns | system content split into two text parts; the assistant ack turned into a one-part array | array_assistant, array_content, array_system, calls2, effort_default |
| `syn-22-array-system-assistant-user.json` | synthetic | run-2, first 2 turns | system content as a one-part array, assistant ack as a one-part array, user task split into two parts | array_assistant, array_content, array_system, calls2, effort_default |
| `syn-23-reasoning-every-turn.json` | synthetic | run-2, first 3 turns | reasoning_content added to every assistant turn | array_content, calls2, effort_default, reasoning |
| `syn-24-reasoning-sparse-and-text-turn.json` | synthetic | run-3, first 3 turns | reasoning_content on the first turn only (multi-line, quotes, tab), an empty one on the third, and a final text-only assistant turn with reasoning followed by a user turn | array_content, calls2, effort_default, reasoning |
| `syn-25-calls2-with-reasoning.json` | synthetic | thinking run, first 4 turns | turns 1 and 2 merged into one assistant turn with two tool calls (reasoning_content from turn 1 kept) | array_content, calls2, effort_default, reasoning |
| `syn-26-calls3-with-reasoning.json` | synthetic | thinking run, first 5 turns | turns 1 to 3 merged into one assistant turn with three tool calls (reasoning_content from turn 1 kept) | array_content, calls3, effort_default, reasoning |
| `syn-27-calls2-plain.json` | synthetic | run-3, first 3 turns | turns 2 and 3 (first run of two one-call turns) merged into one assistant turn with two tool calls | array_content, calls2, effort_default |
| `syn-28-calls3-plain.json` | synthetic | run-2, first 6 turns | three consecutive one-call turns merged into one assistant turn with three tool calls | array_content, calls2, calls3, effort_default |
| `syn-29-control-literals-in-content.json` | synthetic | run-2, first 2 turns | the user task and a tool result carry the literals <|end_message|>, <|message_model|> and <|content_text|>; they must tokenize as text | array_content, calls2, control_literals, effort_default |
| `syn-30-control-literals-in-args-reasoning-tools.json` | synthetic | thinking run, first 3 turns | reasoning_content, one tool argument string and the first tool's description carry control literals; they must tokenize as text | array_content, control_literals, effort_default, reasoning |

## Category counts

Computed from the files by the generator. `synthetic` counts the `syn-*` files alone.

| Category | Meaning | All | Synthetic |
|---|---|---|---|
| `reasoning` | reasoning_content on an assistant turn | 38 | 13 |
| `calls2` | two tool calls in one assistant turn | 29 | 17 |
| `calls3` | three tool calls in one assistant turn | 11 | 4 |
| `tool_error` | a tool result that is an error message | 2 | 2 |
| `cjk_args` | CJK characters in tool-call arguments | 2 | 2 |
| `emoji_args` | astral-plane emoji (surrogate pairs) in tool-call arguments | 2 | 2 |
| `cjk_content` | CJK characters in message content | 2 | 2 |
| `emoji_content` | astral-plane emoji in message content | 2 | 2 |
| `repeated_id` | a tool_call_id that appears on more than one call (residual ht6q S5) | 2 | 2 |
| `effort_none` | reasoning_effort = none | 2 | 2 |
| `effort_low` | reasoning_effort = low | 2 | 2 |
| `effort_medium` | reasoning_effort = medium | 2 | 2 |
| `effort_high` | reasoning_effort = high | 2 | 2 |
| `effort_xhigh` | reasoning_effort = xhigh | 2 | 2 |
| `effort_default` | reasoning_effort absent | 68 | 20 |
| `array_content` | a message whose content is an array of parts | 78 | 30 |
| `array_system` | system message content in array form | 2 | 2 |
| `array_assistant` | assistant message content in array form | 2 | 2 |
| `no_tools` | tools absent or empty | 2 | 2 |
| `control_literals` | a control-token literal such as <|end_message|> inside message text, tool arguments or a tool declaration | 2 | 2 |

Notes: `cjk_*`/`emoji_*` are computed on decoded strings, so a `\uXXXX` escape counts like the literal. `emoji_*` means a code point above U+FFFF (a surrogate pair in UTF-16). `syn-06-emoji-args-escaped` is written with `ensure_ascii`, so the file itself holds `\ud83d\ude80` escapes, and its arguments string carries them a second time. `tool_error` matches a tool result that starts with `Error` or has an `Error:` line other than the shell tool's `Error: (none)`. `cjk_content`/`emoji_content` skip the system message, which quotes a CJK example. `repeated_id` means two calls in one conversation share a `tool_call_id`.

## Reference render and token compare

The G1a harness (bead gj36.2.6) is three files: `tools/g1a_reference_render.py` (T through transformers), `examples/g1a_tokens.rs` (the Rust render, both texts tokenized, ids compared) and `tools/g1a_compare.sh` (runs both, exits non-zero on any FAIL). The gate run over the full set is a separate bead (gj36.2.9); the gate also re-runs on any GGUF change.

```
G1A_PYTHON=/Volumes/SanHell/tmp/g1a-venv/bin/python \
  tools/g1a_compare.sh -m <GGUF> --out <scratch dir> [FIXTURE...]
```

Model: `inkling-2-mini-gguf@23c938b0`, `/Volumes/SanHell/hf-cache/provenance/lmstudio-community__Inkling-2-Mini-GGUF/23c938b028945d4b0fa9f71fb603b5cd1a683e71/Inkling-2-Mini-Q4_K_M.gguf`, passed with `-m` to the Python and the Rust side. Both read only the GGUF header (T from the kv section; the vocab and merges for the tokenizer); neither loads an engine. T for this file is 6868 characters, sha256 `53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc`.

**Non-vacuity.** Before the full run the script renders `syn-19-no-tools-empty-array`, requires it to PASS against its own reference, changes one character of the last `<|content_text|>` body in a copy of that reference, and requires the compare to report `FAIL first_diff=<idx>`. Otherwise it exits 3 with "non-vacuity check failed".

**Reference render API** (transformers 5.24.1):

```python
from transformers.utils.chat_template_utils import render_jinja_template
rendered, generation_indices = render_jinja_template(
    conversations=[messages], tools=tools_or_None, chat_template=T,
    add_generation_prompt=False, reasoning_effort=...,   # reasoning_effort only when the fixture has it
)
text = rendered[0]
```

This is the Jinja environment `apply_chat_template` uses (`ImmutableSandboxedEnvironment`, `trim_blocks`, `lstrip_blocks`, the `AssistantTracker` extension that parses `{% generation %}`, and a `tojson` filter with `ensure_ascii=False`, `sort_keys` and `separators` honoured). No HF tokenizer is built.

Inputs differ from the raw fixture in two ways, both mirrored by the Rust request parser:

1. `tool_calls[].function.arguments` is a JSON string in an OpenAI body and T raises on a string, so every non-empty one is `json.loads`-ed into a dict before rendering.
2. A message key whose value is JSON `null` is dropped (what `apply_chat_template` does, and what the request parser does: null is absent).

**Rust side.** `examples/g1a_tokens.rs` renders through the path the server uses: `parse_chat_request` then `convert::render_prompt` (`render_input` + `render_chat`), not the test-only mapper in `tests/common`. A request needs `model`; the fixtures have none, so `"model":"inkling"` is spliced in as the first member (as `tests/openai_request_path.rs` does). Output is one line per fixture, `<fixture> PASS` or `<fixture> FAIL first_diff=<idx>` with both id windows, and a `SUMMARY pass=<n> fail=<n> hostile=<n>` line.

**Tokenization (RDR-017 decision 2026-11-28: message bodies are plain text).** `render::render_segments` returns the prompt as `Template` segments (text T emits; control literals parsed) and `Body` segments (content, reasoning, tool-result text, tool and message names, the JSON of arguments and of tool declarations; never parsed). The server's ids are `render::tokenize_segments`. This differs from llama.cpp, which parses control tokens in the whole prompt: a client that sends `<|end_message|>` as content gets text, not a control token. Transformers renders one string and cannot say which parts came from the messages, so the reference ids are the reference text cut at the Rust segment boundaries, which `g1a_tokens` allows only when the two texts are byte-equal. Because that makes the id comparison hold by construction, a fixture also has to meet two conditions to PASS: with no control literal in any message text, the segmented ids equal the reference text encoded whole with control tokens parsed (what this harness compared before the decision); with one (a "hostile" fixture, `control_literals` above) the segmented ids hold fewer control tokens than the whole-string encoding. The full run requires `hostile` of at least 1. The tokenizer behaviour on hostile text is tested against the real vocab in `tests/openai_tokenize.rs` (`INKLING_GGUF=<gguf> cargo test --release --test openai_tokenize -- --ignored`).

**Venv.** Throwaway, never committed:

```
python3 -m venv /Volumes/SanHell/tmp/g1a-venv
/Volumes/SanHell/tmp/g1a-venv/bin/pip install transformers jinja2     # no torch
```

Python 3.13.13 (Homebrew), `pip freeze`:

```
annotated-doc==0.0.7
annotated-types==0.8.0
anyio==4.16.0
click==8.5.1
filelock==4.3.2
fsspec==2026.9.0
h11==0.16.0
hf-xet==1.8.0
httpcore2==2.16.2
httpx2==2.16.2
huggingface_hub==2.5.0
idna==3.20
Jinja2==3.1.6
markdown-it-py==4.3.0
MarkupSafe==3.0.4
mdurl==0.1.2
numpy==2.5.5
packaging==26.4
pydantic==2.14.4
pydantic_core==2.50.5
Pygments==2.21.0
PyYAML==6.0.4
regex==2026.11.25
rich==15.0.0
safetensors==0.8.0
shellingham==1.5.4
tokenizers==0.23.3
tqdm==4.70.1
transformers==5.24.1
truststore==0.10.5
typer==0.29.3
typing-inspection==0.4.5
typing_extensions==4.16.0
```

Run the Python with `python -I`. transformers prints a "PyTorch was not found" notice; it is expected.
