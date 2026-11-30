# G1a template-parity fixtures

Conversation data for gate G1a of RDR-017: for each file, the token ids from the Rust renderer must equal the token ids from rendering the reference chat template and tokenizing. Files hold only `messages`, `tools` (absent or `[]` in the no-tools fixtures), an optional `reasoning_effort` and, in a few, `reasoning` (`reasoning.effort`); no expected token ids, so the set stays valid across GGUF changes. A request-path fixture is a body the HTTP layer accepts; the constructs it refuses are in the renderer-direct set below.

Regenerate with `python3 tools/make_g1a_fixtures.py` (standard library only, deterministic). The script rewrites every file here, computes the category table below from the file contents, and exits non-zero if a category has fewer than two fixtures, a file is not valid JSON, or a forbidden string (host, user and credential markers, listed in the script) appears.

## Files (129: 48 real, 81 synthetic)

`p0-*` files are the request bodies of `tests/fixtures/qwen-code-0.15.6/` (`run-1`, `run-2`, `run-3`, `thinking/run-1`), one file per request, with `messages`, `tools` and the reasoning fields kept verbatim and everything else (`model`, `stream`, `stream_options`, `max_tokens`) dropped. They carry the capture's 63-entry `tools` array. The captures hold no top-level `reasoning_effort`, so every real file counts as the default effort.

`syn-*` files are a prefix of the last body of one capture (so the earlier turns are real), with the edit named in the table. They carry only the three tools the conversation uses (`read_file`, `edit`, `run_shell_command`), in capture order, to keep the set small; the real files cover the full 63-tool declaration.

| File | Kind | Derived from | Edit | Categories |
|---|---|---|---|---|
| `p0-run1-req01.json` | real | run-1.jsonl request 1 | - | array_content, effort_default, number_schema |
| `p0-run1-req02.json` | real | run-1.jsonl request 2 | - | array_content, calls3, effort_default, empty_text_turn, number_schema |
| `p0-run1-req03.json` | real | run-1.jsonl request 3 | - | args_key_order, array_content, calls3, effort_default, empty_text_turn, number_schema |
| `p0-run1-req04.json` | real | run-1.jsonl request 4 | - | args_key_order, array_content, calls3, effort_default, empty_text_turn, number_schema |
| `p0-run1-req05.json` | real | run-1.jsonl request 5 | - | args_key_order, array_content, calls3, effort_default, empty_text_turn, number_schema |
| `p0-run1-req06.json` | real | run-1.jsonl request 6 | - | args_key_order, array_content, calls3, effort_default, empty_text_turn, number_schema |
| `p0-run1-req07.json` | real | run-1.jsonl request 7 | - | args_key_order, array_content, calls3, effort_default, empty_text_turn, number_schema |
| `p0-run1-req08.json` | real | run-1.jsonl request 8 | - | args_key_order, array_content, calls3, effort_default, empty_text_turn, number_schema |
| `p0-run2-req01.json` | real | run-2.jsonl request 1 | - | array_content, effort_default, number_schema |
| `p0-run2-req02.json` | real | run-2.jsonl request 2 | - | array_content, calls2, effort_default, empty_text_turn, number_schema |
| `p0-run2-req03.json` | real | run-2.jsonl request 3 | - | args_key_order, array_content, calls2, effort_default, empty_text_turn, number_schema |
| `p0-run2-req04.json` | real | run-2.jsonl request 4 | - | args_key_order, array_content, calls2, effort_default, empty_text_turn, number_schema |
| `p0-run2-req05.json` | real | run-2.jsonl request 5 | - | args_key_order, array_content, calls2, effort_default, empty_text_turn, number_schema |
| `p0-run2-req06.json` | real | run-2.jsonl request 6 | - | args_key_order, array_content, calls2, effort_default, empty_text_turn, number_schema |
| `p0-run2-req07.json` | real | run-2.jsonl request 7 | - | args_key_order, array_content, calls2, effort_default, empty_text_turn, number_schema |
| `p0-run2-req08.json` | real | run-2.jsonl request 8 | - | args_key_order, array_content, calls2, effort_default, empty_text_turn, number_schema |
| `p0-run2-req09.json` | real | run-2.jsonl request 9 | - | args_key_order, array_content, calls2, effort_default, empty_text_turn, number_schema |
| `p0-run2-req10.json` | real | run-2.jsonl request 10 | - | args_key_order, array_content, calls2, effort_default, empty_text_turn, number_schema |
| `p0-run3-req01.json` | real | run-3.jsonl request 1 | - | array_content, effort_default, number_schema |
| `p0-run3-req02.json` | real | run-3.jsonl request 2 | - | array_content, calls2, effort_default, empty_text_turn, number_schema |
| `p0-run3-req03.json` | real | run-3.jsonl request 3 | - | args_key_order, array_content, calls2, effort_default, empty_text_turn, number_schema |
| `p0-run3-req04.json` | real | run-3.jsonl request 4 | - | args_key_order, array_content, calls2, effort_default, empty_text_turn, number_schema |
| `p0-think-req01.json` | real | thinking/run-1.jsonl request 1 | - | array_content, effort_default, number_schema |
| `p0-think-req02.json` | real | thinking/run-1.jsonl request 2 | - | array_content, effort_default, empty_text_turn, number_schema, reasoning |
| `p0-think-req03.json` | real | thinking/run-1.jsonl request 3 | - | array_content, effort_default, empty_text_turn, number_schema, reasoning |
| `p0-think-req04.json` | real | thinking/run-1.jsonl request 4 | - | array_content, effort_default, empty_text_turn, number_schema, reasoning |
| `p0-think-req05.json` | real | thinking/run-1.jsonl request 5 | - | array_content, effort_default, empty_text_turn, number_schema, reasoning |
| `p0-think-req06.json` | real | thinking/run-1.jsonl request 6 | - | array_content, effort_default, empty_text_turn, number_schema, reasoning |
| `p0-think-req07.json` | real | thinking/run-1.jsonl request 7 | - | array_content, effort_default, empty_text_turn, number_schema, reasoning |
| `p0-think-req08.json` | real | thinking/run-1.jsonl request 8 | - | array_content, effort_default, empty_text_turn, number_schema, reasoning |
| `p0-think-req09.json` | real | thinking/run-1.jsonl request 9 | - | array_content, effort_default, empty_text_turn, number_schema, reasoning |
| `p0-think-req10.json` | real | thinking/run-1.jsonl request 10 | - | array_content, effort_default, empty_text_turn, number_schema, reasoning |
| `p0-think-req11.json` | real | thinking/run-1.jsonl request 11 | - | array_content, effort_default, empty_text_turn, number_schema, reasoning |
| `p0-think-req12.json` | real | thinking/run-1.jsonl request 12 | - | array_content, effort_default, empty_text_turn, number_schema, reasoning |
| `p0-think-req13.json` | real | thinking/run-1.jsonl request 13 | - | array_content, effort_default, empty_text_turn, number_schema, reasoning |
| `p0-think-req14.json` | real | thinking/run-1.jsonl request 14 | - | array_content, effort_default, empty_text_turn, number_schema, reasoning |
| `p0-think-req15.json` | real | thinking/run-1.jsonl request 15 | - | array_content, effort_default, empty_text_turn, number_schema, reasoning |
| `p0-think-req16.json` | real | thinking/run-1.jsonl request 16 | - | array_content, effort_default, empty_text_turn, number_schema, reasoning |
| `p0-think-req17.json` | real | thinking/run-1.jsonl request 17 | - | array_content, effort_default, empty_text_turn, number_schema, reasoning |
| `p0-think-req18.json` | real | thinking/run-1.jsonl request 18 | - | array_content, effort_default, empty_text_turn, number_schema, reasoning |
| `p0-think-req19.json` | real | thinking/run-1.jsonl request 19 | - | array_content, effort_default, empty_text_turn, number_schema, reasoning |
| `p0-think-req20.json` | real | thinking/run-1.jsonl request 20 | - | array_content, effort_default, empty_text_turn, number_schema, reasoning |
| `p0-think-req21.json` | real | thinking/run-1.jsonl request 21 | - | array_content, effort_default, empty_text_turn, number_schema, reasoning |
| `p0-think-req22.json` | real | thinking/run-1.jsonl request 22 | - | array_content, effort_default, empty_text_turn, number_schema, reasoning |
| `p0-think-req23.json` | real | thinking/run-1.jsonl request 23 | - | array_content, effort_default, empty_text_turn, number_schema, reasoning |
| `p0-think-req24.json` | real | thinking/run-1.jsonl request 24 | - | array_content, effort_default, empty_text_turn, number_schema, reasoning |
| `p0-think-req25.json` | real | thinking/run-1.jsonl request 25 | - | array_content, effort_default, empty_text_turn, number_schema, reasoning |
| `p0-think-req26.json` | real | thinking/run-1.jsonl request 26 | - | array_content, effort_default, empty_text_turn, number_schema, reasoning |
| `syn-01-tool-error-edit.json` | synthetic | run-2, first edit turn | tool result of the edit call replaced by an 'Error: Failed to edit' message | args_key_order, array_content, calls2, effort_default, empty_text_turn, tool_error |
| `syn-02-tool-error-read-missing.json` | synthetic | run-3, first read_file turn | read_file path changed to a missing file; its result is the string 'Error: File not found: ...' (string-form tool content) | array_content, calls2, effort_default, empty_text_turn, tool_error |
| `syn-03-cjk-args-literal.json` | synthetic | run-1, first edit turn | CJK comment appended to the edit new_string (UTF-8 literal in the arguments string); CJK sentence appended to the user task | args_key_order, array_content, calls3, cjk_args, cjk_content, effort_default, empty_text_turn |
| `syn-04-cjk-args-escaped.json` | synthetic | run-2, first shell turn | command prefixed with echo of a CJK string and description set to CJK; the arguments string uses \uXXXX escapes; tool result updated to match | array_content, calls2, cjk_args, cjk_content, effort_default, empty_text_turn |
| `syn-05-emoji-args-literal.json` | synthetic | run-3, first shell turn | description gets an emoji outside the BMP (U+1F9EA) as UTF-8 literal; U+1F600 appended to the user task | args_key_order, array_content, calls2, effort_default, emoji_args, emoji_content, empty_text_turn |
| `syn-06-emoji-args-escaped.json` | synthetic | thinking run, up to the first edit turn | comment with U+1F680 U+1F600 appended to the first edit new_string; arguments string AND the file use \ud83d\ude80 style surrogate-pair escapes; U+1F600 added to the assistant ack | array_content, effort_default, emoji_args, emoji_content, empty_text_turn, reasoning |
| `syn-07-repeated-id-same-turn.json` | synthetic | run-1, first turn (three parallel calls) | second call and its result take the id of the first: one id on two calls and two results in one turn | array_content, calls3, effort_default, empty_text_turn, repeated_id |
| `syn-08-repeated-id-across-turns.json` | synthetic | thinking run, first 4 turns | the third turn's call and result reuse the id of the first turn's call (different tool name and result) | array_content, effort_default, empty_text_turn, reasoning, repeated_id |
| `syn-09-effort-none-plain.json` | synthetic | run-2, first 2 turns | reasoning_effort = none | args_key_order, array_content, calls2, effort_none, empty_text_turn |
| `syn-10-effort-none-reasoning.json` | synthetic | thinking run, first 3 turns | reasoning_effort = none; assistant turns carry reasoning_content | array_content, effort_none, empty_text_turn, reasoning |
| `syn-11-effort-low-plain.json` | synthetic | run-2, first 2 turns | reasoning_effort = low | args_key_order, array_content, calls2, effort_low, empty_text_turn |
| `syn-12-effort-low-reasoning.json` | synthetic | thinking run, first 3 turns | reasoning_effort = low; assistant turns carry reasoning_content | array_content, effort_low, empty_text_turn, reasoning |
| `syn-13-effort-medium-plain.json` | synthetic | run-2, first 2 turns | reasoning_effort = medium | args_key_order, array_content, calls2, effort_medium, empty_text_turn |
| `syn-14-effort-medium-reasoning.json` | synthetic | thinking run, first 3 turns | reasoning_effort = medium; assistant turns carry reasoning_content | array_content, effort_medium, empty_text_turn, reasoning |
| `syn-15-effort-high-plain.json` | synthetic | run-2, first 2 turns | reasoning_effort = high | args_key_order, array_content, calls2, effort_high, empty_text_turn |
| `syn-16-effort-high-reasoning.json` | synthetic | thinking run, first 3 turns | reasoning_effort = high; assistant turns carry reasoning_content | array_content, effort_high, empty_text_turn, reasoning |
| `syn-17-effort-xhigh-plain.json` | synthetic | run-2, first 2 turns | reasoning_effort = xhigh | args_key_order, array_content, calls2, effort_xhigh, empty_text_turn |
| `syn-18-effort-xhigh-reasoning.json` | synthetic | thinking run, first 3 turns | reasoning_effort = xhigh; assistant turns carry reasoning_content | array_content, effort_xhigh, empty_text_turn, reasoning |
| `syn-19-no-tools-empty-array.json` | synthetic | run-3 head (4 messages) | tools set to []; one assistant text turn and one user follow-up added | array_content, effort_default, no_tools |
| `syn-20-no-tools-key-absent.json` | synthetic | thinking-run head (4 messages) | tools key removed; an assistant text turn with reasoning_content added | array_content, effort_default, no_tools, reasoning |
| `syn-21-array-system-two-parts.json` | synthetic | run-3, first 2 turns | system content split into two text parts; the assistant ack turned into a one-part array | args_key_order, array_assistant, array_content, array_system, calls2, effort_default, empty_text_turn |
| `syn-22-array-system-assistant-user.json` | synthetic | run-2, first 2 turns | system content as a one-part array, assistant ack as a one-part array, user task split into two parts | args_key_order, array_assistant, array_content, array_system, calls2, effort_default, empty_text_turn |
| `syn-23-reasoning-every-turn.json` | synthetic | run-2, first 3 turns | reasoning_content added to every assistant turn | args_key_order, array_content, calls2, effort_default, empty_text_turn, reasoning |
| `syn-24-reasoning-sparse-and-text-turn.json` | synthetic | run-3, first 3 turns | reasoning_content on the first turn only (multi-line, quotes, tab), an empty one on the third, and a final text-only assistant turn with reasoning followed by a user turn | args_key_order, array_content, calls2, effort_default, empty_text_turn, reasoning |
| `syn-25-calls2-with-reasoning.json` | synthetic | thinking run, first 4 turns | turns 1 and 2 merged into one assistant turn with two tool calls (reasoning_content from turn 1 kept) | array_content, calls2, effort_default, empty_text_turn, reasoning |
| `syn-26-calls3-with-reasoning.json` | synthetic | thinking run, first 5 turns | turns 1 to 3 merged into one assistant turn with three tool calls (reasoning_content from turn 1 kept) | array_content, calls3, effort_default, empty_text_turn, reasoning |
| `syn-27-calls2-plain.json` | synthetic | run-3, first 3 turns | turns 2 and 3 (first run of two one-call turns) merged into one assistant turn with two tool calls | args_key_order, array_content, calls2, effort_default, empty_text_turn |
| `syn-28-calls3-plain.json` | synthetic | run-2, first 6 turns | three consecutive one-call turns merged into one assistant turn with three tool calls | args_key_order, array_content, calls2, calls3, effort_default, empty_text_turn |
| `syn-29-control-literals-in-content.json` | synthetic | run-2, first 2 turns | the user task and a tool result carry the literals <|end_message|>, <|message_model|> and <|content_text|>; they must tokenize as text | args_key_order, array_content, calls2, control_literals, effort_default, empty_text_turn |
| `syn-30-control-literals-in-args-reasoning-tools.json` | synthetic | thinking run, first 3 turns | reasoning_content, one tool argument string and the first tool's description carry control literals; they must tokenize as text | array_content, control_literals, effort_default, empty_text_turn, reasoning |
| `syn-31-string-content-plain.json` | synthetic | hand-written | system, user and assistant content as plain strings; no tools | effort_default, no_tools, string_user |
| `syn-32-string-content-tool-roundtrip.json` | synthetic | hand-written | plain string content on every role, one call and its string result | effort_default, empty_text_turn, string_user |
| `syn-33-empty-text-assistant-alone.json` | synthetic | hand-written | an assistant turn with empty string content and one with null content, neither with calls or reasoning (the first renders an empty text block, the second only the end-of-sampling token) | effort_default, empty_text_turn, string_user |
| `syn-34-empty-text-with-calls-or-reasoning.json` | synthetic | hand-written | empty assistant text with calls (dropped) and with reasoning (dropped), an empty tool result and an empty user turn (both render an empty block), an empty reasoning_content | effort_default, empty_text_turn, reasoning, string_user |
| `syn-35-empty-text-part-user-assistant.json` | synthetic | hand-written | a user and an assistant message whose only part has empty text (an empty block each), and a user message with an empty parts array (no block) | array_assistant, array_content, effort_default, empty_text_part, no_tools, string_user |
| `syn-36-empty-text-part-between-parts.json` | synthetic | hand-written | an empty text part between two non-empty ones, and a tool result that is one empty part | array_content, effort_default, empty_text_part, empty_text_turn |
| `syn-37-args-empty-object.json` | synthetic | hand-written | a call whose arguments string is {} next to one with an argument | calls2, effort_default, empty_args, empty_text_turn, string_user |
| `syn-38-args-nested-mixed.json` | synthetic | hand-written | nested objects and arrays in arguments: member order below the top level is kept, only the top level is sorted | args_key_order, effort_default, empty_text_turn, nested_args, number_args, string_user |
| `syn-39-args-key-order-case-and-unicode.json` | synthetic | hand-written | top-level argument keys of mixed case, digits, underscore and a non-ASCII letter (code point order, case-sensitive); a repeated key keeps its first slot and last value | args_key_order, calls2, effort_default, empty_text_turn, string_user |
| `syn-40-args-bool-null-array-scalars.json` | synthetic | hand-written | booleans, null, a mixed array, an empty array and an empty object as argument values | args_key_order, effort_default, empty_text_turn, nested_args, string_user |
| `syn-41-tool-bare-form-mixed.json` | synthetic | hand-written | tools in the bare form ({name, description, parameters} at the top level) between a nested one | bare_tool, effort_default, string_user, tool_defaults |
| `syn-42-tool-bare-form-custom-type.json` | synthetic | hand-written | a bare tool and a nested tool whose outer type is custom (kept as given) | bare_tool, effort_default, string_user, tool_defaults |
| `syn-43-tool-defaults-missing-fields.json` | synthetic | hand-written | tools with no type, description or parameters, and with empty or null ones: description defaults to an empty string, parameters to {}, type to function | bare_tool, effort_default, string_user, tool_defaults |
| `syn-44-tool-defaults-falsy-values.json` | synthetic | hand-written | an empty outer type (defaults to function), array-valued parameters (kept, sorted inside) and a falsy numeric parameters value ({}) | bare_tool, effort_default, string_user, tool_defaults |
| `syn-45-effort-at-end-system-only.json` | synthetic | hand-written | only system messages, so the effort message is emitted last | effort_at_end, effort_default |
| `syn-46-effort-at-end-two-systems.json` | synthetic | hand-written | two system messages and reasoning_effort low, effort last | effort_at_end, effort_low, no_tools |
| `syn-47-system-after-user.json` | synthetic | hand-written | system messages after a user turn: the effort message goes before the first non-system message only | effort_default, no_tools, string_user, system_after_nonsystem |
| `syn-48-system-after-tool-turn.json` | synthetic | hand-written | a system message between a tool result and the next user turn | effort_default, empty_text_turn, string_user, system_after_nonsystem |
| `syn-49-effort-minimal-plain.json` | synthetic | hand-written | reasoning_effort = minimal | effort_minimal, no_tools, string_user |
| `syn-50-effort-minimal-reasoning.json` | synthetic | hand-written | reasoning_effort = minimal; an assistant turn carries reasoning_content | effort_minimal, no_tools, reasoning, string_user |
| `syn-51-effort-max-plain.json` | synthetic | hand-written | reasoning_effort = max | effort_max, no_tools, string_user |
| `syn-52-effort-max-reasoning.json` | synthetic | hand-written | reasoning_effort = max; an assistant turn carries reasoning_content | effort_max, no_tools, reasoning, string_user |
| `syn-53-effort-explicit-null.json` | synthetic | hand-written | reasoning_effort present and null: the default effort | effort_default, effort_null, no_tools, string_user |
| `syn-54-effort-null-falls-through-to-nested.json` | synthetic | hand-written | top-level reasoning_effort null and reasoning.effort low: low | effort_low, effort_nested, effort_null, no_tools, string_user |
| `syn-55-effort-nested-only.json` | synthetic | hand-written | reasoning.effort medium and no top-level reasoning_effort | effort_medium, effort_nested, no_tools, string_user |
| `syn-56-effort-top-level-wins-over-nested.json` | synthetic | hand-written | reasoning_effort high and reasoning.effort none: high | effort_high, effort_nested, no_tools, string_user |
| `syn-57-effort-trimmed-spaces.json` | synthetic | hand-written | reasoning_effort with spaces around the name | effort_low, effort_trimmed, no_tools, string_user |
| `syn-58-effort-trimmed-tab-newline.json` | synthetic | hand-written | reasoning_effort with a tab and a newline around the name | effort_medium, effort_trimmed, no_tools, reasoning, string_user |
| `syn-59-refused-effort-unknown-name.json` | synthetic | hand-written | reasoning_effort extreme: T raises 'Unknown reasoning_effort: extreme' | effort_extreme, no_tools, refused, string_user |
| `syn-60-refused-effort-unknown-name-with-spaces.json` | synthetic | hand-written | reasoning_effort ' bogus ': T raises with the untrimmed value in its message | effort_bogus, effort_trimmed, no_tools, refused, string_user |
| `syn-61-refused-assistant-name-mismatch.json` | synthetic | hand-written | an assistant name that differs from its tool call: T raises 'assistant name ... does not match its tool call ...' | effort_default, empty_text_turn, name_assistant, refused, string_user |
| `syn-62-name-assistant-text.json` | synthetic | hand-written | an assistant name appended to its header; a name on the system and the user message is ignored | effort_default, name_assistant, name_ignored, no_tools, string_user |
| `syn-63-name-assistant-matches-call.json` | synthetic | hand-written | an assistant name equal to its tool call name (accepted), and a tool result with an explicit name | effort_default, name_assistant, name_tool, string_user |
| `syn-64-name-tool-wins-over-call-id.json` | synthetic | hand-written | one tool result named explicitly beside one named by its call id; a non-string name on a user message is ignored | calls2, effort_default, empty_args, empty_text_turn, name_ignored, name_tool, string_user |
| `syn-65-repeated-id-same-name-same-turn.json` | synthetic | hand-written | two calls with one id and one tool name: the tool result header names it twice | calls2, effort_default, empty_text_turn, repeated_id, repeated_id_same_name, string_user |
| `syn-66-repeated-id-same-name-across-turns.json` | synthetic | hand-written | one id and one tool name on calls in two turns: both results name it twice | effort_default, empty_text_turn, repeated_id, repeated_id_same_name, string_user |
| `syn-67-tool-call-id-unmatched.json` | synthetic | hand-written | a tool result whose id matches no call: empty name suffix | effort_default, empty_text_turn, string_user, tool_id_unmatched |
| `syn-68-tool-call-id-empty-string.json` | synthetic | hand-written | a tool result with an empty tool_call_id | effort_default, empty_text_turn, string_user, tool_id_unmatched |
| `syn-69-tool-call-id-missing.json` | synthetic | hand-written | a tool message with no tool_call_id and no name | effort_default, no_tools, string_user, tool_id_missing |
| `syn-70-tool-call-id-null-array-content.json` | synthetic | hand-written | a tool message with a null tool_call_id and two text parts | array_content, effort_default, no_tools, string_user, tool_id_missing |
| `syn-71-reasoning-alias-on-text-turn.json` | synthetic | hand-written | the `reasoning` field on an assistant turn, read as reasoning_content | effort_default, no_tools, reasoning_alias, string_user |
| `syn-72-reasoning-alias-with-calls.json` | synthetic | hand-written | `reasoning` beside a null reasoning_content, then both present: reasoning_content wins | effort_default, empty_text_turn, reasoning, reasoning_alias, string_user |
| `syn-73-numbers-args-lexemes.json` | synthetic | hand-written | argument numbers: float lexemes stay floats (1.0, 1e2 -> 100.0, -0.0, 1e+16), ints stay exact at any size, -0 is 0 | effort_default, empty_text_turn, nested_args, number_args, string_user |
| `syn-74-numbers-args-id-and-ratio.json` | synthetic | hand-written | a 64-bit id above 2^53, an int below i64, a float ratio and a 20-digit int in an array | args_key_order, calls2, effort_default, empty_text_turn, nested_args, number_args, string_user |
| `syn-75-numbers-tool-schema-floats.json` | synthetic | hand-written | number lexemes in a tool schema: 1.0 stays 1.0, 1e2 prints as 100.0, ints stay ints | effort_default, number_schema, string_user |
| `syn-76-numbers-tool-schema-large-and-overflow.json` | synthetic | hand-written | an int above 2^53, -0.0, 1e16, a 21-digit int, and floats that overflow (Infinity, -Infinity as json.dumps writes them) | effort_default, number_schema, string_user |
| `syn-77-args-empty-string.json` | synthetic | hand-written | a call whose arguments string is empty: T reads it as {} (a falsy value is replaced) | calls2, effort_default, empty_args, empty_text_turn, string_user |
| `syn-78-effort-trimmed-separator-controls.json` | synthetic | hand-written | reasoning_effort with U+001F and U+001C around the name: Python's strip() removes them, Rust's trim() does not | effort_low, effort_trimmed, no_tools, string_user |
| `syn-79-name-assistant-empty-with-call.json` | synthetic | hand-written | an assistant name that is an empty string, on a turn with a tool call (not a mismatch: T:103 sees a falsy name) and on a text turn (no name in the header) | effort_default, empty_text_turn, string_user |
| `syn-80-name-tool-empty-falls-to-call-id.json` | synthetic | hand-written | a tool result with an empty-string name: T:52 is falsy, so the header is named by its call id | effort_default, empty_text_turn, string_user |
| `syn-81-tool-call-id-empty-matches-empty-call-id.json` | synthetic | hand-written | a call id of "" and a tool result whose tool_call_id is "": T:54 is falsy for the id, so the result header carries no name | effort_default, empty_text_turn, string_user, tool_id_unmatched |

## Category counts

Computed from the files by the generator. `synthetic` counts the `syn-*` files alone.

| Category | Meaning | All | Synthetic |
|---|---|---|---|
| `reasoning` | reasoning_content on an assistant turn | 43 | 18 |
| `calls2` | two tool calls in one assistant turn | 35 | 23 |
| `calls3` | three tool calls in one assistant turn | 11 | 4 |
| `tool_error` | a tool result that is an error message | 2 | 2 |
| `cjk_args` | CJK characters in tool-call arguments | 2 | 2 |
| `emoji_args` | astral-plane emoji (surrogate pairs) in tool-call arguments | 2 | 2 |
| `cjk_content` | CJK characters in message content | 2 | 2 |
| `emoji_content` | astral-plane emoji in message content | 2 | 2 |
| `repeated_id` | a tool_call_id that appears on more than one call (residual ht6q S5) | 4 | 4 |
| `effort_none` | reasoning_effort = none | 2 | 2 |
| `effort_low` | reasoning_effort = low | 6 | 6 |
| `effort_medium` | reasoning_effort = medium | 4 | 4 |
| `effort_high` | reasoning_effort = high | 3 | 3 |
| `effort_xhigh` | reasoning_effort = xhigh | 2 | 2 |
| `effort_default` | reasoning_effort absent | 106 | 58 |
| `array_content` | a message whose content is an array of parts | 81 | 33 |
| `array_system` | system message content in array form | 2 | 2 |
| `array_assistant` | assistant message content in array form | 3 | 3 |
| `no_tools` | tools absent or empty | 23 | 23 |
| `control_literals` | a control-token literal such as <|end_message|> inside message text, tool arguments or a tool declaration | 2 | 2 |
| `string_user` | a user message whose content is a plain string | 48 | 48 |
| `empty_text_turn` | an assistant, tool or user message with empty or null content (T:75 branches) | 94 | 50 |
| `empty_text_part` | a text part with empty text, or an empty parts array | 2 | 2 |
| `empty_args` | a tool call whose arguments are {} | 3 | 3 |
| `nested_args` | arguments with nested objects or arrays, booleans, null, empty containers | 4 | 4 |
| `args_key_order` | top-level argument keys whose code point order differs from insertion order (case, digits, non-ASCII) | 35 | 19 |
| `bare_tool` | a tool declared in the bare form (name, description, parameters at the top level) | 4 | 4 |
| `tool_defaults` | a tool with no or empty type, description or parameters | 4 | 4 |
| `effort_at_end` | only system messages, so the effort message is last | 2 | 2 |
| `system_after_nonsystem` | a system message after a non-system one | 2 | 2 |
| `effort_minimal` | reasoning_effort = minimal | 2 | 2 |
| `effort_max` | reasoning_effort = max | 2 | 2 |
| `effort_null` | reasoning_effort present and null | 2 | 2 |
| `effort_nested` | reasoning.effort | 3 | 3 |
| `effort_trimmed` | a reasoning_effort name with whitespace around it | 4 | 4 |
| `name_assistant` | a name on an assistant message | 3 | 3 |
| `name_tool` | a name on a tool message | 2 | 2 |
| `name_ignored` | a name on a user or system message (T ignores it) | 2 | 2 |
| `repeated_id_same_name` | one tool_call_id on two calls with the same tool name | 2 | 2 |
| `tool_id_unmatched` | a tool result whose id matches no call, or is empty | 3 | 3 |
| `tool_id_missing` | a tool message with no or null tool_call_id | 2 | 2 |
| `reasoning_alias` | the `reasoning` field used for an assistant turn's reasoning | 2 | 2 |
| `number_args` | float, exponent, large-int or negative-zero lexemes in tool-call arguments | 3 | 3 |
| `number_schema` | float, exponent, large-int or overflowing lexemes in a tool schema | 50 | 2 |
| `refused` | T refuses the conversation (raise_exception); the reference is its message | 3 | 3 |

Notes: `cjk_*`/`emoji_*` are computed on decoded strings, so a `\uXXXX` escape counts like the literal. `emoji_*` means a code point above U+FFFF (a surrogate pair in UTF-16). `syn-06-emoji-args-escaped` is written with `ensure_ascii`, so the file itself holds `\ud83d\ude80` escapes, and its arguments string carries them a second time. `tool_error` matches a tool result that starts with `Error` or has an `Error:` line other than the shell tool's `Error: (none)`. `cjk_content`/`emoji_content` skip the system message, which quotes a CJK example. `repeated_id` means two calls in one conversation share a `tool_call_id`.

## Renderer-direct set (26, `tests/fixtures/g1a-direct/`)

T constructs no HTTP body reaches, because the request layer refuses them: image and audio parts, bare-string and untyped parts, numeric `reasoning_effort`, `arguments` given as an object or as a falsy value, and a call with no id. They go through `tests/common`'s reference mapper straight to `render_segments` (`g1a_tokens --mode direct`, `g1a_compare.sh --mode direct`). A name containing `refused` is a conversation T raises on: the reference is T's message and the Rust side must refuse with the same one.

| File | Derived from | Edit | Categories |
|---|---|---|---|
| `dir-01-image-parts-user.json` | hand-written | a user message with image_url, input_image and image parts between text, and a plain turn after | image_part |
| `dir-02-image-part-tool-result.json` | hand-written | an image part and a text part in a tool result | image_part |
| `dir-03-string-parts-and-untyped.json` | hand-written | bare-string, untyped, input_text and typed parts, a text part with no text and one with a non-string text (an empty block each) | string_part, untyped_part |
| `dir-04-string-parts-assistant-and-system.json` | hand-written | bare-string and untyped parts in a system message and an assistant message that also carries a call | string_part, untyped_part |
| `dir-05-effort-numeric-half.json` | hand-written | numeric reasoning_effort 0.5: printed as Python's float repr | effort_numeric |
| `dir-06-effort-numeric-top.json` | hand-written | numeric reasoning_effort 0.99: printed as Python's float repr | effort_numeric |
| `dir-07-effort-numeric-tiny.json` | hand-written | numeric reasoning_effort 1e-05: printed as Python's float repr | effort_numeric |
| `dir-08-effort-numeric-sum.json` | hand-written | numeric reasoning_effort 0.30000000000000004: printed as Python's float repr | effort_numeric |
| `dir-09-effort-numeric-zero-int.json` | hand-written | numeric reasoning_effort 0 (an int): prints 0 | effort_numeric |
| `dir-10-effort-numeric-negative-zero.json` | hand-written | numeric reasoning_effort -0.0: prints 0 | effort_numeric |
| `dir-11-args-object-not-string.json` | hand-written | arguments given as a JSON object: top-level keys sorted, nested order kept | args_object |
| `dir-12-args-object-large-ints.json` | hand-written | arguments given as an object holding a 64-bit int and an exponent float | args_object |
| `dir-13-args-falsy-forms.json` | hand-written | arguments null, 0, false, [], an empty string and {}: each renders as {} | args_falsy |
| `dir-14-call-without-id.json` | hand-written | calls with no id and a null id: no name reaches a tool result header | call_no_id |
| `dir-15-refused-audio-part.json` | hand-written | an audio part: T raises 'Inkling 2 does not accept audio input' | refused, untyped_part |
| `dir-16-refused-audio-url-part.json` | hand-written | an audio_url part after a text part | refused, untyped_part |
| `dir-17-refused-image-in-assistant.json` | hand-written | an image part on an assistant message: only user and tool messages may carry one | image_part, refused |
| `dir-18-refused-image-in-system.json` | hand-written | an image part on a system message | image_part, refused |
| `dir-19-refused-unsupported-part-type.json` | hand-written | a part of type video: T raises 'Unsupported content part type: video' | refused, untyped_part |
| `dir-20-refused-effort-numeric-too-high.json` | hand-written | numeric reasoning_effort 1.0 is above 0.99 | effort_numeric, refused |
| `dir-21-refused-effort-numeric-negative.json` | hand-written | numeric reasoning_effort -0.1 is below 0 | effort_numeric, refused |
| `dir-22-refused-args-array.json` | hand-written | arguments given as a non-empty array: T raises 'tool call arguments must be an object' | refused |
| `dir-23-refused-args-number.json` | hand-written | arguments given as the number 5 | refused |
| `dir-24-refused-args-blank-string.json` | hand-written | arguments given as a blank, non-empty string: T raises (a string is refused before it is parsed) | refused |
| `dir-25-args-null-call-without-id.json` | hand-written | a call with no id and null arguments, and its result with no tool_call_id: {} arguments, an empty result header | args_falsy, call_no_id |
| `dir-26-args-false-call-with-null-id.json` | hand-written | false arguments on a call with a null id, 0 on a call with an id, and a result named explicitly with no tool_call_id | args_falsy, call_no_id |

| Category | Meaning | Fixtures |
|---|---|---|
| `image_part` | an image part (image, input_image, image_url) on a user or tool message | 4 |
| `string_part` | a part that is a bare string | 2 |
| `untyped_part` | a part with no type, or a text part with no or a non-string text | 5 |
| `effort_numeric` | reasoning_effort given as a number | 8 |
| `args_object` | tool-call arguments given as an object, not a JSON string | 2 |
| `args_falsy` | tool-call arguments that are null, 0, false, [] or an empty string | 3 |
| `call_no_id` | a tool call with no id | 3 |
| `refused` | T refuses the conversation (raise_exception); the reference is its message | 10 |

## Reference render and token compare

The G1a harness (bead gj36.2.6) is three files: `tools/g1a_reference_render.py` (T through transformers), `examples/g1a_tokens.rs` (the Rust render, both texts tokenized, ids compared) and `tools/g1a_compare.sh` (runs both, exits non-zero on any FAIL). The gate run over the full set is a separate bead (gj36.2.9); the gate also re-runs on any GGUF change.

```
G1A_PYTHON=/Volumes/SanHell/tmp/g1a-venv/bin/python \
  tools/g1a_compare.sh -m <GGUF> --out <scratch dir> [--mode request|direct|both] [FIXTURE...]
```

`--mode request` (default) runs `tests/fixtures/g1a` through the request path; `--mode direct` runs `tests/fixtures/g1a-direct` through the reference mapper straight to the renderer, for the constructs the request layer refuses; `--mode both` runs the two in turn (under `<scratch dir>/request` and `/direct`) and fails if either fails. Each mode has its own non-vacuity check (`syn-19-no-tools-empty-array`, `dir-01-image-parts-user`). A fixture whose name contains `refused` is a conversation T raises on: the reference is T's message (`<fixture>.err`) and the Rust side must refuse with the same message; a full run must have compared at least one refusal, and a request-mode run at least one fixture with a control literal in message text.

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

Inputs differ from the raw fixture in four ways, all mirrored by the Rust request parser:

1. `tool_calls[].function.arguments` is a JSON string in an OpenAI body and T raises on a string, so every non-blank one is `json.loads`-ed into a dict before rendering (a request-path `""` stays as it is: T reads it as `{}`).
2. A message key whose value is JSON `null` is dropped (what `apply_chat_template` does, and what the request parser does: null is absent).
3. An assistant message's `reasoning` becomes its `reasoning_content` when it has no non-null `reasoning_content` (T reads only `reasoning_content`).
4. A null or absent top-level `reasoning_effort` falls back to `reasoning.effort` when that is a non-null string.

**Rust side.** `examples/g1a_tokens.rs` renders through the path the server uses: `parse_chat_request` then `convert::render_prompt` (`render_input` + `render_chat`), not the test-only mapper in `tests/common`. A request needs `model`; the fixtures have none, so `"model":"inkling"` is spliced in as the first member (as `tests/openai_request_path.rs` does). Output is one line per fixture, `<fixture> PASS` or `<fixture> FAIL first_diff=<idx>` with both id windows, and a `SUMMARY pass=<n> fail=<n> hostile=<n>` line.

**Tokenization (RDR-017 decision 2026-11-28: message bodies are plain text).** `render::render_segments` returns the prompt as `Template` segments (text T emits; control literals parsed) and `Body` segments (content, reasoning, tool-result text, tool and message names, the JSON of arguments and of tool declarations; never parsed). The server's ids are `render::tokenize_segments`. This differs from llama.cpp, which parses control tokens in the whole prompt: a client that sends `<|end_message|>` as content gets text, not a control token. Transformers renders one string and cannot say which parts came from the messages, so the reference ids are the reference text cut at the Rust segment boundaries, which `g1a_tokens` allows only when the two texts are byte-equal. Because that makes the id comparison hold by construction, a fixture also has to meet two conditions to PASS: with no control literal in any message text, the segmented ids equal the reference text encoded whole with control tokens parsed (what this harness compared before the decision); with one (a "hostile" fixture, `control_literals` above) the segmented ids hold exactly the whole-string encoding's control tokens less the ones the fixture's own strings plant, counted from the fixture JSON and not from the render (so a mis-segmentation shows even when other bodies are defused); a hostile fixture is written so that each planted string reaches the prompt once. The full run requires `hostile` of at least 1. The tokenizer behaviour on hostile text is tested against the real vocab in `tests/openai_tokenize.rs` (`INKLING_GGUF=<gguf> cargo test --release --test openai_tokenize -- --ignored`).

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
