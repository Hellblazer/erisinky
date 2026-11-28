# qwen-code 0.15.6 request captures

Three multi-turn qwen-code sessions, captured on 2026-11-28 with a logging
pass-through proxy (stdlib only) between qwen-code 0.15.6 and the upstream
backend `coder-box` (Qwen3-Coder-Next UD-Q4_K_XL, llama.cpp b11541 on Vulkan).
Each line of a run file is one HTTP request as the client sent it:
`seq`, `ts`, `method`, `path`, and the parsed `body`. Response bodies are not
recorded; assistant turns appear in the messages of the next request.

The GET probes the proxy saw (`/v1/models`, `/health`) came from the supervisor's
health check and are left out of these files.

| File  | Task                                       | Main-loop requests |
|-------|--------------------------------------------|--------------------|
| run-1 | fix three broken functions in a small module (test after each) | 8  |
| run-2 | fix four broken functions in a small module (test after each)  | 10 |
| run-3 | fix one broken function                    | 4                  |

Every POST in these files carries the same 63-entry `tools` array, so no
side request (title, summary, next-speaker check) appears in this capture.
Every request has `stream: true`, `stream_options` and `max_tokens: 16384`
(no `max_completion_tokens`, no `reasoning_effort`). Each run starts a fresh
message list; within a run, the message count grows by two per turn (by more after a turn with parallel tool calls: run-2 and run-3 go 4, 7, 9, ...).

Scrub: the capturing user's home directory was replaced with `/Users/user`
and the data volume's name with `/Volumes/data` in all three files. Each file was then checked with
`grep -E 'sk-|Bearer|api_key'` and found clean.

## thinking/run-1.jsonl (thinking-capable backend, bead gj36.1.5)

One qwen-code 0.15.6 session of 26 main-loop requests against a thinking-capable
backend, captured 2026-11-28 for RDR-017 P0, so that the fixtures contain
`reasoning_content` on echoed assistant turns.

- Backend: `capture-proxy-thinking`, a temporary pinned entry (removed after the
  capture) pointing at the capture proxy. Upstream: llama-server from
  unslothai/llama.cpp b12651-mix-c7059d6 (manifest `llama.cpp@unsloth-b12651-mix-macos-arm64`),
  serving Inkling-2-Mini-UD-Q4_K_XL (manifest `inkling-2-mini-unsloth-gguf@45fd0876`)
  with the dspark Q8_0 draft (manifest `inkling-2-mini-unsloth-gguf@ea0c79b2`).
  Server flags: `--jinja --reasoning-format deepseek -c 131072 -np 1
  --spec-type draft-dspark --spec-draft-n-max 2 --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0`.
- `/no_think`: the supervisor adds the prefix to the first user message unless the
  call sets `thinking_mode` (`mcp-bridges/qwen-agent-server/src/session.ts`,
  `_mkUserMessage`). The capture passed `opts.thinking_mode: true` on the
  `qwen_oneshot` call. No code changed. This file has no `/no_think` in any request.
- Task: fix ten functions in a scratch module, one at a time, running the test
  suite after each edit. Three earlier attempts were discarded: the first was refused
  write authority and edited nothing (11 requests); the five-function and seven-function
  variants made 8 and 9 requests, short of the ten the capture needs.
- Requests: 26 POSTs, each with the 63-entry tools array, `stream: true`,
  `max_tokens: 16384`. Every request extends the previous one exactly (25 of 25).
- `reasoning_content`: present on 188 of the 351 assistant messages across the
  26 bodies. Each assistant turn that the server returned with reasoning is echoed
  with the same `reasoning_content` in every later request; no value changes on
  echo. Turns returned without reasoning carry no field. The first assistant turn
  carries none.
- Covered: array content (user context blocks), null assistant content on
  tool-call turns, reasoning_content on echoed turns. Parallel tool calls are
  present in run-1 to run-3 (3 distinct multi-call assistant turns, one per run, echoed in later requests) and absent from this run.
- Absent: tool-level error results (none appear in any run), response SSE (the
  proxy records request bodies only). Non-ASCII is present in the user context
  (box-drawing characters from a directory listing) and in assistant text (em
  dashes); tool results carry none.
- Side requests: none in three runs of 4-10 turns ending at session stop (run-1 to
  run-3). This 26-turn run, also ending at session stop, had none either. Every
  POST carries the full tool list.
- Scrub: as above, plus the capturing user's login name, which appears in `ls -la`
  output in tool results, was replaced with `user`. The leak grep prints nothing.
