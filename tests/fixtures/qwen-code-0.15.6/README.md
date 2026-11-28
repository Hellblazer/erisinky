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
message list; within a run, the message count grows by two per turn.

Scrub: the capturing user's home directory was replaced with `/Users/user`
and the data volume's name with `/Volumes/data` in all three files. Each file was then checked with
`grep -E 'sk-|Bearer|api_key'` and found clean.
