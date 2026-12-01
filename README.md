# phlegethon

A Rust and hand-fused Metal inference engine for Thinking Machines' Inkling 2 Mini (`inkling2_loop`, 26.4B total, 3.4B active, MoE) on Apple Silicon. It reads GGUF weights directly with a zero-copy `mmap`, and it adds an OpenAI-compatible server (`serve-openai`) on top of the engine so other tools can use the model over HTTP.

This is a fork of [Eriskii/erisinky](https://github.com/Eriskii/erisinky). The engine, the Metal kernels, the KV cache work and the original README are Eris's; Copyright (C) 2026 Eris (upstream work). Changes in this fork: Copyright (C) 2026 Hal Hildebrand. Both under GPL-3.0-or-later; see [LICENSE](LICENSE) and [NOTICE](NOTICE). The fork point is upstream commit `4be5bed`. A fresh clone has no `upstream` remote; to follow upstream, add one pointing at `https://github.com/Eriskii/erisinky`. Upstream called the repository `erisinky` and the crate and binary `inkling`. Here the repository, crate, library and binary are `phlegethon`. Phlegethon is the river of fire in Hades, which is as much of the myth as this project needs. The model keeps its own name: Inkling 2 Mini, the `inkling2_loop` architecture, the `INKLING_*` and `INK_*` environment variables, and the `.ikv` file format all stay as they were.

## What this fork adds

- `serve-openai`: an OpenAI-compatible `/v1/chat/completions` server over the real engine. It renders the GGUF's chat template in Rust, parses the generated tokens into reasoning, content and tool calls, streams over SSE, and cancels a request when the client leaves. It also serves `/health`, `/v1/models` and `/props`.
- Prefix reuse for that server: two checkpoints per context, parked contexts held in host memory so interleaved sessions each prefill only their new suffix, and a pinned snapshot at the end of the tool declaration. A prefill can be cancelled between chunks.
- A refusal, at launch, of a GGUF whose chat template is not the one the renderer was validated against.
- Parity harnesses: G1a (template render against a reference), G1b (fp16 tensor prefill against the fallback prefill and against llama.cpp), G1c (prefix-reuse exactness, with a control for each arm). Their recorded results are in `ref/`.
- Weights split across Metal buffers no larger than `maxBufferLength`; Metal command-buffer status checked, with working-set warnings; support for the Apple7-9 pair accumulator layout of the fp16 prefill, which is what an M4 Max runs; `binv`, a batch-invariance check.
- Test and lint structure: two integration binaries (no model, and every test that loads the GGUF), one source-scan lint file, and a clippy ban on the raw command-buffer wait.
- Rust toolchain pinned to 1.95.0.

The server is used from [Hellblazer/qwen-coprocessor-stack](https://github.com/Hellblazer/qwen-coprocessor-stack), which health-probes it and routes to it like any other OpenAI-compatible backend.

## Relation to lethe

[Hellblazer/lethe](https://github.com/Hellblazer/lethe) (a fork of [Eriskii/inkling-ikv](https://github.com/Eriskii/inkling-ikv)) is the `.ikv` cartridge tool and agent TUI. It depends on this crate as a path dependency, `../phlegethon`, so check the two out side by side. Upstream's advice for its `tui` options, kept as upstream's and not re-measured: `--pool-bits 4` (a 3-bit live pool under mounted `.ikv` cartridges quantizes the values twice); `--kv-bits 4` for the on-disk cartridge codec for code and entity-heavy search, `3` where disk matters more than verbatim recall, `16` for a bit-exact reference; `--seam 0`.

## Build

Requires macOS on Apple Silicon with Metal 4. The M5 neural accelerators are used for prefill GEMMs and prefill attention when present; on earlier chips the fp16 tensor prefill uses the pair accumulator layout (`INK_NO_HGEMM=1` selects the fallback prefill).

```sh
cargo +1.95.0 build --release --locked
cargo +1.95.0 build --release --locked --manifest-path ../lethe/Cargo.toml   # optional, the .ikv tool
```

The model is `Inkling-2-Mini-Q4_K_M.gguf`, about 16.3 GiB resident. Run one engine process at a time.

## Download a release

Each [release](https://github.com/Hellblazer/phlegethon/releases) has three files:

| File | What it is |
|---|---|
| `phlegethon` | The binary, for Apple Silicon. CI builds it on a Mac mini from the tagged commit. |
| `SHA256SUMS` | The sha256 of the binary. |
| `build-facts.json` | The commit, the Rust toolchain and the build flags. |

The binary needs the same system as a source build: macOS on Apple Silicon with Metal 4.

1. Download the three files into one directory.
2. Check the hash. The command must print `phlegethon: OK`.
   ```sh
   shasum -a 256 -c SHA256SUMS
   ```
3. The binary is not signed with an Apple Developer ID and is not notarized, so macOS blocks it after a browser download. Remove the download flag and make the file executable:
   ```sh
   xattr -d com.apple.quarantine phlegethon
   chmod +x phlegethon
   ```
4. Get the model. The release does not contain it. Download `Inkling-2-Mini-Q4_K_M.gguf` from [lmstudio-community/Inkling-2-Mini-GGUF](https://huggingface.co/lmstudio-community/Inkling-2-Mini-GGUF/tree/23c938b028945d4b0fa9f71fb603b5cd1a683e71). This is the file and revision that qwen-coprocessor-stack serves. `serve-openai` refuses a GGUF whose chat template is not the one its renderer was checked against.
5. Start the server, as in [Run](#run):
   ```sh
   ./phlegethon serve-openai -m /path/to/Inkling-2-Mini-Q4_K_M.gguf -c 131072 --port 8086
   ```

If launchd or another background job starts `phlegethon` and the model is on an external disk, give the binary Full Disk Access first (System Settings, Privacy & Security, Full Disk Access). Without it, the first read of the model can wait without an error. macOS records the grant against the binary's path, so a copy in a new place needs its own grant.

## Run

```sh
./target/release/phlegethon chat                              # multi-turn chat
./target/release/phlegethon run -p "Explain NoPE" --effort low
./target/release/phlegethon run -f prompt.txt --greedy        # GPU-pipelined greedy decode
./target/release/phlegethon bench -f prompt.txt -n 256        # prefill and decode throughput

# OpenAI-compatible server; --port 0 picks a free port and prints it
./target/release/phlegethon serve-openai -m /path/to/Inkling-2-Mini-Q4_K_M.gguf -c 131072 --port 8086
curl http://127.0.0.1:8086/health

# batch generation
./target/release/phlegethon batch -b 32 -p "Write a haiku." --shared
./target/release/phlegethon bench-batch -b 1,8,32,64 --shared

# long context and KV-sharing experiments (upstream's)
./target/release/phlegethon bench-256k -b 64 -c 262144 --kv-bits 4 --topk-pages 64
./target/release/phlegethon needle-10m --subtest 1m
./target/release/phlegethon kv-share-probe -n 32
./target/release/phlegethon kv-probe -n 24

# logit parity against llama.cpp (tools/ref_logits.cpp)
./target/release/phlegethon check --ref <dump>
./target/release/phlegethon check-batch --ref <dump>
./target/release/phlegethon binv --ref <dump>

# multi-stream and dual-persona servers (upstream's)
./target/release/phlegethon serve --adapter path/to/adapter.imsa --port 8765
```

`serve-openai` refuses the run-only flags (`--temp`, `--top-p`, `--top-k`, `-n`, `--system`, `-p`), because each request carries its own. It binds 127.0.0.1 by default and has no authentication; any other `--host` prints a warning. `phlegethon --help` lists every command and option.

### Core options

| Option | Description |
|---|---|
| `-m, --model PATH` | GGUF model path (default: LM Studio's `Inkling-2-Mini-Q4_K_M.gguf`) |
| `-p, --prompt TEXT` / `-f FILE` | Prompt text or file (`run`, `bench`, `batch`) |
| `--prompts FILE` | One prompt per line for `batch` and `bench-batch` |
| `-b, --batch N` | Batch size or comma-separated sweep |
| `--shared` / `--independent` | Shared-prefix cascade attention or independent KV caches |
| `-n N` | Max generated tokens (default 2048, `bench` 128) |
| `-c, --ctx N` | Context length (default 16384; `serve-openai` 131072; `bench-256k` at least 262144) |
| `--effort LEVEL` | `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, or `0..0.99` |
| `--temp` / `--top-p` / `--top-k` / `--seed` | Sampling (defaults 1.0, 0.95, 64; `--temp 0` or `--greedy` is GPU-pipelined) |
| `--kv-bits 3\|4` / `--topk-pages N` | `Kv256kPool` quantization and far-page count |
| `--kv8` / `--kv-disk` | Older dense cache modes: 8-bit KV (approximate) or exact fp16 with the older half on SSD |
| `--park-bytes N` / `--no-pin-head` | `serve-openai` parked-context budget (default 4 GiB) and pinned tool-declaration snapshot |
| `--max-mem GB` | Cap on batch working GPU memory |

Environment: `INK_CHUNK=N` (max prefill batch, default 4096), `INK_NO_HGEMM=1` (disable the register-epilogue tensor GEMM), `INK_NO_TENSOR=1` (simdgroup matrices instead of neural accelerators).

## The two levers (upstream's design)

Inkling 2 Mini has no RoPE on its 8 global full-attention layers and a 1,024-token sliding window on the other 40. Two techniques sit on top of the dense engine:

1. Pre-processed `.ikv` files (lethe). Files are compiled offline into content-hashed, 4 KiB-aligned KV cartridges, and the harness stitches the stored global KV into live context at any offset with no RoPE re-rotation, which is where upstream reports file ingestion 14x to 99x faster than prefilling the same text.
2. Live cache compression and sparse paging (`src/kv256k.rs`). Global KV is compressed with Walsh-Hadamard rotated quantization (`WHT-KV4`, `WHT-K3V2`), cold pages are tiered to NVMe with `F_NOCACHE`, and a per-token `WHT-2bit-sketch` Top-K selects which pages to read.

The write-up, with diagrams, is Eris's: [eriskii.net/research/inkling-ikv](https://eriskii.net/research/inkling-ikv), and `docs/technical_report.html` in this repository, which keeps upstream's names.

Settings upstream found worth knowing, kept here as upstream's advice and not re-measured:

- Pages: 64-token pages (Top-K 128) through 256K context; 128-token pages above that.
- Sampling: Inkling's own `--temp 1.0 --top-p 0.95 --top-k 64` for agent loops. `--greedy` is for deterministic checks and throughput runs.
- Dense FP16 is the faster choice for short sessions with nothing cached; sparse paging pays off past roughly 70K to 100K tokens or once `.ikv` cartridges are warm.

## Measurements

Ours, with `Inkling-2-Mini-Q4_K_M.gguf` (sha256 `dac3702a…`) and phlegethon `f9819cb`, on two Macs: an M4 Max with 128 GB and an M5 Pro with 24 GB. Each number is the median of 3 runs of `tools/perf-record.sh`. The raw logs, the commands and the machine facts are in `perf/results/`.

The two Macs differ in memory as well as chip, and that changes the numbers. The weights take 16.3 GB. On a 24 GB Mac the GPU can use about 17.8 GB by default, so the 28,563-token prompt does not fit until the limit is raised (`sudo sysctl iogpu.wired_limit_mb=20480`); it stops with a Metal out-of-memory error rather than giving wrong output. The M5 Pro numbers below were taken with the limit at 20480. Read the columns as two machines, not as M4 against M5.

| Measurement | M4 Max, 128 GB | M5 Pro, 24 GB |
|---|---:|---:|
| Prefill, 2,394-token prompt (`ref/long_prompt.txt`) | 1,325 tok/s | 1,923 tok/s |
| Decode after that prompt | 79.1 tok/s | 60.6 tok/s |
| Prefill, 28,563-token prompt | 1,078 tok/s | 1,631 tok/s |
| Decode after that prompt | 60.3 tok/s | 49.4 tok/s |
| `bench-batch --shared`, 8 answers at once, total | M5 only | 203.5 tok/s |
| `bench-batch --shared`, 1 answer | M5 only | 30.5 tok/s |

Decode depends mostly on memory bandwidth, and the M4 Max has more. Prefill on the M5 Pro uses its neural accelerators. The batched engine needs the M5 fp16 tensor path.

To measure your own Mac: build, then run `tools/perf-record.sh -m <path to the GGUF>`. It changes no system setting, refuses a raised GPU memory limit unless `--allow-raised-wired-limit` is given (and then records it), and records an out-of-memory run as a result.

Correctness records are in `ref/`: G1b compares next-token choices with `llama.cpp` on five prompts and a 28K-token prompt (`ref/g1b/RESULT-2026-11-30.txt`), and G1c checks prefix reuse against a full prefill (`ref/g1c/RESULT-2026-11-30.txt`).

Upstream reports 63 tok/s decode and 2,200 tok/s prefill on a 48 GB M5 Pro, and LM Studio at 33.1 tok/s decode on the same machine. The rest of upstream's results (64 concurrent 256K streams, a 10-million-token needle test) are in `docs/technical_report.html`.

## Tests

Two integration test binaries: `tests/default` (no model, no Metal) and `tests/model` (every test that loads the GGUF or its vocabulary; all ignored). Shared helpers are in `tests/common`.

```sh
cargo +1.95.0 test --release --locked      # the default suite
cargo +1.95.0 ban                          # the clippy.toml bans (the raw command-buffer wait)

# every ignored test: the lib, the bins and tests/model
INKLING_GGUF=<path to Inkling-2-Mini-Q4_K_M.gguf> \
  cargo +1.95.0 test --release --locked --no-fail-fast -- --ignored --test-threads=1 --show-output
```

An engine is about 16 GiB and two must never be alive at once: the model tests take one lock, and `--test-threads=1` keeps the lib's own ignored tests out of their way. The tests that need the M5 fp16 tensor path skip on an M1-M4 (`--show-output` prints `skipped: ...`) and fail on an M5 that lacks it; `INKLING_REQUIRE_M5=1` makes a skip a failure anywhere, `=0` never.

The G1 harnesses are `tools/g1a_compare.sh`, `tools/g1b_multi.sh` and `tools/g1c_run.sh`; each header says what it needs.

## Model architecture (`inkling2_loop`)

24 physical layers run as 48 layer executions, by looping layers 6 to 17 three times (48 KV and convolution cache slots):

- Block attention residuals: each layer's input is a learned softmax mixture over RMS-normalized earlier block outputs.
- No RoPE: a learned query-dependent 16-dim relative-position bias, active only inside 1,024 tokens, per-head attention sinks, QK norm clipping and `log(pos)` attention temperature.
- Causal short convolutions (width 4) on K/V and on the residual branch outputs.
- 40 sliding-window layers and 8 global full-attention layers, with sigmoid output gating.
- 128-expert top-8 MoE, sigmoid routing with a selection bias, SiTU activation.
- Loop controllers: low-rank gating in passes 2 and 3 driven by messages from the previous pass.

## Layout

```text
src/main.rs             CLI entry point
src/lib.rs              library, used by the binary, the tests and lethe
src/openai/             serve-openai: request parsing, template render, SSE, prefix cache, parked contexts, server
src/engine.rs           weight binding, GPU memory layout, fused decode and prefill schedules
src/session.rs          single-stream context, chunked prefill, pipelined decode
src/kv256k.rs           Kv256kPool: WHT quantization, F_NOCACHE tiering, Top-K paging, needle harness
src/kv_share.rs         Zero-RoPE KV paste, TokenDance Master-Mirror diffs, KVCOMM probes
src/kv_probe.rs         KV quantization and pruning probes
src/batch.rs            multi-sequence batch engine, shared-prefix cascade attention, GPU sampler
src/offload.rs          experimental disk-backed MoE expert offloader
src/multistream.rs      7-channel Multi-Stream inference (.imsa adapters)
src/persona.rs          dual-persona LoRA serving
src/webui.rs            WebUI server
src/*.metal             Metal kernels (decode, prefill, batch, KV share, benchmarks)
src/metal.rs            objc2-metal compute wrapper
src/gguf.rs             zero-copy mmapped GGUF reader
src/tokenizer.rs        byte-level BPE and GPT-4o pre-tokenizer
src/sampler.rs          CPU sampler
src/lints.rs            source-scan lints run by the test suite
tests/                  default and model integration tests, fixtures
examples/               G1a, G1b and G1c harness programs
tools/                  reference-logit dumper, G1 drivers, fixture generators
ref/                    G1 prompts and recorded results
```

## License

GNU General Public License v3.0 or later. Copyright (C) 2026 Eris (upstream work). Changes in this fork: Copyright (C) 2026 Hal Hildebrand. Both under GPL-3.0-or-later. Contributions by Rowan (2026, commit 82bd5c1) and skott klebe (2026, commit 40873f2) remain the copyright of their authors, under the same license. See [LICENSE](LICENSE) and [NOTICE](NOTICE). The license covers the source only: the Inkling 2 Mini weights are not in this repository and have their own terms.
