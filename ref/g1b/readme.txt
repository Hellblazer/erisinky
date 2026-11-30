# erisinky (`inkling`)

A Rust + hand-fused Metal 4 inference engine for **Thinking Machines' Inkling 2 Mini** (`inkling2_loop`, 26.4B total / 3.4B active MoE) on Apple Silicon, reading GGUF weights directly via zero-copy `mmap`.

Beyond stock dense inference (**63 tok/s** decode, **2,200 tok/s** prefill on M5 Pro), `erisinky` implements **Zero-RoPE KV caching & sparse long-context infrastructure** (`Kv256kPool`, TokenDance/KVCOMM multi-agent KV sharing, and the companion [`inkling-ikv`](https://github.com/Eriskii/inkling-ikv) pre-compiled `.ikv` cartridge harness):

- **Full write-up, interactive diagrams, and timelapse benchmarks:** [Pre-Processed KV Cartridges & Sparse Paging (`eriskii.net/research/inkling-ikv`)](https://eriskii.net/research/inkling-ikv)

---

## The Inference Paradigm: Two Independent Levers

Because Inkling 2 Mini has **no RoPE** on its 8 global full-attention layers and uses a **1,024-token sliding window** on the other 40 layers, two orthogonal techniques stack cleanly on top of the base engine:

1. **Pre-processed `.ikv` files ([`inkling-ikv`](https://github.com/Eriskii/inkling-ikv)):** Compile workspace files or document archives into content-hashed, 4 KiB-aligned KV cartridges offline or while the GPU is idle (e.g., during builds or while you read). When an agent reads a whole file — or slices it via `sed`, `head`, `tail`, `cat`, or ranged `read_file` — the harness stitches the pre-computed global KV directly into live context at any offset with zero RoPE re-rotation, cutting file-ingestion latency by **14×–99×**. Works on top of *either* Dense FP16 or Sparse KV.
2. **Live cache compression + sparse paging (`src/kv256k.rs`):** Compresses live global KV with Walsh-Hadamard rotated quantization (`WHT-KV4` = `3.88×` smaller than FP16, `WHT-K3V2` = `6.10×`), tiers cold pages onto NVMe via `F_NOCACHE` (preventing macOS unified-memory bloat), and runs per-token `WHT-2bit-sketch` Top-K sparse paging (`O(N / P)` scan, `9,216` sharp tokens fixed + background centroids). Keeps 256K RAM around `~1–2 GiB` (`~172 MiB` cold-tiered) and stretches single-laptop context to **1M–10M tokens**. Works on top of *either* raw prefill or `.ikv`.

---

## Choosing the Right Mode & Knobs

Not every workload benefits from every lever. Use this guide to pick the right mode for your situation:

### Workload Decision Matrix

| Situation | Recommended Setup | Why |
|---|---|---|
| **Short interactive chat or one-shot unseen prompts** (`< 64K` ctx, files read once) | **Dense FP16** (`inkling chat` / `inkling run`) | Fastest raw prefill (`2,200 tok/s`) and fastest short-context decode (`53–63 tok/s`). Sparse paging adds upfront overhead you won't recoup under ~70K tokens. |
| **Coding agent on a real repository** (`50K–256K` ctx, repeated file reads & `sed` slices) | **Sparse `KV4`-pool + `KV4` `.ikv` + slicing (`M9`)** (`inkling-ikv tui --sparse -c 262144 --pool-bits 4 --kv-bits 4`) | Best overall balance: `4.5×–54×` faster file reads (`24.9 s` vs `112.2 s` TTFT), zero file-attribution blur (`6.0/6` rubric), flat `~29 tok/s` decode past 100K, `~1–2 GiB` KV RAM. |
| **Multi-file document search / browsing** (`--notools`, large archives `100K–256K`) | **Sparse `KV4`-pool + `KV4` `.ikv` (`M9`)** (`inkling-ikv tui --sparse -c 262016 --pool-bits 4 --kv-bits 4 --notools`) | Ingests `118K` tokens across 20 full documents in `9.35 s` (`25.5×` faster/byte than Sparse raw; `~99×` faster on a 42K-token file) while preserving exact entity/quote recall (`89/100` vs `78/100` for `K3V2`). |
| **Disk-constrained archive / fast topical gist** (millions of tokens on SSD, exact proper nouns less critical) | **Sparse `KV4`-pool + `K3V2` `.ikv` (`M3`)** (`--pool-bits 4 --kv-bits 3`) | Saves ~35% disk (`5.25` vs `8.25 KiB/tok`) and runs slightly faster, at the cost of softer proper-noun recall across large stitched glossaries. |
| **Mid-sized session (`< 70K`) with NO `.ikv` cache** (cold one-off codebase) | **Dense FP16 (`--dense --no-ikv`)** | Without `.ikv`, Dense beats Sparse raw prefill (`39.7 s` vs `112.2 s` TTFT; `39.4` vs `31.2 tok/s`). Crossover flips in Sparse's favor past `~70K–100K` (or immediately once `.ikv` is warm). |
| **Extreme context (`256K` → `1M–10M`) or 16–128 concurrent 256K streams** (48 GB Mac) | **`Kv256kPool` + `F_NOCACHE` disk tiering** (`bench-256k`, `needle-10m`) | Dense FP16 hits `8.16 GiB` per 256K stream (`320 GiB` at 10M); `Kv256kPool` drops 256K to `~172 MiB`/stream (`64` streams in `10.5 GiB` @ `337 tok/s`), `1M` to `3.37 GiB` (`19.8 tok/s`), and `10M` to `5.21 GiB` (`5–8 tok/s`). |
| **High-throughput parallel batch generation** (evals, rollouts, shared prefix) | **`inkling batch` / `bench-batch`** (`--shared`) | Cascade shared-prefix attention + GPU top-k/top-p sampling with `--max-mem` OOM guard. |
| **Multi-agent swarm sharing context behind different private prefixes** | **Zero-RoPE paste / TokenDance Master-Mirror** (`src/kv_share.rs`) | Direct KV paste with `0%` recompute already hits `95/96` argmax (`KL 0.0081`); adding `2–5%` sparse diffs hits `96/96` (`KL 0.0049–0.0072`) with `15–28×` less RAM and `1.19–1.28×` faster fused attention. |

### Key Knobs & Pitfalls to Avoid

- **Live sparse pool precision (`--pool-bits`):** Always use **`4` (`WHT-KV4`)** (now the default). Running `K3V2` (`--pool-bits 3`) in the live pool while mounting `.ikv` cartridges double-quantizes 2-bit Values (`16.3×` worse mid-file slice KL: `0.197 → 0.012`).
- **On-disk `.ikv` precision (`--kv-bits`):**
  - `--kv-bits 4` (`WHT-KV4`, `8.25 KiB/tok`, `3.88×` vs FP16): **Recommended default** for coding and entity-heavy search. Eliminates cross-file attribution blur for only `+14–34 ms` extra stitch time.
  - `--kv-bits 3` (`WHT-K3V2`, `5.25 KiB/tok`, `6.10×` vs FP16): Good for cold archival storage or huge corpora where disk space matters more than verbatim proper-noun recall.
  - `--kv-bits 16` (`FP16`): Exact bit-identical reference/debugging only.
- **Page size & Top-K:** Keep **64-token pages (`Top-K = 128`, `8,192` sharp far tokens)** through `256K` context (selected automatically). Only switch to `128`-token pages (`Top-K = 64`) above `256K` (`512K–10M`).
- **Reasoning effort (`--effort`) & sparse paging:** Enable light chain-of-thought (`--effort 0.1` or higher) whenever running sparse paging on multi-hop tasks. Because the `1.6 ms` `WHT-2bit-sketch` scan refreshes on *every* generated token, CoT hops dynamically fetch new pages (`17/25 → 25/25` on our multi-hop eval).
- **Sampling (`--temp`):** Keep Inkling's native **`--temp 1.0 --top-p 0.95 --top-k 64`** for agent loops. `--greedy` (`--temp 0`) performed worse in coding runs (`+110 s` slower, repeated slice loops, `4.5/6` rubric) — reserve `--greedy` for deterministic logit checks and throughput microbenchmarks.
- **Seam recomputation (`--seam`):** Leave at **`0`**. Offline cartridges already strip an 8-token throwaway BOS sink prefix (halving stitch KL from