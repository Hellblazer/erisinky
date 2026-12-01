# Performance records

`perf/results/` is where published speed numbers come from. A number in a README or a report is quoted from a
`summary.json` here, with the `facts.json` next to it, not from a hand run.

```sh
cargo +1.95.0 build --release --locked
tools/perf-record.sh -m /path/to/Inkling-2-Mini-Q4_K_M.gguf
```

The script builds nothing and changes no system setting. Defaults: `-m` is LM Studio's `Inkling-2-Mini-Q4_K_M.gguf`,
`--bin` is `target/release/phlegethon`, `-o` is `perf/results`, `-r` is 3. `--dry-run` prints the commands, the facts and
what a real run would refuse, and loads no model. `--only NAME[,NAME]` selects measurements. `--expect-sha256 HEX`
records whether the GGUF is the file you expect. `--summarize DIR` reads an earlier run's logs again and rewrites its
`summary.json`.

Each run writes `perf/results/<host>-<UTC date>/` (a `-2`, `-3` suffix if that name exists):

| File | Holds |
|---|---|
| `facts.json` | Mac model and chip, GPU cores, memory, macOS, `iogpu.wired_limit_mb`, repo revision, binary sha256, GGUF size and sha256, rustc, power source, load average at start and end |
| `summary.json` | Per measurement and per run: status, exit code, error line, every value, and the median of the runs that succeeded |
| `*.rN.out`, `*.rN.err` | Raw stdout and stderr of each run |
| `runs.tsv`, `commands.tsv` | Start time, 1-minute load, wall seconds and exact command of each run |

## What is measured

| Name | Command | Reports |
|---|---|---|
| `prefill-2k4` | `bench -f ref/long_prompt.txt -n 128` | prefill and decode tok/s at 2,394 tokens |
| `prefill-28k5` | `bench -f long_prompt_x12.txt -n 128 -c 32768` | the same at 28,563 tokens (`ref/long_prompt.txt` twelve times, as in `ref/g1b/RESULT-2026-11-30.txt`) |
| `batch-shared` | `bench-batch --shared -b 1,8` | prefill and aggregate decode tok/s for 1 and 8 streams |

Runs go one after another, each measurement three times in a row. The first run after a boot pays for reading the GGUF;
all values are kept, and the median is of the ok runs.

## Rules

- **Default GPU limit only.** If `iogpu.wired_limit_mb` is not 0 the script exits 2. `--allow-raised-wired-limit` runs
  anyway and records the limit in `facts.json`; say so wherever such a number is quoted. The script never changes the
  limit.
- **One engine.** If a `phlegethon`, `lethe` or `inkling` process is running the script exits 3, and checks again before
  every run. It never stops a process.
- **`INK_*` and `INKLING_*` variables are removed** from the runs, so a stray `INK_NO_HGEMM=1` cannot reach a published
  number. The names and values are listed in `facts.json`.
- **A failed run is a result.** A nonzero exit or a Metal out-of-memory is recorded as `failed` or `oom` with the error
  line, and the script goes on. Exit code 0 means every run was ok, 1 that some were not, 2 and 3 are the refusals above,
  64 usage, 66 a missing file.
- Quiet the Mac first: the load average is recorded, and a busy laptop gives lower numbers.

The GGUF sha256 is computed once and kept in `~/.cache/inkling-perf/gguf-sha256.json`, keyed by path, size and mtime.

## Time

Estimated, not measured: about 6 to 10 minutes for the three measurements at `-r 3`, plus one to two minutes the first
time the GGUF is hashed. A run that stalls is not stopped by the script; interrupt it with Ctrl-C and the runs so far are
summarized.
