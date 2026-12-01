// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Hal Hildebrand

//! The model tests: every test that loads the Inkling-2-Mini GGUF or its vocabulary. All are `#[ignore]`d, and
//! `INKLING_GGUF` names the file. One command runs every ignored test of the crate (the lib, the bins and this binary):
//!
//!     INKLING_GGUF=<path to Inkling-2-Mini-Q4_K_M.gguf> cargo +1.95.0 test --release --locked --no-fail-fast -- --ignored --test-threads=1 --show-output
//!
//! An engine is about 16 GiB and two must never be alive at once: `rig::one_engine` makes every loader in this binary take
//! one lock, and `--test-threads=1` keeps the other binaries (the lib's `kv256k` tests) from running beside it;
//! `pgrep -fl 'phlegethon '` must show nothing else. `--no-fail-fast` so one red binary does not hide the rest; `--show-output`
//! so a skip is printed. Only this binary: add `--test model`. The tests that read only the GGUF header and vocabulary
//! load no engine and take about a second together.
//!
//! The tests that need the M5 fp16 tensor path (the quad accumulator layout) skip on an M1-M4 and print `skipped: ...`.
//! On an M5 a missing path fails them. `INKLING_REQUIRE_M5=1` makes a skip a failure anywhere, `=0` makes it never one
//! (`phlegethon::openai::testing::has_quad`).

#[path = "../common/mod.rs"]
mod common;
#[path = "../common/turns.rs"]
mod turns;

mod batch_top_k;
mod context_guard;
mod ctx;
mod engine;
mod launch;
mod one_token_suffix;
mod parked;
mod persona_attach;
mod rig;
mod token_log;
mod tokenize;
mod weight_chunks;
