// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Hal Hildebrand

//! The default suite: every test that needs neither the model nor Metal. The model tests are `tests/model`.
//!
//!     cargo +1.95.0 test --release --locked
//!
//! Next to it, run `cargo +1.95.0 ban` (an alias in `.cargo/config.toml`): it fails on a call to a method `clippy.toml`
//! bans (the raw command-buffer wait). `cargo test` only checks that the ban is still configured.

#[path = "../common/mod.rs"]
mod common;
#[path = "../common/turns.rs"]
mod turns;

mod chat_template_guard;
mod logit_compare;
mod render_g1a;
mod request_path;
mod roundtrip;
