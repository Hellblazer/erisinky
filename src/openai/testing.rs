// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Hal Hildebrand

//! Test doubles for the engine seam: a scripted `EngineApi` (`FakeEngine`) and an `EngineContext` that models the part
//! of the real state that matters (`FakeContext`). Compiled for this crate's own tests and, through the `testing`
//! feature, for the integration tests; never part of a normal build.

use crate::engine::Engine;
use objc2_metal::MTLDevice;
use super::engine_api::{CtxError, EngineApi, EngineContext, EngineStats, GenSummary, JobSink, KvCopy, SnapshotInfo};
use super::guard::{Prompt, PromptTokens};
use super::prefix::{PrefixCache, PrefixReport, PrepareError};
use super::parse::{Delta, FinishReason};
use super::render::{Content, Part, Role};
use super::request::{ApiError, ChatRequest};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

/// Whether a test that needs the M5 fp16 tensor path (the quad accumulator layout: the batch, persona and 256K kernels)
/// can run on `eng`. On an M1-M4 it cannot, and the test skips: this prints a line and returns false (libtest shows the
/// line for a passing test only with `--show-output`). On an M5 without the path, or when `INKLING_REQUIRE_M5` is set to
/// anything but `0`, a missing path fails the test; `INKLING_REQUIRE_M5=0` turns that off.
pub fn has_quad(eng: &Engine) -> bool {
    if eng.quad_hgemm() {
        return true;
    }
    let on_m5 = eng.gpu.dev.name().to_string().contains("M5");
    let require = match std::env::var("INKLING_REQUIRE_M5") {
        Ok(v) => v != "0",
        Err(_) => on_m5,
    };
    assert!(!require, "this test needs the M5 fp16 tensor path and the device ({}) has none", eng.gpu.dev.name());
    eprintln!("skipped: needs the M5 fp16 tensor path (quad layout), which this device lacks");
    false
}

/// What `FakeEngine` does for one job.
#[derive(Clone, Debug)]
pub struct FakeScript {
    /// One delta per token, in order.
    pub deltas: Vec<Delta>,
    /// Time before the first token (the prefill). Ends early on `FakeEngine::release`.
    pub prefill: Duration,
    /// Time before each token. Ends early on `FakeEngine::release`.
    pub token_delay: Duration,
    pub finish: FinishReason,
    pub prompt_tokens: usize,
    /// What the summary reports as not prefilled.
    pub cached_tokens: usize,
    /// Fail after `fail_after` tokens with this error instead of finishing.
    pub fail: Option<(usize, ApiError)>,
    /// The prefill never asks the sink whether the client is gone (a hung engine, or one call with no chunk
    /// boundary): it ends only on `release`.
    pub silent_prefill: bool,
}

impl FakeScript {
    /// `n` content tokens `"t0 "`, `"t1 "`, ... , `token_delay` apart.
    pub fn tokens(n: usize, token_delay: Duration) -> Self {
        FakeScript {
            deltas: (0..n).map(|i| Delta::Content(format!("t{i} "))).collect(),
            prefill: Duration::ZERO,
            token_delay,
            finish: FinishReason::Stop,
            prompt_tokens: 7,
            cached_tokens: 0,
            fail: None,
            silent_prefill: false,
        }
    }

    pub fn with_cached(mut self, cached: usize) -> Self {
        self.cached_tokens = cached;
        self
    }

    pub fn with_prefill(mut self, prefill: Duration) -> Self {
        self.prefill = prefill;
        self
    }

    pub fn with_silent_prefill(mut self) -> Self {
        self.silent_prefill = true;
        self
    }

    pub fn with_deltas(mut self, deltas: Vec<Delta>) -> Self {
        self.deltas = deltas;
        self
    }

    pub fn with_finish(mut self, finish: FinishReason) -> Self {
        self.finish = finish;
        self
    }

    pub fn failing_after(mut self, tokens: usize, e: ApiError) -> Self {
        self.fail = Some((tokens, e));
        self
    }
}

#[derive(Default)]
struct FakeLog {
    /// First user message of each job, in the order the engine started them.
    started: Vec<String>,
    /// The same, in the order the engine finished them (finished or cancelled).
    ended: Vec<String>,
}

struct FakeInner {
    default_prefill: Duration,
    /// The context the fake enforces before its prefill, and the committed tokens it pretends to hold.
    max_ctx: usize,
    n_past: usize,
    prefills: AtomicUsize,
    /// `(prompt ids, max_tokens)` of each job that reached `generate`, in order.
    jobs: Mutex<Vec<(Vec<u32>, usize)>>,
    scripts: Mutex<VecDeque<FakeScript>>,
    released: Mutex<bool>,
    wake: Condvar,
    log: Mutex<FakeLog>,
    entered: AtomicUsize,
    completed: AtomicUsize,
    running: AtomicUsize,
    max_running: AtomicUsize,
    emitted: AtomicUsize,
    cancelled_jobs: AtomicUsize,
    stats: Mutex<EngineStats>,
}

/// A scripted engine for tests. Each job takes the next `FakeScript` (the default when none is left: one token,
/// `"fake reply"`, after a prefill of `delay` that `release` ends early). It counts what it did, and it stops at the
/// first `cancelled()` it sees, before the next token, exactly as the real engine must.
pub struct FakeEngine {
    inner: FakeInner,
}

impl FakeEngine {
    pub fn new(delay: Duration) -> Self {
        FakeEngine {
            inner: FakeInner {
                default_prefill: delay,
                max_ctx: usize::MAX,
                n_past: 0,
                prefills: AtomicUsize::new(0),
                jobs: Mutex::new(Vec::new()),
                scripts: Mutex::new(VecDeque::new()),
                released: Mutex::new(false),
                wake: Condvar::new(),
                log: Mutex::new(FakeLog::default()),
                entered: AtomicUsize::new(0),
                completed: AtomicUsize::new(0),
                running: AtomicUsize::new(0),
                max_running: AtomicUsize::new(0),
                emitted: AtomicUsize::new(0),
                cancelled_jobs: AtomicUsize::new(0),
                stats: Mutex::new(EngineStats::default()),
            },
        }
    }

    /// The fake's own state for the engine-side re-check: `n_past` committed tokens that come before the prompt, in a
    /// context of `max_ctx`. Without it the fake accepts any prompt. It does not model prefix reuse.
    pub fn with_context(mut self, max_ctx: usize, n_past: usize) -> Self {
        self.inner.max_ctx = max_ctx;
        self.inner.n_past = n_past;
        self
    }

    /// What `stats()` reports from now on.
    pub fn set_stats(&self, s: EngineStats) {
        *self.inner.stats.lock().unwrap() = s;
    }

    /// How many jobs passed the re-check and started their prefill.
    pub fn prefills(&self) -> usize {
        self.inner.prefills.load(Ordering::SeqCst)
    }

    /// The prompt ids and `max_tokens` the engine was handed for each job, in order.
    pub fn jobs(&self) -> Vec<(Vec<u32>, usize)> {
        self.inner.jobs.lock().unwrap().clone()
    }

    /// Queue a script for the next job that has none yet.
    pub fn push_script(&self, s: FakeScript) {
        self.inner.scripts.lock().unwrap().push_back(s);
    }

    /// Wake every wait that is blocked, now and later: prefills and token delays end at once.
    pub fn release(&self) {
        *self.inner.released.lock().unwrap() = true;
        self.inner.wake.notify_all();
    }

    /// How many `generate` calls have started.
    pub fn entered(&self) -> usize {
        self.inner.entered.load(Ordering::SeqCst)
    }

    /// How many `generate` calls have returned.
    pub fn completed(&self) -> usize {
        self.inner.completed.load(Ordering::SeqCst)
    }

    /// Most `generate` calls ever running at the same moment. 1 when the engine thread is the only caller.
    pub fn max_concurrent(&self) -> usize {
        self.inner.max_running.load(Ordering::SeqCst)
    }

    /// Tokens produced so far, over all jobs.
    pub fn emitted(&self) -> usize {
        self.inner.emitted.load(Ordering::SeqCst)
    }

    /// Jobs that stopped because `cancelled()` was true.
    pub fn cancelled_jobs(&self) -> usize {
        self.inner.cancelled_jobs.load(Ordering::SeqCst)
    }

    /// First user message of each job in the order `generate` started them.
    pub fn started_order(&self) -> Vec<String> {
        self.inner.log.lock().unwrap().started.clone()
    }

    /// The same, in the order `generate` returned.
    pub fn ended_order(&self) -> Vec<String> {
        self.inner.log.lock().unwrap().ended.clone()
    }

    /// Wait up to `d`, ending early on `release` or when the sink says the client is gone. True when it was cut short
    /// by the sink.
    fn nap(&self, d: Duration, sink: Option<&dyn JobSink>) -> bool {
        let end = Instant::now() + d;
        loop {
            if sink.is_some_and(|s| s.cancelled()) {
                return true;
            }
            let left = end.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return false;
            }
            let guard = self.inner.released.lock().unwrap();
            if *guard {
                return false;
            }
            // Short slices, so a cancel that arrives while we sleep is seen within one slice.
            let _ = self.inner.wake.wait_timeout(guard, left.min(Duration::from_millis(10))).unwrap();
        }
    }

    fn run(&self, req: &ChatRequest, prompt: &Prompt, sink: &mut dyn JobSink) -> Result<GenSummary, ApiError> {
        let inner = &self.inner;
        inner.entered.fetch_add(1, Ordering::SeqCst);
        let now = inner.running.fetch_add(1, Ordering::SeqCst) + 1;
        inner.max_running.fetch_max(now, Ordering::SeqCst);
        let label = req
            .messages
            .iter()
            .find(|m| m.role == Role::User)
            .map(|m| match &m.content {
                Content::Text(s) => s.clone(),
                Content::Parts(ps) => ps.iter().filter_map(|p| if let Part::Text(s) = p { Some(s.as_str()) } else { None }).collect(),
                Content::None => String::new(),
            })
            .unwrap_or_default();
        inner.log.lock().unwrap().started.push(label.clone());
        inner.jobs.lock().unwrap().push((prompt.ids.clone(), prompt.max_tokens));

        // The re-check the real engine makes before prefill, against its own state. This fake has no prefix reuse:
        // `n_past` tokens sit in front of the prompt and the whole prompt is new. The composition with prefix reuse
        // (the suffix after a restore or a cold start) is `prefix::composed` in the tests.
        if let Err(e) = prompt.fit(inner.n_past, prompt.ids.len(), inner.max_ctx) {
            inner.log.lock().unwrap().ended.push(label);
            inner.running.fetch_sub(1, Ordering::SeqCst);
            inner.completed.fetch_add(1, Ordering::SeqCst);
            return Err(e);
        }
        inner.prefills.fetch_add(1, Ordering::SeqCst);

        let script = inner.scripts.lock().unwrap().pop_front().unwrap_or_else(|| FakeScript {
            deltas: vec![Delta::Content("fake reply".into())],
            prefill: inner.default_prefill,
            token_delay: Duration::ZERO,
            finish: FinishReason::Stop,
            prompt_tokens: 7,
            cached_tokens: 0,
            fail: None,
            silent_prefill: false,
        });
        let mut produced = 0usize;
        let mut was_cancelled = self.nap(script.prefill, (!script.silent_prefill).then_some(&*sink));
        let mut failure = None;
        if !was_cancelled {
            for (i, d) in script.deltas.iter().enumerate() {
                if let Some((after, e)) = &script.fail {
                    if i == *after {
                        failure = Some(e.clone());
                        break;
                    }
                }
                // The contract under test: the check comes before the token, every token.
                if sink.cancelled() {
                    was_cancelled = true;
                    break;
                }
                if i > 0 && self.nap(script.token_delay, Some(&*sink)) {
                    was_cancelled = true;
                    break;
                }
                inner.emitted.fetch_add(1, Ordering::SeqCst);
                produced += 1;
                sink.delta(d.clone());
            }
            if failure.is_none() && !was_cancelled {
                if let Some((after, e)) = &script.fail {
                    if *after >= script.deltas.len() {
                        failure = Some(e.clone());
                    }
                }
            }
        }
        if was_cancelled {
            inner.cancelled_jobs.fetch_add(1, Ordering::SeqCst);
        }
        inner.log.lock().unwrap().ended.push(label);
        inner.running.fetch_sub(1, Ordering::SeqCst);
        inner.completed.fetch_add(1, Ordering::SeqCst);
        match failure {
            Some(e) => Err(e),
            None => Ok(GenSummary { finish: script.finish, prompt_tokens: script.prompt_tokens, completion_tokens: produced, cached_tokens: script.cached_tokens }),
        }
    }
}

impl EngineApi for FakeEngine {
    fn generate(&mut self, req: &ChatRequest, prompt: &Prompt, sink: &mut dyn JobSink) -> Result<GenSummary, ApiError> {
        self.run(req, prompt, sink)
    }

    fn stats(&self) -> EngineStats {
        *self.inner.stats.lock().unwrap()
    }
}

impl EngineApi for Arc<FakeEngine> {
    fn generate(&mut self, req: &ChatRequest, prompt: &Prompt, sink: &mut dyn JobSink) -> Result<GenSummary, ApiError> {
        self.run(req, prompt, sink)
    }

    fn stats(&self) -> EngineStats {
        *self.inner.stats.lock().unwrap()
    }
}

/// One call a `FakeContext` received.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CtxCall {
    Reset,
    Prefill { from: usize, len: usize },
    Snapshot,
    /// `pos` is the position the snapshot was taken at.
    Restore { pos: usize },
    Truncate(usize),
    /// `export_kv(n)`.
    Export(usize),
    /// `exchange_kv`: `live_n` rows taken out, `n` rows put in.
    Exchange { live_n: usize, n: usize },
}

#[derive(Default)]
struct SnapCount {
    live: std::cell::Cell<usize>,
    peak: std::cell::Cell<usize>,
}

/// A snapshot of a `FakeContext`: no 164 MiB, only the recurrent hash and the position it was taken at. Counts itself
/// in the context's live-snapshot gauge while it exists.
pub struct FakeSnapshot {
    pos: usize,
    rec: u64,
    /// The logits tag at the snapshot's position (see `FakeContext`), when the context was set to carry them.
    logits: Option<(usize, u64)>,
    size: usize,
    count: std::rc::Rc<SnapCount>,
}

impl SnapshotInfo for FakeSnapshot {
    fn pos(&self) -> usize {
        self.pos
    }
    fn has_logits(&self) -> bool {
        self.logits.is_some()
    }
    fn size(&self) -> usize {
        self.size
    }
}

impl Drop for FakeSnapshot {
    fn drop(&mut self) {
        self.count.live.set(self.count.live.get() - 1);
    }
}

/// An `EngineContext` that records its calls and models the part of the real state that matters: the K/V is the token
/// list (positions rewind by themselves), the recurrent state is an order-dependent hash of every token fed, which
/// no `truncate` can undo. `prefill` refuses to run unless the hash is that of the tokens in the context, so a
/// rewind without a matching `restore` fails the way it would corrupt the real model, loudly.
///
/// The logits are a tag `(position, recurrent hash)` set by every prefill and decode step. `first_token` answers
/// only when the tag is that of the context's current position and state, so a context that was rewound and
/// restored from a snapshot without logits cannot produce a token.
pub struct FakeContext {
    kv: Vec<u32>,
    rec: u64,
    logits: Option<(usize, u64)>,
    carry_logits: bool,
    calls: Vec<CtxCall>,
    count: std::rc::Rc<SnapCount>,
    refuse_restore: bool,
    fail_prefill: bool,
    fail_exchange: bool,
    fail_snapshot: bool,
    snapshot_skew: usize,
    kv_per_token: usize,
    snap_size: usize,
    /// Tokens per prefill chunk for `prefill_until` (`usize::MAX`: one chunk).
    chunk: usize,
}

fn fold_token(h: u64, t: u32) -> u64 {
    (h.rotate_left(7) ^ (t as u64 + 1)).wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

fn fold_all(toks: &[u32]) -> u64 {
    toks.iter().fold(0, |h, &t| fold_token(h, t))
}

impl FakeContext {
    pub fn new() -> Self {
        FakeContext {
            kv: Vec::new(),
            rec: 0,
            logits: None,
            carry_logits: true,
            calls: Vec::new(),
            count: Default::default(),
            refuse_restore: false,
            fail_prefill: false,
            fail_exchange: false,
            fail_snapshot: false,
            snapshot_skew: 0,
            kv_per_token: 10,
            snap_size: 100,
            chunk: usize::MAX,
        }
    }

    /// Prefill in chunks of `n` tokens for `prefill_until`, which asks the cancel check before each; each chunk is one
    /// `CtxCall::Prefill`.
    pub fn with_prefill_chunk(mut self, n: usize) -> Self {
        self.chunk = n.max(1);
        self
    }

    /// The sizes the context reports, in bytes: K/V per token and one snapshot (default 10 and 100). A test sets them
    /// so that a cap holds a known number of contexts.
    pub fn with_sizes(mut self, kv_per_token: usize, snapshot: usize) -> Self {
        self.kv_per_token = kv_per_token;
        self.snap_size = snapshot;
        self
    }

    /// Make every `exchange_kv` fail without changing anything.
    pub fn fail_exchange(&mut self, yes: bool) {
        self.fail_exchange = yes;
    }

    /// Make every `snapshot` fail (the engine cannot make one).
    pub fn fail_snapshot(&mut self, yes: bool) {
        self.fail_snapshot = yes;
    }

    /// Make every `snapshot` report a position `n` past the context's own (0 is honest), as an engine that moved on
    /// between the prefill and the snapshot would.
    pub fn skew_snapshot_pos(&mut self, n: usize) {
        self.snapshot_skew = n;
    }

    /// Everything the context received, in order.
    pub fn calls(&self) -> &[CtxCall] {
        &self.calls
    }

    pub fn clear_calls(&mut self) {
        self.calls.clear();
    }

    /// The tokens whose K/V the context holds.
    pub fn kv(&self) -> &[u32] {
        &self.kv
    }

    pub fn n_past(&self) -> usize {
        self.kv.len()
    }

    /// True when the recurrent state is the one the tokens in the context produce.
    pub fn coherent(&self) -> bool {
        self.rec == fold_all(&self.kv)
    }

    /// Snapshots alive now, and the most there ever were at once.
    pub fn live_snapshots(&self) -> usize {
        self.count.live.get()
    }

    pub fn peak_snapshots(&self) -> usize {
        self.count.peak.get()
    }

    /// Whether `snapshot` copies the logits (default yes, as the real one will).
    pub fn snapshots_carry_logits(&mut self, yes: bool) {
        self.carry_logits = yes;
    }

    /// The first token a context holding exactly `toks` produces.
    pub fn expected_first_token(toks: &[u32]) -> u32 {
        Self::token_of(fold_all(toks))
    }

    fn token_of(rec: u64) -> u32 {
        ((rec >> 33) % 100_000) as u32
    }

    fn logits_valid(&self) -> bool {
        self.coherent() && self.logits == Some((self.kv.len(), self.rec))
    }

    /// Make every `restore` fail (all or nothing, nothing changes), as a length mismatch would.
    pub fn refuse_restore(&mut self, yes: bool) {
        self.refuse_restore = yes;
    }

    /// Make every `prefill` fail.
    pub fn fail_prefill(&mut self, yes: bool) {
        self.fail_prefill = yes;
    }

    /// Generation: feed tokens one by one, as the decode steps do. Panics on an incoherent state.
    pub fn step(&mut self, toks: &[u32]) {
        assert!(self.coherent(), "decode step on an incoherent recurrent state");
        for &t in toks {
            self.kv.push(t);
            self.rec = fold_token(self.rec, t);
        }
        self.logits = Some((self.kv.len(), self.rec));
    }
}

impl Default for FakeContext {
    fn default() -> Self {
        Self::new()
    }
}

impl EngineContext for FakeContext {
    type Snapshot = FakeSnapshot;

    fn reset(&mut self) {
        self.calls.push(CtxCall::Reset);
        self.kv.clear();
        self.rec = 0;
        self.logits = None;
    }

    fn prefill(&mut self, toks: &[u32], from: usize) -> Result<(), CtxError> {
        self.calls.push(CtxCall::Prefill { from, len: toks.len() });
        if toks.is_empty() {
            return Err(CtxError::new("prefill of no tokens"));
        }
        if self.fail_prefill {
            return Err(CtxError::new("prefill failed"));
        }
        if from != self.kv.len() {
            return Err(CtxError::new(format!("prefill from {from} but the context is at {}", self.kv.len())));
        }
        if !self.coherent() {
            return Err(CtxError::new("recurrent state is not the state of the K/V (rewound without a restore)"));
        }
        self.step(toks);
        Ok(())
    }

    fn prefill_until(&mut self, toks: &[u32], from: usize, cancelled: &dyn Fn() -> bool) -> Result<usize, CtxError> {
        let mut fed = 0;
        while fed < toks.len() {
            if cancelled() {
                // as the engine's: the logits belong to the last position of the last chunk, which was not fed
                self.logits = None;
                return Ok(fed);
            }
            let n = (toks.len() - fed).min(self.chunk);
            self.prefill(&toks[fed..fed + n], from + fed)?;
            fed += n;
        }
        Ok(fed)
    }

    fn snapshot(&mut self) -> Result<FakeSnapshot, CtxError> {
        self.calls.push(CtxCall::Snapshot);
        if self.fail_snapshot {
            return Err(CtxError::new("snapshot failed"));
        }
        let live = self.count.live.get() + 1;
        self.count.live.set(live);
        self.count.peak.set(self.count.peak.get().max(live));
        let logits = if self.carry_logits && self.logits_valid() { self.logits } else { None };
        Ok(FakeSnapshot { pos: self.kv.len() + self.snapshot_skew, rec: self.rec, logits, size: self.snap_size, count: self.count.clone() })
    }

    fn restore(&mut self, s: &FakeSnapshot) -> Result<(), CtxError> {
        self.calls.push(CtxCall::Restore { pos: s.pos });
        if self.refuse_restore {
            return Err(CtxError::new("snapshot does not fit the live buffers"));
        }
        self.rec = s.rec;
        if s.logits.is_some() {
            self.logits = s.logits;
        }
        Ok(())
    }

    fn truncate(&mut self, n_past: usize) {
        self.calls.push(CtxCall::Truncate(n_past));
        self.kv.truncate(n_past);
    }

    fn first_token(&self) -> Result<u32, CtxError> {
        if self.logits_valid() {
            Ok(Self::token_of(self.rec))
        } else {
            Err(CtxError::new("the logits are not those of the context's position"))
        }
    }

    fn kv_size(&self, n: usize) -> usize {
        n * self.kv_per_token
    }

    fn snapshot_size(&self) -> usize {
        self.snap_size
    }

    fn export_kv(&mut self, n: usize) -> Result<KvCopy, CtxError> {
        self.calls.push(CtxCall::Export(n));
        if n > self.kv.len() {
            return Err(CtxError::new(format!("export of {n} positions from a context of {}", self.kv.len())));
        }
        Ok(self.copy_of(n))
    }

    fn exchange_kv(&mut self, kv: &mut KvCopy, live_n: usize) -> Result<(), CtxError> {
        self.calls.push(CtxCall::Exchange { live_n, n: kv.n });
        if self.fail_exchange {
            return Err(CtxError::new("exchange failed"));
        }
        if live_n > self.kv.len() {
            return Err(CtxError::new(format!("exchange of {live_n} live positions from a context of {}", self.kv.len())));
        }
        let incoming: Vec<u32> = match kv.blocks.first() {
            Some(b) if kv.n > 0 => b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
            _ => return Err(CtxError::new("a K/V copy that holds no rows")),
        };
        let out = self.copy_of(live_n);
        // The rows change; the recurrent state and the logits stay as they were, so the context is incoherent (and
        // its logits are nobody's) until the snapshot taken at the incoming position is restored.
        self.kv = incoming;
        self.logits = None;
        *kv = out;
        Ok(())
    }
}

impl FakeContext {
    fn copy_of(&self, n: usize) -> KvCopy {
        let rows: Vec<u8> = self.kv[..n].iter().flat_map(|t| t.to_le_bytes()).collect();
        KvCopy { n, blocks: vec![rows], size: n * self.kv_per_token }
    }
}

impl KvCopy {
    /// A copy of `n` positions that counts as `size` bytes and holds no rows.
    pub fn of_size(n: usize, size: usize) -> Self {
        KvCopy { n, blocks: Vec::new(), size }
    }
}

/// A stand-in for the tokenizer in tests without a vocab: the real renderer (so a refusal from T is a refusal here
/// too), then one token id per byte of the rendered text. The head is the byte length of the tool declaration.
#[derive(Debug, Default, Clone, Copy)]
pub struct ByteTokens;

impl PromptTokens for ByteTokens {
    fn tokens(&self, req: &ChatRequest) -> Result<(Vec<u32>, usize), ApiError> {
        let (segs, head) = super::convert::render_input(req, None)?;
        let n = super::render::segments_text(&segs).len();
        Ok(((0..n as u32).collect(), super::render::segments_text(&segs[..head]).len()))
    }
}

/// `PrefixCache::prepare` for a request with no head, a guard that accepts anything and a client that never leaves.
pub fn prepare_plain<C: EngineContext>(cache: &mut PrefixCache<C::Snapshot>, ctx: &mut C, req_id: &str, req: &[u32]) -> Result<PrefixReport, PrepareError> {
    cache.prepare(ctx, req_id, req, 0, &mut |_, _| Ok(()), &|| false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::openai::request::parse_chat_request;

    fn req(extra: &str) -> ChatRequest {
        let body = format!(r#"{{"model": "m", "messages": [{{"role": "user", "content": "hi"}}]{extra}}}"#);
        parse_chat_request(body.as_bytes()).unwrap()
    }

    #[test]
    fn byte_tokens_count_the_rendered_prompt_and_pass_a_refusal_from_t_through() {
        let r = req("");
        let (ids, head) = ByteTokens.tokens(&r).unwrap();
        let (segs, _) = super::super::convert::render_input(&r, None).unwrap();
        assert_eq!(ids.len(), super::super::render::segments_text(&segs).len());
        assert!(ids.len() > 2, "the template adds its own text around 'hi'");
        assert_eq!(head, 0, "no tools, no head");
        let e = ByteTokens.tokens(&req(r#", "reasoning_effort": "bogus""#)).unwrap_err();
        assert_eq!(e.status, 400);
    }

    #[test]
    fn byte_tokens_report_the_head_as_the_bytes_of_the_tool_declaration() {
        let r = parse_chat_request(
            br#"{"model":"m","tools":[{"type":"function","function":{"name":"f","parameters":{}}}],"messages":[{"role":"system","content":"S"},{"role":"user","content":"hi"}]}"#,
        )
        .unwrap();
        let (ids, head) = ByteTokens.tokens(&r).unwrap();
        let (segs, _) = super::super::convert::render_input(&r, None).unwrap();
        let text = super::super::render::segments_text(&segs);
        assert_eq!(ids.len(), text.len());
        let head_text = &text[..head];
        assert!(head_text.starts_with("<|message_system|>tool_declare") && head_text.ends_with("}]<|end_message|>"), "{head_text}");
        assert!(text[head..].starts_with("<|message_system|><|content_text|>S<|end_message|>"), "{}", &text[head..]);
    }
}
