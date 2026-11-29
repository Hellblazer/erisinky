//! The seam between the HTTP layer (`server.rs`) and the engine.
//!
//! One engine thread owns the engine and runs the jobs one at a time, in arrival order. The thread calls
//! `EngineApi::generate` once per job and hands it a `JobSink`: the engine pushes the output parser's `Delta`s into
//! the sink as it produces them and asks the sink whether the client has gone before it samples each token. The
//! three static routes (`/health`, `/v1/models`, `/props`) never reach this trait: they read `StaticState` only.
//!
//! The prompt arrives tokenized (`Prompt`, built on the connection thread, gj36.2.12) so the engine does not render or
//! tokenize again. Just before prefill the engine must call `prompt.fit(n_past, new_tokens, max_ctx)` with its real
//! state and return the error from `generate` when it fails: the server already checked the prompt against the
//! static context, but only the engine knows its own context, and `Session::prefill` aborts the whole process
//! (`panic = "abort"`) on a prompt that does not fit. `n_past` and `new_tokens` are what prefix reuse leaves: the
//! position the context is at once the plan is applied and the suffix after it, not the whole prompt, and the
//! suffix may be empty (`prefix::PrefixCache::prepare_guarded` makes this call at the right moment, before the
//! engine is touched). `fit` returns the budget to generate under: the client's `max_tokens` unchanged, or, when it
//! named none, the server default lowered to the room left.
//!
//! The real engine (bead gj36.2.14) implements `EngineApi` over `Engine`, `Tokenizer` and `Session`:
//! - `generate` takes the ids from `prompt`, prefills with `Session::resume`, then calls `Session::generate`, whose
//!   `on_token` closure returns `false` to stop. That closure is where `sink.cancelled()` is checked (before each
//!   token) and where `OutputParser::push` output goes to `sink.delta`. `OutputParser::finish` supplies the
//!   `FinishReason` of the `GenSummary`.
//! - `Engine` and `Session` hold Metal objects and borrow each other, so they are built on the engine thread by the
//!   factory given to `server::spawn_with` and never cross threads; `EngineApi` therefore has no `Send` bound.
//!   `generate` takes `&mut self`, so the implementation keeps the context state (`n_past`, the checkpoints of
//!   gj36.2.13) as plain fields and makes a `Session::resume` per job.
//! - Prefill is one call into the engine and is not interruptible; a client that leaves during prefill is noticed
//!   at the first `cancelled()` check, which is the first token.

use super::guard::Prompt;
use super::parse::{Delta, FinishReason};
use super::request::{ApiError, ChatRequest};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

/// How one generation ended, for the `finish_reason` and `usage` of the reply.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GenSummary {
    pub finish: FinishReason,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
}

/// What a running job sees of its client. Both methods are cheap and never block.
pub trait JobSink {
    /// True once the client is gone (a write failed, or its socket closed) or the server is dropping the job.
    /// The engine checks it before every token and stops at once; whatever it returns afterwards is discarded.
    fn cancelled(&self) -> bool;
    /// Hand one parsed delta to the client's connection thread. Never blocks on the client.
    fn delta(&mut self, d: Delta);
}

pub trait EngineApi {
    /// Run one chat request whose prompt is already tokenized (`prompt`, checked by the connection thread against the
    /// context). Check the fit again against the engine's own state before prefill (module doc). Stream every delta
    /// through `sink`, stop early when `sink.cancelled()`, and return how it ended. An `Err` before any delta
    /// becomes the HTTP error; once the stream is open it becomes an SSE error frame. Only the engine thread calls
    /// this, one job at a time.
    fn generate(&mut self, req: &ChatRequest, prompt: &Prompt, sink: &mut dyn JobSink) -> Result<GenSummary, ApiError>;
}

/// A boxed engine is an engine, which is what the factory given to `server::spawn_with` returns.
impl<T: EngineApi + ?Sized> EngineApi for Box<T> {
    fn generate(&mut self, req: &ChatRequest, prompt: &Prompt, sink: &mut dyn JobSink) -> Result<GenSummary, ApiError> {
        (**self).generate(req, prompt, sink)
    }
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
    /// Fail after `fail_after` tokens with this error instead of finishing.
    pub fail: Option<(usize, ApiError)>,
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
            fail: None,
        }
    }

    pub fn with_prefill(mut self, prefill: Duration) -> Self {
        self.prefill = prefill;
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
    fn nap(&self, d: Duration, sink: &dyn JobSink) -> bool {
        let end = Instant::now() + d;
        loop {
            if sink.cancelled() {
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
            .find(|m| m.role == super::request::Role::User)
            .map(|m| m.content.text())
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
            fail: None,
        });
        let mut produced = 0usize;
        let mut was_cancelled = self.nap(script.prefill, sink);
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
                if i > 0 && self.nap(script.token_delay, sink) {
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
            None => Ok(GenSummary { finish: script.finish, prompt_tokens: script.prompt_tokens, completion_tokens: produced }),
        }
    }
}

impl EngineApi for FakeEngine {
    fn generate(&mut self, req: &ChatRequest, prompt: &Prompt, sink: &mut dyn JobSink) -> Result<GenSummary, ApiError> {
        self.run(req, prompt, sink)
    }
}

impl EngineApi for Arc<FakeEngine> {
    fn generate(&mut self, req: &ChatRequest, prompt: &Prompt, sink: &mut dyn JobSink) -> Result<GenSummary, ApiError> {
        self.run(req, prompt, sink)
    }
}

// ======================================================================================================================
// gj36.2.13: the context operations prefix reuse needs. A separate block (and a separate trait, so the object-safe
// `EngineApi` and its impls stay as they are); `prefix.rs` holds the logic that drives it.
// ======================================================================================================================

/// A failed context operation. The prefix logic treats any of them as "the engine state is unknown" and starts the
/// next request from an empty context, except a refused `restore`, which only loses that checkpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CtxError(pub String);

impl CtxError {
    pub fn new(msg: impl Into<String>) -> Self {
        CtxError(msg.into())
    }
}

impl std::fmt::Display for CtxError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

/// What a snapshot says about itself.
pub trait SnapshotInfo {
    /// The position it was taken at: the number of tokens of context it describes.
    fn pos(&self) -> usize;
    /// True when it holds a copy of the next-token logits at that position, so a context restored from it can
    /// produce its first token with nothing prefilled.
    fn has_logits(&self) -> bool;
}

/// What prefix reuse asks of the engine. The state it manages is the full-attention K/V (indexed by position, so
/// `truncate` rewinds it by itself) plus the recurrent state (conv state and the sliding-window ring), which no
/// truncate can rewind: only `restore` of a snapshot taken at that exact position does. The real implementation
/// (gj36.2.14) maps as follows:
/// - `reset`: `Engine::reset()` (zeroes the conv state). `prefill(.., 0)` follows, as `Session::new` does.
/// - `prefill(toks, from)`: `Session::resume(eng, tk, from)` then `Session::prefill(toks)`. `toks` is never empty and
///   `from` equals the context's `n_past`. The next-token logits are those of the last prefilled token.
/// - `snapshot`: `Engine::snapshot()` (about 164 MiB at a full window) plus a copy of `eng.logits()` (`n_vocab` f32,
///   under 1 MB) and the position. `Engine::snapshot` alone has neither.
/// - `restore`: check that both buffers have the snapshot's lengths (`Engine::restore` copies the snapshot's length
///   without checking), then `Engine::restore()`, then write the stored logits back into the engine's logits
///   buffer. On a mismatch, return `Err` and leave the engine untouched. After `restore` and `truncate(pos)`,
///   `eng.logits()` are the logits at `pos`, which is what sampled mode reads.
/// - `first_token`: what `Session::prefill` returns, the greedy token for the current logits (`argmax` of
///   `eng.logits()`). It is the `first` argument of `Session::generate`. It fails when the logits are not those of
///   the current position, for instance after a `truncate` that no snapshot with logits stands behind.
/// - `truncate(n)`: set the context's `n_past` to `n` (the next `Session::resume` takes it). Valid only right after a
///   `restore` of the snapshot taken at `n`, or at the current `n_past`.
pub trait EngineContext {
    type Snapshot: SnapshotInfo;
    /// Forget everything: the next `prefill` starts at position 0.
    fn reset(&mut self);
    /// Feed `toks` (at least one) at positions `from..from + toks.len()`. `from` is the context's current `n_past`.
    fn prefill(&mut self, toks: &[u32], from: usize) -> Result<(), CtxError>;
    /// Copy the recurrent state and the logits at the current position.
    fn snapshot(&mut self) -> Result<Self::Snapshot, CtxError>;
    /// Put the recurrent state (and, when the snapshot has them, the logits) back as they were when `s` was taken.
    /// All or nothing.
    fn restore(&mut self, s: &Self::Snapshot) -> Result<(), CtxError>;
    /// Move the context position back to `n_past`.
    fn truncate(&mut self, n_past: usize);
    /// The greedy next token of the context as it stands. Err when its logits are not those of its position.
    fn first_token(&self) -> Result<u32, CtxError>;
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
    count: std::rc::Rc<SnapCount>,
}

impl SnapshotInfo for FakeSnapshot {
    fn pos(&self) -> usize {
        self.pos
    }
    fn has_logits(&self) -> bool {
        self.logits.is_some()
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
        }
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

    fn snapshot(&mut self) -> Result<FakeSnapshot, CtxError> {
        self.calls.push(CtxCall::Snapshot);
        let live = self.count.live.get() + 1;
        self.count.live.set(live);
        self.count.peak.set(self.count.peak.get().max(live));
        let logits = if self.carry_logits && self.logits_valid() { self.logits } else { None };
        Ok(FakeSnapshot { pos: self.kv.len(), rec: self.rec, logits, count: self.count.clone() })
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
}
