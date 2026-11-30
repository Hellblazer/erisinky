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
//! - Prefill is made in chunks and `cancelled()` is asked before each (`EngineContext::prefill_until`), so a client that
//!   leaves during prefill is noticed at the next chunk boundary, and each of those checks marks the engine alive for
//!   `/health`.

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
    /// Prompt tokens the engine did not have to prefill because the context already held them (`usage.prompt_tokens_details.
    /// cached_tokens`): `prompt_tokens` minus what was fed.
    pub cached_tokens: usize,
}

/// What the engine reports about itself between jobs, for `/health`. The server publishes it as one snapshot behind a
/// mutex after every job, so `/health` reads numbers and never asks the engine thread.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EngineStats {
    /// Tokens the context holds now.
    pub committed_tokens: usize,
    /// Every request that reached the engine: served, cancelled (in the prefill or in the decode) and failed alike. It is
    /// the engine's own request number, so it is larger than the sum of the plan counters below, and a ratio over it
    /// (`malformed_tool_calls` per request, say) uses that larger denominator.
    pub requests: usize,
    /// Checkpoint restores that left part of the prompt to prefill (`prefix::PrefixStats::rollbacks`).
    pub rollbacks: usize,
    /// Restores at the request's end, nothing prefilled (retries).
    pub exact_restores: usize,
    /// Requests that had to prefill everything again for want of a usable checkpoint.
    pub full_reprefills: usize,
    /// Parked-context store (gj36.3.1, `prefix::PrefixStats`): contexts parked, swapped in, evicted and not parked.
    pub parks: usize,
    pub swaps: usize,
    pub evictions: usize,
    pub park_skips: usize,
    /// Bytes the parked contexts hold now, and how many there are.
    pub parked_bytes: usize,
    pub parked_entries: usize,
    /// The pinned head (bead eza3, `prefix::PrefixCache`): snapshots taken, requests served from it, and the tokens
    /// and host bytes it holds now (0 when there is none). Its bytes are not in `parked_bytes`.
    pub pins: usize,
    pub pin_restores: usize,
    pub pin_tokens: usize,
    pub pin_bytes: usize,
    /// Tool-call blocks the output parser could not parse and passed through as content, since the process started
    /// (bead qa5c). The rate is this over `requests`.
    pub malformed_tool_calls: usize,
    /// Requests whose client left during the prefill (bead ri8y). They are in `requests` (every request that reached the
    /// engine) but in none of `rollbacks`, `exact_restores`, `full_reprefills`, `pins`, `pin_restores` or the cache's own
    /// request and cold-start counts, which are what was served. A retry of the same prompt is then served as an append
    /// from where the prefill stopped, so `full_reprefills` and the cold-start count do not count that conversation's
    /// start a second time, or at all when the first attempt was the one cancelled.
    pub cancelled_prefills: usize,
}

/// What a running job sees of its client. Both methods are cheap and never block.
pub trait JobSink {
    /// True once the client is gone (a write failed, or its socket closed) or the server is dropping the job.
    /// The engine checks it before every prefill chunk and before every token and stops at once; whatever it returns
    /// afterwards is discarded. Each call also marks the engine alive for `/health`.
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

    /// The engine's own counters, read by the engine thread after each job (`EngineStats`). The default reports none.
    fn stats(&self) -> EngineStats {
        EngineStats::default()
    }
}

/// A boxed engine is an engine, which is what the factory given to `server::spawn_with` returns.
impl<T: EngineApi + ?Sized> EngineApi for Box<T> {
    fn generate(&mut self, req: &ChatRequest, prompt: &Prompt, sink: &mut dyn JobSink) -> Result<GenSummary, ApiError> {
        (**self).generate(req, prompt, sink)
    }

    fn stats(&self) -> EngineStats {
        (**self).stats()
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
    /// What the snapshot counts against the parked-context cap, in bytes (gj36.3.1).
    fn size(&self) -> usize;
}

/// A host copy of the full-attention K/V rows for positions `0..n` (gj36.3.1). The real one is one `Vec` per
/// `(slot, K|V, group)` block, `n * HD` fp16 values each, so it does not depend on the engine buffer's current
/// capacity; the fake keeps the token list. Only the context that made it reads it back.
pub struct KvCopy {
    n: usize,
    blocks: Vec<Vec<u8>>,
    size: usize,
}

impl KvCopy {
    /// Nothing: what `exchange_kv` takes when there is nothing to put in.
    pub fn empty() -> Self {
        KvCopy { n: 0, blocks: Vec::new(), size: 0 }
    }

    /// A copy of `n` positions that counts as `size` bytes, holding no rows. For tests of what holds copies.
    pub fn of_size(n: usize, size: usize) -> Self {
        KvCopy { n, blocks: Vec::new(), size }
    }

    /// Positions it covers.
    pub fn n(&self) -> usize {
        self.n
    }

    /// Bytes it counts against the parked-context cap.
    pub fn size(&self) -> usize {
        self.size
    }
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
    /// `prefill` that asks `cancelled` before each of the engine's prefill chunks and stops when it says true (bead
    /// ri8y). Returns how many of `toks` were fed: all of them unless cancelled, and then a whole number of chunks
    /// (0 when it was cancelled before the first). The context is left at `from + fed`: valid, with the K/V and the
    /// recurrent state of that position and no logits unless all of `toks` were fed. The default checks once, before
    /// the whole prefill, for a context that has no chunks of its own.
    fn prefill_until(&mut self, toks: &[u32], from: usize, cancelled: &dyn Fn() -> bool) -> Result<usize, CtxError> {
        if cancelled() {
            return Ok(0);
        }
        self.prefill(toks, from)?;
        Ok(toks.len())
    }
    /// Copy the recurrent state and the logits at the current position.
    fn snapshot(&mut self) -> Result<Self::Snapshot, CtxError>;
    /// Put the recurrent state (and, when the snapshot has them, the logits) back as they were when `s` was taken.
    /// All or nothing.
    fn restore(&mut self, s: &Self::Snapshot) -> Result<(), CtxError>;
    /// Move the context position back to `n_past`.
    fn truncate(&mut self, n_past: usize);
    /// The greedy next token of the context as it stands. Err when its logits are not those of its position.
    fn first_token(&self) -> Result<u32, CtxError>;
    /// Bytes `export_kv(n)` would hold, without making it (gj36.3.1: room is made before the copy is).
    fn kv_size(&self, n: usize) -> usize;
    /// Bytes one `snapshot` holds.
    fn snapshot_size(&self) -> usize;
    /// Copy the full-attention K/V rows `0..n` (the context's own, `n <= n_past`). The recurrent state is not part of
    /// it: a context is parked with a snapshot beside the copy.
    fn export_kv(&mut self, n: usize) -> Result<KvCopy, CtxError>;
    /// Swap the full-attention K/V with a parked context's: write `kv`'s rows in as positions `0..kv.n()` and leave a
    /// copy of the rows `0..live_n` that were there in its place (`live_n` is 0 to keep nothing, and then `kv` comes
    /// back empty). `kv` must hold rows. The context's position becomes `kv.n()`. The recurrent state and
    /// the logits are NOT touched and no longer describe the position: the caller must `restore` the snapshot taken
    /// at `kv.n()` before anything is prefilled or sampled. All or nothing: on `Err` neither side has changed. Done
    /// block by block so the two copies are never both whole in memory.
    fn exchange_kv(&mut self, kv: &mut KvCopy, live_n: usize) -> Result<(), CtxError>;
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

// ======================================================================================================================
// gj36.2.14: the real engine. `EngineCtx` puts `Engine` and `Session` behind `EngineContext` (what prefix reuse
// drives); `RealEngine` owns an `EngineCtx` and a `PrefixCache` and implements `EngineApi` on top of them. Dense FP16
// K/V only: no kv8, no kv-disk, no sparse pool (the caller loads the engine with `Engine::load_with(path, ctx, false)`).
// ======================================================================================================================

use super::guard::PromptTokens;
use super::parse::{OutputParser, Specials};
use super::prefix::{PrefixCache, PrefixReport, PrepareError};
use super::reqlog::{now_ms, Outcome, RequestLine};
use crate::engine::{Engine, EXT, HD, N_SLOT, NKV};
use objc2_metal::MTLBuffer;
use crate::sampler::Sampler;
use crate::session::Session;
use crate::tokenizer::Tokenizer;
use std::sync::OnceLock;

/// The tokenizer, shared between the connection threads (which render and tokenize prompts) and the engine thread.
/// It is filled by the engine factory once the model is loaded, before `StaticState::set_loaded(true)`; the chat
/// route refuses requests until then, so a connection thread never sees it empty on a real request.
pub type SharedTokenizer = Arc<OnceLock<Tokenizer>>;

/// `PromptTokens` for the real server: `convert::prompt_tokens_with` over the shared tokenizer, with the
/// `--effort` flag as the default effort of a request that names none.
pub struct ServerPrompts {
    pub tk: SharedTokenizer,
    pub default_effort: Option<f64>,
}

impl ServerPrompts {
    /// The text of the prompt the server would tokenize for `req`, with the server's default effort applied. Needs no
    /// tokenizer, so what the flags put into a prompt can be tested without the model.
    pub fn prompt_text(&self, req: &ChatRequest) -> Result<String, ApiError> {
        super::convert::render_prompt_segments_with(req, self.default_effort).map(|s| super::render::segments_text(&s))
    }
}

impl PromptTokens for ServerPrompts {
    fn tokens(&self, req: &ChatRequest) -> Result<Vec<u32>, ApiError> {
        match self.tk.get() {
            Some(tk) => super::convert::prompt_tokens_with(tk, req, self.default_effort),
            None => Err(server_error(503, "model is not loaded yet")),
        }
    }

    fn tokens_with_head(&self, req: &ChatRequest) -> Result<(Vec<u32>, usize), ApiError> {
        match self.tk.get() {
            Some(tk) => super::convert::prompt_tokens_head_with(tk, req, self.default_effort),
            None => Err(server_error(503, "model is not loaded yet")),
        }
    }
}

fn server_error(status: u16, message: impl Into<String>) -> ApiError {
    ApiError { status, error_type: "server_error", code: None, message: message.into() }
}

pub const DEFAULT_TEMPERATURE: f32 = 1.0;
pub const DEFAULT_TOP_P: f32 = 0.95;
pub const DEFAULT_TOP_K: usize = 64;

/// How one request samples: its own fields over the defaults 1.0, 0.95 and 64. A temperature of 0, below zero or under
/// `sampler::GREEDY_BELOW` is greedy; a `top_k` of 0 turns the top-k cut off.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sampling {
    pub temp: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub seed: u64,
}

impl Sampling {
    /// `base_seed` and `id` give a request without a `seed` its own non-zero one, so two such requests differ
    /// and a run is still reproducible from the base seed.
    pub fn for_request(req: &ChatRequest, base_seed: u64, id: u64) -> Sampling {
        Sampling {
            temp: req.temperature.map_or(DEFAULT_TEMPERATURE, |t| t as f32),
            top_p: req.top_p.map_or(DEFAULT_TOP_P, |p| p as f32),
            // 0 is "off", as in llama.cpp: every token stays a candidate (`Sampler::sample`).
            top_k: req.top_k.map_or(DEFAULT_TOP_K, |k| crate::sampler::top_k_capped(k, usize::MAX)),
            seed: request_seed(req.seed, base_seed, id),
        }
    }

    /// Temperature 0 (or under `sampler::GREEDY_BELOW`, where the softmax would overflow) decodes the argmax.
    pub fn greedy(&self) -> bool {
        !(self.temp >= crate::sampler::GREEDY_BELOW)
    }
}

/// The request's `seed`, else one derived from the server's base seed and the request number (splitmix64). Never 0.
pub fn request_seed(seed: Option<i64>, base: u64, id: u64) -> u64 {
    let s = match seed {
        Some(s) => s as u64,
        None => {
            let mut z = base.wrapping_add(id.wrapping_mul(0x9E37_79B9_7F4A_7C15));
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
    };
    if s == 0 {
        0x9E37_79B9_7F4A_7C15
    } else {
        s
    }
}

/// Index of the largest value; the lowest index on a tie.
pub fn argmax(v: &[f32]) -> u32 {
    let mut best = 0usize;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best as u32
}

/// Can a snapshot of `snap` (conv state, ring) byte lengths, with `logits` stored floats, be written back into an
/// engine whose live buffers are `live` and whose vocabulary is `n_vocab`? `Engine::restore` copies the snapshot's
/// length without looking at the target, and the ring is reallocated when the K/V cache grows, so a stale snapshot
/// would write past the new buffer. Both lengths are compared, and a mismatch writes nothing.
pub fn check_restore(snap: (usize, usize), live: (usize, usize), logits: Option<usize>, n_vocab: usize) -> Result<(), CtxError> {
    if snap.0 != live.0 {
        return Err(CtxError::new(format!("snapshot conv state is {} bytes, the engine's is {}", snap.0, live.0)));
    }
    if snap.1 != live.1 {
        return Err(CtxError::new(format!("snapshot window ring is {} bytes, the engine's is {}", snap.1, live.1)));
    }
    match logits {
        Some(n) if n != n_vocab => Err(CtxError::new(format!("snapshot logits are {n} floats, the vocabulary is {n_vocab}"))),
        _ => Ok(()),
    }
}

/// One line of the `--token-log` file: the ids, space-separated.
pub fn token_line(ids: &[u32]) -> String {
    ids.iter().map(u32::to_string).collect::<Vec<_>>().join(" ")
}

/// Append one request's generated ids to `path` as a line (see `token_log_ids` for which ids). The file is opened in
/// append mode, so lines of earlier runs stay.
pub fn append_token_log(path: &str, ids: &[u32]) -> std::io::Result<()> {
    use std::io::Write;
    let mut f = std::fs::OpenOptions::new().create(true).append(true).open(path)?;
    writeln!(f, "{}", token_line(ids))
}

/// The ids a token log line holds for a finished turn: every sampled token the output saw, in order. The end-of-sampling
/// token is left out, in `serve-openai` and in `run --token-log` alike: `Session::generate` consumes it before `on_token`,
/// so `run`'s log never has it. The context may hold it (a greedy step already in flight feeds it) or not (a sampled one
/// is never fed); the log line leaves it out either way, which makes it the same ids a client's next request carries
/// back for this turn (gj36.2.17 S5). `tokens` is `TurnTap::finish`'s record,
/// `stopped_on_eos` is `TurnTap::stopped_on_eos`.
pub fn token_log_ids(tokens: &[u32], stopped_on_eos: bool) -> &[u32] {
    if stopped_on_eos {
        &tokens[..tokens.len().saturating_sub(1)]
    } else {
        tokens
    }
}

/// What a finished generation reports, for `RequestLine` (`reqlog.rs`).
#[derive(Debug, Clone, Copy)]
pub struct DecodeReport {
    pub prompt_secs: f64,
    pub decode_tokens: usize,
    pub decode_secs: f64,
    pub peak_ctx: usize,
    pub finish: FinishReason,
    /// Tool-call blocks of this reply that did not parse (`OutputParser::malformed_calls`).
    pub malformed_calls: usize,
}

/// Sits between `Session::generate`'s `on_token` and the sink: records the ids, feeds the output parser, checks for a
/// cancel before each token, and works out how the generation ended. `Session::generate` stops on the end-of-sampling
/// token before it calls `on_token` for it, so the stop token is added in `finish` from the count `generate` returns.
pub struct TurnTap<'a> {
    parser: OutputParser,
    sink: &'a mut dyn JobSink,
    decode: &'a dyn Fn(u32) -> Vec<u8>,
    eos: u32,
    tokens: Vec<u32>,
    calls: usize,
    cancelled: bool,
}

impl<'a> TurnTap<'a> {
    pub fn new(sp: Specials, sink: &'a mut dyn JobSink, decode: &'a dyn Fn(u32) -> Vec<u8>) -> Self {
        TurnTap { parser: OutputParser::new(sp), sink, decode, eos: sp.eos, tokens: Vec::new(), calls: 0, cancelled: false }
    }

    /// The `on_token` closure body. The token is recorded first, whatever the answer, because the engine has already
    /// sampled it and, in greedy mode, goes on to feed it: the context holds it, so the record must too. Returns
    /// false when the client is gone, which stops `generate` at once.
    pub fn on_token(&mut self, t: u32) -> bool {
        self.calls += 1;
        self.tokens.push(t);
        if self.sink.cancelled() {
            self.cancelled = true;
            return false;
        }
        let bytes = (self.decode)(t);
        for d in self.parser.push(t, &bytes) {
            self.sink.delta(d);
        }
        true
    }

    /// True when `Session::generate`, which sampled `generated` tokens, stopped on the end-of-sampling token: it counted
    /// one `on_token` never saw. The token is then the last of `finish`'s record.
    pub fn stopped_on_eos(&self, generated: usize) -> bool {
        generated > self.calls
    }

    /// True when `on_token` met a cancel and stopped the generation.
    pub fn was_cancelled(&self) -> bool {
        self.cancelled
    }

    /// `generated` is what `Session::generate` returned: how many tokens it sampled. More than `on_token` saw means it
    /// stopped on the end-of-sampling token. Returns every sampled token in order and why the turn ended: `Stop` or
    /// `ToolCalls` after the end token, `Length` for the budget, the context room or a cancel.
    pub fn finish(self, generated: usize) -> (Vec<u32>, FinishReason) {
        let (tokens, reason, _) = self.finish_counted(generated);
        (tokens, reason)
    }

    /// `finish`, and how many tool-call blocks of the reply were malformed (counted after the last block closed).
    pub fn finish_counted(mut self, generated: usize) -> (Vec<u32>, FinishReason, usize) {
        if generated > self.calls {
            self.tokens.push(self.eos);
            for d in self.parser.push(self.eos, &[]) {
                self.sink.delta(d);
            }
        }
        let (rest, reason) = self.parser.finish();
        for d in rest {
            self.sink.delta(d);
        }
        (self.tokens, reason, self.parser.malformed_calls())
    }
}

/// A checkpoint of the engine: the conv state and window ring (`Engine::snapshot`) with the logits at its position.
pub struct RealSnapshot {
    pos: usize,
    state: (Vec<u8>, Vec<u8>),
    logits: Option<Vec<f32>>,
}

impl SnapshotInfo for RealSnapshot {
    fn pos(&self) -> usize {
        self.pos
    }
    fn has_logits(&self) -> bool {
        self.logits.is_some()
    }
    fn size(&self) -> usize {
        self.state.0.len() + self.state.1.len() + self.logits.as_ref().map_or(0, |l| l.len() * 4)
    }
}

/// `Engine` + `Session` behind `EngineContext`.
///
/// `n_past` is the number of tokens whose K/V the engine holds. `logits_at` is the position the engine's live logits
/// belong to (`None` when they belong to no position the context can name, as after `reset` or a `truncate` without a
/// matching snapshot): `first_token` answers only when it equals `n_past`. A `Session` is built per call with
/// `Session::resume`, so its private pending token never outlives a job; after a generation the position is the
/// session's `n_past`.
pub struct EngineCtx {
    eng: Engine,
    tk: SharedTokenizer,
    n_past: usize,
    logits_at: Option<usize>,
}

impl EngineCtx {
    pub fn new(eng: Engine, tk: SharedTokenizer) -> Self {
        EngineCtx { eng, tk, n_past: 0, logits_at: None }
    }

    fn tokenizer(&self) -> &Tokenizer {
        self.tk.get().expect("the tokenizer is set before the first job")
    }

    pub fn n_past(&self) -> usize {
        self.n_past
    }

    /// The position the engine's live logits belong to, `None` when they belong to none the context can name.
    pub fn logits_at(&self) -> Option<usize> {
        self.logits_at
    }

    /// The engine under the context, for a harness that steps and reads logits itself (`examples/g1c_prefix_check.rs`).
    /// A caller that steps the engine past `n_past` leaves the context's own bookkeeping behind: `reset` or `prefill`
    /// from 0 before using the context again.
    pub fn engine(&self) -> &Engine {
        &self.eng
    }
}

impl EngineContext for EngineCtx {
    type Snapshot = RealSnapshot;

    fn reset(&mut self) {
        self.eng.reset();
        self.n_past = 0;
        self.logits_at = None;
    }

    fn prefill(&mut self, toks: &[u32], from: usize) -> Result<(), CtxError> {
        self.prefill_until(toks, from, &|| false).map(|_| ())
    }

    fn prefill_until(&mut self, toks: &[u32], from: usize, cancelled: &dyn Fn() -> bool) -> Result<usize, CtxError> {
        if toks.is_empty() {
            return Err(CtxError::new("prefill of no tokens"));
        }
        if from != self.n_past {
            return Err(CtxError::new(format!("prefill from {from} but the context is at {}", self.n_past)));
        }
        if from + toks.len() >= self.eng.max_ctx {
            return Err(CtxError::new(format!("{} tokens from {from} do not fit a context of {}", toks.len(), self.eng.max_ctx)));
        }
        self.logits_at = None;
        let mut sess = Session::resume(&self.eng, self.tokenizer(), from);
        let done = sess.prefill_until(toks, cancelled);
        self.n_past = sess.n_past;
        // the logits are those of the last position of the last chunk: there only when every token was fed
        self.logits_at = done.next.map(|_| self.n_past);
        Ok(done.fed)
    }

    fn snapshot(&mut self) -> Result<RealSnapshot, CtxError> {
        let logits = (self.logits_at == Some(self.n_past)).then(|| self.eng.logits().to_vec());
        Ok(RealSnapshot { pos: self.n_past, state: self.eng.snapshot(), logits })
    }

    fn restore(&mut self, s: &RealSnapshot) -> Result<(), CtxError> {
        check_restore((s.state.0.len(), s.state.1.len()), self.eng.state_lens(), s.logits.as_ref().map(Vec::len), self.eng.n_vocab)?;
        self.eng.restore(&s.state);
        if let Some(l) = &s.logits {
            self.eng.set_logits(l);
            self.logits_at = Some(s.pos);
        } else {
            self.logits_at = None;
        }
        Ok(())
    }

    fn truncate(&mut self, n_past: usize) {
        self.n_past = n_past;
    }

    fn first_token(&self) -> Result<u32, CtxError> {
        if self.logits_at == Some(self.n_past) {
            Ok(argmax(self.eng.logits()))
        } else {
            Err(CtxError::new("the logits are not those of the context's position"))
        }
    }

    fn kv_size(&self, n: usize) -> usize {
        self.kv_blocks() * n * HD * self.eng.kvb
    }

    fn snapshot_size(&self) -> usize {
        let (cs, ring) = self.eng.state_lens();
        cs + ring + self.eng.n_vocab * 4
    }

    fn export_kv(&mut self, n: usize) -> Result<KvCopy, CtxError> {
        if n > self.n_past {
            return Err(CtxError::new(format!("export of {n} positions from a context of {}", self.n_past)));
        }
        Ok(self.copy_rows(n))
    }

    fn exchange_kv(&mut self, kv: &mut KvCopy, live_n: usize) -> Result<(), CtxError> {
        let (n_in, nblk, row) = (kv.n, self.kv_blocks(), HD * self.eng.kvb);
        if live_n > self.n_past {
            return Err(CtxError::new(format!("exchange of {live_n} live positions from a context of {}", self.n_past)));
        }
        if n_in == 0 || n_in >= self.eng.max_ctx {
            return Err(CtxError::new(format!("a K/V copy of {n_in} positions does not fit a context of {}", self.eng.max_ctx)));
        }
        if kv.blocks.len() != nblk || kv.blocks.iter().any(|b| b.len() != n_in * row) {
            return Err(CtxError::new("a K/V copy of another shape"));
        }
        // Nothing may be in flight (the engine thread waited for the last step); growing reallocates the buffer.
        self.eng.reserve(n_in, false);
        let cap = self.eng.full_cap.get();
        let buf = self.eng.kv_full.borrow();
        let base = buf.contents().as_ptr() as *mut u8;
        let mut size = 0;
        for (b, rows) in kv.blocks.iter_mut().enumerate() {
            // every `(slot, K|V, group)` block is `cap` rows of `HD` values, `cap` being the buffer's current capacity
            let at = unsafe { base.add(b * cap * row) };
            let mut out = vec![0u8; live_n * row];
            unsafe {
                std::ptr::copy_nonoverlapping(at, out.as_mut_ptr(), out.len());
                std::ptr::copy_nonoverlapping(rows.as_ptr(), at, rows.len());
            }
            size += out.len();
            *rows = out;
        }
        drop(buf);
        kv.n = live_n;
        kv.size = size;
        self.n_past = n_in;
        self.logits_at = None;
        Ok(())
    }
}

impl EngineCtx {
    /// `(slot, K|V, group)` blocks of the full-attention cache.
    fn kv_blocks(&self) -> usize {
        let n_swa = self.eng.slot_kind.iter().filter(|k| k.0).count();
        (N_SLOT - n_swa) * 2 * NKV
    }

    /// The rows `0..n` of every block, copied out of the cache.
    fn copy_rows(&self, n: usize) -> KvCopy {
        let row = HD * self.eng.kvb;
        let cap = self.eng.full_cap.get();
        let buf = self.eng.kv_full.borrow();
        let base = buf.contents().as_ptr() as *const u8;
        let blocks: Vec<Vec<u8>> = (0..self.kv_blocks())
            .map(|b| {
                let mut v = vec![0u8; n * row];
                unsafe { std::ptr::copy_nonoverlapping(base.add(b * cap * row), v.as_mut_ptr(), v.len()) };
                v
            })
            .collect();
        let size = blocks.iter().map(Vec::len).sum();
        KvCopy { n, blocks, size }
    }
}

/// Options of `RealEngine` that are not the model.
pub struct RealOptions {
    /// Append each request's generated ids here, one line per request.
    pub token_log: Option<String>,
    /// Seed material for requests that send no `seed`.
    pub seed: u64,
    /// Bytes of host memory for parked contexts (gj36.3.1, `--park-bytes`); 0 turns parking off.
    pub park_bytes: usize,
    /// Keep a snapshot at the end of the tool declaration (bead eza3, `--no-pin-head` turns it off).
    pub pin_head: bool,
}

/// The `EngineApi` of `serve-openai`: prefix reuse over an `EngineCtx`, then `Session::generate` into the sink.
pub struct RealEngine {
    ctx: EngineCtx,
    specials: Specials,
    cache: PrefixCache<RealSnapshot>,
    opts: RealOptions,
    next_id: u64,
    /// Malformed tool-call blocks over every request served (`EngineStats::malformed_tool_calls`).
    malformed_total: usize,
    log: Box<dyn FnMut(&str)>,
}

impl RealEngine {
    /// Build the tokenizer from the engine's GGUF, publish it in `tk` (the connection threads tokenize through it),
    /// size the window ring to its final size so a snapshot's buffers keep their length for the life of the process, and
    /// log request lines to stderr as `[inkling] <line>`.
    pub fn new(eng: Engine, tk: SharedTokenizer, opts: RealOptions) -> Result<RealEngine, String> {
        let tokenizer = Tokenizer::load(&eng.g);
        let specials = Specials::from_tokenizer(&tokenizer)?;
        if tk.set(tokenizer).is_err() {
            return Err("the shared tokenizer was already set".into());
        }
        // The ring and the K/V grow with the context (`Engine::reserve`), and a snapshot taken at 100 tokens is a
        // different size from one taken at 2000. Growing the ring to the window now makes every snapshot the same size.
        eng.reserve(EXT.min(eng.max_ctx), false);
        Ok(RealEngine {
            ctx: EngineCtx::new(eng, tk),
            specials,
            // The cache's own per-request line is silenced: this engine writes one line per request, with the
            // generation fields the cache does not know (`RequestLine`).
            cache: PrefixCache::new(|_| {}).with_parking(opts.park_bytes, |l| eprintln!("[inkling] {l}")).with_pin(opts.pin_head),
            opts,
            next_id: 0,
            malformed_total: 0,
            log: Box::new(|l| eprintln!("[inkling] {l}")),
        })
    }

    /// Where the request lines go (the default is stderr).
    pub fn with_log(mut self, log: impl FnMut(&str) + 'static) -> Self {
        self.log = Box::new(log);
        self
    }

    pub fn ctx(&self) -> &EngineCtx {
        &self.ctx
    }

    pub fn cache(&self) -> &PrefixCache<RealSnapshot> {
        &self.cache
    }

    /// Forget what the context holds: the next request is a cold start. For tests that compare a reused prefix with a
    /// fresh prefill on the same engine.
    pub fn forget(&mut self) {
        self.cache.invalidate();
        self.cache.clear_parked();
        self.cache.clear_pin();
    }

    /// The request line and the summary of a request whose client left before anything was generated, during the prefill
    /// or just after it (`prefix.prefilled_tokens` is what was fed).
    fn cancelled_in_prefill(&mut self, id: &str, prefix: &PrefixReport, prompt_secs: f64, n_prompt: usize) -> GenSummary {
        let d = DecodeReport { prompt_secs, decode_tokens: 0, decode_secs: 0.0, peak_ctx: self.ctx.n_past, finish: FinishReason::Length, malformed_calls: 0 };
        self.ok_line(id, Outcome::Cancelled, prefix, &d);
        // `cached_tokens` is what the context already held and this request reused: the tokens it holds now less the ones
        // this prefill fed. A prefill cancelled halfway holds fewer than the prompt, so `n_prompt - prefilled` would count
        // tokens that were neither held nor fed.
        let held = self.ctx.n_past;
        GenSummary { finish: FinishReason::Length, prompt_tokens: n_prompt, completion_tokens: 0, cached_tokens: prefix.cached_after_cancel(held) }
    }

    fn fail(&mut self, id: &str, prompt_tokens: usize, e: ApiError) -> ApiError {
        let line = RequestLine { ts_ms: now_ms(), id: Some(id), outcome: Outcome::Error, status: Some(e.status), prompt_tokens: Some(prompt_tokens), prefix: None, gen: None };
        (self.log)(&line.render());
        e
    }

    /// One request line, at the end of a request that got as far as the engine's prefix step.
    fn ok_line(&mut self, id: &str, outcome: Outcome, prefix: &PrefixReport, d: &DecodeReport) {
        let status = (outcome == Outcome::Ok).then_some(200);
        let line = RequestLine { ts_ms: now_ms(), id: Some(id), outcome, status, prompt_tokens: None, prefix: Some(prefix), gen: Some(d) };
        (self.log)(&line.render());
    }
}

impl EngineApi for RealEngine {
    fn stats(&self) -> EngineStats {
        let s = self.cache.stats();
        EngineStats {
            committed_tokens: self.cache.committed().len(),
            requests: self.next_id as usize,
            rollbacks: s.rollbacks,
            exact_restores: s.exact_restores,
            full_reprefills: s.full_reprefills,
            parks: s.parks,
            swaps: s.swaps,
            evictions: s.evictions,
            park_skips: s.park_skips,
            parked_bytes: self.cache.parked_bytes(),
            parked_entries: self.cache.parked_len(),
            pins: s.pins,
            pin_restores: s.pin_restores,
            pin_tokens: self.cache.pin_tokens(),
            pin_bytes: self.cache.pin_bytes(),
            malformed_tool_calls: self.malformed_total,
            cancelled_prefills: s.cancelled_prefills,
        }
    }

    fn generate(&mut self, req: &ChatRequest, prompt: &Prompt, sink: &mut dyn JobSink) -> Result<GenSummary, ApiError> {
        self.next_id += 1;
        let id = self.next_id.to_string();
        let max_ctx = self.ctx.eng.max_ctx;
        let started = Instant::now();

        // Prefix reuse. `fit` runs once the plan is chosen and before the engine is touched, with the position and
        // suffix the plan leaves; its last answer is the budget to generate under.
        let mut budget = 0usize;
        // The prefill asks the sink between chunks, so a client that leaves during a long one stops it there (bead ri8y).
        let gone = || sink.cancelled();
        let prepared = self.cache.prepare_cancellable(&mut self.ctx, &id, &prompt.ids, prompt.head, &mut |n_past, new| {
            budget = prompt.fit(n_past, new, max_ctx)?;
            Ok(())
        }, &gone);
        let prefix = match prepared {
            Ok(r) => r,
            Err(PrepareError::Cancelled(prefix)) => {
                // The cache already holds the tokens fed so far and describes them; nothing is outstanding.
                return Ok(self.cancelled_in_prefill(&id, &prefix, started.elapsed().as_secs_f64(), prompt.ids.len()));
            }
            Err(PrepareError::Guard(e)) => return Err(self.fail(&id, prompt.ids.len(), e)),
            Err(PrepareError::Ctx(e)) => {
                let e = server_error(500, format!("engine: {e}"));
                return Err(self.fail(&id, prompt.ids.len(), e));
            }
        };
        let prompt_secs = started.elapsed().as_secs_f64();
        let n_prompt = prompt.ids.len();

        // A client that left during prefill gets nothing generated; the context is the prompt, and that is a valid
        // thing to keep.
        if sink.cancelled() {
            let _ = self.cache.finish(&[], self.ctx.n_past);
            return Ok(self.cancelled_in_prefill(&id, &prefix, prompt_secs, n_prompt));
        }

        let first = match self.ctx.first_token() {
            Ok(t) => t,
            Err(e) => {
                self.cache.invalidate();
                let e = server_error(500, format!("engine: {e}"));
                return Err(self.fail(&id, n_prompt, e));
            }
        };

        let sp = Sampling::for_request(req, self.opts.seed, self.next_id);
        let eng = &self.ctx.eng;
        let tk = self.ctx.tokenizer();
        let mut sampler = Sampler::new(sp.temp, sp.top_k, sp.top_p, eng.softcap, sp.seed);
        let mut sess = Session::resume(eng, tk, self.ctx.n_past);
        let decode = |t: u32| tk.decode_bytes(t);
        let mut tap = TurnTap::new(self.specials, sink, &decode);
        // `first` is the greedy token; sampled mode draws its own first token from the live logits inside `generate`.
        // `max_tokens` counts thinking tokens, and `generate` always emits one token, so the floor is 1.
        let n = sess.generate(first, budget.max(1), &mut sampler, |t| tap.on_token(t));
        let (n_past, decode_secs) = (sess.n_past, sess.stats.gen_time.as_secs_f64());
        let cancelled = tap.was_cancelled();
        let stopped_on_eos = tap.stopped_on_eos(n);
        let (tokens, finish, malformed_calls) = tap.finish_counted(n);
        self.malformed_total += malformed_calls;
        self.ctx.n_past = n_past;
        self.ctx.logits_at = Some(n_past);
        // Cannot fail for a count `generate` produced; if it does the cache invalidates itself and the next request
        // starts cold.
        let _ = self.cache.finish(&tokens, n_past);

        if let Some(path) = &self.opts.token_log {
            if let Err(e) = append_token_log(path, token_log_ids(&tokens, stopped_on_eos)) {
                eprintln!("[inkling] WARN token log {path}: {e}");
            }
        }
        let d = DecodeReport { prompt_secs, decode_tokens: n, decode_secs, peak_ctx: n_past, finish, malformed_calls };
        let outcome = if cancelled { Outcome::Cancelled } else { Outcome::Ok };
        self.ok_line(&id, outcome, &prefix, &d);
        Ok(GenSummary { finish, prompt_tokens: n_prompt, completion_tokens: n, cached_tokens: n_prompt - prefix.prefilled_tokens })
    }
}

#[cfg(test)]
mod real_tests {
    use super::*;
    use crate::openai::parse::{Delta, FinishReason};
    use crate::openai::prefix::PrefixReport;
    use crate::openai::request::parse_chat_request;

    const S: Specials = Specials::INKLING;

    fn req(extra: &str) -> ChatRequest {
        let body = format!(r#"{{"model": "m", "messages": [{{"role": "user", "content": "hi"}}]{extra}}}"#);
        parse_chat_request(body.as_bytes()).unwrap_or_else(|e| panic!("{e}\n{body}"))
    }

    // ---- sampling: the request's fields over 1.0, 0.95, 64; temperature 0 is greedy

    #[test]
    fn sampling_defaults_are_one_point_nought_point_nine_five_and_sixty_four() {
        let s = Sampling::for_request(&req(""), 1, 1);
        assert_eq!((s.temp, s.top_p, s.top_k), (1.0, 0.95, 64));
        assert!(!s.greedy());
    }

    #[test]
    fn sampling_takes_the_request_fields_and_temperature_zero_is_greedy() {
        let s = Sampling::for_request(&req(r#", "temperature": 0.3, "top_p": 0.5, "top_k": 7, "seed": 42"#), 1, 1);
        assert_eq!((s.temp, s.top_p, s.top_k, s.seed), (0.3, 0.5, 7, 42));
        let g = Sampling::for_request(&req(r#", "temperature": 0"#), 1, 1);
        assert!(g.greedy());
        // the other defaults still apply next to a temperature of 0
        assert_eq!((g.top_p, g.top_k), (0.95, 64));
    }

    #[test]
    fn top_k_zero_means_off_as_in_llama_cpp_and_not_top_one() {
        let off = Sampling::for_request(&req(r#", "top_k": 0"#), 1, 1);
        assert_eq!(off.top_k, usize::MAX, "0 disables the cut");
        assert_eq!(Sampling::for_request(&req(r#", "top_k": 1"#), 1, 1).top_k, 1);
        assert_eq!(Sampling::for_request(&req(r#", "top_k": 40"#), 1, 1).top_k, 40);
        assert_eq!(Sampling::for_request(&req(""), 1, 1).top_k, DEFAULT_TOP_K, "no field: the default of 64");
    }

    #[test]
    fn a_tiny_or_subnormal_temperature_is_greedy() {
        for t in ["1e-30", "1e-9", "1e-7", "0.0", "-0.5", "1e-300"] {
            let s = Sampling::for_request(&req(&format!(r#", "temperature": {t}"#)), 1, 1);
            assert!(s.greedy(), "temperature {t}");
        }
        for t in ["1e-6", "0.01", "1.0", "2.0"] {
            assert!(!Sampling::for_request(&req(&format!(r#", "temperature": {t}"#)), 1, 1).greedy(), "temperature {t}");
        }
    }

    #[test]
    fn a_request_without_a_seed_gets_a_nonzero_one_that_differs_per_request_and_repeats_per_run() {
        let a = request_seed(None, 99, 1);
        let b = request_seed(None, 99, 2);
        assert!(a != 0 && b != 0 && a != b);
        assert_eq!(a, request_seed(None, 99, 1));
        assert_ne!(a, request_seed(None, 100, 1));
        // the request's own seed is used as sent, but never 0
        assert_eq!(request_seed(Some(7), 99, 1), 7);
        assert_ne!(request_seed(Some(0), 99, 1), 0);
        assert_eq!(request_seed(Some(-1), 99, 1), u64::MAX);
    }

    // ---- the restore length check

    #[test]
    fn a_snapshot_that_fits_passes() {
        assert_eq!(check_restore((100, 200), (100, 200), None, 8), Ok(()));
        assert_eq!(check_restore((100, 200), (100, 200), Some(8), 8), Ok(()));
    }

    #[test]
    fn a_ring_that_was_reallocated_since_the_snapshot_is_refused() {
        // kv_swa grew: the snapshot is the smaller one. Engine::restore would copy 200 bytes into a 400-byte
        // buffer in a different layout.
        let e = check_restore((100, 200), (100, 400), None, 8).unwrap_err();
        assert!(e.0.contains("window ring"), "{e}");
        // and the other way: a snapshot larger than the live buffer would write past its end
        let e = check_restore((100, 400), (100, 200), None, 8).unwrap_err();
        assert!(e.0.contains("window ring"), "{e}");
    }

    #[test]
    fn a_conv_state_of_the_wrong_length_is_refused_before_the_ring_is_looked_at() {
        let e = check_restore((99, 200), (100, 200), None, 8).unwrap_err();
        assert!(e.0.contains("conv state"), "{e}");
        // both wrong: the first one is reported
        assert!(check_restore((99, 1), (100, 200), None, 8).unwrap_err().0.contains("conv state"));
    }

    #[test]
    fn stored_logits_of_the_wrong_length_are_refused() {
        let e = check_restore((100, 200), (100, 200), Some(7), 8).unwrap_err();
        assert!(e.0.contains("logits"), "{e}");
    }

    // ---- the token log

    #[test]
    fn a_token_log_line_is_the_ids_separated_by_spaces_and_files_are_appended_to() {
        assert_eq!(token_line(&[1, 22, 333]), "1 22 333");
        assert_eq!(token_line(&[]), "");
        let dir = std::env::temp_dir().join(format!("inkling-tokenlog-{}", std::process::id()));
        let _ = std::fs::remove_file(&dir);
        let p = dir.to_str().unwrap();
        append_token_log(p, &[1, 2]).unwrap();
        append_token_log(p, &[3]).unwrap();
        assert_eq!(std::fs::read_to_string(p).unwrap(), "1 2\n3\n");
        let _ = std::fs::remove_file(p);
    }

    #[test]
    fn the_token_log_leaves_out_the_stop_token_as_run_does() {
        // `run --token-log` records what `on_token` saw; `Session::generate` consumes the end token before it, so the
        // end token is never in that log. serve-openai must write the same ids (G1b compares them).
        let mut sink = VecSink::default();
        let dec = decode;
        let mut tap = TurnTap::new(S, &mut sink, &dec);
        let toks = [S.message_model, S.content_text, 72, 105, S.end_message, S.eos];
        let n = drive(&mut tap, &toks, S.eos);
        let stopped = tap.stopped_on_eos(n);
        let (rec, _) = tap.finish(n);
        assert!(stopped);
        assert_eq!(rec, toks, "the record the prefix cache gets still holds every sampled token");
        assert_eq!(token_log_ids(&rec, stopped), &toks[..5], "the log has what on_token saw");
        // a turn that ran out of budget has no end token: everything is logged
        let mut sink = VecSink::default();
        let mut tap = TurnTap::new(S, &mut sink, &dec);
        let n = drive(&mut tap, &toks[..4], S.eos);
        let stopped = tap.stopped_on_eos(n);
        let (rec, _) = tap.finish(n);
        assert!(!stopped);
        assert_eq!(token_log_ids(&rec, stopped), &toks[..4]);
        // a first token that is the end token logs an empty line
        let mut sink = VecSink::default();
        let mut tap = TurnTap::new(S, &mut sink, &dec);
        let n = drive(&mut tap, &[S.eos], S.eos);
        let stopped = tap.stopped_on_eos(n);
        let (rec, _) = tap.finish(n);
        assert_eq!(token_log_ids(&rec, stopped), &[] as &[u32]);
    }

    #[test]
    fn argmax_takes_the_lowest_index_on_a_tie() {
        assert_eq!(argmax(&[0.1, 0.9, 0.9, 0.2]), 1);
        assert_eq!(argmax(&[3.0]), 0);
        assert_eq!(argmax(&[-5.0, -1.0, -3.0]), 1);
    }

    // ---- TurnTap: how generate's stops map onto the parser, the sink and the record of tokens

    #[derive(Default)]
    struct VecSink {
        gone: bool,
        gone_after: Option<usize>,
        deltas: Vec<Delta>,
    }

    impl JobSink for VecSink {
        fn cancelled(&self) -> bool {
            self.gone || self.gone_after.is_some_and(|n| self.deltas.len() >= n)
        }
        fn delta(&mut self, d: Delta) {
            self.deltas.push(d);
        }
    }

    /// One byte per ordinary token, so id 65 is "A"; the protocol tokens have no text.
    fn decode(t: u32) -> Vec<u8> {
        if t < 256 {
            vec![t as u8]
        } else {
            Vec::new()
        }
    }

    /// `Session::generate`'s contract as far as `TurnTap` sees it: it counts every sampled token, calls `on_token`
    /// for each one except the end token, and stops when `on_token` says false.
    fn drive(tap: &mut TurnTap, toks: &[u32], eos: u32) -> usize {
        let mut n = 0;
        for &t in toks {
            n += 1;
            if t == eos || !tap.on_token(t) {
                break;
            }
        }
        n
    }

    fn text(deltas: &[Delta]) -> String {
        deltas.iter().filter_map(|d| if let Delta::Content(s) = d { Some(s.as_str()) } else { None }).collect()
    }

    #[test]
    fn an_end_token_stop_is_finish_stop_and_the_end_token_is_recorded() {
        let mut sink = VecSink::default();
        let dec = decode;
        let mut tap = TurnTap::new(S, &mut sink, &dec);
        let toks = [S.message_model, S.content_text, 72, 105, S.end_message, S.eos];
        let n = drive(&mut tap, &toks, S.eos);
        assert_eq!(n, 6);
        let (rec, reason) = tap.finish(n);
        assert_eq!(reason, FinishReason::Stop);
        assert_eq!(rec, toks, "every sampled token is recorded, the end token included although on_token never saw it");
        assert_eq!(text(&sink.deltas), "Hi");
    }

    #[test]
    fn running_out_of_budget_without_an_end_token_is_finish_length() {
        let mut sink = VecSink::default();
        let dec = decode;
        let mut tap = TurnTap::new(S, &mut sink, &dec);
        // `generate` stops at max, the context room or a cancel by returning, with no end token sampled
        let toks = [S.message_model, S.content_text, 72, 105];
        let n = drive(&mut tap, &toks, S.eos);
        let (rec, reason) = tap.finish(n);
        assert_eq!(reason, FinishReason::Length);
        assert_eq!(rec, toks);
        assert_eq!(text(&sink.deltas), "Hi", "what was produced before the stop is still delivered");
    }

    #[test]
    fn a_client_that_left_stops_generation_at_once_and_the_token_that_met_the_cancel_is_still_recorded() {
        let mut sink = VecSink { gone_after: Some(1), ..Default::default() };
        let dec = decode;
        let mut tap = TurnTap::new(S, &mut sink, &dec);
        let toks = [S.message_model, S.content_text, 72, 105, 33, 33, 33];
        let n = drive(&mut tap, &toks, S.eos);
        // 'H' went out, then the check before 'i' saw the cancel
        assert_eq!(n, 4, "generate stops on the first false");
        let (rec, reason) = tap.finish(n);
        assert_eq!(rec, &toks[..4], "the engine fed that token, so the context holds it and the record must too");
        assert_eq!(reason, FinishReason::Length);
        assert_eq!(text(&sink.deltas), "H", "nothing is delivered after the cancel");
    }

    #[test]
    fn a_first_token_that_is_the_end_token_is_a_stop() {
        let mut sink = VecSink::default();
        let dec = decode;
        let mut tap = TurnTap::new(S, &mut sink, &dec);
        let n = drive(&mut tap, &[S.eos], S.eos);
        assert_eq!(n, 1);
        let (rec, reason) = tap.finish(n);
        assert_eq!((rec, reason), (vec![S.eos], FinishReason::Stop));
        assert!(sink.deltas.is_empty());
    }

    #[test]
    fn finish_counted_reports_the_malformed_tool_json_blocks_of_the_reply() {
        let mut sink = VecSink::default();
        let dec = decode;
        let mut tap = TurnTap::new(S, &mut sink, &dec);
        let mut toks = vec![S.message_model];
        toks.extend(b"get_time".iter().map(|&b| b as u32));
        toks.push(S.invoke_json);
        toks.extend(br#"{"name":"get_time","args":{"tz":"#.iter().map(|&b| b as u32)); // cut inside the args
        toks.extend([S.end_message, S.eos]);
        let n = drive(&mut tap, &toks, S.eos);
        let (_, reason, malformed) = tap.finish_counted(n);
        assert_eq!((reason, malformed), (FinishReason::Stop, 1));
        assert!(sink.deltas.iter().all(|d| !matches!(d, Delta::ToolCall(_))), "{:?}", sink.deltas);
        // a clean call counts none
        let mut sink = VecSink::default();
        let mut tap = TurnTap::new(S, &mut sink, &dec);
        let mut toks = vec![S.message_model];
        toks.extend(b"get_time".iter().map(|&b| b as u32));
        toks.push(S.invoke_json);
        toks.extend(br#"{"name":"get_time","args":{}}"#.iter().map(|&b| b as u32));
        toks.extend([S.end_message, S.eos]);
        let n = drive(&mut tap, &toks, S.eos);
        assert_eq!(tap.finish_counted(n).2, 0);
    }

    #[test]
    fn a_parsed_tool_call_ends_as_tool_calls() {
        let mut sink = VecSink::default();
        let dec = decode;
        let mut tap = TurnTap::new(S, &mut sink, &dec);
        let mut toks = vec![S.message_model];
        toks.extend(b"get_time".iter().map(|&b| b as u32));
        toks.push(S.invoke_json);
        toks.extend(br#"{"name":"get_time","args":{"tz":"UTC"}}"#.iter().map(|&b| b as u32));
        toks.extend([S.end_message, S.eos]);
        let n = drive(&mut tap, &toks, S.eos);
        let (rec, reason) = tap.finish(n);
        assert_eq!(reason, FinishReason::ToolCalls);
        assert_eq!(rec.len(), toks.len());
        assert!(sink.deltas.iter().any(|d| matches!(d, Delta::ToolCall(c) if c.name == "get_time")), "{:?}", sink.deltas);
    }
}
