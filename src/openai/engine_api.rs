//! The seam between the HTTP layer (`server.rs`) and the engine.
//!
//! One engine thread owns the engine and runs the jobs one at a time, in arrival order. The thread calls
//! `EngineApi::generate` once per job and hands it a `JobSink`: the engine pushes the output parser's `Delta`s into
//! the sink as it produces them and asks the sink whether the client has gone before it samples each token. The
//! three static routes (`/health`, `/v1/models`, `/props`) never reach this trait: they read `StaticState` only.
//!
//! The prompt arrives tokenized (`Prompt`, built on the connection thread, gj36.2.12) so the engine does not render or
//! tokenize again. Just before prefill the engine must call `guard::check_fit(n_past + pending, new_tokens,
//! prompt.max_tokens, max_ctx)` with its real state and return the error from `generate` when it fails: the server
//! already checked the prompt against the static context, but only the engine knows what prefix reuse kept, and
//! `Session::prefill` aborts the whole process (`panic = "abort"`) on a prompt that does not fit.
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

use super::guard::{check_fit, Prompt};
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

    /// The fake's own state for the engine-side re-check: `n_past` committed tokens in a context of `max_ctx`. Without
    /// it the fake accepts any prompt.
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

        // The re-check the real engine makes before prefill, against its own state.
        if let Err(e) = check_fit(inner.n_past, prompt.ids.len(), prompt.max_tokens, inner.max_ctx) {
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
