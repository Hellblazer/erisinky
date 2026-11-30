//! The seam between the HTTP layer (`server.rs`) and the engine, and the real engine behind it.
//!
//! One engine thread owns the engine and runs the jobs one at a time, in arrival order. It calls
//! `EngineApi::generate` once per job with a `JobSink`: the engine pushes the output parser's `Delta`s into the sink
//! and asks it whether the client has gone before each prefill chunk and each token. The static routes (`/health`,
//! `/v1/models`, `/props`) never reach this trait.
//!
//! The prompt arrives tokenized (`Prompt`). Just before prefill the engine calls `prompt.fit(n_past, new_tokens,
//! max_ctx)` with its own state and returns the error when it fails: the server checked the prompt against the static
//! context, but only the engine knows its own, and `Session::prefill` aborts the process (`panic = "abort"`) on a
//! prompt that does not fit. `n_past` and `new_tokens` are what prefix reuse leaves, not the whole prompt, and the
//! suffix may be empty. `fit` returns the budget to generate under.
//!
//! `Engine` and `Session` hold Metal objects and borrow each other, so they are built on the engine thread by the
//! factory given to `server::spawn_with` and never cross threads; `EngineApi` has no `Send` bound.

use super::guard::{Prompt, PromptTokens};
use super::parse::{Delta, FinishReason, OutputParser, Specials};
use super::prefix::{PrefixCache, PrefixReport, PrepareError};
use super::reqlog::{now_ms, Outcome, RequestLine};
use super::request::{ApiError, ChatRequest};
use crate::engine::{Engine, EXT, HD, N_SLOT, NKV};
use crate::sampler::Sampler;
use crate::session::Session;
use crate::tokenizer::Tokenizer;
use objc2_metal::MTLBuffer;
use std::sync::{Arc, OnceLock};
use std::time::Instant;

/// How one generation ended, for the `finish_reason` and `usage` of the reply.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GenSummary {
    pub finish: FinishReason,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    /// Prompt tokens the context already held (`usage.prompt_tokens_details.cached_tokens`): `prompt_tokens` minus what
    /// was fed.
    pub cached_tokens: usize,
}

/// What the engine reports about itself between jobs, for `/health`. The server publishes it as one snapshot behind a
/// mutex after every job, so `/health` reads numbers and never asks the engine thread.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EngineStats {
    /// Tokens the context holds now.
    pub committed_tokens: usize,
    /// Every request that reached the engine: served, cancelled and failed alike. It is larger than the sum of the plan
    /// counters below, and a ratio over it (`malformed_tool_calls` per request) uses that larger denominator.
    pub requests: usize,
    /// Checkpoint restores that left part of the prompt to prefill (`PrefixStats::rollbacks`).
    pub rollbacks: usize,
    /// Restores at the request's end, nothing prefilled (retries).
    pub exact_restores: usize,
    /// Requests that had to prefill everything again for want of a usable checkpoint.
    pub full_reprefills: usize,
    /// Parked contexts: parked, swapped in, evicted and not parked.
    pub parks: usize,
    pub swaps: usize,
    pub evictions: usize,
    pub park_skips: usize,
    /// Bytes the parked contexts hold now, and how many there are.
    pub parked_bytes: usize,
    pub parked_entries: usize,
    /// The pinned head: snapshots taken, requests served from it, and the tokens and host bytes it holds now (0 when
    /// there is none). Its bytes are not in `parked_bytes`.
    pub pins: usize,
    pub pin_restores: usize,
    pub pin_tokens: usize,
    pub pin_bytes: usize,
    /// Tool-call blocks the output parser could not parse and passed through as content, since the process started.
    pub malformed_tool_calls: usize,
    /// Requests whose client left during the prefill. They are in `requests` but in none of the plan counters, which
    /// are what was served.
    pub cancelled_prefills: usize,
}

/// What a running job sees of its client. Both methods are cheap and never block.
pub trait JobSink {
    /// True once the client is gone (a write failed, or its socket closed) or the server is dropping the job. The
    /// engine checks it before every prefill chunk and every token and stops at once; whatever it returns afterwards is
    /// discarded. Each call also marks the engine alive for `/health`.
    fn cancelled(&self) -> bool;
    /// Hand one parsed delta to the client's connection thread. Never blocks on the client.
    fn delta(&mut self, d: Delta);
}

pub trait EngineApi {
    /// Run one chat request whose prompt is already tokenized. Check the fit again against the engine's own state before
    /// prefill (module doc), stream every delta through `sink`, stop early when `sink.cancelled()`, and return how it
    /// ended. An `Err` before any delta becomes the HTTP error; once the stream is open it becomes an SSE error frame.
    /// Only the engine thread calls this, one job at a time.
    fn generate(&mut self, req: &ChatRequest, prompt: &Prompt, sink: &mut dyn JobSink) -> Result<GenSummary, ApiError>;

    /// The engine's own counters, read by the engine thread after each job. The default reports none.
    fn stats(&self) -> EngineStats {
        EngineStats::default()
    }
}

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
    /// The number of tokens of context it describes.
    fn pos(&self) -> usize;
    /// True when it holds the next-token logits at that position, so a context restored from it can produce its first
    /// token with nothing prefilled.
    fn has_logits(&self) -> bool;
    /// What it counts against the parked-context cap, in bytes.
    fn size(&self) -> usize;
}

/// A host copy of the full-attention K/V rows for positions `0..n`: one `Vec` per `(slot, K|V, group)` block, `n * HD`
/// values each, so it does not depend on the engine buffer's current capacity. Only the context that made it reads it
/// back.
pub struct KvCopy {
    pub(super) n: usize,
    pub(super) blocks: Vec<Vec<u8>>,
    pub(super) size: usize,
}

impl KvCopy {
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
/// truncate can rewind: only `restore` of a snapshot taken at that exact position does.
pub trait EngineContext {
    type Snapshot: SnapshotInfo;
    /// Forget everything: the next `prefill` starts at position 0.
    fn reset(&mut self);
    /// Feed `toks` (at least one) at positions `from..from + toks.len()`. `from` is the context's current position. The
    /// next-token logits are those of the last token fed.
    fn prefill(&mut self, toks: &[u32], from: usize) -> Result<(), CtxError>;
    /// `prefill` that asks `cancelled` before each of the engine's prefill chunks and stops when it says true. Returns
    /// how many of `toks` were fed: all of them unless cancelled, and then a whole number of chunks. The context is left
    /// at `from + fed`, valid, with no logits unless all of `toks` were fed. The default checks once, before the whole
    /// prefill, for a context that has no chunks of its own.
    fn prefill_until(&mut self, toks: &[u32], from: usize, cancelled: &dyn Fn() -> bool) -> Result<usize, CtxError> {
        if cancelled() {
            return Ok(0);
        }
        self.prefill(toks, from)?;
        Ok(toks.len())
    }
    /// Copy the recurrent state and the logits at the current position.
    fn snapshot(&mut self) -> Result<Self::Snapshot, CtxError>;
    /// Put the recurrent state (and, when the snapshot has them, the logits) back as they were when `s` was taken. All
    /// or nothing: on `Err` the context is untouched.
    fn restore(&mut self, s: &Self::Snapshot) -> Result<(), CtxError>;
    /// Move the context position back to `n_past`. Valid only right after a `restore` of the snapshot taken at
    /// `n_past`, or at the current position.
    fn truncate(&mut self, n_past: usize);
    /// The greedy next token of the context as it stands. Err when its logits are not those of its position, for
    /// instance after a `truncate` that no snapshot with logits stands behind.
    fn first_token(&self) -> Result<u32, CtxError>;
    /// Bytes `export_kv(n)` would hold, without making it.
    fn kv_size(&self, n: usize) -> usize;
    /// Bytes one `snapshot` holds.
    fn snapshot_size(&self) -> usize;
    /// Copy the full-attention K/V rows `0..n` (`n` at most the context's position). The recurrent state is not part of
    /// it: a context is parked with a snapshot beside the copy.
    fn export_kv(&mut self, n: usize) -> Result<KvCopy, CtxError>;
    /// Swap the full-attention K/V with a parked context's: write `kv`'s rows in as positions `0..kv.n()` and leave a
    /// copy of the rows `0..live_n` that were there in its place (0 keeps nothing, and `kv` then comes back empty).
    /// `kv` must hold rows. The context's position becomes `kv.n()`. The recurrent state and the logits are NOT touched
    /// and no longer describe the position: the caller must `restore` the snapshot taken at `kv.n()` before anything is
    /// prefilled or sampled. All or nothing. Done block by block so the two copies are never both whole in memory.
    fn exchange_kv(&mut self, kv: &mut KvCopy, live_n: usize) -> Result<(), CtxError>;
}

/// The tokenizer, shared between the connection threads (which render and tokenize prompts) and the engine thread. The
/// engine factory fills it once the model is loaded, before `StaticState::set_loaded(true)`; the chat route refuses
/// requests until then.
pub type SharedTokenizer = Arc<OnceLock<Tokenizer>>;

// `Tokenizer` is plain data, so one is shared by every connection thread. This fails the build if a field stops being
// `Send + Sync`.
const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Tokenizer>();
};

/// `PromptTokens` for the real server: the shared tokenizer, with the `--effort` flag as the default effort of a request
/// that names none.
pub struct ServerPrompts {
    pub tk: SharedTokenizer,
    pub default_effort: Option<f64>,
}

impl PromptTokens for ServerPrompts {
    fn tokens(&self, req: &ChatRequest) -> Result<(Vec<u32>, usize), ApiError> {
        let tk = self.tk.get().ok_or_else(|| server_error(503, "model is not loaded yet"))?;
        super::convert::prompt_tokens(tk, req, self.default_effort)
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
    /// `base_seed` and `id` give a request without a `seed` its own non-zero one, so two such requests differ and a run
    /// is still reproducible from the base seed.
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
/// length without looking at the target, and the ring is reallocated when the K/V cache grows, so a stale snapshot would
/// write past the new buffer. Both lengths are compared, and a mismatch writes nothing.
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

/// Append one request's generated ids to `path` as a line (see `token_log_ids`). The file is opened in append mode, so
/// lines of earlier runs stay.
pub fn append_token_log(path: &str, ids: &[u32]) -> std::io::Result<()> {
    use std::io::Write;
    let mut f = std::fs::OpenOptions::new().create(true).append(true).open(path)?;
    writeln!(f, "{}", token_line(ids))
}

/// The ids a token log line holds for a finished turn: every sampled token the output saw, in order, without the
/// end-of-sampling token, in `serve-openai` and in `run --token-log` alike. `Session::generate` consumes that token
/// before `on_token`, so `run`'s log never has it; the context may hold it (a greedy step already in flight feeds it) or
/// not (a sampled one is never fed), and the line leaves it out either way, which makes it the same ids a client's next
/// request carries back for this turn. `tokens` is `TurnTap::finish`'s record.
pub fn token_log_ids(tokens: &[u32], stopped_on_eos: bool) -> &[u32] {
    if stopped_on_eos {
        &tokens[..tokens.len().saturating_sub(1)]
    } else {
        tokens
    }
}

/// What a finished generation reports, for `RequestLine`.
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
/// token before it calls `on_token` for it, so `finish` adds that token from the count `generate` returns.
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
    /// sampled it and, in greedy mode, goes on to feed it: the context holds it, so the record must too. Returns false
    /// when the client is gone, which stops `generate` at once.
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

    /// `generated` is what `Session::generate` returned: how many tokens it sampled. Returns every sampled token in
    /// order, why the turn ended (`Stop` or `ToolCalls` after the end token, `Length` for the budget, the context room
    /// or a cancel) and how many tool-call blocks of the reply were malformed.
    pub fn finish(mut self, generated: usize) -> (Vec<u32>, FinishReason, usize) {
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

/// What the decode step of a job reports to `run_job`.
pub struct Decoded {
    /// How many tokens `Session::generate` sampled, the end-of-sampling token included.
    pub sampled: usize,
    /// Every sampled token, in order (`TurnTap::finish`): what the prefix cache records.
    pub tokens: Vec<u32>,
    /// The context's position after the generation.
    pub n_past: usize,
    pub finish: FinishReason,
    pub decode_secs: f64,
    /// The client left during the decode.
    pub cancelled: bool,
    pub malformed_calls: usize,
}

/// A job that got as far as the engine's prefix step and ended without an engine failure.
pub struct JobEnd {
    pub summary: GenSummary,
    pub outcome: Outcome,
    pub prefix: PrefixReport,
    pub report: DecodeReport,
}

/// One job on a prefix cache and a context: prefix reuse under the context guard, the cancel checks, then `decode`, then
/// the cache's `finish`. `RealEngine` and the tests share it.
///
/// `fit(n_past, new_tokens)` is the guard (`Prompt::fit`), called once the plan is chosen and before the context is
/// touched; its answer is the budget `decode` gets. `decode(ctx, first, budget, sink)` runs the generation from the
/// context's first token and leaves the context at the position it reports. A client that left during the prefill gets
/// no generation: the job ends as `Outcome::Cancelled` with the context holding what was fed, which the next request
/// that starts with those tokens appends to. Errors are the guard's refusal (a 400) and an engine failure (a 500, after
/// which the cache is empty).
pub fn run_job<C: EngineContext>(
    cache: &mut PrefixCache<C::Snapshot>,
    ctx: &mut C,
    id: &str,
    prompt: &Prompt,
    fit: &mut dyn FnMut(usize, usize) -> Result<usize, ApiError>,
    sink: &mut dyn JobSink,
    decode: impl FnOnce(&mut C, u32, usize, &mut dyn JobSink) -> Decoded,
) -> Result<JobEnd, ApiError> {
    let n_prompt = prompt.ids.len();
    let started = Instant::now();
    let mut budget = 0usize;
    let gone = || sink.cancelled();
    let prepared = cache.prepare(
        ctx,
        id,
        &prompt.ids,
        prompt.head,
        &mut |n_past, new| {
            budget = fit(n_past, new)?;
            Ok(())
        },
        &gone,
    );
    let prefix = match prepared {
        Ok(r) => r,
        Err(PrepareError::Cancelled(prefix)) => return Ok(cancelled_in_prefill(cache, prefix, started.elapsed().as_secs_f64(), n_prompt)),
        Err(PrepareError::Guard(e)) => return Err(e),
        Err(PrepareError::Ctx(e)) => return Err(server_error(500, format!("engine: {e}"))),
    };
    let prompt_secs = started.elapsed().as_secs_f64();

    // The context is the whole prompt, which is a valid thing to keep.
    if sink.cancelled() {
        let _ = cache.finish(&[], n_prompt);
        return Ok(cancelled_in_prefill(cache, prefix, prompt_secs, n_prompt));
    }
    let first = match ctx.first_token() {
        Ok(t) => t,
        Err(e) => {
            cache.invalidate();
            return Err(server_error(500, format!("engine: {e}")));
        }
    };

    let d = decode(ctx, first, budget, sink);
    // Cannot fail for a count `decode` produced; if it does the cache invalidates itself and the next request starts cold.
    let _ = cache.finish(&d.tokens, d.n_past);
    let report = DecodeReport { prompt_secs, decode_tokens: d.sampled, decode_secs: d.decode_secs, peak_ctx: d.n_past, finish: d.finish, malformed_calls: d.malformed_calls };
    let summary = GenSummary { finish: d.finish, prompt_tokens: n_prompt, completion_tokens: d.sampled, cached_tokens: n_prompt - prefix.prefilled_tokens };
    Ok(JobEnd { summary, outcome: if d.cancelled { Outcome::Cancelled } else { Outcome::Ok }, prefix, report })
}

/// The end of a job whose client left before anything was generated, during the prefill or just after it.
fn cancelled_in_prefill<S: SnapshotInfo>(cache: &PrefixCache<S>, prefix: PrefixReport, prompt_secs: f64, n_prompt: usize) -> JobEnd {
    let held = cache.committed().len();
    let report = DecodeReport { prompt_secs, decode_tokens: 0, decode_secs: 0.0, peak_ctx: held, finish: FinishReason::Length, malformed_calls: 0 };
    // What the context already held and this request reused: a prefill cancelled halfway holds fewer tokens than the
    // prompt, so `n_prompt - prefilled` would count tokens that were neither held nor fed.
    let summary = GenSummary { finish: FinishReason::Length, prompt_tokens: n_prompt, completion_tokens: 0, cached_tokens: prefix.cached_after_cancel(held) };
    JobEnd { summary, outcome: Outcome::Cancelled, prefix, report }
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

/// `Engine` + `Session` behind `EngineContext`. Dense fp16 K/V only: the caller loads the engine with
/// `Engine::load_with(path, ctx, false)`.
///
/// `n_past` is the number of tokens whose K/V the engine holds. `logits_at` is the position the engine's live logits
/// belong to (`None` after `reset` or a `truncate` without a matching snapshot): `first_token` answers only when it
/// equals `n_past`. A `Session` is built per call with `Session::resume`, so its pending token never outlives a job.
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

    /// `(slot, K|V, group)` blocks of the full-attention cache.
    fn kv_blocks(&self) -> usize {
        let n_swa = self.eng.slot_kind.iter().filter(|k| k.0).count();
        (N_SLOT - n_swa) * 2 * NKV
    }

    /// The rows `0..n` of every block, copied out of the cache.
    fn copy_rows(&self, n: usize) -> KvCopy {
        let (blocks, row, cap) = (self.kv_blocks(), HD * self.eng.kvb, self.eng.full_cap.get());
        let buf = self.eng.kv_full.borrow();
        debug_assert!(n <= cap && blocks * cap * row <= buf.length(), "{n} rows of {blocks} blocks of {cap} rows of {row} bytes in a buffer of {}", buf.length());
        let base = buf.contents().as_ptr() as *const u8;
        let blocks: Vec<Vec<u8>> = (0..blocks)
            .map(|b| {
                let mut v = vec![0u8; n * row];
                // SAFETY: block `b` starts at `b * cap * row` and holds `cap` rows of `row` bytes, so reading `n <= cap`
                // rows stays inside the buffer (asserted above). The engine thread waited for the last command buffer,
                // so the GPU is not writing it.
                unsafe { std::ptr::copy_nonoverlapping(base.add(b * cap * row), v.as_mut_ptr(), v.len()) };
                v
            })
            .collect();
        let size = blocks.iter().map(Vec::len).sum();
        KvCopy { n, blocks, size }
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
        // The logits are those of the last position of the last chunk: there only when every token was fed.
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
        // Growing reallocates the buffer, so nothing may be in flight: the engine thread waited for the last step.
        self.eng.reserve(n_in, false);
        let cap = self.eng.full_cap.get();
        let buf = self.eng.kv_full.borrow();
        debug_assert!(n_in <= cap && live_n <= cap && nblk * cap * row <= buf.length(), "{n_in} in, {live_n} out, {nblk} blocks of {cap} rows of {row} bytes in a buffer of {}", buf.length());
        let base = buf.contents().as_ptr() as *mut u8;
        let mut size = 0;
        for (b, rows) in kv.blocks.iter_mut().enumerate() {
            // Every `(slot, K|V, group)` block is `cap` rows of `row` bytes, `cap` being the buffer's current capacity.
            // SAFETY: block `b` lies inside the buffer (asserted above), `live_n <= cap` rows are read out of it and
            // `rows.len() == n_in * row` with `n_in <= cap` are written into it (checked above), and `out` and `rows` are
            // host vectors that do not overlap the buffer. No command buffer is in flight (see above), so the GPU is
            // neither reading nor writing it.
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

/// Options of `RealEngine` that are not the model.
pub struct RealOptions {
    /// Append each request's generated ids here, one line per request.
    pub token_log: Option<String>,
    /// Seed material for requests that send no `seed`.
    pub seed: u64,
    /// Bytes of host memory for parked contexts (`--park-bytes`); 0 turns parking off.
    pub park_bytes: usize,
    /// Keep a snapshot at the end of the tool declaration (`--no-pin-head` turns it off).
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
    /// Build the tokenizer from the engine's GGUF, publish it in `tk` (the connection threads tokenize through it), and
    /// size the window ring to its final size so a snapshot's buffers keep their length for the life of the process.
    /// Request lines go to stderr as `[inkling] <line>`, and so do the park, swap, evict and pin lines.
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
            cache: PrefixCache::new(|l| eprintln!("[inkling] {l}")).with_parking(opts.park_bytes).with_pin(opts.pin_head),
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

    fn fail(&mut self, id: &str, prompt_tokens: usize, e: ApiError) -> ApiError {
        let line = RequestLine { ts_ms: now_ms(), id: Some(id), outcome: Outcome::Error, status: Some(e.status), prompt_tokens: Some(prompt_tokens), prefix: None, gen: None };
        (self.log)(&line.render());
        e
    }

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
        let decode = |ctx: &mut EngineCtx, first: u32, budget: usize, sink: &mut dyn JobSink| {
            let sp = Sampling::for_request(req, self.opts.seed, self.next_id);
            let (eng, tk) = (&ctx.eng, ctx.tokenizer());
            let mut sampler = Sampler::new(sp.temp, sp.top_k, sp.top_p, eng.softcap, sp.seed);
            let mut sess = Session::resume(eng, tk, ctx.n_past);
            let bytes = |t: u32| tk.decode_bytes(t);
            let mut tap = TurnTap::new(self.specials, sink, &bytes);
            // `first` is the greedy token; sampled mode draws its own first token from the live logits inside
            // `generate`. `max_tokens` counts thinking tokens, and `generate` always emits one token, so the floor is 1.
            let sampled = sess.generate(first, budget.max(1), &mut sampler, |t| tap.on_token(t));
            let (n_past, decode_secs) = (sess.n_past, sess.stats.gen_time.as_secs_f64());
            let cancelled = tap.was_cancelled();
            let stopped_on_eos = tap.stopped_on_eos(sampled);
            let (tokens, finish, malformed_calls) = tap.finish(sampled);
            self.malformed_total += malformed_calls;
            ctx.n_past = n_past;
            ctx.logits_at = Some(n_past);
            if let Some(path) = &self.opts.token_log {
                if let Err(e) = append_token_log(path, token_log_ids(&tokens, stopped_on_eos)) {
                    eprintln!("[inkling] WARN token log {path}: {e}");
                }
            }
            Decoded { sampled, tokens, n_past, finish, decode_secs, cancelled, malformed_calls }
        };
        match run_job(&mut self.cache, &mut self.ctx, &id, prompt, &mut |n_past, new| prompt.fit(n_past, new, max_ctx), sink, decode) {
            Ok(end) => {
                self.ok_line(&id, end.outcome, &end.prefix, &end.report);
                Ok(end.summary)
            }
            Err(e) => Err(self.fail(&id, prompt.ids.len(), e)),
        }
    }
}

#[cfg(test)]
mod real_tests {
    use super::*;
    use crate::openai::parse::{Delta, FinishReason};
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
        let (rec, _, _) = tap.finish(n);
        assert!(stopped);
        assert_eq!(rec, toks, "the record the prefix cache gets still holds every sampled token");
        assert_eq!(token_log_ids(&rec, stopped), &toks[..5], "the log has what on_token saw");
        // a turn that ran out of budget has no end token: everything is logged
        let mut sink = VecSink::default();
        let mut tap = TurnTap::new(S, &mut sink, &dec);
        let n = drive(&mut tap, &toks[..4], S.eos);
        let stopped = tap.stopped_on_eos(n);
        let (rec, _, _) = tap.finish(n);
        assert!(!stopped);
        assert_eq!(token_log_ids(&rec, stopped), &toks[..4]);
        // a first token that is the end token logs an empty line
        let mut sink = VecSink::default();
        let mut tap = TurnTap::new(S, &mut sink, &dec);
        let n = drive(&mut tap, &[S.eos], S.eos);
        let stopped = tap.stopped_on_eos(n);
        let (rec, _, _) = tap.finish(n);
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
        let (rec, reason, _) = tap.finish(n);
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
        let (rec, reason, _) = tap.finish(n);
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
        let (rec, reason, _) = tap.finish(n);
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
        let (rec, reason, _) = tap.finish(n);
        assert_eq!((rec, reason), (vec![S.eos], FinishReason::Stop));
        assert!(sink.deltas.is_empty());
    }

    #[test]
    fn finish_reports_the_malformed_tool_json_blocks_of_the_reply() {
        let mut sink = VecSink::default();
        let dec = decode;
        let mut tap = TurnTap::new(S, &mut sink, &dec);
        let mut toks = vec![S.message_model];
        toks.extend(b"get_time".iter().map(|&b| b as u32));
        toks.push(S.invoke_json);
        toks.extend(br#"{"name":"get_time","args":{"tz":"#.iter().map(|&b| b as u32)); // cut inside the args
        toks.extend([S.end_message, S.eos]);
        let n = drive(&mut tap, &toks, S.eos);
        let (_, reason, malformed) = tap.finish(n);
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
        assert_eq!(tap.finish(n).2, 0);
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
        let (rec, reason, _) = tap.finish(n);
        assert_eq!(reason, FinishReason::ToolCalls);
        assert_eq!(rec.len(), toks.len());
        assert!(sink.deltas.iter().any(|d| matches!(d, Delta::ToolCall(c) if c.name == "get_time")), "{:?}", sink.deltas);
    }
}
