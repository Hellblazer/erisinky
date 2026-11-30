//! G1c harness (RDR-017 §P1, bead gj36.2.15): does decoding after an incremental prefill through the prefix cache,
//! with one forced rollback, agree with decoding after a cold prefill of the same final prompt?
//!
//! ```text
//! g1c_prefix_check -m MODEL.gguf [--run tests/fixtures/qwen-code-0.15.6/run-2.jsonl] [--n 64] [--edit-before 6]
//!                  [--ctx 131072] [--effort 0.9] [--self | --control | --swap | --swap-control | --swap-control-exchange]
//! g1c_prefix_check -m MODEL.gguf --pin | --pin-control [--arm live|swapped|both] [--run RUN-A.jsonl] [--run-b RUN-B.jsonl]
//! ```
//!
//! One engine is loaded, once, and both paths run on it one after the other.
//!
//! * Path B (reference), cold: `EngineCtx::reset` (zeroes the conv state) and a prefill of the final prompt from
//!   position 0, which overwrites the K/V rows and the sliding-window ring slots the prompt covers. Nothing the
//!   engine held before is read: full attention reads positions below `n_past` and the ring slot of a position is
//!   rewritten when that position is. The first B pass runs on a freshly loaded engine, so it is cold in the plain
//!   sense; the second B pass runs after other work on the same engine, and the check that it reproduces the first
//!   bit for bit is what shows `reset` plus a prefill from 0 leaves no old state behind ("B vs B'", below).
//! * Path A, incremental: every request of the capture goes through `convert::prompt_tokens` and
//!   `PrefixCache::prepare` with the real `EngineCtx`, which prefills only what the cache decides. The
//!   assistant turn that request `--edit-before` carries over from the request before it is edited (a marker is put
//!   in front of its text) in that request and every later one, so the request leaves the committed list inside a
//!   committed turn and the cache has to roll back. The final prompt of A is the edited final request; B prefills the
//!   same token list.
//! * Comparison: B decodes `--n` greedy tokens (one `Engine::step` each, so the logits are read per position). The
//!   same tokens are then teacher-forced through B again (cold) and through A, from A's own state after its
//!   incremental prefill, with no re-prefill. Position `i` compares the logits that predict token `i`: position 0 is
//!   the state right after the prompt, position `i` the state after `i` forced tokens. KL is KL(B || A) on the
//!   softcapped logits (`logit_compare`, the formula of `inkling check --ref`).
//!
//! Modes: default runs B, B', A and compares B' with A; it stops with exit 1 first when B and B' are not identical,
//! since a cold prefill that does not reproduce cannot be the reference. `--self` runs only B and B' and requires 64/64 and KL 0
//! (the comparison cannot pass vacuously: it first compares B with the same array, then with a second, independent
//! pass). `--control` is the default run with `restore` turned into a no-op, so a rollback keeps the recurrent state
//! of the longer prompt: a corrupted path A that the comparison has to see.
//!
//! Swap arm (bead gj36.3.1, `--swap`, with `--swap-control` as its control): the same capture through a cache that
//! parks (`PrefixCache::with_parking`). Reference X replays the capture with the conversation never leaving the live
//! slot. Each arm Y replays it again but runs a decoy conversation (2,000+ tokens, unrelated) just before one request,
//! which parks the capture's context, and the request then swaps it back in: an append (the last request) and a
//! rollback (the forced-edit request). Y's final state is decoded with X's greedy tokens forced and compared with X's
//! logits: the criterion is every argmax equal and KL 0, as for G1c. The capture's contexts are 45K tokens or more,
//! the size of a qwen-code session. `--swap-control` does the same with `restore` turned into a no-op, so the swapped-in
//! context keeps the decoy's conv state and ring: the comparison must see that. Between the decoy and the swap the arm
//! poisons every K/V byte the engine holds (full-attention rows and the sliding-window ring), so a swap-in that wrote
//! only some of the rows, or put them in the wrong place, cannot be masked by rows that were already right: whatever
//! the swapped-in context reads must have come from the swap. `--swap-control-exchange` is the control for that:
//! `exchange_kv` runs, then the second half of the swapped-in rows is put back as it was before the exchange, as if the
//! swap-in had stopped half way: with the poison before the swap that half is poison and the comparison must see it;
//! without it that half is rows that were already right and the comparison does not (`--no-preswap-poison`
//! drops the poison to show exactly that).
//!
//! Pinned-head arm (bead eza3, `--pin`, with `--pin-control` as its control; `--arm live|swapped|both` picks the
//! arms, `--run-b` the second session): two qwen-code sessions (the last request of `--run` and of `--run-b`, 45K
//! tokens or more each) share their system prompt and 63 tools, the head. Reference X is a cold prefill of session B's
//! prompt from position 0, with no cache, no pin and no split (twice, which must agree bit for bit, as B and B' do
//! above). Each arm Y serves session A first through a cache with the pin on (the cold prefill is split at the head's
//! end and snapshots there) and then B, which has to restore the pin and prefill only what follows the head:
//! arm `live` leaves A's context live; arm `swapped` runs a decoy between them, so A is parked and B swaps it in and
//! then restores the pin. Y's final state is decoded with X's greedy tokens forced and compared with X's logits: every
//! argmax equal and KL 0, as for G1c. `--pin-control` does the same with `restore` turned into a no-op, so B keeps
//! A's recurrent state: the comparison must see that.
//!
//! Exit status: 0 when the run's expectation holds (default: the forced rollback happened and the G1c criterion is
//! met; `--self`: identical; `--control`: the corruption was seen), else 1. A default run is not the gate: the gate is
//! bead gj36.2.20.

#[allow(dead_code)]
#[path = "../tests/common/mod.rs"]
mod common;

use inkling::engine::{Engine, EXT, HD, NKV, N_SLOT};
use inkling::openai::convert::prompt_tokens;
use inkling::openai::engine_api::{argmax, CtxError, EngineContext, EngineCtx, KvCopy, RealSnapshot, SharedTokenizer};
use inkling::openai::logit_compare::{argmax_capped, compare, Comparison, G1C_MAX_DISAGREE, G1C_MAX_WORST_KL};
use inkling::openai::parked::MIN_PARK_TOKENS;
use inkling::openai::prefix::{common_prefix, PrefixCache, PrefixReport, PrefixStats, PrepareError};
use inkling::openai::render::{Content, Role};
use inkling::openai::request::{parse_chat_request, ChatRequest};
use inkling::tokenizer::Tokenizer;
use objc2_metal::MTLBuffer;
use std::cell::RefCell;
use std::process::ExitCode;
use std::rc::Rc;
use std::sync::{Arc, OnceLock};
use std::time::Instant;

const EDIT_MARK: &str = "[edited] ";

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Normal,
    SelfCheck,
    Control,
    Swap,
    SwapControl,
    SwapControlExchange,
    Pin,
    PinControl,
}

struct Opts {
    model: String,
    run: String,
    n: usize,
    edit_before: usize,
    ctx: usize,
    effort: f64,
    mode: Mode,
    /// `--run-b`: the second session of the pinned-head arm.
    run_b: String,
    /// `--arm`: which pinned-head arms to run.
    arm: String,
    /// `--no-preswap-poison`: the swap arm leaves the K/V alone between the decoy and the swap (to show what the poison buys).
    no_poison: bool,
}

fn usage() -> ! {
    eprintln!("usage: g1c_prefix_check -m MODEL.gguf [--run FILE.jsonl] [--n 64] [--edit-before 6] [--ctx 131072] [--effort 0.9] [--self | --control | --swap | --swap-control | --swap-control-exchange | --pin | --pin-control [--arm live|swapped|both] [--run-b FILE.jsonl]] [--no-preswap-poison (swap arms)]");
    std::process::exit(2)
}

fn parse_opts() -> Opts {
    let mut o = Opts {
        model: String::new(),
        run: "tests/fixtures/qwen-code-0.15.6/run-2.jsonl".into(),
        n: 64,
        edit_before: 6,
        ctx: 131072,
        effort: 0.9,
        mode: Mode::Normal,
        run_b: "tests/fixtures/qwen-code-0.15.6/run-3.jsonl".into(),
        arm: "both".into(),
        no_poison: false,
    };
    let mut a = std::env::args().skip(1);
    while let Some(k) = a.next() {
        let val = |a: &mut std::iter::Skip<std::env::Args>| a.next().unwrap_or_else(|| usage());
        match k.as_str() {
            "-m" | "--model" => o.model = val(&mut a),
            "--run" => o.run = val(&mut a),
            "--n" => o.n = val(&mut a).parse().unwrap_or_else(|_| usage()),
            "--edit-before" => o.edit_before = val(&mut a).parse().unwrap_or_else(|_| usage()),
            "--ctx" => o.ctx = val(&mut a).parse().unwrap_or_else(|_| usage()),
            "--effort" => o.effort = val(&mut a).parse().unwrap_or_else(|_| usage()),
            "--self" => o.mode = Mode::SelfCheck,
            "--control" => o.mode = Mode::Control,
            "--swap" => o.mode = Mode::Swap,
            "--swap-control" => o.mode = Mode::SwapControl,
            "--swap-control-exchange" => o.mode = Mode::SwapControlExchange,
            "--pin" => o.mode = Mode::Pin,
            "--pin-control" => o.mode = Mode::PinControl,
            "--run-b" => o.run_b = val(&mut a),
            "--arm" => o.arm = val(&mut a),
            "--no-preswap-poison" => o.no_poison = true,
            _ => usage(),
        }
    }
    if o.model.is_empty() || o.n < 2 || o.edit_before < 2 || !["live", "swapped", "both"].contains(&o.arm.as_str()) {
        usage();
    }
    o
}

/// The assistant message of request `before - 1` (1-based `before`: the request before the edited one) that carries
/// text, the last such one: the turn the client sent back last. Returns its index in the message list.
fn target_message(reqs: &[ChatRequest], before: usize) -> Result<usize, String> {
    let prev = &reqs[before - 2];
    prev.messages
        .iter()
        .rposition(|m| m.role == Role::Assistant && matches!(&m.content, Content::Text(s) if !s.is_empty()))
        .ok_or_else(|| format!("request {} has no assistant message with text", before - 1))
}

/// Put `EDIT_MARK` in front of message `m`'s text in request `before` and every later request. Each of them must
/// carry the same message at that index (the capture's requests extend one another), so the conversation stays
/// consistent after the edit. Returns the edited text's original length.
fn force_edit(reqs: &mut [ChatRequest], before: usize, m: usize) -> Result<usize, String> {
    let original = match &reqs[before - 2].messages[m].content {
        Content::Text(s) => s.clone(),
        _ => unreachable!("target_message picked a text message"),
    };
    for (j, r) in reqs.iter_mut().enumerate().skip(before - 1) {
        let msg = r.messages.get_mut(m).ok_or_else(|| format!("request {} has no message {m}", j + 1))?;
        match &mut msg.content {
            Content::Text(s) if *s == original && msg.role == Role::Assistant => *s = format!("{EDIT_MARK}{s}"),
            _ => return Err(format!("request {} does not carry the same assistant turn at message {m}", j + 1)),
        }
    }
    Ok(original.len())
}

/// `n` positions of logits and the tokens that were forced or chosen. `forced = None`: greedy, each token the argmax
/// of the logits before it. `forced = Some(t)`: those tokens. Position `i` is the logits that predict token `i`, so
/// position 0 is the engine's logits as they stand now (`n_past` tokens fed), and `n - 1` steps follow.
/// `n_past` is where the engine's next token goes.
fn positions(eng: &Engine, n_past: usize, n: usize, forced: Option<&[u32]>) -> (Vec<u32>, Vec<Vec<f32>>) {
    let cap = eng.softcap;
    let mut toks = Vec::with_capacity(n);
    let mut logits = Vec::with_capacity(n);
    eng.release_batch(); // the prefill arena is not needed while stepping (`Session::generate` does the same)
    logits.push(eng.logits().to_vec());
    for i in 0..n {
        let t = forced.map_or_else(|| argmax_capped(&logits[i], cap), |f| f[i]);
        toks.push(t);
        if i + 1 == n {
            break;
        }
        let pos = n_past + i;
        eng.set_tokens(pos, &[t]);
        eng.gen_reserve(pos);
        let cb = eng.step(pos, true, false);
        eng.wait_step(&cb);
        logits.push(eng.logits().to_vec());
    }
    (toks, logits)
}

/// Path B: a cold prefill of `ids` from position 0, then `positions`.
fn path_b(ctx: &mut EngineCtx, ids: &[u32], n: usize, forced: Option<&[u32]>) -> Result<(Vec<u32>, Vec<Vec<f32>>), CtxError> {
    ctx.reset();
    ctx.prefill(ids, 0)?;
    assert_eq!(ctx.n_past(), ids.len());
    Ok(positions(ctx.engine(), ids.len(), n, forced))
}

/// `EngineContext` over `EngineCtx` whose `restore` does nothing: a rollback then truncates the position but keeps
/// the conv state and the window ring of the longer prompt. This is the bug the cache exists to avoid; `--control`
/// uses it to show the comparison can see it.
struct NoRestore<'a>(&'a mut EngineCtx);

impl EngineContext for NoRestore<'_> {
    type Snapshot = RealSnapshot;
    fn reset(&mut self) {
        self.0.reset()
    }
    fn prefill(&mut self, toks: &[u32], from: usize) -> Result<(), CtxError> {
        self.0.prefill(toks, from)
    }
    fn snapshot(&mut self) -> Result<RealSnapshot, CtxError> {
        self.0.snapshot()
    }
    fn restore(&mut self, _: &RealSnapshot) -> Result<(), CtxError> {
        Ok(())
    }
    fn truncate(&mut self, n_past: usize) {
        self.0.truncate(n_past)
    }
    fn first_token(&self) -> Result<u32, CtxError> {
        self.0.first_token()
    }
    fn kv_size(&self, n: usize) -> usize {
        self.0.kv_size(n)
    }
    fn snapshot_size(&self) -> usize {
        self.0.snapshot_size()
    }
    fn export_kv(&mut self, n: usize) -> Result<KvCopy, CtxError> {
        self.0.export_kv(n)
    }
    fn exchange_kv(&mut self, kv: &mut KvCopy, live_n: usize) -> Result<(), CtxError> {
        self.0.exchange_kv(kv, live_n)
    }
}

/// Overwrite every K/V byte the engine holds (the full-attention rows and the sliding-window ring) with a pattern that is
/// finite as fp16 (0x5A5A, about 200) and is nobody's data. Nothing may be in flight.
fn poison_kv(eng: &Engine) {
    for b in [&eng.kv_swa, &eng.kv_full] {
        let b = b.borrow();
        unsafe { std::ptr::write_bytes(b.contents().as_ptr() as *mut u8, 0x5A, b.length()) };
    }
}

/// What the swap arm can poison on a context: the engine's K/V, between the decoy and the swap.
trait PoisonKv {
    fn poison_kv(&self);
}

impl PoisonKv for EngineCtx {
    fn poison_kv(&self) {
        poison_kv(self.engine())
    }
}

impl PoisonKv for NoRestore<'_> {
    fn poison_kv(&self) {
        poison_kv(self.0.engine())
    }
}

/// `EngineContext` over `EngineCtx` whose `exchange_kv` stops half way: the real exchange runs, then the second half of
/// the rows it put in is put back as it was before the exchange. A swap-in that did this is a bug that only a live
/// buffer with no stale right rows can show; `--swap-control-exchange` uses it to show the arm sees it.
struct PartialExchange<'a>(&'a mut EngineCtx);

impl PoisonKv for PartialExchange<'_> {
    fn poison_kv(&self) {
        poison_kv(self.0.engine())
    }
}

impl EngineContext for PartialExchange<'_> {
    type Snapshot = RealSnapshot;
    fn reset(&mut self) {
        self.0.reset()
    }
    fn prefill(&mut self, toks: &[u32], from: usize) -> Result<(), CtxError> {
        self.0.prefill(toks, from)
    }
    fn snapshot(&mut self) -> Result<RealSnapshot, CtxError> {
        self.0.snapshot()
    }
    fn restore(&mut self, s: &RealSnapshot) -> Result<(), CtxError> {
        self.0.restore(s)
    }
    fn truncate(&mut self, n_past: usize) {
        self.0.truncate(n_past)
    }
    fn first_token(&self) -> Result<u32, CtxError> {
        self.0.first_token()
    }
    fn kv_size(&self, n: usize) -> usize {
        self.0.kv_size(n)
    }
    fn snapshot_size(&self) -> usize {
        self.0.snapshot_size()
    }
    fn export_kv(&mut self, n: usize) -> Result<KvCopy, CtxError> {
        self.0.export_kv(n)
    }
    fn exchange_kv(&mut self, kv: &mut KvCopy, live_n: usize) -> Result<(), CtxError> {
        // A swap-in that stopped half way leaves the second half of the rows as they were before the exchange. Save those
        // bytes, run the real exchange, write them back: this control then holds exactly what the live buffer held, so it
        // is seen only when the arm made what the live buffer held wrong (the poison before the swap), and is not seen when
        // that held the right rows.
        let n_in = kv.n();
        let (half, row) = (n_in / 2, HD * 2);
        let (cap, nblk) = {
            let eng = self.0.engine();
            assert!(!eng.kv8, "the harness assumes dense fp16 K/V");
            let n_swa = eng.slot_kind.iter().filter(|k| k.0).count();
            let (cap, nblk) = (eng.full_cap.get(), (N_SLOT - n_swa) * 2 * NKV);
            assert!(cap >= n_in, "the K/V buffer holds {cap} rows; the exchange would grow it and move the rows this control saves");
            assert_eq!(eng.kv_full.borrow().length(), nblk * cap * row, "the K/V layout is not (slot, K|V, group) blocks of cap rows");
            (cap, nblk)
        };
        let saved: Vec<Vec<u8>> = {
            let buf = self.0.engine().kv_full.borrow();
            let base = buf.contents().as_ptr() as *const u8;
            (0..nblk).map(|b| unsafe { std::slice::from_raw_parts(base.add((b * cap + half) * row), (n_in - half) * row) }.to_vec()).collect()
        };
        self.0.exchange_kv(kv, live_n)?;
        let eng = self.0.engine();
        assert_eq!(eng.full_cap.get(), cap, "the exchange regrew the K/V buffer");
        let buf = eng.kv_full.borrow();
        let base = buf.contents().as_ptr() as *mut u8;
        for (b, rows) in saved.iter().enumerate() {
            unsafe { std::ptr::copy_nonoverlapping(rows.as_ptr(), base.add((b * cap + half) * row), rows.len()) };
        }
        Ok(())
    }
}

struct Replay {
    reports: Vec<PrefixReport>,
    lines: Vec<String>,
    stats: PrefixStats,
    committed: Vec<u32>,
}

/// Path A's prefill: each request through the cache, one after another, with no generation in between (the capture
/// carries the assistant turns), so `finish` records an empty generation.
fn replay<C: EngineContext<Snapshot = RealSnapshot>>(ctx: &mut C, ids: &[Vec<u32>]) -> Result<Replay, String> {
    let mut cache = PrefixCache::<RealSnapshot>::new(|_| {});
    let mut reports = Vec::new();
    for (i, req) in ids.iter().enumerate() {
        let id = (i + 1).to_string();
        let r = prepare(&mut cache, ctx, &id, req, 0).map_err(|e| format!("request {id}: prepare: {e}"))?;
        // whatever way the request was served, the live logits are those of its last token
        ctx.first_token().map_err(|e| format!("request {id}: first_token: {e}"))?;
        cache.finish(&[], req.len()).map_err(|e| format!("request {id}: finish: {e}"))?;
        reports.push(r);
    }
    let lines = reports.iter().enumerate().map(|(i, r)| report_line(&(i + 1).to_string(), r)).collect();
    Ok(Replay { reports, lines, stats: cache.stats(), committed: cache.committed().to_vec() })
}

/// `PrefixCache::prepare` with no guard, for a request whose first `head` tokens are the head of its prompt, and a
/// client that never leaves.
fn prepare<C: EngineContext<Snapshot = RealSnapshot>>(cache: &mut PrefixCache<RealSnapshot>, ctx: &mut C, id: &str, ids: &[u32], head: usize) -> Result<PrefixReport, PrepareError> {
    cache.prepare(ctx, id, ids, head, &mut |_, _| Ok(()), &|| false)
}

/// One request's prefix report as a `req=<id> key=value ...` line.
fn report_line(id: &str, r: &PrefixReport) -> String {
    let rollback = r.rollback.map_or("none".to_string(), |d| d.to_string());
    let restore = if r.restore_exact { "exact" } else { "none" };
    let full = if r.full_reprefill { "yes" } else { "no" };
    format!(
        "req={id} prompt_tokens={} prefilled_tokens={} committed={} lcp={} rollback={rollback} restore={restore} full_reprefill={full}",
        r.prompt_tokens, r.prefilled_tokens, r.committed, r.lcp
    )
}

/// What a replay through a parking cache leaves behind.
struct ParkRun {
    reports: Vec<PrefixReport>,
    events: Vec<String>,
    stats: PrefixStats,
    committed: Vec<u32>,
}

/// The cap the swap arm parks under: `serve-openai`'s default.
const PARK_CAP: usize = 4 << 30;

/// Why a parking replay stopped. `at_swap` is true only for the failure of the `prepare` of the request that swaps the
/// capture back in: the one place a broken swap-in can be refused by the cache itself. Any other failure is the harness's.
struct ReplayError {
    at_swap: bool,
    msg: String,
}

/// `replay` through a cache that parks. `decoy = Some((k, ids))` runs the decoy conversation just before request `k`
/// (0-based): the live context, the capture's, is parked by it and the request that follows swaps it back in. With a decoy,
/// every K/V byte the engine holds is poisoned between the decoy and that request.
fn replay_parking<C: EngineContext<Snapshot = RealSnapshot> + PoisonKv>(ctx: &mut C, ids: &[Vec<u32>], decoy: Option<(usize, &[u32])>, poison: bool) -> Result<ParkRun, ReplayError> {
    let harness = |msg: String| ReplayError { at_swap: false, msg };
    let events = Rc::new(RefCell::new(Vec::<String>::new()));
    let sink = events.clone();
    let mut cache = PrefixCache::<RealSnapshot>::new(move |l| sink.borrow_mut().push(l.to_string())).with_parking(PARK_CAP);
    let mut reports = Vec::new();
    for (i, req) in ids.iter().enumerate() {
        if let Some((k, d)) = decoy.filter(|(k, _)| *k == i) {
            prepare(&mut cache, ctx, "decoy", d, 0).map_err(|e| harness(format!("decoy before request {}: prepare: {e}", k + 1)))?;
            ctx.first_token().map_err(|e| harness(format!("decoy: first_token: {e}")))?;
            cache.finish(&[], d.len()).map_err(|e| harness(format!("decoy: finish: {e}")))?;
            if poison {
                ctx.poison_kv();
            }
        }
        let id = (i + 1).to_string();
        let swapping = decoy.is_some_and(|(k, _)| k == i);
        let r = prepare(&mut cache, ctx, &id, req, 0).map_err(|e| ReplayError { at_swap: swapping, msg: format!("request {id}: prepare: {e}") })?;
        ctx.first_token().map_err(|e| harness(format!("request {id}: first_token: {e}")))?;
        cache.finish(&[], req.len()).map_err(|e| harness(format!("request {id}: finish: {e}")))?;
        reports.push(r);
    }
    let events = events.borrow().clone();
    Ok(ParkRun { reports, events, stats: cache.stats(), committed: cache.committed().to_vec() })
}

/// An unrelated conversation of more than `MIN_PARK_TOKENS` tokens, to put in the live slot.
fn decoy_ids(tk: &Tokenizer, effort: f64) -> Vec<u32> {
    let text: String = (0..130).map(|i| format!("Decoy item {i}: unrelated words about gardens and rivers, number {}. ", i * 31 + 7)).collect();
    let body = format!(r#"{{"model":"m","messages":[{{"role":"user","content":"{text}"}}]}}"#);
    let req = parse_chat_request(body.as_bytes()).expect("the decoy request parses");
    let ids = prompt_tokens(tk, &req, Some(effort)).expect("the decoy tokenizes").0;
    assert!(ids.len() > MIN_PARK_TOKENS, "the decoy has {} tokens", ids.len());
    ids
}

/// The swap arm (module doc). Returns the exit code.
fn run_swap(o: &Opts, ctx: &mut EngineCtx, ids: &[Vec<u32>], tkr: &Tokenizer, cap: f32) -> ExitCode {
    let control = matches!(o.mode, Mode::SwapControl | Mode::SwapControlExchange);
    let fin = ids.last().unwrap().clone();
    let decoy = decoy_ids(tkr, o.effort);
    let (last, edit) = (ids.len() - 1, o.edit_before - 1);
    println!("swap arm{}{}: decoy of {} tokens, the capture's contexts are {} to {} tokens", match o.mode { Mode::SwapControl => " (CONTROL: restore is a no-op)", Mode::SwapControlExchange => " (CONTROL: exchange_kv stops half way)", _ => "" }, if o.no_poison { " (NO pre-swap poison)" } else { "" }, decoy.len(), ids[edit - 1].len(), fin.len());

    // X: the conversation never leaves the live slot. Its greedy tokens are what every arm forces.
    let t0 = Instant::now();
    ctx.reset();
    let x = match replay_parking(ctx, ids, None, false) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("reference replay failed: {}", e.msg);
            return ExitCode::FAILURE;
        }
    };
    let (toks, lx) = positions(ctx.engine(), fin.len(), o.n, None);
    eprintln!("[g1c] swap X: replay of {} requests + {} greedy steps in {:.1}s", ids.len(), o.n, t0.elapsed().as_secs_f64());
    println!("X greedy continuation ({} tokens): {:?}", toks.len(), lossy(tkr, &toks));
    println!("X stats: parks={} swaps={} evictions={} park_skips={}", x.stats.parks, x.stats.swaps, x.stats.evictions, x.stats.park_skips);
    if x.committed != fin || x.stats.swaps != 0 || x.stats.parks != 0 {
        println!("harness invalid: the reference run must park and swap nothing and end at the final prompt");
        return ExitCode::FAILURE;
    }

    let mut all_ok = true;
    for (arm, k) in [("append", last), ("rollback", edit)] {
        let t0 = Instant::now();
        ctx.reset();
        let run = match o.mode {
            Mode::SwapControl => replay_parking(&mut NoRestore(ctx), ids, Some((k, &decoy)), !o.no_poison),
            Mode::SwapControlExchange => replay_parking(&mut PartialExchange(ctx), ids, Some((k, &decoy)), !o.no_poison),
            _ => replay_parking(ctx, ids, Some((k, &decoy)), !o.no_poison),
        };
        let y = match run {
            Ok(r) => r,
            Err(e) => {
                println!("swap {arm}: the replay failed{}: {}", if e.at_swap { " at the swap" } else { "" }, e.msg);
                if control && e.at_swap {
                    // the cache itself refused the broken swap-in: the corruption was seen
                    println!("swap {arm}: control: corruption SEEN (the swap was refused)");
                } else {
                    // a failure anywhere else says nothing about the swap; it is the harness's, in a control too
                    all_ok = false;
                }
                continue;
            }
        };
        let (_, ly) = positions(ctx.engine(), fin.len(), o.n, Some(&toks));
        eprintln!("[g1c] swap {arm}: replay + {} forced steps in {:.1}s", o.n, t0.elapsed().as_secs_f64());
        for l in y.events.iter().filter(|l| l.starts_with("swap ") || l.starts_with("park ") || l.starts_with("park_skip ")) {
            println!("[park] {l}");
        }
        let (rx, ry) = (&x.reports[k], &y.reports[k]);
        println!("swap {arm}: request {} of {}: X {} | Y {}", k + 1, ids.len(), report_line("x", &rx), report_line("y", &ry));
        // the arm must be the arm: the request swapped, at the size of a qwen-code session, and was served the way X's
        // was (the same suffix, the same rollback), so the comparison below is of one thing and not another
        let shape_ok = y.stats.swaps == 1
            && ry.swapped
            && !rx.swapped
            && ry.committed >= 45_000
            && ry.prefilled_tokens == rx.prefilled_tokens
            && ry.rollback == rx.rollback
            && !ry.full_reprefill
            && (arm == "rollback") == ry.rollback.is_some()
            && y.committed == fin;
        println!("swap {arm}: swapped context {} tokens, swaps={} parks={} evictions={} park_skips={}, shape {}", ry.committed, y.stats.swaps, y.stats.parks, y.stats.evictions, y.stats.park_skips, if shape_ok { "ok" } else { "WRONG" });
        let c = compare(&lx, &ly, cap);
        show(&format!("swap {arm} X vs Y"), &c);
        for (i, p) in c.per_pos.iter().enumerate().filter(|(_, p)| p.ref_argmax != p.other_argmax) {
            println!("  disagree at pos {i}: X {} ({:?}) Y {} ({:?}) KL {:.3e}", p.ref_argmax, lossy(tkr, &[p.ref_argmax]), p.other_argmax, lossy(tkr, &[p.other_argmax]), p.kl);
        }
        let same = c.agree() == o.n && c.identical();
        if control {
            println!("swap {arm}: control: corruption {}", if !same { "SEEN" } else { "NOT SEEN" });
            all_ok &= !same && shape_ok;
        } else {
            println!("swap {arm}: criterion (every argmax equal, KL 0, over {}): {}", o.n, if same && shape_ok { "MET" } else { "NOT MET" });
            all_ok &= same && shape_ok;
        }
    }
    if control {
        println!("swap control: {}", if all_ok { "both arms show the corruption" } else { "an arm did not show it" });
    } else {
        println!("swap: {}", if all_ok { "MET in both arms" } else { "NOT MET" });
    }
    if all_ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

/// The last request of a capture.
fn last_request(path: &str) -> ChatRequest {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let line = text.lines().rfind(|l| !l.trim().is_empty()).unwrap_or_else(|| panic!("{path} is empty"));
    parse_chat_request(common::body_of(line).as_bytes()).unwrap_or_else(|e| panic!("{path}: {e}"))
}

/// What one pinned-head arm left behind.
struct PinRun {
    report: PrefixReport,
    events: Vec<String>,
    stats: PrefixStats,
    committed: Vec<u32>,
    pin_tokens: usize,
    pin_bytes: usize,
}

/// Session A through a cache with the pin on (and parking, 4 GiB), then, for the `swapped` arm, a decoy that parks A,
/// then session B. Returns what B's request did.
fn pin_replay<C: EngineContext<Snapshot = RealSnapshot>>(ctx: &mut C, a: (&[u32], usize), b: (&[u32], usize), decoy: Option<&[u32]>) -> Result<PinRun, String> {
    let events = Rc::new(RefCell::new(Vec::<String>::new()));
    let sink = events.clone();
    let mut cache = PrefixCache::<RealSnapshot>::new(move |l| sink.borrow_mut().push(l.to_string())).with_parking(PARK_CAP).with_pin(true);
    let step = |cache: &mut PrefixCache<RealSnapshot>, ctx: &mut C, id: &str, ids: &[u32], head: usize| -> Result<PrefixReport, String> {
        let r = prepare(cache, ctx, id, ids, head).map_err(|e| format!("{id}: prepare: {e}"))?;
        ctx.first_token().map_err(|e| format!("{id}: first_token: {e}"))?;
        cache.finish(&[], ids.len()).map_err(|e| format!("{id}: finish: {e}"))?;
        Ok(r)
    };
    let ra = step(&mut cache, ctx, "A", a.0, a.1)?;
    println!("  A: {}", report_line("A", &ra));
    if let Some(d) = decoy {
        let rd = step(&mut cache, ctx, "decoy", d, 0)?;
        println!("  decoy: {}", report_line("decoy", &rd));
    }
    let report = step(&mut cache, ctx, "B", b.0, b.1)?;
    let events = events.borrow().clone();
    Ok(PinRun { report, events, stats: cache.stats(), committed: cache.committed().to_vec(), pin_tokens: cache.pin_tokens(), pin_bytes: cache.pin_bytes() })
}

/// The pinned-head arm (module doc). Returns the exit code.
fn run_pin(o: &Opts) -> ExitCode {
    let control = o.mode == Mode::PinControl;
    let (ra_req, rb_req) = (last_request(&o.run), last_request(&o.run_b));
    let t0 = Instant::now();
    let eng = Engine::load_with(&o.model, o.ctx, false);
    let tk: SharedTokenizer = Arc::new(OnceLock::new());
    assert!(tk.set(Tokenizer::load(&eng.g)).is_ok());
    eng.reserve(EXT.min(o.ctx), false);
    let cap = eng.softcap;
    let mut ctx = EngineCtx::new(eng, tk.clone());
    eprintln!("[g1c] engine loaded in {:.1}s (model {})", t0.elapsed().as_secs_f64(), o.model);
    let tkr = tk.get().unwrap();
    let (a, ha) = prompt_tokens(tkr, &ra_req, Some(o.effort)).expect("session A tokenizes");
    let (b, hb) = prompt_tokens(tkr, &rb_req, Some(o.effort)).expect("session B tokenizes");
    let decoy = decoy_ids(tkr, o.effort);
    println!("pinned-head arm{}: A = {} ({} tokens, head {ha}), B = {} ({} tokens, head {hb}), lcp(A, B) = {}", if control { " (CONTROL: restore is a no-op)" } else { "" }, o.run, a.len(), o.run_b, b.len(), common_prefix(&a, &b));
    if ha != hb || a[..ha] != b[..hb] || ha < inkling::openai::prefix::MIN_PIN_TOKENS || a == b || a.len() < 45_000 || b.len() < 45_000 {
        println!("harness invalid: the sessions must share a head of at least {} tokens, differ, and be 45,000 tokens or more each", inkling::openai::prefix::MIN_PIN_TOKENS);
        return ExitCode::FAILURE;
    }
    assert!(b.len() + o.n + 2 < o.ctx && a.len() + 2 < o.ctx, "the prompts and {} tokens do not fit --ctx {}", o.n, o.ctx);

    // X: a cold prefill of B from position 0 (no cache, no pin, no split), greedy; then, outside the control, the same
    // again with those tokens forced: the reference. The two must agree bit for bit or X is not a reference.
    let t0 = Instant::now();
    let (toks, lx1) = path_b(&mut ctx, &b, o.n, None).expect("X prefill");
    eprintln!("[g1c] pin X: cold prefill of {} tokens + {} greedy steps in {:.1}s", b.len(), o.n, t0.elapsed().as_secs_f64());
    println!("X greedy continuation ({} tokens): {:?}", toks.len(), lossy(tkr, &toks));
    let lx = if control {
        lx1
    } else {
        let t0 = Instant::now();
        let (_, lx2) = path_b(&mut ctx, &b, o.n, Some(&toks)).expect("X' prefill");
        eprintln!("[g1c] pin X': cold prefill again + {} forced steps in {:.1}s", o.n, t0.elapsed().as_secs_f64());
        let bb = compare(&lx1, &lx2, cap);
        show("X vs X'", &bb);
        if !bb.identical_over(o.n) {
            println!("harness invalid: two cold prefills of B differ ({} of {} argmax equal, worst KL {:.3e})", bb.agree(), o.n, bb.kl_worst().0);
            return ExitCode::FAILURE;
        }
        lx2
    };

    let mut all_ok = true;
    for arm in ["live", "swapped"].into_iter().filter(|a| o.arm == "both" || o.arm == *a) {
        let t0 = Instant::now();
        ctx.reset();
        let d = (arm == "swapped").then_some(&decoy[..]);
        let run = if control { pin_replay(&mut NoRestore(&mut ctx), (&a, ha), (&b, hb), d) } else { pin_replay(&mut ctx, (&a, ha), (&b, hb), d) };
        let y = match run {
            Ok(r) => r,
            Err(e) => {
                println!("pin {arm}: the replay failed: {e}");
                if control {
                    println!("pin {arm}: control: corruption SEEN (the run failed)");
                } else {
                    all_ok = false;
                }
                continue;
            }
        };
        let (_, ly) = positions(ctx.engine(), b.len(), o.n, Some(&toks));
        eprintln!("[g1c] pin {arm}: replay + {} forced steps in {:.1}s", o.n, t0.elapsed().as_secs_f64());
        for l in y.events.iter().filter(|l| l.starts_with("pin") || l.starts_with("swap ") || l.starts_with("park ")) {
            println!("[park] {l}");
        }
        let r = &y.report;
        println!("pin {arm}: B: {}", report_line("B", &r));
        println!("pin {arm}: pin {} tokens {} bytes, stats pins={} pin_restores={} swaps={} full_reprefills={}", y.pin_tokens, y.pin_bytes, y.stats.pins, y.stats.pin_restores, y.stats.swaps, y.stats.full_reprefills);
        // the arm must be the arm: B was served from the pin, prefilled exactly what follows the head, and (swapped) came
        // in by a swap; the pin was taken once, by A's cold prefill
        let shape_ok = r.pin_restored
            && r.prefilled_tokens == b.len() - hb
            && !r.full_reprefill
            && r.rollback.is_none()
            && r.swapped == (arm == "swapped")
            && y.stats.pins == 1
            && y.stats.pin_restores == 1
            && y.pin_tokens == ha
            && y.committed == b;
        println!("pin {arm}: B prefilled {} of {} tokens, shape {}", r.prefilled_tokens, b.len(), if shape_ok { "ok" } else { "WRONG" });
        let c = compare(&lx, &ly, cap);
        show(&format!("pin {arm} X vs Y"), &c);
        for (i, p) in c.per_pos.iter().enumerate().filter(|(_, p)| p.ref_argmax != p.other_argmax) {
            println!("  disagree at pos {i}: X {} ({:?}) Y {} ({:?}) KL {:.3e}", p.ref_argmax, lossy(tkr, &[p.ref_argmax]), p.other_argmax, lossy(tkr, &[p.other_argmax]), p.kl);
        }
        let same = c.agree() == o.n && c.identical();
        if control {
            println!("pin {arm}: control: corruption {}", if !same { "SEEN" } else { "NOT SEEN" });
            all_ok &= !same && shape_ok;
        } else {
            println!("pin {arm}: criterion (every argmax equal, KL 0, over {}): {}", o.n, if same && shape_ok { "MET" } else { "NOT MET" });
            all_ok &= same && shape_ok;
        }
    }
    if control {
        println!("pin control: {}", if all_ok { "every arm shows the corruption" } else { "an arm did not show it" });
    } else {
        println!("pin: {}", if all_ok { "MET" } else { "NOT MET" });
    }
    if all_ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

fn show(label: &str, c: &Comparison) {
    for l in c.report().lines() {
        println!("{label}: {l}");
    }
}

fn lossy(tk: &Tokenizer, toks: &[u32]) -> String {
    let bytes: Vec<u8> = toks.iter().flat_map(|&t| tk.decode_bytes(t)).collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

fn main() -> ExitCode {
    let o = parse_opts();
    let t_all = Instant::now();
    if matches!(o.mode, Mode::Pin | Mode::PinControl) {
        let code = run_pin(&o);
        eprintln!("[g1c] done in {:.1}s", t_all.elapsed().as_secs_f64());
        return code;
    }

    // The capture. Every line is one request; the body is what the client sent.
    let text = std::fs::read_to_string(&o.run).unwrap_or_else(|e| panic!("{}: {e}", o.run));
    let mut reqs: Vec<ChatRequest> = text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .enumerate()
        .map(|(i, l)| parse_chat_request(common::body_of(l).as_bytes()).unwrap_or_else(|e| panic!("{}#{i}: {e}", o.run)))
        .collect();
    println!("capture {} : {} main-loop requests, edit before request {}", o.run, reqs.len(), o.edit_before);
    assert!(reqs.len() >= 10, "the capture needs at least 10 main-loop requests");
    assert!(o.edit_before <= reqs.len(), "--edit-before is past the last request");

    // The forced divergence (path A and B both use the edited conversation).
    let m = match target_message(&reqs, o.edit_before) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::FAILURE;
        }
    };
    let orig_len = match force_edit(&mut reqs, o.edit_before, m) {
        Ok(n) => n,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::FAILURE;
        }
    };
    println!("edit: message {m} of request {} (assistant turn, {orig_len} bytes of text) gets \"{EDIT_MARK}\" in front, in requests {}..={}", o.edit_before - 1, o.edit_before, reqs.len());

    // One engine, loaded once, dense fp16 K/V as `serve-openai` runs it. The ring is grown to its final size first so
    // every snapshot has the same length (`RealEngine::new` does the same).
    let t0 = Instant::now();
    let eng = Engine::load_with(&o.model, o.ctx, false);
    let tk: SharedTokenizer = Arc::new(OnceLock::new());
    assert!(tk.set(Tokenizer::load(&eng.g)).is_ok());
    eng.reserve(EXT.min(o.ctx), false);
    let cap = eng.softcap;
    let mut ctx = EngineCtx::new(eng, tk.clone());
    eprintln!("[g1c] engine loaded in {:.1}s (model {})", t0.elapsed().as_secs_f64(), o.model);
    let tkr = tk.get().unwrap();

    let ids: Vec<Vec<u32>> = reqs.iter().enumerate().map(|(i, r)| prompt_tokens(tkr, r, Some(o.effort)).unwrap_or_else(|e| panic!("request {}: {e}", i + 1)).0).collect();
    let fin = ids.last().unwrap().clone();
    println!("prompt tokens per request: {:?}", ids.iter().map(Vec::len).collect::<Vec<_>>());
    assert!(fin.len() + o.n + 2 < o.ctx, "the final prompt and {} tokens do not fit --ctx {}", o.n, o.ctx);
    assert!(fin.len() > EXT, "the final prompt must be longer than the {EXT}-token window, or a cold start could not be told from a stale ring");
    let (a, b) = (&ids[o.edit_before - 2], &ids[o.edit_before - 1]);
    let before = &ids[o.edit_before.saturating_sub(3)];
    println!(
        "request {} leaves request {}'s prompt at token {} of {} (request {}'s prompt ends at {})",
        o.edit_before,
        o.edit_before - 1,
        common_prefix(a, b),
        a.len(),
        o.edit_before - 2,
        before.len()
    );

    if matches!(o.mode, Mode::Swap | Mode::SwapControl | Mode::SwapControlExchange) {
        let code = run_swap(&o, &mut ctx, &ids, tkr, cap);
        eprintln!("[g1c] done in {:.1}s", t_all.elapsed().as_secs_f64());
        return code;
    }

    // Path B, first pass: greedy decode on a cold engine.
    let t0 = Instant::now();
    let (toks, lb1) = path_b(&mut ctx, &fin, o.n, None).expect("path B prefill");
    eprintln!("[g1c] B: cold prefill of {} tokens + {} decode steps in {:.1}s", fin.len(), o.n, t0.elapsed().as_secs_f64());
    println!("B greedy continuation ({} tokens): {:?}", toks.len(), lossy(tkr, &toks));

    println!("--- non-vacuity: B vs B (the same logits)");
    let same = compare(&lb1, &lb1, cap);
    show("B vs B", &same);

    // Path B, second pass: reset, a prefill from 0, the same tokens forced. This is path B's reference.
    let t0 = Instant::now();
    let (toks2, lb) = path_b(&mut ctx, &fin, o.n, Some(&toks)).expect("path B' prefill");
    eprintln!("[g1c] B': cold prefill again + {} forced steps in {:.1}s", o.n, t0.elapsed().as_secs_f64());
    assert_eq!(toks2, toks);
    println!("--- B vs B' (a second cold prefill after reset, same tokens forced)");
    let bb = compare(&lb1, &lb, cap);
    show("B vs B'", &bb);

    if o.mode == Mode::SelfCheck {
        let ok = same.identical() && bb.identical() && same.agree() == o.n && bb.agree() == o.n;
        println!("self check: {}", if ok { "PASS (identical)" } else { "FAIL" });
        eprintln!("[g1c] done in {:.1}s", t_all.elapsed().as_secs_f64());
        return if ok { ExitCode::SUCCESS } else { ExitCode::FAILURE };
    }

    // B and B' are the same cold prefill twice, with other work on the engine in between: they must agree exactly, or
    // `reset` plus a prefill from 0 leaves old state behind and B is not a reference. The default and control runs
    // stop here when they do not, instead of comparing A with a reference that moves.
    if !bb.identical_over(o.n) {
        println!("harness invalid: B and B' differ ({} of {} argmax equal, worst KL {:.3e}); a cold prefill is not reproducible, so it cannot be the reference", bb.agree(), o.n, bb.kl_worst().0);
        return ExitCode::FAILURE;
    }

    // Path A: the capture through the prefix cache, from a cold context, then the same tokens forced from A's own
    // state. Nothing is prefilled again after the replay.
    let t0 = Instant::now();
    ctx.reset();
    let rep = if o.mode == Mode::Control { replay(&mut NoRestore(&mut ctx), &ids) } else { replay(&mut ctx, &ids) };
    let rep = match rep {
        Ok(r) => r,
        Err(e) => {
            eprintln!("path A replay failed: {e}");
            return ExitCode::FAILURE;
        }
    };
    eprintln!("[g1c] A: replay of {} requests in {:.1}s", ids.len(), t0.elapsed().as_secs_f64());
    println!("--- path A: prefix cache, request by request{}", if o.mode == Mode::Control { " (CONTROL: restore is a no-op)" } else { "" });
    for l in &rep.lines {
        println!("[prefix] {l}");
    }
    let s = rep.stats;
    println!("prefix stats: requests={} cold_starts={} rollbacks={} exact_restores={} full_reprefills={}", s.requests, s.cold_starts, s.rollbacks, s.exact_restores, s.full_reprefills);
    assert_eq!(rep.committed, fin, "A's committed list is not the final prompt");
    let forced_rb = rep.reports[o.edit_before - 1].rollback;
    let rollback_ok = forced_rb.is_some() && s.rollbacks == 1 && s.full_reprefills == 0 && rep.reports.iter().enumerate().all(|(i, r)| (i == o.edit_before - 1) == r.rollback.is_some());
    match forced_rb {
        Some(d) => println!("forced rollback: request {} rolled back {d} tokens: {}", o.edit_before, rep.lines[o.edit_before - 1]),
        None => println!("forced rollback: NOT HAPPENED at request {}: {}", o.edit_before, rep.lines[o.edit_before - 1]),
    }
    if !rollback_ok {
        println!("harness invalid: expected exactly one rollback, at request {}, and no full re-prefill", o.edit_before);
        return ExitCode::FAILURE;
    }

    let t0 = Instant::now();
    let (_, la) = positions(ctx.engine(), fin.len(), o.n, Some(&toks));
    eprintln!("[g1c] A: {} forced steps in {:.1}s", o.n, t0.elapsed().as_secs_f64());
    // the logits A starts from are the ones its last prefill left; its first greedy token must be B's first token
    println!("A's position-0 argmax {} / B's first token {}", argmax(&la[0].iter().map(|&x| inkling::openai::logit_compare::softcap(x, cap)).collect::<Vec<_>>()), toks[0]);

    println!("--- B' (reference) vs A, KL(B||A), {} positions", o.n);
    let c = compare(&lb, &la, cap);
    show("B vs A", &c);
    for (i, p) in c.per_pos.iter().enumerate().filter(|(_, p)| p.ref_argmax != p.other_argmax) {
        println!("  disagree at pos {i}: B {} ({:?}) A {} ({:?}) KL {:.3e}", p.ref_argmax, lossy(tkr, &[p.ref_argmax]), p.other_argmax, lossy(tkr, &[p.other_argmax]), p.kl);
    }
    let met = c.meets_g1c();
    println!(
        "G1c criterion (at most {G1C_MAX_DISAGREE} disagreeing of {}, worst KL <= {G1C_MAX_WORST_KL}): {}",
        o.n,
        if met { "MET" } else { "NOT MET" }
    );
    eprintln!("[g1c] done in {:.1}s", t_all.elapsed().as_secs_f64());
    match o.mode {
        Mode::Control => {
            let seen = !met || !c.identical();
            println!("control: corruption {}", if !met { "SEEN (criterion not met)" } else if seen { "seen only as a non-zero KL" } else { "NOT SEEN" });
            if seen {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            }
        }
        _ => {
            if met {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            }
        }
    }
}
