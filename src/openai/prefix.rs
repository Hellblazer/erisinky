//! Prefix reuse (RDR-017 Decision 1, bead gj36.2.13): keep the token list the context holds, find how much of the
//! next request it already has, and feed the engine only the rest.
//!
//! The context has two kinds of state. Full-attention K/V is indexed by position, so rewinding it is a change of
//! `n_past`. The conv state and the sliding-window ring are recurrent: after position `p` they hold a function of
//! everything before it, and no truncate rewinds them. So a context can go back to position `p` only by restoring a
//! snapshot taken at exactly `p`. A snapshot also carries the next-token logits at `p`, so a context restored from
//! one can produce its first token without feeding anything (`EngineContext::first_token`).
//!
//! # Checkpoints (Sam's decision of 2026-11-29, replacing the end-of-generation checkpoint)
//! At most two are kept: the end of the current committed prompt (`cur`) and the end of the prompt before it
//! (`prev`). A checkpoint's position is always the length of a request's prompt. A request is served as follows,
//! with `lcp` the longest common prefix of the request and the committed list:
//! - empty context: `Cold`, prefill everything (neither a rollback nor a re-prefill);
//! - request equals the committed list: `Same`, prefill nothing (the live logits are those of the list's end);
//! - the committed list is a prefix of the request: `Append`, prefill the suffix, no checkpoint needed;
//! - otherwise the request leaves the committed list early. Restore the latest checkpoint at or before `lcp`
//!   (`Rollback`, logged with depth `committed.len() - pos`), truncate to it and prefill `req[pos..]`. A checkpoint
//!   at exactly the end of the request needs logits, since nothing is left to feed: an exact retry is then a restore
//!   alone, `prefilled_tokens=0`, and the first token comes from the restored logits (`LogitsSource::Restored`). A
//!   checkpoint without logits is usable only below the request's last token;
//! - no usable checkpoint: `Full`, reset and prefill everything, counted apart from rollbacks (residual z7dk).
//!
//! Lifecycle, per request, in this order:
//! 1. Drop what the request makes untrue: after a `Rollback`, every checkpoint with `pos > lcp` (it describes tokens
//!    that differ from the request's); after `Cold` or `Full`, all of them. After `Same` and `Append` none (all are
//!    at or before the committed length). A restore the engine refuses drops that checkpoint and re-plans.
//! 2. Prefill the suffix.
//! 3. Promote. `prev` becomes the latest remaining checkpoint below the request's end (the old `cur`, or the old
//!    `prev` when the old `cur` was dropped); every other old checkpoint is dropped, then `cur` is taken at the
//!    request's end, or kept when a checkpoint with logits already stands exactly there (an exact retry). Promotion
//!    relabels, it copies nothing, and the drops come before the new snapshot, so at most two snapshots are alive
//!    at any moment and a third is never allocated.
//! 4. `finish` records the generated tokens. No snapshot is taken: the end of the generation is not a checkpoint.
//!
//! A checkpoint never describes overwritten tokens: it is dropped in step 1 as soon as a request differs from the
//! tokens it covers, and the tokens before `lcp` are the same ones the prefill rewrites.
//!
//! Memory: a checkpoint is `Engine::snapshot()`, the conv state plus the sliding-window ring (about 164 MiB at a
//! full window, smaller below 1024 tokens), plus the logits (`n_vocab` f32, about 0.8 MB at a 200k vocabulary). Two
//! of them are about 329 MiB on top of the model and the K/V. One snapshot (a memcpy of that size) is taken per
//! request, none at the end of a generation.
//!
//! # The engine-side context guard (gj36.2.12 and gj36.2.13 together)
//! The check `Prompt::fit(n_past, new_tokens, max_ctx)` the engine makes before prefill counts what the plan will
//! feed, not the whole prompt: `n_past` is the position the context is at once the plan is applied (the checkpoint's
//! position after a rollback, 0 after `Cold` or `Full`, the committed length for `Same` and `Append`) and
//! `new_tokens` is the suffix after it. `prepare_guarded` calls it with exactly those two numbers after the plan is
//! chosen and before the engine is touched (no reset, restore, truncate or prefill has run), so a refusal leaves the
//! context and the cache as they were. The suffix can be empty (`Same`, or an exact retry restored with its logits):
//! the check still runs, since the first token has to fit, and `EngineContext::prefill` is never called with no
//! tokens (`Session::prefill` asserts on that). A restore the engine refuses re-plans with a longer suffix and the
//! check runs again with the new numbers.
//!
//! The pure decisions (`common_prefix`, `plan`) need no engine. `PrefixCache` drives an `EngineContext`.

use super::engine_api::{CtxError, EngineContext, SnapshotInfo};
use super::request::ApiError;

/// Length of the longest common prefix of `a` and `b`.
pub fn common_prefix(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// Why `prepare_guarded` stopped.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PrepareError {
    /// The context guard refused before the engine was touched. The cache and the context are as they were.
    Guard(ApiError),
    /// The engine failed. The cache has invalidated itself.
    Ctx(CtxError),
}

/// What `plan` needs to know of a checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CkInfo {
    pub pos: usize,
    pub logits: bool,
}

/// What to do with one request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Plan {
    /// The context is empty: prefill everything. Nothing is lost, so it is neither a rollback nor a re-prefill.
    Cold,
    /// The request is the committed list: nothing to prefill.
    Same,
    /// The committed list is a prefix of the request: prefill from `from`.
    Append { from: usize },
    /// Restore the checkpoint at `pos`, truncate to it, prefill from there (nothing when `pos` is the request's end).
    Rollback { pos: usize },
    /// Nothing usable: reset and prefill everything.
    Full,
}

/// The decision, from lengths alone. `lcp` is `common_prefix(committed, request)`.
pub fn plan(committed_len: usize, lcp: usize, req_len: usize, cks: &[CkInfo]) -> Plan {
    if committed_len == 0 {
        return Plan::Cold;
    }
    if lcp == committed_len {
        // The context is at the end of what the request starts with: no rewind, so no checkpoint is needed.
        return if req_len == committed_len { Plan::Same } else { Plan::Append { from: committed_len } };
    }
    // The request leaves the committed list before its end, so the recurrent state has to go back to a checkpoint
    // at `lcp` or earlier. One at the request's very end leaves no token to feed, so it must carry the logits.
    cks.iter()
        .filter(|c| c.pos <= lcp && (c.pos < req_len || c.logits))
        .map(|c| c.pos)
        .max()
        .map_or(Plan::Full, |pos| Plan::Rollback { pos })
}

/// Where the logits of the request's last token are, for the first sampled token.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogitsSource {
    /// The engine computed them (a prefill, or the end of the last generation for an identical request).
    Live,
    /// Nothing was prefilled: they were put back from a checkpoint by `restore`.
    Restored,
}

/// What `prepare` did, for the log line and for the caller's own reporting.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefixReport {
    pub prompt_tokens: usize,
    pub prefilled_tokens: usize,
    /// Tokens the context held before this request (the committed list).
    pub committed: usize,
    /// Longest common prefix of the request and the committed list: where this request first differs from what the
    /// context held. Equal to `committed` for an append; a rollback or full re-prefill means it is less. With the
    /// previous request's `prompt_tokens` it tells a changed prompt (`lcp` below it) from a re-tokenized generation
    /// (`lcp` at or past it).
    pub lcp: usize,
    /// Tokens of context given up, `committed - pos`, when a checkpoint was restored and the request still had
    /// tokens to prefill. `None` otherwise, an end-of-request restore included (`restore_exact`).
    pub rollback: Option<usize>,
    /// The request's end is a checkpoint with logits: restored, nothing prefilled (a retry of the same prompt).
    /// Not a rollback: the generation after the checkpoint is given up, the prompt is unchanged. It is counted in
    /// `PrefixStats::exact_restores`, so exact retries do not inflate the rollback rate (G1d).
    pub restore_exact: bool,
    pub full_reprefill: bool,
    pub logits: LogitsSource,
}

impl PrefixReport {
    /// `prompt_tokens=N prefilled_tokens=M committed=C lcp=L rollback=<depth|none> restore=<exact|none>
    /// full_reprefill=<yes|no>`: the prefix half of the request log line (`reqlog`), which P3 parses.
    pub fn fields(&self) -> String {
        let rollback = self.rollback.map_or("none".to_string(), |d| d.to_string());
        let restore = if self.restore_exact { "exact" } else { "none" };
        let full = if self.full_reprefill { "yes" } else { "no" };
        format!(
            "prompt_tokens={} prefilled_tokens={} committed={} lcp={} rollback={rollback} restore={restore} full_reprefill={full}",
            self.prompt_tokens, self.prefilled_tokens, self.committed, self.lcp
        )
    }

    /// `req=<id> ` followed by `fields()`.
    pub fn line(&self, req_id: &str) -> String {
        format!("req={req_id} {}", self.fields())
    }
}

/// Counters over the life of the cache. A full re-prefill is not a rollback (residual z7dk).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PrefixStats {
    pub requests: usize,
    pub cold_starts: usize,
    /// Checkpoint restores that still left tokens to prefill. A restore at the request's end is `exact_restores`.
    pub rollbacks: usize,
    /// Restores at the request's end (`PrefixReport::restore_exact`).
    pub exact_restores: usize,
    pub full_reprefills: usize,
}

struct Checkpoint<S> {
    pos: usize,
    snap: S,
}

pub struct PrefixCache<S> {
    committed: Vec<u32>,
    /// At most two, ascending by position: `prev`, `cur`.
    cks: Vec<Checkpoint<S>>,
    /// `Some(prompt length)` between `prepare` and `finish`.
    prompt_len: Option<usize>,
    stats: PrefixStats,
    log: Box<dyn FnMut(&str)>,
}

impl<S: SnapshotInfo> PrefixCache<S> {
    /// `log` gets one line per request, without a prefix: `req=7 prompt_tokens=...`.
    pub fn new(log: impl FnMut(&str) + 'static) -> Self {
        PrefixCache { committed: Vec::new(), cks: Vec::new(), prompt_len: None, stats: PrefixStats::default(), log: Box::new(log) }
    }

    /// A cache that writes its lines to stderr as `[inkling] <line>`.
    pub fn with_stderr() -> Self {
        Self::new(|l| eprintln!("[inkling] {l}"))
    }

    pub fn stats(&self) -> PrefixStats {
        self.stats
    }

    /// The tokens the context holds.
    pub fn committed(&self) -> &[u32] {
        &self.committed
    }

    /// Positions of the checkpoints held, ascending: the one before the current prompt (if any), then the current.
    pub fn checkpoints(&self) -> Vec<usize> {
        self.cks.iter().map(|c| c.pos).collect()
    }

    /// Forget everything. The engine state is unknown (an error, a cancelled prefill): the next request is cold.
    pub fn invalidate(&mut self) {
        self.committed.clear();
        self.cks.clear();
        self.prompt_len = None;
    }

    /// Bring the context to `req` minus whatever it already holds. On `Ok` the context holds exactly `req`, and
    /// `ctx.first_token()` and the engine's logits are those of its last token (`report.logits` says whether they
    /// were computed or restored). The caller generates, then calls `finish` (or `invalidate` when the engine
    /// failed). On `Err` the cache has already invalidated itself.
    pub fn prepare<C: EngineContext<Snapshot = S>>(&mut self, ctx: &mut C, req_id: &str, req: &[u32]) -> Result<PrefixReport, CtxError> {
        self.prepare_guarded(ctx, req_id, req, &mut |_, _| Ok(())).map_err(|e| match e {
            PrepareError::Ctx(e) => e,
            PrepareError::Guard(e) => CtxError::new(e.message),
        })
    }

    /// `prepare` with the engine-side context guard. `fit(n_past, new_tokens)` is called once the plan is chosen, with
    /// the position the context will be at and the suffix that will be prefilled after it (module doc), before any
    /// engine call. An `Err` from it ends the call as `PrepareError::Guard` and leaves everything untouched.
    pub fn prepare_guarded<C: EngineContext<Snapshot = S>>(
        &mut self,
        ctx: &mut C,
        req_id: &str,
        req: &[u32],
        fit: &mut dyn FnMut(usize, usize) -> Result<(), ApiError>,
    ) -> Result<PrefixReport, PrepareError> {
        if req.is_empty() {
            return Err(PrepareError::Ctx(CtxError::new("empty prompt")));
        }
        if self.prompt_len.is_some() {
            // The last request was never finished: the engine may be anywhere past its prompt.
            self.invalidate();
        }
        let before = self.committed.len();
        let lcp = common_prefix(&self.committed, req);
        match self.apply(ctx, req, lcp, fit) {
            Ok((start, plan)) => {
                // A restore at the request's very end prefills nothing: the prompt is unchanged and only the
                // generation after it is given up. That is a retry, not a rollback.
                let exact = matches!(plan, Plan::Rollback { .. }) && start == req.len();
                let report = PrefixReport {
                    prompt_tokens: req.len(),
                    prefilled_tokens: req.len() - start,
                    committed: before,
                    lcp,
                    rollback: match plan {
                        Plan::Rollback { pos } if !exact => Some(before - pos),
                        _ => None,
                    },
                    restore_exact: exact,
                    full_reprefill: plan == Plan::Full,
                    logits: if exact { LogitsSource::Restored } else { LogitsSource::Live },
                };
                self.stats.requests += 1;
                match plan {
                    Plan::Cold => self.stats.cold_starts += 1,
                    Plan::Rollback { .. } if exact => self.stats.exact_restores += 1,
                    Plan::Rollback { .. } => self.stats.rollbacks += 1,
                    Plan::Full => self.stats.full_reprefills += 1,
                    Plan::Same | Plan::Append { .. } => {}
                }
                self.committed.truncate(start);
                self.committed.extend_from_slice(&req[start..]);
                self.promote(ctx);
                self.prompt_len = Some(req.len());
                (self.log)(&report.line(req_id));
                Ok(report)
            }
            Err(PrepareError::Guard(e)) => Err(PrepareError::Guard(e)),
            Err(e) => {
                self.invalidate();
                Err(e)
            }
        }
    }

    /// Lifecycle steps 1 and 2: drop what the request makes untrue, restore, prefill. Returns the position the
    /// prefill started at (the request length when there was none) and the plan that was followed.
    fn apply<C: EngineContext<Snapshot = S>>(
        &mut self,
        ctx: &mut C,
        req: &[u32],
        lcp: usize,
        fit: &mut dyn FnMut(usize, usize) -> Result<(), ApiError>,
    ) -> Result<(usize, Plan), PrepareError> {
        loop {
            let infos: Vec<CkInfo> = self.cks.iter().map(|c| CkInfo { pos: c.pos, logits: c.snap.has_logits() }).collect();
            let p = plan(self.committed.len(), lcp, req.len(), &infos);
            // Where the context will be once the plan is applied, so what the guard counts is the suffix after it.
            let at = match p {
                Plan::Same => req.len(),
                Plan::Append { from } => from,
                Plan::Cold | Plan::Full => 0,
                Plan::Rollback { pos } => pos,
            };
            fit(at, req.len() - at).map_err(PrepareError::Guard)?;
            let start = match p {
                Plan::Same => req.len(),
                Plan::Append { from } => from,
                Plan::Cold | Plan::Full => {
                    ctx.reset();
                    self.cks.clear();
                    self.committed.clear();
                    0
                }
                Plan::Rollback { pos } => {
                    let i = self.cks.iter().position(|c| c.pos == pos).expect("planned checkpoint is held");
                    if ctx.restore(&self.cks[i].snap).is_err() {
                        // All or nothing: the engine is as it was. Lose this checkpoint and plan again.
                        self.cks.remove(i);
                        continue;
                    }
                    // Recurrent state is now that of position `pos`; only now may the position go back to it.
                    ctx.truncate(pos);
                    // A checkpoint past `lcp` describes tokens the request does not have.
                    self.cks.retain(|c| c.pos <= lcp);
                    pos
                }
            };
            if start < req.len() {
                ctx.prefill(&req[start..], start).map_err(PrepareError::Ctx)?;
            }
            return Ok((start, p));
        }
    }

    /// Lifecycle step 3. `prev` is the latest checkpoint below the request's end; everything else is dropped before
    /// the new snapshot is taken, so there are never three.
    fn promote<C: EngineContext<Snapshot = S>>(&mut self, ctx: &mut C) {
        let end = self.committed.len();
        let mut old = std::mem::take(&mut self.cks);
        let cur = old.iter().position(|c| c.pos == end && c.snap.has_logits()).map(|i| old.remove(i));
        old.retain(|c| c.pos < end);
        let prev = old.pop(); // the latest; the rest drop here
        drop(old);
        let cur = cur.or_else(|| ctx.snapshot().ok().filter(|s| s.pos() == end).map(|snap| Checkpoint { pos: end, snap }));
        self.cks = prev.into_iter().chain(cur).collect();
    }

    /// Lifecycle step 4. `generated` are the tokens sampled, `n_past` the context length after it. Tokens the
    /// engine sampled but never fed (a pending token) are not in the context, so `n_past` can be less than
    /// `prompt + generated.len()`.
    pub fn finish(&mut self, generated: &[u32], n_past: usize) -> Result<(), CtxError> {
        let Some(p) = self.prompt_len.take() else {
            self.invalidate();
            return Err(CtxError::new("finish without a prepared request"));
        };
        if self.committed.len() != p || n_past < p || n_past > p + generated.len() {
            self.invalidate();
            return Err(CtxError::new(format!("generation ended at {n_past}, outside {p}..={}", p + generated.len())));
        }
        self.committed.extend_from_slice(&generated[..n_past - p]);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::openai::engine_api::{CtxCall, FakeContext, FakeSnapshot};
    use std::cell::RefCell;
    use std::rc::Rc;

    struct Rig {
        ctx: FakeContext,
        cache: PrefixCache<FakeSnapshot>,
        lines: Rc<RefCell<Vec<String>>>,
    }

    impl Rig {
        fn new() -> Rig {
            let lines = Rc::new(RefCell::new(Vec::new()));
            let sink = lines.clone();
            Rig { ctx: FakeContext::new(), cache: PrefixCache::new(move |l| sink.borrow_mut().push(l.to_string())), lines }
        }

        /// One request with its generation. The context ends with `req ++ gen`.
        fn turn(&mut self, id: &str, req: &[u32], gen: &[u32]) -> PrefixReport {
            let r = self.cache.prepare(&mut self.ctx, id, req).expect("prepare");
            assert_eq!(self.ctx.kv(), req, "after prepare the context holds the request");
            assert!(self.ctx.coherent());
            // Whatever way the request was served, the first token is the one a fresh context would produce.
            assert_eq!(self.ctx.first_token(), Ok(FakeContext::expected_first_token(req)), "first token after {:?}", r);
            self.ctx.step(gen);
            self.cache.finish(gen, req.len() + gen.len()).expect("finish");
            assert!(self.ctx.coherent());
            r
        }

        fn last_line(&self) -> String {
            self.lines.borrow().last().cloned().unwrap_or_default()
        }

        fn non_snapshot_calls(&self) -> Vec<CtxCall> {
            self.ctx.calls().iter().filter(|c| !matches!(c, CtxCall::Snapshot)).cloned().collect()
        }
    }

    fn seq(from: u32, n: u32) -> Vec<u32> {
        (from..from + n).collect()
    }

    fn cat(parts: &[&[u32]]) -> Vec<u32> {
        parts.iter().flat_map(|p| p.iter().copied()).collect()
    }

    fn ck(pos: usize, logits: bool) -> CkInfo {
        CkInfo { pos, logits }
    }

    #[test]
    fn common_prefix_stops_at_first_difference_or_shorter_end() {
        assert_eq!(common_prefix(&[1, 2, 3], &[1, 2, 3]), 3);
        assert_eq!(common_prefix(&[1, 2, 3], &[1, 2]), 2);
        assert_eq!(common_prefix(&[1, 2, 3], &[1, 9, 3]), 1);
        assert_eq!(common_prefix(&[], &[1]), 0);
        assert_eq!(common_prefix(&[7], &[8]), 0);
    }

    #[test]
    fn identical_request_prefills_nothing() {
        let mut r = Rig::new();
        let p = seq(100, 10);
        let g = seq(200, 5);
        r.turn("1", &p, &g);
        r.ctx.clear_calls();
        let rep = r.turn("2", &cat(&[&p, &g]), &[]);
        assert_eq!(rep.prefilled_tokens, 0);
        assert_eq!(rep.prompt_tokens, 15);
        assert_eq!(rep.rollback, None);
        assert!(!rep.full_reprefill);
        assert_eq!(rep.logits, LogitsSource::Live);
        assert_eq!(r.non_snapshot_calls(), vec![], "no reset, restore, truncate or prefill for an identical request");
        assert_eq!(r.cache.stats().rollbacks, 0);
        assert_eq!(r.cache.stats().full_reprefills, 0);
    }

    #[test]
    fn appended_turn_prefills_only_the_suffix() {
        let mut r = Rig::new();
        let p = seq(100, 10);
        let g = seq(200, 5);
        let u = seq(300, 4);
        r.turn("1", &p, &g);
        r.ctx.clear_calls();
        let rep = r.turn("2", &cat(&[&p, &g, &u]), &[]);
        assert_eq!(rep.prefilled_tokens, 4);
        assert_eq!(rep.prompt_tokens, 19);
        assert_eq!(rep.rollback, None);
        assert!(!rep.full_reprefill);
        assert_eq!(r.non_snapshot_calls(), vec![CtxCall::Prefill { from: 15, len: 4 }], "one prefill from the end of the committed list");
    }

    #[test]
    fn divergence_inside_the_generation_restores_the_prompt_checkpoint() {
        let mut r = Rig::new();
        let p = seq(100, 10);
        let g = seq(200, 5);
        r.turn("1", &p, &g);
        // The client sends the generation back differently from the third token on, plus a new user turn.
        let g2 = cat(&[&g[..2], &[999, 998, 997]]);
        let req = cat(&[&p, &g2, &seq(300, 4)]);
        r.ctx.clear_calls();
        let rep = r.turn("2", &req, &[]);
        assert_eq!(rep.rollback, Some(5), "committed 15, checkpoint at 10");
        assert!(!rep.full_reprefill);
        assert_eq!(rep.prefilled_tokens, req.len() - 10);
        assert_eq!(
            r.non_snapshot_calls(),
            vec![CtxCall::Restore { pos: 10 }, CtxCall::Truncate(10), CtxCall::Prefill { from: 10, len: req.len() - 10 }]
        );
        let s = r.cache.stats();
        assert_eq!((s.rollbacks, s.full_reprefills), (1, 0));
    }

    #[test]
    fn divergence_before_every_checkpoint_is_a_full_reprefill_and_counted_as_one() {
        let mut r = Rig::new();
        let p = seq(100, 10);
        let g = seq(200, 5);
        r.turn("1", &p, &g);
        // Diverges at position 6, inside the prompt: before the only checkpoint (10).
        let req = cat(&[&p[..6], &[555, 556, 557], &seq(300, 8)]);
        r.ctx.clear_calls();
        let rep = r.turn("2", &req, &[]);
        assert!(rep.full_reprefill);
        assert_eq!(rep.rollback, None);
        assert_eq!(rep.prefilled_tokens, req.len());
        assert_eq!(r.non_snapshot_calls(), vec![CtxCall::Reset, CtxCall::Prefill { from: 0, len: req.len() }]);
        let s = r.cache.stats();
        assert_eq!((s.rollbacks, s.full_reprefills), (0, 1), "a full re-prefill is not a rollback");
    }

    #[test]
    fn every_request_logs_one_line_with_its_depth_or_none() {
        let mut r = Rig::new();
        let p = seq(100, 10);
        let g = seq(200, 5);
        // cold
        r.turn("a1", &p, &g);
        assert_eq!(r.last_line(), "req=a1 prompt_tokens=10 prefilled_tokens=10 committed=0 lcp=0 rollback=none restore=none full_reprefill=no");
        // append: the committed list (15) is a prefix of the request
        r.turn("a2", &cat(&[&p, &g, &[300, 301]]), &seq(400, 3));
        assert_eq!(r.last_line(), "req=a2 prompt_tokens=17 prefilled_tokens=2 committed=15 lcp=15 rollback=none restore=none full_reprefill=no");
        // rollback: committed is 20 long, prompt checkpoints at 10 and 17, diverge at 18
        let req = cat(&[&p, &g, &[300, 301], &[400], &[777], &seq(500, 2)]);
        r.turn("a3", &req, &[]);
        assert_eq!(r.last_line(), "req=a3 prompt_tokens=21 prefilled_tokens=4 committed=20 lcp=18 rollback=3 restore=none full_reprefill=no");
        // full re-prefill
        r.turn("a4", &seq(900, 6), &seq(950, 2));
        assert_eq!(r.last_line(), "req=a4 prompt_tokens=6 prefilled_tokens=6 committed=21 lcp=0 rollback=none restore=none full_reprefill=yes");
        // exact retry: a restore alone, two generated tokens given up. Not a rollback: restore=exact.
        r.turn("a5", &seq(900, 6), &[]);
        assert_eq!(r.last_line(), "req=a5 prompt_tokens=6 prefilled_tokens=0 committed=8 lcp=6 rollback=none restore=exact full_reprefill=no");
        assert_eq!(r.lines.borrow().len(), 5, "one line per request");
    }

    #[test]
    fn exact_retries_are_counted_apart_from_rollbacks() {
        let mut r = Rig::new();
        let p = seq(100, 10);
        let g = seq(200, 5);
        r.turn("1", &p, &g);
        let rep = r.turn("2", &p, &g);
        assert!(rep.restore_exact);
        assert_eq!((rep.rollback, rep.prefilled_tokens, rep.logits), (None, 0, LogitsSource::Restored));
        let rep = r.turn("3", &p, &g);
        assert!(rep.restore_exact, "and again");
        let s = r.cache.stats();
        assert_eq!((s.rollbacks, s.exact_restores, s.full_reprefills), (0, 2, 0), "two retries, no rollback");
        // a real rollback still counts as one: diverge inside the generation, with a new turn after it
        let req = cat(&[&p, &g[..2], &[999, 998], &seq(300, 4)]);
        let rep = r.turn("4", &req, &[]);
        assert!(!rep.restore_exact);
        assert_eq!(rep.rollback, Some(5));
        assert_eq!((rep.committed, rep.lcp), (15, 12));
        let s = r.cache.stats();
        assert_eq!((s.rollbacks, s.exact_restores), (1, 2));
    }

    #[test]
    fn full_reprefills_and_rollbacks_are_counted_apart() {
        let mut r = Rig::new();
        let main = seq(100, 12);
        let g = seq(200, 4);
        // A main-loop request, then a side request that shares nothing, then the main loop again, twice.
        r.turn("m1", &main, &g);
        r.turn("s1", &seq(700, 9), &seq(800, 2));
        r.turn("m2", &cat(&[&main, &g, &[300]]), &g);
        r.turn("s2", &seq(700, 9), &[]);
        r.turn("m3", &cat(&[&main, &g, &[300], &g, &[301]]), &[]);
        let s = r.cache.stats();
        assert_eq!(s.requests, 5);
        assert_eq!(s.cold_starts, 1);
        assert_eq!(s.full_reprefills, 4, "s1, m2, s2 and m3 each share no prefix with the one before");
        assert_eq!(s.rollbacks, 0);
    }

    #[test]
    fn plan_takes_the_latest_checkpoint_at_or_before_the_divergence() {
        let cks = [ck(20, true), ck(25, true)];
        assert_eq!(plan(30, 30, 40, &cks), Plan::Append { from: 30 });
        assert_eq!(plan(30, 28, 40, &cks), Plan::Rollback { pos: 25 });
        assert_eq!(plan(30, 25, 40, &cks), Plan::Rollback { pos: 25 });
        assert_eq!(plan(30, 24, 40, &cks), Plan::Rollback { pos: 20 });
        assert_eq!(plan(30, 19, 40, &cks), Plan::Full);
        assert_eq!(plan(30, 28, 40, &[ck(25, true)]), Plan::Rollback { pos: 25 });
        assert_eq!(plan(30, 28, 40, &[]), Plan::Full);
        // Empty context, identical request.
        assert_eq!(plan(0, 0, 5, &[]), Plan::Cold);
        assert_eq!(plan(30, 30, 30, &cks), Plan::Same);
    }

    #[test]
    fn a_checkpoint_at_the_end_of_the_request_needs_logits() {
        // An exact retry: committed 15, request 10, checkpoint at 10.
        assert_eq!(plan(15, 10, 10, &[ck(10, true)]), Plan::Rollback { pos: 10 });
        assert_eq!(plan(15, 10, 10, &[ck(10, false)]), Plan::Full, "no logits, nothing to feed");
        // Without logits it falls back to an earlier checkpoint, which is below the last token.
        assert_eq!(plan(15, 10, 10, &[ck(4, false), ck(10, false)]), Plan::Rollback { pos: 4 });
        // End to end with a context whose snapshots carry no logits.
        let mut r = Rig::new();
        r.ctx.snapshots_carry_logits(false);
        let p = seq(100, 10);
        r.turn("1", &p, &seq(200, 5));
        r.ctx.clear_calls();
        let rep = r.turn("2", &p, &[]);
        assert!(rep.full_reprefill);
        assert_eq!(rep.prefilled_tokens, 10);
        assert!(!r.ctx.calls().iter().any(|c| matches!(c, CtxCall::Restore { .. })));
    }

    #[test]
    fn an_exact_retry_is_a_restore_alone_and_samples_from_the_restored_logits() {
        let mut r = Rig::new();
        let p = seq(100, 10);
        r.turn("1", &p, &seq(200, 5));
        r.ctx.clear_calls();
        let rep = r.turn("2", &p, &seq(300, 3));
        assert_eq!(rep.prefilled_tokens, 0);
        assert_eq!((rep.rollback, rep.restore_exact), (None, true), "a restore at the request's end is not a rollback");
        assert_eq!((rep.committed, rep.lcp), (15, 10), "the five generated tokens were given up");
        assert!(!rep.full_reprefill);
        assert_eq!(rep.logits, LogitsSource::Restored);
        assert_eq!(r.non_snapshot_calls(), vec![CtxCall::Restore { pos: 10 }, CtxCall::Truncate(10)], "no prefill, no reset");
        // The checkpoint just used stays as the current one: a second retry is served the same way.
        r.ctx.clear_calls();
        let rep = r.turn("3", &p, &[]);
        assert_eq!((rep.prefilled_tokens, rep.logits), (0, LogitsSource::Restored));
        assert_eq!(r.non_snapshot_calls(), vec![CtxCall::Restore { pos: 10 }, CtxCall::Truncate(10)]);
        let s = r.cache.stats();
        assert_eq!((s.rollbacks, s.exact_restores, s.full_reprefills), (0, 2, 0));
    }

    #[test]
    fn a_context_restored_without_logits_cannot_produce_a_first_token() {
        let mut src = FakeContext::new();
        src.snapshots_carry_logits(false);
        src.prefill(&seq(1, 6), 0).unwrap();
        let snap = src.snapshot().unwrap();
        assert!(!snap.has_logits());
        let mut ctx = FakeContext::new();
        ctx.snapshots_carry_logits(false);
        ctx.prefill(&seq(1, 10), 0).unwrap();
        ctx.restore(&snap).unwrap();
        ctx.truncate(6);
        assert!(ctx.coherent(), "the recurrent state is right");
        assert!(ctx.first_token().is_err(), "but the logits are those of position 10");
        // With logits in the snapshot the same sequence works.
        let mut src = FakeContext::new();
        src.prefill(&seq(1, 6), 0).unwrap();
        let snap = src.snapshot().unwrap();
        assert!(snap.has_logits());
        let mut ctx = FakeContext::new();
        ctx.prefill(&seq(1, 10), 0).unwrap();
        ctx.restore(&snap).unwrap();
        ctx.truncate(6);
        assert_eq!(ctx.first_token(), Ok(FakeContext::expected_first_token(&seq(1, 6))));
    }

    #[test]
    fn checkpoints_are_the_current_prompt_and_the_one_before_and_move_as_documented() {
        let mut r = Rig::new();
        // Prompts 10, 17, 24 (appends), generations of 3 tokens each.
        let p1 = seq(100, 10);
        let t1_end = cat(&[&p1, &[1, 2, 3]]);
        let p2 = cat(&[&t1_end, &[50, 51, 52, 53]]);
        let t2_end = cat(&[&p2, &[4, 5, 6]]);
        let p3 = cat(&[&t2_end, &[60, 61, 62, 63]]);
        r.turn("1", &p1, &[1, 2, 3]);
        assert_eq!(r.cache.checkpoints(), vec![10], "cold: only the current prompt");
        r.turn("2", &p2, &[4, 5, 6]);
        assert_eq!(r.cache.checkpoints(), vec![10, 17], "append: the old current becomes the previous");
        r.turn("3", &p3, &[7, 8, 9]);
        assert_eq!(r.cache.checkpoints(), vec![17, 24], "append: the oldest is dropped");
        // Diverges inside the last generation: restore 24, which becomes the previous; 17 is dropped.
        let p4 = cat(&[&p3, &[7, 8], &[999], &[70]]);
        r.turn("4", &p4, &[10]);
        assert_eq!(r.cache.checkpoints(), vec![24, 28]);
        // Diverges inside the last user message (after 24, so the previous 24 serves): 28 is dropped.
        let p5 = cat(&[&p3, &[7, 8, 999], &[71]]);
        let rep = r.turn("5", &p5, &[]);
        assert_eq!(rep.rollback, Some(29 - 24), "committed 29, restored 24");
        assert_eq!(r.cache.checkpoints(), vec![24, 28]);
        // Diverges before 24, inside the user message of the previous prompt (after 17 is gone): full re-prefill.
        r.turn("6", &cat(&[&t2_end, &[60, 777]]), &[]);
        assert_eq!(r.cache.checkpoints(), vec![22], "full re-prefill: one checkpoint, the new prompt");
    }

    #[test]
    fn a_checkpoint_never_describes_tokens_the_context_no_longer_has() {
        let mut r = Rig::new();
        let p1 = seq(100, 10);
        let p2 = cat(&[&p1, &seq(200, 3), &seq(300, 4)]);
        r.turn("1", &p1, &seq(200, 3));
        r.turn("2", &p2, &seq(400, 3));
        assert_eq!(r.cache.checkpoints(), vec![10, 17]);
        // Diverges at 12, inside the first generation: the checkpoint at 17 describes tokens 12..17 that are gone.
        let p3 = cat(&[&p1, &seq(200, 2), &[999], &seq(500, 4)]);
        assert_eq!(p3.len(), 17, "the new prompt ends exactly where the stale checkpoint stood");
        r.turn("3", &p3, &seq(600, 2));
        assert_eq!(r.cache.checkpoints(), vec![10, 17]);
        // The checkpoint at 17 must be the new one. A retry restores it: the stale one would put back the recurrent
        // state of the old tokens, and `turn` checks the context and its first token against the request.
        let rep = r.turn("4", &p3, &[]);
        assert_eq!((rep.prefilled_tokens, rep.logits), (0, LogitsSource::Restored));
    }

    #[test]
    fn never_rewinds_past_a_point_without_restoring_a_checkpoint_at_or_before_it() {
        let mut r = Rig::new();
        let p = seq(100, 12);
        let g = seq(200, 6);
        // cold, append, rollback inside the generation, rollback again, full re-prefill, rollback to the first prompt.
        let t2 = cat(&[&p, &g, &[1, 2]]);
        let t3 = cat(&[&t2, &[300], &[9]]);
        let t4 = cat(&[&t3, &[400], &[8]]);
        r.turn("1", &p, &g);
        r.turn("2", &t2, &seq(300, 3));
        r.turn("3", &t3, &seq(400, 2));
        r.turn("4", &t4, &[]);
        r.turn("5", &seq(600, 7), &seq(610, 2));
        r.turn("6", &seq(600, 9), &[]);
        assert_eq!(r.cache.stats().rollbacks, 3);
        assert_eq!(r.cache.stats().full_reprefills, 1);
        // `turn` already fails on an incoherent context; here is the call-level statement of the same rule.
        let calls = r.ctx.calls().to_vec();
        let mut truncates = 0;
        for (i, c) in calls.iter().enumerate() {
            if let CtxCall::Truncate(n) = c {
                truncates += 1;
                assert!(i > 0, "truncate first in the log");
                assert_eq!(calls[i - 1], CtxCall::Restore { pos: *n }, "truncate({n}) must follow a restore of the checkpoint taken at {n}");
            }
        }
        assert!(truncates >= 3, "the sequence exercised {truncates} truncates");
    }

    #[test]
    fn the_fake_refuses_a_rewind_that_skips_the_restore() {
        // The check above is only worth something if the fake notices the bug it is there for.
        let mut ctx = FakeContext::new();
        ctx.prefill(&seq(1, 10), 0).unwrap();
        ctx.truncate(6);
        let e = ctx.prefill(&seq(50, 3), 6).unwrap_err();
        assert!(e.0.contains("rewound without a restore"), "{e}");
        let snap = {
            let mut c2 = FakeContext::new();
            c2.prefill(&seq(1, 6), 0).unwrap();
            c2.snapshot().unwrap()
        };
        ctx.restore(&snap).unwrap();
        ctx.prefill(&seq(50, 3), 6).unwrap();
    }

    #[test]
    fn at_most_two_snapshots_are_alive_at_once_including_during_promotion() {
        let mut r = Rig::new();
        let p = seq(100, 10);
        let g = seq(200, 5);
        r.turn("1", &p, &g);
        r.turn("2", &cat(&[&p, &g, &[1]]), &seq(300, 2));
        r.turn("3", &cat(&[&p, &g, &[1], &[300], &[5]]), &[]);
        r.turn("4", &seq(900, 4), &seq(950, 3));
        r.turn("5", &seq(900, 4), &[]);
        r.turn("6", &cat(&[&seq(900, 4), &seq(950, 3), &[1]]), &[]);
        assert!(r.ctx.peak_snapshots() <= 2, "peak {}", r.ctx.peak_snapshots());
        assert!(r.ctx.live_snapshots() <= 2);
        assert_eq!(r.ctx.peak_snapshots(), 2, "the run did hold two");
    }

    #[test]
    fn a_refused_restore_costs_the_checkpoint_and_falls_back_to_a_full_reprefill() {
        let mut r = Rig::new();
        let p = seq(100, 10);
        let g = seq(200, 5);
        r.turn("1", &p, &g);
        r.ctx.refuse_restore(true);
        let req = cat(&[&p, &g[..2], &[999], &[7, 7]]);
        let rep = r.turn("2", &req, &[]);
        assert!(rep.full_reprefill);
        assert_eq!(rep.rollback, None);
        assert_eq!(r.ctx.kv(), &req[..]);
        assert_eq!(r.cache.stats().rollbacks, 0);
    }

    #[test]
    fn a_failed_prefill_empties_the_cache_and_the_next_request_is_cold() {
        let mut r = Rig::new();
        let p = seq(100, 10);
        r.turn("1", &p, &seq(200, 5));
        r.ctx.fail_prefill(true);
        assert!(r.cache.prepare(&mut r.ctx, "2", &cat(&[&p, &[1]])).is_err());
        assert!(r.cache.committed().is_empty());
        assert_eq!(r.cache.checkpoints(), Vec::<usize>::new());
        r.ctx.fail_prefill(false);
        let req = cat(&[&p, &seq(200, 5), &[1]]);
        let rep = r.turn("3", &req, &[]);
        assert_eq!(rep.prefilled_tokens, req.len());
        assert!(!rep.full_reprefill, "nothing was held, so nothing was re-prefilled");
        assert_eq!(r.cache.stats().cold_starts, 2);
    }

    #[test]
    fn a_pending_token_is_not_committed_and_joins_the_next_suffix() {
        let mut r = Rig::new();
        let p = seq(100, 10);
        let g = seq(200, 5);
        // The engine sampled 5 tokens but fed only 4 into the context (the last is pending).
        let rep = r.cache.prepare(&mut r.ctx, "1", &p).unwrap();
        assert_eq!(rep.prefilled_tokens, 10);
        r.ctx.step(&g[..4]);
        r.cache.finish(&g, 14).unwrap();
        assert_eq!(r.cache.committed().len(), 14);
        assert_eq!(r.cache.checkpoints(), vec![10]);
        r.ctx.clear_calls();
        let rep = r.turn("2", &cat(&[&p, &g, &[300]]), &[]);
        assert_eq!(rep.prefilled_tokens, 2, "the pending token and the new one");
        assert_eq!(rep.rollback, None);
    }

    #[test]
    fn a_request_that_was_never_finished_is_not_trusted() {
        let mut r = Rig::new();
        let p = seq(100, 10);
        r.cache.prepare(&mut r.ctx, "1", &p).unwrap();
        // The engine ran some steps and nobody called finish or invalidate.
        r.ctx.step(&seq(200, 3));
        let req = cat(&[&p, &[1]]);
        let rep = r.turn("2", &req, &[]);
        assert_eq!(rep.prefilled_tokens, req.len());
        assert_eq!(rep.rollback, None);
    }

    #[test]
    fn finish_rejects_a_position_outside_what_was_generated() {
        let mut r = Rig::new();
        let p = seq(100, 10);
        r.cache.prepare(&mut r.ctx, "1", &p).unwrap();
        assert!(r.cache.finish(&[1, 2], 13).is_err());
        assert!(r.cache.committed().is_empty(), "a bad finish invalidates");
        r.cache.prepare(&mut r.ctx, "2", &p).unwrap();
        assert!(r.cache.finish(&[1, 2], 9).is_err());
    }

    #[test]
    fn an_empty_request_is_an_error_and_touches_nothing() {
        let mut r = Rig::new();
        r.turn("1", &seq(100, 10), &[]);
        r.ctx.clear_calls();
        assert!(r.cache.prepare(&mut r.ctx, "2", &[]).is_err());
        assert_eq!(r.ctx.calls(), &[]);
    }

    #[test]
    fn the_end_of_a_generation_is_not_checkpointed() {
        let mut r = Rig::new();
        let p = seq(100, 10);
        r.turn("1", &p, &seq(200, 5));
        assert_eq!(r.cache.checkpoints(), vec![10]);
        assert_eq!(r.ctx.calls().iter().filter(|c| matches!(c, CtxCall::Snapshot)).count(), 1, "one snapshot for the whole request");
    }

    // ---- why this design (Sam's decision of 2026-11-29): old design against new, on the same requests ----
    //
    // The old design kept the end of the last prompt and the end of the last generation, with snapshots that carried
    // no logits. `plan` with exactly those checkpoints is that design, so the old numbers are computed here, and were
    // also taken from the old code (commit 228b094) run on the same requests.

    /// (prefilled tokens, full re-prefill) of one request under the old design.
    fn old_design(committed: &[u32], last_prompt_len: usize, req: &[u32]) -> (usize, bool) {
        let cks = [ck(last_prompt_len, false), ck(committed.len(), false)];
        match plan(committed.len(), common_prefix(committed, req), req.len(), &cks) {
            Plan::Cold | Plan::Full => (req.len(), matches!(plan(committed.len(), common_prefix(committed, req), req.len(), &cks), Plan::Full)),
            Plan::Same => (0, false),
            Plan::Append { from } => (req.len() - from, false),
            Plan::Rollback { pos } => (req.len() - pos, false),
        }
    }

    /// Run `reqs` through the new design; return (prefilled, full re-prefill) of the last request, and the committed
    /// list and last prompt length the old design would hold before it.
    fn compare(reqs: &[(&[u32], &[u32])], last: &[u32]) -> ((usize, bool), (usize, bool)) {
        let mut r = Rig::new();
        for (i, (req, gen)) in reqs.iter().enumerate() {
            r.turn(&i.to_string(), req, gen);
        }
        let (lp, lg) = reqs.last().unwrap();
        let committed = cat(&[lp, lg]);
        let old = old_design(&committed, lp.len(), last);
        let rep = r.turn("last", last, &[]);
        ((rep.prefilled_tokens, rep.full_reprefill), old)
    }

    #[test]
    fn comparison_old_design_against_new() {
        let p1 = seq(1000, 1000);
        let g1 = seq(5000, 200);
        let u2 = seq(7000, 50);
        let g2 = seq(5300, 200);
        let u3 = seq(7100, 50);
        let m2 = cat(&[&p1, &g1, &u2]);
        let side = seq(9000, 300);
        let side_gen = seq(9500, 50);

        // 1. qwen-code: main conversation, an unrelated side request, back to main. Both designs re-prefill in full
        // at the side request (300) and again on return (1250): the side request leaves nothing of main to reuse.
        let ((n, full), (o, ofull)) = compare(&[(&p1, &g1)], &side);
        assert_eq!(((n, full), (o, ofull)), ((300, true), (300, true)));
        let ((n, full), (o, ofull)) = compare(&[(&p1, &g1), (&side, &side_gen)], &m2);
        assert_eq!(((n, full), (o, ofull)), ((1250, true), (1250, true)));

        // 2. Exact retry of the last request: old design re-prefills it all, new one restores and prefills nothing.
        let ((n, full), (o, ofull)) = compare(&[(&p1, &g1)], &p1);
        assert_eq!(((n, full), (o, ofull)), ((0, false), (1000, true)));

        // 3. Divergence inside the last generation (thinking dropped from the client's copy of it): same in both,
        // the checkpoint at the end of the last prompt (1250) serves it.
        let m3 = cat(&[&m2, &g2[..10], &[999, 998], &u3]);
        let ((n, full), (o, ofull)) = compare(&[(&p1, &g1), (&m2, &g2)], &m3);
        assert_eq!(((n, full), (o, ofull)), ((62, false), (62, false)));

        // 4. Divergence inside the last user message, after the previous prompt ended (1000) and before the last
        // one did (1250): the old design has nothing at or before it, the new one has the previous prompt.
        let m4 = cat(&[&p1, &g1, &u2[..20], &[888], &u3]);
        let ((n, full), (o, ofull)) = compare(&[(&p1, &g1), (&m2, &g2)], &m4);
        assert_eq!(((n, full), (o, ofull)), ((271, false), (1271, true)));

        // 5. Divergence before the previous prompt ended: both re-prefill in full.
        let m5 = cat(&[&p1[..500], &[777], &u3]);
        let ((n, full), (o, ofull)) = compare(&[(&p1, &g1), (&m2, &g2)], &m5);
        assert_eq!(((n, full), (o, ofull)), ((551, true), (551, true)));
    }
}

/// `FakeEngine` (scripted output, the guard, cancellation) composed with `FakeContext` and `PrefixCache` (the
/// context the real engine wrapper of gj36.2.14 will drive): the engine-side guard counts the suffix the cache
/// prefills, and a refusal touches nothing. The adapter is test-only; the real composition is gj36.2.14.
#[cfg(test)]
mod composed {
    use super::*;
    use crate::openai::engine_api::{CtxCall, EngineApi, FakeContext, FakeEngine, FakeScript, FakeSnapshot, GenSummary, JobSink};
    use crate::openai::guard::Prompt;
    use crate::openai::parse::Delta;
    use crate::openai::request::{parse_chat_request, ChatRequest};
    use std::time::Duration;

    const MAX_CTX: usize = 100;

    /// What the real wrapper does per job: guard-checked prefix preparation, then generation, then `finish`.
    struct Composed {
        ctx: FakeContext,
        cache: PrefixCache<FakeSnapshot>,
        engine: FakeEngine,
        max_ctx: usize,
        jobs: usize,
        /// `(n_past, new_tokens)` each guard call saw, in order.
        guard_calls: Vec<(usize, usize)>,
        /// The budget `Prompt::fit` returned for each job that passed.
        budgets: Vec<usize>,
        next_gen: u32,
    }

    impl Composed {
        fn new(max_ctx: usize) -> Self {
            Composed {
                ctx: FakeContext::new(),
                cache: PrefixCache::new(|_| {}),
                engine: FakeEngine::new(Duration::ZERO),
                max_ctx,
                jobs: 0,
                guard_calls: Vec::new(),
                budgets: Vec::new(),
                next_gen: 1_000_000,
            }
        }

        /// The calls the context received that move tokens or state, snapshots left out.
        fn calls(&self) -> Vec<CtxCall> {
            self.ctx.calls().iter().filter(|c| **c != CtxCall::Snapshot).cloned().collect()
        }
    }

    impl EngineApi for Composed {
        fn generate(&mut self, req: &ChatRequest, prompt: &Prompt, sink: &mut dyn JobSink) -> Result<GenSummary, ApiError> {
            self.jobs += 1;
            let id = self.jobs.to_string();
            let (calls, budgets, max_ctx) = (&mut self.guard_calls, &mut self.budgets, self.max_ctx);
            let mut budget = 0;
            let prepared = self.cache.prepare_guarded(&mut self.ctx, &id, &prompt.ids, &mut |n_past, new| {
                calls.push((n_past, new));
                budget = prompt.fit(n_past, new, max_ctx)?;
                Ok(())
            });
            match prepared {
                Ok(_) => budgets.push(budget),
                Err(PrepareError::Guard(e)) => return Err(e),
                Err(PrepareError::Ctx(e)) => return Err(ApiError { status: 500, error_type: "server_error", code: None, message: e.to_string() }),
            }
            // Generation: the scripted deltas, one token id per delta, fed to the context as decode steps do.
            let summary = match self.engine.generate(req, prompt, sink) {
                Ok(s) => s,
                Err(e) => {
                    self.cache.invalidate();
                    return Err(e);
                }
            };
            let gen: Vec<u32> = (0..summary.completion_tokens as u32).map(|i| self.next_gen + i).collect();
            self.next_gen += gen.len() as u32;
            self.ctx.step(&gen);
            self.cache.finish(&gen, prompt.ids.len() + gen.len()).expect("finish");
            Ok(summary)
        }
    }

    struct Sink;
    impl JobSink for Sink {
        fn cancelled(&self) -> bool {
            false
        }
        fn delta(&mut self, _: Delta) {}
    }

    fn chat() -> ChatRequest {
        parse_chat_request(br#"{"model":"m","messages":[{"role":"user","content":"x"}]}"#).unwrap()
    }

    /// A job for `ids`: an explicit budget, or none (the server default `default`, lowered by `Prompt::for_request`).
    fn prompt(ids: &[u32], max_tokens: Option<u64>, default: usize) -> Prompt {
        let body = match max_tokens {
            Some(m) => format!(r#"{{"model":"m","max_tokens":{m},"messages":[{{"role":"user","content":"x"}}]}}"#),
            None => r#"{"model":"m","messages":[{"role":"user","content":"x"}]}"#.to_string(),
        };
        // the budget the connection thread computed; the roomy context 1_000_000 never refuses here
        Prompt::for_request(&parse_chat_request(body.as_bytes()).unwrap(), ids.to_vec(), default, 1_000_000).unwrap()
    }

    fn seq(from: u32, n: u32) -> Vec<u32> {
        (from..from + n).collect()
    }

    fn cat(parts: &[&[u32]]) -> Vec<u32> {
        parts.concat()
    }

    fn run(c: &mut Composed, ids: &[u32], max_tokens: Option<u64>, gen_tokens: usize) -> Result<GenSummary, ApiError> {
        c.engine.push_script(FakeScript::tokens(gen_tokens, Duration::ZERO).with_finish(crate::openai::parse::FinishReason::Stop));
        c.generate(&chat(), &prompt(ids, max_tokens, 16384), &mut Sink)
    }

    /// Turn 1 (cold, prompt of 40, 10 generated, so 50 committed), turn 2 (an append: the 50 plus 10 new, 10
    /// generated, so 70 committed, checkpoints at 40 and 60).
    fn two_turns(c: &mut Composed) -> (Vec<u32>, Vec<u32>) {
        let p1 = seq(0, 40);
        run(c, &p1, Some(10), 10).unwrap();
        let g1: Vec<u32> = c.ctx.kv()[40..].to_vec();
        let p2 = cat(&[&p1, &g1, &seq(500, 10)]);
        run(c, &p2, Some(10), 10).unwrap();
        assert_eq!(c.cache.committed().len(), 70);
        assert_eq!(c.cache.checkpoints(), vec![40, 60]);
        (p1, p2)
    }

    #[test]
    fn an_appended_turn_near_the_limit_is_accepted_because_only_the_suffix_is_new() {
        let mut c = Composed::new(MAX_CTX);
        two_turns(&mut c);
        c.ctx.clear_calls();
        c.guard_calls.clear();
        // The committed 70 plus a prompt that repeats them and adds 10: 80 tokens, a budget of 20 fills the context
        // exactly. Counting the prompt on top of the committed tokens (70 + 80 + 20) would refuse it.
        let committed = c.cache.committed().to_vec();
        let p3 = cat(&[&committed, &seq(700, 10)]);
        let out = run(&mut c, &p3, Some(20), 3).expect("accepted");
        assert_eq!(out.completion_tokens, 3);
        assert_eq!(c.guard_calls, vec![(70, 10)], "n_past after the plan and the suffix, not the whole prompt");
        assert_eq!(c.calls(), vec![CtxCall::Prefill { from: 70, len: 10 }]);
        assert_eq!(c.budgets.last(), Some(&20));
        // one token more in the budget is over the real limit, and it is refused with nothing touched
        let committed = c.cache.committed().to_vec();
        let p4 = cat(&[&committed, &seq(800, 10)]);
        assert_eq!(p4.len(), 93);
        c.ctx.clear_calls();
        let e = run(&mut c, &p4, Some(8), 1).unwrap_err();
        assert_eq!(e.code, Some("context_length_exceeded"));
        assert_eq!(c.guard_calls.last(), Some(&(83, 10)));
        assert!(c.calls().is_empty(), "a refusal makes no engine call: {:?}", c.calls());
        run(&mut c, &p4, Some(7), 1).expect("93 + 7 fills the context exactly");
    }

    #[test]
    fn an_exact_retry_has_an_empty_suffix_and_never_calls_prefill() {
        let mut c = Composed::new(MAX_CTX);
        let (_, p2) = two_turns(&mut c);
        // p2 was the last prompt; its end (60) holds a checkpoint with logits. The retry restores it and prefills nothing.
        c.ctx.clear_calls();
        c.guard_calls.clear();
        let out = run(&mut c, &p2, Some(40), 2).expect("the retry fits: 60 + 0 + 40 = 100");
        assert_eq!(out.completion_tokens, 2);
        assert_eq!(c.guard_calls, vec![(60, 0)], "the check runs even with nothing to feed");
        let calls = c.calls();
        assert_eq!(calls, vec![CtxCall::Restore { pos: 60 }, CtxCall::Truncate(60)]);
        assert!(!calls.iter().any(|c| matches!(c, CtxCall::Prefill { .. })), "Session::prefill asserts on an empty input");
        assert_eq!((c.cache.stats().rollbacks, c.cache.stats().exact_restores), (0, 1));
        // A request equal to the committed list is `Same`: also an empty suffix, also no prefill.
        c.ctx.clear_calls();
        c.guard_calls.clear();
        let committed = c.cache.committed().to_vec();
        run(&mut c, &committed, Some(10), 1).expect("same");
        assert_eq!(c.guard_calls, vec![(committed.len(), 0)]);
        assert!(c.calls().is_empty(), "{:?}", c.calls());
        // and the retry that would overflow is refused before the restore
        let p2 = c.cache.committed()[..60].to_vec();
        c.ctx.clear_calls();
        let e = run(&mut c, &p2, Some(41), 1).unwrap_err();
        assert_eq!(e.code, Some("context_length_exceeded"));
        assert!(c.calls().is_empty(), "{:?}", c.calls());
    }

    #[test]
    fn an_overflow_after_a_rollback_is_caught_with_the_checkpoint_position_and_touches_nothing() {
        let mut c = Composed::new(MAX_CTX);
        two_turns(&mut c);
        let before = (c.cache.committed().to_vec(), c.cache.checkpoints(), c.ctx.kv().to_vec());
        c.ctx.clear_calls();
        c.guard_calls.clear();
        // Diverges at 65, inside the last generation: rolls back to the checkpoint at 60 (depth 10) and feeds 20.
        let committed = c.cache.committed().to_vec();
        let p3 = cat(&[&committed[..65], &seq(900, 15)]);
        assert_eq!(p3.len(), 80);
        let e = run(&mut c, &p3, Some(21), 1).unwrap_err();
        assert_eq!((e.status, e.code), (400, Some("context_length_exceeded")));
        assert_eq!(c.guard_calls, vec![(60, 20)], "the position after the rollback and the suffix from there");
        assert!(c.calls().is_empty(), "no restore, truncate or prefill: {:?}", c.calls());
        assert_eq!((c.cache.committed().to_vec(), c.cache.checkpoints(), c.ctx.kv().to_vec()), before, "state is as it was");
        assert_eq!(c.cache.stats().rollbacks, 0);
        // the same request with a budget that fits goes through the rollback
        c.guard_calls.clear();
        run(&mut c, &p3, Some(20), 2).expect("fits");
        assert_eq!(c.guard_calls, vec![(60, 20)]);
        assert_eq!(c.calls(), vec![CtxCall::Restore { pos: 60 }, CtxCall::Truncate(60), CtxCall::Prefill { from: 60, len: 20 }]);
        assert_eq!(c.cache.stats().rollbacks, 1);
        assert!(c.ctx.coherent());
    }

    #[test]
    fn a_cold_start_and_a_full_reprefill_count_the_whole_prompt_as_new() {
        let mut c = Composed::new(MAX_CTX);
        run(&mut c, &seq(0, 30), Some(10), 4).unwrap();
        assert_eq!(c.guard_calls, vec![(0, 30)], "cold: position 0, everything new");
        let e = run(&mut c, &seq(300, 95), Some(6), 1).unwrap_err();
        assert_eq!(e.code, Some("context_length_exceeded"));
        assert_eq!(c.guard_calls.last(), Some(&(0, 95)), "diverges at 0: a full re-prefill, so 0 and 95");
        run(&mut c, &seq(300, 95), Some(5), 1).expect("fits exactly");
        assert_eq!(c.cache.stats().full_reprefills, 1);
    }

    #[test]
    fn without_a_named_budget_the_engine_lowers_the_default_to_the_room_after_the_suffix() {
        let mut c = Composed::new(MAX_CTX);
        let (_, _) = two_turns(&mut c);
        c.guard_calls.clear();
        // An append to 85 tokens with no max_tokens: the default is 16384, the room is 15, and that is the budget.
        let committed = c.cache.committed().to_vec();
        let p3 = cat(&[&committed, &seq(700, 15)]);
        assert_eq!(p3.len(), 85);
        run(&mut c, &p3, None, 2).expect("served, not refused");
        assert_eq!(c.guard_calls, vec![(70, 15)]);
        assert_eq!(c.budgets.last(), Some(&15));
        // A prompt that leaves no room at all is still a refusal, with nothing touched.
        let committed = c.cache.committed().to_vec();
        let p4 = cat(&[&committed, &seq(800, 100 - committed.len() as u32)]);
        assert_eq!(p4.len(), 100);
        c.ctx.clear_calls();
        let e = run(&mut c, &p4, None, 1).unwrap_err();
        assert_eq!(e.code, Some("context_length_exceeded"));
        assert!(c.calls().is_empty(), "{:?}", c.calls());
    }
}
