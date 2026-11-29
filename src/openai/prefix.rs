//! Prefix reuse (RDR-017 Decision 1, bead gj36.2.13): keep the token list the context holds, find how much of the
//! next request it already has, and feed the engine only the rest.
//!
//! The context has two kinds of state. Full-attention K/V is indexed by position, so rewinding it is a change of
//! `n_past`. The conv state and the sliding-window ring are recurrent: after position `p` they hold a function of
//! everything before it, and no truncate rewinds them. So a context can go back to position `p` only by restoring a
//! snapshot taken at exactly `p`. This module therefore keeps two:
//! - `ck_prompt`, at the end of the last request's prompt;
//! - `ck_gen`, at the end of that request's generation (the end of the committed list).
//!
//! Per request (`PrefixCache::prepare`), with `lcp` the longest common prefix of the request and the committed list:
//! - the request equals the committed list: nothing to prefill (`Same`);
//! - the committed list is a prefix of the request (`lcp == committed.len()`): prefill the suffix (`Append`);
//! - otherwise the request diverges inside the committed list. Restore the latest checkpoint at or before
//!   `min(lcp, request.len() - 1)`, truncate to its position and prefill from there (`Rollback`, logged with its
//!   depth, `committed.len() - pos`). The `- 1` is there because the logits are not part of a snapshot: a restore
//!   needs at least one token to feed afterwards, so a checkpoint at the very end of the request cannot serve it;
//! - with no such checkpoint, reset and prefill everything (`Full`, counted apart from rollbacks, residual z7dk).
//!   The first request into an empty context is `Cold`: nothing was lost, so it is neither.
//!
//! `ck_gen` sits at the end of the committed list, so a request that diverges before that end cannot use it, and
//! one that does not diverge needs no checkpoint. It is kept because the design asks for it and the choice rule
//! is general; `plan` is tested with positions the single-context flow cannot produce.
//!
//! Memory: a checkpoint is `Engine::snapshot()`, the conv state plus the sliding-window ring, about 164 MiB at a
//! full window (smaller below 1024 tokens, when the ring is not yet at its full size). At most two live at once,
//! so about 328 MiB on top of the model and the K/V. A new checkpoint is taken only after the ones it replaces are
//! dropped, so there is no third.
//!
//! The pure decisions (`common_prefix`, `plan`) need no engine. `PrefixCache` drives an `EngineContext`.

use super::engine_api::{CtxError, EngineContext};

/// Length of the longest common prefix of `a` and `b`.
pub fn common_prefix(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// Which checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CkKind {
    Prompt,
    Gen,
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
    /// Restore the checkpoint at `pos`, truncate to it, prefill from there.
    Rollback { ck: CkKind, pos: usize },
    /// Nothing usable: reset and prefill everything.
    Full,
}

/// The decision, from lengths alone. `lcp` is `common_prefix(committed, request)`; the checkpoint arguments are the
/// positions of the checkpoints held, if any.
pub fn plan(committed_len: usize, lcp: usize, req_len: usize, ck_prompt: Option<usize>, ck_gen: Option<usize>) -> Plan {
    if committed_len == 0 {
        return Plan::Cold;
    }
    if lcp == committed_len {
        // The context is at the end of what the request starts with: no rewind, so no checkpoint is needed.
        return if req_len == committed_len { Plan::Same } else { Plan::Append { from: committed_len } };
    }
    // The request leaves the committed list before its end, so the recurrent state has to go back. A checkpoint at
    // `limit` or earlier is the only way; `limit` stops one short of the request's end so that a token is left to feed.
    let limit = lcp.min(req_len.saturating_sub(1));
    let usable = |p: Option<usize>| p.filter(|&p| p <= limit);
    match (usable(ck_prompt), usable(ck_gen)) {
        (Some(p), Some(g)) if p > g => Plan::Rollback { ck: CkKind::Prompt, pos: p },
        (_, Some(g)) => Plan::Rollback { ck: CkKind::Gen, pos: g },
        (Some(p), None) => Plan::Rollback { ck: CkKind::Prompt, pos: p },
        (None, None) => Plan::Full,
    }
}

/// What `prepare` did, for the log line and for the caller's own reporting.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefixReport {
    pub prompt_tokens: usize,
    pub prefilled_tokens: usize,
    /// Tokens of context given up, `committed.len() - pos`. `None` when no checkpoint was restored.
    pub rollback: Option<usize>,
    pub full_reprefill: bool,
}

impl PrefixReport {
    /// `prompt_tokens=N prefilled_tokens=M rollback=<depth|none> full_reprefill=<yes|no>`: the keys and order the
    /// request log line of gj36.2.14 carries, which P3 parses.
    pub fn fields(&self) -> String {
        let rollback = self.rollback.map_or("none".to_string(), |d| d.to_string());
        let full = if self.full_reprefill { "yes" } else { "no" };
        format!("prompt_tokens={} prefilled_tokens={} rollback={rollback} full_reprefill={full}", self.prompt_tokens, self.prefilled_tokens)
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
    pub rollbacks: usize,
    pub full_reprefills: usize,
}

struct Checkpoint<S> {
    pos: usize,
    snap: S,
}

pub struct PrefixCache<S> {
    committed: Vec<u32>,
    ck_prompt: Option<Checkpoint<S>>,
    ck_gen: Option<Checkpoint<S>>,
    /// `Some(prompt length)` between `prepare` and `finish`.
    prompt_len: Option<usize>,
    stats: PrefixStats,
    log: Box<dyn FnMut(&str)>,
}

impl<S> PrefixCache<S> {
    /// `log` gets one line per request, without a prefix: `req=7 prompt_tokens=...`.
    pub fn new(log: impl FnMut(&str) + 'static) -> Self {
        PrefixCache { committed: Vec::new(), ck_prompt: None, ck_gen: None, prompt_len: None, stats: PrefixStats::default(), log: Box::new(log) }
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

    /// Positions of the checkpoints held: (prompt, generation).
    pub fn checkpoints(&self) -> (Option<usize>, Option<usize>) {
        (self.ck_prompt.as_ref().map(|c| c.pos), self.ck_gen.as_ref().map(|c| c.pos))
    }

    /// Forget everything. The engine state is unknown (an error, a cancelled prefill): the next request is cold.
    pub fn invalidate(&mut self) {
        self.committed.clear();
        self.ck_prompt = None;
        self.ck_gen = None;
        self.prompt_len = None;
    }

    /// Bring the context to `req` minus whatever it already holds. On `Ok` the context holds exactly `req` and the
    /// logits are those of its last token. The caller generates, then calls `finish` (or `invalidate` when the
    /// engine failed). On `Err` the cache has already invalidated itself.
    pub fn prepare<C: EngineContext<Snapshot = S>>(&mut self, ctx: &mut C, req_id: &str, req: &[u32]) -> Result<PrefixReport, CtxError> {
        if req.is_empty() {
            return Err(CtxError::new("empty prompt"));
        }
        if self.prompt_len.is_some() {
            // The last request was never finished: the engine may be anywhere past its prompt.
            self.invalidate();
        }
        let before = self.committed.len();
        let lcp = common_prefix(&self.committed, req);
        match self.apply(ctx, req, lcp) {
            Ok((start, plan)) => {
                let report = PrefixReport {
                    prompt_tokens: req.len(),
                    prefilled_tokens: req.len() - start,
                    rollback: match plan {
                        Plan::Rollback { pos, .. } => Some(before - pos),
                        _ => None,
                    },
                    full_reprefill: plan == Plan::Full,
                };
                self.stats.requests += 1;
                match plan {
                    Plan::Cold => self.stats.cold_starts += 1,
                    Plan::Rollback { .. } => self.stats.rollbacks += 1,
                    Plan::Full => self.stats.full_reprefills += 1,
                    Plan::Same | Plan::Append { .. } => {}
                }
                self.committed.truncate(start);
                self.committed.extend_from_slice(&req[start..]);
                self.refresh_prompt_checkpoint(ctx);
                self.prompt_len = Some(req.len());
                (self.log)(&report.line(req_id));
                Ok(report)
            }
            Err(e) => {
                self.invalidate();
                Err(e)
            }
        }
    }

    /// Carry out the plan on the context. Returns the position the prefill started at (the request length when
    /// there was none) and the plan that was followed.
    fn apply<C: EngineContext<Snapshot = S>>(&mut self, ctx: &mut C, req: &[u32], lcp: usize) -> Result<(usize, Plan), CtxError> {
        loop {
            let p = plan(self.committed.len(), lcp, req.len(), self.checkpoints().0, self.checkpoints().1);
            let start = match p {
                Plan::Same => req.len(),
                Plan::Append { from } => from,
                Plan::Cold | Plan::Full => {
                    ctx.reset();
                    self.ck_prompt = None;
                    self.ck_gen = None;
                    self.committed.clear();
                    0
                }
                Plan::Rollback { ck, pos } => {
                    let held = match ck {
                        CkKind::Prompt => self.ck_prompt.as_ref(),
                        CkKind::Gen => self.ck_gen.as_ref(),
                    };
                    let restored = ctx.restore(&held.expect("planned checkpoint is held").snap);
                    if restored.is_err() {
                        // All or nothing: the engine is as it was. Lose this checkpoint and plan again.
                        match ck {
                            CkKind::Prompt => self.ck_prompt = None,
                            CkKind::Gen => self.ck_gen = None,
                        }
                        continue;
                    }
                    // Recurrent state is now that of position `pos`; only now may the position go back to it.
                    ctx.truncate(pos);
                    // Checkpoints after `pos` describe tokens that are about to be overwritten.
                    if self.ck_prompt.as_ref().is_some_and(|c| c.pos > pos) {
                        self.ck_prompt = None;
                    }
                    if self.ck_gen.as_ref().is_some_and(|c| c.pos > pos) {
                        self.ck_gen = None;
                    }
                    pos
                }
            };
            if start < req.len() {
                ctx.prefill(&req[start..], start)?;
            }
            return Ok((start, p));
        }
    }

    /// The checkpoint at the end of the prompt just prepared. An existing one at that exact position (an identical
    /// request) is kept; anything else is dropped first, so the cache never holds a third snapshot.
    fn refresh_prompt_checkpoint<C: EngineContext<Snapshot = S>>(&mut self, ctx: &mut C) {
        let end = self.committed.len();
        let keep = [self.ck_gen.take(), self.ck_prompt.take()].into_iter().flatten().find(|c| c.pos == end);
        self.ck_prompt = match keep {
            Some(c) => Some(c),
            None => ctx.snapshot().ok().map(|snap| Checkpoint { pos: end, snap }),
        };
    }

    /// Record the generation: `generated` are the tokens sampled, `n_past` the context length after it. Tokens the
    /// engine sampled but never fed (a pending token) are not in the context, so `n_past` can be less than
    /// `prompt + generated.len()`.
    pub fn finish<C: EngineContext<Snapshot = S>>(&mut self, ctx: &mut C, generated: &[u32], n_past: usize) -> Result<(), CtxError> {
        let Some(p) = self.prompt_len.take() else {
            self.invalidate();
            return Err(CtxError::new("finish without a prepared request"));
        };
        if self.committed.len() != p || n_past < p || n_past > p + generated.len() {
            self.invalidate();
            return Err(CtxError::new(format!("generation ended at {n_past}, outside {p}..={}", p + generated.len())));
        }
        self.committed.extend_from_slice(&generated[..n_past - p]);
        if n_past > p {
            self.ck_gen = ctx.snapshot().ok().map(|snap| Checkpoint { pos: n_past, snap });
        }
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
            self.ctx.step(gen);
            self.cache.finish(&mut self.ctx, gen, req.len() + gen.len()).expect("finish");
            assert!(self.ctx.coherent());
            r
        }

        fn last_line(&self) -> String {
            self.lines.borrow().last().cloned().unwrap_or_default()
        }
    }

    fn seq(from: u32, n: u32) -> Vec<u32> {
        (from..from + n).collect()
    }

    fn cat(parts: &[&[u32]]) -> Vec<u32> {
        parts.iter().flat_map(|p| p.iter().copied()).collect()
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
        assert_eq!(r.ctx.calls(), &[], "no reset, restore, truncate, prefill or snapshot for an identical request");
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
        let calls: Vec<_> = r.ctx.calls().iter().filter(|c| !matches!(c, CtxCall::Snapshot)).cloned().collect();
        assert_eq!(calls, vec![CtxCall::Prefill { from: 15, len: 4 }], "one prefill from the end of the committed list");
    }

    #[test]
    fn divergence_inside_the_generation_restores_the_prompt_checkpoint() {
        let mut r = Rig::new();
        let p = seq(100, 10);
        let g = seq(200, 5);
        r.turn("1", &p, &g);
        // The client sends the generation back differently from the third token on, plus a new user turn.
        let g2 = cat(&[&g[..2], &[999, 998, 997]]);
        let u = seq(300, 4);
        let req = cat(&[&p, &g2, &u]);
        r.ctx.clear_calls();
        let rep = r.turn("2", &req, &[]);
        assert_eq!(rep.rollback, Some(5), "committed 15, checkpoint at 10");
        assert!(!rep.full_reprefill);
        assert_eq!(rep.prefilled_tokens, req.len() - 10);
        let calls: Vec<_> = r.ctx.calls().iter().filter(|c| !matches!(c, CtxCall::Snapshot)).cloned().collect();
        assert_eq!(
            calls,
            vec![CtxCall::Restore { pos: 10 }, CtxCall::Truncate(10), CtxCall::Prefill { from: 10, len: req.len() - 10 }]
        );
        let s = r.cache.stats();
        assert_eq!((s.rollbacks, s.full_reprefills), (1, 0));
    }

    #[test]
    fn divergence_before_both_checkpoints_is_a_full_reprefill_and_counted_as_one() {
        let mut r = Rig::new();
        let p = seq(100, 10);
        let g = seq(200, 5);
        r.turn("1", &p, &g);
        // Diverges at position 6, inside the prompt: before both checkpoints (10 and 15).
        let req = cat(&[&p[..6], &[555, 556, 557], &seq(300, 8)]);
        r.ctx.clear_calls();
        let rep = r.turn("2", &req, &[]);
        assert!(rep.full_reprefill);
        assert_eq!(rep.rollback, None);
        assert_eq!(rep.prefilled_tokens, req.len());
        let calls: Vec<_> = r.ctx.calls().iter().filter(|c| !matches!(c, CtxCall::Snapshot)).cloned().collect();
        assert_eq!(calls, vec![CtxCall::Reset, CtxCall::Prefill { from: 0, len: req.len() }]);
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
        assert_eq!(r.last_line(), "req=a1 prompt_tokens=10 prefilled_tokens=10 rollback=none full_reprefill=no");
        // append
        r.turn("a2", &cat(&[&p, &g, &[300, 301]]), &seq(400, 3));
        assert_eq!(r.last_line(), "req=a2 prompt_tokens=17 prefilled_tokens=2 rollback=none full_reprefill=no");
        // rollback: committed is 20 long, prompt checkpoint at 17, diverge at 18
        let req = cat(&[&p, &g, &[300, 301], &[400], &[777], &seq(500, 2)]);
        r.turn("a3", &req, &[]);
        assert_eq!(r.last_line(), "req=a3 prompt_tokens=21 prefilled_tokens=4 rollback=3 full_reprefill=no");
        // full re-prefill
        r.turn("a4", &seq(900, 6), &[]);
        assert_eq!(r.last_line(), "req=a4 prompt_tokens=6 prefilled_tokens=6 rollback=none full_reprefill=yes");
        assert_eq!(r.lines.borrow().len(), 4, "one line per request");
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
        // committed 30, prompt checkpoint at 20, gen checkpoint at 30 (the latest possible), request 40 long.
        assert_eq!(plan(30, 30, 40, Some(20), Some(30)), Plan::Append { from: 30 });
        assert_eq!(plan(30, 25, 40, Some(20), Some(30)), Plan::Rollback { ck: CkKind::Prompt, pos: 20 });
        assert_eq!(plan(30, 20, 40, Some(20), Some(30)), Plan::Rollback { ck: CkKind::Prompt, pos: 20 });
        assert_eq!(plan(30, 19, 40, Some(20), Some(30)), Plan::Full);
        // Both usable: the later one wins, whichever it is.
        assert_eq!(plan(30, 28, 40, Some(20), Some(25)), Plan::Rollback { ck: CkKind::Gen, pos: 25 });
        assert_eq!(plan(30, 28, 40, Some(25), Some(20)), Plan::Rollback { ck: CkKind::Prompt, pos: 25 });
        // Only one held.
        assert_eq!(plan(30, 28, 40, None, Some(25)), Plan::Rollback { ck: CkKind::Gen, pos: 25 });
        assert_eq!(plan(30, 28, 40, None, None), Plan::Full);
        // Empty context, identical request.
        assert_eq!(plan(0, 0, 5, None, None), Plan::Cold);
        assert_eq!(plan(30, 30, 30, Some(20), Some(30)), Plan::Same);
    }

    #[test]
    fn a_checkpoint_at_the_very_end_of_the_request_cannot_serve_it() {
        // The request is the last prompt again (a retry): committed 15, request 10, checkpoint at 10. The snapshot has
        // no logits, so restoring it would leave nothing to feed. It must not be used.
        assert_eq!(plan(15, 10, 10, Some(10), Some(15)), Plan::Full);
        // With an earlier checkpoint it rolls back to that one.
        assert_eq!(plan(15, 10, 10, Some(4), Some(15)), Plan::Rollback { ck: CkKind::Prompt, pos: 4 });
        let mut r = Rig::new();
        let p = seq(100, 10);
        r.turn("1", &p, &seq(200, 5));
        r.ctx.clear_calls();
        let rep = r.turn("2", &p, &[]);
        assert!(rep.full_reprefill);
        assert_eq!(rep.prefilled_tokens, 10);
        assert!(!r.ctx.calls().iter().any(|c| matches!(c, CtxCall::Restore { .. })));
    }

    #[test]
    fn never_rewinds_past_a_point_without_restoring_a_checkpoint_at_or_before_it() {
        let mut r = Rig::new();
        let p = seq(100, 12);
        let g = seq(200, 6);
        // cold, append, rollback inside the generation, rollback again, full re-prefill, same, append.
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
    fn at_most_two_snapshots_are_alive_at_once() {
        let mut r = Rig::new();
        let p = seq(100, 10);
        let g = seq(200, 5);
        r.turn("1", &p, &g);
        r.turn("2", &cat(&[&p, &g, &[1]]), &seq(300, 2));
        r.turn("3", &cat(&[&p, &g, &[1], &[300], &[5]]), &[]);
        r.turn("4", &seq(900, 4), &seq(950, 3));
        r.turn("5", &cat(&[&seq(900, 4), &seq(950, 3)]), &[]);
        assert!(r.ctx.peak_snapshots() <= 2, "peak {}", r.ctx.peak_snapshots());
        assert!(r.ctx.live_snapshots() <= 2);
        assert!(r.ctx.peak_snapshots() >= 2, "the run did hold two");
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
        assert_eq!(r.cache.checkpoints(), (None, None));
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
        r.cache.finish(&mut r.ctx, &g, 14).unwrap();
        assert_eq!(r.cache.committed().len(), 14);
        assert_eq!(r.cache.checkpoints(), (Some(10), Some(14)));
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
        assert!(r.cache.finish(&mut r.ctx, &[1, 2], 13).is_err());
        assert!(r.cache.committed().is_empty(), "a bad finish invalidates");
        r.cache.prepare(&mut r.ctx, "2", &p).unwrap();
        assert!(r.cache.finish(&mut r.ctx, &[1, 2], 9).is_err());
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
    fn generation_that_fed_nothing_leaves_only_the_prompt_checkpoint() {
        let mut r = Rig::new();
        let p = seq(100, 10);
        r.turn("1", &p, &[]);
        assert_eq!(r.cache.checkpoints(), (Some(10), None));
        assert_eq!(r.ctx.peak_snapshots(), 1);
    }
}
