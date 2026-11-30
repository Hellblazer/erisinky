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
//! # Cancelling a prefill (bead ri8y)
//! A client that leaves during a long prefill (a 54,000-token prompt takes about 130 s) used to cost all of it. The
//! prefill is made in the engine's chunks (`EngineContext::prefill_until`), and `prepare_cancellable` asks its
//! `cancelled` check before each; the guard and the plan are unchanged. When it says true the prefill stops at that
//! chunk boundary and the call ends as `PrepareError::Cancelled(report)`, `report.prefilled_tokens` being what was fed.
//! The context is left at the last completed chunk: its K/V and recurrent state are those of `req[..start + fed]`,
//! `committed` is exactly that list, there are no logits, and no snapshot is taken (a checkpoint is the end of a
//! prompt, never the middle of one). The checkpoints that stood stay: none is past that position (the plan
//! restores the latest at or before the lcp). Nothing is outstanding (`prompt_len` stays unset), so there is no `finish`, and the next request that
//! starts with those tokens is an append from there: a client that retries pays only the rest. A prefill cancelled
//! before the head's end takes no pin (the pin snapshot is made only when its tokens were all fed).
//!
//! # Parked contexts (bead gj36.3.1, RDR-017 Decision 4)
//! With one live context, two sessions that take turns would each re-prefill their whole history on every switch.
//! With `with_parking(cap, log)` the cache keeps a byte-capped LRU of parked contexts (`parked.rs`): each is a host
//! copy of the full-attention K/V for its tokens, a snapshot at its end (`tip`), and its two checkpoints. Everything
//! runs on the engine thread, between requests, so nothing is shared.
//!
//! Per request, before the plan runs (`route`):
//! - The live context's plan and each parked context's plan are computed from lengths alone (`plan`), and their cost
//!   is the tokens each would prefill. A parked context is swapped in only when its cost is strictly below the live
//!   one's, so the match is by token prefix and nothing else, a session id included, and a tie keeps the live
//!   context and copies nothing. Among parked contexts the cheapest wins, then the longer shared prefix, then the
//!   more recently parked. (Cost, not the shared prefix alone: a parked context that shares a long prefix but has no
//!   snapshot at or below it would prefill everything anyway, and swapping to it would only destroy the live one.)
//! - Swap-in parks the live context (when it is worth it, below), exchanges the full-attention K/V block by block
//!   (`EngineContext::exchange_kv`: the live rows go out into the parked copy's place as the parked rows come in, so
//!   the two copies are never both whole in memory), and restores the parked context's `tip`, which puts the conv
//!   state, the window ring and the logits back for its end. The checkpoints come with it. After that it is the
//!   live context and the plan above runs on it as on any live context (an append, a rollback to a checkpoint, an
//!   exact retry). The request log line then describes it: `committed` and `lcp` are its.
//! - When no parked context is better and the live one is about to be overwritten by a full re-prefill, it is parked
//!   first: a new conversation arriving is what sets the previous one aside. A rollback or an append is the same
//!   conversation going on, so it parks nothing. A context under `MIN_PARK_TOKENS` is not parked (a side request
//!   would push a main conversation out for less than three seconds of prefill), nor one whose entry exceeds the cap.
//! - The guard (`fit`) runs first, with the numbers of the path that will be taken, so a refusal parks and swaps
//!   nothing.
//! - Weak and strong (bead 2k83). A side request (qwen-code's compression call, a forked agent, a recap) is a full
//!   re-prefill on the live main, so it parks the main; and a client that rewrites its early history leaves a stale
//!   pre-rewrite context. Neither should push a live main conversation out of the store (60 to 90 s of re-prefill for
//!   the main). A context set aside is strong or weak, decided when it is set aside:
//!   1. served once (`live_turns` below 2): weak, a side request;
//!   2. else sharing more than `STALE_SHARE_TOKENS` (1024) with a request that REPLACES it (a full re-prefill or the
//!      pinned head's tail, not a swap: a request that is served from a parked conversation belongs to that one and
//!      is never a rewrite of the live context), beyond the prompt's head: weak, probably the dead pre-rewrite copy of
//!      the request's own conversation, even when the conversation had alternated, so it can never outrank a live main;
//!   3. else swapped in from the store at least once (`live_resumed`): strong, it has been seen to alternate;
//!   4. else strong only if it starts with the pinned head (the main client's tool declaration); a multi-turn side agent
//!      with tools of its own that never alternated is weak.
//!   Room is made weak entries first, oldest first; a strong context then evicts the oldest strong one as before, but a
//!   weak one never does: when weak entries cannot make its room (asked before the tip snapshot is taken) it is not
//!   parked (`park_skip ... reason=would_evict`) and the live main stays where it is. `park` and `evict` lines end in
//!   `weak=0|1`.
//!   Limits, stated so they are not found by surprise: (a) strong entries never age: a main the user abandoned keeps
//!   its bytes until a strong context needs them, and a weak context can never take them; (b) rule 2 cannot tell a
//!   rewritten history from a NEW third session in the same directory, because their prompts are the same through the
//!   system message and the setup message (measured, `tests/openai_tokenize.rs`: 449 tokens past the head for
//!   sessions in different directories, 3,663 for the same directory), so a main that a new same-directory session
//!   replaces is parked weak (the safe side: a dead copy never outranks a live main), and is evicted before a strong
//!   entry; if it is swapped back in, it is a main and is parked strong from then on, since a swap is never stale.
//!   Two same-directory sessions that alternate by swap lose nothing; (c) a forked agent that shares
//!   the main's tool declaration is indistinguishable from a main by rule 4 until it alternates, and a multi-turn one
//!   that does can be parked strong; (d) a new main conversation set aside after its first request only is weak, so it
//!   cannot evict an established one, and if it comes back that is one full prefill; (e) without a pin
//!   (`--no-pin-head`) rule 4 never holds, and an unproven main is weak until it has alternated once; (f) a main A
//!   that a side request parked strong, and that later returns with a rewritten history, leaves its pre-rewrite
//!   context parked strong: the rewrite is served by a swap or by a request that matched nothing newer, so nothing
//!   marked the old copy stale. It is normally the oldest strong entry, so the LRU among strong ones evicts it first,
//!   but until then it holds bytes a live main could have used.
//!
//! The cap is on what the store holds, K/V and snapshots, and is never exceeded: room is made (oldest out first)
//! before the copy is, and an insert past the cap is refused. A swap takes the parked entry out before the live one
//! goes in, so the two never count together. Memory outside the cap, on top of the weights and the live K/V: the live
//! context's two checkpoints and, during a swap, the live context's `tip` snapshot (one more, about 164 MiB).
//!
//! Lines (one per action, to the `with_parking` log, in the order the actions happen; `req` is the request that
//! caused it; `bytes` is the entry's, `total_bytes` and `entries` are the store's after the action):
//! `park req=N tokens=T bytes=B total_bytes=B entries=E ms=M weak=<0|1>`,
//! `swap req=N tokens=T lcp=L prefill=P bytes=B total_bytes=B entries=E ms=M` (`prefill` is what the request will
//! prefill; written once the swap is done, after the `park` of the context it set aside, and a swap that fails writes
//! none),
//! `evict req=N tokens=T bytes=B total_bytes=B entries=E weak=<0|1>`,
//! `park_skip req=N tokens=T bytes=B cap=C reason=<short|too_big|would_evict|no_logits|snapshot_failed|export_failed>`.
//!
//! What it does not do: a context is parked whole, so a new conversation that shares only a head (the tools) with
//! another one still pays a full prefill, unless the pin below holds that head.
//!
//! # The pinned head (bead eza3)
//! G2e measured that each new qwen-code session re-prefilled its whole 45K-token prompt (63 to 78 s) although 41,937 of
//! those tokens matched the live context: the conv state at the end of that shared head is in no checkpoint (they sit
//! at prompt ends) and cannot be rewound to. One snapshot, taken at the end of the head, is what a new session
//! needs. With `with_pin(true)` the cache keeps one:
//! - What the head is. The request's `head` (`prepare_headed`, `guard::Prompt::head`) is the length in tokens of its
//!   tool declaration, an exact boundary that `render::render_segments_head` knows. It is not the system message:
//!   qwen-code puts per-session text there (measured on the three captured sessions: they share 41,925 tokens, of which
//!   the tool declaration is 41,476). The pin's own tokens are what is compared, never the request's idea of its head, so a
//!   head that differs in any token, a tool added or reordered, is not restored.
//! - When it is taken. By the prefill that crosses the head's end (`start < head <= len`) when the pin does not already
//!   hold those tokens: that prefill is made in two calls, `req[start..head]`, a snapshot, `req[head..]`. A head shorter
//!   than `MIN_PIN_TOKENS` is not pinned. A different head replaces the pin (one slot: the old snapshot is dropped
//!   once the new one is made and checked; if the engine cannot make it, or it is at another position, the old pin
//!   stays) and is logged (`pin ... replaced=T`).
//! - How it is used. As one more checkpoint, at position `h = pin.tokens.len()`, in the plan of every context (the live
//!   one and each parked one) for a request that starts with the pinned tokens (`infos_with_pin`). `plan` takes a
//!   checkpoint only at or before the lcp of the context and the request, and that is the rule that makes it safe: the
//!   pin holds the recurrent state and the logits at `h` and no K/V, so it can serve only a context whose first `h`
//!   tokens are the request's, whose K/V rows `0..h` are then the right ones. A decoy that overwrote them gets no plan
//!   from it. A pin restore is `restore(pin)`, then `truncate(h)`, then a prefill from `h`, the same order as any
//!   rollback (conv state cannot be rewound, so the snapshot comes before the position moves). For a parked context
//!   the cost comparison of `route` includes the pin, so it can win the swap, and `apply` then restores the pin on it.
//! - What it displaces. The restore overwrites the live context's rows past `h`, so, as for a full re-prefill, the live
//!   context is parked first (`Route::ParkThenStay`) and switching back to it is a swap. A pin restore is a new
//!   conversation, not a rollback: `PrefixReport::rollback` is `None`, `PrefixStats::pin_restores` counts it (not
//!   `rollbacks`) and the request line says `pinned=yes`.
//! - What it costs. One snapshot, about 164 MiB, plus 4 bytes a head token, held outside the parked-context cap
//!   (`pin_bytes`, `/health` `pin_bytes`): it is a fixed single entry that must not be evicted by the LRU, and counting
//!   it against `--park-bytes` would only shrink the store by the same amount. Peak: the pin, the two checkpoints, and
//!   during a swap the live tip, so at most four snapshots (five for the moment a new head's snapshot is made while the old
//!   pin is held). `with_pin(false)` (`--no-pin-head`) takes none and splits
//!   no prefill. An engine that refuses the restore drops the pin (`pin_drop`) and the request is served by a full
//!   prefill, which takes a new one.
//! - What it does not do: serve a context that holds no rows of the head (nothing live or parked starts with it: the
//!   first session after a restart, or after another head replaced the pin), or a client whose tools differ from
//!   session to session.
//!
//! Event lines, with the park ones: `pin req=N tokens=T bytes=B replaced=T0 ms=M` (taken; `replaced` is the tokens of
//! the pin it displaced, 0 for none) and `pin_drop req=N tokens=T reason=restore_refused`.
//!
//! The pure decisions (`common_prefix`, `plan`) need no engine. `PrefixCache` drives an `EngineContext`.

use super::engine_api::{CtxError, EngineContext, SnapshotInfo};
use super::parked::{Checkpoint, Parked, ParkedLru, MIN_PARK_TOKENS, STALE_SHARE_TOKENS, TOKEN_BYTES};
use super::request::ApiError;
use std::time::Instant;

/// A head shorter than this is not pinned: re-prefilling it costs under three seconds (2,048 tokens at 762 tok/s) and
/// a snapshot is about 164 MiB. The same floor as `MIN_PARK_TOKENS`.
pub const MIN_PIN_TOKENS: usize = 2048;

/// The pinned head (bead eza3): a snapshot (conv state, window ring, logits) taken at the end of the head of a prompt,
/// with the head's tokens. One of these serves every conversation that starts with the same tokens.
struct Pin<S> {
    tokens: Vec<u32>,
    snap: S,
}

impl<S: SnapshotInfo> Pin<S> {
    fn bytes(&self) -> usize {
        self.snap.size() + self.tokens.len() * TOKEN_BYTES
    }
}

/// Length of the longest common prefix of `a` and `b`.
pub fn common_prefix(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// The position a plan starts prefilling at: the request's length when nothing is prefilled.
fn plan_start(p: Plan, req_len: usize) -> usize {
    match p {
        Plan::Cold | Plan::Full => 0,
        Plan::Same => req_len,
        Plan::Append { from } => from,
        Plan::Rollback { pos } => pos,
    }
}

fn infos<S: SnapshotInfo>(cks: &[Checkpoint<S>]) -> Vec<CkInfo> {
    cks.iter().map(|c| CkInfo { pos: c.pos, logits: c.snap.has_logits() }).collect()
}

/// What to do about the live context before the plan runs (gj36.3.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Route {
    /// Carry on with the live context.
    Stay,
    /// The live context is about to be overwritten, by a full re-prefill or by another conversation's tail after the
    /// pinned head: park it first, if it is worth it. `at` is where the plan then starts prefilling (0 for a full
    /// re-prefill, the head's end for a restore of the pin).
    ParkThenStay { at: usize, stale: bool },
    /// Swap the parked context at this index (oldest is 0) in for the live one, which is parked if it is worth it.
    /// `at` is where the swapped-in context's plan starts prefilling. The live context is never stale here: the request
    /// belongs to a parked conversation, so it is not a rewrite of the live one (bead 2k83).
    Swap { idx: usize, at: usize },
}

/// Why `prepare_guarded` stopped.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PrepareError {
    /// The context guard refused before the engine was touched. The cache and the context are as they were.
    Guard(ApiError),
    /// The client left during the prefill (`prepare_cancellable`): it stopped at a chunk boundary. The context holds
    /// the tokens fed so far (`PrefixReport::prefilled_tokens` of them, past where the plan began), valid and with no
    /// logits, and the cache describes exactly that: the next request that starts with them appends the rest. The
    /// report is the request's, for its log line.
    Cancelled(PrefixReport),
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
    /// A parked context was swapped in for this request (gj36.3.1): `committed` and `lcp` are the swapped-in context's.
    pub swapped: bool,
    /// The context was brought back to the end of the pinned head (bead eza3): a new conversation that starts with the
    /// head another one left in the context (or in a parked one) prefills only what follows it. Not a rollback (it
    /// is a different conversation, so `rollback` is `None` and it is not in `PrefixStats::rollbacks`) and not a full
    /// re-prefill.
    pub pin_restored: bool,
    pub logits: LogitsSource,
}

impl PrefixReport {
    /// `usage.prompt_tokens_details.cached_tokens` of a request whose prefill was cancelled: the tokens the context held
    /// that this request reused (`held` is the context's position afterwards) less the tokens it fed itself, which are
    /// not cached.
    pub fn cached_after_cancel(&self, held: usize) -> usize {
        held.saturating_sub(self.prefilled_tokens).min(self.prompt_tokens)
    }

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
    /// Contexts put in the parked store (gj36.3.1).
    pub parks: usize,
    /// Contexts taken out of it and made the live one.
    pub swaps: usize,
    /// Parked contexts dropped to make room.
    pub evictions: usize,
    /// Live contexts that were not parked: too short, too big for the cap, or without usable state.
    pub park_skips: usize,
    /// Requests whose client left during the prefill (bead ri8y): not counted in `requests` or any plan counter above,
    /// which are what was served. A retry is an append from where the prefill stopped, so `cold_starts`, `rollbacks` and
    /// `full_reprefills` do not count that conversation's start (a cancelled cold start is never counted as one).
    pub cancelled_prefills: usize,
    /// Head snapshots taken (bead eza3), the first one and every replacement when a request's head differs.
    pub pins: usize,
    /// Requests served from the pinned head: restored to its end, the tail prefilled.
    pub pin_restores: usize,
}

pub struct PrefixCache<S> {
    committed: Vec<u32>,
    /// At most two, ascending by position: `prev`, `cur`.
    cks: Vec<Checkpoint<S>>,
    /// `Some(prompt length)` between `prepare` and `finish`.
    prompt_len: Option<usize>,
    stats: PrefixStats,
    log: Box<dyn FnMut(&str)>,
    /// Contexts set aside while another one is live (gj36.3.1); empty and off unless `with_parking` was called.
    parked: ParkedLru<S>,
    park_log: Box<dyn FnMut(&str)>,
    /// Pinned-head snapshots are taken only when this is on (`with_pin`).
    pin_on: bool,
    /// The snapshot at the end of the shared head (bead eza3); outside the parked-context cap.
    pin: Option<Pin<S>>,
    /// Requests served on the live context's conversation: 1 after a cold start, a full re-prefill or a pinned-head
    /// restore, +1 for each same, append or rollback. Carried through a park and a swap (bead 2k83).
    live_turns: usize,
    /// Whether the live context was swapped in from the store at some point of its life (`parked::Parked::resumed`).
    live_resumed: bool,
}

impl<S: SnapshotInfo> PrefixCache<S> {
    /// `log` gets one line per request, without a prefix: `req=7 prompt_tokens=...`.
    pub fn new(log: impl FnMut(&str) + 'static) -> Self {
        PrefixCache {
            committed: Vec::new(),
            cks: Vec::new(),
            prompt_len: None,
            stats: PrefixStats::default(),
            log: Box::new(log),
            parked: ParkedLru::new(0),
            park_log: Box::new(|_| {}),
            pin_on: false,
            pin: None,
            live_turns: 0,
            live_resumed: false,
        }
    }

    /// Turn the pinned head on or off (bead eza3, module doc "The pinned head"). Off drops a pin already held.
    pub fn with_pin(mut self, on: bool) -> Self {
        self.pin_on = on;
        if !on {
            self.pin = None;
        }
        self
    }

    /// Tokens in the pinned head, 0 when there is none.
    pub fn pin_tokens(&self) -> usize {
        self.pin.as_ref().map_or(0, |p| p.tokens.len())
    }

    /// Host bytes the pin holds (its snapshot and its token list), 0 when there is none. Not part of `parked_bytes`:
    /// it is a fixed one-entry overhead outside the parked-context cap.
    pub fn pin_bytes(&self) -> usize {
        self.pin.as_ref().map_or(0, Pin::bytes)
    }

    /// Drop the pin.
    pub fn clear_pin(&mut self) {
        self.pin = None;
    }

    /// Turn parking on: a byte-capped LRU of parked contexts (`cap` bytes, 0 keeps it off) with one `log` line per
    /// park, swap and eviction.
    pub fn with_parking(mut self, cap: usize, log: impl FnMut(&str) + 'static) -> Self {
        self.parked = ParkedLru::new(cap);
        self.park_log = Box::new(log);
        self
    }

    /// Bytes the parked contexts hold. Never more than the cap.
    pub fn parked_bytes(&self) -> usize {
        self.parked.total()
    }

    /// How many contexts are parked.
    pub fn parked_len(&self) -> usize {
        self.parked.len()
    }

    /// Token counts of the parked contexts, least recently parked first.
    pub fn parked_tokens(&self) -> Vec<usize> {
        self.parked.iter().map(|p| p.tokens.len()).collect()
    }

    /// Whether each parked context is weak (bead 2k83, `parked::Parked::weak`), least recently parked first.
    pub fn parked_weak(&self) -> Vec<bool> {
        self.parked.iter().map(|p| p.weak).collect()
    }

    /// How many requests each parked context's conversation had been served, least recently parked first.
    pub fn parked_turns(&self) -> Vec<usize> {
        self.parked.iter().map(|p| p.turns).collect()
    }

    /// Drop every parked context.
    pub fn clear_parked(&mut self) {
        self.parked.clear();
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
        self.live_turns = 0;
        self.live_resumed = false;
    }

    /// Bring the context to `req` minus whatever it already holds. On `Ok` the context holds exactly `req`, and
    /// `ctx.first_token()` and the engine's logits are those of its last token (`report.logits` says whether they
    /// were computed or restored). The caller generates, then calls `finish` (or `invalidate` when the engine
    /// failed). On `Err` the cache has already invalidated itself.
    pub fn prepare<C: EngineContext<Snapshot = S>>(&mut self, ctx: &mut C, req_id: &str, req: &[u32]) -> Result<PrefixReport, CtxError> {
        self.prepare_headed(ctx, req_id, req, 0)
    }

    /// `prepare` for a request whose first `head` tokens are the head of its prompt (the tool declaration and the leading
    /// system messages, `guard::Prompt::head`; 0 when it has none). A prefill that crosses the head's end snapshots there
    /// (module doc, "The pinned head").
    pub fn prepare_headed<C: EngineContext<Snapshot = S>>(&mut self, ctx: &mut C, req_id: &str, req: &[u32], head: usize) -> Result<PrefixReport, CtxError> {
        self.prepare_guarded_headed(ctx, req_id, req, head, &mut |_, _| Ok(())).map_err(|e| match e {
            PrepareError::Ctx(e) => e,
            PrepareError::Guard(e) => CtxError::new(e.message),
            PrepareError::Cancelled(_) => CtxError::new("cancelled"),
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
        self.prepare_guarded_headed(ctx, req_id, req, 0, fit)
    }

    /// `prepare_guarded` with the request's head length (`prepare_headed`).
    pub fn prepare_guarded_headed<C: EngineContext<Snapshot = S>>(
        &mut self,
        ctx: &mut C,
        req_id: &str,
        req: &[u32],
        head: usize,
        fit: &mut dyn FnMut(usize, usize) -> Result<(), ApiError>,
    ) -> Result<PrefixReport, PrepareError> {
        self.prepare_cancellable(ctx, req_id, req, head, fit, &|| false)
    }

    /// `prepare_guarded_headed` that asks `cancelled` before each prefill chunk (bead ri8y, module doc "Cancelling a
    /// prefill"). When it says true the prefill stops there and the call ends as `PrepareError::Cancelled`.
    pub fn prepare_cancellable<C: EngineContext<Snapshot = S>>(
        &mut self,
        ctx: &mut C,
        req_id: &str,
        req: &[u32],
        head: usize,
        fit: &mut dyn FnMut(usize, usize) -> Result<(), ApiError>,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<PrefixReport, PrepareError> {
        if req.is_empty() {
            return Err(PrepareError::Ctx(CtxError::new("empty prompt")));
        }
        if self.prompt_len.is_some() {
            // The last request was never finished: the engine may be anywhere past its prompt.
            self.invalidate();
        }
        // Parked contexts (gj36.3.1). The guard runs first with the numbers of the path that will be taken, so a refusal
        // parks and swaps nothing.
        let route = self.route(req, common_prefix(&self.committed, req), head);
        match route {
            Route::Swap { at, .. } => fit(at, req.len() - at).map_err(PrepareError::Guard)?,
            Route::ParkThenStay { at, .. } => fit(at, req.len() - at).map_err(PrepareError::Guard)?,
            Route::Stay => {}
        }
        let swapped = matches!(route, Route::Swap { .. });
        match route {
            Route::Swap { idx, at } => self.swap_in(ctx, idx, at, req, req_id).map_err(PrepareError::Ctx)?,
            Route::ParkThenStay { stale, .. } => self.park_live(ctx, req_id, stale),
            Route::Stay => {}
        }
        // From here on the live context is the one the plan runs on: after a swap, the swapped-in one, so `committed`
        // and `lcp` in the report describe it.
        let before = self.committed.len();
        let lcp = common_prefix(&self.committed, req);
        match self.apply(ctx, req_id, req, lcp, head, fit, cancelled) {
            Ok((start, plan, via_pin, fed)) => {
                let done = start + fed == req.len();
                // A restore at the request's very end prefills nothing: the prompt is unchanged and only the
                // generation after it is given up. That is a retry, not a rollback. A restore of the pinned head is
                // neither (it is a new conversation), and it counts apart.
                let restored_only = matches!(plan, Plan::Rollback { .. }) && start == req.len();
                let exact = restored_only && !via_pin;
                let report = PrefixReport {
                    prompt_tokens: req.len(),
                    prefilled_tokens: fed,
                    committed: before,
                    lcp,
                    rollback: match plan {
                        Plan::Rollback { pos } if !exact && !via_pin => Some(before - pos),
                        _ => None,
                    },
                    restore_exact: exact,
                    full_reprefill: plan == Plan::Full,
                    swapped,
                    pin_restored: via_pin,
                    logits: if restored_only { LogitsSource::Restored } else { LogitsSource::Live },
                };
                if !done {
                    // The client left between chunks: not a served turn, so none of the request counters or the
                    // conversation's turn count move (`/health` stays honest about what was served); it counts apart,
                    // in `cancelled_prefills`. A plan that began another conversation (a cold start, a full re-prefill,
                    // a pinned-head restore) still leaves the context holding that conversation's start, which has been
                    // served no turn yet; one that went on with the conversation changes nothing about it.
                    self.stats.cancelled_prefills += 1;
                    if !matches!(plan, Plan::Same | Plan::Append { .. } | Plan::Rollback { .. }) || via_pin {
                        self.live_turns = 0;
                        if !swapped {
                            self.live_resumed = false;
                        }
                    }
                    self.committed.truncate(start);
                    self.committed.extend_from_slice(&req[start..start + fed]);
                    // The context holds `req[..start + fed]`: its K/V and recurrent state are those of that position,
                    // there are no logits (they belong to the last chunk's last token) and no snapshot is taken there (a
                    // checkpoint is the end of a prompt). No checkpoint stands past it: `apply` already dropped those
                    // past the lcp, and the plan restores the latest one at or before the lcp, so the rest are at or
                    // below where the prefill started. Nothing is outstanding, so no `finish` follows.
                    (self.log)(&report.line(req_id));
                    return Err(PrepareError::Cancelled(report));
                }
                self.stats.requests += 1;
                match plan {
                    Plan::Cold => self.stats.cold_starts += 1,
                    Plan::Rollback { .. } if via_pin => self.stats.pin_restores += 1,
                    Plan::Rollback { .. } if exact => self.stats.exact_restores += 1,
                    Plan::Rollback { .. } => self.stats.rollbacks += 1,
                    Plan::Full => self.stats.full_reprefills += 1,
                    Plan::Same | Plan::Append { .. } => {}
                }
                // Same, append and rollback go on with the conversation; a cold start, a full re-prefill and a restore of
                // the pinned head begin another one.
                self.live_turns = match plan {
                    Plan::Same | Plan::Append { .. } => self.live_turns + 1,
                    Plan::Rollback { .. } if !via_pin => self.live_turns + 1,
                    _ => 1,
                };
                if self.live_turns == 1 && !swapped {
                    self.live_resumed = false; // another conversation began
                }
                self.committed.truncate(start);
                self.committed.extend_from_slice(&req[start..start + fed]);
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

    fn event(&mut self, line: String) {
        (self.park_log)(&line);
    }

    /// The head length of the pin when `req` starts with the pinned tokens, else `None`: the pin describes `req`'s first
    /// `h` tokens and may be restored for it, whatever the request's own idea of its head is.
    fn pin_for(&self, req: &[u32]) -> Option<usize> {
        let p = self.pin.as_ref()?;
        let h = p.tokens.len();
        (req.len() >= h && common_prefix(&p.tokens, req) == h).then_some(h)
    }

    /// The checkpoints of a context as `plan` sees them, with the pinned head as one more when `req` starts with it. Whether
    /// this context can use it is `plan`'s own rule for every checkpoint, `pos <= lcp`: the context shares the pinned
    /// tokens with the request, so it holds their full-attention K/V rows (the pin holds the recurrent state at `h` and
    /// nothing else), and a context that does not, a decoy that overwrote them, gets no plan from it.
    fn infos_with_pin(&self, cks: &[Checkpoint<S>], pin_h: Option<usize>) -> Vec<CkInfo> {
        let mut v = infos(cks);
        if let (Some(h), Some(p)) = (pin_h, self.pin.as_ref()) {
            v.push(CkInfo { pos: h, logits: p.snap.has_logits() });
        }
        v
    }

    /// Decide what to do about the live context (module doc, "Parked contexts"). A parked context is swapped in when
    /// the plan it gives prefills strictly fewer tokens than the live one's plan; among those, the fewest, then the
    /// longest shared prefix, then the most recently parked. Tokens only, never a session id. When no parked context
    /// is better and the live one is about to be overwritten by a full re-prefill, or by the tail of another
    /// conversation after the pinned head, it is parked first. A rollback is the same conversation going back inside
    /// its last turn, so it parks nothing. The pinned head is a checkpoint for any context that holds its rows.
    fn route(&self, req: &[u32], lcp: usize, head: usize) -> Route {
        let pin_h = self.pin_for(req);
        // The live context shares more with the request than the head of the prompt: if it is nevertheless set aside, it
        // is probably the stale pre-rewrite version of the request's own conversation (bead 2k83).
        let head_len = head.max(pin_h.unwrap_or(0));
        let stale = head_len > 0 && lcp > head_len + STALE_SHARE_TOKENS;
        let live = plan(self.committed.len(), lcp, req.len(), &self.infos_with_pin(&self.cks, pin_h));
        let live_cost = req.len() - plan_start(live, req.len());
        let mut best: Option<(usize, usize, usize, usize)> = None; // cost, shared prefix, index, start
        for (i, e) in self.parked.iter().enumerate() {
            let l = common_prefix(&e.tokens, req);
            let at = plan_start(plan(e.tokens.len(), l, req.len(), &self.infos_with_pin(&e.cks, pin_h)), req.len());
            let cost = req.len() - at;
            if cost < live_cost && best.map_or(true, |(bc, bl, _, _)| cost < bc || (cost == bc && l >= bl)) {
                best = Some((cost, l, i, at));
            }
        }
        // the live context's rows past the head are about to be overwritten by another conversation's tail
        let to_pin = matches!(live, Plan::Rollback { pos } if Some(pos) == pin_h && !self.cks.iter().any(|c| c.pos == pos));
        match best {
            Some((_, _, idx, at)) => Route::Swap { idx, at },
            None if (live == Plan::Full || to_pin) && !self.committed.is_empty() => Route::ParkThenStay { at: plan_start(live, req.len()), stale },
            None => Route::Stay,
        }
    }

    /// Whether the live context starts with the pinned head: it belongs to the tool configuration the pin was taken from,
    /// the main client's, not a side agent with tools of its own.
    fn live_shares_pin(&self) -> bool {
        self.pin.as_ref().is_some_and(|p| self.committed.len() >= p.tokens.len() && self.committed[..p.tokens.len()] == p.tokens[..])
    }

    /// Whether the live context would be parked weak (bead 2k83). Served once or never: weak (a side request).
    /// Stale-looking (`stale`: it shares more than the head and a system message with a request that is replacing it):
    /// weak, whether or not it has alternated, because a main that alternated and then rewrote its history (a
    /// compression) leaves a dead copy that must never outrank a live main. Otherwise, resumed from the store at least
    /// once: strong, it has been seen to alternate. Otherwise strong only when it belongs to the pinned head's tool
    /// configuration; a multi-turn side agent with its own tools that never alternated is weak.
    fn live_weak(&self, stale: bool) -> bool {
        self.live_turns < 2 || stale || !(self.live_resumed || self.live_shares_pin())
    }

    /// Whether `need` bytes can be made under the cap by evicting what a context of this weakness may evict. Touches
    /// nothing, so it is asked before the tip snapshot is taken.
    fn room_possible(&self, need: usize, incoming_weak: bool) -> bool {
        let eligible: usize = self.parked.iter().filter(|p| !incoming_weak || p.weak).map(Parked::size).sum();
        self.parked.total() - eligible + need <= self.parked.cap()
    }

    /// Evict until `need` more bytes fit under the cap: weak entries first, oldest first, then (for a strong incoming
    /// context only) the oldest of the rest. The caller has checked `need` is at most the cap. A weak incoming context
    /// may evict weak entries only: when they cannot make the room, nothing is evicted and this returns false, so a side
    /// request never pushes out a main conversation (bead 2k83).
    fn make_room(&mut self, need: usize, incoming_weak: bool, req_id: &str) -> bool {
        if !self.room_possible(need, incoming_weak) {
            return false;
        }
        while self.parked.total() + need > self.parked.cap() {
            let weak_first = self.parked.iter().position(|p| p.weak);
            let Some(i) = weak_first.or(if incoming_weak { None } else { Some(0) }) else { break };
            let Some((size, p)) = self.parked.take(i) else { break };
            self.stats.evictions += 1;
            let line = format!("evict req={req_id} tokens={} bytes={size} total_bytes={} entries={} weak={}", p.tokens.len(), self.parked.total(), self.parked.len(), p.weak as u8);
            self.event(line);
        }
        true
    }

    fn skip(&mut self, req_id: &str, tokens: usize, bytes: usize, reason: &str) {
        self.stats.park_skips += 1;
        let line = format!("park_skip req={req_id} tokens={tokens} bytes={bytes} cap={} reason={reason}", self.parked.cap());
        self.event(line);
    }

    /// Whether the live context is worth parking and fits the cap, with the bytes it would take (the real entry is no
    /// bigger). Logs a `park_skip` line when it is not. Parking off or nothing live is not a skip.
    fn parkable<C: EngineContext<Snapshot = S>>(&mut self, ctx: &C, req_id: &str) -> Option<usize> {
        let n = self.committed.len();
        if self.parked.cap() == 0 || n == 0 {
            return None;
        }
        let est = ctx.kv_size(n) + n * TOKEN_BYTES + (1 + self.cks.len()) * ctx.snapshot_size();
        let reason = if n < MIN_PARK_TOKENS {
            "short"
        } else if est > self.parked.cap() {
            "too_big"
        } else {
            return Some(est);
        };
        self.skip(req_id, n, est, reason);
        None
    }

    /// A snapshot of the live context at its end, with logits: what a parked context is resumed from. `None` (and a
    /// skip) when the engine has no logits for that position or fails.
    fn tip<C: EngineContext<Snapshot = S>>(&mut self, ctx: &mut C, req_id: &str, est: usize) -> Option<S> {
        let n = self.committed.len();
        match ctx.snapshot() {
            Ok(t) if t.has_logits() && t.pos() == n => Some(t),
            Ok(_) => {
                self.skip(req_id, n, est, "no_logits");
                None
            }
            Err(_) => {
                self.skip(req_id, n, est, "snapshot_failed");
                None
            }
        }
    }

    /// `t0` is when the park (or the swap that includes it) began, for the `ms` field.
    fn insert_entry(&mut self, req_id: &str, entry: Parked<S>, t0: Instant) {
        let (tokens, size, weak) = (entry.tokens.len(), entry.size(), entry.weak);
        match self.parked.insert(entry) {
            Ok(()) => {
                self.stats.parks += 1;
                let line = format!("park req={req_id} tokens={tokens} bytes={size} total_bytes={} entries={} ms={} weak={}", self.parked.total(), self.parked.len(), t0.elapsed().as_millis(), weak as u8);
                self.event(line);
            }
            // bigger than estimated; the live context is lost to the cap, and the cap holds
            Err(_) => self.skip(req_id, tokens, size, "too_big"),
        }
    }

    /// Park the live context without swapping anything in (it is about to be overwritten by a full prefill): snapshot at
    /// its end, a copy of its K/V, and its checkpoints, moved. Makes room first so the cap is never passed. The live
    /// context itself is not changed.
    fn park_live<C: EngineContext<Snapshot = S>>(&mut self, ctx: &mut C, req_id: &str, stale: bool) {
        let t0 = Instant::now();
        let Some(est) = self.parkable(ctx, req_id) else { return };
        let weak = self.live_weak(stale);
        let n = self.committed.len();
        // asked before the tip snapshot (about 164 MiB copied) is taken for a context that would be refused
        if !self.room_possible(est, weak) {
            self.skip(req_id, n, est, "would_evict");
            return;
        }
        let Some(tip) = self.tip(ctx, req_id, est) else { return };
        self.make_room(est, weak, req_id);
        match ctx.export_kv(n) {
            Ok(kv) => {
                let entry = Parked { tokens: self.committed.clone(), kv, tip, cks: std::mem::take(&mut self.cks), turns: self.live_turns, resumed: self.live_resumed, weak };
                self.insert_entry(req_id, entry, t0);
            }
            Err(_) => self.skip(req_id, n, est, "export_failed"),
        }
    }

    /// Make the parked context at `idx` the live one. It is taken out of the store first, so its bytes are free for the
    /// live context's entry; the live one is parked when it is worth it and its K/V is exchanged for the parked one's
    /// block by block (`exchange_kv`), then the snapshot at the parked context's end is restored: the K/V alone does not
    /// put the conv state and the window ring back. `at` is where the plan on it starts prefilling. The `swap` line is
    /// written once it has all succeeded.
    fn swap_in<C: EngineContext<Snapshot = S>>(&mut self, ctx: &mut C, idx: usize, at: usize, req: &[u32], req_id: &str) -> Result<(), CtxError> {
        let t0 = Instant::now();
        let (size, entry) = self.parked.take(idx).expect("the route names a held entry");
        let Parked { tokens, kv: mut in_kv, tip: in_tip, cks: in_cks, turns: in_turns, resumed: in_resumed, weak: in_weak } = entry;
        let (n_in, lcp) = (tokens.len(), common_prefix(&tokens, req));
        let live_n = self.committed.len();
        let weak = self.live_weak(false);
        let keep = match self.parkable(ctx, req_id) {
            Some(est) if !self.room_possible(est, weak) => {
                self.skip(req_id, live_n, est, "would_evict");
                None
            }
            Some(est) => self.tip(ctx, req_id, est).inspect(|_| {
                self.make_room(est, weak, req_id);
            }),
            None => None,
        };
        if let Err(e) = ctx.exchange_kv(&mut in_kv, if keep.is_some() { live_n } else { 0 }) {
            // All or nothing: the engine's K/V and the copy are as they were, so the parked context is still good and
            // goes back. The live context is forgotten, as after any engine failure.
            let _ = self.parked.insert(Parked { tokens, kv: in_kv, tip: in_tip, cks: in_cks, turns: in_turns, resumed: in_resumed, weak: in_weak });
            self.invalidate();
            return Err(e);
        }
        if let Some(tip) = keep {
            let entry = Parked { tokens: std::mem::take(&mut self.committed), kv: in_kv, tip, cks: std::mem::take(&mut self.cks), turns: self.live_turns, resumed: self.live_resumed, weak };
            self.insert_entry(req_id, entry, t0);
        }
        self.committed = tokens;
        self.cks = in_cks;
        self.live_turns = in_turns;
        self.live_resumed = true;
        if let Err(e) = ctx.restore(&in_tip) {
            self.invalidate();
            return Err(e);
        }
        self.stats.swaps += 1;
        let line = format!(
            "swap req={req_id} tokens={n_in} lcp={lcp} prefill={} bytes={size} total_bytes={} entries={} ms={}",
            req.len() - at,
            self.parked.total(),
            self.parked.len(),
            t0.elapsed().as_millis()
        );
        self.event(line);
        Ok(())
    }

    /// Lifecycle steps 1 and 2: drop what the request makes untrue, restore, prefill. Returns the position the
    /// prefill started at (the request length when there was none), the plan that was followed, whether the restore
    /// was the pinned head's, and how many tokens from the start were fed (fewer than the rest of the request only when
    /// `cancelled` stopped the prefill).
    fn apply<C: EngineContext<Snapshot = S>>(
        &mut self,
        ctx: &mut C,
        req_id: &str,
        req: &[u32],
        lcp: usize,
        head: usize,
        fit: &mut dyn FnMut(usize, usize) -> Result<(), ApiError>,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<(usize, Plan, bool, usize), PrepareError> {
        loop {
            let infos = self.infos_with_pin(&self.cks, self.pin_for(req));
            let p = plan(self.committed.len(), lcp, req.len(), &infos);
            // Where the context will be once the plan is applied, so what the guard counts is the suffix after it.
            let at = plan_start(p, req.len());
            fit(at, req.len() - at).map_err(PrepareError::Guard)?;
            let mut via_pin = false;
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
                    if let Some(i) = self.cks.iter().position(|c| c.pos == pos) {
                        if ctx.restore(&self.cks[i].snap).is_err() {
                            // All or nothing: the engine is as it was. Lose this checkpoint and plan again.
                            self.cks.remove(i);
                            continue;
                        }
                    } else {
                        // The pinned head: the context holds its K/V rows (`infos_with_pin`), and the recurrent state
                        // comes from the pin.
                        let pin = self.pin.as_ref().expect("a rollback to no checkpoint of the context is to the pin");
                        if ctx.restore(&pin.snap).is_err() {
                            let tokens = pin.tokens.len();
                            self.pin = None;
                            self.event(format!("pin_drop req={req_id} tokens={tokens} reason=restore_refused"));
                            continue;
                        }
                        via_pin = true;
                    }
                    // Recurrent state is now that of position `pos`; only now may the position go back to it.
                    ctx.truncate(pos);
                    // A checkpoint past `lcp` describes tokens the request does not have.
                    self.cks.retain(|c| c.pos <= lcp);
                    pos
                }
            };
            let fed = if start < req.len() { self.prefill_from(ctx, req_id, req, start, head, cancelled)? } else { 0 };
            return Ok((start, p, via_pin, fed));
        }
    }

    /// Prefill `req[start..]`. When that crosses the end of the request's head, and the pin does not already hold this
    /// head, it is done in two calls with a snapshot between them: the pin (module doc, "The pinned head"). A
    /// snapshot the engine cannot make leaves the pin as it was and the prefill goes on.
    /// Returns how many tokens of `req[start..]` were fed: all of them unless `cancelled` stopped the prefill at a chunk
    /// boundary. A prefill cancelled before the head's end takes no pin.
    fn prefill_from<C: EngineContext<Snapshot = S>>(
        &mut self,
        ctx: &mut C,
        req_id: &str,
        req: &[u32],
        start: usize,
        head: usize,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<usize, PrepareError> {
        let crosses = self.pin_on && head >= MIN_PIN_TOKENS && start < head && head <= req.len();
        if !crosses || self.pin.as_ref().is_some_and(|p| p.tokens == req[..head]) {
            return ctx.prefill_until(&req[start..], start, cancelled).map_err(PrepareError::Ctx);
        }
        let t0 = Instant::now();
        let fed = ctx.prefill_until(&req[start..head], start, cancelled).map_err(PrepareError::Ctx)?;
        if start + fed < head {
            return Ok(fed);
        }
        // The old pin stays until the new snapshot is made and checked: one the engine cannot make, or one at another
        // position, leaves it as it was. For that moment there are two (one more snapshot, about 164 MiB).
        if let Ok(snap) = ctx.snapshot() {
            if snap.pos() == head {
                let replaced = self.pin.as_ref().map_or(0, |p| p.tokens.len());
                let pin = Pin { tokens: req[..head].to_vec(), snap };
                let bytes = pin.bytes();
                self.pin = Some(pin);
                self.stats.pins += 1;
                self.event(format!("pin req={req_id} tokens={head} bytes={bytes} replaced={replaced} ms={}", t0.elapsed().as_millis()));
            }
        }
        if head < req.len() {
            let rest = ctx.prefill_until(&req[head..], head, cancelled).map_err(PrepareError::Ctx)?;
            return Ok(head - start + rest);
        }
        Ok(head - start)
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

    // Bead und7 (upstream PR #2): a one-token suffix reaches `EngineContext::prefill` as a one-token prefill, on both
    // paths that can produce one. The real-engine check that its logits equal a cold prefill's is
    // `tests/openai_one_token_suffix.rs`.
    #[test]
    fn an_append_of_exactly_one_token_is_a_one_token_prefill() {
        let mut r = Rig::new();
        let p = seq(100, 10);
        let g = seq(200, 5);
        r.turn("1", &p, &g);
        r.ctx.clear_calls();
        let rep = r.turn("2", &cat(&[&p, &g, &[300]]), &[]);
        assert_eq!((rep.prefilled_tokens, rep.rollback, rep.full_reprefill), (1, None, false));
        assert_eq!(r.non_snapshot_calls(), vec![CtxCall::Prefill { from: 15, len: 1 }]);
    }

    #[test]
    fn a_restore_with_exactly_one_token_left_is_a_one_token_prefill() {
        let mut r = Rig::new();
        let p = seq(100, 10);
        let g = seq(200, 5);
        r.turn("1", &p, &g);
        // Diverges inside the generation, and the request ends one token after the prompt checkpoint (10).
        let req = cat(&[&p, &[999]]);
        r.ctx.clear_calls();
        let rep = r.turn("2", &req, &[]);
        assert_eq!((rep.prefilled_tokens, rep.rollback, rep.full_reprefill), (1, Some(5), false));
        assert_eq!(r.non_snapshot_calls(), vec![CtxCall::Restore { pos: 10 }, CtxCall::Truncate(10), CtxCall::Prefill { from: 10, len: 1 }]);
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
                Err(PrepareError::Cancelled(_)) => unreachable!("this composition never cancels"),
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

/// Parked contexts (gj36.3.1): the swap, the LRU and the park/swap/evict lines, against `FakeContext`. Sizes are
/// small and exact: 10 bytes of K/V a token, 4 of token list and 100 a snapshot, so an entry is
/// `14 * tokens + 100 * snapshots`.
#[cfg(test)]
mod parked_tests {
    use super::*;
    use crate::openai::engine_api::{CtxCall, FakeContext, FakeSnapshot};
    use crate::openai::parked::MIN_PARK_TOKENS;
    use std::cell::RefCell;
    use std::rc::Rc;

    const KV: usize = 10;
    const SNAP: usize = 100;

    /// One conversation: every turn's prompt is the whole history plus fresh user tokens, as a client resends it.
    struct Conv {
        id: u32,
        history: Vec<u32>,
        next: u32,
    }

    impl Conv {
        /// A conversation whose first prompt is `first` tokens, all of them its own.
        fn new(id: u32) -> Conv {
            Conv { id, history: Vec::new(), next: 0 }
        }

        fn fresh(&mut self, n: usize) -> Vec<u32> {
            let v: Vec<u32> = (0..n as u32).map(|i| self.id * 1_000_000 + self.next + i).collect();
            self.next += n as u32;
            v
        }

        /// The next request: the history, then `user` new tokens.
        fn request(&mut self, user: usize) -> Vec<u32> {
            let mut r = self.history.clone();
            r.extend(self.fresh(user));
            r
        }
    }

    struct Rig {
        ctx: FakeContext,
        cache: PrefixCache<FakeSnapshot>,
        events: Rc<RefCell<Vec<String>>>,
        next_req: u32,
    }

    impl Rig {
        fn new(cap: usize) -> Rig {
            let events = Rc::new(RefCell::new(Vec::new()));
            let sink = events.clone();
            Rig {
                ctx: FakeContext::new().with_sizes(KV, SNAP),
                cache: PrefixCache::new(|_| {}).with_parking(cap, move |l| sink.borrow_mut().push(l.to_string())),
                events,
                next_req: 0,
            }
        }

        /// One request of `c` with `user` new tokens and `gen` generated ones. Checks what every path must: the
        /// context holds exactly the request, its recurrent state is coherent, and it produces the first token a
        /// fresh context would.
        fn turn(&mut self, c: &mut Conv, user: usize, gen: usize) -> PrefixReport {
            let req = c.request(user);
            self.turn_with(c, req, gen)
        }

        fn turn_with(&mut self, c: &mut Conv, req: Vec<u32>, gen: usize) -> PrefixReport {
            self.next_req += 1;
            let id = self.next_req.to_string();
            let r = self.cache.prepare(&mut self.ctx, &id, &req).expect("prepare");
            assert_eq!(self.ctx.kv(), &req[..], "after prepare the context holds the request");
            assert!(self.ctx.coherent(), "the recurrent state is the state of the K/V: {r:?}");
            assert_eq!(self.ctx.first_token(), Ok(FakeContext::expected_first_token(&req)), "first token after {r:?}");
            let g = c.fresh(gen);
            self.ctx.step(&g);
            self.cache.finish(&g, req.len() + g.len()).expect("finish");
            c.history = req;
            c.history.extend(g);
            r
        }

        /// `turn_with` for a request whose first `head` tokens are the head of its prompt (the tool declaration).
        fn turn_headed(&mut self, c: &mut Conv, req: Vec<u32>, gen: usize, head: usize) -> PrefixReport {
            self.next_req += 1;
            let id = self.next_req.to_string();
            let r = self.cache.prepare_headed(&mut self.ctx, &id, &req, head).expect("prepare");
            assert_eq!(self.ctx.kv(), &req[..], "after prepare the context holds the request");
            assert!(self.ctx.coherent(), "{r:?}");
            let g = c.fresh(gen);
            self.ctx.step(&g);
            self.cache.finish(&g, req.len() + g.len()).expect("finish");
            c.history = req;
            c.history.extend(g);
            r
        }

        fn events(&self) -> Vec<String> {
            self.events.borrow().clone()
        }

        fn events_of(&self, kind: &str) -> Vec<String> {
            self.events().into_iter().filter(|l| l.starts_with(&format!("{kind} "))).collect()
        }
    }

    /// `key=value` of an event line.
    fn field(line: &str, key: &str) -> usize {
        line.split(' ').find_map(|t| t.strip_prefix(&format!("{key}="))).unwrap_or_else(|| panic!("no {key} in {line:?}")).parse().unwrap_or_else(|_| panic!("{key} in {line:?}"))
    }

    fn text(line: &str, key: &str) -> String {
        line.split(' ').find_map(|t| t.strip_prefix(&format!("{key}="))).unwrap_or_else(|| panic!("no {key} in {line:?}")).to_string()
    }

    const FIRST: usize = 3000;
    const USER: usize = 200;
    const GEN: usize = 50;
    /// An entry for a context of `n` tokens with `snaps` snapshots (the tip and the checkpoints).
    fn entry_bytes(n: usize, snaps: usize) -> usize {
        n * (KV + std::mem::size_of::<u32>()) + snaps * SNAP
    }

    #[test]
    fn two_alternating_conversations_prefill_only_their_new_suffix_after_the_first_request() {
        let mut rig = Rig::new(1 << 20);
        let (mut a, mut b) = (Conv::new(1), Conv::new(2));
        let a1 = rig.turn(&mut a, FIRST, GEN);
        assert_eq!((a1.prefilled_tokens, a1.full_reprefill), (FIRST, false), "the very first request is cold");
        let b1 = rig.turn(&mut b, FIRST, GEN);
        assert!(b1.full_reprefill && b1.prefilled_tokens == FIRST, "a conversation's first request is a full prefill");
        assert!(!a1.swapped && !b1.swapped, "parking a context is not swapping one in");
        for round in 0..4 {
            for c in [&mut a, &mut b] {
                let r = rig.turn(c, USER, GEN);
                assert_eq!(r.prefilled_tokens, USER, "round {round}, conversation {}: only the new suffix is prefilled", c.id);
                assert!(!r.full_reprefill && r.rollback.is_none() && !r.restore_exact, "round {round}: {r:?}");
                assert_eq!(r.committed, r.lcp, "an append to the swapped-in context");
                assert!(r.swapped, "the report says this request swapped a context in: {r:?}");
            }
        }
        let s = rig.cache.stats();
        assert_eq!((s.swaps, s.full_reprefills), (8, 1), "{s:?}: eight switches, the only full re-prefill is B's first request");
        assert_eq!(rig.cache.parked_tokens().len(), 1, "one parked: the other conversation");
    }

    #[test]
    fn a_swap_restores_the_snapshot_at_the_parked_contexts_end() {
        // `Rig::turn` fails on an incoherent state or a wrong first token; this one adds the call order.
        let mut rig = Rig::new(1 << 20);
        let (mut a, mut b) = (Conv::new(1), Conv::new(2));
        rig.turn(&mut a, FIRST, GEN);
        rig.turn(&mut b, FIRST, GEN);
        let a_len = a.history.len();
        rig.ctx.clear_calls();
        rig.turn(&mut a, USER, GEN);
        let calls = rig.ctx.calls().to_vec();
        let ex = calls.iter().position(|c| matches!(c, CtxCall::Exchange { .. })).expect("an exchange");
        assert_eq!(calls[ex], CtxCall::Exchange { live_n: b.history.len(), n: a_len });
        assert!(calls[ex + 1..].contains(&CtxCall::Restore { pos: a_len }), "restore at the parked end after the exchange: {calls:?}");
        assert_eq!(calls.iter().filter(|c| matches!(c, CtxCall::Reset)).count(), 0);
    }

    #[test]
    fn a_third_conversation_evicts_the_least_recently_parked_and_that_one_pays_a_full_prefill() {
        // room for two entries of 3,0xx to 3,5xx tokens (43 to 49 KB each) and not for three
        let cap = 100_000;
        let mut rig = Rig::new(cap);
        let (mut a, mut b, mut c, mut d) = (Conv::new(1), Conv::new(2), Conv::new(3), Conv::new(4));
        // different sizes tell the entries apart
        rig.turn(&mut a, FIRST, GEN);
        rig.turn(&mut b, FIRST + 100, GEN);
        rig.turn(&mut c, FIRST + 200, GEN);
        assert_eq!(rig.cache.parked_tokens(), vec![FIRST + GEN, FIRST + 100 + GEN], "A and B parked, oldest first");
        rig.turn(&mut d, FIRST + 300, GEN);
        assert_eq!(rig.cache.parked_tokens(), vec![FIRST + 100 + GEN, FIRST + 200 + GEN], "D's arrival parked C and pushed out A, the oldest");
        let ev = rig.events_of("evict");
        assert_eq!(ev.len(), 1, "{:?}", rig.events());
        assert_eq!(field(&ev[0], "tokens"), FIRST + GEN);
        // C and B are still there: they swap in and prefill only their suffix
        let rc = rig.turn(&mut c, USER, GEN);
        assert_eq!(rc.prefilled_tokens, USER);
        let rb = rig.turn(&mut b, USER, GEN);
        assert_eq!(rb.prefilled_tokens, USER);
        // A was evicted: its next request is a full prefill of everything
        let ra = rig.turn(&mut a, USER, GEN);
        assert!(ra.full_reprefill, "{ra:?}");
        assert_eq!(ra.prefilled_tokens, FIRST + GEN + USER);
        assert_eq!(rig.cache.stats().evictions, 2, "A, then D (the oldest) when B was parked for A's return: {:?}", rig.events());
    }

    #[test]
    fn the_byte_cap_is_never_exceeded_and_an_entry_larger_than_the_cap_is_not_parked() {
        let cap = 150_000;
        let mut rig = Rig::new(cap);
        let mut convs: Vec<Conv> = (1..=5).map(Conv::new).collect();
        // the sizes: 4 conversations of 3-4K tokens (about 43-56 KB each) and a 12,000-token one (169 KB, over the cap)
        let first = [3000, 3300, 12000, 3600, 4000];
        let mut seen_peak = 0;
        // a fixed interleaving, every conversation more than once
        let order = [0, 1, 2, 3, 4, 0, 2, 1, 3, 4, 2, 0, 1, 1, 4, 3, 2, 0];
        let mut started = [false; 5];
        for &i in &order {
            let user = if started[i] { USER } else { first[i] };
            started[i] = true;
            rig.turn(&mut convs[i], user, GEN);
            assert!(rig.cache.parked_bytes() <= cap, "after request {}: {} bytes parked", rig.next_req, rig.cache.parked_bytes());
            seen_peak = seen_peak.max(rig.cache.parked_bytes());
        }
        assert!(seen_peak > cap / 2, "the run actually fills the store: peak {seen_peak}");
        let s = rig.cache.stats();
        assert!(s.evictions > 0 && s.swaps > 0 && s.park_skips > 0, "{s:?}");
        let skips = rig.events_of("park_skip");
        assert!(skips.iter().any(|l| text(l, "reason") == "too_big" && field(l, "cap") == cap && field(l, "bytes") > cap), "{skips:?}");
        // every line's total is within the cap
        for l in rig.events() {
            if let Some(t) = l.split(' ').find_map(|t| t.strip_prefix("total_bytes=")) {
                assert!(t.parse::<usize>().unwrap() <= cap, "{l}");
            }
        }
    }

    #[test]
    fn the_parked_context_with_the_longest_shared_prefix_is_the_one_swapped_in() {
        let mut rig = Rig::new(1 << 20);
        let (mut p, mut q, mut live) = (Conv::new(1), Conv::new(2), Conv::new(3));
        // P and Q start from the same 2,500-token head and then go their own ways
        let head: Vec<u32> = (0..2500).map(|i| 9_000_000 + i).collect();
        let mut with_head = |c: &mut Conv, rig: &mut Rig, tail: usize| {
            let mut req = head.clone();
            req.extend(c.fresh(tail));
            rig.turn_with(c, req, GEN)
        };
        with_head(&mut p, &mut rig, 600);
        with_head(&mut q, &mut rig, 700);
        rig.turn(&mut live, FIRST, GEN); // parks Q (P was parked when Q arrived)
        assert_eq!(rig.cache.parked_tokens().len(), 2);
        // a request that continues Q: Q shares everything, P only the head, the live one nothing
        let r = rig.turn(&mut q, USER, GEN);
        assert_eq!(r.prefilled_tokens, USER);
        let sw = rig.events_of("swap");
        let last = sw.last().unwrap();
        assert_eq!(field(last, "tokens"), q.history.len() - USER - GEN, "Q's context, not P's: {last}");
        assert_eq!(field(last, "lcp"), q.history.len() - USER - GEN);
        // P is still parked, and so is the live context that gave way
        assert!(rig.cache.parked_tokens().contains(&(2500 + 600 + GEN)));
    }

    #[test]
    fn a_parked_context_is_not_swapped_in_when_the_live_one_does_at_least_as_well() {
        let mut rig = Rig::new(1 << 20);
        let (mut a, mut b) = (Conv::new(1), Conv::new(2));
        rig.turn(&mut a, FIRST, GEN);
        rig.turn(&mut b, FIRST, GEN); // A parked, B live
        let swaps = rig.cache.stats().swaps;
        // the request continues B: the live one is an append, A (parked) shares nothing
        let r = rig.turn(&mut b, USER, GEN);
        assert_eq!(r.prefilled_tokens, USER);
        assert_eq!(rig.cache.stats().swaps, swaps, "no swap");
        assert!(!rig.ctx.calls().iter().rev().take(6).any(|c| matches!(c, CtxCall::Exchange { .. })));
        // a tie: the live context and a parked one share the same 2,500-token head with the request and neither has a
        // checkpoint inside it, so both would prefill the same: no swap, and nothing is lost
        let head: Vec<u32> = (0..2500).map(|i| 8_000_000 + i).collect();
        let (mut x, mut y, mut z) = (Conv::new(5), Conv::new(6), Conv::new(7));
        let mut with_head = |c: &mut Conv, rig: &mut Rig, tail: usize| {
            let mut req = head.clone();
            req.extend(c.fresh(tail));
            rig.turn_with(c, req, GEN)
        };
        with_head(&mut x, &mut rig, 500);
        with_head(&mut y, &mut rig, 500); // X parked, Y live
        let swaps = rig.cache.stats().swaps;
        let r = with_head(&mut z, &mut rig, 500);
        assert!(r.full_reprefill && r.prefilled_tokens == 3000, "{r:?}");
        assert_eq!(rig.cache.stats().swaps, swaps, "equal cost is not a reason to copy");
    }

    #[test]
    fn a_new_conversation_that_shares_only_a_head_with_a_parked_one_still_pays_a_full_prefill() {
        // The measured case of G1d: a new qwen-code session shares its tools with the cache but has no checkpoint
        // inside that head. A parked context does not help (the conv state at the end of the head is nowhere), only a
        // snapshot at the head does (the pin, bead eza3, off in this rig). This is the limit without it.
        let mut rig = Rig::new(1 << 20);
        let head: Vec<u32> = (0..2500).map(|i| 7_000_000 + i).collect();
        let (mut a, mut b) = (Conv::new(1), Conv::new(2));
        let mut with_head = |c: &mut Conv, rig: &mut Rig, tail: usize| {
            let mut req = head.clone();
            req.extend(c.fresh(tail));
            rig.turn_with(c, req, GEN)
        };
        with_head(&mut a, &mut rig, 800);
        let r = with_head(&mut b, &mut rig, 800);
        assert!(r.full_reprefill, "{r:?}");
        assert_eq!(r.prefilled_tokens, 3300, "all of it, though 2,500 tokens are shared");
        assert_eq!(r.lcp, 2500);
        // but the interleaved return of A costs its suffix only
        let r = rig.turn(&mut a, USER, GEN);
        assert_eq!(r.prefilled_tokens, USER);
    }

    #[test]
    fn a_short_context_is_not_parked_so_side_requests_do_not_push_out_a_main_conversation() {
        let mut rig = Rig::new(1 << 20);
        let (mut main, mut side) = (Conv::new(1), Conv::new(2));
        rig.turn(&mut main, FIRST, GEN);
        rig.turn(&mut side, 500, 20); // a title, a recap: short, unrelated; the main context is parked
        assert_eq!(rig.cache.parked_tokens(), vec![FIRST + GEN]);
        let r = rig.turn(&mut main, USER, GEN);
        assert_eq!(r.prefilled_tokens, USER, "the main conversation comes back for its suffix");
        assert!(rig.cache.parked_tokens().is_empty(), "the side context was not kept: {:?}", rig.cache.parked_tokens());
        let skips = rig.events_of("park_skip");
        assert_eq!(skips.len(), 1, "{:?}", rig.events());
        assert_eq!((text(&skips[0], "reason"), field(&skips[0], "tokens")), ("short".to_string(), 520));
        assert_eq!(rig.cache.stats().park_skips, 1);
        assert!(520 < MIN_PARK_TOKENS);
    }


    // ---- weak parked contexts (bead 2k83) ----
    //
    // The main client's conversations all begin with one tool declaration (`MAIN_HEAD`, 2,500 tokens), which the rig
    // pins; a side agent has tools of its own and does not.

    const MAIN_HEAD: usize = 2500;

    /// A conversation served `turns` times (the first is `first` tokens, each later one USER new tokens).
    fn served(rig: &mut Rig, c: &mut Conv, first: usize, turns: usize) {
        rig.turn(c, first, GEN);
        for _ in 1..turns {
            rig.turn(c, USER, GEN);
        }
    }

    fn main_head() -> Vec<u32> {
        (0..MAIN_HEAD as u32).map(|i| 4_000_000 + i).collect()
    }

    /// A rig that pins the head of the first request it serves (`MAIN_HEAD` tokens).
    fn pinned_rig(cap: usize) -> Rig {
        let mut rig = Rig::new(cap);
        let sink = rig.events.clone();
        rig.cache = PrefixCache::new(|_| {}).with_parking(cap, move |l| sink.borrow_mut().push(l.to_string())).with_pin(true);
        rig
    }

    /// One request of a main conversation: the shared head, then the conversation's own tokens.
    fn main_turn(rig: &mut Rig, c: &mut Conv, user: usize) -> PrefixReport {
        let req = if c.history.is_empty() { [main_head(), c.fresh(user)].concat() } else { c.request(user) };
        rig.turn_headed(c, req, GEN, MAIN_HEAD)
    }

    fn main_served(rig: &mut Rig, c: &mut Conv, first: usize, turns: usize) {
        main_turn(rig, c, first);
        for _ in 1..turns {
            main_turn(rig, c, USER);
        }
    }

    #[test]
    fn a_side_request_does_not_push_a_second_main_conversation_out_of_the_store() {
        // Two mains of about 4,050 tokens fit with a little spare; a 5,500-token side request does not fit beside
        // them. It arrives while main B is live, sets B aside (room for both), and when main A returns the side
        // context would have to evict B to be parked: it is not (z7dk's two-mains-plus-a-side-request case).
        let mut rig = pinned_rig(2 * entry_bytes(4100, 3) + 100);
        let (mut a, mut b, mut side) = (Conv::new(1), Conv::new(2), Conv::new(3));
        main_served(&mut rig, &mut a, 1000, 3);
        main_served(&mut rig, &mut b, 1000, 3);
        assert_eq!(rig.cache.parked_tokens().len(), 1);
        let evictions = rig.cache.stats().evictions;
        let s = rig.turn(&mut side, 5500, 20);
        assert!(s.full_reprefill, "{s:?}");
        assert_eq!(rig.cache.parked_weak(), vec![false, false], "both mains are strong");
        assert_eq!(rig.cache.parked_tokens().len(), 2);
        // A comes back for its suffix; the live side context cannot be parked without evicting B
        rig.ctx.clear_calls();
        let r = rig.turn(&mut a, USER, GEN);
        assert_eq!(r.prefilled_tokens, USER, "{r:?}");
        let skips = rig.events_of("park_skip");
        let last = skips.last().expect("the side context was skipped");
        assert_eq!((text(last, "reason"), field(last, "tokens")), ("would_evict".to_string(), 5520), "{:?}", rig.events());
        assert_eq!(rig.cache.stats().evictions, evictions, "nothing was evicted: {:?}", rig.events());
        // the refusal came before the tip snapshot (about 164 MiB on the real engine) was taken for the swap
        let calls = rig.ctx.calls().to_vec();
        let ex = calls.iter().position(|c| matches!(c, CtxCall::Exchange { .. })).expect("the swap exchanged");
        assert!(!calls[..ex].contains(&CtxCall::Snapshot), "a tip snapshot was taken for a context that was then refused: {calls:?}");
        // B is still there and returns for its suffix, not a full re-prefill
        let r = rig.turn(&mut b, USER, GEN);
        assert_eq!(r.prefilled_tokens, USER, "B was kept: {r:?}");
        assert!(!r.full_reprefill);
    }

    #[test]
    fn a_multi_turn_side_agent_with_tools_of_its_own_is_weak_and_does_not_evict_a_main() {
        // a forked agent runs several turns, so "served twice or more" is not enough; what it lacks is the main
        // client's tool declaration, and it never alternated with anything
        let mut rig = pinned_rig(2 * entry_bytes(4100, 3) + 100);
        let (mut a, mut b, mut fork) = (Conv::new(1), Conv::new(2), Conv::new(3));
        main_served(&mut rig, &mut a, 1000, 3);
        main_served(&mut rig, &mut b, 1000, 3);
        served(&mut rig, &mut fork, 5200, 4); // B is set aside; the fork has no head in common with them
        assert_eq!(rig.cache.parked_weak(), vec![false, false]);
        let evictions = rig.cache.stats().evictions;
        let r = main_turn(&mut rig, &mut a, USER);
        assert_eq!(r.prefilled_tokens, USER, "{r:?}");
        let skips = rig.events_of("park_skip");
        assert_eq!(text(skips.last().expect("the fork's context was skipped"), "reason"), "would_evict", "{:?}", rig.events());
        assert_eq!(rig.cache.stats().evictions, evictions, "{:?}", rig.events());
        let r = main_turn(&mut rig, &mut b, USER);
        assert_eq!(r.prefilled_tokens, USER, "B was kept: {r:?}");
    }

    #[test]
    fn a_conversation_that_has_alternated_is_strong_without_a_pin() {
        // no pinned head to compare with (the pin is off): a context that was swapped back in has been seen to
        // alternate and is strong from then on, a one-way multi-turn context is not
        let mut rig = Rig::new(1 << 22);
        let (mut a, mut b, mut c) = (Conv::new(1), Conv::new(2), Conv::new(3));
        served(&mut rig, &mut a, FIRST, 3);
        served(&mut rig, &mut b, FIRST, 3); // A parked: served 3 times, never resumed
        assert_eq!(rig.cache.parked_weak(), vec![true], "unproven, and no pin to show it belongs to the main client");
        rig.turn(&mut a, USER, GEN); // A resumed, B parked
        rig.turn(&mut c, FIRST, GEN); // A parked again, now resumed
        assert_eq!(rig.cache.parked_weak(), vec![true, false], "B (never resumed) weak, A strong");
    }

    #[test]
    fn a_swapped_in_context_keeps_the_turns_it_had() {
        let mut rig = Rig::new(1 << 22);
        let (mut x, mut y, mut z) = (Conv::new(1), Conv::new(2), Conv::new(3));
        served(&mut rig, &mut x, FIRST, 5);
        rig.turn(&mut y, FIRST, GEN); // X parked with 5 turns
        rig.turn(&mut x, USER, GEN); // X swapped in (Y parked with 1), served a 6th time
        rig.turn(&mut z, FIRST, GEN); // X parked again
        assert_eq!(rig.cache.parked_turns(), vec![1, 6], "Y once, X six times: the turns went through the swap");
    }

    #[test]
    fn a_context_served_once_is_parked_weak_and_goes_first_when_room_is_needed() {
        // no pin: strength comes from having alternated. Z and M alternate, so both are strong; W is a side request.
        let mut rig = Rig::new(2 * entry_bytes(4100, 3) + 100);
        let (mut m, mut z, mut w, mut y) = (Conv::new(1), Conv::new(2), Conv::new(3), Conv::new(4));
        served(&mut rig, &mut m, FIRST, 3);
        served(&mut rig, &mut z, FIRST, 3); // M parked
        rig.turn(&mut m, USER, GEN); // M swapped in, Z parked
        rig.turn(&mut z, USER, GEN); // Z swapped in, M parked: both have alternated
        rig.turn(&mut w, FIRST + 700, GEN); // Z parked (strong); W live, served once
        rig.turn(&mut m, USER, GEN); // M swapped in; W parked, weak and newer than Z
        assert_eq!(rig.cache.parked_weak(), vec![false, true], "Z strong and older, W weak and newer: {:?}", rig.events());
        let (z_len, w_len) = (z.history.len(), w.history.len());
        assert_eq!(rig.cache.parked_tokens(), vec![z_len, w_len]);
        // Y arrives: M (strong) is parked and needs room: W goes, though Z is older
        rig.turn(&mut y, FIRST, GEN);
        let ev = rig.events_of("evict");
        assert_eq!(ev.len(), 1, "{:?}", rig.events());
        assert_eq!((field(&ev[0], "tokens"), field(&ev[0], "weak")), (w_len, 1), "the weak entry was evicted, not the older strong one");
        assert_eq!(rig.cache.parked_weak(), vec![false, false]);
        let r = rig.turn(&mut z, USER, GEN);
        assert_eq!(r.prefilled_tokens, USER, "Z is still there: {r:?}");
    }

    #[test]
    fn a_weak_context_may_evict_weak_ones_to_get_in() {
        // single-turn conversations only: the plain LRU order is what the earlier tests relied on, and a weak context
        // evicts the oldest weak one
        let mut rig = Rig::new(110_000);
        let (mut a, mut b, mut c, mut d) = (Conv::new(1), Conv::new(2), Conv::new(3), Conv::new(4));
        rig.turn(&mut a, FIRST, GEN);
        rig.turn(&mut b, FIRST + 100, GEN);
        rig.turn(&mut c, FIRST + 200, GEN);
        assert_eq!(rig.cache.parked_weak(), vec![true, true]);
        rig.turn(&mut d, FIRST + 300, GEN);
        assert_eq!(rig.cache.parked_tokens(), vec![FIRST + 100 + GEN, FIRST + 200 + GEN], "A, the oldest weak one, made room for C");
        assert!(rig.events_of("park").iter().all(|l| text(l, "weak") == "1"), "park lines say weak: {:?}", rig.events());
    }

    fn headed_request(head: &[u32], system: &[u32], rest: Vec<u32>) -> Vec<u32> {
        [head, system, &rest[..]].concat()
    }

    /// A main conversation whose prompt is the shared head, a 1,500-token system message of its own (or shared with
    /// a sibling session in the same directory when `system` is), and `first` tokens of its own.
    fn rewrite_scene(rig: &mut Rig, c: &mut Conv, system: &[u32], first: usize, turns: usize) {
        let rest = c.fresh(first);
        rig.turn_headed(c, headed_request(&main_head(), system, rest), GEN, MAIN_HEAD);
        for _ in 1..turns {
            let mut req = c.history.clone();
            req.extend(c.fresh(USER));
            rig.turn_headed(c, req, GEN, MAIN_HEAD);
        }
    }

    fn system_of(tag: u32) -> Vec<u32> {
        (0..1500).map(|i| 6_000_000 + tag * 100_000 + i).collect()
    }

    #[test]
    fn a_full_that_shares_the_system_message_with_the_live_context_parks_it_weak() {
        // A rewrites its early history (a compression): its new prompt keeps the tool declaration and the system
        // message and replaces what followed. The pre-rewrite context will not match again.
        let mut rig = pinned_rig(2 * entry_bytes(5600, 3) + 100);
        let (mut a, mut b) = (Conv::new(1), Conv::new(2));
        rewrite_scene(&mut rig, &mut b, &system_of(2), 1000, 3);
        rewrite_scene(&mut rig, &mut a, &system_of(1), 1000, 3); // B parked
        assert_eq!(rig.cache.parked_weak(), vec![false], "B strong: a main, a different system message");
        let stale_len = a.history.len();
        let rest = a.fresh(400);
        let r = rig.turn_headed(&mut a, headed_request(&main_head(), &system_of(1), rest), GEN, MAIN_HEAD);
        assert!(r.lcp == MAIN_HEAD + 1500, "the rewrite shares the head and the system message: {r:?}");
        assert_eq!(rig.cache.parked_weak(), vec![false, true], "B strong, the stale A weak");
        assert_eq!(rig.cache.parked_tokens()[1], stale_len);
        // the rewritten A goes on; a new conversation C arrives; the stale context, not B, makes the room
        let mut req = a.history.clone();
        req.extend(a.fresh(USER));
        rig.turn_headed(&mut a, req, GEN, MAIN_HEAD);
        let mut c = Conv::new(3);
        let rest = c.fresh(1000);
        rig.turn_headed(&mut c, headed_request(&main_head(), &system_of(3), rest), GEN, MAIN_HEAD);
        let ev = rig.events_of("evict");
        assert_eq!(ev.len(), 1, "{:?}", rig.events());
        assert_eq!(field(&ev[0], "tokens"), stale_len, "the stale context was evicted");
        assert_eq!(rig.cache.parked_weak(), vec![false, false], "B and the rewritten A");
        assert!(rig.cache.parked_tokens().contains(&b.history.len()), "B is still parked: {:?}", rig.cache.parked_tokens());
    }

    #[test]
    fn a_stale_context_does_not_evict_a_main_conversation_to_be_parked() {
        // room for one main conversation and not two
        let mut rig = pinned_rig(entry_bytes(5600, 3) + 100);
        let (mut a, mut b) = (Conv::new(1), Conv::new(2));
        rewrite_scene(&mut rig, &mut b, &system_of(2), 1000, 3);
        rewrite_scene(&mut rig, &mut a, &system_of(1), 1000, 3); // B parked
        let rest = a.fresh(400);
        rig.turn_headed(&mut a, headed_request(&main_head(), &system_of(1), rest), GEN, MAIN_HEAD); // the rewrite
        let skips = rig.events_of("park_skip");
        assert_eq!(text(skips.last().expect("the stale context was skipped"), "reason"), "would_evict", "{:?}", rig.events());
        assert_eq!(rig.cache.stats().evictions, 0);
        assert_eq!(rig.cache.parked_weak(), vec![false], "B alone");
    }

    #[test]
    fn a_new_conversation_that_shares_only_the_head_and_the_opening_of_the_system_message_is_not_a_stale_one() {
        // two sessions in different directories share the tool declaration and about 450 tokens of the system message
        // (measured, tests/openai_tokenize.rs): the live main is parked strong
        let opening: Vec<u32> = (0..450).map(|i| 6_050_000 + i).collect();
        let mut rig = pinned_rig(1 << 22);
        let (mut a, mut b) = (Conv::new(1), Conv::new(2));
        let sys = |c: &mut Conv| [&opening[..], &c.fresh(1000)[..]].concat();
        let (sa, sb) = (sys(&mut a), sys(&mut b));
        rewrite_scene(&mut rig, &mut a, &sa, 500, 3);
        let rest = b.fresh(500);
        let r = rig.turn_headed(&mut b, headed_request(&main_head(), &sb, rest), GEN, MAIN_HEAD);
        assert!(r.lcp == MAIN_HEAD + 450, "{r:?}");
        assert_eq!(rig.cache.parked_weak(), vec![false], "A is a main conversation, not a stale copy");
    }

    // ---- cancelling a prefill between chunks (bead ri8y) ----

    /// A rig whose context prefills in chunks of 1,000 tokens.
    fn chunked_rig(cap: usize) -> Rig {
        let mut rig = Rig::new(cap);
        rig.ctx = FakeContext::new().with_sizes(KV, SNAP).with_prefill_chunk(1000);
        rig
    }

    /// `prepare` with a cancel check that turns true at its `after + 1`th call: `after` chunks are fed.
    fn prepare_cancelling(rig: &mut Rig, req: &[u32], head: usize, after: usize) -> Result<PrefixReport, PrepareError> {
        let asked = std::cell::Cell::new(0);
        rig.next_req += 1;
        let id = rig.next_req.to_string();
        rig.cache.prepare_cancellable(&mut rig.ctx, &id, req, head, &mut |_, _| Ok(()), &|| {
            asked.set(asked.get() + 1);
            asked.get() > after
        })
    }

    fn cancelled(r: Result<PrefixReport, PrepareError>) -> PrefixReport {
        match r {
            Err(PrepareError::Cancelled(rep)) => rep,
            other => panic!("expected a cancelled prefill, got {other:?}"),
        }
    }

    #[test]
    fn a_cold_prefill_cancelled_between_chunks_leaves_the_context_at_the_last_chunk_and_a_retry_appends_the_rest() {
        let mut rig = chunked_rig(1 << 20);
        let mut c = Conv::new(1);
        let req = c.request(5500);
        let rep = cancelled(prepare_cancelling(&mut rig, &req, 0, 3));
        assert_eq!((rep.prefilled_tokens, rep.prompt_tokens), (3000, 5500), "{rep:?}");
        assert_eq!(rig.cache.committed(), &req[..3000]);
        // a cancelled prefill is not a served turn: it counts apart and moves no request or plan counter
        let st = rig.cache.stats();
        assert_eq!((st.cancelled_prefills, st.requests, st.cold_starts, st.full_reprefills), (1, 0, 0, 0), "{st:?}");
        assert_eq!(rep.cached_after_cancel(rig.cache.committed().len()), 0, "everything held was fed by this request");
        assert_eq!(rig.ctx.kv(), &req[..3000], "the engine holds the same tokens");
        assert!(rig.ctx.coherent());
        assert!(rig.cache.checkpoints().is_empty(), "no snapshot in the middle of a prompt");
        assert_eq!(rig.ctx.calls().iter().filter(|c| matches!(c, CtxCall::Prefill { .. })).count(), 3, "it stopped at the chunk, it did not prefill on");
        // nothing is outstanding: the next request is not treated as an unfinished one
        let r = rig.turn_with(&mut c, req.clone(), GEN);
        assert_eq!((r.committed, r.lcp, r.prefilled_tokens), (3000, 3000, 2500), "an append of the rest: {r:?}");
        assert!(!r.full_reprefill && r.rollback.is_none());
        // the retry is the served turn: counted once
        let st = rig.cache.stats();
        assert_eq!((st.cancelled_prefills, st.requests, st.cold_starts), (1, 1, 0), "{st:?}");
    }

    #[test]
    fn a_prefill_cancelled_before_its_first_chunk_feeds_nothing() {
        let mut rig = chunked_rig(1 << 20);
        let mut c = Conv::new(1);
        let req = c.request(2500);
        let rep = cancelled(prepare_cancelling(&mut rig, &req, 0, 0));
        assert_eq!(rep.prefilled_tokens, 0);
        assert!(rig.cache.committed().is_empty() && rig.ctx.kv().is_empty());
        let r = rig.turn_with(&mut c, req, GEN);
        assert_eq!(r.prefilled_tokens, 2500);
    }

    #[test]
    fn a_cancelled_append_keeps_what_the_conversation_held_and_what_was_fed() {
        let mut rig = chunked_rig(1 << 20);
        let mut c = Conv::new(1);
        rig.turn(&mut c, 2500, GEN);
        let held = c.history.clone();
        let req = c.request(4000);
        let rep = cancelled(prepare_cancelling(&mut rig, &req, 0, 2));
        assert_eq!((rep.committed, rep.lcp, rep.prefilled_tokens), (held.len(), held.len(), 2000), "{rep:?}");
        assert_eq!(rig.cache.committed(), &req[..held.len() + 2000]);
        // what the summary calls cached is what the context held before (start), not the prompt less the fed tokens
        assert_eq!(rep.cached_after_cancel(rig.cache.committed().len()), held.len());
        assert_ne!(rep.prompt_tokens - rep.prefilled_tokens, held.len(), "the old formula would have counted unfed tokens");
        let turns = rig.cache.stats().requests;
        assert_eq!(turns, 1, "only the first turn was served");
        assert!(rig.ctx.coherent());
        // the checkpoints at or below the held position are still there
        assert!(rig.cache.checkpoints().iter().all(|&p| p <= held.len() + 2000), "{:?}", rig.cache.checkpoints());
        let r = rig.turn_with(&mut c, req, GEN);
        assert_eq!(r.prefilled_tokens, 2000, "only the rest: {r:?}");
        assert!(!r.full_reprefill);
    }

    #[test]
    fn a_cancelled_rollback_drops_the_checkpoints_past_the_fed_position_and_the_retry_still_rolls_back_cleanly() {
        let mut rig = chunked_rig(1 << 20);
        let mut c = Conv::new(1);
        rig.turn(&mut c, 3000, GEN);
        rig.turn(&mut c, 3000, GEN);
        let cks = rig.cache.checkpoints();
        assert_eq!(cks.len(), 2, "{cks:?}");
        // the client rewrites the end of its last turn: it diverges inside the last 100 tokens before the checkpoint
        let cut = cks[1] - 100;
        let mut req = c.history[..cut].to_vec();
        req.extend(c.fresh(4500));
        let rep = cancelled(prepare_cancelling(&mut rig, &req, 0, 2));
        assert_eq!(rep.rollback, Some(c.history.len() - cks[0]), "rolled back to the earlier checkpoint: {rep:?}");
        let fed_to = cks[0] + 2000;
        assert_eq!(rep.cached_after_cancel(fed_to), cks[0], "the context reused its first {} tokens", cks[0]);
        assert_eq!(rig.cache.stats().rollbacks, 0, "a cancelled rollback is not counted as one");
        assert_eq!(rig.cache.committed(), &req[..fed_to]);
        assert!(rig.cache.checkpoints().iter().all(|&p| p <= fed_to), "{:?}", rig.cache.checkpoints());
        assert_eq!(rig.ctx.kv(), &req[..fed_to]);
        assert!(rig.ctx.coherent());
        let r = rig.turn_with(&mut c, req, GEN);
        assert_eq!((r.committed, r.lcp), (fed_to, fed_to));
        assert!(!r.full_reprefill, "{r:?}");
    }

    #[test]
    fn a_cancelled_swap_in_prefill_leaves_the_swapped_in_context_live_and_consistent() {
        let mut rig = chunked_rig(1 << 22);
        let (mut a, mut b) = (Conv::new(1), Conv::new(2));
        rig.turn(&mut a, 3000, GEN);
        rig.turn(&mut b, 3000, GEN); // A parked
        let req = a.request(3500);
        let rep = cancelled(prepare_cancelling(&mut rig, &req, 0, 1));
        assert!(rep.swapped && rep.prefilled_tokens == 1000, "{rep:?}");
        assert_eq!(rig.cache.committed(), &req[..a.history.len() + 1000]);
        assert!(rig.ctx.coherent());
        let r = rig.turn_with(&mut a, req, GEN);
        assert_eq!(r.prefilled_tokens, 2500);
        assert!(!r.swapped, "A is already live");
    }

    #[test]
    fn a_prefill_cancelled_before_the_end_of_the_head_takes_no_pin_and_a_later_one_does() {
        let mut rig = chunked_rig(1 << 20);
        rig.cache = PrefixCache::new(|_| {}).with_parking(1 << 20, |_| {}).with_pin(true);
        let mut c = Conv::new(1);
        let head: Vec<u32> = (0..2500).map(|i| 5_000_000 + i).collect();
        let mut req = head.clone();
        req.extend(c.fresh(3000));
        cancelled(prepare_cancelling(&mut rig, &req, 2500, 2));
        assert_eq!(rig.cache.stats().pins, 0, "2,000 of the 2,500 head tokens were fed");
        let r = rig.turn_headed(&mut c, req.clone(), GEN, 2500);
        assert_eq!(r.prefilled_tokens, 3500);
        assert_eq!(rig.cache.stats().pins, 1, "the retry starts inside the head, crosses its end and takes the pin");
    }

    #[test]
    fn a_swap_never_parks_the_live_context_as_stale() {
        // L and P are two sessions in one directory (the same system message, so L shares the head and 1,500 tokens with
        // the request). The request continues P, so P is swapped in and L is set aside. The request belongs to a parked
        // conversation: it is not a rewrite of L, and L is parked strong (it belongs to the pinned head and has been
        // served three times).
        let mut rig = pinned_rig(1 << 22);
        let (mut p, mut l) = (Conv::new(1), Conv::new(2));
        let sys = system_of(7);
        rewrite_scene(&mut rig, &mut p, &sys, 1000, 2);
        rewrite_scene(&mut rig, &mut l, &sys, 1000, 3); // P parked
        let r = main_turn_with(&mut rig, &mut p, USER);
        assert!(r.swapped, "{r:?}");
        assert_eq!(rig.cache.parked_weak(), vec![false], "L, parked on the swap, is a sibling, not a stale copy");
    }

    #[test]
    fn a_main_that_has_alternated_and_then_rewrites_its_history_parks_the_dead_copy_weak() {
        // The reviewer's probe: A and B alternate once (both resumed), then A rewrites its early history (compression):
        // the new prompt keeps the head and A's system message. A's pre-rewrite context will never match again and must
        // not outrank the live main B when the next conversation needs room.
        let mut rig = pinned_rig(2 * entry_bytes(6200, 3) + 100);
        let (mut a, mut b) = (Conv::new(1), Conv::new(2));
        rewrite_scene(&mut rig, &mut b, &system_of(2), 1000, 3);
        rewrite_scene(&mut rig, &mut a, &system_of(1), 1000, 3); // B parked
        let r = main_turn_with(&mut rig, &mut b, USER);
        assert!(r.swapped);
        let r = main_turn_with(&mut rig, &mut a, USER);
        assert!(r.swapped, "A and B have both been swapped back in: {r:?}");
        let stale_len = a.history.len();
        let rest = a.fresh(400);
        let r = rig.turn_headed(&mut a, headed_request(&main_head(), &system_of(1), rest), GEN, MAIN_HEAD);
        assert!(r.lcp == MAIN_HEAD + 1500 && !r.swapped, "a rewrite: {r:?}");
        assert_eq!(rig.cache.parked_weak(), vec![false, true], "B strong, A's dead copy weak though A had alternated");
        assert_eq!(rig.cache.parked_tokens()[1], stale_len);
        let mut req = a.history.clone();
        req.extend(a.fresh(USER));
        rig.turn_headed(&mut a, req, GEN, MAIN_HEAD);
        let mut c = Conv::new(3);
        let rest = c.fresh(1000);
        rig.turn_headed(&mut c, headed_request(&main_head(), &system_of(3), rest), GEN, MAIN_HEAD);
        let ev = rig.events_of("evict");
        assert_eq!(ev.len(), 1, "{:?}", rig.events());
        assert_eq!((field(&ev[0], "tokens"), field(&ev[0], "weak")), (stale_len, 1), "the dead copy went, not the live main B: {:?}", rig.events());
        let r = main_turn_with(&mut rig, &mut b, USER);
        assert_eq!(r.prefilled_tokens, USER, "B was kept: {r:?}");
    }

    /// The next request of a conversation already started, with the main head.
    fn main_turn_with(rig: &mut Rig, c: &mut Conv, user: usize) -> PrefixReport {
        let req = c.request(user);
        rig.turn_headed(c, req, GEN, MAIN_HEAD)
    }

    #[test]
    fn a_cancelled_prefill_of_another_conversation_leaves_its_start_with_no_turns_served() {
        // X is served twice. Y arrives (a full re-prefill, X is parked) and its client leaves after 3,000 tokens: nothing
        // was served for Y. Its retry is Y's first turn. Set aside by Z, Y is parked with 1 turn (and weak), not with X's
        // 2 (the count must not carry over) and not with 2 or 3 (the cancel must not count).
        let mut rig = chunked_rig(1 << 22);
        let (mut x, mut y, mut z) = (Conv::new(1), Conv::new(2), Conv::new(3));
        rig.turn(&mut x, FIRST, GEN);
        rig.turn(&mut x, USER, GEN);
        let req = y.request(5500);
        let rep = cancelled(prepare_cancelling(&mut rig, &req, 0, 3));
        assert!(rep.full_reprefill && rep.prefilled_tokens == 3000, "{rep:?}");
        assert_eq!(rig.cache.parked_turns(), vec![2], "X was parked with its two turns");
        let r = rig.turn_with(&mut y, req, GEN);
        assert_eq!((r.prefilled_tokens, r.committed), (2500, 3000), "the retry appends: {r:?}");
        rig.turn(&mut z, FIRST, GEN); // Y is set aside
        assert_eq!(rig.cache.parked_turns(), vec![2, 1], "Y was served once");
        assert_eq!(rig.cache.parked_weak(), vec![true, true]);
    }

    #[test]
    fn a_cancelled_append_does_not_count_as_a_turn_of_the_conversation() {
        let mut rig = chunked_rig(1 << 22);
        let (mut x, mut z) = (Conv::new(1), Conv::new(3));
        rig.turn(&mut x, FIRST, GEN);
        rig.turn(&mut x, USER, GEN);
        rig.turn(&mut x, USER, GEN); // three turns served
        let req = x.request(4500);
        cancelled(prepare_cancelling(&mut rig, &req, 0, 2));
        let r = rig.turn_with(&mut x, req, GEN); // the retry is the fourth
        assert!(!r.full_reprefill && r.rollback.is_none(), "{r:?}");
        rig.turn(&mut z, FIRST, GEN); // X is set aside
        assert_eq!(rig.cache.parked_turns(), vec![4], "three served turns and the retry; the cancel is not one");
    }

    #[test]
    fn a_prefill_cancelled_in_the_tail_after_the_pin_snapshot_reports_the_tokens_fed_across_both_calls() {
        // the head (2,500 tokens) is fed in three 1,000-token chunks and a snapshot is taken at its end; the client
        // leaves after the pin and one chunk of the tail
        let mut rig = chunked_rig(1 << 20);
        rig.cache = PrefixCache::new(|_| {}).with_parking(1 << 20, |_| {}).with_pin(true);
        let mut c = Conv::new(1);
        let mut req = main_head();
        req.extend(c.fresh(5000));
        // asks: before each chunk. head = 1000 + 1000 + 500 (3 asks), then the tail's first chunk (1 ask), then cancel.
        let rep = cancelled(prepare_cancelling(&mut rig, &req, MAIN_HEAD, 4));
        assert_eq!(rep.prefilled_tokens, MAIN_HEAD + 1000, "the head and one chunk of the tail: {rep:?}");
        assert_eq!(rig.cache.stats().pins, 1, "the pin was taken when the head was fed");
        assert_eq!(rig.cache.committed(), &req[..MAIN_HEAD + 1000]);
        assert_eq!(rig.ctx.kv(), &req[..MAIN_HEAD + 1000]);
        assert!(rig.ctx.coherent());
        let r = rig.turn_headed(&mut c, req.clone(), GEN, MAIN_HEAD);
        assert_eq!((r.committed, r.lcp, r.prefilled_tokens), (MAIN_HEAD + 1000, MAIN_HEAD + 1000, 5000 - 1000), "{r:?}");
    }

    #[test]
    fn a_request_the_guard_refuses_parks_and_swaps_nothing() {
        let mut rig = Rig::new(1 << 20);
        let (mut a, mut b) = (Conv::new(1), Conv::new(2));
        rig.turn(&mut a, FIRST, GEN);
        rig.turn(&mut b, FIRST, GEN);
        let (parked, committed, ev) = (rig.cache.parked_tokens(), rig.cache.committed().to_vec(), rig.events().len());
        rig.ctx.clear_calls();
        let req = a.request(USER);
        let refuse = |_: usize, _: usize| Err(ApiError { status: 400, error_type: "invalid_request_error", message: "too long".into(), code: Some("context_length_exceeded") });
        let e = rig.cache.prepare_guarded(&mut rig.ctx, "9", &req, &mut { refuse }).unwrap_err();
        assert!(matches!(e, PrepareError::Guard(_)));
        assert!(rig.ctx.calls().is_empty(), "the engine was not touched: {:?}", rig.ctx.calls());
        assert_eq!((rig.cache.parked_tokens(), rig.cache.committed().to_vec(), rig.events().len()), (parked, committed, ev));
        // the guard saw the numbers of the plan it would have run: the parked context's end and the suffix after it
        let seen = std::cell::RefCell::new(Vec::new());
        let r = rig.cache.prepare_guarded(&mut rig.ctx, "10", &req, &mut |at, new| { seen.borrow_mut().push((at, new)); Ok(()) }).unwrap();
        assert_eq!(seen.borrow()[0], (FIRST + GEN, USER));
        assert_eq!(r.prefilled_tokens, USER);
    }

    #[test]
    fn a_live_context_that_has_no_logits_to_resume_from_is_not_parked() {
        let mut rig = Rig::new(1 << 20);
        rig.ctx.snapshots_carry_logits(false);
        let (mut a, mut b) = (Conv::new(1), Conv::new(2));
        rig.turn(&mut a, FIRST, GEN);
        rig.turn(&mut b, FIRST, GEN);
        assert!(rig.cache.parked_tokens().is_empty());
        let skips = rig.events_of("park_skip");
        assert_eq!(skips.len(), 1, "{:?}", rig.events());
        assert_eq!(text(&skips[0], "reason"), "no_logits");
    }

    #[test]
    fn a_divergence_inside_the_last_turn_rolls_back_and_does_not_park() {
        let mut rig = Rig::new(1 << 20);
        let mut a = Conv::new(1);
        rig.turn(&mut a, FIRST, GEN);
        rig.turn(&mut a, USER, GEN);
        // the client rewrites its last user message: same conversation, diverging after the earlier prompt end
        let mut req = a.history[..FIRST + GEN + 10].to_vec();
        req.extend(a.fresh(300));
        let r = rig.turn_with(&mut a, req, GEN);
        assert!(r.rollback.is_some() && !r.full_reprefill, "{r:?}");
        assert_eq!(rig.cache.stats().parks, 0);
        assert!(rig.cache.parked_tokens().is_empty() && rig.events().is_empty(), "{:?}", rig.events());
    }

    #[test]
    fn the_park_swap_and_evict_lines_carry_the_tokens_the_entry_bytes_and_the_total_after_the_action() {
        let one = entry_bytes(FIRST + GEN, 2); // the tip and the one checkpoint of a first request
        let mut rig = Rig::new(one + one / 2); // room for one and a half: the second park evicts the first
        let (mut a, mut b, mut c) = (Conv::new(1), Conv::new(2), Conv::new(3));
        rig.turn(&mut a, FIRST, GEN);
        rig.turn(&mut b, FIRST, GEN); // parks A
        let parks = rig.events_of("park");
        assert_eq!(parks.len(), 1);
        assert_eq!(parks[0].split(' ').nth(1), Some("req=2"), "{}", parks[0]);
        assert_eq!((field(&parks[0], "tokens"), field(&parks[0], "bytes"), field(&parks[0], "total_bytes"), field(&parks[0], "entries")), (FIRST + GEN, one, one, 1));
        rig.turn(&mut c, FIRST, GEN); // parks B, evicts A
        let ev = rig.events_of("evict");
        assert_eq!((field(&ev[0], "tokens"), field(&ev[0], "bytes"), field(&ev[0], "total_bytes"), field(&ev[0], "entries")), (FIRST + GEN, one, 0, 0), "{}", ev[0]);
        let parks = rig.events_of("park");
        assert_eq!((field(&parks[1], "bytes"), field(&parks[1], "total_bytes"), field(&parks[1], "entries")), (one, one, 1));
        // the lines come in the order the actions happened: the eviction before the park that needed the room
        let all = rig.events();
        let (ie, ip) = (all.iter().position(|l| l.starts_with("evict ")).unwrap(), all.iter().rposition(|l| l.starts_with("park ")).unwrap());
        assert!(ie < ip, "{all:?}");
        rig.turn(&mut b, USER, GEN); // swaps B in, parks C
        let sw = rig.events_of("swap");
        let l = &sw[0];
        // the swap line comes after the exchange succeeded: after the park of the context it set aside, and its totals
        // are those of the store when the swap was done
        assert_eq!((field(l, "tokens"), field(l, "lcp"), field(l, "prefill"), field(l, "bytes"), field(l, "total_bytes"), field(l, "entries")), (FIRST + GEN, FIRST + GEN, USER, one, one, 1), "{l}");
        field(l, "ms");
        let all = rig.events();
        let (ip, isw) = (all.iter().rposition(|l| l.starts_with("park ")).unwrap(), all.iter().position(|l| l.starts_with("swap ")).unwrap());
        assert!(ip < isw, "the context that was set aside is parked before the swap is reported: {all:?}");
    }

    #[test]
    fn a_failed_prefill_keeps_the_parked_contexts_and_the_next_request_swaps_into_the_empty_context() {
        let mut rig = Rig::new(1 << 20);
        let (mut a, mut b) = (Conv::new(1), Conv::new(2));
        rig.turn(&mut a, FIRST, GEN);
        rig.turn(&mut b, FIRST, GEN); // A parked
        rig.ctx.fail_prefill(true);
        let req = b.request(USER);
        assert!(rig.cache.prepare(&mut rig.ctx, "x", &req).is_err());
        assert!(rig.cache.committed().is_empty(), "the live context is forgotten");
        assert_eq!(rig.cache.parked_tokens(), vec![FIRST + GEN], "the parked one is a host copy and stays");
        rig.ctx.fail_prefill(false);
        let r = rig.turn(&mut a, USER, GEN);
        assert_eq!(r.prefilled_tokens, USER, "A comes back from the store into the empty live context");
        assert_eq!(r.committed, FIRST + GEN);
    }

    #[test]
    fn a_failed_exchange_forgets_the_live_context_keeps_the_parked_one_and_reports_no_swap() {
        let mut rig = Rig::new(1 << 20);
        let (mut a, mut b) = (Conv::new(1), Conv::new(2));
        rig.turn(&mut a, FIRST, GEN);
        rig.turn(&mut b, FIRST, GEN); // A parked, B live
        rig.ctx.fail_exchange(true);
        let req = a.request(USER);
        assert!(rig.cache.prepare(&mut rig.ctx, "x", &req).is_err());
        assert!(rig.cache.committed().is_empty() && rig.cache.checkpoints().is_empty(), "the live context is forgotten");
        assert_eq!(rig.cache.parked_tokens(), vec![FIRST + GEN], "A's entry was not consumed: the exchange changed neither side");
        assert!(rig.events_of("swap").is_empty(), "no swap happened, so none is reported: {:?}", rig.events());
        assert_eq!(rig.cache.stats().swaps, 0);
        rig.ctx.fail_exchange(false);
        // A comes back from the store into the empty live context
        let r = rig.turn(&mut a, USER, GEN);
        assert_eq!((r.prefilled_tokens, r.swapped, r.committed), (USER, true, FIRST + GEN), "{r:?}");
    }

    #[test]
    fn a_restore_refused_after_the_exchange_forgets_the_live_context_but_keeps_what_was_set_aside() {
        let mut rig = Rig::new(1 << 20);
        let (mut a, mut b) = (Conv::new(1), Conv::new(2));
        rig.turn(&mut a, FIRST, GEN);
        rig.turn(&mut b, FIRST, GEN); // A parked, B live
        rig.ctx.refuse_restore(true);
        let req = a.request(USER);
        let e = rig.cache.prepare(&mut rig.ctx, "x", &req);
        assert!(e.is_err(), "the tip of the parked context could not be restored");
        // the K/V is A's and the recurrent state is B's: nothing may be trusted, and nothing is
        assert!(rig.cache.committed().is_empty() && rig.cache.checkpoints().is_empty());
        assert_eq!(rig.cache.stats().swaps, 0, "a swap that did not finish is not counted");
        assert!(rig.events_of("swap").is_empty(), "{:?}", rig.events());
        // B was copied out by the exchange before the restore failed, and that copy is intact
        assert_eq!(rig.cache.parked_tokens(), vec![FIRST + GEN]);
        rig.ctx.refuse_restore(false);
        let r = rig.turn(&mut b, USER, GEN);
        assert_eq!((r.prefilled_tokens, r.swapped), (USER, true), "B comes back from the store: {r:?}");
    }

    #[test]
    fn a_new_conversation_the_guard_refuses_parks_nothing_and_leaves_the_live_context_alone() {
        let mut rig = Rig::new(1 << 20);
        let (mut a, mut b) = (Conv::new(1), Conv::new(2));
        rig.turn(&mut a, FIRST, GEN); // live, long enough to be parked
        let (committed, cks, events) = (rig.cache.committed().to_vec(), rig.cache.checkpoints(), rig.events().len());
        let snapshots = rig.ctx.live_snapshots();
        rig.ctx.clear_calls();
        let req = b.request(FIRST); // unrelated: a full re-prefill, which would park A
        let refuse = |_: usize, _: usize| Err(ApiError { status: 400, error_type: "invalid_request_error", message: "too long".into(), code: Some("context_length_exceeded") });
        let e = rig.cache.prepare_guarded(&mut rig.ctx, "9", &req, &mut { refuse }).unwrap_err();
        assert!(matches!(e, PrepareError::Guard(_)));
        assert!(rig.ctx.calls().is_empty(), "no snapshot, no export, nothing: {:?}", rig.ctx.calls());
        assert!(rig.cache.parked_tokens().is_empty(), "nothing parked");
        assert_eq!((rig.cache.committed().to_vec(), rig.cache.checkpoints(), rig.events().len(), rig.ctx.live_snapshots()), (committed, cks, events, snapshots), "the live context keeps its checkpoints");
        // asked again and accepted, the same request parks it
        let r = rig.cache.prepare(&mut rig.ctx, "10", &req).unwrap();
        assert!(r.full_reprefill);
        assert_eq!(rig.cache.parked_tokens(), vec![FIRST + GEN]);
    }

    #[test]
    fn the_context_set_aside_by_a_swap_makes_room_for_itself_when_it_is_bigger_than_the_one_taken_out() {
        // The store holds C and B and is full. A is live and a little bigger than B. Swapping B in takes B's bytes
        // back, which is not enough for A: C has to go. The cap leaves A's K/V and token list fitting after C but its
        // snapshots 50 bytes short, so a room estimate without the snapshots comes out one entry short.
        let c = entry_bytes(FIRST + GEN, 2);
        let a_kv_only = entry_bytes(3200 + GEN, 0);
        let mut rig = Rig::new(c + a_kv_only + SNAP / 2);
        let (mut cc, mut b, mut a) = (Conv::new(3), Conv::new(2), Conv::new(1));
        rig.turn(&mut cc, FIRST, GEN);
        rig.turn(&mut b, FIRST, GEN); // parks C
        rig.turn(&mut a, 3200, GEN); // parks B
        assert_eq!(rig.cache.parked_tokens(), vec![FIRST + GEN, FIRST + GEN], "C and B");
        assert!(rig.cache.parked_bytes() <= rig.cache.parked.cap());
        let r = rig.turn(&mut b, USER, GEN); // swaps B in, sets A aside
        assert_eq!((r.swapped, r.prefilled_tokens), (true, USER));
        let ev = rig.events();
        assert!(rig.events_of("park_skip").is_empty(), "A was kept: {ev:?}");
        let evicted = rig.events_of("evict");
        assert_eq!(evicted.len(), 1, "{ev:?}");
        assert_eq!(field(&evicted[0], "tokens"), FIRST + GEN, "C, the oldest, made the room");
        assert_eq!(field(&evicted[0], "total_bytes"), 0, "B was taken out of the store and C was the only one left: {ev:?}");
        assert_eq!(rig.cache.parked_tokens(), vec![3200 + GEN], "A is parked");
        assert_eq!(rig.cache.stats().park_skips, 0);
    }

    #[test]
    fn parking_is_off_without_a_cap() {
        let mut rig = Rig::new(0);
        let (mut a, mut b) = (Conv::new(1), Conv::new(2));
        rig.turn(&mut a, FIRST, GEN);
        rig.turn(&mut b, FIRST, GEN);
        let r = rig.turn(&mut a, USER, GEN);
        assert!(r.full_reprefill, "{r:?}");
        assert_eq!(r.prefilled_tokens, FIRST + GEN + USER);
        assert_eq!(rig.cache.stats().parks, 0);
        assert!(rig.events().is_empty(), "{:?}", rig.events());
    }

    #[test]
    fn a_parked_context_keeps_its_checkpoints_so_an_exact_retry_after_the_swap_prefills_nothing() {
        let mut rig = Rig::new(1 << 20);
        let (mut a, mut b) = (Conv::new(1), Conv::new(2));
        rig.turn(&mut a, FIRST, GEN);
        let first_prompt = a.history[..FIRST].to_vec();
        rig.turn(&mut b, FIRST, GEN);
        // A's client retries its first prompt: A's checkpoint at the end of that prompt came along with it
        let r = rig.turn_with(&mut a, first_prompt, GEN);
        assert!(r.restore_exact && r.prefilled_tokens == 0, "{r:?}");
        assert!(!r.full_reprefill);
    }

    /// A parked context built by hand: `tokens` fed to a scratch context, a checkpoint at each of `cks` and the tip
    /// at the end, as the real parking would have left it.
    fn crafted(tokens: &[u32], cks: &[usize]) -> Parked<FakeSnapshot> {
        let mut c = FakeContext::new().with_sizes(KV, SNAP);
        let (mut at, mut held) = (0, Vec::new());
        for &p in cks {
            c.prefill(&tokens[at..p], at).unwrap();
            at = p;
            held.push(Checkpoint { pos: p, snap: c.snapshot().unwrap() });
        }
        c.prefill(&tokens[at..], at).unwrap();
        let tip = c.snapshot().unwrap();
        let kv = c.export_kv(tokens.len()).unwrap();
        Parked { tokens: tokens.to_vec(), kv, tip, cks: held, turns: 2, resumed: true, weak: false }
    }

    /// A live context that holds nothing the request has: every plan on it is a cold start.
    fn rig_with(entries: Vec<Parked<FakeSnapshot>>) -> Rig {
        let mut rig = Rig::new(1 << 24);
        for e in entries {
            assert!(rig.cache.parked.insert(e).is_ok());
        }
        rig
    }

    fn toks(from: u32, n: u32) -> Vec<u32> {
        (from..from + n).collect()
    }

    #[test]
    fn of_the_parked_contexts_that_help_the_one_that_prefills_least_is_swapped_in_whatever_their_age() {
        let t = toks(0, 4000);
        for long_first in [true, false] {
            let (short, long) = (crafted(&t[..2500], &[]), crafted(&t[..3000], &[]));
            let mut rig = rig_with(if long_first { vec![long, short] } else { vec![short, long] });
            let mut c = Conv::new(9);
            let req = [&t[..3000], &toks(5_000_000, 500)[..]].concat();
            let r = rig.turn_with(&mut c, req, GEN);
            assert_eq!((r.prefilled_tokens, r.committed), (500, 3000), "long first: {long_first}: {r:?}");
            assert_eq!(field(&rig.events_of("swap")[0], "tokens"), 3000);
            assert_eq!(rig.cache.parked_tokens(), vec![2500], "the shorter one is still parked");
        }
    }

    #[test]
    fn when_two_parked_contexts_prefill_the_same_the_longer_shared_prefix_wins_then_the_more_recent() {
        let t = toks(0, 4000);
        let req = [&t[..3200], &toks(5_000_000, 100)[..]].concat();
        // `a` ends at 3000 and shares 3000 tokens: an append from 3000. `b` shares 3040, has a checkpoint at 3000 and
        // goes on differently to 3100: a rollback to 3000. Both prefill from 3000; b shares more.
        let a = crafted(&t[..3000], &[]);
        let b = crafted(&[&t[..3040], &toks(6_000_000, 60)[..]].concat(), &[3000]);
        for b_first in [true, false] {
            let (a, b) = (crafted(&a.tokens, &[]), crafted(&b.tokens, &[3000]));
            let mut rig = rig_with(if b_first { vec![b, a] } else { vec![a, b] });
            let mut c = Conv::new(9);
            let r = rig.turn_with(&mut c, req.clone(), GEN);
            assert_eq!(r.prefilled_tokens, req.len() - 3000, "{r:?}");
            assert_eq!(field(&rig.events_of("swap")[0], "tokens"), 3100, "b, the longer shared prefix, whichever was parked first");
        }
        // equal in everything but age (the same tokens, so an append from the same place; they differ only in a
        // checkpoint, which shows in the entry's bytes): the more recently parked
        for newer_has_checkpoint in [true, false] {
            let (plain, with_ck) = (crafted(&t[..3000], &[]), crafted(&t[..3000], &[1000]));
            let (plain_size, ck_size) = (plain.size(), with_ck.size());
            let mut rig = rig_with(if newer_has_checkpoint { vec![plain, with_ck] } else { vec![with_ck, plain] });
            let mut c = Conv::new(9);
            rig.turn_with(&mut c, [&t[..3000], &toks(5_000_000, 100)[..]].concat(), GEN);
            let swapped = field(&rig.events_of("swap")[0], "bytes");
            assert_eq!(swapped, if newer_has_checkpoint { ck_size } else { plain_size }, "the one parked last");
        }
    }

    #[test]
    fn a_context_of_exactly_the_minimum_is_parked_and_one_token_fewer_is_not() {
        for (n, parked) in [(MIN_PARK_TOKENS, true), (MIN_PARK_TOKENS - 1, false)] {
            let mut rig = Rig::new(1 << 20);
            let (mut a, mut b) = (Conv::new(1), Conv::new(2));
            rig.turn(&mut a, n - GEN, GEN);
            rig.turn(&mut b, FIRST, GEN);
            assert_eq!(rig.cache.parked_tokens().len(), parked as usize, "a context of {n} tokens");
        }
    }
}

/// The pinned head (bead eza3): one snapshot at the end of the tool declaration, restored for any conversation that
/// starts with the same tokens and whose context (live or parked) holds their K/V rows.
#[cfg(test)]
mod pin_tests {
    use super::*;
    use crate::openai::engine_api::{CtxCall, FakeContext, FakeSnapshot};
    use std::cell::RefCell;
    use std::rc::Rc;

    const KV: usize = 10;
    const SNAP: usize = 100;
    /// Tokens in the shared head: past `MIN_PIN_TOKENS` and `MIN_PARK_TOKENS`.
    const HEAD: usize = 3000;
    const TAIL: usize = 500;
    const USER: usize = 200;
    const GEN: usize = 50;

    /// A head of `n` tokens. `tag` makes a different head (a different tools list); `at` flips the token at that index.
    fn head(tag: u32, n: usize) -> Vec<u32> {
        (0..n as u32).map(|i| 5_000_000 + tag * 100_000 + i).collect()
    }

    /// One conversation: the head every conversation of the client shares, then tokens of its own.
    struct Sess {
        id: u32,
        head: Vec<u32>,
        history: Vec<u32>,
        next: u32,
    }

    impl Sess {
        fn new(id: u32, head: Vec<u32>) -> Sess {
            Sess { id, head, history: Vec::new(), next: 0 }
        }
        fn fresh(&mut self, n: usize) -> Vec<u32> {
            let v: Vec<u32> = (0..n as u32).map(|i| self.id * 1_000_000 + self.next + i).collect();
            self.next += n as u32;
            v
        }
        /// The next request: the history (the head and what followed) and `user` new tokens.
        fn request(&mut self, user: usize) -> Vec<u32> {
            let mut r = if self.history.is_empty() { self.head.clone() } else { self.history.clone() };
            r.extend(self.fresh(user));
            r
        }
    }

    struct Rig {
        ctx: FakeContext,
        cache: PrefixCache<FakeSnapshot>,
        events: Rc<RefCell<Vec<String>>>,
        next_req: u32,
    }

    impl Rig {
        /// Parking with `cap` bytes (0 = off), the pin on or off.
        fn new(cap: usize, pin: bool) -> Rig {
            let events = Rc::new(RefCell::new(Vec::new()));
            let sink = events.clone();
            Rig {
                ctx: FakeContext::new().with_sizes(KV, SNAP),
                cache: PrefixCache::new(|_| {}).with_parking(cap, move |l| sink.borrow_mut().push(l.to_string())).with_pin(pin),
                events,
                next_req: 0,
            }
        }

        /// One request of `s` with `user` new tokens after its history and `gen` generated ones; `head` is the length of
        /// the head the request reports. Checks what every path must: the context holds exactly the request, its
        /// recurrent state is the state of those tokens, and the first token is the one a fresh context would give.
        fn turn_head(&mut self, s: &mut Sess, user: usize, gen: usize, head: usize) -> PrefixReport {
            let req = s.request(user);
            self.next_req += 1;
            let id = self.next_req.to_string();
            let r = self.cache.prepare_headed(&mut self.ctx, &id, &req, head).expect("prepare");
            assert_eq!(self.ctx.kv(), &req[..], "after prepare the context holds the request");
            assert!(self.ctx.coherent(), "the recurrent state is the state of the K/V: {r:?}");
            assert_eq!(self.ctx.first_token(), Ok(FakeContext::expected_first_token(&req)), "first token after {r:?}");
            let g = s.fresh(gen);
            self.ctx.step(&g);
            self.cache.finish(&g, req.len() + g.len()).expect("finish");
            s.history = req;
            s.history.extend(g);
            r
        }

        /// `turn_head` with the session's own head.
        fn turn(&mut self, s: &mut Sess, user: usize, gen: usize) -> PrefixReport {
            let h = s.head.len();
            self.turn_head(s, user, gen, h)
        }

        fn events_of(&self, kind: &str) -> Vec<String> {
            self.events.borrow().iter().filter(|l| l.starts_with(&format!("{kind} "))).cloned().collect()
        }
    }

    fn field(line: &str, key: &str) -> usize {
        line.split(' ').find_map(|t| t.strip_prefix(&format!("{key}="))).unwrap_or_else(|| panic!("no {key} in {line:?}")).parse().unwrap_or_else(|_| panic!("{key} in {line:?}"))
    }

    /// Room for several contexts of this size.
    const BIG: usize = 1 << 22;

    #[test]
    fn a_second_session_sharing_the_head_prefills_only_its_tail_after_the_head() {
        let mut rig = Rig::new(0, true); // the pin works without parking
        let h = head(1, HEAD);
        let (mut a, mut b) = (Sess::new(1, h.clone()), Sess::new(2, h));
        let a1 = rig.turn(&mut a, TAIL, GEN);
        assert_eq!((a1.prefilled_tokens, a1.pin_restored, a1.full_reprefill), (HEAD + TAIL, false, false), "the first request is cold");
        assert_eq!(rig.cache.pin_tokens(), HEAD, "the cold prefill that crossed the head's end took the pin");
        rig.ctx.clear_calls();
        let b1 = rig.turn(&mut b, TAIL, GEN);
        assert_eq!(b1.prefilled_tokens, TAIL, "B prefills what follows the head and nothing of the head: {b1:?}");
        assert!(b1.pin_restored && !b1.full_reprefill && b1.rollback.is_none() && !b1.restore_exact, "{b1:?}");
        assert_eq!(b1.logits, LogitsSource::Live);
        let calls = rig.ctx.calls().to_vec();
        assert_eq!(calls.iter().filter(|c| matches!(c, CtxCall::Reset)).count(), 0, "{calls:?}");
        let (rs, tr, pf) = (
            calls.iter().position(|c| *c == CtxCall::Restore { pos: HEAD }).expect("the pin is restored"),
            calls.iter().position(|c| *c == CtxCall::Truncate(HEAD)).expect("the position goes back to the head"),
            calls.iter().position(|c| *c == CtxCall::Prefill { from: HEAD, len: TAIL }).expect("the tail is prefilled from the head's end"),
        );
        assert!(rs < tr && tr < pf, "restore, then truncate, then prefill: {calls:?}");
        let s = rig.cache.stats();
        assert_eq!((s.pins, s.pin_restores, s.full_reprefills, s.rollbacks), (1, 1, 0, 0), "{s:?}: a pin restore is neither a rollback nor a re-prefill");
    }

    #[test]
    fn the_pin_is_taken_by_the_prefill_that_crosses_the_head_in_two_calls_with_a_snapshot_between() {
        let mut rig = Rig::new(0, true);
        let mut a = Sess::new(1, head(1, HEAD));
        rig.turn(&mut a, TAIL, GEN);
        let calls: Vec<CtxCall> = rig.ctx.calls().iter().filter(|c| !matches!(c, CtxCall::Reset)).cloned().collect();
        assert_eq!(&calls[..3], [CtxCall::Prefill { from: 0, len: HEAD }, CtxCall::Snapshot, CtxCall::Prefill { from: HEAD, len: TAIL }], "{calls:?}");
        assert_eq!(rig.cache.pin_tokens(), HEAD);
        let ev = rig.events_of("pin");
        assert_eq!(ev.len(), 1, "{ev:?}");
        assert_eq!((field(&ev[0], "tokens"), field(&ev[0], "bytes"), field(&ev[0], "replaced")), (HEAD, SNAP + HEAD * TOKEN_BYTES, 0), "{ev:?}");
    }

    #[test]
    fn a_request_that_is_exactly_the_head_takes_the_pin_without_a_tail() {
        let mut rig = Rig::new(0, true);
        let mut a = Sess::new(1, head(1, HEAD));
        let r = rig.turn_head(&mut a, 0, GEN, HEAD);
        assert_eq!(r.prefilled_tokens, HEAD);
        assert_eq!(rig.cache.pin_tokens(), HEAD);
        let prefills: Vec<_> = rig.ctx.calls().iter().filter(|c| matches!(c, CtxCall::Prefill { .. })).collect();
        assert_eq!(prefills, [&CtxCall::Prefill { from: 0, len: HEAD }], "no empty tail prefill");
    }

    #[test]
    fn a_head_under_the_minimum_or_unknown_is_not_pinned() {
        let mut rig = Rig::new(0, true);
        let mut a = Sess::new(1, head(1, MIN_PIN_TOKENS - 1));
        rig.turn(&mut a, TAIL, GEN);
        assert_eq!((rig.cache.pin_tokens(), rig.cache.stats().pins), (0, 0), "one token short of the minimum");
        let mut b = Sess::new(2, head(1, MIN_PIN_TOKENS));
        rig.turn(&mut b, TAIL, GEN);
        assert_eq!(rig.cache.pin_tokens(), MIN_PIN_TOKENS, "exactly the minimum is pinned");
        let mut c = Sess::new(3, head(2, HEAD));
        rig.turn_head(&mut c, TAIL, GEN, 0); // the request reports no head
        assert_eq!(rig.cache.pin_tokens(), MIN_PIN_TOKENS, "a request with no head leaves the pin as it was");
        // a head that claims more than the request has is not taken either
        let mut d = Sess::new(4, head(3, HEAD));
        rig.turn_head(&mut d, 0, GEN, HEAD + 1);
        assert_eq!(rig.cache.pin_tokens(), MIN_PIN_TOKENS);
    }

    #[test]
    fn with_the_pin_off_nothing_is_snapshotted_at_the_head_and_a_new_session_prefills_everything() {
        let mut rig = Rig::new(0, false);
        let h = head(1, HEAD);
        let (mut a, mut b) = (Sess::new(1, h.clone()), Sess::new(2, h));
        rig.turn(&mut a, TAIL, GEN);
        assert_eq!((rig.cache.pin_tokens(), rig.cache.pin_bytes()), (0, 0));
        let prefills: Vec<_> = rig.ctx.calls().iter().filter(|c| matches!(c, CtxCall::Prefill { .. })).collect();
        assert_eq!(prefills, [&CtxCall::Prefill { from: 0, len: HEAD + TAIL }], "one prefill, not split");
        let b1 = rig.turn(&mut b, TAIL, GEN);
        assert!(b1.full_reprefill && !b1.pin_restored && b1.prefilled_tokens == HEAD + TAIL, "{b1:?}");
    }

    #[test]
    fn a_head_mismatch_falls_back_to_a_full_prefill_and_never_restores_the_pin() {
        let mut rig = Rig::new(0, true);
        let (mut a, mut c) = (Sess::new(1, head(1, HEAD)), Sess::new(3, head(2, HEAD)));
        rig.turn(&mut a, TAIL, GEN);
        rig.ctx.clear_calls();
        let c1 = rig.turn(&mut c, TAIL, GEN); // another tools list: the whole head differs
        assert!(c1.full_reprefill && !c1.pin_restored && c1.prefilled_tokens == HEAD + TAIL, "{c1:?}");
        assert!(!rig.ctx.calls().iter().any(|k| matches!(k, CtxCall::Restore { .. })), "no snapshot of A's head went back into the context: {:?}", rig.ctx.calls());
        // the same head up to its last token: still a different head
        let mut late = head(1, HEAD);
        late[HEAD - 1] ^= 1;
        let mut d = Sess::new(4, late);
        rig.ctx.clear_calls();
        let mut a2 = Sess::new(5, head(1, HEAD));
        rig.turn(&mut a2, TAIL, GEN); // A's head again: C's pin replaced A's, so this prefills it all and re-pins
        rig.ctx.clear_calls();
        let d1 = rig.turn(&mut d, TAIL, GEN);
        assert!(d1.full_reprefill && !d1.pin_restored, "a head that differs only at its last token: {d1:?}");
        assert!(!rig.ctx.calls().iter().any(|k| matches!(k, CtxCall::Restore { .. })), "{:?}", rig.ctx.calls());
    }

    #[test]
    fn a_pin_of_another_head_is_not_restored_even_when_the_live_context_shares_the_requests_head() {
        // C's request reported no head, so its context holds head X while the pin is still A's head Y. The next request
        // of C shares X with the live context (`lcp` past the pin's length) and the pin is not X: it must not be used.
        let mut rig = Rig::new(0, true);
        let (mut a, mut c) = (Sess::new(1, head(1, HEAD)), Sess::new(3, head(2, HEAD)));
        rig.turn(&mut a, TAIL, GEN);
        rig.turn_head(&mut c, TAIL, GEN, 0);
        assert_eq!(rig.cache.pin_tokens(), HEAD, "A's pin is still the pin");
        rig.ctx.clear_calls();
        // a new session on head X, with its context being C's live one: lcp(live, req) >= HEAD, pin_match is false
        let mut c2 = Sess::new(6, head(2, HEAD));
        let r = rig.turn(&mut c2, TAIL, GEN);
        assert!(!r.pin_restored, "the pin is A's head, not this one: {r:?}");
        assert!(!rig.ctx.calls().iter().any(|k| matches!(k, CtxCall::Restore { pos } if *pos == HEAD)), "{:?}", rig.ctx.calls());
        assert_eq!(r.prefilled_tokens, HEAD + TAIL, "nothing usable: everything is prefilled");
    }

    #[test]
    fn a_request_whose_head_is_longer_than_the_pin_still_restores_it_for_the_tokens_they_share() {
        let mut rig = Rig::new(0, true);
        let h = head(1, HEAD);
        let mut a = Sess::new(1, h.clone());
        rig.turn(&mut a, TAIL, GEN);
        // an extra system message after the same tools and system prompt: its head is longer, its first HEAD tokens equal the pin
        let mut longer = h;
        longer.extend(head(7, 100));
        let mut b = Sess::new(2, longer);
        let r = rig.turn(&mut b, TAIL, GEN);
        assert!(r.pin_restored, "{r:?}");
        assert_eq!(r.prefilled_tokens, 100 + TAIL, "the tokens after the pinned ones");
        assert_eq!(rig.cache.pin_tokens(), HEAD + 100, "and the longer head replaced the pin, since the prefill crossed it");
    }

    #[test]
    fn the_pin_is_not_used_for_a_context_that_does_not_hold_the_heads_rows() {
        // A (pin), a decoy that overwrites the live context (no parking), then B on A's head: nothing holds the rows
        let mut rig = Rig::new(0, true);
        let h = head(1, HEAD);
        let (mut a, mut b) = (Sess::new(1, h.clone()), Sess::new(2, h));
        rig.turn(&mut a, TAIL, GEN);
        let mut decoy = Sess::new(9, head(9, MIN_PIN_TOKENS - 1)); // no head worth pinning, own tokens
        rig.turn(&mut decoy, 3000, GEN);
        assert_eq!(rig.cache.pin_tokens(), HEAD, "the decoy left the pin alone");
        rig.ctx.clear_calls();
        let r = rig.turn(&mut b, TAIL, GEN); // `turn` checks the context holds exactly B's request and is coherent
        assert!(r.full_reprefill && !r.pin_restored && r.prefilled_tokens == HEAD + TAIL, "the pin has no K/V behind it here: {r:?}");
        assert!(!rig.ctx.calls().iter().any(|k| matches!(k, CtxCall::Restore { .. })), "{:?}", rig.ctx.calls());
    }

    #[test]
    fn a_context_that_was_swapped_in_serves_a_new_session_from_the_pin() {
        let mut rig = Rig::new(BIG, true);
        let h = head(1, HEAD);
        let (mut a, mut b) = (Sess::new(1, h.clone()), Sess::new(2, h));
        let mut decoy = Sess::new(9, head(9, 100));
        rig.turn(&mut a, TAIL, GEN);
        rig.turn(&mut decoy, 3000, GEN); // parks A; the live context is the decoy's and holds none of the head
        assert_eq!(rig.cache.parked_len(), 1);
        rig.ctx.clear_calls();
        let r = rig.turn(&mut b, TAIL, GEN);
        assert!(r.swapped && r.pin_restored && !r.full_reprefill, "{r:?}");
        assert_eq!(r.prefilled_tokens, TAIL, "A's context came in, and B prefilled only what follows the head: {r:?}");
        let calls = rig.ctx.calls().to_vec();
        let ex = calls.iter().position(|c| matches!(c, CtxCall::Exchange { .. })).expect("the swap");
        assert!(calls[ex..].contains(&CtxCall::Restore { pos: HEAD }), "{calls:?}");
        assert_eq!(rig.cache.stats().pin_restores, 1);
    }

    #[test]
    fn a_new_session_parks_the_conversation_whose_rows_it_overwrites_so_switching_back_is_cheap() {
        let mut rig = Rig::new(BIG, true);
        let h = head(1, HEAD);
        let (mut a, mut b) = (Sess::new(1, h.clone()), Sess::new(2, h));
        rig.turn(&mut a, TAIL, GEN);
        rig.turn(&mut a, USER, GEN);
        let b1 = rig.turn(&mut b, TAIL, GEN);
        assert!(b1.pin_restored, "{b1:?}");
        assert_eq!(rig.events_of("park").len(), 1, "A was parked before B's tail overwrote its rows: {:?}", rig.events_of("park"));
        let a3 = rig.turn(&mut a, USER, GEN);
        assert_eq!(a3.prefilled_tokens, USER, "A comes back by a swap and prefills only its new tokens: {a3:?}");
        assert!(a3.swapped && !a3.pin_restored, "{a3:?}");
    }

    #[test]
    fn a_follow_up_in_the_same_session_does_not_touch_the_pin() {
        let mut rig = Rig::new(BIG, true);
        let mut a = Sess::new(1, head(1, HEAD));
        rig.turn(&mut a, TAIL, GEN);
        let a2 = rig.turn(&mut a, USER, GEN);
        assert_eq!((a2.prefilled_tokens, a2.pin_restored, a2.full_reprefill), (USER, false, false), "an append");
        assert_eq!((rig.cache.stats().pins, rig.cache.stats().pin_restores), (1, 0));
        assert_eq!(rig.events_of("park").len(), 0);
    }

    #[test]
    fn a_new_head_replaces_the_pin_and_a_session_on_the_old_head_then_prefills_everything() {
        let mut rig = Rig::new(0, true);
        let (mut a, mut c) = (Sess::new(1, head(1, HEAD)), Sess::new(3, head(2, HEAD + 10)));
        rig.turn(&mut a, TAIL, GEN);
        rig.turn(&mut c, TAIL, GEN);
        assert_eq!(rig.cache.pin_tokens(), HEAD + 10, "the new head's pin replaced the old one");
        let ev = rig.events_of("pin");
        assert_eq!((ev.len(), field(&ev[1], "tokens"), field(&ev[1], "replaced")), (2, HEAD + 10, HEAD), "{ev:?}");
        assert_eq!(rig.cache.stats().pins, 2);
        let mut a2 = Sess::new(4, head(1, HEAD));
        let r = rig.turn(&mut a2, TAIL, GEN);
        assert!(r.full_reprefill && !r.pin_restored, "the old head's pin is gone: {r:?}");
        assert_eq!(rig.cache.pin_tokens(), HEAD, "and it was pinned again");
    }

    #[test]
    fn a_restore_the_engine_refuses_drops_the_pin_and_the_request_is_served_by_a_full_prefill() {
        let mut rig = Rig::new(0, true);
        let h = head(1, HEAD);
        let (mut a, mut b) = (Sess::new(1, h.clone()), Sess::new(2, h));
        rig.turn(&mut a, TAIL, GEN);
        rig.ctx.refuse_restore(true);
        let r = rig.turn(&mut b, TAIL, GEN);
        assert!(r.full_reprefill && !r.pin_restored && r.prefilled_tokens == HEAD + TAIL, "{r:?}");
        let dropped = rig.events_of("pin_drop");
        assert_eq!(dropped.len(), 1, "{dropped:?}");
        assert!(dropped[0].contains("reason=restore_refused"), "{dropped:?}");
        assert_eq!(rig.cache.stats().pin_restores, 0);
        assert_eq!(rig.cache.pin_tokens(), HEAD, "the full prefill crossed the head and took a pin again");
    }

    #[test]
    fn the_fake_refuses_a_pin_rewind_that_skips_the_restore() {
        // The conv state cannot be rewound: restoring the pin is what makes the position H valid. A context truncated
        // to the head without it is incoherent and the next prefill fails.
        let mut ctx = FakeContext::new().with_sizes(KV, SNAP);
        let h = head(1, HEAD);
        let mut toks = h.clone();
        toks.extend(head(2, TAIL));
        ctx.prefill(&toks, 0).unwrap();
        ctx.truncate(HEAD);
        assert!(ctx.prefill(&head(3, 10), HEAD).is_err(), "a rewind without a restore is refused");
    }

    #[test]
    fn at_most_three_snapshots_are_alive_with_the_pin_the_two_checkpoints_and_never_a_fourth() {
        let mut rig = Rig::new(0, true);
        let h = head(1, HEAD);
        let (mut a, mut b) = (Sess::new(1, h.clone()), Sess::new(2, h));
        for _ in 0..3 {
            rig.turn(&mut a, USER, GEN);
            rig.turn(&mut b, USER, GEN);
        }
        assert!(rig.ctx.peak_snapshots() <= 3, "peak {}", rig.ctx.peak_snapshots());
        assert_eq!(rig.ctx.live_snapshots(), rig.cache.checkpoints().len() + 1, "the checkpoints and the pin, nothing else");
    }

    #[test]
    fn the_pin_is_counted_outside_the_parked_cap_and_nothing_else_does_not() {
        let mut rig = Rig::new(BIG, true);
        let mut a = Sess::new(1, head(1, HEAD));
        rig.turn(&mut a, TAIL, GEN);
        assert_eq!(rig.cache.pin_bytes(), SNAP + HEAD * TOKEN_BYTES, "a snapshot and the head's token list");
        assert_eq!(rig.cache.parked_bytes(), 0, "the pin is not an entry of the parked store");
        let mut decoy = Sess::new(9, head(9, 100));
        rig.turn(&mut decoy, 3000, GEN);
        let parked: usize = rig.cache.parked_bytes();
        assert!(parked > 0 && parked <= BIG, "{parked}");
        assert_eq!(rig.cache.pin_bytes(), SNAP + HEAD * TOKEN_BYTES, "parking does not move it");
    }

    #[test]
    fn a_cap_of_zero_and_a_cap_that_holds_one_entry_leave_the_pin_working() {
        // the cap that holds one 3,500-token entry (about 52 KB) and no more
        let mut rig = Rig::new(60_000, true);
        let h = head(1, HEAD);
        let (mut a, mut b) = (Sess::new(1, h.clone()), Sess::new(2, h));
        rig.turn(&mut a, TAIL, GEN);
        let r = rig.turn(&mut b, TAIL, GEN);
        assert!(r.pin_restored, "{r:?}");
        assert!(rig.cache.parked_bytes() <= 60_000);
        assert_eq!(rig.cache.pin_tokens(), HEAD, "the parked store's churn does not evict the pin");
    }

    #[test]
    fn clear_pin_and_with_pin_false_drop_it() {
        let mut rig = Rig::new(0, true);
        let mut a = Sess::new(1, head(1, HEAD));
        rig.turn(&mut a, TAIL, GEN);
        assert_eq!(rig.cache.pin_tokens(), HEAD);
        rig.cache.clear_pin();
        assert_eq!((rig.cache.pin_tokens(), rig.cache.pin_bytes()), (0, 0));
    }

    #[test]
    fn a_request_the_guard_refuses_takes_no_pin_and_restores_none() {
        let mut rig = Rig::new(0, true);
        let h = head(1, HEAD);
        let (mut a, b) = (Sess::new(1, h.clone()), Sess::new(2, h));
        rig.turn(&mut a, TAIL, GEN);
        let mut b = b;
        let req = b.request(TAIL);
        rig.ctx.clear_calls();
        let e = rig.cache.prepare_guarded_headed(&mut rig.ctx, "g", &req, HEAD, &mut |n, new| Err(ApiError::context_length_exceeded(format!("{n}+{new}"))));
        assert!(matches!(e, Err(PrepareError::Guard(_))));
        assert!(rig.ctx.calls().is_empty(), "the engine was not touched: {:?}", rig.ctx.calls());
        assert_eq!(rig.cache.stats().pin_restores, 0);
    }

    #[test]
    fn the_guard_sees_the_head_restore_numbers_not_a_full_prefill() {
        let mut rig = Rig::new(0, true);
        let h = head(1, HEAD);
        let (mut a, mut b) = (Sess::new(1, h.clone()), Sess::new(2, h));
        rig.turn(&mut a, TAIL, GEN);
        let req = b.request(TAIL);
        let mut seen = Vec::new();
        rig.cache.prepare_guarded_headed(&mut rig.ctx, "g", &req, HEAD, &mut |n, new| {
            seen.push((n, new));
            Ok(())
        }).unwrap();
        // asked once for the route (parking the live context first) and once by the plan: the same numbers both times
        assert!(!seen.is_empty() && seen.iter().all(|&s| s == (HEAD, TAIL)), "n_past is the head's end and the suffix is what follows it: {seen:?}");
    }

    #[test]
    fn a_live_context_whose_head_differs_from_the_pin_in_the_last_token_never_restores_the_pin() {
        // C's request reports no head, so the pin stays A's (head X) while the live context holds head Y, which
        // differs from X only in its last token. D then sends Y: it shares HEAD tokens with the live context and HEAD - 1
        // with the pin, so `plan`'s `pos <= lcp` would take the pin if `pin_for` let it through.
        let mut rig = Rig::new(0, true);
        let x = head(1, HEAD);
        let mut y = x.clone();
        y[HEAD - 1] ^= 1;
        let (mut a, mut c, mut d) = (Sess::new(1, x), Sess::new(3, y.clone()), Sess::new(4, y));
        rig.turn(&mut a, TAIL, GEN);
        rig.turn_head(&mut c, TAIL, GEN, 0);
        assert_eq!(rig.cache.pin_tokens(), HEAD, "A's pin is still the pin");
        rig.ctx.clear_calls();
        let r = rig.turn(&mut d, TAIL, GEN); // `turn` fails when the context is incoherent
        assert!(r.full_reprefill && !r.pin_restored && r.prefilled_tokens == HEAD + TAIL, "{r:?}");
        assert!(!rig.ctx.calls().iter().any(|k| matches!(k, CtxCall::Restore { .. })), "{:?}", rig.ctx.calls());
    }

    /// A pin of head 1, then a new head (2) whose snapshot `break_it` spoils; the rig parks, so the first session's
    /// context (parked by a decoy) is still around to prove the old pin works. Returns the rig and the first session.
    fn pin_then_spoiled_snapshot(break_it: impl Fn(&mut FakeContext)) -> (Rig, Sess) {
        let mut rig = Rig::new(BIG, true);
        let mut a = Sess::new(1, head(1, HEAD));
        rig.turn(&mut a, TAIL, GEN);
        let mut decoy = Sess::new(9, head(9, 100));
        rig.turn(&mut decoy, 3000, GEN); // parks A, so its rows are around once the pin is the only thing under test
        assert_eq!(rig.cache.parked_len(), 1);
        break_it(&mut rig.ctx);
        let mut c = Sess::new(3, head(2, HEAD + 10));
        let rc = rig.turn(&mut c, TAIL, GEN);
        assert!(rc.full_reprefill && rc.prefilled_tokens == HEAD + 10 + TAIL, "the request itself is served: {rc:?}");
        (rig, a)
    }

    fn the_old_pin_still_serves(mut rig: Rig) {
        let before = rig.cache.stats().pins;
        assert_eq!((rig.cache.pin_tokens(), before), (HEAD, 1), "the snapshot that could not be made left the pin as it was");
        assert_eq!(rig.events_of("pin").len(), 1, "no new pin line: {:?}", rig.events_of("pin"));
        rig.ctx.skew_snapshot_pos(0);
        rig.ctx.fail_snapshot(false);
        let mut b = Sess::new(2, head(1, HEAD));
        let r = rig.turn(&mut b, TAIL, GEN);
        assert!(r.pin_restored && r.prefilled_tokens == TAIL, "the old pin restores for its own head: {r:?}");
    }

    #[test]
    fn a_snapshot_the_engine_cannot_make_leaves_the_existing_pin_as_it_was() {
        let (rig, _) = pin_then_spoiled_snapshot(|c| c.fail_snapshot(true));
        the_old_pin_still_serves(rig);
    }

    #[test]
    fn a_snapshot_at_another_position_than_the_head_leaves_the_existing_pin_as_it_was() {
        let (rig, _) = pin_then_spoiled_snapshot(|c| c.skew_snapshot_pos(1));
        the_old_pin_still_serves(rig);
    }

    #[test]
    fn a_full_prefill_over_a_head_the_pin_already_holds_is_one_prefill_and_takes_no_second_snapshot() {
        let mut rig = Rig::new(0, true);
        let h = head(1, HEAD);
        let (mut a, mut b) = (Sess::new(1, h.clone()), Sess::new(2, h));
        rig.turn(&mut a, TAIL, GEN);
        let mut decoy = Sess::new(9, head(9, 100));
        rig.turn(&mut decoy, 3000, GEN); // no parking: nothing holds the head's rows now
        rig.ctx.clear_calls();
        let r = rig.turn(&mut b, TAIL, GEN);
        assert!(r.full_reprefill && !r.pin_restored, "{r:?}");
        let prefills: Vec<_> = rig.ctx.calls().iter().filter(|c| matches!(c, CtxCall::Prefill { .. })).cloned().collect();
        assert_eq!(prefills, [CtxCall::Prefill { from: 0, len: HEAD + TAIL }], "not split at the head: the pin already holds it");
        assert_eq!(rig.cache.stats().pins, 1, "no second snapshot of the same head");
        assert_eq!(rig.events_of("pin").len(), 1);
    }
}
