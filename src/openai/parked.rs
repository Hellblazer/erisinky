// SPDX-License-Identifier: GPL-3.0-or-later
//! Parked contexts (RDR-017 Decision 4, bead gj36.3.1): the store behind `PrefixCache`'s swap. The live context is the
//! only one the engine can decode with; a context that is set aside is a host copy of what the engine would need to
//! carry on from where it stopped, kept in a byte-capped LRU.
//!
//! A parked context holds four things:
//! - `tokens`: the token list the context held when it was parked (the prompt and what was generated after it),
//! - `kv`: the full-attention K/V rows for those positions, a host copy (`KvCopy`, about 32 KiB a token),
//! - `tip`: a snapshot (conv state, window ring, logits) taken at the last of those positions. Conv state cannot be
//!   rewound, so a context swapped back in needs a snapshot at exactly its end to carry on from there, as the live
//!   context carries on from its own end. This is the one snapshot beyond the two checkpoints the bead names, and
//!   it is why a switch back to a conversation prefills only the new suffix instead of the last generation again,
//! - `cks`: the live context's checkpoints at the time (the end of its current prompt and of the one before it), so
//!   that a retry or a divergence inside the last turn still has something to restore.
//!
//! Size and order. An entry costs its K/V bytes, its token list and every snapshot. The LRU keeps the sum of those at or
//! under `cap` at all times: `insert` refuses an entry that would pass it, and the caller (`PrefixCache`) makes room
//! first, by evicting the oldest. "Used" means parked: an entry's place in the order is when its conversation last
//! gave up the live slot, and taking an entry out (a swap-in) is not a use of what is left.
//!
//! Weak entries (bead 2k83; the rules are in `prefix.rs`, "Weak and strong"). qwen-code sends side requests
//! (compression, a forked agent, a recap) that share nothing with the main conversation, and a client that rewrites its
//! early history leaves a stale context behind. Parking them in plain LRU order would push a live main conversation out
//! for a context that will not be resumed (a 60 to 90 second re-prefill for the main). Weak entries go first when room
//! is needed, and a weak context is parked only if weak entries alone can make the room. Strong entries are the LRU as
//! before and never age.

use super::engine_api::{KvCopy, SnapshotInfo};
use std::collections::VecDeque;

/// A context shorter than this is not parked. Each parked context holds three snapshots of about 164 MiB however short
/// it is, so a short one (the side requests of qwen-code, a title or a recap) would use about half a GiB of the cap to
/// save under three seconds of prefill (2,048 tokens at 762 tok/s), and would push out a main conversation.
pub const MIN_PARK_TOKENS: usize = 2048;

/// A context that shares more than this many tokens with a request beyond the head of the prompt, and is still not the
/// context the request is served from, is probably a stale version of the request's own conversation (its early
/// history was rewritten, as by a compression), not another conversation. Measured on the captured qwen-code
/// sessions: two sessions share about 450 tokens past the tool declaration (the opening of the system message); one
/// session whose history was rewritten keeps its whole system message, about 3,500.
pub const STALE_SHARE_TOKENS: usize = 1024;

/// Bytes a token takes in a parked context's token list.
pub const TOKEN_BYTES: usize = std::mem::size_of::<u32>();

/// A snapshot and the position it describes.
pub struct Checkpoint<S> {
    pub pos: usize,
    pub snap: S,
}

/// One parked context. See the module doc.
pub struct Parked<S> {
    pub tokens: Vec<u32>,
    pub kv: KvCopy,
    pub tip: S,
    /// Ascending by position, as `PrefixCache` holds them.
    pub cks: Vec<Checkpoint<S>>,
    /// How many requests the conversation had been served when it was parked (1 for a context that was only ever
    /// prefilled once).
    pub turns: usize,
    /// The conversation had been swapped in from the store at least once: it has been seen to alternate with another,
    /// which a side agent that runs once and ends never does.
    pub resumed: bool,
    /// Parked on weak terms (bead 2k83): a context that was served once (a side request: a recap, a title, a
    /// compression call) or that looks like the stale pre-rewrite version of the live conversation. A weak entry is
    /// evicted before any other, and never evicts a strong one to get in.
    pub weak: bool,
}

impl<S: SnapshotInfo> Parked<S> {
    /// What the entry counts against the cap: the K/V copy, the token list and every snapshot.
    pub fn size(&self) -> usize {
        self.kv.size() + self.tokens.len() * TOKEN_BYTES + self.tip.size() + self.cks.iter().map(|c| c.snap.size()).sum::<usize>()
    }
}

/// A byte-capped LRU of parked contexts, oldest first.
pub struct ParkedLru<S> {
    cap: usize,
    total: usize,
    entries: VecDeque<(usize, Parked<S>)>,
}

impl<S: SnapshotInfo> ParkedLru<S> {
    /// `cap` is in bytes; 0 holds nothing (parking is off).
    pub fn new(cap: usize) -> Self {
        ParkedLru { cap, total: 0, entries: VecDeque::new() }
    }

    pub fn cap(&self) -> usize {
        self.cap
    }

    /// Bytes held now. Never more than `cap`.
    pub fn total(&self) -> usize {
        self.total
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The entries, oldest first.
    pub fn iter(&self) -> impl Iterator<Item = &Parked<S>> {
        self.entries.iter().map(|(_, p)| p)
    }

    /// Put `p` in as the newest. Refused (and returned) when it would take the total past the cap, so the cap holds
    /// whatever the caller does.
    pub fn insert(&mut self, p: Parked<S>) -> Result<(), Parked<S>> {
        let size = p.size();
        if self.total + size > self.cap {
            return Err(p);
        }
        self.total += size;
        self.entries.push_back((size, p));
        Ok(())
    }

    /// Remove and return the entry at `i` (oldest is 0).
    pub fn take(&mut self, i: usize) -> Option<(usize, Parked<S>)> {
        let (size, p) = self.entries.remove(i)?;
        self.total -= size;
        Some((size, p))
    }

    /// Remove and return the least recently parked entry with its size.
    #[cfg(test)]
    pub fn evict_oldest(&mut self) -> Option<(usize, Parked<S>)> {
        self.take(0)
    }

    /// Drop everything.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.total = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A snapshot that is only a size.
    struct Sz(usize);

    impl SnapshotInfo for Sz {
        fn pos(&self) -> usize {
            0
        }
        fn has_logits(&self) -> bool {
            true
        }
        fn size(&self) -> usize {
            self.0
        }
    }

    /// An entry of `kv` bytes of K/V, a tip of 10 and `cks` checkpoints of 10 each: `kv + 10 + 10 * cks` bytes.
    fn entry(tag: u32, kv: usize, cks: usize) -> Parked<Sz> {
        Parked {
            tokens: vec![tag],
            kv: KvCopy::of_size(1, kv),
            tip: Sz(10),
            cks: (0..cks).map(|i| Checkpoint { pos: i, snap: Sz(10) }).collect(),
            turns: 2,
            resumed: false,
            weak: false,
        }
    }

    fn tags(l: &ParkedLru<Sz>) -> Vec<u32> {
        l.iter().map(|p| p.tokens[0]).collect()
    }

    #[test]
    fn an_entry_costs_its_kv_its_tokens_and_every_snapshot() {
        // `entry` holds one token: 4 bytes
        assert_eq!(entry(1, 100, 2).size(), 100 + 4 + 10 + 20);
        assert_eq!(entry(1, 0, 0).size(), 4 + 10);
        let mut long = entry(1, 0, 0);
        long.tokens = vec![0; 1000];
        assert_eq!(long.size(), 4000 + 10, "the token list is held too, at four bytes a token");
    }

    #[test]
    fn the_total_follows_inserts_and_takes() {
        let mut l = ParkedLru::new(1000);
        l.insert(entry(1, 100, 2)).ok().unwrap();
        l.insert(entry(2, 50, 0)).ok().unwrap();
        assert_eq!((l.total(), l.len()), (134 + 64, 2));
        let (size, p) = l.take(0).unwrap();
        assert_eq!((size, p.tokens[0], l.total()), (134, 1, 64));
        assert!(l.take(5).is_none());
        assert_eq!(l.total(), 64);
    }

    #[test]
    fn entries_come_out_oldest_first_and_the_newest_is_last() {
        let mut l = ParkedLru::new(1000);
        for t in 1..=3 {
            l.insert(entry(t, 10, 0)).ok().unwrap();
        }
        assert_eq!(tags(&l), vec![1, 2, 3]);
        assert_eq!(l.evict_oldest().unwrap().1.tokens[0], 1);
        assert_eq!(tags(&l), vec![2, 3]);
    }

    #[test]
    fn an_insert_past_the_cap_is_refused_and_changes_nothing() {
        let mut l = ParkedLru::new(100);
        l.insert(entry(1, 50, 0)).ok().unwrap(); // 64
        let back = l.insert(entry(2, 40, 0)).err().expect("64 + 54 > 100"); // 54
        assert_eq!(back.tokens[0], 2);
        assert_eq!((l.total(), l.len()), (64, 1));
        // exactly the cap is allowed
        l.insert(entry(3, 22, 0)).ok().unwrap(); // 36
        assert_eq!(l.total(), 100);
    }

    #[test]
    fn a_cap_of_zero_holds_nothing() {
        let mut l: ParkedLru<Sz> = ParkedLru::new(0);
        assert!(l.insert(entry(1, 0, 0)).is_err());
        assert!(l.is_empty());
    }

    #[test]
    fn clear_empties_the_store_and_the_total() {
        let mut l = ParkedLru::new(1000);
        l.insert(entry(1, 10, 0)).ok().unwrap();
        l.clear();
        assert_eq!((l.total(), l.len()), (0, 0));
    }
}
