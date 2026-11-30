//! Parked contexts: the store behind `PrefixCache`'s swap. A parked context is a host copy of what the engine needs to
//! carry on where it stopped: `tokens`, `kv` (the full-attention K/V rows for them), `tip` (a snapshot with logits at
//! the last position: conv state cannot be rewound, so a swapped-in context needs a snapshot at exactly its end) and
//! `cks` (the live context's checkpoints at the time).
//!
//! An entry costs its K/V bytes, its token list and every snapshot. The LRU keeps the sum at or under `cap`: `insert`
//! refuses an entry that would pass it, and the caller makes room first by evicting. An entry's place in the order is
//! when its conversation last gave up the live slot; a swap-in is not a use of the rest. Weak entries (rules in
//! `prefix.rs`) go first when room is needed.

use super::engine_api::{KvCopy, SnapshotInfo};
use std::collections::VecDeque;

/// A context shorter than this is not parked: it holds three snapshots of about 164 MiB however short it is, which is
/// more of the cap than the few seconds of prefill it saves.
pub const MIN_PARK_TOKENS: usize = 2048;

/// A context that shares more than this many tokens with a request beyond its head, and is still not the context the
/// request is served from, is probably a stale copy of the request's own conversation (its early history was
/// rewritten, as by a compression). Two sessions share about 450 tokens past the tool declaration; a rewritten
/// session keeps its whole system message, about 3,500.
pub const STALE_SHARE_TOKENS: usize = 1024;

/// Bytes a token takes in a parked context's token list.
pub const TOKEN_BYTES: usize = std::mem::size_of::<u32>();

pub struct Checkpoint<S> {
    pub pos: usize,
    pub snap: S,
}

pub struct Parked<S> {
    pub tokens: Vec<u32>,
    pub kv: KvCopy,
    pub tip: S,
    /// Ascending by position, as `PrefixCache` holds them.
    pub cks: Vec<Checkpoint<S>>,
    /// Requests the conversation had been served when it was parked.
    pub turns: usize,
    /// The conversation had been swapped in at least once: it has been seen to alternate with another.
    pub resumed: bool,
    /// Served once (a side request) or the likely stale copy of the live conversation. Evicted before any other, and
    /// never evicts a strong one.
    pub weak: bool,
}

impl<S: SnapshotInfo> Parked<S> {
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

    /// Put `p` in as the newest. Refused, and returned, when it would take the total past `cap`.
    pub fn insert(&mut self, p: Parked<S>) -> Result<(), Parked<S>> {
        let size = p.size();
        if self.total + size > self.cap {
            return Err(p);
        }
        self.total += size;
        self.entries.push_back((size, p));
        Ok(())
    }

    /// Remove the entry at `i` (oldest is 0), with its size.
    pub fn take(&mut self, i: usize) -> Option<(usize, Parked<S>)> {
        let (size, p) = self.entries.remove(i)?;
        self.total -= size;
        Some((size, p))
    }

    #[cfg(test)]
    pub fn evict_oldest(&mut self) -> Option<(usize, Parked<S>)> {
        self.take(0)
    }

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
        let back = l.insert(entry(2, 40, 0)).unwrap_err(); // 54, and 64 + 54 > 100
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
