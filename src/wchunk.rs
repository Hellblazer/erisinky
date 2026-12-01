// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Hal Hildebrand

//! Splitting the mapped GGUF into several Metal buffers when one buffer cannot span the file.
//!
//! A no-copy `MTLBuffer` over the whole mapping fails when the file is larger than the device's `maxBufferLength` (13.3 GiB
//! on a 24 GB M5 Pro, against a 16.3 GiB model). The kernels address weights as `buffer(0)` + a 64-bit byte offset, so the
//! fix lives on the host: the map is cut into page-aligned chunks, each wrapped as its own buffer, and every tensor carries
//! (chunk, chunk-relative offset). A dispatch binds the chunk of the tensors it reads at index 0 and passes the rebased offset.
//!
//! Cuts fall only between *groups* of tensors: all the weights of one layer, the token embedding, the output head. No
//! dispatch reads across groups, so none ever needs two chunks.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WChunk { pub start: usize, pub len: usize }

#[inline] fn up(x: usize, page: usize) -> usize { x.div_ceil(page) * page }
#[inline] fn down(x: usize, page: usize) -> usize { x / page * page }

/// Cut `[0, map_len)` into chunks of at most `limit` bytes (`limit` and `page` in bytes, `limit` a multiple of `page`, at
/// least two pages). `groups[i]` lists the `(file offset, byte length)` of every tensor group `i` reads from the weight
/// buffer. Returns the chunks and, per group, the index of the chunk that holds all of it. When `map_len <= limit` there is
/// one chunk, `[0, map_len)`: the same buffer the engine always had. Chunks start page-aligned a little before their first
/// tensor and may overlap the previous chunk by up to a page. Groups are packed into `limit - page`, so each chunk reaches
/// one page past its last tensor (or to the end of the map): a kernel's read-ahead never leaves the buffer.
pub fn plan(groups: &[Vec<(u64, u64)>], map_len: usize, limit: usize, page: usize) -> Result<(Vec<WChunk>, Vec<usize>), String> {
    assert!(limit >= 2 * page && limit % page == 0 && map_len % page == 0);
    let usable = limit - page;
    if map_len <= limit { return Ok((vec![WChunk { start: 0, len: map_len }], vec![0; groups.len()])); }
    // span of each group; groups with no tensors need no chunk
    let mut spans: Vec<(usize, usize, usize)> = groups.iter().enumerate()
        .filter(|(_, g)| !g.is_empty())
        .map(|(i, g)| (g.iter().map(|t| t.0).min().unwrap() as usize, g.iter().map(|t| (t.0 + t.1) as usize).max().unwrap(), i))
        .collect();
    spans.sort();
    // atoms: groups whose spans overlap (an interleaved file layout) cannot be separated, so they are cut as one
    let mut atoms: Vec<(usize, usize, Vec<usize>)> = Vec::new();
    for (s, e, i) in spans {
        match atoms.last_mut() {
            Some(a) if s < a.1 => { a.1 = a.1.max(e); a.2.push(i); }
            _ => atoms.push((s, e, vec![i])),
        }
    }
    let gib = |b: usize| b as f64 / (1u64 << 30) as f64;
    let mut chunks: Vec<WChunk> = Vec::new();
    let mut of_group = vec![0usize; groups.len()];
    let mut cur: Option<(usize, usize)> = None;   // (aligned start, aligned end) of the chunk being filled
    let flush = |chunks: &mut Vec<WChunk>, c: (usize, usize)| {
        let end = (c.1 + page).min(map_len);
        chunks.push(WChunk { start: c.0, len: end - c.0 });
    };
    for (s, e, gs) in &atoms {
        let (as_, ae) = (down(*s, page), up(*e, page));
        if ae - as_ > usable {
            return Err(format!("a tensor group of {:.2} GiB (file bytes {s}..{e}) does not fit one Metal buffer of at most {:.2} GiB \
                                (less one page); its tensors are read by one dispatch, so it cannot be split", gib(ae - as_), gib(limit)));
        }
        match cur {
            Some(c) if ae - c.0 <= usable => cur = Some((c.0, ae.max(c.1))),
            Some(c) => { flush(&mut chunks, c); cur = Some((as_, ae)); }
            None => cur = Some((as_, ae)),
        }
        for &i in gs { of_group[i] = chunks.len(); }
    }
    if let Some(c) = cur { flush(&mut chunks, c); }
    Ok((chunks, of_group))
}

#[cfg(test)]
mod tests {
    use super::*;
    const P: usize = 16384;

    #[test]
    fn one_chunk_when_it_fits() {
        let (c, g) = plan(&[vec![(100, 50)], vec![(200, 50)]], 10 * P, 10 * P, P).unwrap();
        assert_eq!(c, vec![WChunk { start: 0, len: 10 * P }]);
        assert_eq!(g, vec![0, 0]);
    }

    #[test]
    fn cuts_between_groups_and_covers_every_group() {
        // 10 groups of 2.5 pages laid end to end, limit 6 pages
        let groups: Vec<Vec<(u64, u64)>> = (0..10).map(|i| vec![((i * 5 * P / 2) as u64, (5 * P / 2) as u64)]).collect();
        let map_len = 25 * P;
        let (chunks, of) = plan(&groups, map_len, 6 * P, P).unwrap();
        assert!(chunks.len() > 1);
        for c in &chunks { assert!(c.start % P == 0 && c.len % P == 0 && c.len <= 6 * P && c.start + c.len <= map_len); }
        for (i, g) in groups.iter().enumerate() {
            let c = chunks[of[i]];
            for &(o, n) in g { assert!(o as usize >= c.start && (o + n) as usize <= c.start + c.len, "group {i}"); }
        }
    }

    #[test]
    fn every_chunk_reaches_a_page_past_its_last_tensor_unless_the_map_ends() {
        // groups of exactly usable size: packing them into `limit` itself would clip the page after the last one
        let groups: Vec<Vec<(u64, u64)>> = (0..6).map(|i| vec![((i * 3 * P) as u64, (3 * P) as u64)]).collect();
        let map_len = 18 * P;
        let (chunks, of) = plan(&groups, map_len, 4 * P, P).unwrap();
        assert_eq!(chunks.len(), 6);
        for (i, g) in groups.iter().enumerate() {
            let c = chunks[of[i]];
            let last = (g[0].0 + g[0].1) as usize;
            assert!(c.start + c.len >= (last + P).min(map_len), "group {i}: chunk {c:?} stops short of one page past byte {last}");
            assert!(c.len <= 4 * P);
        }
    }

    #[test]
    fn a_group_of_the_whole_limit_does_not_fit() {
        assert!(plan(&[vec![(0, 4 * P as u64)]], 10 * P, 4 * P, P).is_err());
        assert!(plan(&[vec![(0, 3 * P as u64)]], 10 * P, 4 * P, P).is_ok());
    }

    #[test]
    fn interleaved_groups_are_one_atom() {
        // groups 0 and 1 interleave: their spans overlap, so they must share a chunk
        let groups = vec![vec![(0, 3 * P as u64), (6 * P as u64, P as u64)], vec![(3 * P as u64, 3 * P as u64)], vec![(8 * P as u64, 2 * P as u64)]];
        let (chunks, of) = plan(&groups, 10 * P, 8 * P, P).unwrap();
        assert_eq!(of[0], of[1]);
        assert!(chunks[of[0]].len >= 7 * P);
    }

    #[test]
    fn oversized_group_is_an_error() {
        let e = plan(&[vec![(0, 9 * P as u64)]], 10 * P, 4 * P, P).unwrap_err();
        assert!(e.contains("does not fit"), "{e}");
    }
}
