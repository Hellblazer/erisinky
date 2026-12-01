// Modified by Hal Hildebrand, 2026 (GPL-3.0-or-later).
//! A generation session: owns the context (tokens + KV/conv state on the GPU), prefill and decode loops.

use crate::engine::Engine;
use crate::metal::{CmdBuf, CmdBufWait};
use crate::sampler::{abort_on_nan, Sampler};
use crate::tokenizer::Tokenizer;
use objc2_metal::MTLCommandBuffer;
use std::collections::VecDeque;
use std::time::{Duration, Instant};

pub struct Session<'a> {
    pub eng: &'a Engine,
    pub tk: &'a Tokenizer,
    /// tokens whose K/V and conv state are in the cache
    pub n_past: usize,
    /// a sampled token not yet fed through the model (it becomes the first input of the next step)
    pending: Option<u32>,
    pub stats: Stats,
}

#[derive(Default, Clone, Copy)]
pub struct Stats { pub prompt_tokens: usize, pub prompt_time: Duration, pub gen_tokens: usize, pub gen_time: Duration,
                   /// largest activation buffer (decode arena + prefill arena) any prefill needed, bytes
                   pub peak_scratch: usize }

/// What `Session::prefill_until` did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Prefilled {
    /// How many of the `toks` given were fed; a pending sampled token that went in front of them is not counted.
    pub fed: usize,
    /// The greedy next token (argmax of the last position), present only when every token was fed.
    pub next: Option<u32>,
}

impl<'a> Session<'a> {
    pub fn new(eng: &'a Engine, tk: &'a Tokenizer) -> Session<'a> {
        eng.reset();
        Session { eng, tk, n_past: 0, pending: None, stats: Stats::default() }
    }

    /// Resume a session whose first `n_past` tokens are already committed in `eng`'s KV/conv cache.
    pub fn resume(eng: &'a Engine, tk: &'a Tokenizer, n_past: usize) -> Session<'a> {
        Session { eng, tk, n_past, pending: None, stats: Stats::default() }
    }

    pub fn ctx_left(&self) -> usize { self.eng.max_ctx.saturating_sub(self.n_past + 1) }

    /// Feed `toks` (preceded by any pending sampled token) through the model in prefill chunks.
    /// Returns the greedy next token (argmax of the last position); logits stay available in the engine.
    pub fn prefill(&mut self, toks: &[u32]) -> u32 {
        self.prefill_until(toks, &|| false).next.expect("an uncancellable prefill feeds every token")
    }

    /// `prefill` that asks `cancelled` before each chunk (`Engine::chunk` tokens) and stops when it says true. One chunk stays
    /// in flight while the next is encoded, and what is committed is always waited for, so what has been fed is exactly the
    /// chunks that completed: the context is left at that position (`n_past`), valid and with no logits (the logits are those of the last position of the last chunk, which was not fed). A pending sampled
    /// token travels in the first chunk, so that chunk is never cancelled in front of (it is a one-token prefix of a
    /// generation, not a prompt); every later chunk is asked.
    pub fn prefill_until(&mut self, toks: &[u32], cancelled: &dyn Fn() -> bool) -> Prefilled {
        let pending = self.pending.take();
        let mut all: Vec<u32> = pending.into_iter().collect();
        all.extend_from_slice(toks);
        assert!(!all.is_empty());
        assert!(self.n_past + all.len() < self.eng.max_ctx, "context full ({} tokens)", self.eng.max_ctx);
        let t0 = Instant::now();
        self.eng.tier_leave(self.n_past);       // (--kv-disk) a prefill attends through the whole cache in memory
        self.eng.set_tokens(self.n_past, &all);
        let (start, end) = (self.n_past, self.n_past + all.len());
        self.eng.reserve(end + 1, true);
        self.eng.ensure_batch(all.len().min(self.eng.chunk));
        self.stats.peak_scratch = self.stats.peak_scratch.max(self.eng.mem().1);
        // One chunk stays in flight while the next is encoded (the CPU encode overlaps the GPU), and the one before it is
        // waited for first, in order, so a failed chunk is not hidden behind a clean last one. `cancelled` is asked before
        // each chunk is encoded; whatever is already committed is waited for, so the position is exactly the chunks fed.
        let mut p0 = start;
        let mut inflight: VecDeque<CmdBuf> = VecDeque::new();
        while p0 < end {
            if !(p0 == start && pending.is_some()) && cancelled() {
                break;
            }
            let t = (end - p0).min(self.eng.chunk);
            let cb = self.eng.gpu.cmd();
            self.eng.encode_prefill(&cb, p0, t, p0 + t == end, true);
            cb.commit();
            inflight.push_back(cb);
            p0 += t;
            if inflight.len() > 1 {
                inflight.pop_front().unwrap().wait_ok();
            }
        }
        for cb in inflight { cb.wait_ok(); }
        self.n_past = p0;
        self.stats.prompt_tokens += p0 - start;
        self.stats.prompt_time += t0.elapsed();
        let fed = p0 - start - usize::from(pending.is_some());
        let next = (p0 == end).then(|| { abort_on_nan(self.eng.logits()); self.eng.token_at(end) });
        Prefilled { fed, next }
    }

    /// Generate up to `max` tokens after a prefill. `on_token` returns false to stop early.
    /// Greedy decoding is fully pipelined on the GPU: the argmax of step p is the embedding input of step p+1, so the CPU
    /// never sits between steps. Exactly two steps are kept in flight, so the in-flight step always processes the token
    /// just emitted: when generation stops, the context (KV + conv state) is exactly "everything emitted so far".
    /// Sampling reads the logits back each step.
    pub fn generate(&mut self, first: u32, max: usize, sampler: &mut Sampler, mut on_token: impl FnMut(u32) -> bool) -> usize {
        let t0 = Instant::now();
        let eng = self.eng;
        let eos = self.tk.eos;
        eng.release_batch();      // the prefill arena is not needed while generating
        let mut tok = if sampler.greedy() { first } else { sampler.sample_or_abort(eng.logits()) };
        let mut n = 1usize;
        let mut stop = tok == eos || !on_token(tok) || n >= max || self.ctx_left() < 2;
        if sampler.greedy() {
            if stop { self.pending = Some(tok); }
            else {
                eng.set_tokens(self.n_past, &[tok]);
                let mut inflight: VecDeque<(usize, CmdBuf)> = VecDeque::new();
                let step = |pos: usize| (pos, eng.step(pos, true, true));
                eng.gen_reserve(self.n_past);
                inflight.push_back(step(self.n_past));
                loop {
                    if inflight.len() < 2 {
                        let pos = inflight.back().unwrap().0 + 1;
                        if pos >= eng.gen_capacity() {
                            // the K/V buffers must grow (or, with --kv-disk, be re-sized): nothing may be in flight meanwhile
                            for (_, cb) in inflight.iter() { eng.wait_step(cb); }
                            eng.gen_reserve(pos);
                        }
                        inflight.push_back(step(pos));
                    }
                    let (pos, cb) = inflight.pop_front().unwrap();
                    eng.wait_step(&cb);
                    // the GPU argmax skips NaN, so a faulty row would still yield a token. The next step is in flight and may be
                    // overwriting the row, so this can read part of its logits: benign, a NaN in either row is a fault.
                    abort_on_nan(eng.logits());
                    self.n_past = pos + 1;
                    tok = eng.token_at(pos + 1);
                    n += 1;
                    stop = tok == eos || !on_token(tok) || n >= max || self.ctx_left() < 3;
                    if stop {
                        // the remaining in-flight step consumes `tok` (a real token): keep it in the context
                        match inflight.pop_front() {
                            Some((p2, cb2)) => { eng.wait_step(&cb2); self.n_past = p2 + 1; self.pending = None; }
                            None => self.pending = Some(tok),
                        }
                        break;
                    }
                }
            }
        } else {
            while !stop {
                eng.set_tokens(self.n_past, &[tok]);
                eng.gen_reserve(self.n_past);
                { let cb = eng.step(self.n_past, true, false); eng.wait_step(&cb); }
                self.n_past += 1;
                tok = sampler.sample_or_abort(eng.logits());
                n += 1;
                stop = tok == eos || !on_token(tok) || n >= max || self.ctx_left() < 2;
            }
            self.pending = Some(tok);
        }
        self.stats.gen_tokens += n;
        self.stats.gen_time += t0.elapsed();
        n
    }
}

/// Streams model output: hides protocol tokens, dims the reasoning, emits valid UTF-8 only.
pub struct Renderer { buf: Vec<u8>, pub thinking: bool, pub show_thinking: bool, pub raw: bool, think_note: bool }

impl Renderer {
    pub fn new(show_thinking: bool, raw: bool) -> Renderer { Renderer { buf: Vec::new(), thinking: false, show_thinking, raw, think_note: false } }

    pub fn push(&mut self, tk: &Tokenizer, t: u32, out: &mut impl std::io::Write) {
        if self.raw { self.emit(&tk.decode_bytes(t), out); return; }
        if tk.is_special(t) {
            let s = String::from_utf8_lossy(&tk.decode_bytes(t)).to_string();
            match s.as_str() {
                "<|content_thinking|>" => {
                    self.thinking = true;
                    if self.show_thinking { let _ = write!(out, "\x1b[2m"); } else if !self.think_note { let _ = write!(out, "\x1b[2m(thinking…)\x1b[0m "); self.think_note = true; }
                }
                "<|content_text|>" => { self.thinking = false; }
                "<|end_message|>" => { if self.thinking && self.show_thinking { let _ = write!(out, "\x1b[0m\n\n"); } self.thinking = false; }
                "<|message_model|>" | "<|content_model_end_sampling|>" => {}
                _ => { let _ = write!(out, "{s}"); }
            }
            let _ = out.flush();
            return;
        }
        if self.thinking && !self.show_thinking { return; }
        self.emit(&tk.decode_bytes(t), out);
    }

    fn emit(&mut self, bytes: &[u8], out: &mut impl std::io::Write) {
        self.buf.extend_from_slice(bytes);
        let valid = match std::str::from_utf8(&self.buf) { Ok(_) => self.buf.len(), Err(e) => e.valid_up_to() };
        if valid > 0 {
            let _ = out.write_all(&self.buf[..valid]);
            let _ = out.flush();
            self.buf.drain(..valid);
        }
        if self.buf.len() > 8 { self.buf.clear(); }
    }

    pub fn end(&mut self, out: &mut impl std::io::Write) {
        if self.thinking && self.show_thinking { let _ = write!(out, "\x1b[0m"); }
        let _ = out.flush();
    }
}
