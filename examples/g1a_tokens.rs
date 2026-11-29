// SPDX-License-Identifier: GPL-3.0-or-later
//! G1a token compare: the Rust renderer's prompt vs the reference render of T, as token ids.
//!
//! ```text
//! g1a_tokens -m MODEL.gguf --fixtures tests/fixtures/g1a --ref DIR [--mode request|direct] [FIXTURE...]
//! ```
//!
//! `DIR/<fixture>.txt` is the reference text from `tools/g1a_reference_render.py`. Two modes, two fixture
//! directories, one reference script:
//!
//! * `request` (default; `tests/fixtures/g1a`): the Rust side renders through the path the server uses:
//!   `parse_chat_request` -> `convert::render_prompt_segments` (`render_input` + `render_segments`), not the
//!   test-only mapper. The G1a fixtures keep only `messages`, `tools` and `reasoning_effort` (no `model`), so
//!   `"model":"inkling"` is spliced in as the first member, as `tests/openai_request_path.rs` does.
//! * `direct` (`tests/fixtures/g1a-direct`): the constructs the request layer refuses (image and audio parts,
//!   string and untyped parts, numeric effort, a call with no id, falsy argument forms). The fixture JSON goes
//!   through `tests/common`'s reference mapper straight to `render_segments`, with no request parser.
//!
//! A fixture whose name contains `refused` is one T refuses: the reference is `DIR/<fixture>.err`, and the Rust
//! side must refuse with the same message (a 400's message in `request` mode, the `RenderError` in `direct`).
//!
//! How both sides are tokenized (RDR-017: message bodies are plain text). The Rust ids are
//! `render::tokenize_segments`: template text with control tokens parsed, message text without. Transformers
//! renders one string and cannot say which parts came from the messages, so the reference ids are made from the
//! reference text with the segment boundaries of the Rust render, which is valid only when the two texts are
//! byte-equal; a fixture whose texts differ is `FAIL` and its ids come from the whole strings with control
//! tokens parsed, for the diagnostic window. Because equal text plus shared boundaries makes the id comparison
//! hold by construction, a fixture passes only if two more things hold: with no control literal in any message
//! text, the segmented ids equal the reference text encoded whole with control tokens parsed (what the earlier
//! harness compared); with one (a "hostile" fixture) the segmented ids must contain exactly the whole-string
//! encoding's control tokens less the ones the fixture's own strings plant (counted from the fixture JSON, not
//! the render), so the policy is exercised, visible and independent of the segmentation under test.
//!
//! One line per fixture: `<fixture> PASS`, or `<fixture> FAIL first_diff=<idx>` followed by indented lines with
//! both id windows. A length mismatch with equal prefix is a diff at `min(len)`. A fixture the Rust renderer
//! refuses, or with no reference text, is `FAIL` with the reason. The last line is
//! `SUMMARY pass=<n> fail=<n> hostile=<n> refused=<n>`, `hostile` counting the fixtures with a control literal in message
//! text and `refused` those T refused (a PASS); the exit status is 1 if any fixture failed.
//!
//! Only the GGUF header is read (`Gguf::open` maps the file and parses the kv and tensor tables; no tensor is
//! paged in). `Engine::load` is never called.

#[path = "../tests/common/mod.rs"]
mod common;

use inkling::gguf::Gguf;
use inkling::multistream::{parse_json, JVal};
use inkling::openai::render::render_segments;
use inkling::openai::convert::render_prompt_segments;
use inkling::openai::render::{segments_text, tokenize_segments, Segment};
use inkling::openai::request::parse_chat_request;
use inkling::tokenizer::Tokenizer;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

const WINDOW: usize = 6;

fn with_model(body: &str) -> String {
    let rest = body.trim_start().strip_prefix('{').expect("fixture is a JSON object");
    format!("{{\"model\": \"inkling\", {rest}")
}

fn text_of(tk: &Tokenizer, ids: &[u32]) -> String {
    let bytes: Vec<u8> = ids.iter().flat_map(|&i| tk.decode_bytes(i)).collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

fn window(tk: &Tokenizer, ids: &[u32], at: usize) -> String {
    let lo = at.saturating_sub(WINDOW);
    let hi = (at + WINDOW).min(ids.len());
    format!("[{lo}..{hi}) of {} {:?} {:?}", ids.len(), &ids[lo..hi], text_of(tk, &ids[lo..hi]))
}

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Request,
    Direct,
}

/// The Rust render of one fixture: segments, or the refusal message.
fn rust_prompt(mode: Mode, body: &str) -> Result<Vec<Segment>, String> {
    match mode {
        Mode::Request => {
            let req = parse_chat_request(with_model(body).as_bytes()).map_err(|e| format!("parse: {e}"))?;
            render_prompt_segments(&req).map_err(|e| e.message)
        }
        Mode::Direct => {
            let d = parse_json(body).map_err(|e| format!("fixture is not JSON: {e}"))?;
            let (msgs, tools, effort) = common::reference_input(&d);
            render_segments(&msgs, &tools, effort.as_ref()).map_err(|e| e.0)
        }
    }
}

/// Number of control tokens among `ids`.
fn n_special(tk: &Tokenizer, ids: &[u32]) -> usize {
    ids.iter().filter(|&&i| tk.is_special(i)).count()
}

/// True if a message-text segment holds a literal that would be a control token if parsed.
fn is_hostile(tk: &Tokenizer, segs: &[Segment]) -> bool {
    segs.iter().any(|s| matches!(s, Segment::Body(b) if n_special(tk, &tk.encode(b, true)) > 0))
}

/// Control tokens that the fixture's own strings (every JSON key and string value, so message text, argument
/// strings and tool declarations) would become if parsed: counted from the fixture, not from the render, so it
/// does not depend on how the render was segmented. A hostile fixture is written so that each such string
/// reaches the prompt exactly once.
fn planted_specials(tk: &Tokenizer, v: &JVal) -> usize {
    match v {
        JVal::Str(s) => n_special(tk, &tk.encode(s, true)),
        JVal::Arr(a) => a.iter().map(|x| planted_specials(tk, x)).sum(),
        JVal::Obj(p) => p.iter().map(|(k, x)| n_special(tk, &tk.encode(k, true)) + planted_specials(tk, x)).sum(),
        _ => 0,
    }
}

/// `reference` cut at the segment boundaries of `segs` (whose text equals `reference`) and tokenized per kind.
fn tokenize_like(tk: &Tokenizer, segs: &[Segment], reference: &str) -> Vec<u32> {
    let mut at = 0;
    let mut ids = Vec::new();
    for s in segs {
        let piece = &reference[at..at + s.text().len()];
        at += piece.len();
        match s {
            Segment::Template(_) => ids.extend(tk.encode(piece, true)),
            Segment::Body(_) => ids.extend(tk.encode(piece, false)),
        }
    }
    ids
}

fn usage() -> ExitCode {
    eprintln!("usage: g1a_tokens -m MODEL.gguf --fixtures DIR --ref DIR [--mode request|direct] [FIXTURE...]");
    ExitCode::from(2)
}

fn main() -> ExitCode {
    let (mut model, mut fixtures, mut refs): (Option<String>, Option<PathBuf>, Option<PathBuf>) = (None, None, None);
    let mut only: Vec<String> = Vec::new();
    let mut mode = Mode::Request;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "-m" => model = args.next(),
            "--fixtures" => fixtures = args.next().map(PathBuf::from),
            "--ref" => refs = args.next().map(PathBuf::from),
            "--mode" => match args.next().as_deref() {
                Some("request") => mode = Mode::Request,
                Some("direct") => mode = Mode::Direct,
                _ => return usage(),
            },
            s if s.starts_with('-') => return usage(),
            _ => only.push(a),
        }
    }
    let (Some(model), Some(fixtures), Some(refs)) = (model, fixtures, refs) else { return usage() };

    let g = Gguf::open(&model).unwrap_or_else(|e| panic!("{model}: {e}"));
    let tk = Tokenizer::load(&g);

    let mut names: Vec<String> = fs::read_dir(&fixtures)
        .unwrap_or_else(|e| panic!("{}: {e}", fixtures.display()))
        .filter_map(|e| {
            let p = e.ok()?.path();
            (p.extension()? == "json").then(|| p.file_stem().unwrap().to_string_lossy().into_owned())
        })
        .collect();
    names.sort();
    if !only.is_empty() {
        for n in &only {
            assert!(names.contains(n), "no such fixture: {n}");
        }
        names = only;
    }
    assert!(!names.is_empty(), "{}: no fixtures", fixtures.display());

    let (mut pass, mut fail, mut hostile, mut refused) = (0usize, 0usize, 0usize, 0usize);
    for n in &names {
        let body = fs::read_to_string(fixtures.join(format!("{n}.json"))).expect("read fixture");
        let want_refusal = n.contains("refused");
        // T refused it: the reference is the message, and the Rust side must refuse with the same one
        let err_path = Path::new(&refs).join(format!("{n}.err"));
        if err_path.exists() || want_refusal {
            let reference = fs::read_to_string(&err_path);
            match (rust_prompt(mode, &body), reference) {
                (Err(rust), Ok(t)) if rust == t => {
                    println!("{n} PASS");
                    pass += 1;
                    refused += 1;
                }
                (Err(rust), Ok(t)) => {
                    println!("{n} FAIL refusal_differs\n  rust: {rust}\n  ref:  {t}");
                    fail += 1;
                }
                (Ok(_), _) => {
                    println!("{n} FAIL rust_rendered_what_T_refused");
                    fail += 1;
                }
                (Err(rust), Err(e)) => {
                    println!("{n} FAIL no_reference_refusal ({e}); rust refused: {rust}");
                    fail += 1;
                }
            }
            continue;
        }
        let reference = fs::read_to_string(Path::new(&refs).join(format!("{n}.txt")));
        let (segs, reference) = match (rust_prompt(mode, &body), reference) {
            (Ok(r), Ok(t)) => (r, t),
            (Err(e), _) => {
                println!("{n} FAIL rust_refused: {e}");
                fail += 1;
                continue;
            }
            (_, Err(e)) => {
                println!("{n} FAIL no_reference_text ({e})");
                fail += 1;
                continue;
            }
        };
        let rust_text = segments_text(&segs);
        let a = tokenize_segments(&tk, &segs);
        let whole_ref = tk.encode(&reference, true);
        let host = is_hostile(&tk, &segs);
        hostile += host as usize;
        // the reference ids: its own text cut at the Rust segment boundaries when the texts agree
        let (b, why) = if rust_text == reference {
            let b = tokenize_like(&tk, &segs, &reference);
            let planted = parse_json(&body).map(|d| planted_specials(&tk, &d)).unwrap_or(0);
            let why = if host || planted > 0 {
                // the control tokens of the segmented ids are the whole text's less the ones the messages planted
                if (planted > 0) != host {
                    Some("hostile_fixture_and_render_disagree")
                } else {
                    (n_special(&tk, &a) + planted != n_special(&tk, &whole_ref)).then_some("hostile_not_defused")
                }
            } else {
                (a != whole_ref).then_some("segmented_ids_differ_from_whole_text")
            };
            (b, why)
        } else {
            (whole_ref, Some("text_differs"))
        };
        match a.iter().zip(&b).position(|(x, y)| x != y).or((a.len() != b.len()).then(|| a.len().min(b.len()))) {
            None if why.is_none() => {
                println!("{n} PASS");
                pass += 1;
            }
            at => {
                let i = at.unwrap_or_else(|| rust_text.bytes().zip(reference.bytes()).position(|(x, y)| x != y).unwrap_or(0));
                println!("{n} FAIL first_diff={i} {}", why.unwrap_or(""));
                println!("  rust: {}", window(&tk, &a, i));
                println!("  ref:  {}", window(&tk, &b, i));
                fail += 1;
            }
        }
    }
    println!("SUMMARY pass={pass} fail={fail} hostile={hostile} refused={refused}");
    if fail == 0 { ExitCode::SUCCESS } else { ExitCode::FAILURE }
}
