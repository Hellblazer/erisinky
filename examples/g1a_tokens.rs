// SPDX-License-Identifier: GPL-3.0-or-later
//! G1a token compare: the Rust renderer's prompt vs the reference render of T, both tokenized by
//! `Tokenizer::encode`.
//!
//! ```text
//! g1a_tokens -m MODEL.gguf --fixtures tests/fixtures/g1a --ref DIR [FIXTURE...]
//! ```
//!
//! `DIR/<fixture>.txt` is the reference text from `tools/g1a_reference_render.py`. The Rust side renders
//! through the path the server uses: `parse_chat_request` -> `convert::render_prompt` (`render_input` +
//! `render_chat`), not the test-only mapper. The G1a fixtures keep only `messages`, `tools` and
//! `reasoning_effort` (no `model`), so `"model":"inkling"` is spliced in as the first member, as
//! `tests/openai_request_path.rs` does.
//!
//! One line per fixture: `<fixture> PASS`, or `<fixture> FAIL first_diff=<idx>` followed by indented lines with
//! both id windows. A length mismatch with equal prefix is a diff at `min(len)`. A fixture the Rust renderer
//! refuses, or with no reference text, is `FAIL` with the reason. The last line is
//! `SUMMARY pass=<n> fail=<n>`; the exit status is 1 if any fixture failed.
//!
//! Only the GGUF header is read (`Gguf::open` maps the file and parses the kv and tensor tables; no tensor is
//! paged in). `Engine::load` is never called.

use inkling::gguf::Gguf;
use inkling::openai::convert::render_prompt;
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

fn rust_prompt(body: &str) -> Result<String, String> {
    let req = parse_chat_request(with_model(body).as_bytes()).map_err(|e| format!("parse: {e}"))?;
    render_prompt(&req).map_err(|e| format!("render: {e}"))
}

fn usage() -> ExitCode {
    eprintln!("usage: g1a_tokens -m MODEL.gguf --fixtures DIR --ref DIR [FIXTURE...]");
    ExitCode::from(2)
}

fn main() -> ExitCode {
    let (mut model, mut fixtures, mut refs): (Option<String>, Option<PathBuf>, Option<PathBuf>) = (None, None, None);
    let mut only: Vec<String> = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "-m" => model = args.next(),
            "--fixtures" => fixtures = args.next().map(PathBuf::from),
            "--ref" => refs = args.next().map(PathBuf::from),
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

    let (mut pass, mut fail) = (0usize, 0usize);
    for n in &names {
        let body = fs::read_to_string(fixtures.join(format!("{n}.json"))).expect("read fixture");
        let reference = fs::read_to_string(Path::new(&refs).join(format!("{n}.txt")));
        let (rust, reference) = match (rust_prompt(&body), reference) {
            (Ok(r), Ok(t)) => (r, t),
            (Err(e), _) => {
                println!("{n} FAIL rust_{e}");
                fail += 1;
                continue;
            }
            (_, Err(e)) => {
                println!("{n} FAIL no_reference_text ({e})");
                fail += 1;
                continue;
            }
        };
        let (a, b) = (tk.encode(&rust, true), tk.encode(&reference, true));
        match a.iter().zip(&b).position(|(x, y)| x != y).or((a.len() != b.len()).then(|| a.len().min(b.len()))) {
            None => {
                println!("{n} PASS");
                pass += 1;
            }
            Some(i) => {
                println!("{n} FAIL first_diff={i}");
                println!("  rust: {}", window(&tk, &a, i));
                println!("  ref:  {}", window(&tk, &b, i));
                fail += 1;
            }
        }
    }
    println!("SUMMARY pass={pass} fail={fail}");
    if fail == 0 { ExitCode::SUCCESS } else { ExitCode::FAILURE }
}
