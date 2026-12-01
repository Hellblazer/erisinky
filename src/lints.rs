// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Hal Hildebrand

//! Source-scan lints: checks on this crate's own source that the type system cannot make, run as tests.
//!
//! Every lint sees all of `src/`, at any depth (`sources`), through two views of each file with the code behind
//! `#[cfg(test)]` removed: `code` (comments, string and char literals blanked, so a word in a comment or a string is never
//! a call and a brace in a string never unbalances a body) and `text` (comments blanked, strings kept, for a lint that
//! names a string argument). Both views have the file's length and line numbers. The lint on lint-silencing attributes also
//! reads `all_code` (nothing cut) and `tests/` and `examples/` (`all_sources`).
//!
//! A lint is `fn(&[Source]) -> Result<..., String>`, so a test can run it over the real tree plus a planted file and require
//! the failure (`a_violation_planted_in_openai_fails_*`); a rule that only ever passed has not been shown to bite.
//!
//! "Never call X outside Y" is not here: that is `clippy.toml` (`disallowed-methods`), which sees calls and not words. The
//! raw command-buffer wait is the one such rule. Its gate is `cargo ban` (an alias in `.cargo/config.toml`, run next to
//! `cargo test`: exit 0 on a clean tree, 101 on a violation); `the_raw_wait_ban_is_configured` and
//! `no_attribute_silences_the_raw_wait_ban` keep the configuration and the allow list from going away or being bypassed.

use std::path::{Path, PathBuf};

// ---- the source set -----------------------------------------------------------------------------------------------

/// One file: `rel` is its path under the crate root (`src/metal.rs`), with `/` separators.
#[derive(Clone)]
struct Source {
    rel: String,
    code: String,
    text: String,
    all_code: String,
}

impl Source {
    fn parse(rel: &str, raw: &str) -> Source {
        let (all_code, _) = blank_views(raw);
        let (mut code, mut text) = blank_views(raw);
        cut_test_items(rel, &mut code, &mut text);
        // the views only ever had ASCII bytes replaced by ASCII, or whole non-ASCII characters by spaces
        let s = |v: Vec<u8>| String::from_utf8(v).unwrap();
        Source { rel: rel.to_string(), code: s(code), text: s(text), all_code: s(all_code) }
    }
}

/// Every `.rs` file under `dir`, at any depth, sorted.
fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
    let mut ents: Vec<_> = std::fs::read_dir(dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display())).map(|e| e.unwrap().path()).collect();
    ents.sort();
    for p in ents {
        if p.is_dir() { walk(&p, out); } else if p.extension().and_then(|e| e.to_str()) == Some("rs") { out.push(p); }
    }
}

/// The `.rs` files under each of `dirs` (relative to the crate root), parsed.
fn sources_in(dirs: &[&str]) -> Vec<Source> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut files = Vec::new();
    for d in dirs { walk(&root.join(d), &mut files); }
    files.iter().map(|p| {
        let rel = p.strip_prefix(root).unwrap().components().map(|c| c.as_os_str().to_str().unwrap()).collect::<Vec<_>>().join("/");
        Source::parse(&rel, &std::fs::read_to_string(p).unwrap_or_else(|e| panic!("{}: {e}", p.display())))
    }).collect()
}

/// The crate's own sources.
fn sources() -> Vec<Source> { sources_in(&["src"]) }

/// Everything that is compiled by `cargo clippy --all-targets`: `src/`, `tests/`, `examples/`.
fn all_sources() -> Vec<Source> { sources_in(&["src", "tests", "examples"]) }

fn file<'s>(srcs: &'s [Source], rel: &str) -> Result<&'s Source, String> {
    srcs.iter().find(|s| s.rel == rel).ok_or_else(|| format!("{rel} is not among the {} scanned files", srcs.len()))
}

// ---- comments and literals ----------------------------------------------------------------------------------------

fn is_ident(b: u8) -> bool { b.is_ascii_alphanumeric() || b == b'_' }

/// Overwrite `a..b` of `v` with spaces, keeping newlines (so offsets and line numbers hold).
fn blank(v: &mut [u8], a: usize, b: usize) {
    for x in &mut v[a..b] { if *x != b'\n' { *x = b' '; } }
}

/// `(code, text)`: `raw` with comments blanked in both, and string and char literal contents also blanked in `code`.
/// Handles line and nested block comments, escapes, raw and byte strings, and tells a char literal from a lifetime.
fn blank_views(raw: &str) -> (Vec<u8>, Vec<u8>) {
    let s = raw.as_bytes();
    let mut code = s.to_vec();
    let mut text = s.to_vec();
    let n = s.len();
    let mut i = 0;
    while i < n {
        let b = s[i];
        if b == b'/' && s.get(i + 1) == Some(&b'/') {
            let end = s[i..].iter().position(|&c| c == b'\n').map_or(n, |p| i + p);
            blank(&mut code, i, end); blank(&mut text, i, end);
            i = end;
        } else if b == b'/' && s.get(i + 1) == Some(&b'*') {
            let mut depth = 1;
            let mut j = i + 2;
            while j < n && depth > 0 {
                if s[j] == b'/' && s.get(j + 1) == Some(&b'*') { depth += 1; j += 2; }
                else if s[j] == b'*' && s.get(j + 1) == Some(&b'/') { depth -= 1; j += 2; }
                else { j += 1; }
            }
            assert!(depth == 0, "an unterminated block comment at byte {i}");
            blank(&mut code, i, j); blank(&mut text, i, j);
            i = j;
        } else if let Some((hashes, quote)) = raw_start(s, i) {
            // a raw string: ends at a quote followed by as many hashes
            let close = (quote + 1..n).find(|&j| s[j] == b'"' && s.len() >= j + 1 + hashes && s[j + 1..j + 1 + hashes].iter().all(|&c| c == b'#'))
                .unwrap_or_else(|| panic!("an unterminated raw string at byte {i}"));
            blank(&mut code, quote + 1, close);
            i = close + 1 + hashes;
        } else if b == b'"' {
            let mut j = i + 1;
            while j < n && s[j] != b'"' { j += if s[j] == b'\\' { 2 } else { 1 }; }
            assert!(j < n, "an unterminated string at byte {i}");
            blank(&mut code, i + 1, j);
            i = j + 1;
        } else if b == b'\'' {
            i = match char_literal_end(s, i) {
                Some(end) => { blank(&mut code, i + 1, end); end + 1 }
                None => i + 1,                      // a lifetime or a label
            };
        } else {
            i += 1;
        }
    }
    (code, text)
}

/// If a raw string starts at `s[i]` (`r"`, `r#"`, `br"`..., not inside an identifier): `(hash count, index of the opening quote)`.
fn raw_start(s: &[u8], i: usize) -> Option<(usize, usize)> {
    if i > 0 && is_ident(s[i - 1]) { return None; }
    let r = match s[i] { b'r' => i, b'b' if s.get(i + 1) == Some(&b'r') => i + 1, _ => return None };
    let mut j = r + 1;
    while s.get(j) == Some(&b'#') { j += 1; }
    if s.get(j) == Some(&b'"') { Some((j - r - 1, j)) } else { None }
}

/// If `s[i] == b'\''` opens a char literal, the index of its closing quote; `None` for a lifetime.
fn char_literal_end(s: &[u8], i: usize) -> Option<usize> {
    match *s.get(i + 1)? {
        b'\\' => {
            let mut j = i + 3;                      // past the escaped character; `\u{..}` runs on to the quote
            while *s.get(j)? != b'\'' { j += 1; if j > i + 12 { return None; } }
            Some(j)
        }
        b'\'' => None,
        c => {
            let len = if c < 0x80 { 1 } else if c >= 0xF0 { 4 } else if c >= 0xE0 { 3 } else { 2 };
            if s.get(i + 1 + len) == Some(&b'\'') { Some(i + 1 + len) } else { None }
        }
    }
}

// ---- items behind #[cfg(test)] -------------------------------------------------------------------------------------

/// Index of the bracket closing the one opened at `open` (`(`, `[` or `{`), in a view whose literals are blanked.
fn matching(code: &[u8], open: usize) -> Option<usize> {
    let mut depth = 0usize;
    for (k, &c) in code.iter().enumerate().skip(open) {
        match c {
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => { depth -= 1; if depth == 0 { return Some(k); } }
            _ => {}
        }
    }
    None
}

/// What `#[cfg(..)]` text (spaces ignored) does to the item behind it: `Some(true)` for `cfg(test)`, `Some(false)` for a cfg that
/// builds without `test` (`any(test, ..)`, `not(test)`), `None` when `test` is not named. Any other form naming `test`
/// (`all(test, ..)`) is not understood: the scan fails rather than guess.
fn cfg_test_attr(rel: &str, attr: &str) -> Option<bool> {
    let a: String = attr.chars().filter(|c| !c.is_whitespace()).collect();
    if a == "cfg(test)" { return Some(true); }
    if !a.starts_with("cfg(") || !a.split(|c: char| !is_ident(c as u8)).any(|w| w == "test") { return None; }
    if a.starts_with("cfg(any(") || a.starts_with("cfg(not(") { return Some(false); }
    panic!("{rel}: #[{attr}] is a cfg(test) form the lint scan does not understand; extend cut_test_items or avoid it")
}

/// Blank, in both views, everything behind `#[cfg(test)]` (with the attribute). Supported: the items `mod`, `fn`, `use`,
/// `impl`, `const`, `static`, optionally `pub` / `pub(..)`; a `let` statement; a field (`name: ...`) of a struct
/// definition or a struct literal. A `mod`, `fn` or `impl` ends at its `;` or the close of its first `{}`; a `use`, `const`,
/// `static` or `let` at its `;`; a field at its `,` outside every bracket and `<..>`, or at the brace that closes the struct.
/// A field with a `|`, or a `<` or `>` that does not pair as a generic bracket, outside `()`, `[]` and `{}` (a closure, a
/// comparison) is refused, as is a `#![cfg(test)]` or anything else behind `#[cfg(test)]`: a scan that cannot tell where the
/// item ends must not pass.
fn cut_test_items(rel: &str, code: &mut [u8], text: &mut [u8]) {
    let n = code.len();
    let mut i = 0;
    while i < n {
        if code[i] != b'#' { i += 1; continue; }
        let inner = code.get(i + 1) == Some(&b'!');
        let open = i + 1 + inner as usize;
        if code.get(open) != Some(&b'[') { i += 1; continue; }
        let close = matching(code, open).unwrap_or_else(|| panic!("{rel}: unbalanced attribute at byte {i}"));
        let attr = std::str::from_utf8(&code[open + 1..close]).unwrap();
        if cfg_test_attr(rel, attr) != Some(true) { i = close + 1; continue; }
        assert!(!inner, "{rel}: #![cfg(test)] is not supported by the lint scan");
        // further attributes of the same item, then `pub`, `pub(..)`, then the item keyword
        let mut j = close + 1;
        let skip_ws = |j: &mut usize, code: &[u8]| while *j < n && code[*j].is_ascii_whitespace() { *j += 1; };
        loop {
            skip_ws(&mut j, code);
            if code.get(j) == Some(&b'#') && code.get(j + 1) == Some(&b'[') { j = matching(code, j + 1).unwrap_or_else(|| panic!("{rel}: unbalanced attribute at byte {j}")) + 1; } else { break; }
        }
        let word = |j: usize, code: &[u8]| -> String { code[j..].iter().take_while(|&&c| is_ident(c)).map(|&c| c as char).collect() };
        let mut w = word(j, code);
        if w == "pub" {
            j += 3;
            skip_ws(&mut j, code);
            if code.get(j) == Some(&b'(') { j = matching(code, j).unwrap_or_else(|| panic!("{rel}: unbalanced pub(..) at byte {j}")) + 1; skip_ws(&mut j, code); }
            w = word(j, code);
        }
        if w == "const" {                                                   // `const fn` is a fn, `const X` an item that ends at `;`
            let mut k = j + 5;
            skip_ws(&mut k, code);
            if matches!(word(k, code).as_str(), "fn" | "unsafe" | "async") { w = "fn".into(); }
        }
        let colon = { let mut k = j + w.len(); skip_ws(&mut k, code); k };
        let field = !w.is_empty() && code.get(colon) == Some(&b':') && code.get(colon + 1) != Some(&b':');
        let to_semicolon = match w.as_str() {
            _ if field => true,
            "use" | "const" | "static" | "let" => true,
            "mod" | "fn" | "impl" => false,
            _ => panic!("{rel}: the item behind #[cfg(test)] at byte {i} is `{w}`; the lint scan handles mod, fn, use, impl, const, static, let and fields"),
        };
        let unbounded = || -> ! { panic!("{rel}: the field behind #[cfg(test)] at byte {i} has a `|`, or a `<` or `>` that is not a generic bracket; the lint scan cannot tell where it ends") };
        let (mut depth, mut angle) = (0usize, 0usize);
        let mut k = j;
        let end = loop {
            assert!(k < n, "{rel}: the item behind #[cfg(test)] at byte {i} never ends");
            match code[k] {
                b'|' if field && depth == 0 => unbounded(),
                b'<' if field && depth == 0 => angle += 1,
                b'>' if field && depth == 0 && !matches!(code[k - 1], b'-' | b'=') => angle = angle.checked_sub(1).unwrap_or_else(|| unbounded()),
                b',' if field && depth == 0 && angle == 0 => break k + 1,
                b',' if field && depth == 0 && next_is_field_or_base(code, k + 1) => unbounded(),   // the `<` was a comparison
                b'}' | b')' if field && depth == 0 => if angle == 0 { break k } else { unbounded() },
                b'(' | b'[' => depth += 1,
                b')' | b']' => depth = depth.saturating_sub(1),
                b'{' if to_semicolon => depth += 1,
                b'}' if to_semicolon => depth = depth.saturating_sub(1),
                b'{' if depth == 0 => break matching(code, k).unwrap_or_else(|| panic!("{rel}: unbalanced braces in the item behind #[cfg(test)] at byte {i}")) + 1,
                b';' if depth == 0 => break k + 1,
                _ => {}
            }
            k += 1;
        };
        blank(code, i, end); blank(text, i, end);
        i = end;
    }
}

// ---- functions ----------------------------------------------------------------------------------------------------

/// Whether `code[k..]` opens a field (`name:` or `r#name:`, not `name::`) or a struct base (`..`): neither can sit inside `<..>`.
fn next_is_field_or_base(code: &[u8], mut k: usize) -> bool {
    while k < code.len() && code[k].is_ascii_whitespace() { k += 1; }
    if code[k..].starts_with(b"..") { return true; }
    if code[k..].starts_with(b"r#") { k += 2; }
    let start = k;
    while k < code.len() && is_ident(code[k]) { k += 1; }
    while k < code.len() && code[k].is_ascii_whitespace() { k += 1; }
    k > start && code.get(k) == Some(&b':') && code.get(k + 1) != Some(&b':')
}

/// A `fn` item (or nested fn): its name, its signature (from `fn` up to the body or the `;`), and its body with braces.
struct FnItem<'s> { name: String, public: bool, sig: &'s str, body_code: &'s str, body_text: &'s str }

/// Every `fn` in the file, whatever its indentation. `public` is a bare `pub` (not `pub(crate)`).
fn fns(src: &Source) -> Vec<FnItem<'_>> {
    let c = src.code.as_bytes();
    let mut out = Vec::new();
    let mut from = 0;
    while let Some(p) = src.code[from..].find("fn ") {
        let at = from + p;
        from = at + 3;
        if at > 0 && is_ident(c[at - 1]) { continue; }
        let name: String = src.code[at + 3..].trim_start().chars().take_while(|&ch| is_ident(ch as u8)).collect();
        if name.is_empty() { continue; }                                    // a `fn(..)` pointer type
        // the body: the first `{` at bracket depth 0 after the name; a `;` first means no body (a trait item)
        let mut depth = 0usize;
        let mut k = at + 3;
        let (sig_end, body) = loop {
            let Some(&ch) = c.get(k) else { break (k, None); };
            match ch {
                b'(' | b'[' => depth += 1,
                b')' | b']' => depth = depth.saturating_sub(1),
                b';' if depth == 0 => break (k, None),
                b'{' if depth == 0 => {
                    let close = matching(c, k).unwrap_or_else(|| panic!("{}: unbalanced braces in fn {name}", src.rel));
                    break (k, Some((k, close + 1)));
                }
                _ => {}
            }
            k += 1;
        };
        let (b0, b1) = body.unwrap_or((sig_end, sig_end));
        let prefix_start = src.code[..at].rfind(['{', '}', ';']).map_or(0, |x| x + 1);
        let public = src.code[prefix_start..at].split_whitespace().any(|w| w == "pub");
        out.push(FnItem { name, public, sig: &src.code[at..sig_end], body_code: &src.code[b0..b1], body_text: &src.text[b0..b1] });
    }
    out
}

/// The body of the one `fn <name>` in `src` (any indentation, any nesting): `(code view, text view)`. A missing or ambiguous
/// name is an error, never a silent pass.
fn fn_body<'s>(src: &'s Source, name: &str) -> Result<(&'s str, &'s str), String> {
    let mut hit = fns(src).into_iter().filter(|f| f.name == name && !f.body_code.is_empty());
    let first = hit.next().ok_or_else(|| format!("{}: no fn {name} with a body", src.rel))?;
    if hit.next().is_some() { return Err(format!("{}: more than one fn {name}; name a unique one", src.rel)); }
    Ok((first.body_code, first.body_text))
}

fn flat(s: &str) -> String { s.split_whitespace().collect::<Vec<_>>().join(" ") }

fn require(ok: bool, msg: impl FnOnce() -> String) -> Result<(), String> { if ok { Ok(()) } else { Err(msg()) } }

// ---- the lints ----------------------------------------------------------------------------------------------------

/// Every caller of `upload_and_encode_decode_step` waits the buffer it returns through `wait_ok` or a checked wait: the call
/// only encodes, so carrying on without a wait applies half a step. (A raw Metal wait is refused by clippy, not here.) A
/// wait must appear within 600 bytes of a call and before the next call to it. Returns how many callers it saw.
fn check_decode_step_callers(srcs: &[Source]) -> Result<usize, String> {
    let call = "upload_and_encode_decode_step(";   // method or UFCS (`Kv256kPool::upload_...(&mut pool, ..)`) alike
    let waits = [".wait_ok()", ".wait_check()", "wait_mode(", "wait_for("];
    let mut calls = 0;
    for s in srcs {
        let code = &s.code;
        let starts: Vec<usize> = code.match_indices(call).map(|(i, _)| i)
            .filter(|&i| !code[..i].trim_end().ends_with("fn")).collect();   // not the definition
        for (k, &at) in starts.iter().enumerate() {
            calls += 1;
            let mut end = starts.get(k + 1).copied().unwrap_or(code.len()).min(at + 600);
            while !code.is_char_boundary(end) { end -= 1; }
            let line = code[..at].matches('\n').count() + 1;
            require(waits.iter().any(|w| code[at..end].contains(w)),
                    || format!("{}:{line}: a caller of upload_and_encode_decode_step never waits through wait_ok or a checked wait", s.rel))?;
        }
    }
    Ok(calls)
}

/// `wait_step_check` reads the intermediates with `check`, not `check_final`: a later step's buffer committed ahead of time
/// (the two-deep pipeline) is legitimately pending and must stay in the log, not be an error.
fn check_wait_step_check_uses_check(srcs: &[Source]) -> Result<(), String> {
    let (body, _) = fn_body(file(srcs, "src/metal.rs")?, "wait_step_check")?;
    require(body.contains("m.check()") && !body.contains("check_final"), || format!("metal.rs wait_step_check must call `check` and never `check_final`: {body}"))
}

/// `Engine::wait_step` aborts at once, so it may not go through `wait_step_tier`, which waits the other staging buffers first;
/// the checked method is the one that does.
fn check_wait_step_aborts_at_once(srcs: &[Source]) -> Result<(), String> {
    let e = file(srcs, "src/engine.rs")?;
    let (body, _) = fn_body(e, "wait_step")?;
    require(body.contains("wait_step_check(cb,") && body.contains("fatal(&msg)"), || format!("engine.rs wait_step must call wait_step_check and fatal: {body}"))?;
    require(!body.contains("wait_step_tier") && !body.contains("self.wait_step_check"), || format!("engine.rs wait_step reaches the tier quiesce: {body}"))?;
    let (checked, _) = fn_body(e, "wait_step_check")?;
    require(checked.contains("wait_step_tier("), || format!("engine.rs wait_step_check no longer calls wait_step_tier: {checked}"))
}

/// Every `pub fn` of `kv256k.rs` that takes a session, and the fn that holds its `refuse_if_poisoned` guard (itself, or the
/// `_impl` it delegates to). A new entry point must be added here, with its guard in place, to pass.
const SESSION_ENTRY_POINTS: [(&str, &str); 12] = [
    ("load_session_from_engine", "load_session_impl"),
    ("load_session_from_engine_checked", "load_session_impl"),
    ("append_fp16_kv_from_engine", "append_fp16_impl"),
    ("append_fp16_kv_from_engine_checked", "append_fp16_impl"),
    ("prefill_streaming", "prefill_streaming"),
    ("prefill_append_chunked", "prefill_append_impl"),
    ("prefill_append_chunked_checked", "prefill_append_impl"),
    ("upload_and_encode_decode_step", "encode_decode_step_impl"),
    ("step_single_logits", "encode_decode_step_impl"),
    ("step_single_logits_checked", "encode_decode_step_impl"),
    ("step_one", "step_one_impl"),
    ("step_one_checked", "step_one_impl"),
];
/// Takes a session and frees it and clears its poison: the way out of a poisoned session.
const SESSION_ENTRY_EXEMPT: [&str; 1] = ["reset_session"];

/// Every pub entry point that takes a session refuses a poisoned one, directly or through the `_impl` it delegates to; the
/// census finds the entry points itself and must equal `SESSION_ENTRY_POINTS` plus `SESSION_ENTRY_EXEMPT`.
fn check_session_entry_points(srcs: &[Source]) -> Result<usize, String> {
    let k = file(srcs, "src/kv256k.rs")?;
    let mut found: Vec<String> = fns(k).into_iter().filter(|f| f.public && f.sig.contains("Kv256kSession")).map(|f| f.name).collect();
    found.sort();
    let mut want: Vec<String> = SESSION_ENTRY_POINTS.iter().map(|e| e.0).chain(SESSION_ENTRY_EXEMPT).map(String::from).collect();
    want.sort();
    require(found == want, || format!("the pub fns of kv256k.rs that take a session changed: found {found:?}, listed {want:?}; add the new one to SESSION_ENTRY_POINTS (with its guard) or SESSION_ENTRY_EXEMPT"))?;
    for (entry, holder) in SESSION_ENTRY_POINTS {
        let (body, _) = fn_body(k, holder)?;
        require(body.contains("refuse_if_poisoned("), || format!("pub fn {entry} takes a session but {holder} never calls refuse_if_poisoned"))?;
    }
    Ok(SESSION_ENTRY_POINTS.len())
}

/// The kernel each wait of `append_fp16_steps` waits on, in source order (the argument of the nearest `pso(` before the
/// wait). A change detector, deliberately: the pool test that sweeps an injected failure over the append's waits
/// (`append_failure_sweep`) finds how many there are at run time and needs no update, so this list is not what keeps it
/// honest. It makes adding or removing a wait a decision someone sees (does the new wait take `checked`, does it poison?).
/// `kname` is the page summarize kernel, chosen by a variable. That every wait takes the flag is checked separately.
const APPEND_WAITS: [&str; 6] = ["k_broadcast_cs_hcs", "k_swa_compress_outer", "k_swa_load_from_engine", "k_copy_kv_to_paged", "k_fp16_to_wht_compress", "kname"];

/// The kernel argument of the nearest `pso(` before `at` in `text`.
fn kernel_before(text: &str, at: usize) -> Option<String> {
    let p = text[..at].rfind("pso(")? + 4;
    let end = p + text[p..].find(')')?;
    Some(text[p..end].trim().trim_matches('"').to_string())
}

/// How many waits of each form `body` (code view) has: `(all forms, the ones that are exactly `wait_mode(&cb, checked)`)`.
/// The forms are `wait_mode(`, `wait_for(`, `.wait_check()` and `.wait_ok()`; only the first, with the flag, is a wait that
/// returns its failure in the checked form.
fn wait_counts(body: &str) -> (usize, usize) {
    let all = ["wait_mode(", "wait_for(", ".wait_check()", ".wait_ok()"].iter().map(|w| body.matches(w).count()).sum();
    (all, body.matches("wait_mode(&cb, checked)").count())
}

/// The append has one body for both forms, so every wait in it takes the flag: no wait of any form but `wait_mode(&cb,
/// checked)`, and the census of those equals `APPEND_WAITS`.
fn check_append_has_one_body(srcs: &[Source]) -> Result<usize, String> {
    let k = file(srcs, "src/kv256k.rs")?;
    let (imp, _) = fn_body(k, "append_fp16_impl")?;
    let (steps, steps_text) = fn_body(k, "append_fp16_steps")?;
    for (name, body) in [("append_fp16_impl", imp), ("append_fp16_steps", steps)] {
        let (all, flagged) = wait_counts(body);
        require(all == flagged, || format!("{name} has {} wait(s) that are not `wait_mode(&cb, checked)`: an aborting or unflagged wait would abort the checked form", all - flagged))?;
        require(!body.contains("zero_cs_slots("), || format!("{name} zeroes through the aborting zero_cs_slots"))?;
    }
    let wait = "wait_mode(&cb, checked)";
    let census: Vec<String> = steps_text.match_indices(wait).map(|(at, _)| kernel_before(steps_text, at).unwrap_or_else(|| "?".into())).collect();
    require(census == APPEND_WAITS, || format!("the waits of append_fp16_steps changed: found {census:?}, listed {APPEND_WAITS:?}: check the new wait takes `checked` and poisons, then update APPEND_WAITS"))?;
    require(steps.contains("zero_cs_slots_impl(&[cs_slot], checked)"), || "append_fp16_steps no longer zeroes the CS slot through zero_cs_slots_impl(.., checked)".into())?;
    require(flat(imp).contains("sess.poison_on_err(Err(m))"), || "a failed append must poison the session in both forms".into())?;
    let args = "(sess, src_pos0, n_toks, swa_src_first_pos, swa_nkeys, load_cs, ";
    let un = flat(fn_body(k, "append_fp16_kv_from_engine")?.0);
    let ck = flat(fn_body(k, "append_fp16_kv_from_engine_checked")?.0);
    require(un.contains(&format!("self.append_fp16_impl{args}false)")), || format!("the unchecked append no longer passes `false`: {un}"))?;
    require(ck.contains(&format!("self.append_fp16_impl{args}true)")), || format!("the checked append no longer passes `true`: {ck}"))?;
    Ok(census.len())
}

/// Everything after the load's CS broadcast runs inside one call whose `Err` goes through `poison_on_err`, and the summary
/// pages are claimed all or nothing (`m5_failed_allocations_...` is the behavioural check).
fn check_load_poisons_after_cs_broadcast(srcs: &[Source]) -> Result<(), String> {
    let k = file(srcs, "src/kv256k.rs")?;
    let steps = flat(fn_body(k, "load_session_steps")?.1);
    let tail = flat(fn_body(k, "load_session_after_cs")?.1);
    let at = |h: &str, n: &str| h.find(n).ok_or_else(|| format!("`{n}` is missing from {h}"));
    require(at(&steps, "wait_for(sess, &cb, checked)?;")? < at(&steps, "let r = self.load_session_after_cs(sess, n_toks, checked, hot_pids);")?,
            || "the CS broadcast wait must come before the call that is poisoned".into())?;
    require(at(&steps, "let r = self.load_session_after_cs(")? < at(&steps, "sess.poison_on_err(r)")?, || "the load must poison after the call".into())?;
    require(steps.contains("sess.poison_on_err(r) }"), || format!("load_session_steps must end in `sess.poison_on_err(r)`: {steps}"))?;
    // nothing between the call and the poisoning may return early (a `?` there would skip it), and no `?` follows the call
    let after_call = &steps[at(&steps, "let r = self.load_session_after_cs(")?..];
    require(!after_call.contains('?'), || format!("a `?` after load_session_after_cs can return before the poison is set: {after_call}"))?;
    require(!after_call.split(|c: char| !is_ident(c as u8)).any(|w| w == "return"),
            || format!("a `return` after load_session_after_cs can leave before the poison is set: {after_call}"))?;
    require(tail.contains("claim_summary_pages(&mut self.free_sum, sess, n_completed)?"), || format!("load_session_after_cs no longer claims its summary pages whole: {tail}"))?;
    require(!tail.contains("alloc_sum_page"), || "the load takes summary pages one at a time again".into())
}

/// The append's summary step claims its pages all or nothing through `claim_missing_summary_pages`, before the kernel list is
/// built.
fn check_append_claims_summary_pages_whole(srcs: &[Source]) -> Result<(), String> {
    let steps = flat(fn_body(file(srcs, "src/kv256k.rs")?, "append_fp16_steps")?.1);
    require(steps.contains("claim_missing_summary_pages(&mut self.free_sum, sess, first_lp..completed_end)?"), || format!("the append no longer claims its summary pages whole: {steps}"))?;
    require(!steps.contains("alloc_sum_page"), || "the append takes summary pages one at a time again".into())?;
    require(!steps.contains("sess.sum_pages[lp] ="), || "the append records a summary page itself, before its kernel".into())?;
    let at = |n: &str| steps.find(n).ok_or_else(|| format!("`{n}` is missing"));
    require(at("claim_missing_summary_pages(")? < at("\"k_page_summarize")?, || "the claim must come before the summarize kernel".into())
}

/// `load_session_impl` refuses a radix-attached session before the CS broadcast: the refusal writes and poisons nothing.
fn check_load_refuses_radix_first(srcs: &[Source]) -> Result<(), String> {
    let imp = flat(fn_body(file(srcs, "src/kv256k.rs")?, "load_session_impl")?.1);
    let at = |n: &str| imp.find(n).ok_or_else(|| format!("`{n}` is missing from {imp}"));
    require(at("sess.refuse_if_poisoned(")? < at("sess.refuse_if_radix_attached(\"load_session_from_engine\")?;")?, || "the poison guard must come first".into())?;
    require(at("sess.refuse_if_radix_attached(")? < at("self.load_session_steps(")?, || format!("the radix guard must come before the steps: {imp}"))?;
    // both guards are adjacent statements at the top level of the body: not inside `if !checked { .. }` or any other block
    let adjacent = "sess.refuse_if_poisoned(\"load_session_from_engine\")?; sess.refuse_if_radix_attached(\"load_session_from_engine\")?;";
    let before = &imp[..at(adjacent)?];
    let body_open = before.find('{').ok_or("the body opens")?;
    require(!before[body_open + 1..].contains(['{', '}']), || format!("a guard sits inside a block: {before}"))
}

/// Every attribute (`#[..]` and `#![..]`) in `code`, with its spaces removed.
fn attributes(code: &str) -> Vec<String> {
    let c = code.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < c.len() {
        if c[i] == b'#' {
            let open = i + 1 + (c.get(i + 1) == Some(&b'!')) as usize;
            if c.get(open) == Some(&b'[') {
                if let Some(close) = matching(c, open) {
                    out.push(code[open + 1..close].chars().filter(|ch| !ch.is_whitespace()).collect());
                    i = close;
                }
            }
        }
        i += 1;
    }
    out
}

/// Does the attribute text (spaces removed) name the lint or group `name` (`clippy::all` is not `clippy::allow_attributes`)?
fn names_lint(attr: &str, name: &str) -> bool {
    attr.match_indices(name).any(|(at, _)| !attr[at + name.len()..].chars().next().is_some_and(|c| is_ident(c as u8)))
}

/// `clippy.toml` bans a method and `[lints.clippy]` denies the ban; an attribute that allows, expects or warns on the lint
/// (`clippy::disallowed_methods`) or on a group holding it (`clippy::all`, `clippy::style`) lifts it for what it covers. Run
/// over `src/`, `tests/` and `examples/`, with test code kept: no file may name a group in such an attribute, and only
/// `src/metal.rs` may name the lint itself (the one raw wait, and the fixture that needs one). Returns how many allows of the
/// lint it saw.
fn check_no_attribute_silences_the_ban(srcs: &[Source]) -> Result<usize, String> {
    let mut n = 0;
    for s in srcs {
        for attr in attributes(&s.all_code) {
            if !["allow(", "expect(", "warn("].iter().any(|w| attr.contains(w)) { continue; }
            for group in ["clippy::all", "clippy::style"] {
                require(!names_lint(&attr, group), || format!("{}: #[{attr}] silences clippy::disallowed_methods through the group {group}", s.rel))?;
            }
            if names_lint(&attr, "clippy::disallowed_methods") {
                n += 1;
                require(s.rel == "src/metal.rs", || format!("{}: #[{attr}] lifts the ban on the raw wait; only src/metal.rs may", s.rel))?;
            }
        }
    }
    Ok(n)
}

// ---- tests --------------------------------------------------------------------------------------------------------


fn src(rel: &str, text: &str) -> Source { Source::parse(rel, text) }

/// The real tree plus one planted file.
fn with(srcs: &[Source], rel: &str, text: &str) -> Vec<Source> {
    let mut v = srcs.to_vec();
    v.push(src(rel, text));
    v
}

// -- the scan sees everything --

#[test]
fn the_scan_reaches_every_depth_of_src_tests_and_examples() {
    let all = all_sources();
    for must in ["src/metal.rs", "src/kv256k.rs", "src/engine.rs", "src/openai/server.rs", "src/openai/mod.rs", "src/openai/prefix.rs", "src/openai/engine_api.rs"] {
        assert!(all.iter().any(|s| s.rel == must), "the scan never saw {must}");
    }
    let under = |d: &str| all.iter().filter(|s| s.rel.starts_with(d)).count();
    assert!(under("src/openai/") >= 10, "scanned only {} files under src/openai", under("src/openai/"));
    // every .rs under each directory, counted by a second walk that follows no rule of ours
    fn count(d: &Path) -> usize { std::fs::read_dir(d).unwrap().map(|e| e.unwrap().path()).map(|p| if p.is_dir() { count(&p) } else { (p.extension().is_some_and(|e| e == "rs")) as usize }).sum() }
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    for d in ["src", "tests", "examples"] {
        assert!(under(&format!("{d}/")) > 0, "nothing scanned under {d}/");
        assert_eq!(under(&format!("{d}/")), count(&root.join(d)), "{d}/");
    }
    assert_eq!(sources().len(), under("src/"));
}

#[test]
fn the_walk_descends_into_nested_directories() {
    let root = std::env::temp_dir().join(format!("phlegethon-lints-walk-{}", std::process::id()));
    let deep = root.join("a").join("b").join("c");
    std::fs::create_dir_all(&deep).unwrap();
    for p in [root.join("top.rs"), root.join("a/mid.rs"), deep.join("leaf.rs"), deep.join("not_rust.txt")] { std::fs::write(p, "").unwrap(); }
    let mut out = Vec::new();
    walk(&root, &mut out);
    std::fs::remove_dir_all(&root).unwrap();
    let rels: Vec<String> = out.iter().map(|p| p.strip_prefix(&root).unwrap().to_str().unwrap().to_string()).collect();
    assert_eq!(rels, vec!["a/b/c/leaf.rs", "a/mid.rs", "top.rs"]);
}

// -- comments and literals --

fn views(s: &str) -> (String, String) { let (c, t) = blank_views(s); (String::from_utf8(c).unwrap(), String::from_utf8(t).unwrap()) }

#[test]
fn comments_are_blanked_in_both_views_and_offsets_hold() {
    let s = "a(); // x.wait_ok()\n/// y.wait_ok()\n/* z.wait_ok() /* nested */ still */ b();\n";
    let (c, t) = views(s);
    assert_eq!((c.len(), t.len()), (s.len(), s.len()));
    assert!(!c.contains("wait_ok") && !t.contains("wait_ok"), "{c:?}");
    assert!(c.contains("a();") && c.contains("b();") && c.matches('\n').count() == 3);
}

#[test]
fn strings_are_blanked_in_code_and_kept_in_text() {
    let s = r##"f("// not a comment { ", r#"raw "quoted" } "#, b"bytes {", br#"raw bytes {"#); g();"##;
    let (c, t) = views(s);
    assert!(!c.contains('{') && !c.contains("raw") && !c.contains("bytes"), "{c}");
    assert!(c.contains("g();"), "an item after the strings was lost: {c}");
    assert!(t.contains("// not a comment {") && t.contains(r#"raw "quoted" } "#), "{t}");
    let (c, _) = views(r#"x("a \" // still a string"); y();"#);
    assert!(c.contains("y();") && !c.contains("still"), "an escaped quote ended the string: {c}");
}

#[test]
fn a_char_literal_is_told_from_a_lifetime() {
    let (c, _) = views(r#"fn f<'a>(x: &'a str) { let q = '"'; let b = '{'; let e = '\''; let u = '\u{7b}'; let w = 'é'; x }"#);
    assert!(c.contains("fn f<'a>(x: &'a str)"), "{c}");
    assert_eq!(c.matches('{').count(), 1, "a char literal's brace survived, or the body's did not: {c}");
    assert_eq!(c.matches('}').count(), 1, "{c}");
    let (c, _) = views("'outer: loop { break 'outer; }");
    assert!(c.contains("'outer: loop") && c.contains("break 'outer;"), "{c}");
}

// -- cfg(test) --

fn live(s: &str) -> String { src("t.rs", s).code }

#[test]
fn every_cfg_test_item_is_cut_whatever_its_name() {
    for name in ["tests", "checked_tests", "real_tests", "anything_at_all"] {
        let l = live(&format!("fn keep_a() {{}}\n#[cfg(test)]\nmod {name} {{\n    fn bad() {{ x.waitUntilCompleted(); let s = \"}}\"; }}\n}}\nfn keep_b() {{}}\n"));
        assert!(l.contains("keep_a") && l.contains("keep_b") && !l.contains("bad") && !l.contains("waitUntilCompleted"), "mod {name}: {l}");
    }
}

#[test]
fn the_supported_item_kinds_are_cut_to_their_end() {
    let l = live("#[cfg(test)]\n#[allow(dead_code)]\npub(crate) fn a() -> Result<(), String> { x }\n#[cfg(test)] pub use crate::m::{b, c};\n#[cfg(test)] const N: usize = { 3 };\n\
                  #[cfg(test)] static L: Mutex<()> = Mutex::new(());\n#[cfg(test)] impl<T: Fn(u8) -> u8> S<T> where T: Copy { fn z() {} }\n#[cfg(test)] const fn f() -> [u8; 2] { [0; 2] }\n#[cfg(test)] mod m;\nfn keep() {}\n");
    assert_eq!(l.split_whitespace().collect::<Vec<_>>(), ["fn", "keep()", "{}"], "{l}");
}

#[test]
fn cfg_test_lets_and_fields_are_cut_to_their_end() {
    let l = live("struct S {\n    a: u8,\n    #[cfg(test)]\n    pub(crate) t: Arc<Gate<(u8, u8)>>,\n    b: u8,\n}\n\
                  fn f() {\n    #[cfg(test)]\n    let held = g.clone();\n    S { a, #[cfg(test)] t: held, b }\n}\n\
                  fn g() -> S { S { a, b, #[cfg(test)] t: Arc::new(Gate { n: 1 }) } }\n\
                  struct U {\n    #[cfg(test)] f: Option<fn(u8) -> Vec<u8>>,\n    #[cfg(test)] m: HashMap<u8, Vec<(u8, u8)>>,\n    c: u8,\n}\n\
                  fn h() -> U { U { #[cfg(test)] f: Foo::<A, B::C>::f(), #[cfg(test)] m: Foo::<{ N > 1 }, X>::new(), \
                  #[cfg(test)] t: Box::new(|x, y| x || y), c } }\n\
                  fn p(c: u8, #[cfg(test)] q: Vec<u8>) {}\n");
    for gone in ["Gate", "held", "t:", "f:", "m:", "Foo", "fn(", "HashMap", "Box"] { assert!(!l.contains(gone), "{gone}: {l}"); }
    assert!(l.contains("a: u8") && l.contains("b: u8") && l.contains("S { a,") && l.contains(" b }") && l.contains("S { a, b,"), "{l}");
    assert!(l.contains("c: u8") && l.contains(" c }") && l.split_whitespace().collect::<String>().contains("fnp(c:u8,){}") && !l.contains("q:"), "{l}");
}

#[test]
fn a_cfg_test_shape_the_scan_does_not_know_fails_instead_of_guessing() {
    let unbounded = "the lint scan cannot tell where it ends";
    for (bad, why) in [("#![cfg(test)]\nfn a() {}\n", "#![cfg(test)] is not supported"),
                       ("fn f() {\n    #[cfg(test)]\n    check();\n}\n", "is `check`"),
                       ("fn f() {\n    #[cfg(test)] a::b();\n    live();\n}\n", "is `a`"),
                       ("S { #[cfg(test)]\n t, u }\n", "is `t`"),
                       ("#[cfg(test)]\nstruct S;\n", "is `struct`"),
                       ("#[cfg(all(test, unix))]\nfn a() {}\n", "does not understand"),
                       ("S { a, #[cfg(test)] t: |x, y| x + y, b }\n", unbounded),
                       ("S { #[cfg(test)] t: x > y || Foo::<A, B>::f(), b }\n", unbounded),
                       ("S { #[cfg(test)] t: n < 3, b }\n", unbounded),
                       ("S { a, #[cfg(test)] t: n < 3, c: x > y, b }\n", unbounded),
                       ("S { a, #[cfg(test)] t: n < 3, r#c: x > y, b }\n", unbounded),
                       ("S { #[cfg(test)] t: n < 3, ..d > e }\n", unbounded)] {
        let e = std::panic::catch_unwind(|| live(bad)).expect_err(bad);
        let msg = e.downcast_ref::<String>().map(String::as_str).or(e.downcast_ref::<&str>().copied()).unwrap_or("");
        assert!(msg.contains(why), "{bad:?} panicked with {msg:?}, not {why:?}");
    }
}

#[test]
fn code_that_builds_without_cfg_test_is_live() {
    let l = live("#[cfg(any(test, feature = \"test-inject\"))]\npub mod inject { fn kept() {} }\n#[cfg(not(test))]\nfn also_kept() {}\n#[cfg(unix)]\nfn unix() {}\n#[cfg(any(test, feature = \"x\"))]\nif r.is_ok() { go() }\n");
    assert!(l.contains("kept()") && l.contains("also_kept") && l.contains("unix()") && l.contains("go()"), "{l}");
}

// -- fn bodies --

#[test]
fn fn_body_does_not_depend_on_indentation_or_neighbours() {
    let s = src("t.rs", "mod m {\n  impl X {\n      pub fn one(&self) -> Result<(), String> { if a { b } else { c } }\n\
               fn two<F: Fn(u8) -> u8>(f: F) where F: Copy {\n        let s = \"}\"; let c = '}';\n        inner();\n    }\n  }\n}\npub fn one_more() { x }\nfn three() { y }\n");
    assert_eq!(fn_body(&s, "one").unwrap().0.split_whitespace().collect::<String>(), "{ifa{b}else{c}}");
    let two = fn_body(&s, "two").unwrap().1;
    assert!(two.contains("inner();") && two.contains("\"}\"") && !two.contains("pub fn one_more") && !two.contains("three"), "{two}");
    assert!(fn_body(&s, "one_more").unwrap().0.contains('x'), "a prefix of another name matched");
    assert!(fn_body(&s, "missing").is_err());
    let dup = src("t.rs", "fn a() { 1 }\nmod m { fn a() { 2 } }\n");
    assert!(fn_body(&dup, "a").unwrap_err().contains("more than one"));
    let decl = src("t.rs", "trait T { fn a(&self); }\n");
    assert!(fn_body(&decl, "a").is_err(), "a body-less declaration passed");
}

#[test]
fn fns_reports_bare_pub_and_the_signature() {
    let s = src("t.rs", "impl X {\n pub fn a(s: &mut Kv256kSession) -> u8 { 0 }\n pub(crate) fn b(s: &mut Kv256kSession) {}\n fn c(s: &Kv256kSession) {}\n}\npub fn d(s: &Kv256kSession,\n  n: usize) {}\n");
    let got: Vec<(String, bool, bool)> = fns(&s).into_iter().map(|f| (f.name, f.public, f.sig.contains("Kv256kSession"))).collect();
    assert_eq!(got, vec![("a".into(), true, true), ("b".into(), false, true), ("c".into(), false, true), ("d".into(), true, true)]);
}

// -- the lints, on the real tree --

#[test]
fn every_caller_of_upload_and_encode_decode_step_waits_through_wait_ok_or_a_checked_wait() {
    let all = sources();
    let calls = check_decode_step_callers(&all).unwrap();
    eprintln!("{} files, {calls} callers of upload_and_encode_decode_step", all.len());
    assert!(calls >= 3, "found only {calls} callers: the scan no longer sees them");
}

#[test]
fn the_decode_step_caller_scan_sees_a_bare_wait_and_a_missing_one() {
    let one = |code: &str| check_decode_step_callers(&[src("t.rs", code)]);
    assert_eq!(one("let (cb, p) = pool.upload_and_encode_decode_step(s, 0, 0, 1, 0)?;\ncb.commit();\ncb.wait_ok();"), Ok(1));
    assert_eq!(one("let (cb, p) = pool.upload_and_encode_decode_step(s, 0, 0, 1, 0)?;\ncb.commit();\nwait_mode(&cb, true)?;"), Ok(1));
    assert!(one("let (cb, p) = pool.upload_and_encode_decode_step(s, 0, 0, 1, 0)?;\ncb.commit();\ncb.waitUntilCompleted();").is_err(), "a raw wait passed");
    assert!(one("let (cb, p) = pool.upload_and_encode_decode_step(a, 0, 0, 1, 0)?;\ncb.commit();\nlet (cb2, p2) = pool.upload_and_encode_decode_step(b, 0, 0, 1, 0)?;\ncb2.wait_ok();").is_err(),
            "a caller with no wait before the next call passed");
    assert!(one("let (cb, p) = Kv256kPool::upload_and_encode_decode_step(&mut pool, s, 0, 0, 1, 0)?;\ncb.commit();").is_err(), "a path-style caller with no wait passed");
    assert_eq!(one("    pub fn upload_and_encode_decode_step(&mut self) {}"), Ok(0), "the definition was counted as a caller");
    assert!(one("// cb.wait_ok();\nlet (cb, p) = pool.upload_and_encode_decode_step(s, 0, 0, 1, 0)?;\ncommit(\"cb.wait_ok()\");").is_err(), "a wait named in a comment or a string counted");
    assert_eq!(one("#[cfg(test)]\nmod checked_tests { fn t() { pool.upload_and_encode_decode_step(s, 0, 0, 1, 0); } }"), Ok(0), "a test-only caller was scanned as live");
}

#[test]
fn wait_step_check_reads_intermediates_with_check_and_not_check_final() {
    check_wait_step_check_uses_check(&sources()).unwrap();
}

#[test]
fn wait_step_aborts_at_once_and_does_not_reach_the_tier_quiesce() {
    check_wait_step_aborts_at_once(&sources()).unwrap();
}

#[test]
fn every_session_entry_point_refuses_a_poisoned_session() {
    let n = check_session_entry_points(&sources()).unwrap();
    eprintln!("{n} session entry points guarded, {} exempt", SESSION_ENTRY_EXEMPT.len());
}

#[test]
fn the_append_has_one_body_and_every_wait_in_it_takes_the_flag() {
    let n = check_append_has_one_body(&sources()).unwrap();
    eprintln!("{n} waits in append_fp16_steps, each in APPEND_WAITS");
}

#[test]
fn a_load_that_fails_after_the_cs_broadcast_poisons_and_claims_its_summary_pages_whole() {
    check_load_poisons_after_cs_broadcast(&sources()).unwrap();
}

#[test]
fn the_append_claims_its_summary_pages_whole() {
    check_append_claims_summary_pages_whole(&sources()).unwrap();
}

#[test]
fn the_load_refuses_radix_pages_before_it_runs_anything() {
    check_load_refuses_radix_first(&sources()).unwrap();
}

#[test]
fn no_attribute_silences_the_raw_wait_ban() {
    let all = all_sources();
    let n = check_no_attribute_silences_the_ban(&all).unwrap();
    assert!(n >= 1, "src/metal.rs carries no allow: the raw wait inside CmdBufWait is not permitted, or the scan sees nothing");
    eprintln!("{} files (src, tests, examples), {n} allow(s) of clippy::disallowed_methods, all in src/metal.rs", all.len());
}

/// The raw-wait ban is a clippy rule, so deleting its configuration would silence it without failing anything. `cargo ban`
/// enforces it; this keeps the configuration in place under `cargo test`.
#[test]
fn the_raw_wait_ban_is_configured() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let squeeze = |f: &str| -> String { std::fs::read_to_string(root.join(f)).unwrap_or_else(|e| panic!("{f}: {e}")).chars().filter(|c| !c.is_whitespace()).collect() };
    let clippy = squeeze("clippy.toml");
    assert!(clippy.contains("objc2_metal::MTLCommandBuffer::waitUntilCompleted"), "clippy.toml no longer bans the raw wait: {clippy}");
    let cargo = squeeze("Cargo.toml");
    assert!(cargo.contains("[lints.clippy]") && cargo.contains("disallowed_methods=\"deny\""), "Cargo.toml no longer denies clippy::disallowed_methods");
    let alias = squeeze(".cargo/config.toml");
    assert!(alias.contains("ban=\"clippy--locked--all-targets--all-features--") && alias.contains("-Dclippy::disallowed_methods"), "`cargo ban` is gone or no longer runs the ban over every target: {alias}");
}

// -- a violation planted in src/openai/ fails each lint that scans every file --

#[test]
fn a_violation_planted_in_openai_fails_the_decode_step_scan() {
    let real = sources();
    let bad = with(&real, "src/openai/planted.rs", "fn f(pool: &mut Pool) {\n    let (cb, p) = pool.upload_and_encode_decode_step(s, 0, 0, 1, 0).unwrap();\n    cb.commit();\n}\n");
    let e = check_decode_step_callers(&bad).unwrap_err();
    assert!(e.contains("src/openai/planted.rs:2"), "{e}");
    let ok = with(&real, "src/openai/planted.rs", "fn f(pool: &mut Pool) {\n    let (cb, p) = pool.upload_and_encode_decode_step(s, 0, 0, 1, 0).unwrap();\n    cb.commit();\n    cb.wait_ok();\n}\n");
    check_decode_step_callers(&ok).unwrap();
}

#[test]
fn a_violation_planted_in_openai_tests_or_examples_fails_the_allow_scan() {
    let real = all_sources();
    let fails = |rel: &str, attr: &str| check_no_attribute_silences_the_ban(&with(&real, rel, &format!("{attr}\nfn f() {{}}\n"))).is_err();
    for rel in ["src/openai/planted.rs", "tests/planted.rs", "examples/planted.rs"] {
        assert!(fails(rel, "#[allow(clippy::disallowed_methods)]"), "{rel}: the lint itself");
        assert!(fails(rel, "#![allow( clippy :: disallowed_methods )]"), "{rel}: inner, spaced");
        assert!(fails(rel, "#[allow(clippy::all)]"), "{rel}: the group all");
        assert!(fails(rel, "#[allow(clippy::style)]"), "{rel}: the group style");
        assert!(fails(rel, "#[expect(clippy::style)]"), "{rel}: expect");
        assert!(fails(rel, "#[warn(clippy::all)]"), "{rel}: warn lowers a deny");
        assert!(fails(rel, "#[cfg_attr(test, allow(clippy::all))]"), "{rel}: through cfg_attr");
        assert!(!fails(rel, "#[allow(clippy::too_many_arguments)]"), "{rel}: an unrelated allow was refused");
        assert!(!fails(rel, "#[allow(clippy::allow_attributes)]"), "{rel}: a name that only starts like the group was refused");
    }
    // test-only code is read too: an allow behind #[cfg(test)] is still an allow
    assert!(check_no_attribute_silences_the_ban(&with(&real, "src/planted.rs", "#[cfg(test)]\nmod m {\n    #[allow(clippy::all)]\n    fn f() {}\n}\n")).is_err());
}

// -- a violation planted in the file a single-file lint reads fails it --

/// The real tree with `from` replaced by `to` in the live code and text of `rel`.
fn mutated(rel: &str, from: &str, to: &str) -> Vec<Source> {
    let mut all = sources();
    let s = all.iter_mut().find(|s| s.rel == rel).unwrap();
    assert!(s.code.contains(from) || s.text.contains(from), "the mutation target {from:?} is not in {rel}");   // a string is only in `text`
    s.code = s.code.replacen(from, to, 1);
    s.text = s.text.replacen(from, to, 1);
    all
}

#[test]
fn each_single_file_lint_fails_on_a_planted_violation() {
    assert!(check_wait_step_check_uses_check(&mutated("src/metal.rs", "m.check()", "m.check_final()")).is_err());
    assert!(check_wait_step_aborts_at_once(&mutated("src/engine.rs", "wait_step_check(cb, self.tier", "wait_step_tier(cb, self.tier")).is_err());
    assert!(check_session_entry_points(&mutated("src/kv256k.rs", "pub fn step_one_checked(", "pub fn step_one_renamed(")).is_err(), "a renamed entry point passed the census");
    let mut with_extra = sources();
    let k = with_extra.iter_mut().find(|s| s.rel == "src/kv256k.rs").unwrap();
    for v in [&mut k.code, &mut k.text] { v.push_str("\nimpl Kv256kPool { pub fn brand_new(&mut self, s: &mut Kv256kSession) {} }\n"); }
    assert!(check_session_entry_points(&with_extra).unwrap_err().contains("brand_new"), "an unlisted entry point passed");
    assert!(check_append_has_one_body(&mutated("src/kv256k.rs", "wait_mode(&cb, checked)?;\n            } else {", "wait_mode(&cb, checked)?; wait_mode(&cb, checked)?;\n            } else {")).is_err(), "a seventh wait passed");
    assert!(check_append_claims_summary_pages_whole(&mutated("src/kv256k.rs", "claim_missing_summary_pages(&mut self.free_sum", "alloc_sum_page(&mut self.free_sum")).is_err());
    assert!(check_load_refuses_radix_first(&mutated("src/kv256k.rs", "sess.refuse_if_radix_attached(\"load_session_from_engine\")?;", "")).is_err());
    // every wait of every form in the append takes the flag: a plain aborting wait, an unflagged wait_mode and wait_for, a bare
    // wait_check, planted where the APPEND_WAITS census does not look (the impl) and where it does (the steps)
    for plant in ["cb.wait_ok();", "wait_mode(&cb, true)?;", "wait_for(sess, &cb, true)?;", "cb.wait_check()?;"] {
        let e = check_append_has_one_body(&mutated("src/kv256k.rs", "for pid in hot_pids { self.lru.unpin(pid); }\n                sess.poison_on_err(Err(m))", &format!("{plant}\n                sess.poison_on_err(Err(m))"))).unwrap_err();
        assert!(e.contains("append_fp16_impl has 1 wait(s) that are not `wait_mode(&cb, checked)`"), "{plant} in the impl: {e}");
        let e = check_append_has_one_body(&mutated("src/kv256k.rs", "wait_mode(&cb, checked)?;\n            } else {", &format!("{plant}\n            }} else {{"))).unwrap_err();
        assert!(e.contains("append_fp16_steps has 1 wait(s) that are not"), "{plant} in the steps (replacing a flagged wait): {e}");
    }
    // the two forms hand the impl the wrong flag
    assert!(check_append_has_one_body(&mutated("src/kv256k.rs", "swa_nkeys, load_cs, false)", "swa_nkeys, load_cs, true)")).is_err(), "the unchecked append passing `true` passed");
    assert!(check_append_has_one_body(&mutated("src/kv256k.rs", "swa_nkeys, load_cs, true)", "swa_nkeys, load_cs, false)")).is_err(), "the checked append passing `false` passed");
    let call = "let r = self.load_session_after_cs(sess, n_toks, checked, hot_pids);";
    assert!(check_load_poisons_after_cs_broadcast(&mutated("src/kv256k.rs", call, &format!("{call} if r.is_err() {{ return r; }}"))).is_err(), "an early return before the poison passed");
}
