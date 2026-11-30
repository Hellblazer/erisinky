//! Source-scan lints: checks on this crate's own source that the type system cannot make, run as tests.
//!
//! Every lint sees all of `src/`, at any depth (`sources`), through two views of each file with the code behind
//! `#[cfg(test)]` removed: `code` (comments, string and char literals blanked, so a word in a comment or a string is never
//! a call and a brace in a string never unbalances a body) and `text` (comments blanked, strings kept, for a lint that
//! names a string argument). Both views have the file's length and line numbers.
//!
//! A lint is `fn(&[Source]) -> Result<(), String>`, so a test can run it over the real tree plus a planted file and require
//! the failure (`a_violation_planted_in_openai_fails_*`); a rule that only ever passed has not been shown to bite.
//!
//! "Never call X outside Y" is not here: that is `clippy.toml` (`disallowed-methods`), which sees calls and not words. The
//! raw command-buffer wait is the one such rule; `the_raw_wait_ban_is_configured` keeps that configuration from going away.

use std::path::{Path, PathBuf};

// ---- the source set -----------------------------------------------------------------------------------------------

/// One file of `src/`: `rel` is its path under `src/`, with `/` separators.
#[derive(Clone)]
pub(crate) struct Source {
    rel: String,
    code: String,
    text: String,
}

impl Source {
    pub(crate) fn parse(rel: &str, raw: &str) -> Source {
        let (mut code, mut text) = blank_views(raw);
        cut_test_items(rel, &mut code, &mut text);
        // both views only ever had ASCII bytes replaced by ASCII, or whole non-ASCII characters by spaces
        Source { rel: rel.to_string(), code: String::from_utf8(code).unwrap(), text: String::from_utf8(text).unwrap() }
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

/// The crate's own sources, parsed.
pub(crate) fn sources() -> Vec<Source> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    walk(&root, &mut files);
    files.iter().map(|p| {
        let rel = p.strip_prefix(&root).unwrap().components().map(|c| c.as_os_str().to_str().unwrap()).collect::<Vec<_>>().join("/");
        Source::parse(&rel, &std::fs::read_to_string(p).unwrap_or_else(|e| panic!("{}: {e}", p.display())))
    }).collect()
}

fn file<'s>(srcs: &'s [Source], rel: &str) -> Result<&'s Source, String> {
    srcs.iter().find(|s| s.rel == rel).ok_or_else(|| format!("src/{rel} is not among the {} scanned files", srcs.len()))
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

/// Is the attribute text `cfg(test)`, or `cfg(all(.., test, ..))` (spaces ignored)? `any(test, ..)` and `not(test)` are not:
/// code that builds without `cfg(test)` is live.
fn is_cfg_test(attr: &str) -> bool {
    let a: String = attr.chars().filter(|c| !c.is_whitespace()).collect();
    if a == "cfg(test)" { return true; }
    a.strip_prefix("cfg(all(").and_then(|r| r.strip_suffix("))"))
        .is_some_and(|args| { let mut d = 0; args.split(|c| { match c { '(' => d += 1, ')' => d -= 1, _ => {} } c == ',' && d == 0 }).any(|x| x == "test") })
}

/// Blank, in both views, every item (and the attribute) behind `#[cfg(test)]`, whatever its kind or name; a `#![cfg(test)]`
/// blanks the file. The item ends at its `;`, at the close of its first `{}` at bracket depth 0, or (a field, a statement
/// or an argument) at a `,` or the enclosing close.
fn cut_test_items(rel: &str, code: &mut [u8], text: &mut [u8]) {
    const ITEM_WORDS: [&str; 17] = ["pub", "fn", "mod", "impl", "use", "const", "static", "struct", "enum", "trait", "type", "unsafe", "async", "extern", "union", "macro_rules", "default"];
    let n = code.len();
    let mut i = 0;
    while i < n {
        if code[i] != b'#' { i += 1; continue; }
        let inner = code.get(i + 1) == Some(&b'!');
        let open = i + 1 + inner as usize;
        if code.get(open) != Some(&b'[') { i += 1; continue; }
        let close = matching(code, open).unwrap_or_else(|| panic!("src/{rel}: unbalanced attribute at byte {i}"));
        if !is_cfg_test(std::str::from_utf8(&code[open + 1..close]).unwrap()) { i = close + 1; continue; }
        if inner { blank(code, 0, n); blank(text, 0, n); return; }
        // further attributes of the same item, then the item
        let mut j = close + 1;
        loop {
            while j < n && code[j].is_ascii_whitespace() { j += 1; }
            if code.get(j) == Some(&b'#') && code.get(j + 1) == Some(&b'[') { j = matching(code, j + 1).unwrap_or_else(|| panic!("src/{rel}: unbalanced attribute at byte {j}")) + 1; } else { break; }
        }
        let word: String = code[j..].iter().take_while(|&&c| is_ident(c)).map(|&c| c as char).collect();
        let item_like = ITEM_WORDS.contains(&word.as_str());
        let mut depth = 0usize;
        let mut k = j;
        let end = loop {
            assert!(k < n, "src/{rel}: the item behind #[cfg(test)] at byte {i} never ends");
            match code[k] {
                b'(' | b'[' => depth += 1,
                b')' | b']' => { if depth == 0 { break k; } depth -= 1; }
                b'}' if depth == 0 => break k,
                b'{' if depth == 0 => {
                    let c = matching(code, k).unwrap_or_else(|| panic!("src/{rel}: unbalanced braces in the item behind #[cfg(test)] at byte {i}"));
                    let mut e = c + 1;
                    let mut w = e;
                    while w < n && code[w].is_ascii_whitespace() { w += 1; }
                    if code.get(w) == Some(&b';') { e = w + 1; }          // `use a::{b};`, `const X: u8 = { 1 };`
                    break e;
                }
                b';' if depth == 0 => break k + 1,
                b',' if depth == 0 && !item_like => break k + 1,
                _ => {}
            }
            k += 1;
        };
        blank(code, i, end); blank(text, i, end);
        i = end;
    }
}

// ---- functions ----------------------------------------------------------------------------------------------------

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
                    let close = matching(c, k).unwrap_or_else(|| panic!("src/{}: unbalanced braces in fn {name}", src.rel));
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
    let first = hit.next().ok_or_else(|| format!("src/{}: no fn {name} with a body", src.rel))?;
    if hit.next().is_some() { return Err(format!("src/{}: more than one fn {name}; name a unique one", src.rel)); }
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
                    || format!("src/{}:{line}: a caller of upload_and_encode_decode_step never waits through wait_ok or a checked wait", s.rel))?;
        }
    }
    Ok(calls)
}

/// `wait_step_check` reads the intermediates with `check`, not `check_final`: a later step's buffer committed ahead of time
/// (the two-deep pipeline) is legitimately pending and must stay in the log, not be an error.
fn check_wait_step_check_uses_check(srcs: &[Source]) -> Result<(), String> {
    let (body, _) = fn_body(file(srcs, "metal.rs")?, "wait_step_check")?;
    require(body.contains(".check()") && !body.contains("check_final"), || format!("metal.rs wait_step_check must call `check` and never `check_final`: {body}"))
}

/// `Engine::wait_step` aborts at once, so it may not go through `wait_step_tier`, which waits the other staging buffers first;
/// the checked method is the one that does.
fn check_wait_step_aborts_at_once(srcs: &[Source]) -> Result<(), String> {
    let e = file(srcs, "engine.rs")?;
    let (body, _) = fn_body(e, "wait_step")?;
    require(body.contains("wait_step_check(") && body.contains("fatal("), || format!("engine.rs wait_step must call wait_step_check and fatal: {body}"))?;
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
    let k = file(srcs, "kv256k.rs")?;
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
/// wait). The pool test that sweeps an injected failure over the append's waits (`append_failure_sweep`) covers exactly
/// these; a wait added or removed fails here until this list and that sweep are updated together. `kname` is the page
/// summarize kernel, chosen by a variable.
const APPEND_WAITS: [&str; 6] = ["k_broadcast_cs_hcs", "k_swa_compress_outer", "k_swa_load_from_engine", "k_copy_kv_to_paged", "k_fp16_to_wht_compress", "kname"];

/// The kernel argument of the nearest `pso(` before `at` in `text`.
fn kernel_before(text: &str, at: usize) -> Option<String> {
    let p = text[..at].rfind("pso(")? + 4;
    let end = p + text[p..].find(')')?;
    Some(text[p..end].trim().trim_matches('"').to_string())
}

/// The append has one body for both forms, so every wait in it takes the flag.
fn check_append_has_one_body(srcs: &[Source]) -> Result<usize, String> {
    let k = file(srcs, "kv256k.rs")?;
    let (imp, _) = fn_body(k, "append_fp16_impl")?;
    let (steps, steps_text) = fn_body(k, "append_fp16_steps")?;
    for (name, body) in [("append_fp16_impl", imp), ("append_fp16_steps", steps)] {
        require(!body.contains("wait_ok"), || format!("{name} has an aborting wait"))?;
        require(!body.contains("zero_cs_slots("), || format!("{name} zeroes through the aborting zero_cs_slots"))?;
    }
    let wait = "wait_mode(&cb, checked)";
    let census: Vec<String> = steps_text.match_indices(wait).map(|(at, _)| kernel_before(steps_text, at).unwrap_or_else(|| "?".into())).collect();
    require(census == APPEND_WAITS, || format!("the waits of append_fp16_steps changed: found {census:?}, listed {APPEND_WAITS:?}: update the ignored pool test's append sweeps, then APPEND_WAITS"))?;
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
    let k = file(srcs, "kv256k.rs")?;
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
    let steps = flat(fn_body(file(srcs, "kv256k.rs")?, "append_fp16_steps")?.1);
    require(steps.contains("claim_missing_summary_pages(&mut self.free_sum, sess, first_lp..completed_end)?"), || format!("the append no longer claims its summary pages whole: {steps}"))?;
    require(!steps.contains("alloc_sum_page"), || "the append takes summary pages one at a time again".into())?;
    require(!steps.contains("sess.sum_pages[lp] ="), || "the append records a summary page itself, before its kernel".into())?;
    let at = |n: &str| steps.find(n).ok_or_else(|| format!("`{n}` is missing"));
    require(at("claim_missing_summary_pages(")? < at("\"k_page_summarize")?, || "the claim must come before the summarize kernel".into())
}

/// `load_session_impl` refuses a radix-attached session before the CS broadcast: the refusal writes and poisons nothing.
fn check_load_refuses_radix_first(srcs: &[Source]) -> Result<(), String> {
    let imp = flat(fn_body(file(srcs, "kv256k.rs")?, "load_session_impl")?.1);
    let at = |n: &str| imp.find(n).ok_or_else(|| format!("`{n}` is missing from {imp}"));
    require(at("sess.refuse_if_poisoned(")? < at("sess.refuse_if_radix_attached(\"load_session_from_engine\")?;")?, || "the poison guard must come first".into())?;
    require(at("sess.refuse_if_radix_attached(")? < at("self.load_session_steps(")?, || format!("the radix guard must come before the steps: {imp}"))?;
    // both guards are adjacent statements at the top level of the body: not inside `if !checked { .. }` or any other block
    let adjacent = "sess.refuse_if_poisoned(\"load_session_from_engine\")?; sess.refuse_if_radix_attached(\"load_session_from_engine\")?;";
    let before = &imp[..at(adjacent)?];
    let body_open = before.find('{').ok_or("the body opens")?;
    require(!before[body_open + 1..].contains(['{', '}']), || format!("a guard sits inside a block: {before}"))
}

/// `#[allow(clippy::disallowed_methods)]` is how a module is permitted a method `clippy.toml` bans; only the module that owns
/// the raw wait may carry one.
fn check_disallowed_methods_allowed_only_in_metal(srcs: &[Source]) -> Result<usize, String> {
    let mut n = 0;
    for s in srcs {
        let squeezed: String = s.code.chars().filter(|c| !c.is_whitespace()).collect();
        if !squeezed.contains("clippy::disallowed_methods") { continue; }
        n += 1;
        require(s.rel == "metal.rs", || format!("src/{} names clippy::disallowed_methods (an allow): only metal.rs may permit a banned method", s.rel))?;
    }
    Ok(n)
}

// ---- tests --------------------------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn src(rel: &str, text: &str) -> Source { Source::parse(rel, text) }

    /// The real tree plus one planted file.
    fn with(srcs: &[Source], rel: &str, text: &str) -> Vec<Source> {
        let mut v = srcs.to_vec();
        v.push(src(rel, text));
        v
    }

    // -- the scan sees everything --

    #[test]
    fn the_scan_reaches_every_depth_of_src() {
        let all = sources();
        for must in ["metal.rs", "kv256k.rs", "engine.rs", "openai/server.rs", "openai/mod.rs", "openai/prefix.rs", "openai/engine_api.rs"] {
            assert!(all.iter().any(|s| s.rel == must), "the scan never saw src/{must}");
        }
        let openai = all.iter().filter(|s| s.rel.starts_with("openai/")).count();
        assert!(openai >= 10, "scanned only {openai} files under src/openai");
        // and it is the whole directory: every .rs under src, counted by a second walk that follows no rule of ours
        fn count(d: &Path) -> usize { std::fs::read_dir(d).unwrap().map(|e| e.unwrap().path()).map(|p| if p.is_dir() { count(&p) } else { (p.extension().is_some_and(|e| e == "rs")) as usize }).sum() }
        assert_eq!(all.len(), count(&Path::new(env!("CARGO_MANIFEST_DIR")).join("src")));
    }

    #[test]
    fn the_walk_descends_into_nested_directories() {
        let root = std::env::temp_dir().join(format!("inkling-lints-walk-{}", std::process::id()));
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
    fn every_cfg_test_item_is_cut_whatever_its_name_or_kind() {
        for name in ["tests", "checked_tests", "real_tests", "anything_at_all"] {
            let l = live(&format!("fn keep_a() {{}}\n#[cfg(test)]\nmod {name} {{\n    fn bad() {{ x.waitUntilCompleted(); let s = \"}}\"; }}\n}}\nfn keep_b() {{}}\n"));
            assert!(l.contains("keep_a") && l.contains("keep_b") && !l.contains("bad") && !l.contains("waitUntilCompleted"), "mod {name}: {l}");
        }
        let l = live("#[cfg(test)]\n#[allow(dead_code)]\npub(crate) fn a() -> Result<(), String> { x }\n#[cfg(test)] use crate::m::{b, c};\n#[cfg(test)] const N: usize = { 3 };\n\
                      #[cfg(test)] static L: Mutex<()> = Mutex::new(());\n#[cfg(test)] impl<T: Fn(u8) -> u8> S<T> where T: Copy { fn z() {} }\nfn keep() {}\n");
        assert_eq!(l.split_whitespace().collect::<Vec<_>>(), ["fn", "keep()", "{}"], "{l}");
        let l = live("struct S {\n    #[cfg(test)]\n    t: Vec<u8>,\n    live: u8,\n}\nfn f() {\n    #[cfg(test)]\n    check();\n    run();\n}\n");
        assert!(!l.contains("Vec<u8>") && !l.contains("check") && l.contains("live: u8") && l.contains("run();"), "{l}");
        assert!(live("#![cfg(test)]\nfn bad() {}\n").trim().is_empty());
    }

    #[test]
    fn code_that_builds_without_cfg_test_is_live() {
        let l = live("#[cfg(any(test, feature = \"test-inject\"))]\npub mod inject { fn kept() {} }\n#[cfg(not(test))]\nfn also_kept() {}\n#[cfg(all(test, unix))]\nfn cut() {}\n");
        assert!(l.contains("kept()") && l.contains("also_kept") && !l.contains("cut()"), "{l}");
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
    fn only_metal_rs_may_allow_the_banned_raw_wait() {
        let n = check_disallowed_methods_allowed_only_in_metal(&sources()).unwrap();
        assert!(n >= 1, "metal.rs carries no allow: the raw wait inside CmdBufWait is not permitted, or the scan sees nothing");
        eprintln!("{n} file(s) carry an allow of clippy::disallowed_methods");
    }

    /// The raw-wait ban is a clippy rule, so deleting its configuration would silence it without failing anything. Needs
    /// `cargo clippy --all-targets --all-features` to enforce; this keeps the configuration in place under `cargo test`.
    #[test]
    fn the_raw_wait_ban_is_configured() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let clippy = std::fs::read_to_string(root.join("clippy.toml")).expect("clippy.toml");
        assert!(clippy.contains("objc2_metal::MTLCommandBuffer::waitUntilCompleted"), "clippy.toml no longer bans the raw wait: {clippy}");
        let cargo: String = std::fs::read_to_string(root.join("Cargo.toml")).unwrap().chars().filter(|c| !c.is_whitespace()).collect();
        assert!(cargo.contains("[lints.clippy]") && cargo.contains("disallowed_methods=\"deny\""), "Cargo.toml no longer denies clippy::disallowed_methods");
    }

    // -- a violation planted in src/openai/ fails each lint that scans every file --

    #[test]
    fn a_violation_planted_in_openai_fails_the_decode_step_scan() {
        let real = sources();
        let bad = with(&real, "openai/planted.rs", "fn f(pool: &mut Pool) {\n    let (cb, p) = pool.upload_and_encode_decode_step(s, 0, 0, 1, 0).unwrap();\n    cb.commit();\n}\n");
        let e = check_decode_step_callers(&bad).unwrap_err();
        assert!(e.contains("src/openai/planted.rs:2"), "{e}");
        let ok = with(&real, "openai/planted.rs", "fn f(pool: &mut Pool) {\n    let (cb, p) = pool.upload_and_encode_decode_step(s, 0, 0, 1, 0).unwrap();\n    cb.commit();\n    cb.wait_ok();\n}\n");
        check_decode_step_callers(&ok).unwrap();
    }

    #[test]
    fn a_violation_planted_in_openai_fails_the_allow_scan() {
        let real = sources();
        let bad = with(&real, "openai/planted.rs", "#[allow(clippy::disallowed_methods)]\nfn f() {}\n");
        assert!(check_disallowed_methods_allowed_only_in_metal(&bad).unwrap_err().contains("src/openai/planted.rs"));
        let spaced = with(&real, "openai/planted.rs", "#![allow( clippy :: disallowed_methods )]\n");
        assert!(check_disallowed_methods_allowed_only_in_metal(&spaced).is_err());
    }

    // -- a violation planted in the file a single-file lint reads fails it --

    /// The real tree with `from` replaced by `to` in the live code and text of `rel`.
    fn mutated(rel: &str, from: &str, to: &str) -> Vec<Source> {
        let mut all = sources();
        let s = all.iter_mut().find(|s| s.rel == rel).unwrap();
        assert!(s.code.contains(from) || s.text.contains(from), "the mutation target {from:?} is not in src/{rel}");   // a string is only in `text`
        s.code = s.code.replacen(from, to, 1);
        s.text = s.text.replacen(from, to, 1);
        all
    }

    #[test]
    fn each_single_file_lint_fails_on_a_planted_violation() {
        assert!(check_wait_step_check_uses_check(&mutated("metal.rs", "m.check()", "m.check_final()")).is_err());
        assert!(check_wait_step_aborts_at_once(&mutated("engine.rs", "wait_step_check(cb, self.tier", "wait_step_tier(cb, self.tier")).is_err());
        assert!(check_session_entry_points(&mutated("kv256k.rs", "pub fn step_one_checked(", "pub fn step_one_renamed(")).is_err(), "a renamed entry point passed the census");
        let mut with_extra = sources();
        let k = with_extra.iter_mut().find(|s| s.rel == "kv256k.rs").unwrap();
        for v in [&mut k.code, &mut k.text] { v.push_str("\nimpl Kv256kPool { pub fn brand_new(&mut self, s: &mut Kv256kSession) {} }\n"); }
        assert!(check_session_entry_points(&with_extra).unwrap_err().contains("brand_new"), "an unlisted entry point passed");
        assert!(check_append_has_one_body(&mutated("kv256k.rs", "wait_mode(&cb, checked)?;\n            } else {", "wait_mode(&cb, checked)?; wait_mode(&cb, checked)?;\n            } else {")).is_err(), "a seventh wait passed");
        assert!(check_append_claims_summary_pages_whole(&mutated("kv256k.rs", "claim_missing_summary_pages(&mut self.free_sum", "alloc_sum_page(&mut self.free_sum")).is_err());
        assert!(check_load_refuses_radix_first(&mutated("kv256k.rs", "sess.refuse_if_radix_attached(\"load_session_from_engine\")?;", "")).is_err());
        let call = "let r = self.load_session_after_cs(sess, n_toks, checked, hot_pids);";
        assert!(check_load_poisons_after_cs_broadcast(&mutated("kv256k.rs", call, &format!("{call} if r.is_err() {{ return r; }}"))).is_err(), "an early return before the poison passed");
    }
}
