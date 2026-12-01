// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Hal Hildebrand

//! A minimal zero-dependency JSON parser (`parse_json`, `JVal`) and the string escaper the servers write with.

#[derive(Debug, Clone)]
pub enum JVal {
    Null,
    Bool(bool),
    /// A number: its f64 value and, when `parse_json` produced it, its source text (the lexeme).
    /// Python's `json.loads` keeps an int lexeme as an exact int of any size and a float lexeme as
    /// a float, and the chat template prints them that way, so a value read from JSON must not
    /// lose its lexeme. A value built in code has none (`JVal::num`).
    Num(f64, Option<Box<str>>),
    Str(String),
    Arr(Vec<JVal>),
    Obj(Vec<(String, JVal)>),
}

impl JVal {
    /// The member `key`. A repeated key yields its LAST value, as Python's `json.loads` and every other
    /// JSON reader this crate's inputs meet do (the renderer's `dict_pairs` agrees).
    pub fn get(&self, key: &str) -> Option<&JVal> {
        if let JVal::Obj(pairs) = self {
            for (k, v) in pairs.iter().rev() {
                if k == key {
                    return Some(v);
                }
            }
        }
        None
    }
    pub fn as_str(&self) -> Option<&str> {
        if let JVal::Str(s) = self { Some(s) } else { None }
    }
    /// A number built in code: no lexeme, so it prints as an int when integral and as a float otherwise.
    pub fn num(n: f64) -> JVal {
        JVal::Num(n, None)
    }
    pub fn as_f64(&self) -> Option<f64> {
        if let JVal::Num(n, _) = self { Some(*n) } else { None }
    }
    /// The source text of a parsed number.
    pub fn lexeme(&self) -> Option<&str> {
        if let JVal::Num(_, Some(l)) = self { Some(l) } else { None }
    }
    /// True for a parsed number whose text has no fraction or exponent: Python reads it as an int.
    pub fn is_int_lexeme(&self) -> bool {
        self.lexeme().is_some_and(is_int_lexeme)
    }
    /// The exact value of an int lexeme, or None for any other value or one beyond i128.
    pub fn as_exact_int(&self) -> Option<i128> {
        let l = self.lexeme().filter(|l| is_int_lexeme(l))?;
        normalize_int_lexeme(l).parse().ok()
    }
    pub fn as_u64(&self) -> Option<u64> {
        self.as_f64().map(|n| n as u64)
    }
    pub fn as_bool(&self) -> Option<bool> {
        if let JVal::Bool(b) = self { Some(*b) } else { None }
    }
    pub fn as_arr(&self) -> Option<&[JVal]> {
        if let JVal::Arr(v) = self { Some(v) } else { None }
    }
}

/// An int lexeme has no `.`, `e` or `E`: what Python's `json.loads` turns into an `int`.
pub fn is_int_lexeme(l: &str) -> bool {
    !l.bytes().any(|c| matches!(c, b'.' | b'e' | b'E'))
}

/// The digits of an int lexeme as Python prints the int: no `+`, no leading zeros, `-0` is `0`.
pub fn normalize_int_lexeme(l: &str) -> String {
    let (neg, digits) = match l.strip_prefix('-') {
        Some(d) => (true, d),
        None => (false, l.strip_prefix('+').unwrap_or(l)),
    };
    let digits = digits.trim_start_matches('0');
    if digits.is_empty() {
        "0".into()
    } else if neg {
        format!("-{digits}")
    } else {
        digits.into()
    }
}

/// Maximum container nesting accepted by `parse_json`. Deeper input is an
/// error rather than a stack overflow.
const MAX_JSON_DEPTH: usize = 128;

pub fn parse_json(s: &str) -> Result<JVal, String> {
    let b = s.as_bytes();
    let mut i = 0usize;
    let v = parse_jval(b, &mut i, 0)?;
    skip_ws(b, &mut i);
    if i < b.len() {
        return Err(format!("trailing data at {i}"));
    }
    Ok(v)
}

fn parse_hex4(b: &[u8], at: usize) -> Result<u16, String> {
    if at + 4 > b.len() {
        return Err("short \\u escape".into());
    }
    let hex = std::str::from_utf8(&b[at..at + 4]).map_err(|e| e.to_string())?;
    u16::from_str_radix(hex, 16).map_err(|e| e.to_string())
}

fn skip_ws(b: &[u8], i: &mut usize) {
    while *i < b.len() && matches!(b[*i], b' ' | b'\t' | b'\r' | b'\n') {
        *i += 1;
    }
}

fn parse_jstr(b: &[u8], i: &mut usize) -> Result<String, String> {
    if *i >= b.len() || b[*i] != b'"' {
        return Err(format!("expected '\"' at {}", *i));
    }
    *i += 1;
    let mut out = String::new();
    while *i < b.len() {
        let c = b[*i];
        *i += 1;
        if c == b'"' {
            return Ok(out);
        }
        if c == b'\\' {
            if *i >= b.len() {
                return Err("unterminated escape".into());
            }
            let e = b[*i];
            *i += 1;
            match e {
                b'"' => out.push('"'),
                b'\\' => out.push('\\'),
                b'/' => out.push('/'),
                b'b' => out.push('\x08'),
                b'f' => out.push('\x0c'),
                b'n' => out.push('\n'),
                b'r' => out.push('\r'),
                b't' => out.push('\t'),
                b'u' => {
                    let code = parse_hex4(b, *i)?;
                    *i += 4;
                    if (0xD800..=0xDBFF).contains(&code) {
                        // A high surrogate must be followed by a \uXXXX low surrogate.
                        if !(*i + 6 <= b.len() && b[*i] == b'\\' && b[*i + 1] == b'u') {
                            return Err("lone high surrogate in \\u escape".into());
                        }
                        let lo = parse_hex4(b, *i + 2)?;
                        if !(0xDC00..=0xDFFF).contains(&lo) {
                            return Err("high surrogate not followed by a low surrogate".into());
                        }
                        *i += 6;
                        let cp = 0x10000 + (((code as u32 - 0xD800) << 10) | (lo as u32 - 0xDC00));
                        out.push(char::from_u32(cp).ok_or("invalid surrogate pair")?);
                    } else if (0xDC00..=0xDFFF).contains(&code) {
                        return Err("lone low surrogate in \\u escape".into());
                    } else {
                        out.push(char::from_u32(code as u32).ok_or("invalid \\u escape")?);
                    }
                }
                _ => return Err(format!("unknown escape '\\{}'", e as char)),
            }
        } else {
            // Decode UTF-8 multi-byte characters cleanly
            let start = *i - 1;
            if c < 0x80 {
                out.push(c as char);
            } else {
                let len = if c & 0xE0 == 0xC0 {
                    2
                } else if c & 0xF0 == 0xE0 {
                    3
                } else {
                    4
                };
                let end = (start + len).min(b.len());
                *i = end;
                if let Ok(seg) = std::str::from_utf8(&b[start..end]) {
                    out.push_str(seg);
                }
            }
        }
    }
    Err("unterminated string".into())
}

fn parse_jval(b: &[u8], i: &mut usize, depth: usize) -> Result<JVal, String> {
    skip_ws(b, i);
    if *i >= b.len() {
        return Err("unexpected EOF".into());
    }
    match b[*i] {
        b'"' => Ok(JVal::Str(parse_jstr(b, i)?)),
        b'{' => {
            if depth >= MAX_JSON_DEPTH {
                return Err(format!("nesting deeper than {MAX_JSON_DEPTH}"));
            }
            *i += 1;
            let mut pairs = Vec::new();
            skip_ws(b, i);
            if *i < b.len() && b[*i] == b'}' {
                *i += 1;
                return Ok(JVal::Obj(pairs));
            }
            loop {
                skip_ws(b, i);
                let k = parse_jstr(b, i)?;
                skip_ws(b, i);
                if *i >= b.len() || b[*i] != b':' {
                    return Err(format!("expected ':' at {}", *i));
                }
                *i += 1;
                let v = parse_jval(b, i, depth + 1)?;
                pairs.push((k, v));
                skip_ws(b, i);
                if *i < b.len() && b[*i] == b',' {
                    *i += 1;
                    continue;
                }
                if *i < b.len() && b[*i] == b'}' {
                    *i += 1;
                    return Ok(JVal::Obj(pairs));
                }
                return Err(format!("expected ',' or '}}' at {}", *i));
            }
        }
        b'[' => {
            if depth >= MAX_JSON_DEPTH {
                return Err(format!("nesting deeper than {MAX_JSON_DEPTH}"));
            }
            *i += 1;
            let mut arr = Vec::new();
            skip_ws(b, i);
            if *i < b.len() && b[*i] == b']' {
                *i += 1;
                return Ok(JVal::Arr(arr));
            }
            loop {
                arr.push(parse_jval(b, i, depth + 1)?);
                skip_ws(b, i);
                if *i < b.len() && b[*i] == b',' {
                    *i += 1;
                    continue;
                }
                if *i < b.len() && b[*i] == b']' {
                    *i += 1;
                    return Ok(JVal::Arr(arr));
                }
                return Err(format!("expected ',' or ']' at {}", *i));
            }
        }
        b't' => {
            if b[*i..].starts_with(b"true") {
                *i += 4;
                Ok(JVal::Bool(true))
            } else {
                Err("invalid literal".into())
            }
        }
        b'f' => {
            if b[*i..].starts_with(b"false") {
                *i += 5;
                Ok(JVal::Bool(false))
            } else {
                Err("invalid literal".into())
            }
        }
        b'n' => {
            if b[*i..].starts_with(b"null") {
                *i += 4;
                Ok(JVal::Null)
            } else {
                Err("invalid literal".into())
            }
        }
        _ => {
            let start = *i;
            while *i < b.len()
                && matches!(b[*i], b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E')
            {
                *i += 1;
            }
            let s = std::str::from_utf8(&b[start..*i]).map_err(|e| e.to_string())?;
            // JSON allows no leading '+', no leading zero on the integer part ("007", "-01") and a digit on each side of the
            // '.' (".5", "1."); Rust's float parser accepts all of them
            let int_part = s.strip_prefix('-').unwrap_or(s);
            let int_digits = int_part.bytes().take_while(u8::is_ascii_digit).count();
            let after_int = &int_part[int_digits..];
            let frac_empty = after_int.strip_prefix('.').is_some_and(|f| !f.bytes().next().is_some_and(|c| c.is_ascii_digit()));
            if int_digits == 0 || (int_digits > 1 && int_part.starts_with('0')) || frac_empty {
                return Err(format!("bad number '{s}'"));
            }
            let n: f64 = s.parse().map_err(|_| format!("bad number '{s}'"))?;
            Ok(JVal::Num(n, Some(s.into())))
        }
    }
}

pub fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn nest_arr(n: usize) -> String {
        format!("{}{}", "[".repeat(n), "]".repeat(n))
    }

    fn nest_obj(n: usize) -> String {
        format!("{}1{}", "{\"a\":".repeat(n), "}".repeat(n))
    }

    #[test]
    fn depth_128_arrays_parse_and_129_fails() {
        assert!(parse_json(&nest_arr(128)).is_ok());
        assert!(parse_json(&nest_arr(129)).is_err());
    }

    #[test]
    fn depth_128_objects_parse_and_129_fails() {
        assert!(parse_json(&nest_obj(128)).is_ok());
        assert!(parse_json(&nest_obj(129)).is_err());
    }

    #[test]
    fn trailing_data_is_an_error() {
        assert!(parse_json("{\"a\":1} x").is_err());
        assert!(parse_json("{} {}").is_err());
        assert!(parse_json("1 2").is_err());
        assert!(parse_json("[1]]").is_err());
    }

    #[test]
    fn trailing_whitespace_is_accepted() {
        assert!(parse_json("{\"a\":1}  \n").is_ok());
        assert!(parse_json("\t [1, 2] \r\n").is_ok());
    }

    #[test]
    fn lone_surrogates_are_errors() {
        assert!(parse_json(r#""\ud800""#).is_err());
        assert!(parse_json(r#""\udc00""#).is_err());
        assert!(parse_json(r#""\ud800x""#).is_err());
        assert!(parse_json(r#""\ud800A""#).is_err());
        assert!(parse_json(r#""\ud800\ud800""#).is_err());
        assert!(parse_json(r#""\ude00\ud83d""#).is_err());
    }

    #[test]
    fn unknown_escape_is_an_error() {
        assert!(parse_json(r#""\q""#).is_err());
        assert!(parse_json(r#""a\xb""#).is_err());
    }

    #[test]
    fn surrogate_pair_decodes() {
        // real `\uXXXX` escapes (a raw string keeps the backslashes), not the characters themselves
        let v = parse_json(r#""\ud83d\ude00""#).unwrap();
        assert_eq!(v.as_str(), Some("\u{1F600}"));
        let v = parse_json(r#""a\ud83d\ude00b""#).unwrap();
        assert_eq!(v.as_str(), Some("a\u{1F600}b"));
        // the ends of the pair range: U+10000 and U+10FFFF
        assert_eq!(parse_json(r#""\ud800\udc00""#).unwrap().as_str(), Some("\u{10000}"));
        assert_eq!(parse_json(r#""\udbff\udfff""#).unwrap().as_str(), Some("\u{10FFFF}"));
        // the low half decides the low 10 bits and the high half the next 10
        assert_eq!(parse_json(r#""\ud801\udc37""#).unwrap().as_str(), Some("\u{10437}"));
        assert_eq!(parse_json(r#""\ud83e\udd80""#).unwrap().as_str(), Some("\u{1F980}"));
    }

    #[test]
    fn bmp_unicode_escape_decodes() {
        let v = parse_json(r#""\u0041\u00e9\u4e2d""#).unwrap();
        assert_eq!(v.as_str(), Some("A\u{e9}\u{4e2d}"));
        assert_eq!(parse_json(r#""\u0000\uffff\ud7ff\ue000""#).unwrap().as_str(), Some("\u{0}\u{ffff}\u{d7ff}\u{e000}"));
        // escapes and literals side by side decode alike
        assert_eq!(parse_json("\"\u{e9}\\u00e9\"").unwrap().as_str(), Some("\u{e9}\u{e9}"));
    }

    #[test]
    fn simple_escapes_decode() {
        let v = parse_json(r#""\"\\\/\b\f\n\r\t""#).unwrap();
        assert_eq!(v.as_str(), Some("\"\\/\x08\x0c\n\r\t"));
    }

    #[test]
    fn nested_values_read_back() {
        let v = parse_json(r#"{"a":{"b":[1,{"c":"x"},[true,null]]},"d":[]}"#).unwrap();
        let b = v.get("a").unwrap().get("b").unwrap().as_arr().unwrap();
        assert_eq!(b.len(), 3);
        assert_eq!(b[0].as_f64(), Some(1.0));
        assert_eq!(b[1].get("c").unwrap().as_str(), Some("x"));
        let inner = b[2].as_arr().unwrap();
        assert_eq!(inner[0].as_bool(), Some(true));
        assert!(matches!(inner[1], JVal::Null));
        assert_eq!(v.get("d").unwrap().as_arr().unwrap().len(), 0);
    }

    #[test]
    fn numbers_with_exponents_parse() {
        assert_eq!(parse_json("1e3").unwrap().as_f64(), Some(1000.0));
        assert_eq!(parse_json("-2.5E-2").unwrap().as_f64(), Some(-0.025));
        assert_eq!(parse_json("0.5").unwrap().as_f64(), Some(0.5));
        assert_eq!(parse_json("[1E+2]").unwrap().as_arr().unwrap()[0].as_f64(), Some(100.0));
    }

    #[test]
    fn numbers_keep_their_source_text() {
        let lex = |s: &str| parse_json(s).unwrap().lexeme().map(str::to_string);
        assert_eq!(lex("1.0").as_deref(), Some("1.0"));
        assert_eq!(lex("-0").as_deref(), Some("-0"));
        assert_eq!(lex("1E+2").as_deref(), Some("1E+2"));
        assert_eq!(lex("123456789012345678").as_deref(), Some("123456789012345678"));
        let v = parse_json("[1, 1.0, 1e0, -0, 0]").unwrap();
        let ints: Vec<bool> = v.as_arr().unwrap().iter().map(JVal::is_int_lexeme).collect();
        assert_eq!(ints, [true, false, false, true, true]);
        assert_eq!(parse_json("123456789012345678").unwrap().as_exact_int(), Some(123_456_789_012_345_678));
        assert_eq!(parse_json("-0").unwrap().as_exact_int(), Some(0));
        assert_eq!(parse_json("1.0").unwrap().as_exact_int(), None);
        assert_eq!(parse_json(&"9".repeat(60)).unwrap().as_exact_int(), None); // beyond i128
        // a number made in code has no text and is never an int lexeme
        assert_eq!(JVal::num(1.0).lexeme(), None);
        assert!(!JVal::num(1.0).is_int_lexeme());
        assert_eq!(JVal::num(1.0).as_f64(), Some(1.0));
    }

    #[test]
    fn a_leading_plus_a_leading_zero_or_an_empty_integer_or_fraction_is_not_json() {
        for bad in ["+1", "007", "-01", "00", "[1, 01]", "{\"a\": +1}", "-007.5", "+1e3", ".5", "1.", "-.5", "-", "1.e3", "[1., 2]"] {
            assert!(parse_json(bad).is_err(), "{bad} parsed");
        }
        for good in ["0", "-0", "0.5", "-0.5", "10", "0e1", "1E+2", "1e-2", "100", "1.5e3", "0.0"] {
            assert!(parse_json(good).is_ok(), "{good} was refused");
        }
    }

    #[test]
    fn int_lexemes_normalize_as_python_ints() {
        for (l, want) in [("0", "0"), ("-0", "0"), ("007", "7"), ("-007", "-7"), ("+5", "5"), ("00", "0"), ("123", "123")] {
            assert_eq!(normalize_int_lexeme(l), want, "{l}");
        }
        assert!(is_int_lexeme("12") && is_int_lexeme("-3"));
        assert!(!is_int_lexeme("1.0") && !is_int_lexeme("1e3") && !is_int_lexeme("1E3"));
    }

    #[test]
    fn a_repeated_key_reads_as_its_last_value() {
        let v = parse_json(r#"{"a":1,"b":2,"a":3}"#).unwrap();
        assert_eq!(v.get("a").and_then(JVal::as_f64), Some(3.0));
        assert_eq!(v.get("b").and_then(JVal::as_f64), Some(2.0));
        assert!(v.get("c").is_none());
        // all three members are kept, in order, for a caller that walks them
        assert!(matches!(&v, JVal::Obj(p) if p.len() == 3));
    }

    #[test]
    fn literals_parse() {
        assert_eq!(parse_json("true").unwrap().as_bool(), Some(true));
        assert_eq!(parse_json("false").unwrap().as_bool(), Some(false));
        assert!(matches!(parse_json("null").unwrap(), JVal::Null));
        assert!(parse_json("tru").is_err());
    }

    #[test]
    fn openai_style_body_parses() {
        let body = r#"{"model":"qwen","messages":[{"role":"system","content":"be brief"},
            {"role":"user","content":"hi é 😀"}],"max_tokens":256,
            "stream":true,"temperature":0.7}"#;
        let v = parse_json(body).unwrap();
        assert_eq!(v.get("model").unwrap().as_str(), Some("qwen"));
        assert_eq!(v.get("messages").unwrap().as_arr().unwrap().len(), 2);
        assert_eq!(v.get("max_tokens").unwrap().as_u64(), Some(256));
        assert_eq!(v.get("stream").unwrap().as_bool(), Some(true));
        assert_eq!(v.get("temperature").unwrap().as_f64(), Some(0.7));
    }

    /// Each line of a qwen-code capture is `{seq, ts, method, path, body}`
    /// where `body` is the real chat-completions request.
    fn check_capture(name: &str, jsonl: &str, want_model: &str) {
        let mut n = 0;
        for (ln, line) in jsonl.lines().filter(|l| !l.trim().is_empty()).enumerate() {
            let rec = parse_json(line).unwrap_or_else(|e| panic!("{name} line {ln}: {e}"));
            let body = rec.get("body").unwrap_or_else(|| panic!("{name} line {ln}: no body"));
            assert_eq!(body.get("model").and_then(JVal::as_str), Some(want_model), "{name} line {ln}");
            assert_eq!(body.get("stream").and_then(JVal::as_bool), Some(true), "{name} line {ln}");
            let msgs = body.get("messages").and_then(JVal::as_arr).unwrap();
            assert!(!msgs.is_empty(), "{name} line {ln}");
            for m in msgs {
                assert!(m.get("role").and_then(JVal::as_str).is_some(), "{name} line {ln}");
            }
            assert_eq!(body.get("tools").and_then(JVal::as_arr).map(|t| t.len()), Some(63), "{name} line {ln}");
            n += 1;
        }
        assert!(n > 0, "{name}: no records examined");
    }

    #[test]
    fn real_qwen_code_bodies_round_trip() {
        let run2 = include_str!("../tests/fixtures/qwen-code-0.15.6/run-2.jsonl");
        let think = include_str!("../tests/fixtures/qwen-code-0.15.6/thinking/run-1.jsonl");
        check_capture("run-2", run2, "qwen");
        check_capture("thinking/run-1", think, "inkling-2-mini");
        // message counts grow turn by turn: spot-check first and last of run-2
        let counts: Vec<usize> = run2
            .lines()
            .map(|l| {
                parse_json(l).unwrap().get("body").unwrap().get("messages").unwrap().as_arr().unwrap().len()
            })
            .collect();
        assert_eq!((counts.first().copied(), counts.last().copied()), (Some(4), Some(23)));
    }
}
