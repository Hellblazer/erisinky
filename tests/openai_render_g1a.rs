// SPDX-License-Identifier: GPL-3.0-or-later
//! Every G1a fixture goes through the renderer, with structural checks on the
//! text. Token-level parity against the reference Jinja render is G1a's own
//! harness (bead gj36.2.6); this test only shows the renderer accepts the whole
//! set and that its output has the shape T gives it.
//!
//! The mapping (fixture JSON -> `render::Message`) is `common::reference_*`; the request
//! parser's typed structs have to reproduce it (`tests/openai_request_path.rs`).
//!
//! Set `G1A_DUMP_DIR` to also write each rendered text to `<dir>/<fixture>.txt`.

mod common;

use common::{g1a_fixtures, reference_effort as effort, reference_message as message, reference_tool as tool};
use inkling::multistream::JVal;
use inkling::openai::render::{render_chat, render_segments, segments_text, Message, Role, Segment, ToolSpec};
use std::fs;
use std::path::PathBuf;

fn fixtures() -> Vec<(String, JVal)> {
    g1a_fixtures().into_iter().map(|(n, _, d)| (n, d)).collect()
}

fn count(hay: &str, needle: &str) -> usize {
    hay.matches(needle).count()
}

#[test]
fn every_g1a_fixture_renders_with_the_shape_of_t() {
    let all = fixtures();
    // G1a needs at least 50; the committed set is larger. A vacuous pass over an
    // empty directory must fail.
    assert!(all.len() >= 50, "only {} fixtures found", all.len());
    let dump = std::env::var("G1A_DUMP_DIR").ok().map(PathBuf::from);
    let mut with_tools = 0;
    for (name, d) in &all {
        let msgs: Vec<Message> = d.get("messages").and_then(JVal::as_arr).unwrap().iter().map(message).collect();
        let tools: Vec<ToolSpec> = d.get("tools").and_then(JVal::as_arr).unwrap_or(&[]).iter().map(tool).collect();
        let eff = effort(d);
        let segs = render_segments(&msgs, &tools, eff.as_ref()).unwrap_or_else(|e| panic!("{name}: {e}"));
        let text = segments_text(&segs);
        // what T itself emitted: message text (which may quote a control literal) is left out of the counts
        let skel: String = segs.iter().filter_map(|s| if let Segment::Template(t) = s { Some(t.as_str()) } else { None }).collect();
        if let Some(dir) = &dump {
            fs::create_dir_all(dir).unwrap();
            fs::write(dir.join(format!("{name}.txt")), &text).unwrap();
        }

        // tools: declared first, once, and only when there are some
        if tools.is_empty() {
            assert_eq!(count(&text, "tool_declare"), 0, "{name}");
        } else {
            with_tools += 1;
            assert!(text.starts_with("<|message_system|>tool_declare<|content_xml|>["), "{name}");
            assert_eq!(count(&skel, "<|content_xml|>"), 1, "{name}");
        }
        // exactly one effort message, before the first non-system message
        assert_eq!(count(&skel, "Thinking effort level: "), 1, "{name}");
        let first_non_system = msgs.iter().position(|m| m.role != Role::System).unwrap();
        let eff_at = text.find("Thinking effort level: ").unwrap();
        let before = &text[..eff_at];
        let n_sys_before = first_non_system;
        assert!(
            count(before, "<|message_system|><|content_text|>") >= n_sys_before,
            "{name}: system messages must precede the effort message"
        );
        // one end_sampling per assistant message, and the last message decides the tail
        let n_assistant = msgs.iter().filter(|m| m.role == Role::Assistant).count();
        assert_eq!(count(&skel, "<|content_model_end_sampling|>"), n_assistant, "{name}");
        assert_eq!(
            text.ends_with("<|content_model_end_sampling|>"),
            msgs.last().unwrap().role == Role::Assistant,
            "{name}"
        );
        // one invocation block per call, one tool message per tool result
        let n_calls: usize = msgs.iter().map(|m| m.tool_calls.len()).sum();
        assert_eq!(count(&skel, "<|content_invoke_tool_json|>"), n_calls, "{name}");
        let n_tool = msgs.iter().filter(|m| m.role == Role::Tool).count();
        assert_eq!(count(&skel, "<|message_tool|>"), n_tool, "{name}");
        // no generation prompt: the text never ends with a bare model header
        assert!(!text.ends_with("<|message_model|>"), "{name}");
    }
    assert!(with_tools >= 49, "only {with_tools} fixtures declared tools");
}

#[test]
fn effort_fixtures_print_the_expected_level() {
    let want = [
        ("syn-09-effort-none-plain", "0"),
        ("syn-11-effort-low-plain", "0.2"),
        ("syn-13-effort-medium-plain", "0.7"),
        ("syn-15-effort-high-plain", "0.9"),
        ("syn-17-effort-xhigh-plain", "0.99"),
        ("p0-run1-req01", "0.9"),
    ];
    let all = fixtures();
    for (name, level) in want {
        let d = &all.iter().find(|(n, _)| n == name).unwrap_or_else(|| panic!("no fixture {name}")).1;
        let msgs: Vec<Message> = d.get("messages").and_then(JVal::as_arr).unwrap().iter().map(message).collect();
        let eff = effort(d);
        let text = render_chat(&msgs, &[], eff.as_ref()).unwrap();
        assert!(
            text.contains(&format!("Thinking effort level: {level}<|end_message|>")),
            "{name}: expected level {level}"
        );
    }
}

#[test]
fn repeated_id_fixtures_concatenate_tool_names() {
    // syn-07: the second call and its result take the id of the first, in one turn.
    let all = fixtures();
    let d = &all.iter().find(|(n, _)| n == "syn-07-repeated-id-same-turn").unwrap().1;
    let msgs: Vec<Message> = d.get("messages").and_then(JVal::as_arr).unwrap().iter().map(message).collect();
    let text = render_chat(&msgs, &[], None).unwrap();
    // The shared id yields two names on each of the two results that carry it.
    let headers: Vec<&str> = text
        .split("<|message_tool|>")
        .skip(1)
        .map(|p| p.split("<|content_text|>").next().unwrap())
        .collect();
    assert_eq!(headers.len(), 3);
    assert_eq!(headers[0], headers[1], "two results with one id share a header");
    assert!(headers[0].len() > headers[2].len(), "a repeated id concatenates the names of both calls: {headers:?}");
}
