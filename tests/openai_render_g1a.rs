// SPDX-License-Identifier: GPL-3.0-or-later
//! Every G1a fixture, request set and renderer-direct set, goes through the renderer, with structural checks on
//! the template text (message text, which may quote a control literal, is left out of the counts). Token-level
//! parity against the reference Jinja render is G1a's own harness (bead gj36.2.6, `tools/g1a_compare.sh`); this
//! test only shows the renderer accepts the whole set, refuses what T refuses, and that its output has the shape
//! T gives it.
//!
//! The mapping (fixture JSON -> `render::Message`) is `common::reference_*`; the request
//! parser's typed structs have to reproduce it (`tests/openai_request_path.rs`).
//!
//! Set `G1A_DUMP_DIR` to also write each rendered text to `<dir>/<fixture>.txt`.

mod common;

use common::{g1a_direct_fixtures, g1a_fixtures, reference_effort as effort, reference_message as message, reference_tool as tool};
use inkling::multistream::JVal;
use inkling::openai::render::{render_chat, render_segments, segments_text, Content, Message, Role, Segment, ToolSpec};
use std::fs;
use std::path::PathBuf;

fn count(hay: &str, needle: &str) -> usize {
    hay.matches(needle).count()
}

fn msgs_of(d: &JVal) -> Vec<Message> {
    d.get("messages").and_then(JVal::as_arr).unwrap().iter().map(message).collect()
}

fn tools_of(d: &JVal) -> Vec<ToolSpec> {
    d.get("tools").and_then(JVal::as_arr).unwrap_or(&[]).iter().map(tool).collect()
}

fn token(r: Role) -> &'static str {
    match r {
        Role::System => "<|message_system|>",
        Role::User => "<|message_user|>",
        Role::Assistant => "<|message_model|>",
        Role::Tool => "<|message_tool|>",
    }
}

/// The text T itself emitted: the template segments joined, so message text cannot move a count.
fn skeleton(segs: &[Segment]) -> String {
    segs.iter().filter_map(|s| if let Segment::Template(t) = s { Some(t.as_str()) } else { None }).collect()
}

#[derive(Default, Debug, PartialEq, Eq)]
struct Census {
    rendered: usize,
    refused: usize,
    with_tools: usize,
    tools_by_json: usize,
}

/// Render every fixture of one set and check its shape; a fixture named `refused` must be refused.
fn check_set(set: &str, all: Vec<(String, String, JVal)>) -> Census {
    let dump = std::env::var("G1A_DUMP_DIR").ok().map(PathBuf::from);
    let mut c = Census::default();
    for (name, _, d) in &all {
        let (msgs, tools, eff) = (msgs_of(d), tools_of(d), effort(d));
        let rendered = render_segments(&msgs, &tools, eff.as_ref());
        if name.contains("refused") {
            let e = rendered.err().unwrap_or_else(|| panic!("{set}/{name}: T refuses this conversation, the renderer rendered it"));
            assert!(!e.0.is_empty(), "{set}/{name}");
            c.refused += 1;
            continue;
        }
        let segs = rendered.unwrap_or_else(|e| panic!("{set}/{name}: {e}"));
        c.rendered += 1;
        let text = segments_text(&segs);
        assert_eq!(render_chat(&msgs, &tools, eff.as_ref()).unwrap(), text, "{set}/{name}");
        let skel = skeleton(&segs);
        if let Some(dir) = &dump {
            fs::create_dir_all(dir).unwrap();
            fs::write(dir.join(format!("{name}.txt")), &text).unwrap();
        }

        // tools: declared first, once, and only when there are some
        c.tools_by_json += !tools.is_empty() as usize;
        if tools.is_empty() {
            assert_eq!(count(&skel, "tool_declare"), 0, "{set}/{name}");
        } else {
            c.with_tools += 1;
            assert!(skel.starts_with("<|message_system|>tool_declare<|content_xml|>"), "{set}/{name}");
            assert_eq!(count(&skel, "<|content_xml|>"), 1, "{set}/{name}");
        }

        // exactly one effort message, placed before the first non-system message (and after every system
        // message that precedes it), or last when the conversation is only system messages
        let marker = "<|message_system|><|content_text|>Thinking effort level: ";
        assert_eq!(count(&skel, marker), 1, "{set}/{name}");
        let at = skel.find(marker).unwrap();
        let end = "<|end_message|>";
        let after_effort = &skel[at + skel[at..].find(end).unwrap() + end.len()..];
        match msgs.iter().position(|m| m.role != Role::System) {
            Some(k) => {
                // the system messages before it each render one block per part (or one for a string)
                let blocks: usize = msgs[..k].iter().map(|m| if let Content::Parts(p) = &m.content { p.len() } else { 1 }).sum();
                assert_eq!(
                    count(&skel[..at], "<|message_system|><|content_text|>"),
                    blocks,
                    "{set}/{name}: system messages before the effort message"
                );
                assert!(
                    after_effort.starts_with(token(msgs[k].role)),
                    "{set}/{name}: the effort message is not followed by the first non-system message"
                );
            }
            None => assert_eq!(after_effort, "", "{set}/{name}: with only system messages the effort message is last"),
        }

        // one end_sampling per assistant message, and the last message decides the tail
        let n_assistant = msgs.iter().filter(|m| m.role == Role::Assistant).count();
        assert_eq!(count(&skel, "<|content_model_end_sampling|>"), n_assistant, "{set}/{name}");
        assert_eq!(skel.ends_with("<|content_model_end_sampling|>"), msgs.last().unwrap().role == Role::Assistant, "{set}/{name}");
        // one invocation block per call, one tool message per tool result
        let n_calls: usize = msgs.iter().map(|m| m.tool_calls.len()).sum();
        assert_eq!(count(&skel, "<|content_invoke_tool_json|>"), n_calls, "{set}/{name}");
        // a tool result renders one block per part (none for an empty parts array, or null content)
        let n_tool_blocks: usize = msgs
            .iter()
            .filter(|m| m.role == Role::Tool)
            .map(|m| match &m.content {
                Content::Parts(p) => p.len(),
                Content::Text(_) => 1,
                Content::None => 0,
            })
            .sum();
        assert_eq!(count(&skel, "<|message_tool|>"), n_tool_blocks, "{set}/{name}");
        // no generation prompt: the text never ends with a bare model header
        assert!(!text.ends_with("<|message_model|>"), "{set}/{name}");
    }
    assert_eq!(c.with_tools, c.tools_by_json, "{set}: tools declared vs tools in the fixtures");
    c
}

#[test]
fn every_g1a_fixture_renders_with_the_shape_of_t() {
    let all = g1a_fixtures();
    // A vacuous pass over an empty or short directory must fail: the committed set is exactly this many.
    assert_eq!(all.len(), 129, "request set");
    let c = check_set("g1a", all);
    assert_eq!(c, Census { rendered: 126, refused: 3, with_tools: 105, tools_by_json: 105 });
}

#[test]
fn every_renderer_direct_fixture_renders_or_is_refused_as_t_does() {
    let all = g1a_direct_fixtures();
    assert_eq!(all.len(), 24, "renderer-direct set");
    let c = check_set("g1a-direct", all);
    assert_eq!(c, Census { rendered: 14, refused: 10, with_tools: 6, tools_by_json: 6 });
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
        ("syn-49-effort-minimal-plain", "0.1"),
        ("syn-51-effort-max-plain", "0.99"),
    ];
    let all = g1a_fixtures();
    for (name, level) in want {
        let d = &all.iter().find(|(n, _, _)| n == name).unwrap_or_else(|| panic!("no fixture {name}")).2;
        let text = render_chat(&msgs_of(d), &[], effort(d).as_ref()).unwrap();
        assert!(text.contains(&format!("Thinking effort level: {level}<|end_message|>")), "{name}: expected level {level}");
    }
}

/// The tool-result headers (the text between `<|message_tool|>` and `<|content_text|>`) of a fixture, in order.
fn tool_headers(name: &str) -> Vec<String> {
    let all = g1a_fixtures();
    let d = &all.iter().find(|(n, _, _)| n == name).unwrap_or_else(|| panic!("no fixture {name}")).2;
    let text = render_chat(&msgs_of(d), &tools_of(d), None).unwrap();
    text.split("<|message_tool|>").skip(1).map(|p| p.split("<|content_text|>").next().unwrap().to_string()).collect()
}

#[test]
fn repeated_id_fixtures_concatenate_every_matching_tool_name_in_message_order() {
    // syn-07: calls (run_shell_command, id X), (read_file, id X), (read_file, id Y); results for X, X, Y.
    assert_eq!(tool_headers("syn-07-repeated-id-same-turn"), ["run_shell_commandread_file", "run_shell_commandread_file", "read_file"]);
    // syn-08: id V on a run_shell_command call, again on a read_file call two turns later, and id F, G between and after.
    assert_eq!(
        tool_headers("syn-08-repeated-id-across-turns"),
        ["run_shell_commandread_file", "read_file", "run_shell_commandread_file", "run_shell_command"]
    );
    // the same name twice is written twice (nothing deduplicates)
    assert_eq!(tool_headers("syn-65-repeated-id-same-name-same-turn"), ["read_fileread_file", "read_fileread_file"]);
    assert_eq!(tool_headers("syn-66-repeated-id-same-name-across-turns"), ["read_fileread_file", "read_fileread_file"]);
}

#[test]
fn unmatched_missing_and_named_tool_results_have_the_header_t_gives_them() {
    assert_eq!(tool_headers("syn-67-tool-call-id-unmatched"), ["read_file", ""]);
    assert_eq!(tool_headers("syn-68-tool-call-id-empty-string"), ["read_file", ""]);
    assert_eq!(tool_headers("syn-69-tool-call-id-missing"), [""]);
    assert_eq!(tool_headers("syn-70-tool-call-id-null-array-content"), ["", ""]);
    assert_eq!(tool_headers("syn-64-name-tool-wins-over-call-id"), ["explicit", "list_dir"]);
}

/// Bead h75z (review M1): T tests a name and an id for truthiness, so an empty string is the same as none.
/// Mutants that read `Some("")` as present (`own-name-mismatch-empty-name`, `own-toolcallid-empty-matches`) fail here.
#[test]
fn empty_string_names_and_ids_are_absent_as_in_t() {
    // an empty tool-result name falls through to the call id's tool name (T:52)
    assert_eq!(tool_headers("syn-80-name-tool-empty-falls-to-call-id"), ["read_file"]);
    // a call id "" and a tool_call_id "" do not match: no name (T:54)
    assert_eq!(tool_headers("syn-81-tool-call-id-empty-matches-empty-call-id"), [""]);
    // an empty assistant name beside a tool call is no mismatch (T:103) and adds nothing to the header (T:65)
    let all = g1a_fixtures();
    let d = &all.iter().find(|(n, _, _)| n == "syn-79-name-assistant-empty-with-call").unwrap().2;
    let text = render_chat(&msgs_of(d), &tools_of(d), None).unwrap();
    let headers: Vec<&str> = text.split("<|message_model|>").skip(1).map(|p| p.split("<|content_").next().unwrap()).collect();
    // the call turn's header is the call's own name, the text turn's is empty
    assert_eq!(headers, ["read_file", ""], "an empty assistant name adds nothing to the header");
}
