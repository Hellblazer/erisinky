//! Weights split across several Metal buffers give the same output as one buffer. The real
//! trigger is a device whose `maxBufferLength` is smaller than the model (13.3 GiB on a 24 GB M5 Pro against 16.3 GiB);
//! `INK_WEIGHT_CHUNK_GIB` lowers the limit on any device, so a laptop with a larger limit can exercise the same code.
//! Needs the GGUF and the Metal GPU, so it is ignored:
//!
//!     INKLING_GGUF=<path to Inkling-2-Mini-Q4_K_M.gguf> cargo +1.95.0 test --release --locked --test weight_chunks -- --ignored --test-threads=1 --nocapture
//!
//! It runs the built `inkling` binary, one process at a time (an engine holds the 16.3 GiB model; this is a single test
//! function so that the harness cannot run two of them at once), unsplit and then at two chunk limits, and compares the 256
//! greedy tokens of `inkling run --greedy -n 256 --token-log`, unsplit against split. A run that did not split (the override
//! ignored, or a limit larger than the file) fails the test, as does a comparison over fewer than 200 tokens, so it cannot
//! pass vacuously. The same limits are then run with `--kv-disk` (the disk tier, engaged early with `INK_TIER_MIN`), whose
//! cache is exact, so its tokens must equal the plain run's. `QW::off` aborts a dispatch whose weight chunk is not the one
//! bound, so a missing chunk selection on either path fails here.
//!
//! Not covered: the real 24 GB M5 load, which this test cannot reach; it exercises the same planner and bind sites with a
//! smaller limit on a device that has room for the whole file. On a device whose `maxBufferLength` is below the file there
//! is no unsplit baseline: the default run (already split) is compared with the two lower limits, and each must give a
//! different number of buffers and the same tokens. `INK_TEST_BASE_CHUNK_GIB=13` makes the default run split on any
//! device, which is how that branch is run on a laptop with room for the whole file. The batch, 256K and multistream
//! paths are not run split: `bench-batch` and the 256K pool need the M5 tensor path, so their chunked runs would be
//! `m5_` tests.

mod common;

use std::process::Command;

struct Out {
    stderr: String,
}

fn inkling(model: &str, args: &[&str], chunk_gib: Option<&str>, env: &[(&str, &str)]) -> Out {
    let mut c = Command::new(env!("CARGO_BIN_EXE_inkling"));
    // `inkling <command> [options]`: the command comes first
    c.arg(args[0]).args(["-m", model]).args(&args[1..]).current_dir(env!("CARGO_MANIFEST_DIR")).envs(env.iter().copied());
    c.env_remove("INK_WEIGHT_CHUNK_GIB");
    if let Some(g) = chunk_gib {
        c.env("INK_WEIGHT_CHUNK_GIB", g);
    }
    let o = c.output().expect("spawn inkling");
    let out = Out { stderr: String::from_utf8_lossy(&o.stderr).into_owned() };
    assert!(o.status.success(), "inkling {args:?} (chunk limit {chunk_gib:?}) failed: {:?}\n{}", o.status, out.stderr);
    out
}

/// Metal buffers the weights were mapped into: the number after "weights in" on the load line.
fn weight_buffers(stderr: &str) -> usize {
    let l = stderr.lines().find(|l| l.contains("weights in ")).unwrap_or_else(|| panic!("no weights line in:\n{stderr}"));
    let rest = &l[l.find("weights in ").unwrap() + "weights in ".len()..];
    rest.split_whitespace().next().unwrap().parse().unwrap_or_else(|_| panic!("unparsable weights line: {l}"))
}

fn tokens(path: &std::path::Path) -> Vec<u32> {
    let t = std::fs::read_to_string(path).unwrap();
    let line = t.lines().next().unwrap_or_else(|| panic!("empty token log {}", path.display()));
    line.split(|c: char| !c.is_ascii_digit()).filter(|s| !s.is_empty()).map(|s| s.parse().unwrap()).collect()
}

/// The scratch directory, removed when the test ends, including by a failed assertion.
struct TempDir(std::path::PathBuf);

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
#[ignore = "needs the Inkling-2-Mini GGUF (INKLING_GGUF=<path>) and the Metal GPU; run with --ignored"]
fn weights_in_several_buffers_match_one_buffer_token_for_token() {
    let model = common::gguf();
    let dir = TempDir(std::env::temp_dir().join(format!("inkling-weight-chunks-{}", std::process::id())));
    std::fs::create_dir_all(&dir.0).unwrap();

    let gen = |limit: Option<&str>, kv_disk: bool, tag: &str| -> (Vec<u32>, usize) {
        let log = dir.0.join(format!("tokens-{tag}.log"));
        let mut args = vec!["run", "--greedy", "--effort", "none", "-n", "256", "-c", "2048", "--token-log", log.to_str().unwrap(),
                            "-p", "Count from one to three hundred in words, one number per line."];
        if kv_disk { args.push("--kv-disk"); }
        let r = inkling(&model, &args, limit, if kv_disk { &[("INK_TIER_MIN", "64")] } else { &[] });
        // the tier must really have been in use, or the run proves nothing about it
        assert!(!kv_disk || r.stderr.contains("MiB on disk"), "--kv-disk run {tag} never moved any K/V to the disk tier:\n{}", r.stderr);
        (tokens(&log), weight_buffers(&r.stderr))
    };

    // INK_TEST_BASE_CHUNK_GIB=13 makes the "default" run split too, which exercises the small-device branch below on a
    // device that has room for the whole file
    let base_limit = std::env::var("INK_TEST_BASE_CHUNK_GIB").ok();
    let (base_toks, base_bufs) = gen(base_limit.as_deref(), false, "default");
    if base_bufs != 1 {
        // the device's maxBufferLength is below the file (a 24 GB M5 Pro): there is no one-buffer run. The default split is
        // the baseline, and each lower limit must produce a different split with the same tokens.
        eprintln!("[weight_chunks] the default run already maps the weights as {base_bufs} buffers (maxBufferLength is below the file size): comparing it with the lower limits, split against split");
    }
    assert!(base_toks.len() >= 200, "the unsplit run generated only {} tokens: too few to compare", base_toks.len());

    for limit in ["4", "1.5"] {
        let (toks, bufs) = gen(Some(limit), false, &format!("chunk-{limit}"));
        assert!(bufs >= 2 && bufs != base_bufs, "INK_WEIGHT_CHUNK_GIB={limit} gave {bufs} buffers against the default run's {base_bufs}: not a different split, so the comparison would show nothing");
        eprintln!("[weight_chunks] limit {limit} GiB: {bufs} buffers, {} tokens", toks.len());
        assert_eq!(toks, base_toks, "{bufs} weight buffers (limit {limit} GiB) changed the greedy tokens");
    }

    // the disk tier waits on staging buffers and re-binds weights on new encoders mid-layer: its own bind sites
    for limit in [base_limit.as_deref(), Some("4"), Some("1.5")] {
        let (toks, bufs) = gen(limit, true, &format!("kv-disk-{}", limit.unwrap_or("default")));
        eprintln!("[weight_chunks] --kv-disk, limit {limit:?}: {bufs} buffers, {} tokens", toks.len());
        assert_eq!(toks, base_toks, "--kv-disk with {bufs} weight buffers (limit {limit:?}) changed the greedy tokens");
    }
}
