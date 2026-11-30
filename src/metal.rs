//! Thin, zero-overhead-ish wrapper around objc2-metal for compute work.

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::*;
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr::NonNull;

pub type Buf = Retained<ProtocolObject<dyn MTLBuffer>>;
pub type Pso = Retained<ProtocolObject<dyn MTLComputePipelineState>>;
pub type CmdBuf = Retained<ProtocolObject<dyn MTLCommandBuffer>>;

pub struct Gpu {
    pub dev: Retained<ProtocolObject<dyn MTLDevice>>,
    pub queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    lib: Retained<ProtocolObject<dyn MTLLibrary>>,
    psos: std::cell::RefCell<HashMap<String, Pso>>,
    ws: WorkingSetPolicy,
    ws_warned: Cell<bool>,
}

impl Gpu {
    pub fn new(src: &str, kernels: &[&str]) -> Gpu {
        let dev = MTLCreateSystemDefaultDevice().expect("no Metal device");
        let queue = dev.newCommandQueue().expect("queue");
        let opts = MTLCompileOptions::new();
        opts.setMathMode(MTLMathMode::Fast);
        opts.setLanguageVersion(MTLLanguageVersion::Version4_0);
        let lib = dev
            .newLibraryWithSource_options_error(&NSString::from_str(src), Some(&opts))
            .unwrap_or_else(|e| panic!("Metal compile failed:\n{}", e.localizedDescription()));
        let ws = WorkingSetPolicy::from_env().unwrap_or_else(|e| panic!("{e}"));
        let g = Gpu { dev, queue, lib, psos: Default::default(), ws, ws_warned: Cell::new(false) };
        for k in kernels { g.pso(k); }
        g
    }

    /// pipeline state by kernel name (compiled on first use; production kernels are pre-built at load)
    pub fn pso(&self, name: &str) -> Pso {
        if let Some(p) = self.psos.borrow().get(name) { return p.clone(); }
        let f = self.lib.newFunctionWithName(&NSString::from_str(name)).unwrap_or_else(|| panic!("kernel {name} missing"));
        let p = self.dev.newComputePipelineStateWithFunction_error(&f).unwrap_or_else(|e| panic!("pso {name}: {}", e.localizedDescription()));
        self.psos.borrow_mut().insert(name.to_string(), p.clone());
        p
    }

    /// largest buffer the device can create
    pub fn max_buffer_len(&self) -> usize { self.dev.maxBufferLength() }

    /// The working-set budget the allocation check compares against: the device's recommendedMaxWorkingSetSize, or
    /// `INK_WORKING_SET_GIB` (a test hook that simulates a smaller device).
    pub fn working_set_bytes(&self) -> usize {
        self.ws.override_bytes.unwrap_or(self.dev.recommendedMaxWorkingSetSize() as usize)
    }

    /// Compare what the device has actually allocated to this process (`currentAllocatedSize`, which counts the no-copy
    /// weight buffers: measured on macOS 26, a 4 GiB file mapping wrapped by `newBufferWithBytesNoCopy` adds 4 GiB) with
    /// the working-set budget. Over it, warn once: the working set is a hint, not a limit, and many configurations run
    /// above it, so this is not a prediction of failure; a failing command buffer is still caught by `wait_ok`.
    /// `INK_STRICT_WORKING_SET=1` makes it fatal instead. Call after allocations settle (not between a grow and the
    /// release of the buffer it replaces), e.g. after load and after a K/V or prefill-arena grow.
    /// Strict mode sees only the settled state: during a K/V grow the old and the new buffer are both live for a moment, and
    /// that transient peak (steady state plus the old buffer) is never compared against the budget, so a run can pass strict
    /// mode and still overshoot briefly. That overshoot cannot corrupt output (nothing is in flight during a grow; an allocation
    /// failure is a panic and a failed command buffer is caught by `wait_ok`), but strict mode is not a bound on peak memory.
    pub fn check_working_set(&self) {
        let used = self.dev.currentAllocatedSize() as usize;
        let Some(msg) = working_set_report(used, self.working_set_bytes(), self.ws.override_bytes.is_some()) else { return };
        if self.ws.strict { fatal(&format!("{msg}; refusing to continue (INK_STRICT_WORKING_SET=1)")); }
        if !self.ws_warned.replace(true) { eprintln!("[inkling] WARNING: {msg}. This is a warning, not a failure: the working set is a hint and many runs complete above it. \
            If output is wrong or the run aborts with a command-buffer error, raise iogpu.wired_limit_mb or reduce context (-c)"); }
    }

    pub fn buffer(&self, len: usize) -> Buf {
        self.dev.newBufferWithLength_options(len.max(16), MTLResourceOptions::StorageModeShared).expect("alloc buffer")
    }

    pub fn buffer_with(&self, data: &[u8]) -> Buf {
        let b = self.buffer(data.len());
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), b.contents().as_ptr() as *mut u8, data.len()); }
        b
    }

    /// Wrap existing page-aligned memory (e.g. an mmapped model file) without copying.
    pub fn buffer_nocopy(&self, ptr: *mut u8, len: usize) -> Buf {
        unsafe {
            self.dev
                .newBufferWithBytesNoCopy_length_options_deallocator(
                    NonNull::new(ptr as *mut c_void).unwrap(), len, MTLResourceOptions::StorageModeShared, None)
                .expect("no-copy buffer (needs page-aligned ptr/len)")
        }
    }

    pub fn cmd(&self) -> CmdBuf { self.queue.commandBufferWithUnretainedReferences().expect("cmdbuf") }
}

const GIB: f64 = (1u64 << 30) as f64;

/// Where `INK_WORKING_SET_GIB` / `INK_STRICT_WORKING_SET` are read. `INK_ALLOW_OVERCOMMIT` (l6ql r0) is gone and is ignored:
/// the check no longer refuses by default, so there is nothing to allow.
#[derive(Default, Clone, Copy, Debug, PartialEq)]
pub struct WorkingSetPolicy {
    /// simulated budget in bytes (`INK_WORKING_SET_GIB`), a test hook
    pub override_bytes: Option<usize>,
    /// `INK_STRICT_WORKING_SET=1`: exceeding the budget is fatal instead of a warning
    pub strict: bool,
}

impl WorkingSetPolicy {
    pub fn from_env() -> Result<Self, String> {
        Self::from_vars(std::env::var("INK_WORKING_SET_GIB").ok().as_deref(), std::env::var("INK_STRICT_WORKING_SET").ok().as_deref())
    }
    pub fn from_vars(gib: Option<&str>, strict: Option<&str>) -> Result<Self, String> {
        let override_bytes = match gib {
            None => None,
            Some(v) => match v.trim().parse::<f64>() {
                Ok(g) if g.is_finite() && g > 0.0 => Some((g * GIB) as usize),
                _ => return Err(format!("INK_WORKING_SET_GIB={v:?} is not a positive number of GiB (for example 10 or 17.5)")),
            },
        };
        Ok(WorkingSetPolicy { override_bytes, strict: strict == Some("1") })
    }
}

/// The working-set warning text when `used` exceeds `budget`, else `None`.
pub fn working_set_report(used: usize, budget: usize, simulated: bool) -> Option<String> {
    if used <= budget { return None; }
    Some(format!("GPU allocation {:.2} GiB exceeds the working set {:.2} GiB{} (weights, K/V cache and scratch allocated so far)",
        used as f64 / GIB, budget as f64 / GIB, if simulated { " (INK_WORKING_SET_GIB)" } else { " (recommendedMaxWorkingSetSize)" }))
}

/// MTLCommandBufferErrorOutOfMemory
const ERR_OUT_OF_MEMORY: isize = 8;

/// Why a completed command buffer failed, or `None` if it finished cleanly (status Completed, no error).
/// Metal reports GPU memory exhaustion (and watchdog timeouts, invalid resources) only through this status and error;
/// `waitUntilCompleted` itself returns normally, and the output buffers just hold stale or zero data.
pub fn cmdbuf_failure(cb: &ProtocolObject<dyn MTLCommandBuffer>) -> Option<String> {
    let status = cb.status();
    let err = cb.error();
    if status == MTLCommandBufferStatus::Completed && err.is_none() { return None; }
    let err_txt = match &err {
        Some(e) => format!("{} (domain {}, code {})", e.localizedDescription(), e.domain(), e.code()),
        None => "none".to_string(),
    };
    let ws = cb.device().recommendedMaxWorkingSetSize() as f64 / GIB;
    Some(failure_message(&status_name(status), &err_txt, err.as_ref().map(|e| e.code()), ws))
}

/// The GPU-memory advice appears only for MTLCommandBufferErrorOutOfMemory; any other failure is reported plainly.
fn failure_message(status: &str, err_txt: &str, code: Option<isize>, ws_gib: f64) -> String {
    let base = format!("Metal command buffer failed (status={status}, error={err_txt})");
    if code == Some(ERR_OUT_OF_MEMORY) {
        format!("{base}: GPU memory exhausted; weights+KV exceed what the device can wire (recommendedMaxWorkingSetSize {ws_gib:.2} GiB); \
                 raise iogpu.wired_limit_mb or reduce context")
    } else { base }
}

fn status_name(s: MTLCommandBufferStatus) -> String {
    match s {
        MTLCommandBufferStatus::NotEnqueued => "NotEnqueued".into(),
        MTLCommandBufferStatus::Enqueued => "Enqueued".into(),
        MTLCommandBufferStatus::Committed => "Committed".into(),
        MTLCommandBufferStatus::Scheduled => "Scheduled".into(),
        MTLCommandBufferStatus::Completed => "Completed".into(),
        MTLCommandBufferStatus::Error => "Error".into(),
        o => format!("{}", o.0),
    }
}

/// Report a fatal GPU/config condition and abort. Explicit rather than a panic: with panic=unwind (debug builds) a panic on
/// a worker thread could be swallowed, and a wrong result must never be mistaken for a right one.
pub fn fatal(msg: &str) -> ! {
    eprintln!("[inkling] {msg}");
    std::process::abort()
}

/// `waitUntilCompleted` that aborts loudly when the command buffer did not complete cleanly. Every wait in the engine goes
/// through this, so a GPU failure can never be mistaken for a (wrong) result.
pub trait CmdBufWait {
    /// wait, then return the failure text if the buffer did not complete cleanly
    fn wait_check(&self) -> Result<(), String>;
    fn wait_ok(&self) { if let Err(msg) = self.wait_check() { fatal(&msg); } }
}

/// `wait_check` when `checked`, else `wait_ok` (which aborts on failure and so only ever returns `Ok`). The one switch the
/// aborting and the Result-returning forms of an operation share: the operation is written once and takes `checked`.
pub fn wait_mode(cb: &CmdBuf, checked: bool) -> Result<(), String> {
    if checked {
        let r = cb.wait_check();
        #[cfg(test)]
        if r.is_ok() && inject::fire() { return Err(inject::MSG.to_string()); }
        r
    } else { cb.wait_ok(); Ok(()) }
}

/// Test-only fault injection for the model-backed tests, which cannot make a real command buffer fail inside a pool call:
/// `fail_nth_checked_wait(n)` makes the n-th next `wait_mode(.., true)` that would have succeeded report a failure instead.
#[cfg(test)]
pub(crate) mod inject {
    use std::sync::atomic::{AtomicUsize, Ordering};
    pub const MSG: &str = "Metal command buffer failed (status=Error, error=injected by a test)";
    static NTH: AtomicUsize = AtomicUsize::new(0);
    pub fn fail_nth_checked_wait(n: usize) { NTH.store(n, Ordering::SeqCst); }
    pub fn pending() -> bool { NTH.load(Ordering::SeqCst) > 0 }
    pub(super) fn fire() -> bool {
        NTH.fetch_update(Ordering::SeqCst, Ordering::SeqCst, |k| if k > 0 { Some(k - 1) } else { None }).map_or(false, |prev| prev == 1)
    }
}
impl CmdBufWait for ProtocolObject<dyn MTLCommandBuffer> {
    fn wait_check(&self) -> Result<(), String> {
        self.waitUntilCompleted();
        match cmdbuf_failure(self) { Some(m) => Err(m), None => Ok(()) }
    }
}

/// Command buffers committed ahead of a step's final one (the `--kv-disk` tier commits one per staging round). The caller
/// waits only the final buffer; the queue is in order, so once it completes these have too, and `check` reads their status
/// without waiting (waiting would break the two-deep pipeline). Buffers still in flight stay for the next check.
#[derive(Default)]
pub struct CmdLog { v: RefCell<Vec<CmdBuf>> }
impl CmdLog {
    pub fn push(&self, cb: &CmdBuf) { self.v.borrow_mut().push(cb.clone()); }
    #[cfg(test)]
    pub(crate) fn is_empty(&self) -> bool { self.v.borrow().is_empty() }
    /// failure text of the first finished buffer that failed; finished buffers are dropped from the log
    pub fn check(&self) -> Option<String> {
        let mut first = None;
        self.v.borrow_mut().retain(|cb| {
            let st = cb.status();
            if st != MTLCommandBufferStatus::Completed && st != MTLCommandBufferStatus::Error { return true; }
            if first.is_none() { first = cmdbuf_failure(cb); }
            false
        });
        first
    }
    pub fn check_ok(&self) { if let Some(msg) = self.check() { fatal(&msg); } }
    /// `check` for a caller that has waited the last buffer of an in-order queue and will drop the log: no buffer may still be
    /// pending then, so one that is (never committed, or its queue order was broken) is reported as a failure, not kept for a
    /// next check that never comes. The log is empty afterwards. Do not use it in a pipeline that has later steps in flight;
    /// their buffers are legitimately pending, and `check` is the call for that.
    pub fn check_final(&self) -> Option<String> {
        let mut first = self.check();
        let pending: Vec<String> = self.v.borrow_mut().drain(..).map(|cb| status_name(cb.status())).collect();
        if first.is_none() && !pending.is_empty() {
            first = Some(format!(
                "{} command buffer(s) were still pending after the final wait (status {}); their result was never checked",
                pending.len(), pending.join(", ")));
        }
        first
    }
    pub fn check_final_ok(&self) { if let Some(msg) = self.check_final() { fatal(&msg); } }
}

/// Wait for a step's final buffer, then read the status of the intermediate buffers committed ahead of it (`mids`, which are
/// complete by queue order). A failure of the final buffer is reported in preference to one of the intermediates. `mids` is
/// drained of finished buffers either way, so a failure is reported once and never again on a later call.
pub fn wait_step_check(cb: &CmdBuf, mids: Option<&CmdLog>) -> Result<(), String> {
    let fin = cb.wait_check();
    let mid = mids.and_then(|m| m.check());
    prefer_final(fin, mid)
}

/// The failure to report for a step: the final buffer's if it failed, else the first intermediate's.
fn prefer_final(fin: Result<(), String>, mid: Option<String>) -> Result<(), String> {
    fin?;
    match mid { Some(m) => Err(m), None => Ok(()) }
}

pub struct Enc {
    pub e: Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>,
}

impl Enc {
    pub fn new(cb: &CmdBuf) -> Enc {
        Enc { e: cb.computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent).expect("encoder") }
    }
    #[inline] pub fn pso(&self, p: &Pso) { self.e.setComputePipelineState(p); }
    #[inline] pub fn buf(&self, b: &Buf, off: usize, idx: usize) { unsafe { self.e.setBuffer_offset_atIndex(Some(b), off, idx); } }
    #[inline] pub fn bytes<T>(&self, v: &T, idx: usize) {
        unsafe { self.e.setBytes_length_atIndex(NonNull::new(v as *const T as *mut c_void).unwrap(), std::mem::size_of::<T>(), idx); }
    }
    #[inline] pub fn bytes_slice<T>(&self, v: &[T], idx: usize) {
        unsafe { self.e.setBytes_length_atIndex(NonNull::new(v.as_ptr() as *mut c_void).unwrap(), std::mem::size_of_val(v), idx); }
    }
    #[inline] pub fn dispatch(&self, grid: (usize, usize, usize), tg: usize) {
        self.e.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize { width: grid.0, height: grid.1, depth: grid.2 }, MTLSize { width: tg, height: 1, depth: 1 });
    }
    /// grid size read on the GPU from 3 uint32 at `off` bytes into `b` (written by an earlier kernel of the same encoder)
    #[inline] pub fn dispatch_indirect(&self, b: &Buf, off: usize, tg: usize) {
        unsafe { self.e.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(b, off, MTLSize { width: tg, height: 1, depth: 1 }); }
    }
    #[inline] pub fn barrier(&self) { self.e.memoryBarrierWithScope(MTLBarrierScope::Buffers); }
    pub fn end(self) { self.e.endEncoding(); }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SRC: &str = r#"
        #include <metal_stdlib>
        using namespace metal;
        kernel void k_fill(device uint* o [[buffer(0)]], uint i [[thread_position_in_grid]]) { o[i % 32] = i + 1; }
    "#;

    /// One command buffer that dispatches `k_fill` through an indirect-arguments buffer. The engine's command buffers hold
    /// unretained references (`Gpu::cmd`), so when `free_early` drops that buffer before the GPU reads it, Metal fails the
    /// command buffer at once with status=Error / "Invalid Resource": the channel on which it also reports GPU memory
    /// failures, while `waitUntilCompleted` returns normally. Returns the buffer to keep alive past the wait otherwise.
    fn run(g: &Gpu, out: &Buf, free_early: bool) -> (CmdBuf, Option<Buf>) {
        let ind = g.buffer(16);
        unsafe { let p = ind.contents().as_ptr() as *mut u32; *p = 1; *p.add(1) = 1; *p.add(2) = 1; }
        let cb = g.cmd();
        let e = Enc::new(&cb);
        e.pso(&g.pso("k_fill"));
        e.buf(out, 0, 0);
        e.dispatch_indirect(&ind, 0, 32);
        e.end();
        let keep = if free_early { drop(ind); None } else { Some(ind) };
        cb.commit();
        (cb, keep)
    }

    /// The induced failure depends on Metal not reusing the freed indirect buffer before the GPU reads it, so under parallel
    /// tests it can silently succeed. The induction tests share this lock and retry until the failure took.
    static INDUCE: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// A completed command buffer whose status is Error (retries the induction; fails the test if it never takes).
    fn failed_cb(g: &Gpu, out: &Buf) -> CmdBuf {
        for _ in 0..200 {
            let (cb, _keep) = run(g, out, true);
            cb.waitUntilCompleted();   // the raw wait returns normally even though the work failed: the bug this guards
            if cb.status() == MTLCommandBufferStatus::Error { return cb; }
        }
        panic!("could not induce a command-buffer failure in 200 attempts");
    }

    #[test]
    fn clean_command_buffer_passes_the_check() {
        let _l = INDUCE.lock().unwrap_or_else(|e| e.into_inner());
        let g = Gpu::new(SRC, &["k_fill"]);
        let out = g.buffer(32 * 4);
        let (cb, _keep) = run(&g, &out, false);
        cb.wait_ok();
        assert!(cmdbuf_failure(&cb).is_none());
        assert_eq!(unsafe { *(out.contents().as_ptr() as *const u32) }, 1);
    }

    #[test]
    fn gpu_failure_is_reported_loudly() {
        let _l = INDUCE.lock().unwrap_or_else(|e| e.into_inner());
        let g = Gpu::new(SRC, &["k_fill"]);
        let out = g.buffer(32 * 4);
        let cb = failed_cb(&g, &out);
        let msg = cmdbuf_failure(&cb).expect("failure not detected");
        assert!(msg.contains("Metal command buffer failed"), "{msg}");
        assert!(msg.contains("status=Error"), "{msg}");
        assert!(msg.contains("Invalid Resource"), "{msg}");
        // not an out-of-memory error, so no GPU-memory advice
        assert!(!msg.contains("GPU memory"), "{msg}");
        eprintln!("{msg}");
    }

    #[test]
    fn wait_check_returns_the_failure() {
        let _l = INDUCE.lock().unwrap_or_else(|e| e.into_inner());
        let g = Gpu::new(SRC, &["k_fill"]);
        let out = g.buffer(32 * 4);
        let cb = failed_cb(&g, &out);
        let msg = cb.wait_check().expect_err("wait_check did not report the failure");
        assert!(msg.contains("Metal command buffer failed"), "{msg}");
    }

    /// S1: an intermediate command buffer that failed is reported after the final one has been waited, without waiting again.
    #[test]
    fn failed_intermediate_command_buffer_is_reported() {
        let _l = INDUCE.lock().unwrap_or_else(|e| e.into_inner());
        let g = Gpu::new(SRC, &["k_fill"]);
        let out = g.buffer(32 * 4);
        let mid = failed_cb(&g, &out);
        let log = CmdLog::default();
        log.push(&mid);
        let (fin, _keep) = run(&g, &out, false);
        fin.wait_ok();                       // the caller waits only the final buffer
        let msg = log.check().expect("the failed intermediate was not reported");
        assert!(msg.contains("Invalid Resource"), "{msg}");
        assert!(log.check().is_none(), "a reported buffer must leave the log");
        // a clean intermediate is not reported
        let (ok, _keep2) = run(&g, &out, false);
        log.push(&ok);
        ok.wait_ok();
        assert!(log.check().is_none());
    }

    #[test]
    fn out_of_memory_gets_gpu_memory_advice_other_codes_do_not() {
        let oom = failure_message("Error", "x (code 8)", Some(8), 17.0);
        assert!(oom.contains("GPU memory") && oom.contains("iogpu.wired_limit_mb"), "{oom}");
        let other = failure_message("Error", "x (code 9)", Some(9), 17.0);
        assert!(!other.contains("GPU memory") && other.contains("status=Error") && other.contains("code 9"), "{other}");
        let none = failure_message("Error", "none", None, 17.0);
        assert!(!none.contains("GPU memory"), "{none}");
    }

    #[test]
    fn working_set_policy_parses_and_rejects_garbage() {
        let p = WorkingSetPolicy::from_vars(Some("10"), None).unwrap();
        assert_eq!(p.override_bytes, Some(10 << 30));
        assert!(!p.strict);
        assert!(WorkingSetPolicy::from_vars(None, Some("1")).unwrap().strict);
        assert!(!WorkingSetPolicy::from_vars(None, Some("0")).unwrap().strict);
        assert_eq!(WorkingSetPolicy::from_vars(None, None).unwrap(), WorkingSetPolicy::default());
        for bad in ["abc", "", "-3", "0", "nan", "inf"] {
            let e = WorkingSetPolicy::from_vars(Some(bad), None).unwrap_err();
            assert!(e.contains("INK_WORKING_SET_GIB"), "{e}");
        }
    }

    #[test]
    fn working_set_report_only_over_budget() {
        assert!(working_set_report(10 << 30, 10 << 30, false).is_none());
        let m = working_set_report(11 << 30, 10 << 30, true).unwrap();
        assert!(m.contains("11.00 GiB") && m.contains("10.00 GiB") && m.contains("INK_WORKING_SET_GIB"), "{m}");
        assert!(working_set_report(11 << 30, 10 << 30, false).unwrap().contains("recommendedMaxWorkingSetSize"));
    }

    /// Every wait goes through `wait_ok`/`wait_check`, which check the command buffer's status; a raw `waitUntilCompleted`
    /// anywhere else would bring back silent wrong output.
    #[test]
    fn no_raw_wait_until_completed_outside_metal_rs() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut seen = 0;
        for ent in std::fs::read_dir(&dir).unwrap() {
            let path = ent.unwrap().path();
            if path.extension().and_then(|e| e.to_str()) != Some("rs") || path.file_name().unwrap() == "metal.rs" { continue; }
            seen += 1;
            let txt = std::fs::read_to_string(&path).unwrap();
            assert!(!txt.contains("waitUntilCompleted"), "{} calls waitUntilCompleted directly; use wait_ok()", path.display());
        }
        assert!(seen >= 10, "guard scanned only {seen} files");
    }
}

/// Fixtures that force a failed command buffer, for tests in this file and in other modules (`kv256k`).
#[cfg(test)]
pub(crate) mod induce {
    use super::*;

    pub const SRC: &str = r#"
        #include <metal_stdlib>
        using namespace metal;
        kernel void k_fill(device uint* o [[buffer(0)]], uint i [[thread_position_in_grid]]) { o[i % 32] = i + 1; }
    "#;

    /// `SRC` plus a kernel that spins for `n` iterations (`spin_cb`), to keep a committed buffer observably unfinished.
    pub const SPIN_SRC: &str = r#"
        #include <metal_stdlib>
        using namespace metal;
        kernel void k_fill(device uint* o [[buffer(0)]], uint i [[thread_position_in_grid]]) { o[i % 32] = i + 1; }
        kernel void k_spin(device uint* o [[buffer(0)]], constant uint& n [[buffer(1)]], uint i [[thread_position_in_grid]]) {
            uint x = i + 1;
            for (uint k = 0; k < n; k++) { x = x * 1664525u + 1013904223u + (x >> 7); }
            o[i % 32] = x;
        }
    "#;

    /// A committed, not waited buffer that keeps one threadgroup busy for roughly `iters` dependent steps (`Gpu` built from
    /// `SPIN_SRC` with kernels `k_fill` and `k_spin`). Commit it after the buffers that must finish first: the queue is in order.
    pub fn spin_cb(g: &Gpu, out: &Buf, iters: u32) -> CmdBuf {
        let cb = g.cmd();
        let e = Enc::new(&cb);
        e.pso(&g.pso("k_spin"));
        e.buf(out, 0, 0);
        e.bytes(&iters, 1);
        e.dispatch((1, 1, 1), 32);
        e.end();
        cb.commit();
        cb
    }

    /// The induced failure can silently not take under parallel tests, so these tests share a lock and `failed_cb` retries.
    pub static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// A committed `k_fill` buffer; with `free_early` its indirect-arguments buffer is freed before the GPU reads it, which
    /// makes Metal fail it with status=Error (see `tests::run`). Returns the buffer to keep alive otherwise.
    pub fn run(g: &Gpu, out: &Buf, free_early: bool) -> (CmdBuf, Option<Buf>) {
        let ind = g.buffer(16);
        unsafe { let p = ind.contents().as_ptr() as *mut u32; *p = 1; *p.add(1) = 1; *p.add(2) = 1; }
        let cb = g.cmd();
        let e = Enc::new(&cb);
        e.pso(&g.pso("k_fill"));
        e.buf(out, 0, 0);
        e.dispatch_indirect(&ind, 0, 32);
        e.end();
        let keep = if free_early { drop(ind); None } else { Some(ind) };
        cb.commit();
        (cb, keep)
    }

    /// A completed command buffer whose status is Error; panics if the failure never took in 200 attempts.
    pub fn failed_cb(g: &Gpu, out: &Buf) -> CmdBuf {
        for _ in 0..200 {
            let (cb, _keep) = run(g, out, true);
            cb.waitUntilCompleted();
            if cb.status() == MTLCommandBufferStatus::Error { return cb; }
        }
        panic!("could not induce a command-buffer failure in 200 attempts");
    }

    /// Run test `name` of this binary in a child process with `INK_ABORT_CHILD=name` and report how it ended: the signal that
    /// killed it (6 = SIGABRT) and its stderr. The child test body must do the aborting call only when it sees that variable.
    pub fn run_child(name: &str) -> (Option<i32>, String) {
        use std::os::unix::process::ExitStatusExt;
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", name, "--nocapture", "--test-threads=1"])
            .env("INK_ABORT_CHILD", name)
            .output()
            .expect("spawn the test binary");
        (out.status.signal(), String::from_utf8_lossy(&out.stderr).into_owned())
    }

    /// True in the child process of `run_child(name)`.
    pub fn in_child(name: &str) -> bool { std::env::var("INK_ABORT_CHILD").as_deref() == Ok(name) }
}

/// The Result-returning forms of the waits (bead go6n) and `CmdLog::check_final` (bead ssu7).
#[cfg(test)]
mod checked_tests {
    use super::*;
    use super::induce::*;

    fn gpu() -> (Gpu, Buf) {
        let g = Gpu::new(SRC, &["k_fill"]);
        let out = g.buffer(32 * 4);
        (g, out)
    }

    #[test]
    fn wait_mode_checked_returns_the_failure_and_passes_a_clean_buffer() {
        let _l = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (g, out) = gpu();
        let bad = failed_cb(&g, &out);
        let msg = wait_mode(&bad, true).expect_err("a failed buffer was reported as clean");
        assert!(msg.contains("Invalid Resource"), "{msg}");
        let (ok, _keep) = run(&g, &out, false);
        wait_mode(&ok, true).expect("a clean buffer was reported as failed");
        let (ok2, _keep2) = run(&g, &out, false);
        wait_mode(&ok2, false).expect("unchecked wait of a clean buffer");
    }

    /// The aborting form still aborts: `wait_mode(.., false)` is `wait_ok`. Run in a child, since the abort kills the process.
    #[test]
    fn wait_mode_unchecked_still_aborts_on_failure() {
        const NAME: &str = "metal::checked_tests::wait_mode_unchecked_still_aborts_on_failure";
        if in_child(NAME) {
            let (g, out) = gpu();
            let bad = failed_cb(&g, &out);
            let _ = wait_mode(&bad, false);
            return;      // not reached: the line above aborts
        }
        if std::env::var("INK_ABORT_CHILD").is_ok() { return; }   // some other test's child
        let (sig, err) = run_child(NAME);
        assert_eq!(sig, Some(6), "the unchecked wait did not abort; stderr: {err}");
        assert!(err.contains("[inkling] Metal command buffer failed"), "aborted for another reason: {err}");
    }

    /// Run `child` in a subprocess of this test binary and require that it aborts (SIGABRT) with `needle` on stderr. The
    /// release profile is panic=abort, so the abort paths cannot be caught in-process. In the child `child` must reach its
    /// aborting call; if it returns, the child exits cleanly and the parent fails the test (a swallowed failure is the bug).
    fn assert_aborts(name: &str, child: impl FnOnce(), needle: &str) {
        if in_child(name) { child(); return; }
        if std::env::var("INK_ABORT_CHILD").is_ok() { return; }   // some other test's child
        let (sig, err) = run_child(name);
        assert_eq!(sig, Some(6), "{name} did not abort (a failure was swallowed); stderr: {err}");
        assert!(err.contains(needle), "{name} aborted for another reason: {err}");
    }

    /// l6ql/jktv: `wait_ok` on a failed command buffer aborts with the failure text. Making `wait_ok` ignore the error fails this.
    #[test]
    fn wait_ok_aborts_on_a_failed_buffer() {
        assert_aborts("metal::checked_tests::wait_ok_aborts_on_a_failed_buffer", || {
            let (g, out) = gpu();
            failed_cb(&g, &out).wait_ok();
        }, "[inkling] Metal command buffer failed");
    }

    /// jktv: `CmdLog::check_ok` on a log holding a failed buffer aborts. Making `check_ok` ignore the failure fails this.
    #[test]
    fn check_ok_aborts_on_a_failed_buffer_in_the_log() {
        assert_aborts("metal::checked_tests::check_ok_aborts_on_a_failed_buffer_in_the_log", || {
            let (g, out) = gpu();
            let log = CmdLog::default();
            log.push(&failed_cb(&g, &out));
            log.check_ok();
        }, "[inkling] Metal command buffer failed");
    }

    /// jktv: the clean counterpart, so the two abort tests above cannot pass on an abort that always happens.
    #[test]
    fn check_ok_and_wait_ok_do_not_abort_on_clean_buffers() {
        let _l = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (g, out) = gpu();
        let log = CmdLog::default();
        let (a, _k1) = run(&g, &out, false);
        log.push(&a);
        let (b, _k2) = run(&g, &out, false);
        b.wait_ok();
        log.check_ok();
        assert!(log.is_empty(), "a finished clean buffer must leave the log");
    }

    /// jktv: under `INK_STRICT_WORKING_SET=1` (here the policy field, set to what the variable parses to) a working set over
    /// budget is fatal, with the strict-mode text. Removing the `fatal` in `check_working_set` fails this.
    #[test]
    fn strict_working_set_over_budget_aborts() {
        assert_aborts("metal::checked_tests::strict_working_set_over_budget_aborts", || {
            let (mut g, _out) = gpu();
            g.ws = WorkingSetPolicy::from_vars(Some("0.001"), Some("1")).unwrap();
            let _big = g.buffer(8 << 20);          // 8 MiB against a 1 MiB budget
            g.check_working_set();
        }, "refusing to continue (INK_STRICT_WORKING_SET=1)");
    }

    /// jktv: the same over-budget state without strict only warns (no abort), and under budget is silent.
    #[test]
    fn non_strict_working_set_over_budget_does_not_abort() {
        let _l = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (mut g, _out) = gpu();
        g.ws = WorkingSetPolicy::from_vars(Some("0.001"), None).unwrap();
        let _big = g.buffer(8 << 20);
        g.check_working_set();
        assert!(g.ws_warned.get(), "an over-budget non-strict check must warn");
        let (mut g2, _o2) = gpu();
        g2.ws = WorkingSetPolicy::from_vars(Some("1000"), Some("1")).unwrap();
        g2.check_working_set();                      // strict but far under budget: no abort
        assert!(!g2.ws_warned.get());
    }

    #[test]
    fn wait_step_check_reports_final_then_intermediate_and_drains_the_log() {
        let _l = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (g, out) = gpu();
        // clean step, clean intermediate
        let log = CmdLog::default();
        let (mid_ok, _k1) = run(&g, &out, false);
        log.push(&mid_ok);
        let (fin_ok, _k2) = run(&g, &out, false);
        wait_step_check(&fin_ok, Some(&log)).expect("clean step reported as failed");
        // failed intermediate, clean final: the intermediate is reported, once
        let mid_bad = failed_cb(&g, &out);
        log.push(&mid_bad);
        let (fin2, _k3) = run(&g, &out, false);
        let msg = wait_step_check(&fin2, Some(&log)).expect_err("failed intermediate not reported");
        assert!(msg.contains("Invalid Resource"), "{msg}");
        let (fin3, _k4) = run(&g, &out, false);
        wait_step_check(&fin3, Some(&log)).expect("a reported intermediate was reported again");
        // failed final: reported, and the failed intermediate is drained too (not left to be reported against the next step)
        let mid_bad2 = failed_cb(&g, &out);
        log.push(&mid_bad2);
        let fin_bad = failed_cb(&g, &out);
        assert!(wait_step_check(&fin_bad, Some(&log)).is_err());
        assert!(log.check().is_none(), "the log kept a finished buffer after a failed step");
        // no log (no --kv-disk tier)
        let (fin4, _k5) = run(&g, &out, false);
        wait_step_check(&fin4, None).expect("clean step without a log");
        assert!(wait_step_check(&failed_cb(&g, &out), None).is_err());
    }

    /// ssu7: only the last buffer is waited and a middle one failed; `check_final` reports it, and drops the log.
    #[test]
    fn check_final_reports_a_failed_middle_buffer_when_only_the_last_was_waited() {
        let _l = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (g, out) = gpu();
        let log = CmdLog::default();
        let (first, _k1) = run(&g, &out, false);
        log.push(&first);
        let mid = failed_cb(&g, &out);
        log.push(&mid);
        let (last, _k2) = run(&g, &out, false);
        log.push(&last);
        let never = g.cmd();                  // a buffer that is still pending after the final wait
        log.push(&never);
        last.wait_ok();                       // the caller waits only the final buffer
        let msg = log.check_final().expect("the failed middle buffer was not reported");
        assert!(msg.contains("Invalid Resource"), "{msg}");
        // `check` would report the same failure but keep the pending buffer; `check_final` drops the whole log
        assert!(log.v.borrow().is_empty(), "check_final left {} buffer(s) in the log", log.v.borrow().len());
        assert!(log.check_final().is_none(), "check_final must leave the log empty");
    }

    #[test]
    fn the_final_failure_is_preferred_over_an_intermediate_one() {
        let fin = Err::<(), String>("final failed".into());
        assert_eq!(prefer_final(fin.clone(), Some("mid failed".into())), fin);
        assert_eq!(prefer_final(Ok(()), Some("mid failed".into())), Err("mid failed".into()));
        assert_eq!(prefer_final(fin.clone(), None), fin);
        assert_eq!(prefer_final(Ok(()), None), Ok(()));
    }

    /// `Engine::wait_step` is `wait_step_check`, which reads the intermediates with `check`, not `check_final`: a later step's
    /// buffer committed ahead of time (the two-deep pipeline) is legitimately pending and must stay in the log, not be an error.
    #[test]
    fn wait_step_keeps_check_and_leaves_a_legitimately_pending_mid_in_the_log() {
        let _l = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (g, out) = gpu();
        let log = CmdLog::default();
        let (done_mid, _k1) = run(&g, &out, false);
        log.push(&done_mid);
        let later = g.cmd();                  // the next step's buffer, not yet finished
        log.push(&later);
        let (fin, _k2) = run(&g, &out, false);
        wait_step_check(&fin, Some(&log)).expect("a pending later buffer was treated as a failure");
        assert_eq!(log.v.borrow().len(), 1, "the pending buffer must stay for the next check, the finished one must go");
        // and the source: wait_step_check must not call check_final
        let src = include_str!("metal.rs");
        let at = src.find("pub fn wait_step_check(").unwrap();
        let body = &src[at..at + src[at..].find("\n}\n").unwrap()];
        assert!(body.contains("m.check()") && !body.contains("check_final"), "{body}");
    }

    #[test]
    fn check_final_reports_a_buffer_that_never_finished() {
        let _l = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (g, out) = gpu();
        let log = CmdLog::default();
        let never = g.cmd();                  // created, never committed: still NotEnqueued after any wait
        log.push(&never);
        let (last, _k) = run(&g, &out, false);
        last.wait_ok();
        // `check` keeps it for later, which is the silent gap
        assert!(log.check().is_none());
        let msg = log.check_final().expect("a pending buffer went unreported");
        assert!(msg.contains("still pending") && msg.contains("NotEnqueued"), "{msg}");
        assert!(log.check_final().is_none());
    }

    #[test]
    fn check_final_passes_a_clean_or_empty_log() {
        let _l = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (g, out) = gpu();
        let log = CmdLog::default();
        assert!(log.check_final().is_none());
        let (a, _k1) = run(&g, &out, false);
        log.push(&a);
        let (b, _k2) = run(&g, &out, false);
        b.wait_ok();
        assert!(log.check_final().is_none());
    }

    #[test]
    fn check_final_ok_aborts_on_a_pending_buffer() {
        const NAME: &str = "metal::checked_tests::check_final_ok_aborts_on_a_pending_buffer";
        if in_child(NAME) {
            let (g, _out) = gpu();
            let log = CmdLog::default();
            log.push(&g.cmd());
            log.check_final_ok();
            return;
        }
        if std::env::var("INK_ABORT_CHILD").is_ok() { return; }
        let (sig, err) = run_child(NAME);
        assert_eq!(sig, Some(6), "check_final_ok did not abort; stderr: {err}");
        assert!(err.contains("still pending"), "aborted for another reason: {err}");
    }
}
