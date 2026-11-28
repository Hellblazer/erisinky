//! Thin, zero-overhead-ish wrapper around objc2-metal for compute work.

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::*;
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
        let g = Gpu { dev, queue, lib, psos: Default::default() };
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

    /// The working-set budget the load check compares against: the device's recommendedMaxWorkingSetSize, or
    /// `INK_WORKING_SET_GIB` (a test hook that simulates a smaller device).
    pub fn working_set_bytes(&self) -> usize {
        match std::env::var("INK_WORKING_SET_GIB") {
            Ok(v) => {
                let gib: f64 = v.parse().unwrap_or_else(|_| panic!("INK_WORKING_SET_GIB={v}: not a number"));
                (gib * GIB) as usize
            }
            Err(_) => self.dev.recommendedMaxWorkingSetSize() as usize,
        }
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
    Some(format!(
        "Metal command buffer failed (status={}, error={}): likely GPU memory pressure; weights+KV exceed the device working set \
         (recommendedMaxWorkingSetSize {:.2} GiB); raise iogpu.wired_limit_mb or reduce context",
        status_name(status), err_txt, ws))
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

/// `waitUntilCompleted` that aborts loudly when the command buffer did not complete cleanly. Every wait in the engine goes
/// through this, so a GPU failure can never be mistaken for a (wrong) result.
pub trait CmdBufWait {
    fn wait_ok(&self);
}
impl CmdBufWait for ProtocolObject<dyn MTLCommandBuffer> {
    fn wait_ok(&self) {
        self.waitUntilCompleted();
        if let Some(msg) = cmdbuf_failure(self) { panic!("[inkling] {msg}"); }
    }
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

    #[test]
    fn clean_command_buffer_passes_the_check() {
        let g = Gpu::new(SRC, &["k_fill"]);
        let out = g.buffer(32 * 4);
        let (cb, _keep) = run(&g, &out, false);
        cb.wait_ok();
        assert!(cmdbuf_failure(&cb).is_none());
        assert_eq!(unsafe { *(out.contents().as_ptr() as *const u32) }, 1);
    }

    #[test]
    fn gpu_failure_is_reported_loudly() {
        let g = Gpu::new(SRC, &["k_fill"]);
        let out = g.buffer(32 * 4);
        let (cb, _keep) = run(&g, &out, true);
        cb.waitUntilCompleted();   // the raw wait returns normally even though the work failed: the bug this guards
        assert_eq!(cb.status(), MTLCommandBufferStatus::Error);
        let msg = cmdbuf_failure(&cb).expect("failure not detected");
        assert!(msg.contains("Metal command buffer failed"), "{msg}");
        assert!(msg.contains("status=Error"), "{msg}");
        assert!(msg.contains("Invalid Resource"), "{msg}");
        assert!(msg.contains("GPU memory"), "{msg}");
        assert!(msg.contains("recommendedMaxWorkingSetSize"), "{msg}");
        eprintln!("{msg}");
    }

    #[test]
    fn wait_ok_panics_on_gpu_failure() {
        let g = Gpu::new(SRC, &["k_fill"]);
        let out = g.buffer(32 * 4);
        let (cb, _keep) = run(&g, &out, true);
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| cb.wait_ok()));
        let msg = *r.expect_err("wait_ok did not panic").downcast::<String>().unwrap();
        assert!(msg.contains("[inkling] Metal command buffer failed"), "{msg}");
    }
}
