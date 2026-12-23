//! Multi-vendor zero-overhead GPU backend abstraction (`GpuBackend`).
//!
//! Designed as a drop-in runtime abstraction shared across NVIDIA CUDA (`cuda_ffi`)
//! and AMD ROCm HIP (`rocm_ffi`) so higher-level inference modules (`engine.rs`,
//! `server.rs`, `tools.rs`, `weights.rs`, `sampling.rs`) remain 95%+ vendor-agnostic.
//!
//! Zero external crates — pure Rust `std` + POSIX `dlopen`/`dlclose` probing.

use std::ffi::{c_char, c_int, c_void, CString};
use std::fmt;

/// Opaque 64-bit device virtual address (`CUdeviceptr` on CUDA, `void* as u64` on HIP).
#[allow(dead_code)]
pub type DevicePtr = u64;

/// Opaque GPU execution stream handle (`CUstream` / `hipStream_t`).
#[allow(dead_code)]
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StreamHandle(pub *mut c_void);

#[allow(dead_code)]
impl StreamHandle {
    #[inline]
    pub const fn null() -> Self {
        Self(std::ptr::null_mut())
    }

    #[inline]
    pub fn is_null(self) -> bool {
        self.0.is_null()
    }
}

unsafe impl Send for StreamHandle {}
unsafe impl Sync for StreamHandle {}

/// Opaque GPU event handle (`CUevent` / `hipEvent_t`).
#[allow(dead_code)]
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct EventHandle(pub *mut c_void);

#[allow(dead_code)]
impl EventHandle {
    #[inline]
    pub const fn null() -> Self {
        Self(std::ptr::null_mut())
    }
}

unsafe impl Send for EventHandle {}
unsafe impl Sync for EventHandle {}

/// Opaque loaded kernel module handle (`CUmodule` / `hipModule_t`).
#[allow(dead_code)]
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ModuleHandle(pub *mut c_void);

#[allow(dead_code)]
impl ModuleHandle {
    #[inline]
    pub const fn null() -> Self {
        Self(std::ptr::null_mut())
    }
}

unsafe impl Send for ModuleHandle {}
unsafe impl Sync for ModuleHandle {}

/// Opaque kernel function handle (`CUfunction` / `hipFunction_t`).
#[allow(dead_code)]
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FunctionHandle(pub *mut c_void);

#[allow(dead_code)]
impl FunctionHandle {
    #[inline]
    pub const fn null() -> Self {
        Self(std::ptr::null_mut())
    }
}

unsafe impl Send for FunctionHandle {}
unsafe impl Sync for FunctionHandle {}

/// Opaque instantiated executable GPU graph handle (`CUgraphExec` / `hipGraphExec_t`).
#[allow(dead_code)]
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GraphExecHandle(pub *mut c_void);

#[allow(dead_code)]
impl GraphExecHandle {
    #[inline]
    pub const fn null() -> Self {
        Self(std::ptr::null_mut())
    }

    #[inline]
    pub fn is_null(self) -> bool {
        self.0.is_null()
    }
}

unsafe impl Send for GraphExecHandle {}
unsafe impl Sync for GraphExecHandle {}

/// Kernel grid/block/shared-memory launch dimensions.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LaunchConfig {
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub shared_mem_bytes: u32,
}

#[allow(dead_code)]
impl LaunchConfig {
    #[inline]
    pub const fn new_1d(grid_x: u32, block_x: u32, shared_mem_bytes: u32) -> Self {
        Self {
            grid: [grid_x, 1, 1],
            block: [block_x, 1, 1],
            shared_mem_bytes,
        }
    }
}

/// Optional L2 cache persistence window configuration (NVIDIA `CUaccessPolicyWindow`).
///
/// Backends without hardware L2 persistence windows (such as AMD ROCm) treat this as a no-op.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct L2PersistenceConfig {
    pub base_ptr: DevicePtr,
    pub num_bytes: usize,
    pub hit_ratio: f32,
}

/// User-selectable GPU backend preference.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BackendKind {
    /// Probe CUDA first, then fall back to ROCm.
    Auto,
    /// Require NVIDIA CUDA Driver API (`libcuda.so.1`).
    Cuda,
    /// Require AMD ROCm HIP runtime (`libamdhip64.so`).
    Rocm,
}

#[allow(dead_code)]
impl BackendKind {
    /// Parse CLI / environment backend selector (`auto`, `cuda`, `rocm`).
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "cuda" | "nvidia" => Ok(Self::Cuda),
            "rocm" | "hip" | "amd" => Ok(Self::Rocm),
            other => Err(format!(
                "unknown GPU backend '{other}': expected one of 'auto', 'cuda', or 'rocm'"
            )),
        }
    }
}

impl fmt::Display for BackendKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Auto => f.write_str("auto"),
            Self::Cuda => f.write_str("cuda"),
            Self::Rocm => f.write_str("rocm"),
        }
    }
}

/// Physical GPU vendor reported by [`DeviceInfo`].
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GpuVendor {
    Nvidia,
    Amd,
}

impl fmt::Display for GpuVendor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Nvidia => f.write_str("NVIDIA"),
            Self::Amd => f.write_str("AMD"),
        }
    }
}

/// Static hardware capabilities of the active GPU device.
#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceInfo {
    pub vendor: GpuVendor,
    pub device_name: String,
    pub arch_name: String,
    pub vram_bytes: u64,
    pub l2_bytes: u64,
    pub wave_size: u32,
    pub supports_native_fp4: bool,
}

#[allow(dead_code)]
impl DeviceInfo {
    /// Total device memory expressed in GiB.
    #[inline]
    pub fn vram_gib(&self) -> f64 {
        self.vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
    }
}

/// Zero-overhead multi-vendor GPU backend trait.
///
/// Designed to support both static monomorphization (`B: GpuBackend`) on the hot decode
/// loop and dynamic dispatch (`&dyn GpuBackend`) for host-side setup and testing.
#[allow(dead_code)]
pub trait GpuBackend: Send + Sync {
    /// Concrete active backend (`BackendKind::Cuda` or `BackendKind::Rocm`).
    fn kind(&self) -> BackendKind;

    /// Hardware properties of the bound GPU device.
    fn device_info(&self) -> &DeviceInfo;

    // -----------------------------------------------------------------------
    // Memory
    // -----------------------------------------------------------------------

    fn malloc(&self, bytes: usize) -> Result<DevicePtr, String>;
    fn free(&self, ptr: DevicePtr) -> Result<(), String>;
    fn memset_async(
        &self,
        dst: DevicePtr,
        value: u8,
        bytes: usize,
        stream: StreamHandle,
    ) -> Result<(), String>;

    /// Asynchronously copy `bytes` from host pointer `src` to device pointer `dst`.
    ///
    /// # Safety
    /// `src` must be valid for reads of `bytes` bytes until `stream` completes.
    unsafe fn memcpy_htod_async(
        &self,
        dst: DevicePtr,
        src: *const u8,
        bytes: usize,
        stream: StreamHandle,
    ) -> Result<(), String>;

    /// Asynchronously copy `bytes` from device pointer `src` to host pointer `dst`.
    ///
    /// # Safety
    /// `dst` must be valid for writes of `bytes` bytes until `stream` completes.
    unsafe fn memcpy_dtoh_async(
        &self,
        dst: *mut u8,
        src: DevicePtr,
        bytes: usize,
        stream: StreamHandle,
    ) -> Result<(), String>;

    fn memcpy_dtod_async(
        &self,
        dst: DevicePtr,
        src: DevicePtr,
        bytes: usize,
        stream: StreamHandle,
    ) -> Result<(), String>;

    #[allow(clippy::too_many_arguments)]
    fn memcpy_2d_dtod_async(
        &self,
        dst: DevicePtr,
        dst_pitch: usize,
        src: DevicePtr,
        src_pitch: usize,
        width_bytes: usize,
        height: usize,
        stream: StreamHandle,
    ) -> Result<(), String>;

    fn host_alloc_pinned(&self, bytes: usize) -> Result<*mut u8, String>;

    /// Free page-locked host memory previously returned by [`Self::host_alloc_pinned`].
    ///
    /// # Safety
    /// `ptr` must have been allocated by `host_alloc_pinned` on this backend and not yet freed.
    unsafe fn host_free_pinned(&self, ptr: *mut u8) -> Result<(), String>;

    // -----------------------------------------------------------------------
    // Streams & Events
    // -----------------------------------------------------------------------

    fn create_stream(&self) -> Result<StreamHandle, String>;
    fn destroy_stream(&self, stream: StreamHandle) -> Result<(), String>;
    fn stream_sync(&self, stream: StreamHandle) -> Result<(), String>;

    fn create_event(&self) -> Result<EventHandle, String>;
    fn destroy_event(&self, event: EventHandle) -> Result<(), String>;
    fn record_event(&self, event: EventHandle, stream: StreamHandle) -> Result<(), String>;
    fn event_elapsed_ms(&self, start: EventHandle, stop: EventHandle) -> Result<f32, String>;

    // -----------------------------------------------------------------------
    // Graphs
    // -----------------------------------------------------------------------

    fn begin_capture(&self, stream: StreamHandle) -> Result<(), String>;
    fn end_capture_instantiate(&self, stream: StreamHandle) -> Result<GraphExecHandle, String>;
    fn graph_launch(&self, graph_exec: GraphExecHandle, stream: StreamHandle)
        -> Result<(), String>;
    fn graph_destroy(&self, graph_exec: GraphExecHandle) -> Result<(), String>;

    // -----------------------------------------------------------------------
    // Modules & Kernel Launch
    // -----------------------------------------------------------------------

    fn module_load_data(&self, image: &[u8]) -> Result<ModuleHandle, String>;
    fn module_unload(&self, module: ModuleHandle) -> Result<(), String>;
    fn module_get_function(
        &self,
        module: ModuleHandle,
        name: &str,
    ) -> Result<FunctionHandle, String>;

    /// Launch a compiled kernel on `stream`.
    ///
    /// # Safety
    /// `kernel_params` must contain pointers matching the exact ABI expected by `func`.
    unsafe fn launch_kernel(
        &self,
        func: FunctionHandle,
        cfg: LaunchConfig,
        stream: StreamHandle,
        kernel_params: &mut [*mut c_void],
    ) -> Result<(), String>;

    // -----------------------------------------------------------------------
    // Optional L2 Cache Persistence
    // -----------------------------------------------------------------------

    /// Configure hardware L2 cache persistence for hot weights/KV pages.
    ///
    /// Default implementation is a no-op (used by ROCm, which does not expose
    /// CUDA's `CUaccessPolicyWindow` stream attribute).
    fn configure_l2_persistence(
        &self,
        _stream: StreamHandle,
        _cfg: L2PersistenceConfig,
    ) -> Result<(), String> {
        Ok(())
    }
}

/// RAII wrapper around an instantiated executable GPU graph (`GraphExecHandle`).
///
/// Automatically invokes [`GpuBackend::graph_destroy`] when dropped.
#[allow(dead_code)]
pub struct CapturedGraph<'a, B: GpuBackend + ?Sized> {
    backend: &'a B,
    exec: GraphExecHandle,
}

#[allow(dead_code)]
impl<'a, B: GpuBackend + ?Sized> CapturedGraph<'a, B> {
    /// End capture on `stream`, instantiate the graph, and wrap it in an RAII guard.
    pub fn end_capture(backend: &'a B, stream: StreamHandle) -> Result<Self, String> {
        let exec = backend.end_capture_instantiate(stream)?;
        Ok(Self { backend, exec })
    }

    /// Replay the captured graph on `stream`.
    #[inline]
    pub fn launch(&self, stream: StreamHandle) -> Result<(), String> {
        self.backend.graph_launch(self.exec, stream)
    }

    /// Raw underlying executable graph handle.
    #[inline]
    pub fn handle(&self) -> GraphExecHandle {
        self.exec
    }
}

impl<B: GpuBackend + ?Sized> Drop for CapturedGraph<'_, B> {
    fn drop(&mut self) {
        if !self.exec.is_null() {
            let _ = self.backend.graph_destroy(self.exec);
            self.exec = GraphExecHandle::null();
        }
    }
}

// ===========================================================================
// Runtime Backend Probing (CUDA first on Auto, fallback to ROCm)
// ===========================================================================

#[cfg(unix)]
mod dl_probe {
    use super::*;

    const RTLD_LAZY: c_int = 0x1;

    extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> c_int;
    }

    pub fn can_dlopen_any(candidates: &[String]) -> bool {
        for candidate in candidates {
            if let Ok(c_name) = CString::new(candidate.as_str()) {
                let handle = unsafe { dlopen(c_name.as_ptr(), RTLD_LAZY) };
                if !handle.is_null() {
                    unsafe {
                        let _ = dlclose(handle);
                    }
                    return true;
                }
            }
        }
        false
    }
}

#[cfg(not(unix))]
mod dl_probe {
    pub fn can_dlopen_any(_candidates: &[String]) -> bool {
        false
    }
}

/// Candidate shared library names for NVIDIA CUDA Driver API.
#[allow(dead_code)]
pub fn cuda_library_candidates() -> Vec<String> {
    vec![
        "libcuda.so.1".to_string(),
        "libcuda.so".to_string(),
        "/usr/lib/x86_64-linux-gnu/libcuda.so.1".to_string(),
    ]
}

/// Candidate shared library names for AMD ROCm HIP runtime.
#[allow(dead_code)]
pub fn rocm_library_candidates() -> Vec<String> {
    let mut out = vec!["libamdhip64.so".to_string(), "libamdhip64.so.6".to_string()];
    if let Ok(rocm_path) = std::env::var("ROCM_PATH") {
        let trimmed = rocm_path.trim().trim_end_matches('/');
        if !trimmed.is_empty() {
            out.push(format!("{trimmed}/lib/libamdhip64.so"));
            out.push(format!("{trimmed}/lib/libamdhip64.so.6"));
        }
    }
    out.push("/opt/rocm/lib/libamdhip64.so".to_string());
    out.push("/opt/rocm/lib/libamdhip64.so.6".to_string());
    out
}

/// Returns `true` if the NVIDIA CUDA driver shared library can be dynamically loaded.
#[allow(dead_code)]
pub fn is_cuda_runtime_available() -> bool {
    dl_probe::can_dlopen_any(&cuda_library_candidates())
}

/// Returns `true` if the AMD ROCm HIP shared library can be dynamically loaded.
#[allow(dead_code)]
pub fn is_rocm_runtime_available() -> bool {
    dl_probe::can_dlopen_any(&rocm_library_candidates())
}

/// Pure selection logic for [`probe_available_backend`], factored for deterministic unit tests.
#[allow(dead_code)]
pub fn probe_backend_with<FCuda, FRocm>(
    preferred: BackendKind,
    has_cuda: FCuda,
    has_rocm: FRocm,
) -> Result<BackendKind, String>
where
    FCuda: FnOnce() -> bool,
    FRocm: FnOnce() -> bool,
{
    match preferred {
        BackendKind::Auto => {
            if has_cuda() {
                Ok(BackendKind::Cuda)
            } else if has_rocm() {
                Ok(BackendKind::Rocm)
            } else {
                Err(
                    "no supported GPU runtime found: neither NVIDIA CUDA (libcuda.so.1) \
                     nor AMD ROCm HIP (libamdhip64.so) could be loaded"
                        .to_string(),
                )
            }
        }
        BackendKind::Cuda => {
            if has_cuda() {
                Ok(BackendKind::Cuda)
            } else {
                Err(
                    "CUDA backend explicitly requested, but libcuda.so.1 could not be loaded"
                        .to_string(),
                )
            }
        }
        BackendKind::Rocm => {
            if has_rocm() {
                Ok(BackendKind::Rocm)
            } else {
                Err(
                    "ROCm backend explicitly requested, but libamdhip64.so could not be loaded \
                     (ensure ROCm is installed or set ROCM_PATH)"
                        .to_string(),
                )
            }
        }
    }
}

/// Probe the host for an available GPU backend according to `preferred`.
///
/// When `preferred == BackendKind::Auto`, CUDA is probed first and ROCm is used as fallback.
/// Always returns either `Ok(BackendKind::Cuda)` or `Ok(BackendKind::Rocm)`.
#[allow(dead_code)]
pub fn probe_available_backend(preferred: BackendKind) -> Result<BackendKind, String> {
    probe_backend_with(
        preferred,
        is_cuda_runtime_available,
        is_rocm_runtime_available,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct MockBackend {
        info: DeviceInfo,
        graph_launches: AtomicUsize,
        graph_destroys: AtomicUsize,
    }

    impl MockBackend {
        fn new_rocm_r9700() -> Self {
            Self {
                info: DeviceInfo {
                    vendor: GpuVendor::Amd,
                    device_name: "AMD Radeon AI PRO R9700".to_string(),
                    arch_name: "gfx1201".to_string(),
                    vram_bytes: 32 * 1024 * 1024 * 1024,
                    l2_bytes: 8 * 1024 * 1024,
                    wave_size: 32,
                    supports_native_fp4: false,
                },
                graph_launches: AtomicUsize::new(0),
                graph_destroys: AtomicUsize::new(0),
            }
        }
    }

    impl GpuBackend for MockBackend {
        fn kind(&self) -> BackendKind {
            BackendKind::Rocm
        }
        fn device_info(&self) -> &DeviceInfo {
            &self.info
        }
        fn malloc(&self, _bytes: usize) -> Result<DevicePtr, String> {
            Ok(0x1000)
        }
        fn free(&self, _ptr: DevicePtr) -> Result<(), String> {
            Ok(())
        }
        fn memset_async(
            &self,
            _dst: DevicePtr,
            _value: u8,
            _bytes: usize,
            _stream: StreamHandle,
        ) -> Result<(), String> {
            Ok(())
        }
        unsafe fn memcpy_htod_async(
            &self,
            _dst: DevicePtr,
            _src: *const u8,
            _bytes: usize,
            _stream: StreamHandle,
        ) -> Result<(), String> {
            Ok(())
        }
        unsafe fn memcpy_dtoh_async(
            &self,
            _dst: *mut u8,
            _src: DevicePtr,
            _bytes: usize,
            _stream: StreamHandle,
        ) -> Result<(), String> {
            Ok(())
        }
        fn memcpy_dtod_async(
            &self,
            _dst: DevicePtr,
            _src: DevicePtr,
            _bytes: usize,
            _stream: StreamHandle,
        ) -> Result<(), String> {
            Ok(())
        }
        fn memcpy_2d_dtod_async(
            &self,
            _dst: DevicePtr,
            _dst_pitch: usize,
            _src: DevicePtr,
            _src_pitch: usize,
            _width_bytes: usize,
            _height: usize,
            _stream: StreamHandle,
        ) -> Result<(), String> {
            Ok(())
        }
        fn host_alloc_pinned(&self, _bytes: usize) -> Result<*mut u8, String> {
            Ok(std::ptr::null_mut())
        }
        unsafe fn host_free_pinned(&self, _ptr: *mut u8) -> Result<(), String> {
            Ok(())
        }
        fn create_stream(&self) -> Result<StreamHandle, String> {
            Ok(StreamHandle(0x1 as *mut c_void))
        }
        fn destroy_stream(&self, _stream: StreamHandle) -> Result<(), String> {
            Ok(())
        }
        fn stream_sync(&self, _stream: StreamHandle) -> Result<(), String> {
            Ok(())
        }
        fn create_event(&self) -> Result<EventHandle, String> {
            Ok(EventHandle(0x2 as *mut c_void))
        }
        fn destroy_event(&self, _event: EventHandle) -> Result<(), String> {
            Ok(())
        }
        fn record_event(&self, _event: EventHandle, _stream: StreamHandle) -> Result<(), String> {
            Ok(())
        }
        fn event_elapsed_ms(&self, _start: EventHandle, _stop: EventHandle) -> Result<f32, String> {
            Ok(0.42)
        }
        fn begin_capture(&self, _stream: StreamHandle) -> Result<(), String> {
            Ok(())
        }
        fn end_capture_instantiate(
            &self,
            _stream: StreamHandle,
        ) -> Result<GraphExecHandle, String> {
            Ok(GraphExecHandle(0x3 as *mut c_void))
        }
        fn graph_launch(
            &self,
            _graph_exec: GraphExecHandle,
            _stream: StreamHandle,
        ) -> Result<(), String> {
            self.graph_launches.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }
        fn graph_destroy(&self, _graph_exec: GraphExecHandle) -> Result<(), String> {
            self.graph_destroys.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }
        fn module_load_data(&self, _image: &[u8]) -> Result<ModuleHandle, String> {
            Ok(ModuleHandle(0x4 as *mut c_void))
        }
        fn module_unload(&self, _module: ModuleHandle) -> Result<(), String> {
            Ok(())
        }
        fn module_get_function(
            &self,
            _module: ModuleHandle,
            _name: &str,
        ) -> Result<FunctionHandle, String> {
            Ok(FunctionHandle(0x5 as *mut c_void))
        }
        unsafe fn launch_kernel(
            &self,
            _func: FunctionHandle,
            _cfg: LaunchConfig,
            _stream: StreamHandle,
            _kernel_params: &mut [*mut c_void],
        ) -> Result<(), String> {
            Ok(())
        }
    }

    #[test]
    fn test_backend_kind_parse() {
        assert_eq!(BackendKind::parse("auto").unwrap(), BackendKind::Auto);
        assert_eq!(BackendKind::parse(" AUTO ").unwrap(), BackendKind::Auto);
        assert_eq!(BackendKind::parse("cuda").unwrap(), BackendKind::Cuda);
        assert_eq!(BackendKind::parse("NVIDIA").unwrap(), BackendKind::Cuda);
        assert_eq!(BackendKind::parse("rocm").unwrap(), BackendKind::Rocm);
        assert_eq!(BackendKind::parse("hip").unwrap(), BackendKind::Rocm);
        assert_eq!(BackendKind::parse("AMD").unwrap(), BackendKind::Rocm);

        let err = BackendKind::parse("vulkan").unwrap_err();
        assert!(err.contains("vulkan"));
        assert!(err.contains("auto"));
    }

    #[test]
    fn test_probe_backend_auto_prefers_cuda_and_falls_back_to_rocm() {
        assert_eq!(
            probe_backend_with(BackendKind::Auto, || true, || true).unwrap(),
            BackendKind::Cuda
        );
        assert_eq!(
            probe_backend_with(BackendKind::Auto, || false, || true).unwrap(),
            BackendKind::Rocm
        );
        assert!(probe_backend_with(BackendKind::Auto, || false, || false).is_err());

        assert_eq!(
            probe_backend_with(BackendKind::Rocm, || true, || true).unwrap(),
            BackendKind::Rocm
        );
        assert!(probe_backend_with(BackendKind::Cuda, || false, || true).is_err());
        assert!(probe_backend_with(BackendKind::Rocm, || true, || false).is_err());
    }

    #[test]
    fn test_captured_graph_raii_and_l2_persistence_noop() {
        let backend = MockBackend::new_rocm_r9700();
        let stream = backend.create_stream().unwrap();

        backend
            .configure_l2_persistence(
                stream,
                L2PersistenceConfig {
                    base_ptr: 0x1000,
                    num_bytes: 1024 * 1024,
                    hit_ratio: 1.0,
                },
            )
            .unwrap();

        {
            backend.begin_capture(stream).unwrap();
            let graph = CapturedGraph::end_capture(&backend, stream).unwrap();
            graph.launch(stream).unwrap();
            graph.launch(stream).unwrap();
            assert_eq!(backend.graph_launches.load(Ordering::Relaxed), 2);
            assert_eq!(backend.graph_destroys.load(Ordering::Relaxed), 0);
        }
        assert_eq!(backend.graph_destroys.load(Ordering::Relaxed), 1);
    }
}
