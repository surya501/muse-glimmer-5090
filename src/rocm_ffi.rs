//! Pure-Rust dynamic ROCm HIP loader (`dlopen("libamdhip64.so")`), [`GpuBackend`]
//! implementation, embedded `muse_gfx1201.hsaco.xz` kernel loader, and live `rocm-bench`
//! hardware verification & benchmark runner for AMD RDNA 4 (`gfx1201`, Radeon AI PRO R9700).
//!
//! Zero link-time ROCm dependency: mirrors `cuda_ffi.rs` so a single release binary can
//! run on NVIDIA Blackwell (CUDA) or AMD RDNA 4 (ROCm) hosts and fail gracefully on
//! machines without ROCm installed.

#![allow(dead_code)]

use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::fs;
use std::io::Cursor;
use std::mem::transmute;
use std::path::Path;
use std::ptr;
use std::sync::Arc;

use crate::gpu_backend::{
    rocm_library_candidates, BackendKind, CapturedGraph, DeviceInfo, DevicePtr, EventHandle,
    FunctionHandle, GpuBackend, GpuVendor, GraphExecHandle, LaunchConfig, ModuleHandle,
    StreamHandle,
};

pub type HipError = c_int;

pub const HIP_SUCCESS: HipError = 0;
pub const HIP_MEMCPY_HOST_TO_DEVICE: c_int = 1;
pub const HIP_MEMCPY_DEVICE_TO_HOST: c_int = 2;
pub const HIP_MEMCPY_DEVICE_TO_DEVICE: c_int = 3;
pub const HIP_STREAM_CAPTURE_MODE_THREAD_LOCAL: c_int = 1;
pub const HIP_HOST_MALLOC_DEFAULT: c_uint = 0;

// ROCm HIP `hipDeviceAttribute_t` enum values (stable across ROCm 5/6/7).
pub const HIP_DEVICE_ATTRIBUTE_L2_CACHE_SIZE: c_int = 27;
pub const HIP_DEVICE_ATTRIBUTE_WARP_SIZE: c_int = 87;

/// Minimum device VRAM required to hold the 30B NVFP4 model + KV cache (20 GiB).
pub const MIN_VRAM_BYTES_30B_NVFP4: u64 = 20 * 1024 * 1024 * 1024;

/// Embedded compressed HSACO bundle filename for AMD RDNA 4 (`gfx1201`).
pub const EMBEDDED_HSACO_GFX1201_NAME: &str = "muse_gfx1201.hsaco.xz";

/// XZ stream header magic bytes (`\xfd7zXZ\x00`).
const XZ_MAGIC: [u8; 6] = [0xFD, b'7', b'z', b'X', b'Z', 0x00];

/// Unconditionally embedded LZMA2-compressed `gfx1201` HSACO kernel bundle (~18 KB).
pub static EMBEDDED_GFX1201_HSACO_XZ: &[u8] = include_bytes!("../kernels/muse_gfx1201.hsaco.xz");

/// Resolved embedded HSACO bundle descriptor for an AMD GPU architecture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EmbeddedHsaco {
    pub target_arch: &'static str,
    pub asset_name: &'static str,
    pub compressed_xz: &'static [u8],
    pub wave_size: u32,
}

/// Strip ROCm target feature suffixes (e.g. `"gfx1201:sramecc-:xnack-"` -> `"gfx1201"`).
pub fn normalize_gcn_arch(gcn_arch_name: &str) -> &str {
    gcn_arch_name.split(':').next().unwrap_or("").trim()
}

/// Select the embedded HSACO kernel bundle for `gcn_arch_name`.
///
/// Currently bundles `gfx1201` (AMD RDNA 4 / Radeon AI PRO R9700). Returns a clear,
/// actionable error for unsupported architectures.
pub fn resolve_embedded_hsaco(gcn_arch_name: &str) -> Result<EmbeddedHsaco, String> {
    let base_arch = normalize_gcn_arch(gcn_arch_name);
    match base_arch {
        "gfx1201" => Ok(EmbeddedHsaco {
            target_arch: "gfx1201",
            asset_name: EMBEDDED_HSACO_GFX1201_NAME,
            compressed_xz: EMBEDDED_GFX1201_HSACO_XZ,
            wave_size: 32,
        }),
        "" => Err(
            "ROCm device reported an empty gcnArchName; expected 'gfx1201' \
             (AMD RDNA 4 / Radeon AI PRO R9700). Verify ROCm driver installation with `rocminfo`."
                .to_string(),
        ),
        other => Err(format!(
            "unsupported AMD GPU architecture '{gcn_arch_name}' (normalized: '{other}'): \
             this binary bundles precompiled ROCm kernels only for 'gfx1201' \
             (AMD Radeon AI PRO R9700, RDNA 4). Rebuild with an HSACO targeting '{other}' \
             or run on a supported gfx1201 / NVIDIA Blackwell GPU."
        )),
    }
}

/// Decompress an XZ-compressed HSACO payload into raw code-object bytes.
fn decompress_xz_hsaco(compressed: &[u8], label: &str) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    let mut reader = Cursor::new(compressed);
    lzma_rs::xz_decompress(&mut reader, &mut out)
        .map_err(|e| format!("failed to decompress {label}: {e}"))?;
    if out.is_empty() {
        return Err(format!("decompressed {label} is empty"));
    }
    Ok(out)
}

/// Read an HSACO (or `.hsaco.xz`) file from disk, transparently decompressing XZ streams.
fn read_hsaco_file(path: &Path) -> Result<Vec<u8>, String> {
    let raw =
        fs::read(path).map_err(|e| format!("failed to read HSACO '{}': {e}", path.display()))?;
    if raw.starts_with(&XZ_MAGIC) {
        decompress_xz_hsaco(&raw, &path.display().to_string())
    } else {
        Ok(raw)
    }
}

/// Validate `gcn_arch_name` as `gfx1201` and load the raw HSACO bytes.
///
/// Honors `MUSE_HSACO_PATH` if set (accepting either raw `.hsaco` or `.hsaco.xz`) for local
/// kernel development; otherwise decompresses the embedded `kernels/muse_gfx1201.hsaco.xz`.
pub fn load_embedded_gfx1201_hsaco(gcn_arch_name: &str) -> Result<Vec<u8>, String> {
    let hsaco = resolve_embedded_hsaco(gcn_arch_name)?;
    if let Ok(override_path) = std::env::var("MUSE_HSACO_PATH") {
        let trimmed = override_path.trim();
        if !trimmed.is_empty() {
            return read_hsaco_file(Path::new(trimmed));
        }
    }
    decompress_xz_hsaco(hsaco.compressed_xz, hsaco.asset_name)
}

/// Validate that a ROCm GPU has sufficient VRAM for the 30B NVFP4 model (>= 20 GiB).
pub fn validate_rocm_vram(vram_bytes: u64, device_name: &str) -> Result<(), String> {
    if vram_bytes >= MIN_VRAM_BYTES_30B_NVFP4 {
        return Ok(());
    }
    let detected_gib = vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
    let required_gib = MIN_VRAM_BYTES_30B_NVFP4 as f64 / (1024.0 * 1024.0 * 1024.0);
    Err(format!(
        "insufficient VRAM on '{device_name}': detected {detected_gib:.1} GiB, \
         but 30B NVFP4 inference requires at least {required_gib:.1} GiB VRAM \
         (e.g. AMD Radeon AI PRO R9700 32 GiB). Free GPU memory or use a GPU with >= 20 GiB VRAM."
    ))
}

/// Validate both VRAM sufficiency (>= 20 GiB) and embedded HSACO availability for `info`.
pub fn validate_rocm_device_for_30b_nvfp4(info: &DeviceInfo) -> Result<EmbeddedHsaco, String> {
    validate_rocm_vram(info.vram_bytes, &info.device_name)?;
    resolve_embedded_hsaco(&info.arch_name)
}

// ===========================================================================
// POSIX `dlopen` / `dlsym` / `dlclose` / `dlerror` Raw FFI
// ===========================================================================

#[cfg(unix)]
mod dynlib {
    use super::*;

    const RTLD_NOW: c_int = 0x2;

    extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> c_int;
        fn dlerror() -> *const c_char;
    }

    pub fn open_first(candidates: &[String]) -> Result<(*mut c_void, String), String> {
        let mut errors = Vec::new();
        for path in candidates {
            let c_path = match CString::new(path.as_str()) {
                Ok(c) => c,
                Err(_) => continue,
            };
            let handle = unsafe { dlopen(c_path.as_ptr(), RTLD_NOW) };
            if !handle.is_null() {
                return Ok((handle, path.clone()));
            }
            let err_msg = unsafe {
                let ptr = dlerror();
                if ptr.is_null() {
                    "unknown dlopen error".to_string()
                } else {
                    CStr::from_ptr(ptr).to_string_lossy().into_owned()
                }
            };
            errors.push(format!("{path}: {err_msg}"));
        }
        Err(format!(
            "failed to dynamically load AMD ROCm HIP runtime (libamdhip64.so); tried: {}",
            errors.join(" | ")
        ))
    }

    pub unsafe fn resolve_required(
        handle: *mut c_void,
        candidates: &[&str],
    ) -> Result<*mut c_void, String> {
        for &sym in candidates {
            let c_sym = CString::new(sym).map_err(|_| format!("invalid symbol name '{sym}'"))?;
            let ptr = dlsym(handle, c_sym.as_ptr());
            if !ptr.is_null() {
                return Ok(ptr);
            }
        }
        Err(format!("missing required HIP symbol {:?}", candidates))
    }

    pub unsafe fn resolve_optional(
        handle: *mut c_void,
        candidates: &[&str],
    ) -> Option<*mut c_void> {
        for &sym in candidates {
            if let Ok(c_sym) = CString::new(sym) {
                let ptr = dlsym(handle, c_sym.as_ptr());
                if !ptr.is_null() {
                    return Some(ptr);
                }
            }
        }
        None
    }

    pub unsafe fn close(handle: *mut c_void) {
        if !handle.is_null() {
            let _ = dlclose(handle);
        }
    }
}

#[cfg(not(unix))]
mod dynlib {
    use super::*;

    pub fn open_first(_candidates: &[String]) -> Result<(*mut c_void, String), String> {
        Err("dynamic ROCm HIP loading via dlopen is only supported on Unix hosts".to_string())
    }

    pub unsafe fn resolve_required(
        _handle: *mut c_void,
        candidates: &[&str],
    ) -> Result<*mut c_void, String> {
        Err(format!("missing required HIP symbol {:?}", candidates))
    }

    pub unsafe fn resolve_optional(
        _handle: *mut c_void,
        _candidates: &[&str],
    ) -> Option<*mut c_void> {
        None
    }

    pub unsafe fn close(_handle: *mut c_void) {}
}

// ===========================================================================
// Dynamically Loaded HIP Function Table (`HipApi`)
// ===========================================================================

type FnHipInit = unsafe extern "C" fn(c_uint) -> HipError;
type FnHipGetDeviceCount = unsafe extern "C" fn(*mut c_int) -> HipError;
type FnHipSetDevice = unsafe extern "C" fn(c_int) -> HipError;
type FnHipGetDeviceProperties = unsafe extern "C" fn(*mut c_void, c_int) -> HipError;
type FnHipDeviceTotalMem = unsafe extern "C" fn(*mut usize, c_int) -> HipError;
type FnHipDeviceGetAttribute = unsafe extern "C" fn(*mut c_int, c_int, c_int) -> HipError;
type FnHipMalloc = unsafe extern "C" fn(*mut *mut c_void, usize) -> HipError;
type FnHipFree = unsafe extern "C" fn(*mut c_void) -> HipError;
type FnHipMemsetAsync = unsafe extern "C" fn(*mut c_void, c_int, usize, *mut c_void) -> HipError;
type FnHipMemcpyHtoDAsync =
    unsafe extern "C" fn(*mut c_void, *const c_void, usize, *mut c_void) -> HipError;
type FnHipMemcpyAsync =
    unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int, *mut c_void) -> HipError;
type FnHipMemcpy2DAsync = unsafe extern "C" fn(
    *mut c_void,
    usize,
    *const c_void,
    usize,
    usize,
    usize,
    c_int,
    *mut c_void,
) -> HipError;
type FnHipHostMalloc = unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> HipError;
type FnHipHostFree = unsafe extern "C" fn(*mut c_void) -> HipError;
type FnHipStreamCreate = unsafe extern "C" fn(*mut *mut c_void) -> HipError;
type FnHipStreamDestroy = unsafe extern "C" fn(*mut c_void) -> HipError;
type FnHipStreamSynchronize = unsafe extern "C" fn(*mut c_void) -> HipError;
type FnHipEventCreate = unsafe extern "C" fn(*mut *mut c_void) -> HipError;
type FnHipEventDestroy = unsafe extern "C" fn(*mut c_void) -> HipError;
type FnHipEventRecord = unsafe extern "C" fn(*mut c_void, *mut c_void) -> HipError;
type FnHipEventSynchronize = unsafe extern "C" fn(*mut c_void) -> HipError;
type FnHipEventElapsedTime = unsafe extern "C" fn(*mut f32, *mut c_void, *mut c_void) -> HipError;
type FnHipModuleLoadData = unsafe extern "C" fn(*mut *mut c_void, *const c_void) -> HipError;
type FnHipModuleUnload = unsafe extern "C" fn(*mut c_void) -> HipError;
type FnHipModuleGetFunction =
    unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const c_char) -> HipError;
type FnHipModuleLaunchKernel = unsafe extern "C" fn(
    *mut c_void,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    *mut c_void,
    *mut *mut c_void,
    *mut *mut c_void,
) -> HipError;
type FnHipStreamBeginCapture = unsafe extern "C" fn(*mut c_void, c_int) -> HipError;
type FnHipStreamEndCapture = unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> HipError;
type FnHipGraphInstantiate = unsafe extern "C" fn(
    *mut *mut c_void,
    *mut c_void,
    *mut *mut c_void,
    *mut c_char,
    usize,
) -> HipError;
type FnHipGraphLaunch = unsafe extern "C" fn(*mut c_void, *mut c_void) -> HipError;
type FnHipGraphExecDestroy = unsafe extern "C" fn(*mut c_void) -> HipError;
type FnHipGraphDestroy = unsafe extern "C" fn(*mut c_void) -> HipError;
type FnHipGetErrorString = unsafe extern "C" fn(HipError) -> *const c_char;

/// Dynamically loaded `libamdhip64.so` function table.
///
/// Releases the shared library handle via `dlclose` on [`Drop`].
pub struct HipApi {
    lib_handle: *mut c_void,
    loaded_path: String,
    pub hip_init: FnHipInit,
    pub hip_get_device_count: FnHipGetDeviceCount,
    pub hip_set_device: FnHipSetDevice,
    pub hip_get_device_properties: FnHipGetDeviceProperties,
    pub hip_device_total_mem: Option<FnHipDeviceTotalMem>,
    pub hip_device_get_attribute: Option<FnHipDeviceGetAttribute>,
    pub hip_malloc: FnHipMalloc,
    pub hip_free: FnHipFree,
    pub hip_memset_async: FnHipMemsetAsync,
    pub hip_memcpy_htod_async: Option<FnHipMemcpyHtoDAsync>,
    pub hip_memcpy_async: FnHipMemcpyAsync,
    pub hip_memcpy_2d_async: FnHipMemcpy2DAsync,
    pub hip_host_malloc: FnHipHostMalloc,
    pub hip_host_free: FnHipHostFree,
    pub hip_stream_create: FnHipStreamCreate,
    pub hip_stream_destroy: FnHipStreamDestroy,
    pub hip_stream_synchronize: FnHipStreamSynchronize,
    pub hip_event_create: FnHipEventCreate,
    pub hip_event_destroy: FnHipEventDestroy,
    pub hip_event_record: FnHipEventRecord,
    pub hip_event_synchronize: FnHipEventSynchronize,
    pub hip_event_elapsed_time: FnHipEventElapsedTime,
    pub hip_module_load_data: FnHipModuleLoadData,
    pub hip_module_unload: FnHipModuleUnload,
    pub hip_module_get_function: FnHipModuleGetFunction,
    pub hip_module_launch_kernel: FnHipModuleLaunchKernel,
    pub hip_stream_begin_capture: FnHipStreamBeginCapture,
    pub hip_stream_end_capture: FnHipStreamEndCapture,
    pub hip_graph_instantiate: FnHipGraphInstantiate,
    pub hip_graph_launch: FnHipGraphLaunch,
    pub hip_graph_exec_destroy: FnHipGraphExecDestroy,
    pub hip_graph_destroy: FnHipGraphDestroy,
    pub hip_get_error_string: Option<FnHipGetErrorString>,
}

unsafe impl Send for HipApi {}
unsafe impl Sync for HipApi {}

impl Drop for HipApi {
    fn drop(&mut self) {
        unsafe {
            dynlib::close(self.lib_handle);
        }
        self.lib_handle = ptr::null_mut();
    }
}

impl HipApi {
    /// Dynamically load `libamdhip64.so` (trying `libamdhip64.so`, `libamdhip64.so.6`,
    /// `$ROCM_PATH/lib/libamdhip64.so`, and `/opt/rocm/lib/libamdhip64.so`).
    pub fn load() -> Result<Arc<Self>, String> {
        let candidates = rocm_library_candidates();
        Self::load_from_candidates(&candidates)
    }

    /// Dynamically load from an explicit list of candidate shared library paths.
    pub fn load_from_candidates(candidates: &[String]) -> Result<Arc<Self>, String> {
        let (handle, loaded_path) = dynlib::open_first(candidates)?;

        let resolved = unsafe { Self::resolve_symbols(handle, loaded_path) };
        match resolved {
            Ok(api) => Ok(Arc::new(api)),
            Err(err) => {
                unsafe {
                    dynlib::close(handle);
                }
                Err(err)
            }
        }
    }

    /// Path of the loaded `libamdhip64` shared object.
    #[inline]
    pub fn loaded_path(&self) -> &str {
        &self.loaded_path
    }

    /// Convert a non-zero HIP error code into an informative `Result`.
    #[inline]
    pub fn check(&self, err: HipError, op: &str) -> Result<(), String> {
        if err == HIP_SUCCESS {
            return Ok(());
        }
        let detail = self
            .hip_get_error_string
            .and_then(|f| {
                let p = unsafe { f(err) };
                if p.is_null() {
                    None
                } else {
                    Some(unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned())
                }
            })
            .unwrap_or_else(|| format!("hipError_t({err})"));
        Err(format!("{op} failed: {detail} (code={err})"))
    }

    unsafe fn resolve_symbols(handle: *mut c_void, loaded_path: String) -> Result<Self, String> {
        Ok(Self {
            lib_handle: handle,
            loaded_path,
            hip_init: transmute::<*mut c_void, FnHipInit>(dynlib::resolve_required(
                handle,
                &["hipInit"],
            )?),
            hip_get_device_count: transmute::<*mut c_void, FnHipGetDeviceCount>(
                dynlib::resolve_required(handle, &["hipGetDeviceCount"])?,
            ),
            hip_set_device: transmute::<*mut c_void, FnHipSetDevice>(dynlib::resolve_required(
                handle,
                &["hipSetDevice"],
            )?),
            hip_get_device_properties: transmute::<*mut c_void, FnHipGetDeviceProperties>(
                dynlib::resolve_required(
                    handle,
                    &["hipGetDevicePropertiesR0600", "hipGetDeviceProperties"],
                )?,
            ),
            hip_device_total_mem: dynlib::resolve_optional(handle, &["hipDeviceTotalMem"])
                .map(|p| transmute::<*mut c_void, FnHipDeviceTotalMem>(p)),
            hip_device_get_attribute: dynlib::resolve_optional(handle, &["hipDeviceGetAttribute"])
                .map(|p| transmute::<*mut c_void, FnHipDeviceGetAttribute>(p)),
            hip_malloc: transmute::<*mut c_void, FnHipMalloc>(dynlib::resolve_required(
                handle,
                &["hipMalloc"],
            )?),
            hip_free: transmute::<*mut c_void, FnHipFree>(dynlib::resolve_required(
                handle,
                &["hipFree"],
            )?),
            hip_memset_async: transmute::<*mut c_void, FnHipMemsetAsync>(dynlib::resolve_required(
                handle,
                &["hipMemsetAsync"],
            )?),
            hip_memcpy_htod_async: dynlib::resolve_optional(handle, &["hipMemcpyHtoDAsync"])
                .map(|p| transmute::<*mut c_void, FnHipMemcpyHtoDAsync>(p)),
            hip_memcpy_async: transmute::<*mut c_void, FnHipMemcpyAsync>(dynlib::resolve_required(
                handle,
                &["hipMemcpyAsync"],
            )?),
            hip_memcpy_2d_async: transmute::<*mut c_void, FnHipMemcpy2DAsync>(
                dynlib::resolve_required(handle, &["hipMemcpy2DAsync"])?,
            ),
            hip_host_malloc: transmute::<*mut c_void, FnHipHostMalloc>(dynlib::resolve_required(
                handle,
                &["hipHostMalloc"],
            )?),
            hip_host_free: transmute::<*mut c_void, FnHipHostFree>(dynlib::resolve_required(
                handle,
                &["hipHostFree"],
            )?),
            hip_stream_create: transmute::<*mut c_void, FnHipStreamCreate>(
                dynlib::resolve_required(handle, &["hipStreamCreate"])?,
            ),
            hip_stream_destroy: transmute::<*mut c_void, FnHipStreamDestroy>(
                dynlib::resolve_required(handle, &["hipStreamDestroy"])?,
            ),
            hip_stream_synchronize: transmute::<*mut c_void, FnHipStreamSynchronize>(
                dynlib::resolve_required(handle, &["hipStreamSynchronize"])?,
            ),
            hip_event_create: transmute::<*mut c_void, FnHipEventCreate>(dynlib::resolve_required(
                handle,
                &["hipEventCreate"],
            )?),
            hip_event_destroy: transmute::<*mut c_void, FnHipEventDestroy>(
                dynlib::resolve_required(handle, &["hipEventDestroy"])?,
            ),
            hip_event_record: transmute::<*mut c_void, FnHipEventRecord>(dynlib::resolve_required(
                handle,
                &["hipEventRecord"],
            )?),
            hip_event_synchronize: transmute::<*mut c_void, FnHipEventSynchronize>(
                dynlib::resolve_required(handle, &["hipEventSynchronize"])?,
            ),
            hip_event_elapsed_time: transmute::<*mut c_void, FnHipEventElapsedTime>(
                dynlib::resolve_required(handle, &["hipEventElapsedTime"])?,
            ),
            hip_module_load_data: transmute::<*mut c_void, FnHipModuleLoadData>(
                dynlib::resolve_required(handle, &["hipModuleLoadData"])?,
            ),
            hip_module_unload: transmute::<*mut c_void, FnHipModuleUnload>(
                dynlib::resolve_required(handle, &["hipModuleUnload"])?,
            ),
            hip_module_get_function: transmute::<*mut c_void, FnHipModuleGetFunction>(
                dynlib::resolve_required(handle, &["hipModuleGetFunction"])?,
            ),
            hip_module_launch_kernel: transmute::<*mut c_void, FnHipModuleLaunchKernel>(
                dynlib::resolve_required(handle, &["hipModuleLaunchKernel"])?,
            ),
            hip_stream_begin_capture: transmute::<*mut c_void, FnHipStreamBeginCapture>(
                dynlib::resolve_required(handle, &["hipStreamBeginCapture"])?,
            ),
            hip_stream_end_capture: transmute::<*mut c_void, FnHipStreamEndCapture>(
                dynlib::resolve_required(handle, &["hipStreamEndCapture"])?,
            ),
            hip_graph_instantiate: transmute::<*mut c_void, FnHipGraphInstantiate>(
                dynlib::resolve_required(handle, &["hipGraphInstantiate"])?,
            ),
            hip_graph_launch: transmute::<*mut c_void, FnHipGraphLaunch>(dynlib::resolve_required(
                handle,
                &["hipGraphLaunch"],
            )?),
            hip_graph_exec_destroy: transmute::<*mut c_void, FnHipGraphExecDestroy>(
                dynlib::resolve_required(handle, &["hipGraphExecDestroy"])?,
            ),
            hip_graph_destroy: transmute::<*mut c_void, FnHipGraphDestroy>(
                dynlib::resolve_required(handle, &["hipGraphDestroy"])?,
            ),
            hip_get_error_string: dynlib::resolve_optional(handle, &["hipGetErrorString"])
                .map(|p| transmute::<*mut c_void, FnHipGetErrorString>(p)),
        })
    }
}

/// Convenience helper returning `None` when `libamdhip64.so` is unavailable on the host.
pub fn try_load_hip_api() -> Option<Arc<HipApi>> {
    HipApi::load().ok()
}

// ===========================================================================
// ABI-Resilient `hipDeviceProp_t` Parsing Helpers
// ===========================================================================

/// Extract the NUL-terminated ASCII device name at byte offset 0 of `hipDeviceProp_t`.
fn extract_cstr_prefix(buf: &[u8]) -> String {
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..end]).trim().to_string()
}

/// Scan an opaque `hipDeviceProp_t` byte buffer for the `gcnArchName` field (e.g.
/// `"gfx1201:sramecc-:xnack-"`), avoiding brittle struct-offset coupling across ROCm 5/6/7.
pub fn extract_gcn_arch_from_prop_buf(buf: &[u8]) -> Option<String> {
    // Skip the leading 256-byte `name` field.
    let search = buf.get(256..)?;
    let mut i = 0;
    while i + 6 <= search.len() {
        if &search[i..i + 3] == b"gfx"
            && search[i + 3].is_ascii_hexdigit()
            && search[i + 4].is_ascii_hexdigit()
            && search[i + 5].is_ascii_hexdigit()
        {
            let rest = &search[i..];
            let end = rest.iter().position(|&b| b == 0).unwrap_or(rest.len());
            let candidate = &rest[..end];
            if candidate.len() <= 64
                && candidate
                    .iter()
                    .all(|&b| b.is_ascii_alphanumeric() || b == b':' || b == b'-' || b == b'+')
            {
                return Some(String::from_utf8_lossy(candidate).into_owned());
            }
        }
        i += 1;
    }
    None
}

// ===========================================================================
// `RocmBackend` (`GpuBackend` implementation)
// ===========================================================================

/// AMD ROCm HIP implementation of [`GpuBackend`].
pub struct RocmBackend {
    api: Arc<HipApi>,
    device_ordinal: c_int,
    info: DeviceInfo,
}

impl RocmBackend {
    /// Initialize ROCm HIP via `dlopen("libamdhip64.so")` and bind `device_ordinal`.
    pub fn new(device_ordinal: i32) -> Result<Self, String> {
        let api = HipApi::load()?;
        Self::from_api(api, device_ordinal)
    }

    /// Bind `device_ordinal` using an already-loaded [`HipApi`].
    pub fn from_api(api: Arc<HipApi>, device_ordinal: i32) -> Result<Self, String> {
        api.check(unsafe { (api.hip_init)(0) }, "hipInit")?;

        let mut count: c_int = 0;
        api.check(
            unsafe { (api.hip_get_device_count)(&mut count) },
            "hipGetDeviceCount",
        )?;
        if count <= 0 {
            return Err("ROCm HIP initialized, but 0 AMD GPUs were detected".to_string());
        }
        if device_ordinal < 0 || device_ordinal >= count {
            return Err(format!(
                "requested ROCm device {device_ordinal} out of range (detected {count} device(s))"
            ));
        }

        api.check(
            unsafe { (api.hip_set_device)(device_ordinal as c_int) },
            "hipSetDevice",
        )?;

        // Over-provisioned zeroed buffer prevents out-of-bounds writes across ROCm 5/6/7 ABI revisions.
        let mut prop_buf = [0u8; 4096];
        api.check(
            unsafe {
                (api.hip_get_device_properties)(
                    prop_buf.as_mut_ptr() as *mut c_void,
                    device_ordinal as c_int,
                )
            },
            "hipGetDeviceProperties",
        )?;

        let device_name = extract_cstr_prefix(&prop_buf[..256]);
        let arch_name = extract_gcn_arch_from_prop_buf(&prop_buf).unwrap_or_default();

        let vram_bytes = if let Some(total_mem_fn) = api.hip_device_total_mem {
            let mut bytes: usize = 0;
            api.check(
                unsafe { total_mem_fn(&mut bytes, device_ordinal as c_int) },
                "hipDeviceTotalMem",
            )?;
            bytes as u64
        } else {
            0
        };

        let l2_bytes = api
            .hip_device_get_attribute
            .and_then(|attr_fn| {
                let mut val: c_int = 0;
                let rc = unsafe {
                    attr_fn(
                        &mut val,
                        HIP_DEVICE_ATTRIBUTE_L2_CACHE_SIZE,
                        device_ordinal as c_int,
                    )
                };
                if rc == HIP_SUCCESS && val > 0 {
                    Some(val as u64)
                } else {
                    None
                }
            })
            .unwrap_or(0);

        let wave_size = api
            .hip_device_get_attribute
            .and_then(|attr_fn| {
                let mut val: c_int = 0;
                let rc = unsafe {
                    attr_fn(
                        &mut val,
                        HIP_DEVICE_ATTRIBUTE_WARP_SIZE,
                        device_ordinal as c_int,
                    )
                };
                if rc == HIP_SUCCESS && val > 0 {
                    Some(val as u32)
                } else {
                    None
                }
            })
            .unwrap_or_else(|| {
                if normalize_gcn_arch(&arch_name).starts_with("gfx1") {
                    32
                } else {
                    64
                }
            });

        // RDNA 4 (gfx1201) dequantizes NVFP4 weights in-register to BF16/FP16 WMMA;
        // CDNA 4 (gfx950+) introduces native FP4 MFMA.
        let supports_native_fp4 = normalize_gcn_arch(&arch_name).starts_with("gfx95");

        let info = DeviceInfo {
            vendor: GpuVendor::Amd,
            device_name,
            arch_name,
            vram_bytes,
            l2_bytes,
            wave_size,
            supports_native_fp4,
        };

        Ok(Self {
            api,
            device_ordinal: device_ordinal as c_int,
            info,
        })
    }

    #[inline]
    pub fn device_ordinal(&self) -> i32 {
        self.device_ordinal as i32
    }

    #[inline]
    pub fn api(&self) -> &HipApi {
        &self.api
    }
}

impl GpuBackend for RocmBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Rocm
    }

    fn device_info(&self) -> &DeviceInfo {
        &self.info
    }

    fn malloc(&self, bytes: usize) -> Result<DevicePtr, String> {
        let mut ptr: *mut c_void = ptr::null_mut();
        self.api.check(
            unsafe { (self.api.hip_malloc)(&mut ptr, bytes) },
            "hipMalloc",
        )?;
        Ok(ptr as usize as DevicePtr)
    }

    fn free(&self, ptr: DevicePtr) -> Result<(), String> {
        if ptr == 0 {
            return Ok(());
        }
        self.api.check(
            unsafe { (self.api.hip_free)(ptr as usize as *mut c_void) },
            "hipFree",
        )
    }

    fn memset_async(
        &self,
        dst: DevicePtr,
        value: u8,
        bytes: usize,
        stream: StreamHandle,
    ) -> Result<(), String> {
        self.api.check(
            unsafe {
                (self.api.hip_memset_async)(
                    dst as usize as *mut c_void,
                    value as c_int,
                    bytes,
                    stream.0,
                )
            },
            "hipMemsetAsync",
        )
    }

    unsafe fn memcpy_htod_async(
        &self,
        dst: DevicePtr,
        src: *const u8,
        bytes: usize,
        stream: StreamHandle,
    ) -> Result<(), String> {
        if let Some(htod_fn) = self.api.hip_memcpy_htod_async {
            self.api.check(
                htod_fn(
                    dst as usize as *mut c_void,
                    src as *const c_void,
                    bytes,
                    stream.0,
                ),
                "hipMemcpyHtoDAsync",
            )
        } else {
            self.api.check(
                (self.api.hip_memcpy_async)(
                    dst as usize as *mut c_void,
                    src as *const c_void,
                    bytes,
                    HIP_MEMCPY_HOST_TO_DEVICE,
                    stream.0,
                ),
                "hipMemcpyAsync(HtoD)",
            )
        }
    }

    unsafe fn memcpy_dtoh_async(
        &self,
        dst: *mut u8,
        src: DevicePtr,
        bytes: usize,
        stream: StreamHandle,
    ) -> Result<(), String> {
        self.api.check(
            (self.api.hip_memcpy_async)(
                dst as *mut c_void,
                src as usize as *const c_void,
                bytes,
                HIP_MEMCPY_DEVICE_TO_HOST,
                stream.0,
            ),
            "hipMemcpyAsync(DtoH)",
        )
    }

    fn memcpy_dtod_async(
        &self,
        dst: DevicePtr,
        src: DevicePtr,
        bytes: usize,
        stream: StreamHandle,
    ) -> Result<(), String> {
        self.api.check(
            unsafe {
                (self.api.hip_memcpy_async)(
                    dst as usize as *mut c_void,
                    src as usize as *const c_void,
                    bytes,
                    HIP_MEMCPY_DEVICE_TO_DEVICE,
                    stream.0,
                )
            },
            "hipMemcpyAsync(DtoD)",
        )
    }

    fn memcpy_2d_dtod_async(
        &self,
        dst: DevicePtr,
        dst_pitch: usize,
        src: DevicePtr,
        src_pitch: usize,
        width_bytes: usize,
        height: usize,
        stream: StreamHandle,
    ) -> Result<(), String> {
        self.api.check(
            unsafe {
                (self.api.hip_memcpy_2d_async)(
                    dst as usize as *mut c_void,
                    dst_pitch,
                    src as usize as *const c_void,
                    src_pitch,
                    width_bytes,
                    height,
                    HIP_MEMCPY_DEVICE_TO_DEVICE,
                    stream.0,
                )
            },
            "hipMemcpy2DAsync(DtoD)",
        )
    }

    fn host_alloc_pinned(&self, bytes: usize) -> Result<*mut u8, String> {
        let mut ptr: *mut c_void = ptr::null_mut();
        self.api.check(
            unsafe { (self.api.hip_host_malloc)(&mut ptr, bytes, HIP_HOST_MALLOC_DEFAULT) },
            "hipHostMalloc",
        )?;
        Ok(ptr as *mut u8)
    }

    unsafe fn host_free_pinned(&self, ptr: *mut u8) -> Result<(), String> {
        if ptr.is_null() {
            return Ok(());
        }
        self.api
            .check((self.api.hip_host_free)(ptr as *mut c_void), "hipHostFree")
    }

    fn create_stream(&self) -> Result<StreamHandle, String> {
        let mut stream: *mut c_void = ptr::null_mut();
        self.api.check(
            unsafe { (self.api.hip_stream_create)(&mut stream) },
            "hipStreamCreate",
        )?;
        Ok(StreamHandle(stream))
    }

    fn destroy_stream(&self, stream: StreamHandle) -> Result<(), String> {
        if stream.is_null() {
            return Ok(());
        }
        self.api.check(
            unsafe { (self.api.hip_stream_destroy)(stream.0) },
            "hipStreamDestroy",
        )
    }

    fn stream_sync(&self, stream: StreamHandle) -> Result<(), String> {
        self.api.check(
            unsafe { (self.api.hip_stream_synchronize)(stream.0) },
            "hipStreamSynchronize",
        )
    }

    fn create_event(&self) -> Result<EventHandle, String> {
        let mut event: *mut c_void = ptr::null_mut();
        self.api.check(
            unsafe { (self.api.hip_event_create)(&mut event) },
            "hipEventCreate",
        )?;
        Ok(EventHandle(event))
    }

    fn destroy_event(&self, event: EventHandle) -> Result<(), String> {
        if event.0.is_null() {
            return Ok(());
        }
        self.api.check(
            unsafe { (self.api.hip_event_destroy)(event.0) },
            "hipEventDestroy",
        )
    }

    fn record_event(&self, event: EventHandle, stream: StreamHandle) -> Result<(), String> {
        self.api.check(
            unsafe { (self.api.hip_event_record)(event.0, stream.0) },
            "hipEventRecord",
        )
    }

    fn event_elapsed_ms(&self, start: EventHandle, stop: EventHandle) -> Result<f32, String> {
        self.api.check(
            unsafe { (self.api.hip_event_synchronize)(stop.0) },
            "hipEventSynchronize",
        )?;
        let mut ms: f32 = 0.0;
        self.api.check(
            unsafe { (self.api.hip_event_elapsed_time)(&mut ms, start.0, stop.0) },
            "hipEventElapsedTime",
        )?;
        Ok(ms)
    }

    fn begin_capture(&self, stream: StreamHandle) -> Result<(), String> {
        self.api.check(
            unsafe {
                (self.api.hip_stream_begin_capture)(stream.0, HIP_STREAM_CAPTURE_MODE_THREAD_LOCAL)
            },
            "hipStreamBeginCapture",
        )
    }

    fn end_capture_instantiate(&self, stream: StreamHandle) -> Result<GraphExecHandle, String> {
        let mut graph: *mut c_void = ptr::null_mut();
        self.api.check(
            unsafe { (self.api.hip_stream_end_capture)(stream.0, &mut graph) },
            "hipStreamEndCapture",
        )?;

        let mut graph_exec: *mut c_void = ptr::null_mut();
        let inst_res = self.api.check(
            unsafe {
                (self.api.hip_graph_instantiate)(
                    &mut graph_exec,
                    graph,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    0,
                )
            },
            "hipGraphInstantiate",
        );

        // Always release the intermediate hipGraph_t template regardless of instantiation outcome.
        let destroy_res = self.api.check(
            unsafe { (self.api.hip_graph_destroy)(graph) },
            "hipGraphDestroy",
        );

        inst_res?;
        destroy_res?;
        Ok(GraphExecHandle(graph_exec))
    }

    fn graph_launch(
        &self,
        graph_exec: GraphExecHandle,
        stream: StreamHandle,
    ) -> Result<(), String> {
        self.api.check(
            unsafe { (self.api.hip_graph_launch)(graph_exec.0, stream.0) },
            "hipGraphLaunch",
        )
    }

    fn graph_destroy(&self, graph_exec: GraphExecHandle) -> Result<(), String> {
        if graph_exec.is_null() {
            return Ok(());
        }
        self.api.check(
            unsafe { (self.api.hip_graph_exec_destroy)(graph_exec.0) },
            "hipGraphExecDestroy",
        )
    }

    fn module_load_data(&self, image: &[u8]) -> Result<ModuleHandle, String> {
        if image.is_empty() {
            return Err("hipModuleLoadData: empty HSACO module image".to_string());
        }
        let mut module: *mut c_void = ptr::null_mut();
        self.api.check(
            unsafe {
                (self.api.hip_module_load_data)(&mut module, image.as_ptr() as *const c_void)
            },
            "hipModuleLoadData",
        )?;
        Ok(ModuleHandle(module))
    }

    fn module_unload(&self, module: ModuleHandle) -> Result<(), String> {
        if module.0.is_null() {
            return Ok(());
        }
        self.api.check(
            unsafe { (self.api.hip_module_unload)(module.0) },
            "hipModuleUnload",
        )
    }

    fn module_get_function(
        &self,
        module: ModuleHandle,
        name: &str,
    ) -> Result<FunctionHandle, String> {
        let c_name = CString::new(name)
            .map_err(|_| format!("kernel name '{name}' contains interior NUL"))?;
        let mut func: *mut c_void = ptr::null_mut();
        self.api.check(
            unsafe { (self.api.hip_module_get_function)(&mut func, module.0, c_name.as_ptr()) },
            &format!("hipModuleGetFunction({name})"),
        )?;
        Ok(FunctionHandle(func))
    }

    unsafe fn launch_kernel(
        &self,
        func: FunctionHandle,
        cfg: LaunchConfig,
        stream: StreamHandle,
        kernel_params: &mut [*mut c_void],
    ) -> Result<(), String> {
        self.api.check(
            (self.api.hip_module_launch_kernel)(
                func.0,
                cfg.grid[0],
                cfg.grid[1],
                cfg.grid[2],
                cfg.block[0],
                cfg.block[1],
                cfg.block[2],
                cfg.shared_mem_bytes,
                stream.0,
                kernel_params.as_mut_ptr(),
                ptr::null_mut(),
            ),
            "hipModuleLaunchKernel",
        )
    }
}

// ===========================================================================
// Live AMD R9700 (`gfx1201`) Kernel Verification & Benchmark Runner
// ===========================================================================

const BENCH_WARMUP_ITERS: usize = 5;
const BENCH_TIMED_ITERS: usize = 20;

const GFX1201_KERNEL_NAMES: [&str; 8] = [
    "muse_w4a16_nvfp4_splitk_f32",
    "muse_w4a16_nvfp4_swizzled_splitk_f32",
    "muse_splitk_reduce_bf16",
    "muse_target_causal_gqa_gated_fa2_bf16",
    "muse_target_causal_gqa_gated_batched_bf16",
    "muse_target_centered_rmsnorm_bf16",
    "muse_target_fused_qkvg_rope_write_batched_bf16",
    "dflash2_sample_verify_row_bf16",
];

struct DeviceBuf<'a, B: GpuBackend> {
    backend: &'a B,
    ptr: DevicePtr,
    bytes: usize,
}

impl<'a, B: GpuBackend> DeviceBuf<'a, B> {
    fn alloc(backend: &'a B, bytes: usize) -> Result<Self, String> {
        let alloc_bytes = bytes.max(4);
        let ptr = backend.malloc(alloc_bytes)?;
        Ok(Self {
            backend,
            ptr,
            bytes: alloc_bytes,
        })
    }

    fn upload_slice<T: Copy>(&self, src: &[T], stream: StreamHandle) -> Result<(), String> {
        let byte_len = std::mem::size_of_val(src);
        if byte_len > self.bytes {
            return Err(format!(
                "upload_slice overflow: {} > {}",
                byte_len, self.bytes
            ));
        }
        unsafe {
            self.backend
                .memcpy_htod_async(self.ptr, src.as_ptr() as *const u8, byte_len, stream)
        }
    }

    fn download_slice<T: Copy>(&self, dst: &mut [T], stream: StreamHandle) -> Result<(), String> {
        let byte_len = std::mem::size_of_val(dst);
        if byte_len > self.bytes {
            return Err(format!(
                "download_slice overflow: {} > {}",
                byte_len, self.bytes
            ));
        }
        unsafe {
            self.backend
                .memcpy_dtoh_async(dst.as_mut_ptr() as *mut u8, self.ptr, byte_len, stream)
        }
    }
}

impl<B: GpuBackend> Drop for DeviceBuf<'_, B> {
    fn drop(&mut self) {
        if self.ptr != 0 {
            let _ = self.backend.free(self.ptr);
            self.ptr = 0;
        }
    }
}

struct EventPair<'a, B: GpuBackend> {
    backend: &'a B,
    start: EventHandle,
    stop: EventHandle,
}

impl<'a, B: GpuBackend> EventPair<'a, B> {
    fn new(backend: &'a B) -> Result<Self, String> {
        let start = backend.create_event()?;
        let stop = match backend.create_event() {
            Ok(ev) => ev,
            Err(e) => {
                let _ = backend.destroy_event(start);
                return Err(e);
            }
        };
        Ok(Self {
            backend,
            start,
            stop,
        })
    }

    fn elapsed_ms(&self) -> Result<f32, String> {
        self.backend.event_elapsed_ms(self.start, self.stop)
    }
}

impl<B: GpuBackend> Drop for EventPair<'_, B> {
    fn drop(&mut self) {
        let _ = self.backend.destroy_event(self.start);
        let _ = self.backend.destroy_event(self.stop);
    }
}

#[inline]
fn f32_to_bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    if (bits & 0x7fff_ffff) > 0x7f80_0000 {
        return ((bits >> 16) | 0x0040) as u16;
    }
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7fff + lsb;
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

#[inline]
fn bf16_to_f32(x: u16) -> f32 {
    f32::from_bits((x as u32) << 16)
}

#[inline]
fn decode_nvfp4_e2m1(nib: u8) -> f32 {
    const LUT: [f32; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    LUT[(nib & 0x0f) as usize]
}

#[inline]
fn decode_fp8_e4m3(bits: u8) -> f32 {
    let sign = (bits >> 7) & 1;
    let exp = (bits >> 3) & 15;
    let man = bits & 7;
    let val = if exp == 0 {
        (man as f32) * 2.0_f32.powi(-9)
    } else if exp == 15 && man == 7 {
        0.0
    } else {
        (1.0 + (man as f32) * 0.125) * 2.0_f32.powi((exp as i32) - 7)
    };
    if sign != 0 {
        -val
    } else {
        val
    }
}

/// Load-time Wave32-coalesced NVFP4 + FP8 E4M3 swizzle for `muse_w4a16_nvfp4_swizzled_splitk_f32`:
///   - `W_swiz`      : `[N/16, K/64, 32_lanes, 4_u32]` (`u32x4_t` per lane = 512B/wave coalesced)
///   - `W_scale_swiz`: `[N/16, K/64, 16_rows]` (`u32` holding 4 FP8 scales for `s = 0..3`)
fn swizzle_nvfp4_for_gfx1201(
    w_nvfp4: &[u8],
    w_scale: &[u8],
    n: usize,
    k: usize,
) -> (Vec<u32>, Vec<u32>) {
    let n_tiles = n.div_ceil(16);
    let k_groups = k.div_ceil(64);
    let w_row_bytes = k / 2;
    let s_row_bytes = k / 16;

    let mut w_swiz = vec![0u32; n_tiles * k_groups * 32 * 4];
    let mut w_scale_swiz = vec![0u32; n_tiles * k_groups * 16];

    for nb in 0..n_tiles {
        for kg in 0..k_groups {
            for lane in 0..32usize {
                let r = lane & 15;
                let k_half = lane >> 4;
                let gn = nb * 16 + r;
                if gn >= n {
                    continue;
                }
                let row_base = gn * w_row_bytes;
                let dst_base = ((nb * k_groups + kg) * 32 + lane) * 4;
                for s in 0..4usize {
                    let k_byte = kg * 32 + s * 8 + k_half * 4;
                    let mut b = [0u8; 4];
                    for (i, slot) in b.iter_mut().enumerate() {
                        if k_byte + i < w_row_bytes {
                            *slot = w_nvfp4[row_base + k_byte + i];
                        }
                    }
                    w_swiz[dst_base + s] = u32::from_le_bytes(b);
                }
            }

            for r in 0..16usize {
                let gn = nb * 16 + r;
                if gn >= n {
                    continue;
                }
                let row_base = gn * s_row_bytes;
                let dst_idx = (nb * k_groups + kg) * 16 + r;
                let mut sb = [0u8; 4];
                for (s, slot) in sb.iter_mut().enumerate() {
                    let kt = kg * 4 + s;
                    if kt < s_row_bytes {
                        *slot = w_scale[row_base + kt];
                    }
                }
                w_scale_swiz[dst_idx] = u32::from_le_bytes(sb);
            }
        }
    }

    (w_swiz, w_scale_swiz)
}

/// Deterministic xorshift64* PRNG for repeatable host test data.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    fn next_f32_signed(&mut self) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / ((1u32 << 24) as f32);
        (u * 2.0) - 1.0
    }
}

fn check_bf16_finite_nonzero(buf: &[u16], label: &str) -> Result<(usize, f32, f32), String> {
    let mut nonzero = 0usize;
    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    for (idx, &raw) in buf.iter().enumerate() {
        let v = bf16_to_f32(raw);
        if !v.is_finite() {
            return Err(format!("{label}: non-finite value {v} at index {idx}"));
        }
        if v != 0.0 {
            nonzero += 1;
        }
        if v < min_v {
            min_v = v;
        }
        if v > max_v {
            max_v = v;
        }
    }
    if nonzero == 0 {
        return Err(format!(
            "{label}: output is all zeros ({} elems)",
            buf.len()
        ));
    }
    Ok((nonzero, min_v, max_v))
}

#[allow(clippy::too_many_arguments)]
fn launch_w4a16_gemm_only(
    backend: &RocmBackend,
    fn_gemm: FunctionHandle,
    stream: StreamHandle,
    mut d_x: DevicePtr,
    mut d_w: DevicePtr,
    mut d_scale: DevicePtr,
    mut d_y_partial: DevicePtr,
    mut tensor_scale: f32,
    mut m: i32,
    mut n: i32,
    mut k: i32,
    mut split_k: i32,
) -> Result<(), String> {
    let grid_x = (n as u32).div_ceil(64);
    let grid_y = (m as u32).div_ceil(16);
    let grid_z = split_k as u32;
    let gemm_cfg = LaunchConfig {
        grid: [grid_x, grid_y, grid_z],
        block: [128, 1, 1],
        shared_mem_bytes: 0,
    };
    let mut gemm_params: [*mut c_void; 9] = [
        &mut d_x as *mut DevicePtr as *mut c_void,
        &mut d_w as *mut DevicePtr as *mut c_void,
        &mut d_scale as *mut DevicePtr as *mut c_void,
        &mut d_y_partial as *mut DevicePtr as *mut c_void,
        &mut tensor_scale as *mut f32 as *mut c_void,
        &mut m as *mut i32 as *mut c_void,
        &mut n as *mut i32 as *mut c_void,
        &mut k as *mut i32 as *mut c_void,
        &mut split_k as *mut i32 as *mut c_void,
    ];
    unsafe {
        backend.launch_kernel(fn_gemm, gemm_cfg, stream, &mut gemm_params)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn launch_w4a16_splitk(
    backend: &RocmBackend,
    fn_gemm: FunctionHandle,
    fn_reduce: FunctionHandle,
    stream: StreamHandle,
    d_x: DevicePtr,
    d_w: DevicePtr,
    d_scale: DevicePtr,
    mut d_y_partial: DevicePtr,
    mut d_y_out: DevicePtr,
    tensor_scale: f32,
    mut m: i32,
    mut n: i32,
    k: i32,
    mut split_k: i32,
) -> Result<(), String> {
    launch_w4a16_gemm_only(
        backend,
        fn_gemm,
        stream,
        d_x,
        d_w,
        d_scale,
        d_y_partial,
        tensor_scale,
        m,
        n,
        k,
        split_k,
    )?;

    let total_elems = (m as u32) * (n as u32);
    let vec4_elems = total_elems.div_ceil(4);
    let reduce_cfg = LaunchConfig::new_1d(vec4_elems.div_ceil(256), 256, 0);
    let mut reduce_params: [*mut c_void; 5] = [
        &mut d_y_partial as *mut DevicePtr as *mut c_void,
        &mut d_y_out as *mut DevicePtr as *mut c_void,
        &mut m as *mut i32 as *mut c_void,
        &mut n as *mut i32 as *mut c_void,
        &mut split_k as *mut i32 as *mut c_void,
    ];
    unsafe {
        backend.launch_kernel(fn_reduce, reduce_cfg, stream, &mut reduce_params)?;
    }
    Ok(())
}

/// 100-iteration GPU boost-clock warm-up to eliminate cold-clock variance.
fn warmup_gpu_clocks(
    backend: &RocmBackend,
    fn_gemm: FunctionHandle,
    fn_reduce: FunctionHandle,
    stream: StreamHandle,
) -> Result<(), String> {
    let m: usize = 16;
    let n: usize = 6656;
    let k: usize = 19968;
    let split_k: usize = 8;

    let d_x = DeviceBuf::alloc(backend, m * k * 2)?;
    let d_w = DeviceBuf::alloc(backend, n * (k / 2))?;
    let d_scale = DeviceBuf::alloc(backend, n * (k / 16))?;
    let d_y_partial = DeviceBuf::alloc(backend, split_k * m * n * 4)?;
    let d_y_out = DeviceBuf::alloc(backend, m * n * 2)?;

    backend.memset_async(d_x.ptr, 0x3c, m * k * 2, stream)?;
    backend.memset_async(d_w.ptr, 0x22, n * (k / 2), stream)?;
    backend.memset_async(d_scale.ptr, 0x38, n * (k / 16), stream)?;
    backend.stream_sync(stream)?;

    let ev = EventPair::new(backend)?;
    backend.record_event(ev.start, stream)?;
    for _ in 0..100 {
        launch_w4a16_splitk(
            backend,
            fn_gemm,
            fn_reduce,
            stream,
            d_x.ptr,
            d_w.ptr,
            d_scale.ptr,
            d_y_partial.ptr,
            d_y_out.ptr,
            0.125,
            m as i32,
            n as i32,
            k as i32,
            split_k as i32,
        )?;
    }
    backend.record_event(ev.stop, stream)?;
    let warmup_ms = ev.elapsed_ms()?;
    println!("  clock_warmup: 100x mlp_down completed in {warmup_ms:.1} ms");
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_gemm_swizzled_accuracy_case(
    backend: &RocmBackend,
    fn_gemm_swiz: FunctionHandle,
    fn_reduce: FunctionHandle,
    stream: StreamHandle,
    m: usize,
    n: usize,
    k: usize,
    split_k: usize,
) -> Result<(), String> {
    let tensor_scale: f32 = 0.5;

    let mut rng = Rng::new(0x1201_cafe_babe ^ (k as u64));
    let h_x: Vec<u16> = (0..m * k)
        .map(|_| f32_to_bf16(rng.next_f32_signed() * 0.5))
        .collect();
    let h_w: Vec<u8> = (0..n * (k / 2))
        .map(|_| (rng.next_u64() & 0xff) as u8)
        .collect();
    let h_scale: Vec<u8> = (0..n * (k / 16))
        .map(|_| {
            let r = rng.next_u64();
            let exp = (5 + (r % 4)) as u8;
            let man = ((r >> 3) & 7) as u8;
            (exp << 3) | man
        })
        .collect();

    let mut cpu_ref = vec![0.0f32; m * n];
    for row in 0..m {
        for col in 0..n {
            let mut acc = 0.0f32;
            for kt in 0..(k / 16) {
                let blk_scale = decode_fp8_e4m3(h_scale[col * (k / 16) + kt]) * tensor_scale;
                for sub in 0..8 {
                    let byte = h_w[col * (k / 2) + kt * 8 + sub];
                    let w0 = bf16_to_f32(f32_to_bf16(decode_nvfp4_e2m1(byte & 0x0f) * blk_scale));
                    let w1 = bf16_to_f32(f32_to_bf16(decode_nvfp4_e2m1(byte >> 4) * blk_scale));
                    let x0 = bf16_to_f32(h_x[row * k + kt * 16 + sub * 2]);
                    let x1 = bf16_to_f32(h_x[row * k + kt * 16 + sub * 2 + 1]);
                    acc += x0 * w0 + x1 * w1;
                }
            }
            cpu_ref[row * n + col] = acc;
        }
    }

    let (h_w_swiz, h_scale_swiz) = swizzle_nvfp4_for_gfx1201(&h_w, &h_scale, n, k);

    let d_x = DeviceBuf::alloc(backend, h_x.len() * 2)?;
    let d_w = DeviceBuf::alloc(backend, h_w_swiz.len() * 4)?;
    let d_scale = DeviceBuf::alloc(backend, h_scale_swiz.len() * 4)?;
    let d_y_partial = DeviceBuf::alloc(backend, split_k * m * n * 4)?;
    let d_y_out = DeviceBuf::alloc(backend, m * n * 2)?;

    d_x.upload_slice(&h_x, stream)?;
    d_w.upload_slice(&h_w_swiz, stream)?;
    d_scale.upload_slice(&h_scale_swiz, stream)?;

    launch_w4a16_splitk(
        backend,
        fn_gemm_swiz,
        fn_reduce,
        stream,
        d_x.ptr,
        d_w.ptr,
        d_scale.ptr,
        d_y_partial.ptr,
        d_y_out.ptr,
        tensor_scale,
        m as i32,
        n as i32,
        k as i32,
        split_k as i32,
    )?;

    let mut h_out = vec![0u16; m * n];
    d_y_out.download_slice(&mut h_out, stream)?;
    backend.stream_sync(stream)?;

    let (nonzero, _, _) = check_bf16_finite_nonzero(&h_out, "gemm_swiz_accuracy")?;

    let mut max_abs_err = 0.0f32;
    let mut max_rel_err = 0.0f32;
    for i in 0..(m * n) {
        let gpu_v = bf16_to_f32(h_out[i]);
        let ref_v = cpu_ref[i];
        let abs_err = (gpu_v - ref_v).abs();
        let rel_err = abs_err / ref_v.abs().max(1e-3);
        if abs_err > max_abs_err {
            max_abs_err = abs_err;
        }
        if rel_err > max_rel_err {
            max_rel_err = rel_err;
        }
    }

    if max_abs_err > 0.01 && max_rel_err > 0.004 {
        return Err(format!(
            "GEMM swizzled accuracy mismatch (M={m}, N={n}, K={k}, SK={split_k}): max_abs_err={max_abs_err:.5}, max_rel_err={max_rel_err:.5}"
        ));
    }

    println!(
        "[PASS] GEMM swizzled accuracy (M={m}, N={n}, K={k}, SK={split_k}): nonzero={nonzero}/{}, max_abs_err={max_abs_err:.5}, max_rel_err={max_rel_err:.5}",
        m * n
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_gemm_swiz_bench(
    backend: &RocmBackend,
    fn_gemm_swiz: FunctionHandle,
    fn_reduce: FunctionHandle,
    stream: StreamHandle,
    label: &str,
    m: usize,
    n: usize,
    k: usize,
    split_k: usize,
) -> Result<(), String> {
    let mut rng = Rng::new(0x55aa_0001 ^ (n as u64) ^ ((k as u64) << 16));
    let h_x: Vec<u16> = (0..m * k)
        .map(|_| f32_to_bf16(rng.next_f32_signed() * 0.25))
        .collect();
    let h_w: Vec<u8> = (0..n * (k / 2))
        .map(|i| ((i.wrapping_mul(37) ^ (i >> 3)) & 0xff) as u8)
        .collect();
    let h_scale: Vec<u8> = vec![0x38; n * (k / 16)]; // 1.0 in FP8 E4M3FN

    let (h_w_swiz, h_scale_swiz) = swizzle_nvfp4_for_gfx1201(&h_w, &h_scale, n, k);
    let d_x = DeviceBuf::alloc(backend, h_x.len() * 2)?;
    let d_w = DeviceBuf::alloc(backend, h_w_swiz.len() * 4)?;
    let d_scale = DeviceBuf::alloc(backend, h_scale_swiz.len() * 4)?;
    let d_y_partial = DeviceBuf::alloc(backend, split_k * m * n * 4)?;
    let d_y_out = DeviceBuf::alloc(backend, m * n * 2)?;

    d_x.upload_slice(&h_x, stream)?;
    d_w.upload_slice(&h_w_swiz, stream)?;
    d_scale.upload_slice(&h_scale_swiz, stream)?;
    backend.stream_sync(stream)?;

    for _ in 0..BENCH_WARMUP_ITERS {
        launch_w4a16_splitk(
            backend,
            fn_gemm_swiz,
            fn_reduce,
            stream,
            d_x.ptr,
            d_w.ptr,
            d_scale.ptr,
            d_y_partial.ptr,
            d_y_out.ptr,
            0.125,
            m as i32,
            n as i32,
            k as i32,
            split_k as i32,
        )?;
    }
    backend.stream_sync(stream)?;

    let ev = EventPair::new(backend)?;
    backend.record_event(ev.start, stream)?;
    for _ in 0..BENCH_TIMED_ITERS {
        launch_w4a16_splitk(
            backend,
            fn_gemm_swiz,
            fn_reduce,
            stream,
            d_x.ptr,
            d_w.ptr,
            d_scale.ptr,
            d_y_partial.ptr,
            d_y_out.ptr,
            0.125,
            m as i32,
            n as i32,
            k as i32,
            split_k as i32,
        )?;
    }
    backend.record_event(ev.stop, stream)?;
    let total_ms = ev.elapsed_ms()?;
    let avg_ms = total_ms as f64 / (BENCH_TIMED_ITERS as f64);

    let ev_gemm = EventPair::new(backend)?;
    backend.record_event(ev_gemm.start, stream)?;
    for _ in 0..BENCH_TIMED_ITERS {
        launch_w4a16_gemm_only(
            backend,
            fn_gemm_swiz,
            stream,
            d_x.ptr,
            d_w.ptr,
            d_scale.ptr,
            d_y_partial.ptr,
            0.125,
            m as i32,
            n as i32,
            k as i32,
            split_k as i32,
        )?;
    }
    backend.record_event(ev_gemm.stop, stream)?;
    let gemm_only_ms = ev_gemm.elapsed_ms()? as f64 / (BENCH_TIMED_ITERS as f64);

    let mut h_out = vec![0u16; m * n];
    d_y_out.download_slice(&mut h_out, stream)?;
    backend.stream_sync(stream)?;
    let (nonzero, min_v, max_v) = check_bf16_finite_nonzero(&h_out, label)?;

    let eff_bytes = (m * k * 2 + n * (k / 2) + n * (k / 16) + m * n * 2) as f64;
    let gb_s = eff_bytes / (avg_ms * 1e6);
    let gemm_gb_s = eff_bytes / (gemm_only_ms * 1e6);
    let flops = 2.0 * (m as f64) * (n as f64) * (k as f64);
    let tflops = flops / (avg_ms * 1e9);

    println!(
        "[BENCH] {label} (M={m}, N={n}, K={k}, SK={split_k}): total={avg_ms:.3} ms ({gb_s:.1} GB/s, {tflops:.2} TFLOP/s) | gemm_only={gemm_only_ms:.3} ms ({gemm_gb_s:.1} GB/s) | nonzero={nonzero}/{}, range=[{min_v:.3}, {max_v:.3}]",
        m * n
    );
    Ok(())
}

fn run_fa2_accuracy_test(
    backend: &RocmBackend,
    fn_fa2: FunctionHandle,
    stream: StreamHandle,
) -> Result<(), String> {
    let seq_len: usize = 96;
    let num_q_heads: usize = 4;
    let num_kv_heads: usize = 2;
    let head_dim: usize = 128;
    let scale: f32 = 1.0 / (head_dim as f32).sqrt();

    let mut rng = Rng::new(0xfa20_0096_1201);
    let q_elems = seq_len * num_q_heads * head_dim;
    let kv_elems = seq_len * num_kv_heads * head_dim;

    let h_q: Vec<u16> = (0..q_elems)
        .map(|_| f32_to_bf16(rng.next_f32_signed() * 0.5))
        .collect();
    let h_k: Vec<u16> = (0..kv_elems)
        .map(|_| f32_to_bf16(rng.next_f32_signed() * 0.5))
        .collect();
    let h_v: Vec<u16> = (0..kv_elems)
        .map(|_| f32_to_bf16(rng.next_f32_signed() * 0.5))
        .collect();
    let h_gate: Vec<u16> = (0..q_elems)
        .map(|_| f32_to_bf16(rng.next_f32_signed() * 1.5))
        .collect();

    let mut cpu_ref = vec![0.0f32; q_elems];
    for qh in 0..num_q_heads {
        let kvh = (qh * num_kv_heads) / num_q_heads;
        for q_pos in 0..seq_len {
            let q_base = (q_pos * num_q_heads + qh) * head_dim;
            let mut scores = vec![0.0f32; q_pos + 1];
            let mut max_s = f32::NEG_INFINITY;
            for kv_pos in 0..=q_pos {
                let k_base = (kv_pos * num_kv_heads + kvh) * head_dim;
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    dot += bf16_to_f32(h_q[q_base + d]) * bf16_to_f32(h_k[k_base + d]);
                }
                let s = dot * scale;
                scores[kv_pos] = s;
                if s > max_s {
                    max_s = s;
                }
            }
            let mut sum_p = 0.0f32;
            for s in &mut scores {
                let p = (*s - max_s).exp();
                *s = p;
                sum_p += p;
            }
            let inv_l = 1.0f32 / sum_p;
            for d in 0..head_dim {
                let mut acc = 0.0f32;
                for (kv_pos, &p) in scores.iter().enumerate() {
                    let v_base = (kv_pos * num_kv_heads + kvh) * head_dim;
                    acc += p * bf16_to_f32(h_v[v_base + d]);
                }
                let g = bf16_to_f32(h_gate[q_base + d]);
                let sig_g = 1.0f32 / (1.0f32 + (-g).exp());
                cpu_ref[q_base + d] = (acc * inv_l) * sig_g;
            }
        }
    }

    let d_q = DeviceBuf::alloc(backend, q_elems * 2)?;
    let d_k = DeviceBuf::alloc(backend, kv_elems * 2)?;
    let d_v = DeviceBuf::alloc(backend, kv_elems * 2)?;
    let d_gate = DeviceBuf::alloc(backend, q_elems * 2)?;
    let d_o = DeviceBuf::alloc(backend, q_elems * 2)?;

    d_q.upload_slice(&h_q, stream)?;
    d_k.upload_slice(&h_k, stream)?;
    d_v.upload_slice(&h_v, stream)?;
    d_gate.upload_slice(&h_gate, stream)?;

    let cfg = LaunchConfig {
        grid: [seq_len.div_ceil(64) as u32, num_q_heads as u32, 1],
        block: [128, 1, 1],
        shared_mem_bytes: 0,
    };
    let mut p_q = d_q.ptr;
    let mut p_k = d_k.ptr;
    let mut p_v = d_v.ptr;
    let mut p_gate = d_gate.ptr;
    let mut p_o = d_o.ptr;
    let mut s = seq_len as i32;
    let mut hq = num_q_heads as i32;
    let mut hkv = num_kv_heads as i32;
    let mut sc = scale;
    let mut params: [*mut c_void; 9] = [
        &mut p_q as *mut DevicePtr as *mut c_void,
        &mut p_k as *mut DevicePtr as *mut c_void,
        &mut p_v as *mut DevicePtr as *mut c_void,
        &mut p_gate as *mut DevicePtr as *mut c_void,
        &mut p_o as *mut DevicePtr as *mut c_void,
        &mut s as *mut i32 as *mut c_void,
        &mut hq as *mut i32 as *mut c_void,
        &mut hkv as *mut i32 as *mut c_void,
        &mut sc as *mut f32 as *mut c_void,
    ];
    unsafe {
        backend.launch_kernel(fn_fa2, cfg, stream, &mut params)?;
    }

    let mut h_o = vec![0u16; q_elems];
    d_o.download_slice(&mut h_o, stream)?;
    backend.stream_sync(stream)?;

    let (nonzero, _, _) = check_bf16_finite_nonzero(&h_o, "fa2_accuracy_96")?;

    let mut max_abs_err = 0.0f32;
    let mut max_rel_err = 0.0f32;
    for i in 0..q_elems {
        let gpu_v = bf16_to_f32(h_o[i]);
        let ref_v = cpu_ref[i];
        let abs_err = (gpu_v - ref_v).abs();
        let rel_err = abs_err / ref_v.abs().max(1e-2);
        if abs_err > max_abs_err {
            max_abs_err = abs_err;
        }
        if rel_err > max_rel_err {
            max_rel_err = rel_err;
        }
    }

    if max_abs_err > 0.02 {
        return Err(format!(
            "FA2 accuracy mismatch (S={seq_len}, H_q={num_q_heads}, H_kv={num_kv_heads}): max_abs_err={max_abs_err:.5}, max_rel_err={max_rel_err:.5}"
        ));
    }

    println!(
        "[PASS] FA2 accuracy (S={seq_len}, H_q={num_q_heads}, H_kv={num_kv_heads}, D={head_dim}): nonzero={nonzero}/{q_elems}, max_abs_err={max_abs_err:.5}, max_rel_err={max_rel_err:.5}"
    );
    Ok(())
}

fn run_fa2_bench(
    backend: &RocmBackend,
    fn_fa2: FunctionHandle,
    stream: StreamHandle,
    seq_len: usize,
) -> Result<(), String> {
    let num_q_heads: usize = 32;
    let num_kv_heads: usize = 2;
    let head_dim: usize = 128;
    let scale: f32 = 1.0 / (head_dim as f32).sqrt();

    let mut rng = Rng::new(0xfa20_2048_1201 ^ (seq_len as u64));
    let q_elems = seq_len * num_q_heads * head_dim;
    let kv_elems = seq_len * num_kv_heads * head_dim;

    let h_q: Vec<u16> = (0..q_elems)
        .map(|_| f32_to_bf16(rng.next_f32_signed() * 0.25))
        .collect();
    let h_k: Vec<u16> = (0..kv_elems)
        .map(|_| f32_to_bf16(rng.next_f32_signed() * 0.25))
        .collect();
    let h_v: Vec<u16> = (0..kv_elems)
        .map(|_| f32_to_bf16(rng.next_f32_signed() * 0.25))
        .collect();
    let h_gate: Vec<u16> = vec![f32_to_bf16(1.0); q_elems];

    let d_q = DeviceBuf::alloc(backend, q_elems * 2)?;
    let d_k = DeviceBuf::alloc(backend, kv_elems * 2)?;
    let d_v = DeviceBuf::alloc(backend, kv_elems * 2)?;
    let d_gate = DeviceBuf::alloc(backend, q_elems * 2)?;
    let d_o = DeviceBuf::alloc(backend, q_elems * 2)?;

    d_q.upload_slice(&h_q, stream)?;
    d_k.upload_slice(&h_k, stream)?;
    d_v.upload_slice(&h_v, stream)?;
    d_gate.upload_slice(&h_gate, stream)?;
    backend.stream_sync(stream)?;

    let cfg = LaunchConfig {
        grid: [seq_len.div_ceil(64) as u32, num_q_heads as u32, 1],
        block: [128, 1, 1],
        shared_mem_bytes: 0,
    };

    let launch_once = || -> Result<(), String> {
        let mut p_q = d_q.ptr;
        let mut p_k = d_k.ptr;
        let mut p_v = d_v.ptr;
        let mut p_gate = d_gate.ptr;
        let mut p_o = d_o.ptr;
        let mut s = seq_len as i32;
        let mut hq = num_q_heads as i32;
        let mut hkv = num_kv_heads as i32;
        let mut sc = scale;
        let mut params: [*mut c_void; 9] = [
            &mut p_q as *mut DevicePtr as *mut c_void,
            &mut p_k as *mut DevicePtr as *mut c_void,
            &mut p_v as *mut DevicePtr as *mut c_void,
            &mut p_gate as *mut DevicePtr as *mut c_void,
            &mut p_o as *mut DevicePtr as *mut c_void,
            &mut s as *mut i32 as *mut c_void,
            &mut hq as *mut i32 as *mut c_void,
            &mut hkv as *mut i32 as *mut c_void,
            &mut sc as *mut f32 as *mut c_void,
        ];
        unsafe { backend.launch_kernel(fn_fa2, cfg, stream, &mut params) }
    };

    for _ in 0..BENCH_WARMUP_ITERS {
        launch_once()?;
    }
    backend.stream_sync(stream)?;

    let ev = EventPair::new(backend)?;
    backend.record_event(ev.start, stream)?;
    for _ in 0..BENCH_TIMED_ITERS {
        launch_once()?;
    }
    backend.record_event(ev.stop, stream)?;
    let total_ms = ev.elapsed_ms()?;
    let avg_ms = total_ms as f64 / (BENCH_TIMED_ITERS as f64);

    let mut h_o = vec![0u16; q_elems];
    d_o.download_slice(&mut h_o, stream)?;
    backend.stream_sync(stream)?;
    let (nonzero, min_v, max_v) = check_bf16_finite_nonzero(&h_o, "fa2_prefill")?;

    let flops =
        2.0 * (num_q_heads as f64) * (seq_len as f64) * (seq_len as f64) * (head_dim as f64);
    let tflops = flops / (avg_ms * 1e9);

    println!(
        "[BENCH] FA2 Causal GQA Gated Prefill (S={seq_len}, H_q={num_q_heads}, H_kv={num_kv_heads}, D={head_dim}): {avg_ms:.3} ms | {tflops:.2} TFLOP/s | nonzero={nonzero}/{q_elems}, range=[{min_v:.3}, {max_v:.3}]"
    );
    Ok(())
}

fn run_dflash2_verify_bench(
    backend: &RocmBackend,
    fn_verify: FunctionHandle,
    stream: StreamHandle,
) -> Result<(), String> {
    let rows: usize = 16;
    let vocab_size: usize = 202_048;
    let temp: f32 = 0.8;
    let inv_temp: f32 = 1.0 / temp;
    let top_p: f32 = 0.9;
    let min_p: f32 = 0.05;

    let mut rng = Rng::new(0xd41a_5402_0016);
    let mut h_logits = vec![f32_to_bf16(-2.0); rows * vocab_size];
    let mut h_draft_ids = vec![0i32; rows];
    for r in 0..rows {
        let peak_id = (r * 12_347 + 42) % vocab_size;
        h_logits[r * vocab_size + peak_id] = f32_to_bf16(6.0);
        h_logits[r * vocab_size + ((peak_id + 1) % vocab_size)] = f32_to_bf16(4.5);
        h_logits[r * vocab_size + ((peak_id + 7) % vocab_size)] = f32_to_bf16(3.0);
        h_draft_ids[r] = if r % 2 == 0 {
            peak_id as i32
        } else {
            ((peak_id + 1) % vocab_size) as i32
        };
    }

    let h_u_accept: Vec<f32> = (0..rows)
        .map(|_| ((rng.next_u64() >> 40) as f32) / ((1u32 << 24) as f32))
        .collect();
    let h_u_sample: Vec<f32> = vec![0.5; rows];
    let h_inv_temp: Vec<f32> = vec![inv_temp; rows];
    let h_min_p: Vec<f32> = vec![min_p; rows];
    let h_top_p: Vec<f32> = vec![top_p; rows];
    let h_top_k: Vec<i32> = vec![0; rows];

    let d_logits = DeviceBuf::alloc(backend, h_logits.len() * 2)?;
    let d_draft_ids = DeviceBuf::alloc(backend, rows * 4)?;
    let d_u_accept = DeviceBuf::alloc(backend, rows * 4)?;
    let d_u_sample = DeviceBuf::alloc(backend, rows * 4)?;
    let d_inv_temp = DeviceBuf::alloc(backend, rows * 4)?;
    let d_min_p = DeviceBuf::alloc(backend, rows * 4)?;
    let d_top_p = DeviceBuf::alloc(backend, rows * 4)?;
    let d_top_k = DeviceBuf::alloc(backend, rows * 4)?;
    let d_out_accepted = DeviceBuf::alloc(backend, rows * 4)?;
    let d_out_token = DeviceBuf::alloc(backend, rows * 4)?;
    let d_out_fallback = DeviceBuf::alloc(backend, rows * 4)?;

    d_logits.upload_slice(&h_logits, stream)?;
    d_draft_ids.upload_slice(&h_draft_ids, stream)?;
    d_u_accept.upload_slice(&h_u_accept, stream)?;
    d_u_sample.upload_slice(&h_u_sample, stream)?;
    d_inv_temp.upload_slice(&h_inv_temp, stream)?;
    d_min_p.upload_slice(&h_min_p, stream)?;
    d_top_p.upload_slice(&h_top_p, stream)?;
    d_top_k.upload_slice(&h_top_k, stream)?;
    backend.stream_sync(stream)?;

    let cfg = LaunchConfig::new_1d(rows as u32, 256, 0);
    let launch_once = || -> Result<(), String> {
        let mut p_logits = d_logits.ptr;
        let mut p_draft = d_draft_ids.ptr;
        let mut p_ua = d_u_accept.ptr;
        let mut p_us = d_u_sample.ptr;
        let mut p_it = d_inv_temp.ptr;
        let mut p_mp = d_min_p.ptr;
        let mut p_tp = d_top_p.ptr;
        let mut p_tk = d_top_k.ptr;
        let mut p_oa = d_out_accepted.ptr;
        let mut p_ot = d_out_token.ptr;
        let mut p_of = d_out_fallback.ptr;
        let mut v = vocab_size as i32;
        let mut params: [*mut c_void; 12] = [
            &mut p_logits as *mut DevicePtr as *mut c_void,
            &mut p_draft as *mut DevicePtr as *mut c_void,
            &mut p_ua as *mut DevicePtr as *mut c_void,
            &mut p_us as *mut DevicePtr as *mut c_void,
            &mut p_it as *mut DevicePtr as *mut c_void,
            &mut p_mp as *mut DevicePtr as *mut c_void,
            &mut p_tp as *mut DevicePtr as *mut c_void,
            &mut p_tk as *mut DevicePtr as *mut c_void,
            &mut p_oa as *mut DevicePtr as *mut c_void,
            &mut p_ot as *mut DevicePtr as *mut c_void,
            &mut p_of as *mut DevicePtr as *mut c_void,
            &mut v as *mut i32 as *mut c_void,
        ];
        unsafe { backend.launch_kernel(fn_verify, cfg, stream, &mut params) }
    };

    launch_once()?;
    let mut acc_run1 = vec![0i32; rows];
    let mut tok_run1 = vec![0i32; rows];
    let mut fb_run1 = vec![0i32; rows];
    d_out_accepted.download_slice(&mut acc_run1, stream)?;
    d_out_token.download_slice(&mut tok_run1, stream)?;
    d_out_fallback.download_slice(&mut fb_run1, stream)?;
    backend.stream_sync(stream)?;

    for r in 0..rows {
        if fb_run1[r] != 0 {
            return Err(format!(
                "dflash2_sample_verify: row {r} triggered fallback={}",
                fb_run1[r]
            ));
        }
        if tok_run1[r] < 0 || (tok_run1[r] as usize) >= vocab_size {
            return Err(format!(
                "dflash2_sample_verify: row {r} out-of-range token {}",
                tok_run1[r]
            ));
        }
    }

    launch_once()?;
    let mut acc_run2 = vec![0i32; rows];
    let mut tok_run2 = vec![0i32; rows];
    d_out_accepted.download_slice(&mut acc_run2, stream)?;
    d_out_token.download_slice(&mut tok_run2, stream)?;
    backend.stream_sync(stream)?;
    if acc_run1 != acc_run2 || tok_run1 != tok_run2 {
        return Err("dflash2_sample_verify: non-deterministic outputs across runs".to_string());
    }

    for _ in 0..BENCH_WARMUP_ITERS {
        launch_once()?;
    }
    backend.stream_sync(stream)?;

    let ev = EventPair::new(backend)?;
    backend.record_event(ev.start, stream)?;
    for _ in 0..BENCH_TIMED_ITERS {
        launch_once()?;
    }
    backend.record_event(ev.stop, stream)?;
    let total_ms = ev.elapsed_ms()?;
    let avg_us = (total_ms as f64 * 1000.0) / (BENCH_TIMED_ITERS as f64);
    let accepted_cnt: i32 = acc_run1.iter().sum();

    println!(
        "[BENCH] DFlash-2 Verify ({rows} rows, V={vocab_size}, T={temp}, top_p={top_p}): {avg_us:.1} us/round | fallback=0/{rows} | accepted={accepted_cnt}/{rows} | deterministic=OK"
    );
    Ok(())
}

fn run_hip_graph_smoke_test(
    backend: &RocmBackend,
    fn_gemm: FunctionHandle,
    fn_reduce: FunctionHandle,
    stream: StreamHandle,
) -> Result<(), String> {
    let m: usize = 16;
    let n: usize = 256;
    let k: usize = 512;
    let split_k: usize = 2;

    let h_x = vec![f32_to_bf16(0.25); m * k];
    let h_w = vec![0x22u8; n * (k / 2)];
    let h_scale = vec![0x38u8; n * (k / 16)];

    let d_x = DeviceBuf::alloc(backend, h_x.len() * 2)?;
    let d_w = DeviceBuf::alloc(backend, h_w.len())?;
    let d_scale = DeviceBuf::alloc(backend, h_scale.len())?;
    let d_y_partial = DeviceBuf::alloc(backend, split_k * m * n * 4)?;
    let d_y_out = DeviceBuf::alloc(backend, m * n * 2)?;

    d_x.upload_slice(&h_x, stream)?;
    d_w.upload_slice(&h_w, stream)?;
    d_scale.upload_slice(&h_scale, stream)?;
    backend.stream_sync(stream)?;

    launch_w4a16_splitk(
        backend,
        fn_gemm,
        fn_reduce,
        stream,
        d_x.ptr,
        d_w.ptr,
        d_scale.ptr,
        d_y_partial.ptr,
        d_y_out.ptr,
        1.0,
        m as i32,
        n as i32,
        k as i32,
        split_k as i32,
    )?;
    let mut eager_out = vec![0u16; m * n];
    d_y_out.download_slice(&mut eager_out, stream)?;
    backend.stream_sync(stream)?;

    backend.memset_async(d_y_partial.ptr, 0, split_k * m * n * 4, stream)?;
    backend.memset_async(d_y_out.ptr, 0, m * n * 2, stream)?;
    backend.stream_sync(stream)?;

    backend.begin_capture(stream)?;
    launch_w4a16_splitk(
        backend,
        fn_gemm,
        fn_reduce,
        stream,
        d_x.ptr,
        d_w.ptr,
        d_scale.ptr,
        d_y_partial.ptr,
        d_y_out.ptr,
        1.0,
        m as i32,
        n as i32,
        k as i32,
        split_k as i32,
    )?;
    let graph = CapturedGraph::end_capture(backend, stream)?;

    graph.launch(stream)?;
    let mut graph_out = vec![0u16; m * n];
    d_y_out.download_slice(&mut graph_out, stream)?;
    backend.stream_sync(stream)?;

    let (nonzero, _, _) = check_bf16_finite_nonzero(&graph_out, "hip_graph_smoke")?;
    if eager_out != graph_out {
        return Err("HIP Graph replay output diverged from eager launch".to_string());
    }

    println!(
        "[PASS] HIP Graph capture & replay (M={m}, N={n}, K={k}, SK={split_k}): bitwise-exact match with eager launch (nonzero={nonzero}/{})",
        m * n
    );
    Ok(())
}

/// Run the live AMD ROCm (`gfx1201`) kernel verification and benchmark suite.
pub fn run_rocm_bench(device_id: i32, hsaco_override: Option<&Path>) -> Result<(), String> {
    let backend = RocmBackend::new(device_id)?;
    let info = backend.device_info();
    println!("=== AMD ROCm Live Hardware Benchmark (gfx1201) ===");
    println!("  device_id   : {device_id}");
    println!("  device_name : {}", info.device_name);
    println!("  arch_name   : {}", info.arch_name);
    println!(
        "  vram_bytes  : {} ({:.2} GiB)",
        info.vram_bytes,
        info.vram_gib()
    );
    println!("  wave_size   : {}", info.wave_size);

    let embedded = validate_rocm_device_for_30b_nvfp4(info)?;
    println!(
        "  30B NVFP4   : VALIDATED (target_arch={}, wave_size={})",
        embedded.target_arch, embedded.wave_size
    );

    let (hsaco_source, hsaco_bytes) = if let Some(path) = hsaco_override {
        (path.display().to_string(), read_hsaco_file(path)?)
    } else if let Ok(env_path) = std::env::var("MUSE_HSACO_PATH") {
        let trimmed = env_path.trim().to_string();
        if !trimmed.is_empty() {
            (
                format!("MUSE_HSACO_PATH={trimmed}"),
                read_hsaco_file(Path::new(&trimmed))?,
            )
        } else {
            (
                format!("embedded {}", embedded.asset_name),
                load_embedded_gfx1201_hsaco(&info.arch_name)?,
            )
        }
    } else {
        (
            format!("embedded {}", embedded.asset_name),
            load_embedded_gfx1201_hsaco(&info.arch_name)?,
        )
    };
    println!(
        "  hsaco       : {hsaco_source} ({} bytes decompressed)",
        hsaco_bytes.len()
    );

    let module: ModuleHandle = backend.module_load_data(&hsaco_bytes)?;
    let stream = backend.create_stream()?;

    let res = (|| -> Result<(), String> {
        let mut funcs = Vec::with_capacity(GFX1201_KERNEL_NAMES.len());
        for &name in &GFX1201_KERNEL_NAMES {
            let f = backend.module_get_function(module, name)?;
            funcs.push((name, f));
        }
        println!(
            "  kernels     : resolved all {}/{} symbols OK",
            funcs.len(),
            GFX1201_KERNEL_NAMES.len()
        );

        let fn_gemm = funcs[0].1;
        let fn_gemm_swiz = funcs[1].1;
        let fn_reduce = funcs[2].1;
        let fn_fa2 = funcs[3].1;
        let fn_verify = funcs[7].1;

        warmup_gpu_clocks(&backend, fn_gemm, fn_reduce, stream)?;
        run_gemm_swizzled_accuracy_case(&backend, fn_gemm_swiz, fn_reduce, stream, 16, 64, 128, 2)?;
        run_gemm_swizzled_accuracy_case(&backend, fn_gemm_swiz, fn_reduce, stream, 16, 64, 512, 2)?;
        run_gemm_swiz_bench(
            &backend,
            fn_gemm_swiz,
            fn_reduce,
            stream,
            "o_proj_swiz",
            16,
            4096,
            6656,
            4,
        )?;
        run_gemm_swiz_bench(
            &backend,
            fn_gemm_swiz,
            fn_reduce,
            stream,
            "mlp_down_swiz",
            16,
            6656,
            19968,
            16,
        )?;
        run_fa2_accuracy_test(&backend, fn_fa2, stream)?;
        run_fa2_bench(&backend, fn_fa2, stream, 2048)?;
        run_fa2_bench(&backend, fn_fa2, stream, 8192)?;
        run_dflash2_verify_bench(&backend, fn_verify, stream)?;
        run_hip_graph_smoke_test(&backend, fn_gemm, fn_reduce, stream)?;
        Ok(())
    })();

    let _ = backend.destroy_stream(stream);
    let _ = backend.module_unload(module);

    if res.is_ok() {
        println!("=== ALL R9700 LIVE BENCHMARK CHECKS PASSED ===");
    }
    res
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1024 * 1024 * 1024;

    #[test]
    fn test_backend_kind_parse_auto_cuda_rocm() {
        assert_eq!(BackendKind::parse("auto").unwrap(), BackendKind::Auto);
        assert_eq!(BackendKind::parse("cuda").unwrap(), BackendKind::Cuda);
        assert_eq!(BackendKind::parse("rocm").unwrap(), BackendKind::Rocm);
        assert!(BackendKind::parse("metal").is_err());
    }

    #[test]
    fn test_resolve_embedded_hsaco_gfx1201_and_variants() {
        let exact = resolve_embedded_hsaco("gfx1201").unwrap();
        assert_eq!(exact.target_arch, "gfx1201");
        assert_eq!(exact.asset_name, "muse_gfx1201.hsaco.xz");
        assert_eq!(exact.wave_size, 32);

        let with_features = resolve_embedded_hsaco("gfx1201:sramecc-:xnack-").unwrap();
        assert_eq!(with_features.target_arch, "gfx1201");
        assert_eq!(with_features.asset_name, "muse_gfx1201.hsaco.xz");

        let unsupported = resolve_embedded_hsaco("gfx1100:sramecc-:xnack-").unwrap_err();
        assert!(unsupported.contains("gfx1100"));
        assert!(unsupported.contains("gfx1201"));

        let empty = resolve_embedded_hsaco("").unwrap_err();
        assert!(empty.contains("empty gcnArchName"));
    }

    #[test]
    fn test_embedded_gfx1201_hsaco_decompresses_to_valid_elf() {
        assert!(
            !EMBEDDED_GFX1201_HSACO_XZ.is_empty(),
            "embedded muse_gfx1201.hsaco.xz must be non-empty"
        );
        let bytes = decompress_xz_hsaco(EMBEDDED_GFX1201_HSACO_XZ, EMBEDDED_HSACO_GFX1201_NAME)
            .expect("embedded muse_gfx1201.hsaco.xz should decompress via lzma_rs");
        let is_raw_elf = bytes.starts_with(b"\x7fELF");
        let is_clang_offload_bundle = bytes.starts_with(b"__CLANG_OFFLOAD_BUNDLE__")
            && bytes.windows(4).any(|w| w == b"\x7fELF");
        assert!(
            is_raw_elf || is_clang_offload_bundle,
            "decompressed HSACO must start with \\x7fELF or be a Clang offload bundle containing \\x7fELF"
        );
    }

    #[test]
    fn test_vram_sufficiency_r9700_pass_vs_rx9070xt_error() {
        let r9700 = DeviceInfo {
            vendor: GpuVendor::Amd,
            device_name: "AMD Radeon AI PRO R9700".to_string(),
            arch_name: "gfx1201:sramecc-:xnack-".to_string(),
            vram_bytes: 32 * GIB,
            l2_bytes: 8 * 1024 * 1024,
            wave_size: 32,
            supports_native_fp4: false,
        };
        let hsaco = validate_rocm_device_for_30b_nvfp4(&r9700).unwrap();
        assert_eq!(hsaco.target_arch, "gfx1201");

        assert!(validate_rocm_vram(20 * GIB, "20G Test GPU").is_ok());
        assert!(validate_rocm_vram(20 * GIB - 1, "Under-20G Test GPU").is_err());

        let rx9070xt = DeviceInfo {
            vendor: GpuVendor::Amd,
            device_name: "AMD Radeon RX 9070 XT".to_string(),
            arch_name: "gfx1201:sramecc-:xnack-".to_string(),
            vram_bytes: 16 * GIB,
            l2_bytes: 8 * 1024 * 1024,
            wave_size: 32,
            supports_native_fp4: false,
        };
        let err = validate_rocm_device_for_30b_nvfp4(&rx9070xt).unwrap_err();
        assert!(err.contains("RX 9070 XT"));
        assert!(err.contains("16.0 GiB"));
        assert!(err.contains("20.0 GiB"));
        assert!(err.contains("R9700"));
    }

    #[test]
    fn test_graceful_error_and_none_when_libamdhip64_absent() {
        let missing = vec!["libamdhip64_nonexistent_unit_test_sentinel.so".to_string()];
        let err = HipApi::load_from_candidates(&missing)
            .err()
            .expect("missing libamdhip64 sentinel should return Err");
        assert!(err.contains("libamdhip64"));

        if !crate::gpu_backend::is_rocm_runtime_available() {
            assert!(try_load_hip_api().is_none());
            assert!(RocmBackend::new(0).is_err());
        }
    }

    #[test]
    fn test_extract_gcn_arch_from_prop_buf() {
        let mut buf = [0u8; 1024];
        let name = b"AMD Radeon AI PRO R9700\0";
        buf[..name.len()].copy_from_slice(name);
        let arch = b"gfx1201:sramecc-:xnack-\0";
        buf[512..512 + arch.len()].copy_from_slice(arch);

        assert_eq!(extract_cstr_prefix(&buf[..256]), "AMD Radeon AI PRO R9700");
        assert_eq!(
            extract_gcn_arch_from_prop_buf(&buf).as_deref(),
            Some("gfx1201:sramecc-:xnack-")
        );
    }

    #[test]
    fn test_rocm_library_candidates_order() {
        let candidates = rocm_library_candidates();
        assert_eq!(candidates[0], "libamdhip64.so");
        assert_eq!(candidates[1], "libamdhip64.so.6");
        assert!(candidates
            .iter()
            .any(|p| p == "/opt/rocm/lib/libamdhip64.so"));
    }
}
