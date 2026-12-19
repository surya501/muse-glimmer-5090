#![allow(non_camel_case_types, non_snake_case, dead_code)]

use anyhow::{anyhow, bail, Result};
use libloading::Library;
use std::env;
use std::ffi::{c_char, c_int, c_uint, c_void, CStr};
use std::ptr;
use std::sync::{Arc, OnceLock};

pub type CUresult = c_int;
pub type CUdevice = c_int;
pub type CUmodule = *mut c_void;
pub type CUfunction = *mut c_void;
pub type CUstream = *mut c_void;

pub type cudaError_t = c_int;
pub type cudaStream_t = *mut c_void;
pub type cudaEvent_t = *mut c_void;
pub type cudaGraph_t = *mut c_void;
pub type cudaGraphExec_t = *mut c_void;

pub type cublasStatus_t = c_int;
pub type cublasHandle_t = *mut c_void;
pub type cublasLtHandle_t = *mut c_void;
pub type cublasLtMatmulDesc_t = *mut c_void;
pub type cublasLtMatrixLayout_t = *mut c_void;
pub type cublasLtMatmulPreference_t = *mut c_void;

// Verified against CUDA 12.8+ / 13.5 headers
pub const CUDA_SUCCESS: CUresult = 0;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;

pub const CUDA_RT_SUCCESS: cudaError_t = 0;
pub const CUDA_MEMCPY_HOST_TO_DEVICE: c_int = 1;
pub const CUDA_MEMCPY_DEVICE_TO_HOST: c_int = 2;
pub const CUDA_MEMCPY_DEVICE_TO_DEVICE: c_int = 3;
pub const CUDA_STREAM_CAPTURE_MODE_THREAD_LOCAL: c_int = 1;
pub const CUDA_HOST_ALLOC_DEFAULT: c_uint = 0;
pub const CUDA_STREAM_NON_BLOCKING: c_uint = 1;
pub const CUDA_EVENT_DISABLE_TIMING: c_uint = 2;

pub const CUBLAS_STATUS_SUCCESS: cublasStatus_t = 0;
pub const CUBLAS_OP_N: c_int = 0;
pub const CUBLAS_OP_T: c_int = 1;
pub const CUBLAS_COMPUTE_32F: c_int = 68;
pub const CUBLAS_GEMM_DEFAULT_TENSOR_OP: c_int = 99;

pub const CUDA_R_32F: c_int = 0;
pub const CUDA_R_16BF: c_int = 14;
pub const CUDA_R_4F_E2M1: c_int = 33;

pub const CUBLASLT_MATMUL_DESC_TRANSA: c_int = 3;
pub const CUBLASLT_MATMUL_DESC_TRANSB: c_int = 4;
pub const CUBLASLT_MATMUL_DESC_A_SCALE_POINTER: c_int = 17;
pub const CUBLASLT_MATMUL_DESC_B_SCALE_POINTER: c_int = 18;
pub const CUBLASLT_MATMUL_DESC_A_SCALE_MODE: c_int = 31;
pub const CUBLASLT_MATMUL_DESC_B_SCALE_MODE: c_int = 32;
pub const CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3: c_int = 1;
pub const CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES: c_int = 1;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct cublasLtMatmulAlgo_t {
    pub data: [u64; 8],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct cublasLtMatmulHeuristicResult_t {
    pub algo: cublasLtMatmulAlgo_t,
    pub workspaceSize: usize,
    pub state: cublasStatus_t,
    pub wavesCount: f32,
    pub reserved: [c_int; 4],
}

struct CudaLibs {
    _cuda: &'static Library,
    _cudart: &'static Library,
    _cublas: &'static Library,
    _cublas_lt: &'static Library,

    cuInit: unsafe extern "C" fn(c_uint) -> CUresult,
    cuDriverGetVersion: unsafe extern "C" fn(*mut c_int) -> CUresult,
    cuDeviceGet: unsafe extern "C" fn(*mut CUdevice, c_int) -> CUresult,
    cuDeviceGetAttribute: unsafe extern "C" fn(*mut c_int, c_int, CUdevice) -> CUresult,
    cuDeviceTotalMem: unsafe extern "C" fn(*mut usize, CUdevice) -> CUresult,
    cuModuleLoadDataEx: unsafe extern "C" fn(
        *mut CUmodule,
        *const c_void,
        c_uint,
        *mut c_int,
        *mut *mut c_void,
    ) -> CUresult,
    cuModuleUnload: unsafe extern "C" fn(CUmodule) -> CUresult,
    cuModuleGetFunction: unsafe extern "C" fn(*mut CUfunction, CUmodule, *const c_char) -> CUresult,
    cuLaunchKernel: unsafe extern "C" fn(
        CUfunction,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        CUstream,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> CUresult,

    cudaSetDevice: unsafe extern "C" fn(c_int) -> cudaError_t,
    cudaGetErrorString: unsafe extern "C" fn(cudaError_t) -> *const c_char,
    cudaMalloc: unsafe extern "C" fn(*mut *mut c_void, usize) -> cudaError_t,
    cudaFree: unsafe extern "C" fn(*mut c_void) -> cudaError_t,
    cudaHostAlloc: unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> cudaError_t,
    cudaFreeHost: unsafe extern "C" fn(*mut c_void) -> cudaError_t,
    cudaMemset: unsafe extern "C" fn(*mut c_void, c_int, usize) -> cudaError_t,
    cudaMemcpy: unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int) -> cudaError_t,
    cudaMemcpyAsync:
        unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int, cudaStream_t) -> cudaError_t,
    cudaMemcpy2DAsync: unsafe extern "C" fn(
        *mut c_void,
        usize,
        *const c_void,
        usize,
        usize,
        usize,
        c_int,
        cudaStream_t,
    ) -> cudaError_t,
    cudaStreamCreate: unsafe extern "C" fn(*mut cudaStream_t) -> cudaError_t,
    cudaStreamCreateWithFlags: unsafe extern "C" fn(*mut cudaStream_t, c_uint) -> cudaError_t,
    cudaStreamDestroy: unsafe extern "C" fn(cudaStream_t) -> cudaError_t,
    cudaStreamSynchronize: unsafe extern "C" fn(cudaStream_t) -> cudaError_t,
    cudaStreamBeginCapture: unsafe extern "C" fn(cudaStream_t, c_int) -> cudaError_t,
    cudaStreamEndCapture: unsafe extern "C" fn(cudaStream_t, *mut cudaGraph_t) -> cudaError_t,
    cudaGraphInstantiateWithFlags:
        unsafe extern "C" fn(*mut cudaGraphExec_t, cudaGraph_t, u64) -> cudaError_t,
    cudaGraphLaunch: unsafe extern "C" fn(cudaGraphExec_t, cudaStream_t) -> cudaError_t,
    cudaGraphExecDestroy: unsafe extern "C" fn(cudaGraphExec_t) -> cudaError_t,
    cudaGraphDestroy: unsafe extern "C" fn(cudaGraph_t) -> cudaError_t,
    cudaEventCreate: unsafe extern "C" fn(*mut cudaEvent_t) -> cudaError_t,
    cudaEventCreateWithFlags: unsafe extern "C" fn(*mut cudaEvent_t, c_uint) -> cudaError_t,
    cudaEventDestroy: unsafe extern "C" fn(cudaEvent_t) -> cudaError_t,
    cudaEventRecord: unsafe extern "C" fn(cudaEvent_t, cudaStream_t) -> cudaError_t,
    cudaEventQuery: unsafe extern "C" fn(cudaEvent_t) -> cudaError_t,
    cudaEventSynchronize: unsafe extern "C" fn(cudaEvent_t) -> cudaError_t,
    cudaEventElapsedTime: unsafe extern "C" fn(*mut f32, cudaEvent_t, cudaEvent_t) -> cudaError_t,

    cublasCreate_v2: unsafe extern "C" fn(*mut cublasHandle_t) -> cublasStatus_t,
    cublasDestroy_v2: unsafe extern "C" fn(cublasHandle_t) -> cublasStatus_t,
    cublasSetStream_v2: unsafe extern "C" fn(cublasHandle_t, cudaStream_t) -> cublasStatus_t,
    cublasGemmEx: unsafe extern "C" fn(
        cublasHandle_t,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        *const c_void,
        *const c_void,
        c_int,
        c_int,
        *const c_void,
        c_int,
        c_int,
        *const c_void,
        *mut c_void,
        c_int,
        c_int,
        c_int,
        c_int,
    ) -> cublasStatus_t,

    cublasLtCreate: unsafe extern "C" fn(*mut cublasLtHandle_t) -> cublasStatus_t,
    cublasLtDestroy: unsafe extern "C" fn(cublasLtHandle_t) -> cublasStatus_t,
    cublasLtMatmulDescCreate:
        unsafe extern "C" fn(*mut cublasLtMatmulDesc_t, c_int, c_int) -> cublasStatus_t,
    cublasLtMatmulDescDestroy: unsafe extern "C" fn(cublasLtMatmulDesc_t) -> cublasStatus_t,
    cublasLtMatmulDescSetAttribute:
        unsafe extern "C" fn(cublasLtMatmulDesc_t, c_int, *const c_void, usize) -> cublasStatus_t,
    cublasLtMatrixLayoutCreate:
        unsafe extern "C" fn(*mut cublasLtMatrixLayout_t, c_int, u64, u64, i64) -> cublasStatus_t,
    cublasLtMatrixLayoutDestroy: unsafe extern "C" fn(cublasLtMatrixLayout_t) -> cublasStatus_t,
    cublasLtMatmulPreferenceCreate:
        unsafe extern "C" fn(*mut cublasLtMatmulPreference_t) -> cublasStatus_t,
    cublasLtMatmulPreferenceDestroy:
        unsafe extern "C" fn(cublasLtMatmulPreference_t) -> cublasStatus_t,
    cublasLtMatmulPreferenceSetAttribute: unsafe extern "C" fn(
        cublasLtMatmulPreference_t,
        c_int,
        *const c_void,
        usize,
    ) -> cublasStatus_t,
    cublasLtMatmulAlgoGetHeuristic: unsafe extern "C" fn(
        cublasLtHandle_t,
        cublasLtMatmulDesc_t,
        cublasLtMatrixLayout_t,
        cublasLtMatrixLayout_t,
        cublasLtMatrixLayout_t,
        cublasLtMatrixLayout_t,
        cublasLtMatmulPreference_t,
        c_int,
        *mut cublasLtMatmulHeuristicResult_t,
        *mut c_int,
    ) -> cublasStatus_t,
    cublasLtMatmul: unsafe extern "C" fn(
        cublasLtHandle_t,
        cublasLtMatmulDesc_t,
        *const c_void,
        *const c_void,
        cublasLtMatrixLayout_t,
        *const c_void,
        cublasLtMatrixLayout_t,
        *const c_void,
        *const c_void,
        cublasLtMatrixLayout_t,
        *mut c_void,
        cublasLtMatrixLayout_t,
        *const cublasLtMatmulAlgo_t,
        *mut c_void,
        usize,
        cudaStream_t,
    ) -> cublasStatus_t,
}

static CUDA_LIBS: OnceLock<CudaLibs> = OnceLock::new();

fn open_first(label: &str, names: &[&str]) -> Result<&'static Library> {
    let mut candidates: Vec<String> = names.iter().map(|s| s.to_string()).collect();
    let cuda_root = env::var("CUDA_HOME")
        .or_else(|_| env::var("CUDA_PATH"))
        .unwrap_or_else(|_| "/usr/local/cuda".to_string());
    let search_dirs = [
        format!("{}/lib64", cuda_root),
        "/usr/local/cuda/lib64".to_string(),
        "/usr/lib/x86_64-linux-gnu".to_string(),
        "/usr/lib/aarch64-linux-gnu".to_string(),
        "/usr/lib64".to_string(),
    ];
    for dir in &search_dirs {
        for name in names {
            candidates.push(format!("{}/{}", dir, name));
        }
    }

    let mut last_err = None;
    for path in &candidates {
        match unsafe { Library::new(path) } {
            Ok(lib) => return Ok(Box::leak(Box::new(lib))),
            Err(e) => last_err = Some(e),
        }
    }
    let hint = if label == "CUDA Driver" {
        "Install the NVIDIA Linux GPU driver (>= 570.x with CUDA 12.8+ support for RTX 5090)."
    } else {
        "Install the CUDA 12.8+ or 13.x runtime libraries (cuda-cudart, libcublas), or set \
         CUDA_HOME / LD_LIBRARY_PATH to the directory containing them \
         (for example /usr/local/cuda/lib64 or a Python venv's nvidia/cublas/lib)."
    };
    Err(anyhow!(
        "Could not load {} library (tried {:?} across default loader paths and {:?}).\n  \
         Underlying error: {}\n  \
         Fix: {}",
        label,
        names,
        search_dirs,
        last_err.map(|e| e.to_string()).unwrap_or_default(),
        hint
    ))
}

unsafe fn load_sym<T: Copy>(lib: &'static Library, name: &[u8]) -> Result<T> {
    let sym = lib.get::<T>(name).map_err(|e| {
        anyhow!(
            "Missing CUDA symbol {:?}: {}\n  \
             Fix: Ensure NVIDIA driver >= 570.x and CUDA 12.8+ or 13.x runtime libraries are installed.",
            String::from_utf8_lossy(name),
            e
        )
    })?;
    Ok(*sym)
}

pub fn init_cuda_libs() -> Result<()> {
    if CUDA_LIBS.get().is_some() {
        return Ok(());
    }
    let cuda = open_first("CUDA Driver", &["libcuda.so.1", "libcuda.so"])?;
    let cudart = open_first(
        "CUDA Runtime",
        &["libcudart.so.13", "libcudart.so.12", "libcudart.so"],
    )?;
    let cublas = open_first(
        "cuBLAS",
        &["libcublas.so.13", "libcublas.so.12", "libcublas.so"],
    )?;
    let cublas_lt = open_first(
        "cuBLASLt",
        &["libcublasLt.so.13", "libcublasLt.so.12", "libcublasLt.so"],
    )?;

    let libs = unsafe {
        CudaLibs {
            _cuda: cuda,
            _cudart: cudart,
            _cublas: cublas,
            _cublas_lt: cublas_lt,

            cuInit: load_sym(cuda, b"cuInit\0")?,
            cuDriverGetVersion: load_sym(cuda, b"cuDriverGetVersion\0")?,
            cuDeviceGet: load_sym(cuda, b"cuDeviceGet\0")?,
            cuDeviceGetAttribute: load_sym(cuda, b"cuDeviceGetAttribute\0")?,
            cuDeviceTotalMem: load_sym(cuda, b"cuDeviceTotalMem_v2\0")
                .or_else(|_| load_sym(cuda, b"cuDeviceTotalMem\0"))?,
            cuModuleLoadDataEx: load_sym(cuda, b"cuModuleLoadDataEx\0")?,
            cuModuleUnload: load_sym(cuda, b"cuModuleUnload\0")?,
            cuModuleGetFunction: load_sym(cuda, b"cuModuleGetFunction\0")?,
            cuLaunchKernel: load_sym(cuda, b"cuLaunchKernel\0")?,

            cudaSetDevice: load_sym(cudart, b"cudaSetDevice\0")?,
            cudaGetErrorString: load_sym(cudart, b"cudaGetErrorString\0")?,
            cudaMalloc: load_sym(cudart, b"cudaMalloc\0")?,
            cudaFree: load_sym(cudart, b"cudaFree\0")?,
            cudaHostAlloc: load_sym(cudart, b"cudaHostAlloc\0")?,
            cudaFreeHost: load_sym(cudart, b"cudaFreeHost\0")?,
            cudaMemset: load_sym(cudart, b"cudaMemset\0")?,
            cudaMemcpy: load_sym(cudart, b"cudaMemcpy\0")?,
            cudaMemcpyAsync: load_sym(cudart, b"cudaMemcpyAsync\0")?,
            cudaMemcpy2DAsync: load_sym(cudart, b"cudaMemcpy2DAsync\0")?,
            cudaStreamCreate: load_sym(cudart, b"cudaStreamCreate\0")?,
            cudaStreamCreateWithFlags: load_sym(cudart, b"cudaStreamCreateWithFlags\0")?,
            cudaStreamDestroy: load_sym(cudart, b"cudaStreamDestroy\0")?,
            cudaStreamSynchronize: load_sym(cudart, b"cudaStreamSynchronize\0")?,
            cudaStreamBeginCapture: load_sym(cudart, b"cudaStreamBeginCapture\0")?,
            cudaStreamEndCapture: load_sym(cudart, b"cudaStreamEndCapture\0")?,
            cudaGraphInstantiateWithFlags: load_sym(cudart, b"cudaGraphInstantiateWithFlags\0")?,
            cudaGraphLaunch: load_sym(cudart, b"cudaGraphLaunch\0")?,
            cudaGraphExecDestroy: load_sym(cudart, b"cudaGraphExecDestroy\0")?,
            cudaGraphDestroy: load_sym(cudart, b"cudaGraphDestroy\0")?,
            cudaEventCreate: load_sym(cudart, b"cudaEventCreate\0")?,
            cudaEventCreateWithFlags: load_sym(cudart, b"cudaEventCreateWithFlags\0")?,
            cudaEventDestroy: load_sym(cudart, b"cudaEventDestroy\0")?,
            cudaEventRecord: load_sym(cudart, b"cudaEventRecord\0")?,
            cudaEventQuery: load_sym(cudart, b"cudaEventQuery\0")?,
            cudaEventSynchronize: load_sym(cudart, b"cudaEventSynchronize\0")?,
            cudaEventElapsedTime: load_sym(cudart, b"cudaEventElapsedTime\0")?,

            cublasCreate_v2: load_sym(cublas, b"cublasCreate_v2\0")?,
            cublasDestroy_v2: load_sym(cublas, b"cublasDestroy_v2\0")?,
            cublasSetStream_v2: load_sym(cublas, b"cublasSetStream_v2\0")?,
            cublasGemmEx: load_sym(cublas, b"cublasGemmEx\0")?,

            cublasLtCreate: load_sym(cublas_lt, b"cublasLtCreate\0")?,
            cublasLtDestroy: load_sym(cublas_lt, b"cublasLtDestroy\0")?,
            cublasLtMatmulDescCreate: load_sym(cublas_lt, b"cublasLtMatmulDescCreate\0")?,
            cublasLtMatmulDescDestroy: load_sym(cublas_lt, b"cublasLtMatmulDescDestroy\0")?,
            cublasLtMatmulDescSetAttribute: load_sym(
                cublas_lt,
                b"cublasLtMatmulDescSetAttribute\0",
            )?,
            cublasLtMatrixLayoutCreate: load_sym(cublas_lt, b"cublasLtMatrixLayoutCreate\0")?,
            cublasLtMatrixLayoutDestroy: load_sym(cublas_lt, b"cublasLtMatrixLayoutDestroy\0")?,
            cublasLtMatmulPreferenceCreate: load_sym(
                cublas_lt,
                b"cublasLtMatmulPreferenceCreate\0",
            )?,
            cublasLtMatmulPreferenceDestroy: load_sym(
                cublas_lt,
                b"cublasLtMatmulPreferenceDestroy\0",
            )?,
            cublasLtMatmulPreferenceSetAttribute: load_sym(
                cublas_lt,
                b"cublasLtMatmulPreferenceSetAttribute\0",
            )?,
            cublasLtMatmulAlgoGetHeuristic: load_sym(
                cublas_lt,
                b"cublasLtMatmulAlgoGetHeuristic\0",
            )?,
            cublasLtMatmul: load_sym(cublas_lt, b"cublasLtMatmul\0")?,
        }
    };
    let _ = CUDA_LIBS.set(libs);
    Ok(())
}

#[inline]
fn libs() -> &'static CudaLibs {
    CUDA_LIBS
        .get()
        .expect("CUDA libraries not initialized; call check_rtx_5090_hardware() first")
}

// Thin wrappers preserving the exact CUDA C API signatures
pub unsafe fn cuInit(flags: c_uint) -> CUresult { (libs().cuInit)(flags) }
pub unsafe fn cuDriverGetVersion(driverVersion: *mut c_int) -> CUresult { (libs().cuDriverGetVersion)(driverVersion) }
pub unsafe fn cuDeviceGet(device: *mut CUdevice, ordinal: c_int) -> CUresult { (libs().cuDeviceGet)(device, ordinal) }
pub unsafe fn cuDeviceGetAttribute(pi: *mut c_int, attrib: c_int, dev: CUdevice) -> CUresult { (libs().cuDeviceGetAttribute)(pi, attrib, dev) }
pub unsafe fn cuDeviceTotalMem(bytes: *mut usize, dev: CUdevice) -> CUresult { (libs().cuDeviceTotalMem)(bytes, dev) }
pub unsafe fn cuModuleLoadDataEx(module: *mut CUmodule, image: *const c_void, numOptions: c_uint, options: *mut c_int, optionValues: *mut *mut c_void) -> CUresult {
    (libs().cuModuleLoadDataEx)(module, image, numOptions, options, optionValues)
}
pub unsafe fn cuModuleUnload(hmod: CUmodule) -> CUresult { (libs().cuModuleUnload)(hmod) }
pub unsafe fn cuModuleGetFunction(hfunc: *mut CUfunction, hmod: CUmodule, name: *const c_char) -> CUresult { (libs().cuModuleGetFunction)(hfunc, hmod, name) }
#[allow(clippy::too_many_arguments)]
pub unsafe fn cuLaunchKernel(
    f: CUfunction, gridDimX: c_uint, gridDimY: c_uint, gridDimZ: c_uint,
    blockDimX: c_uint, blockDimY: c_uint, blockDimZ: c_uint,
    sharedMemBytes: c_uint, hStream: CUstream, kernelParams: *mut *mut c_void, extra: *mut *mut c_void,
) -> CUresult {
    (libs().cuLaunchKernel)(f, gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ, sharedMemBytes, hStream, kernelParams, extra)
}

pub unsafe fn cudaSetDevice(device: c_int) -> cudaError_t { (libs().cudaSetDevice)(device) }
pub unsafe fn cudaGetErrorString(error: cudaError_t) -> *const c_char { (libs().cudaGetErrorString)(error) }
pub unsafe fn cudaMalloc(devPtr: *mut *mut c_void, size: usize) -> cudaError_t { (libs().cudaMalloc)(devPtr, size) }
pub unsafe fn cudaFree(devPtr: *mut c_void) -> cudaError_t { (libs().cudaFree)(devPtr) }
pub unsafe fn cudaHostAlloc(pHost: *mut *mut c_void, size: usize, flags: c_uint) -> cudaError_t { (libs().cudaHostAlloc)(pHost, size, flags) }
pub unsafe fn cudaFreeHost(ptr: *mut c_void) -> cudaError_t { (libs().cudaFreeHost)(ptr) }
pub unsafe fn cudaMemset(devPtr: *mut c_void, value: c_int, count: usize) -> cudaError_t { (libs().cudaMemset)(devPtr, value, count) }
pub unsafe fn cudaMemcpy(dst: *mut c_void, src: *const c_void, count: usize, kind: c_int) -> cudaError_t { (libs().cudaMemcpy)(dst, src, count, kind) }
pub unsafe fn cudaMemcpyAsync(dst: *mut c_void, src: *const c_void, count: usize, kind: c_int, stream: cudaStream_t) -> cudaError_t { (libs().cudaMemcpyAsync)(dst, src, count, kind, stream) }
#[allow(clippy::too_many_arguments)]
pub unsafe fn cudaMemcpy2DAsync(dst: *mut c_void, dpitch: usize, src: *const c_void, spitch: usize, width: usize, height: usize, kind: c_int, stream: cudaStream_t) -> cudaError_t {
    (libs().cudaMemcpy2DAsync)(dst, dpitch, src, spitch, width, height, kind, stream)
}
pub unsafe fn cudaStreamCreate(pStream: *mut cudaStream_t) -> cudaError_t { (libs().cudaStreamCreate)(pStream) }
pub unsafe fn cudaStreamCreateWithFlags(pStream: *mut cudaStream_t, flags: c_uint) -> cudaError_t { (libs().cudaStreamCreateWithFlags)(pStream, flags) }
pub unsafe fn cudaStreamDestroy(stream: cudaStream_t) -> cudaError_t { (libs().cudaStreamDestroy)(stream) }
pub unsafe fn cudaStreamSynchronize(stream: cudaStream_t) -> cudaError_t { (libs().cudaStreamSynchronize)(stream) }
pub unsafe fn cudaStreamBeginCapture(stream: cudaStream_t, mode: c_int) -> cudaError_t { (libs().cudaStreamBeginCapture)(stream, mode) }
pub unsafe fn cudaStreamEndCapture(stream: cudaStream_t, pGraph: *mut cudaGraph_t) -> cudaError_t { (libs().cudaStreamEndCapture)(stream, pGraph) }
pub unsafe fn cudaGraphInstantiateWithFlags(pGraphExec: *mut cudaGraphExec_t, graph: cudaGraph_t, flags: u64) -> cudaError_t { (libs().cudaGraphInstantiateWithFlags)(pGraphExec, graph, flags) }
pub unsafe fn cudaGraphLaunch(graphExec: cudaGraphExec_t, stream: cudaStream_t) -> cudaError_t { (libs().cudaGraphLaunch)(graphExec, stream) }
pub unsafe fn cudaGraphExecDestroy(graphExec: cudaGraphExec_t) -> cudaError_t { (libs().cudaGraphExecDestroy)(graphExec) }
pub unsafe fn cudaGraphDestroy(graph: cudaGraph_t) -> cudaError_t { (libs().cudaGraphDestroy)(graph) }
pub unsafe fn cudaEventCreate(event: *mut cudaEvent_t) -> cudaError_t { (libs().cudaEventCreate)(event) }
pub unsafe fn cudaEventCreateWithFlags(event: *mut cudaEvent_t, flags: c_uint) -> cudaError_t { (libs().cudaEventCreateWithFlags)(event, flags) }
pub unsafe fn cudaEventDestroy(event: cudaEvent_t) -> cudaError_t { (libs().cudaEventDestroy)(event) }
pub unsafe fn cudaEventRecord(event: cudaEvent_t, stream: cudaStream_t) -> cudaError_t { (libs().cudaEventRecord)(event, stream) }
pub unsafe fn cudaEventQuery(event: cudaEvent_t) -> cudaError_t { (libs().cudaEventQuery)(event) }
pub unsafe fn cudaEventSynchronize(event: cudaEvent_t) -> cudaError_t { (libs().cudaEventSynchronize)(event) }
pub unsafe fn cudaEventElapsedTime(ms: *mut f32, start: cudaEvent_t, end: cudaEvent_t) -> cudaError_t { (libs().cudaEventElapsedTime)(ms, start, end) }

pub unsafe fn cublasCreate_v2(handle: *mut cublasHandle_t) -> cublasStatus_t { (libs().cublasCreate_v2)(handle) }
pub unsafe fn cublasDestroy_v2(handle: cublasHandle_t) -> cublasStatus_t { (libs().cublasDestroy_v2)(handle) }
pub unsafe fn cublasSetStream_v2(handle: cublasHandle_t, streamId: cudaStream_t) -> cublasStatus_t { (libs().cublasSetStream_v2)(handle, streamId) }
#[allow(clippy::too_many_arguments)]
pub unsafe fn cublasGemmEx(
    handle: cublasHandle_t, transa: c_int, transb: c_int, m: c_int, n: c_int, k: c_int,
    alpha: *const c_void, A: *const c_void, Atype: c_int, lda: c_int,
    B: *const c_void, Btype: c_int, ldb: c_int, beta: *const c_void,
    C: *mut c_void, Ctype: c_int, ldc: c_int, computeType: c_int, algo: c_int,
) -> cublasStatus_t {
    (libs().cublasGemmEx)(handle, transa, transb, m, n, k, alpha, A, Atype, lda, B, Btype, ldb, beta, C, Ctype, ldc, computeType, algo)
}

pub unsafe fn cublasLtCreate(lightHandle: *mut cublasLtHandle_t) -> cublasStatus_t { (libs().cublasLtCreate)(lightHandle) }
pub unsafe fn cublasLtDestroy(lightHandle: cublasLtHandle_t) -> cublasStatus_t { (libs().cublasLtDestroy)(lightHandle) }
pub unsafe fn cublasLtMatmulDescCreate(matmulDesc: *mut cublasLtMatmulDesc_t, computeType: c_int, scaleType: c_int) -> cublasStatus_t { (libs().cublasLtMatmulDescCreate)(matmulDesc, computeType, scaleType) }
pub unsafe fn cublasLtMatmulDescDestroy(matmulDesc: cublasLtMatmulDesc_t) -> cublasStatus_t { (libs().cublasLtMatmulDescDestroy)(matmulDesc) }
pub unsafe fn cublasLtMatmulDescSetAttribute(matmulDesc: cublasLtMatmulDesc_t, attr: c_int, buf: *const c_void, sizeInBytes: usize) -> cublasStatus_t { (libs().cublasLtMatmulDescSetAttribute)(matmulDesc, attr, buf, sizeInBytes) }
pub unsafe fn cublasLtMatrixLayoutCreate(matLayout: *mut cublasLtMatrixLayout_t, dataType: c_int, rows: u64, cols: u64, ld: i64) -> cublasStatus_t { (libs().cublasLtMatrixLayoutCreate)(matLayout, dataType, rows, cols, ld) }
pub unsafe fn cublasLtMatrixLayoutDestroy(matLayout: cublasLtMatrixLayout_t) -> cublasStatus_t { (libs().cublasLtMatrixLayoutDestroy)(matLayout) }
pub unsafe fn cublasLtMatmulPreferenceCreate(pref: *mut cublasLtMatmulPreference_t) -> cublasStatus_t { (libs().cublasLtMatmulPreferenceCreate)(pref) }
pub unsafe fn cublasLtMatmulPreferenceDestroy(pref: cublasLtMatmulPreference_t) -> cublasStatus_t { (libs().cublasLtMatmulPreferenceDestroy)(pref) }
pub unsafe fn cublasLtMatmulPreferenceSetAttribute(pref: cublasLtMatmulPreference_t, attr: c_int, buf: *const c_void, sizeInBytes: usize) -> cublasStatus_t { (libs().cublasLtMatmulPreferenceSetAttribute)(pref, attr, buf, sizeInBytes) }
#[allow(clippy::too_many_arguments)]
pub unsafe fn cublasLtMatmulAlgoGetHeuristic(
    lightHandle: cublasLtHandle_t, operationDesc: cublasLtMatmulDesc_t,
    Adesc: cublasLtMatrixLayout_t, Bdesc: cublasLtMatrixLayout_t,
    Cdesc: cublasLtMatrixLayout_t, Ddesc: cublasLtMatrixLayout_t,
    preference: cublasLtMatmulPreference_t, requestedAlgoCount: c_int,
    heuristicResultsArray: *mut cublasLtMatmulHeuristicResult_t, returnAlgoCount: *mut c_int,
) -> cublasStatus_t {
    (libs().cublasLtMatmulAlgoGetHeuristic)(lightHandle, operationDesc, Adesc, Bdesc, Cdesc, Ddesc, preference, requestedAlgoCount, heuristicResultsArray, returnAlgoCount)
}
#[allow(clippy::too_many_arguments)]
pub unsafe fn cublasLtMatmul(
    lightHandle: cublasLtHandle_t, computeDesc: cublasLtMatmulDesc_t,
    alpha: *const c_void, A: *const c_void, Adesc: cublasLtMatrixLayout_t,
    B: *const c_void, Bdesc: cublasLtMatrixLayout_t, beta: *const c_void,
    C: *const c_void, Cdesc: cublasLtMatrixLayout_t, D: *mut c_void, Ddesc: cublasLtMatrixLayout_t,
    algo: *const cublasLtMatmulAlgo_t, workspace: *mut c_void, workspaceSizeInBytes: usize,
    stream: cudaStream_t,
) -> cublasStatus_t {
    (libs().cublasLtMatmul)(lightHandle, computeDesc, alpha, A, Adesc, B, Bdesc, beta, C, Cdesc, D, Ddesc, algo, workspace, workspaceSizeInBytes, stream)
}

pub fn cu_check(err: CUresult, ctx: &str) -> Result<()> {
    if err != CUDA_SUCCESS {
        bail!("CUDA Driver error in {}: code {}", ctx, err);
    }
    Ok(())
}

pub fn cuda_check(err: cudaError_t, ctx: &str) -> Result<()> {
    if err != CUDA_RT_SUCCESS {
        let msg = unsafe {
            let p = cudaGetErrorString(err);
            if p.is_null() {
                "unknown".to_string()
            } else {
                CStr::from_ptr(p).to_string_lossy().into_owned()
            }
        };
        bail!("CUDA Runtime error in {}: {} (code {})", ctx, msg, err);
    }
    Ok(())
}

pub fn cublas_check(st: cublasStatus_t, ctx: &str) -> Result<()> {
    if st != CUBLAS_STATUS_SUCCESS {
        bail!("cuBLAS error in {}: status {}", ctx, st);
    }
    Ok(())
}

struct DeviceSlab {
    ptr: *mut c_void,
    bytes: usize,
}

unsafe impl Send for DeviceSlab {}
unsafe impl Sync for DeviceSlab {}

impl Drop for DeviceSlab {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let _ = cudaFree(self.ptr);
            }
            self.ptr = ptr::null_mut();
        }
    }
}

/// Single-slab GPU memory arena for 256-byte-aligned sub-allocations.
pub struct DeviceArena {
    slab: Arc<DeviceSlab>,
    cursor: usize,
}

impl DeviceArena {
    pub const ALIGN: usize = 256;

    #[inline]
    pub fn align_up(bytes: usize) -> usize {
        bytes
            .checked_add(Self::ALIGN - 1)
            .expect("DeviceArena offset overflow")
            & !(Self::ALIGN - 1)
    }

    pub fn new(total_bytes: usize) -> Result<Self> {
        let mut ptr: *mut c_void = ptr::null_mut();
        if total_bytes > 0 {
            cuda_check(unsafe { cudaMalloc(&mut ptr, total_bytes) }, "cudaMalloc(arena)")?;
        }
        Ok(Self {
            slab: Arc::new(DeviceSlab {
                ptr,
                bytes: total_bytes,
            }),
            cursor: 0,
        })
    }

    #[inline]
    pub fn base_ptr(&self) -> *mut u8 {
        self.slab.ptr as *mut u8
    }

    pub fn buf_at(&self, offset: usize, bytes: usize) -> Result<DeviceBuf> {
        let end = offset
            .checked_add(bytes)
            .ok_or_else(|| anyhow!("DeviceArena buf_at overflow"))?;
        if end > self.slab.bytes {
            bail!(
                "DeviceArena buf_at out of bounds: offset {} + {} > {}",
                offset,
                bytes,
                self.slab.bytes
            );
        }
        let ptr = if bytes == 0 {
            ptr::null_mut()
        } else {
            unsafe { (self.slab.ptr as *mut u8).add(offset) as *mut c_void }
        };
        Ok(DeviceBuf {
            ptr,
            bytes,
            slab: Some(Arc::clone(&self.slab)),
        })
    }

    pub fn suballoc(&mut self, bytes: usize) -> Result<DeviceBuf> {
        let aligned_cursor = Self::align_up(self.cursor);
        let end = aligned_cursor
            .checked_add(bytes)
            .ok_or_else(|| anyhow!("DeviceArena suballoc overflow"))?;
        if end > self.slab.bytes {
            bail!(
                "DeviceArena exhausted: need {} bytes at offset {}, capacity {}",
                bytes,
                aligned_cursor,
                self.slab.bytes
            );
        }
        let ptr = if bytes == 0 {
            ptr::null_mut()
        } else {
            unsafe { (self.slab.ptr as *mut u8).add(aligned_cursor) as *mut c_void }
        };
        self.cursor = end;
        Ok(DeviceBuf {
            ptr,
            bytes,
            slab: Some(Arc::clone(&self.slab)),
        })
    }
}

/// Exclusively owned page-locked (pinned) host memory buffer for full-speed async PCIe DMA.
/// Strictly `!Copy`, `!Clone`, and `!Sync`: ownership moves by value between threads,
/// and `Drop` releases the allocation via `cudaFreeHost`.
pub struct PinnedHostBuf {
    ptr: *mut u8,
    bytes: usize,
}

unsafe impl Send for PinnedHostBuf {}

impl PinnedHostBuf {
    pub fn alloc(bytes: usize) -> Result<Self> {
        let mut ptr: *mut c_void = ptr::null_mut();
        if bytes > 0 {
            cuda_check(
                unsafe { cudaHostAlloc(&mut ptr, bytes, CUDA_HOST_ALLOC_DEFAULT) },
                "cudaHostAlloc",
            )?;
        }
        Ok(Self {
            ptr: ptr as *mut u8,
            bytes,
        })
    }

    #[inline]
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr as *const u8
    }

    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        if self.bytes == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.ptr, self.bytes) }
        }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        if self.bytes == 0 {
            &mut []
        } else {
            unsafe { std::slice::from_raw_parts_mut(self.ptr, self.bytes) }
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.bytes
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.bytes == 0
    }
}

impl Drop for PinnedHostBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let _ = cudaFreeHost(self.ptr as *mut c_void);
            }
            self.ptr = ptr::null_mut();
        }
    }
}

/// Owned device memory allocation (standalone or arena-backed) with RAII Drop.
pub struct DeviceBuf {
    ptr: *mut c_void,
    bytes: usize,
    slab: Option<Arc<DeviceSlab>>,
}

unsafe impl Send for DeviceBuf {}

impl DeviceBuf {
    pub fn alloc(bytes: usize) -> Result<Self> {
        let mut ptr: *mut c_void = ptr::null_mut();
        if bytes > 0 {
            cuda_check(unsafe { cudaMalloc(&mut ptr, bytes) }, "cudaMalloc")?;
        }
        Ok(Self {
            ptr,
            bytes,
            slab: None,
        })
    }

    pub fn alloc_zeroed(bytes: usize) -> Result<Self> {
        let buf = Self::alloc(bytes)?;
        if bytes > 0 {
            cuda_check(unsafe { cudaMemset(buf.ptr, 0, bytes) }, "cudaMemset")?;
        }
        Ok(buf)
    }

    pub fn upload(src: &[u8]) -> Result<Self> {
        let buf = Self::alloc(src.len())?;
        if !src.is_empty() {
            cuda_check(
                unsafe {
                    cudaMemcpy(
                        buf.ptr,
                        src.as_ptr() as *const c_void,
                        src.len(),
                        CUDA_MEMCPY_HOST_TO_DEVICE,
                    )
                },
                "cudaMemcpy H2D",
            )?;
        }
        Ok(buf)
    }

    pub fn as_ptr(&self) -> *const c_void {
        self.ptr as *const c_void
    }

    pub fn as_mut_ptr(&self) -> *mut c_void {
        self.ptr
    }

    pub fn byte_ptr(&self, byte_offset: usize) -> *const c_void {
        unsafe { (self.ptr as *const u8).add(byte_offset) as *const c_void }
    }

    pub fn byte_mut_ptr(&self, byte_offset: usize) -> *mut c_void {
        unsafe { (self.ptr as *mut u8).add(byte_offset) as *mut c_void }
    }

    pub fn len(&self) -> usize {
        self.bytes
    }
}

impl Drop for DeviceBuf {
    fn drop(&mut self) {
        if self.slab.is_none() && !self.ptr.is_null() {
            unsafe {
                let _ = cudaFree(self.ptr);
            }
            self.ptr = ptr::null_mut();
        }
    }
}

/// Eagerly initialize the primary CUDA context on the calling thread before
/// spawning any worker threads.
pub fn init_primary_context(device: i32) -> Result<()> {
    init_cuda_libs()?;
    cuda_check(unsafe { cudaSetDevice(device as c_int) }, "cudaSetDevice")?;
    cuda_check(
        unsafe { cudaFree(ptr::null_mut()) },
        "cudaFree(null)",
    )?;
    Ok(())
}

/// Query the installed NVIDIA CUDA driver version (e.g. `12080` for CUDA 12.8).
pub fn driver_version() -> Result<i32> {
    init_cuda_libs()?;
    let mut version: c_int = 0;
    cu_check(
        unsafe { cuDriverGetVersion(&mut version) },
        "cuDriverGetVersion",
    )?;
    Ok(version as i32)
}

pub fn check_rtx_5090_hardware() -> Result<(i32, i32, usize)> {
    init_cuda_libs()?;
    cu_check(unsafe { cuInit(0) }, "cuInit")?;
    cuda_check(unsafe { cudaSetDevice(0) }, "cudaSetDevice(0)")?;

    let mut dev: CUdevice = 0;
    cu_check(unsafe { cuDeviceGet(&mut dev, 0) }, "cuDeviceGet(0)")?;

    let mut major: c_int = 0;
    let mut minor: c_int = 0;
    let mut total_mem: usize = 0;
    cu_check(
        unsafe { cuDeviceGetAttribute(&mut major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev) },
        "cuDeviceGetAttribute(MAJOR)",
    )?;
    cu_check(
        unsafe { cuDeviceGetAttribute(&mut minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev) },
        "cuDeviceGetAttribute(MINOR)",
    )?;
    cu_check(
        unsafe { cuDeviceTotalMem(&mut total_mem, dev) },
        "cuDeviceTotalMem",
    )?;

    const MIN_VRAM: usize = 30usize << 30;
    if major != 12 || (minor != 0 && minor != 1) || total_mem < MIN_VRAM {
        bail!(
            "Hardware guard: requires NVIDIA RTX 5090 (sm_120) or DGX Spark GB10 (sm_121) with >= 30 GiB memory, got sm_{}{} with {:.1} GiB",
            major,
            minor,
            total_mem as f64 / (1u64 << 30) as f64
        );
    }
    Ok((major, minor, total_mem))
}

pub fn launch_bf16_gemm(
    handle: cublasHandle_t,
    x: *const c_void,
    w: *const c_void,
    y: *mut c_void,
    m: i32,
    n: i32,
    k: i32,
) -> Result<()> {
    let alpha: f32 = 1.0;
    let beta: f32 = 0.0;
    cublas_check(
        unsafe {
            cublasGemmEx(
                handle,
                CUBLAS_OP_T,
                CUBLAS_OP_N,
                n,
                m,
                k,
                &alpha as *const f32 as *const c_void,
                w,
                CUDA_R_16BF,
                k,
                x,
                CUDA_R_16BF,
                k,
                &beta as *const f32 as *const c_void,
                y,
                CUDA_R_16BF,
                n,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP,
            )
        },
        "cublasGemmEx(BF16)",
    )
}
