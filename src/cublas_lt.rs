use crate::cuda_ffi::*;
use crate::weights::Nvfp4Weight;
use anyhow::{anyhow, bail, Result};
use std::collections::HashMap;
use std::ffi::{c_int, c_void};
use std::ptr;

struct CublasLtNvfp4Plan {
    desc: cublasLtMatmulDesc_t,
    lay_a: cublasLtMatrixLayout_t,
    lay_b: cublasLtMatrixLayout_t,
    lay_d: cublasLtMatrixLayout_t,
    algo: cublasLtMatmulAlgo_t,
}

impl Drop for CublasLtNvfp4Plan {
    fn drop(&mut self) {
        unsafe {
            if !self.lay_d.is_null() {
                let _ = cublasLtMatrixLayoutDestroy(self.lay_d);
            }
            if !self.lay_b.is_null() {
                let _ = cublasLtMatrixLayoutDestroy(self.lay_b);
            }
            if !self.lay_a.is_null() {
                let _ = cublasLtMatrixLayoutDestroy(self.lay_a);
            }
            if !self.desc.is_null() {
                let _ = cublasLtMatmulDescDestroy(self.desc);
            }
        }
    }
}

pub struct CublasLtNvfp4Engine {
    lt: cublasLtHandle_t,
    ws: DeviceBuf,
    dummy_scale: DeviceBuf,
    plans: HashMap<u64, CublasLtNvfp4Plan>,
}

impl CublasLtNvfp4Engine {
    pub fn new() -> Result<Self> {
        let mut lt: cublasLtHandle_t = ptr::null_mut();
        cublas_check(unsafe { cublasLtCreate(&mut lt) }, "cublasLtCreate")?;
        let ws = DeviceBuf::alloc(32 * 1024 * 1024)?;
        let dummy_scale = DeviceBuf::alloc_zeroed(64)?;
        Ok(Self {
            lt,
            ws,
            dummy_scale,
            plans: HashMap::new(),
        })
    }

    #[inline]
    fn make_key(m_pad: i32, n: i32, k: i32) -> u64 {
        ((m_pad as u64) << 40) | ((n as u64) << 20) | (k as u64)
    }

    pub fn tune_plan(
        &mut self,
        m_pad: i32,
        n: i32,
        k: i32,
        tune_w: &[&Nvfp4Weight],
        tx: *const c_void,
        txs: *const c_void,
        ty: *mut c_void,
        stream: cudaStream_t,
    ) -> Result<()> {
        let _ = self.get_or_create_plan(m_pad, n, k, Some((tune_w, tx, txs, ty, stream)))?;
        Ok(())
    }

    fn get_or_create_plan(
        &mut self,
        m_pad: i32,
        n: i32,
        k: i32,
        tune: Option<(&[&Nvfp4Weight], *const c_void, *const c_void, *mut c_void, cudaStream_t)>,
    ) -> Result<&CublasLtNvfp4Plan> {
        let key = Self::make_key(m_pad, n, k);
        if self.plans.contains_key(&key) {
            return Ok(self.plans.get(&key).unwrap());
        }

        let mut desc: cublasLtMatmulDesc_t = ptr::null_mut();
        let mut lay_a: cublasLtMatrixLayout_t = ptr::null_mut();
        let mut lay_b: cublasLtMatrixLayout_t = ptr::null_mut();
        let mut lay_d: cublasLtMatrixLayout_t = ptr::null_mut();

        cublas_check(
            unsafe { cublasLtMatmulDescCreate(&mut desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) },
            "cublasLtMatmulDescCreate",
        )?;

        let op_t = CUBLAS_OP_T;
        let op_n = CUBLAS_OP_N;
        let smode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
        let dummy_ptr = self.dummy_scale.as_ptr();

        unsafe {
            cublas_check(
                cublasLtMatmulDescSetAttribute(
                    desc,
                    CUBLASLT_MATMUL_DESC_TRANSA,
                    &op_t as *const c_int as *const c_void,
                    std::mem::size_of::<c_int>(),
                ),
                "TRANSA",
            )?;
            cublas_check(
                cublasLtMatmulDescSetAttribute(
                    desc,
                    CUBLASLT_MATMUL_DESC_TRANSB,
                    &op_n as *const c_int as *const c_void,
                    std::mem::size_of::<c_int>(),
                ),
                "TRANSB",
            )?;
            cublas_check(
                cublasLtMatmulDescSetAttribute(
                    desc,
                    CUBLASLT_MATMUL_DESC_A_SCALE_MODE,
                    &smode as *const c_int as *const c_void,
                    std::mem::size_of::<c_int>(),
                ),
                "A_SCALE_MODE",
            )?;
            cublas_check(
                cublasLtMatmulDescSetAttribute(
                    desc,
                    CUBLASLT_MATMUL_DESC_B_SCALE_MODE,
                    &smode as *const c_int as *const c_void,
                    std::mem::size_of::<c_int>(),
                ),
                "B_SCALE_MODE",
            )?;
            cublas_check(
                cublasLtMatmulDescSetAttribute(
                    desc,
                    CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                    &dummy_ptr as *const *const c_void as *const c_void,
                    std::mem::size_of::<*const c_void>(),
                ),
                "A_SCALE_POINTER",
            )?;
            cublas_check(
                cublasLtMatmulDescSetAttribute(
                    desc,
                    CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                    &dummy_ptr as *const *const c_void as *const c_void,
                    std::mem::size_of::<*const c_void>(),
                ),
                "B_SCALE_POINTER",
            )?;

            cublas_check(
                cublasLtMatrixLayoutCreate(&mut lay_a, CUDA_R_4F_E2M1, k as u64, n as u64, k as i64),
                "layA",
            )?;
            cublas_check(
                cublasLtMatrixLayoutCreate(&mut lay_b, CUDA_R_4F_E2M1, k as u64, m_pad as u64, k as i64),
                "layB",
            )?;
            cublas_check(
                cublasLtMatrixLayoutCreate(&mut lay_d, CUDA_R_16BF, n as u64, m_pad as u64, n as i64),
                "layD",
            )?;
        }

        let mut pref: cublasLtMatmulPreference_t = ptr::null_mut();
        let ws_bytes = self.ws.len();
        cublas_check(
            unsafe { cublasLtMatmulPreferenceCreate(&mut pref) },
            "cublasLtMatmulPreferenceCreate",
        )?;
        cublas_check(
            unsafe {
                cublasLtMatmulPreferenceSetAttribute(
                    pref,
                    CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                    &ws_bytes as *const usize as *const c_void,
                    std::mem::size_of::<usize>(),
                )
            },
            "PREF_MAX_WORKSPACE_BYTES",
        )?;

        let mut res = [cublasLtMatmulHeuristicResult_t::default(); 16];
        let mut ret: c_int = 0;
        let heur_st = unsafe {
            cublasLtMatmulAlgoGetHeuristic(
                self.lt,
                desc,
                lay_a,
                lay_b,
                lay_d,
                lay_d,
                pref,
                16,
                res.as_mut_ptr(),
                &mut ret,
            )
        };
        unsafe {
            let _ = cublasLtMatmulPreferenceDestroy(pref);
        }
        cublas_check(heur_st, "cublasLtMatmulAlgoGetHeuristic")?;
        if ret <= 0 {
            bail!(
                "cuBLASLt NVFP4 heuristic returned 0 algorithms for M_pad={}, N={}, K={}",
                m_pad,
                n,
                k
            );
        }

        if res[0].state != CUBLAS_STATUS_SUCCESS || res[0].workspaceSize > ws_bytes {
            bail!(
                "cuBLASLt NVFP4 heuristic #0 unusable (state={}, ws={}) for M_pad={}, N={}, K={}",
                res[0].state,
                res[0].workspaceSize,
                m_pad,
                n,
                k
            );
        }

        let mut best: usize = 0;
        if let Some((tune_w, tx, txs, ty, stream)) = tune {
            if !tune_w.is_empty() && ret > 1 {
                let mut best_ms = f32::MAX;
                let mut found = false;
                let alpha: f32 = 1.0;
                let beta: f32 = 0.0;
                let mut e0: cudaEvent_t = ptr::null_mut();
                let mut e1: cudaEvent_t = ptr::null_mut();
                cuda_check(unsafe { cudaEventCreate(&mut e0) }, "cudaEventCreate(e0)")?;
                cuda_check(unsafe { cudaEventCreate(&mut e1) }, "cudaEventCreate(e1)")?;

                for c in 0..(ret as usize) {
                    let a0 = tune_w[0]
                        .s_swz
                        .as_ref()
                        .ok_or_else(|| anyhow!("Missing swizzled weight scale during autotune"))?
                        .as_ptr();
                    cublas_check(
                        unsafe {
                            cublasLtMatmulDescSetAttribute(
                                desc,
                                CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                                &a0 as *const *const c_void as *const c_void,
                                std::mem::size_of::<*const c_void>(),
                            )
                        },
                        "set A_SCALE_POINTER",
                    )?;
                    cublas_check(
                        unsafe {
                            cublasLtMatmulDescSetAttribute(
                                desc,
                                CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                                &txs as *const *const c_void as *const c_void,
                                std::mem::size_of::<*const c_void>(),
                            )
                        },
                        "set B_SCALE_POINTER",
                    )?;
                    unsafe {
                        let st = cublasLtMatmul(
                            self.lt,
                            desc,
                            &alpha as *const f32 as *const c_void,
                            tune_w[0].w.as_ptr(),
                            lay_a,
                            tx,
                            lay_b,
                            &beta as *const f32 as *const c_void,
                            ty as *const c_void,
                            lay_d,
                            ty,
                            lay_d,
                            &res[c].algo,
                            self.ws.as_mut_ptr(),
                            ws_bytes,
                            stream,
                        );
                        if st != CUBLAS_STATUS_SUCCESS {
                            continue;
                        }
                    }
                    cuda_check(unsafe { cudaStreamSynchronize(stream) }, "tune sync")?;
                    cuda_check(unsafe { cudaEventRecord(e0, stream) }, "tune e0")?;
                    let mut ok = true;
                    for w_item in tune_w {
                        let ai = w_item
                            .s_swz
                            .as_ref()
                            .ok_or_else(|| anyhow!("Missing swizzled weight scale during autotune"))?
                            .as_ptr();
                        cublas_check(
                            unsafe {
                                cublasLtMatmulDescSetAttribute(
                                    desc,
                                    CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                                    &ai as *const *const c_void as *const c_void,
                                    std::mem::size_of::<*const c_void>(),
                                )
                            },
                            "set A_SCALE_POINTER (loop)",
                        )?;
                        unsafe {
                            let st = cublasLtMatmul(
                                self.lt,
                                desc,
                                &alpha as *const f32 as *const c_void,
                                w_item.w.as_ptr(),
                                lay_a,
                                tx,
                                lay_b,
                                &beta as *const f32 as *const c_void,
                                ty as *const c_void,
                                lay_d,
                                ty,
                                lay_d,
                                &res[c].algo,
                                self.ws.as_mut_ptr(),
                                ws_bytes,
                                stream,
                            );
                            if st != CUBLAS_STATUS_SUCCESS {
                                ok = false;
                                break;
                            }
                        }
                    }
                    if !ok {
                        continue;
                    }
                    cuda_check(unsafe { cudaEventRecord(e1, stream) }, "tune e1")?;
                    cuda_check(unsafe { cudaEventSynchronize(e1) }, "tune sync e1")?;
                    let mut ms: f32 = 0.0;
                    cuda_check(unsafe { cudaEventElapsedTime(&mut ms, e0, e1) }, "tune elapsed")?;
                    if ms < best_ms {
                        best_ms = ms;
                        best = c;
                        found = true;
                    }
                }

                unsafe {
                    let _ = cudaEventDestroy(e0);
                    let _ = cudaEventDestroy(e1);
                }
                if !found {
                    bail!(
                        "No valid cuBLASLt NVFP4 algorithm succeeded during autotune for M_pad={}, N={}, K={}",
                        m_pad,
                        n,
                        k
                    );
                }
            }
        }

        let plan = CublasLtNvfp4Plan {
            desc,
            lay_a,
            lay_b,
            lay_d,
            algo: res[best].algo,
        };
        self.plans.insert(key, plan);
        Ok(self.plans.get(&key).unwrap())
    }

    pub fn matmul(
        &mut self,
        w: &Nvfp4Weight,
        x_fp4: *const c_void,
        x_swz: *const c_void,
        y: *mut c_void,
        m_pad: i32,
        n: i32,
        k: i32,
        stream: cudaStream_t,
    ) -> Result<()> {
        let _ = self.get_or_create_plan(m_pad, n, k, None)?;
        let key = Self::make_key(m_pad, n, k);
        let p = self.plans.get(&key).unwrap();
        let a_scale = w.s_swz.as_ref().unwrap().as_ptr();
        let b_scale = x_swz;
        let alpha: f32 = w.s2;
        let beta: f32 = 0.0;
        let ws_bytes = self.ws.len();
        unsafe {
            cublas_check(
                cublasLtMatmulDescSetAttribute(
                    p.desc,
                    CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                    &a_scale as *const *const c_void as *const c_void,
                    std::mem::size_of::<*const c_void>(),
                ),
                "set A_SCALE_POINTER",
            )?;
            cublas_check(
                cublasLtMatmulDescSetAttribute(
                    p.desc,
                    CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                    &b_scale as *const *const c_void as *const c_void,
                    std::mem::size_of::<*const c_void>(),
                ),
                "set B_SCALE_POINTER",
            )?;
            cublas_check(
                cublasLtMatmul(
                    self.lt,
                    p.desc,
                    &alpha as *const f32 as *const c_void,
                    w.w.as_ptr(),
                    p.lay_a,
                    x_fp4,
                    p.lay_b,
                    &beta as *const f32 as *const c_void,
                    y as *const c_void,
                    p.lay_d,
                    y,
                    p.lay_d,
                    &p.algo,
                    self.ws.as_mut_ptr(),
                    ws_bytes,
                    stream,
                ),
                "cublasLtMatmul(NVFP4)",
            )?;
        }
        Ok(())
    }
}

impl Drop for CublasLtNvfp4Engine {
    fn drop(&mut self) {
        self.plans.clear();
        if !self.lt.is_null() {
            unsafe {
                let _ = cublasLtDestroy(self.lt);
            }
            self.lt = ptr::null_mut();
        }
    }
}
