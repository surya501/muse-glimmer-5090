use crate::cuda_ffi::*;
use crate::weights::Nvfp4Weight;
use anyhow::{anyhow, bail, Result};
use std::collections::HashMap;
use std::ffi::{c_int, c_void};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::ptr;

const CACHE_MAGIC: &[u8; 8] = b"MGLT0001";
const CACHE_HEADER_LEN: usize = 8 + 4 + 8 + 4;
const CACHE_ENTRY_LEN: usize = 4 + 4 + 4 + 64;

fn is_valid_algo_data(algo_data: &[u64; 8]) -> bool {
    algo_data.iter().any(|&word| word != 0)
}

fn resolve_cache_path_from(
    override_var: Option<&str>,
    xdg_cache_home: Option<&str>,
    home: Option<&str>,
) -> Option<PathBuf> {
    if let Some(raw) = override_var {
        let trimmed = raw.trim();
        if trimmed.is_empty()
            || trimmed.eq_ignore_ascii_case("0")
            || trimmed.eq_ignore_ascii_case("off")
        {
            return None;
        }
        return Some(PathBuf::from(trimmed));
    }
    if let Some(xdg) = xdg_cache_home {
        let trimmed = xdg.trim();
        if !trimmed.is_empty() {
            return Some(
                PathBuf::from(trimmed)
                    .join("muse-glimmer-5090")
                    .join("cublaslt_plans.bin"),
            );
        }
    }
    if let Some(home_dir) = home {
        let trimmed = home_dir.trim();
        if !trimmed.is_empty() {
            return Some(
                PathBuf::from(trimmed)
                    .join(".cache")
                    .join("muse-glimmer-5090")
                    .join("cublaslt_plans.bin"),
            );
        }
    }
    None
}

fn resolve_cache_path() -> Option<PathBuf> {
    let override_var = std::env::var("MUSE_CUBLASLT_CACHE").ok();
    let xdg_cache_home = std::env::var("XDG_CACHE_HOME").ok();
    let home = std::env::var("HOME").ok();
    resolve_cache_path_from(
        override_var.as_deref(),
        xdg_cache_home.as_deref(),
        home.as_deref(),
    )
}

fn serialize_plan_cache(
    driver_version: i32,
    workspace_bytes: u64,
    entries: &HashMap<(i32, i32, i32), [u64; 8]>,
) -> Vec<u8> {
    let mut valid_entries: Vec<((i32, i32, i32), [u64; 8])> = entries
        .iter()
        .filter(|(_, algo)| is_valid_algo_data(algo))
        .map(|(&k, &v)| (k, v))
        .collect();
    valid_entries.sort_unstable_by_key(|(k, _)| *k);

    let count = valid_entries.len();
    let mut buf = Vec::with_capacity(CACHE_HEADER_LEN + count * CACHE_ENTRY_LEN);
    buf.extend_from_slice(CACHE_MAGIC);
    buf.extend_from_slice(&driver_version.to_le_bytes());
    buf.extend_from_slice(&workspace_bytes.to_le_bytes());
    buf.extend_from_slice(&(count as u32).to_le_bytes());

    for ((m_pad, n, k), algo_data) in valid_entries {
        buf.extend_from_slice(&m_pad.to_le_bytes());
        buf.extend_from_slice(&n.to_le_bytes());
        buf.extend_from_slice(&k.to_le_bytes());
        for word in algo_data {
            buf.extend_from_slice(&word.to_le_bytes());
        }
    }
    buf
}

fn deserialize_plan_cache(
    bytes: &[u8],
    expected_driver_version: i32,
    expected_workspace_bytes: u64,
) -> std::result::Result<HashMap<(i32, i32, i32), [u64; 8]>, String> {
    if bytes.len() < CACHE_HEADER_LEN {
        return Err(format!(
            "truncated header ({} bytes < {})",
            bytes.len(),
            CACHE_HEADER_LEN
        ));
    }
    if &bytes[0..8] != CACHE_MAGIC {
        return Err("invalid cache magic".to_string());
    }

    let driver_version = i32::from_le_bytes(bytes[8..12].try_into().unwrap());
    let workspace_bytes = u64::from_le_bytes(bytes[12..20].try_into().unwrap());
    let count = u32::from_le_bytes(bytes[20..24].try_into().unwrap()) as usize;

    if driver_version != expected_driver_version {
        return Err(format!(
            "driver_version mismatch (cached={}, current={})",
            driver_version, expected_driver_version
        ));
    }
    if workspace_bytes != expected_workspace_bytes {
        return Err(format!(
            "workspace_bytes mismatch (cached={}, current={})",
            workspace_bytes, expected_workspace_bytes
        ));
    }

    let expected_len = count
        .checked_mul(CACHE_ENTRY_LEN)
        .and_then(|n| n.checked_add(CACHE_HEADER_LEN))
        .ok_or_else(|| "entry count overflow".to_string())?;
    if bytes.len() != expected_len {
        return Err(format!(
            "corrupt/truncated payload (got {} bytes, expected {} for {} entries)",
            bytes.len(),
            expected_len,
            count
        ));
    }

    let mut entries = HashMap::with_capacity(count);
    let mut offset = CACHE_HEADER_LEN;
    for _ in 0..count {
        let m_pad = i32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());
        let n = i32::from_le_bytes(bytes[offset + 4..offset + 8].try_into().unwrap());
        let k = i32::from_le_bytes(bytes[offset + 8..offset + 12].try_into().unwrap());
        offset += 12;

        let mut algo_data = [0u64; 8];
        for word in &mut algo_data {
            *word = u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap());
            offset += 8;
        }
        if is_valid_algo_data(&algo_data) {
            entries.insert((m_pad, n, k), algo_data);
        }
    }

    Ok(entries)
}

fn load_plan_cache_file(
    path: &Path,
    driver_version: i32,
    workspace_bytes: u64,
) -> HashMap<(i32, i32, i32), [u64; 8]> {
    match fs::read(path) {
        Ok(bytes) => match deserialize_plan_cache(&bytes, driver_version, workspace_bytes) {
            Ok(entries) => entries,
            Err(reason) => {
                eprintln!(
                    "[cublaslt] ignoring plan cache {}: {}",
                    path.display(),
                    reason
                );
                HashMap::new()
            }
        },
        Err(err) if err.kind() == io::ErrorKind::NotFound => HashMap::new(),
        Err(err) => {
            eprintln!(
                "[cublaslt] failed to read plan cache {}: {}",
                path.display(),
                err
            );
            HashMap::new()
        }
    }
}

fn temp_cache_path(path: &Path) -> PathBuf {
    let mut tmp = path.as_os_str().to_os_string();
    tmp.push(format!(".tmp.{}", std::process::id()));
    PathBuf::from(tmp)
}

fn save_plan_cache_atomic(
    path: &Path,
    driver_version: i32,
    workspace_bytes: u64,
    entries: &HashMap<(i32, i32, i32), [u64; 8]>,
) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let bytes = serialize_plan_cache(driver_version, workspace_bytes, entries);
    let tmp_path = temp_cache_path(path);
    if let Err(err) = fs::write(&tmp_path, &bytes) {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }
    if let Err(err) = fs::rename(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }
    Ok(())
}

struct CublasLtNvfp4Plan {
    desc: cublasLtMatmulDesc_t,
    lay_a: cublasLtMatrixLayout_t,
    lay_b: cublasLtMatrixLayout_t,
    lay_d: cublasLtMatrixLayout_t,
    algo: cublasLtMatmulAlgo_t,
    from_cache: bool,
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
    plans: HashMap<(i32, i32, i32), CublasLtNvfp4Plan>,
    cache_path: Option<PathBuf>,
    driver_version: i32,
    cached_algos: HashMap<(i32, i32, i32), [u64; 8]>,
    cache_dirty: bool,
    cache_hits: usize,
    cache_misses: usize,
}

impl CublasLtNvfp4Engine {
    pub fn new() -> Result<Self> {
        let mut lt: cublasLtHandle_t = ptr::null_mut();
        cublas_check(unsafe { cublasLtCreate(&mut lt) }, "cublasLtCreate")?;
        let ws = DeviceBuf::alloc(32 * 1024 * 1024)?;
        let dummy_scale = DeviceBuf::alloc_zeroed(64)?;
        let driver_version = crate::cuda_ffi::driver_version().unwrap_or(0);
        let cache_path = resolve_cache_path();
        let cached_algos = cache_path
            .as_deref()
            .map(|p| load_plan_cache_file(p, driver_version, ws.len() as u64))
            .unwrap_or_default();
        Ok(Self {
            lt,
            ws,
            dummy_scale,
            plans: HashMap::new(),
            cache_path,
            driver_version,
            cached_algos,
            cache_dirty: false,
            cache_hits: 0,
            cache_misses: 0,
        })
    }

    pub fn cache_stats(&self) -> (usize, usize) {
        (self.cache_hits, self.cache_misses)
    }

    pub fn flush_cache(&mut self) {
        if !self.cache_dirty {
            return;
        }
        self.cache_dirty = false;
        if let Some(ref path) = self.cache_path {
            if let Err(err) = save_plan_cache_atomic(
                path,
                self.driver_version,
                self.ws.len() as u64,
                &self.cached_algos,
            ) {
                eprintln!(
                    "[cublaslt] failed to save plan cache {}: {}",
                    path.display(),
                    err
                );
            }
        }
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
        let key = (m_pad, n, k);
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

        let ws_bytes = self.ws.len();
        if let Some(algo_data) = self.cached_algos.get(&key).copied() {
            if is_valid_algo_data(&algo_data) {
                let cached_algo = cublasLtMatmulAlgo_t { data: algo_data };
                let mut valid = true;
                if let Some((tune_w, tx, txs, ty, stream)) = tune {
                    if !tune_w.is_empty() {
                        let a0 = tune_w[0]
                            .s_swz
                            .as_ref()
                            .ok_or_else(|| {
                                anyhow!("Missing swizzled weight scale during cache validation")
                            })?
                            .as_ptr();
                        let alpha: f32 = 1.0;
                        let beta: f32 = 0.0;
                        let st = unsafe {
                            cublas_check(
                                cublasLtMatmulDescSetAttribute(
                                    desc,
                                    CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                                    &a0 as *const *const c_void as *const c_void,
                                    std::mem::size_of::<*const c_void>(),
                                ),
                                "set A_SCALE_POINTER (cache check)",
                            )?;
                            cublas_check(
                                cublasLtMatmulDescSetAttribute(
                                    desc,
                                    CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                                    &txs as *const *const c_void as *const c_void,
                                    std::mem::size_of::<*const c_void>(),
                                ),
                                "set B_SCALE_POINTER (cache check)",
                            )?;
                            cublasLtMatmul(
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
                                &cached_algo,
                                self.ws.as_mut_ptr(),
                                ws_bytes,
                                stream,
                            )
                        };
                        if st != CUBLAS_STATUS_SUCCESS {
                            eprintln!(
                                "[cublaslt] cached algo failed validation (status={}) for M_pad={}, N={}, K={}; falling back to live autotune",
                                st, m_pad, n, k
                            );
                            valid = false;
                        }
                    }
                }
                if valid {
                    self.cache_hits += 1;
                    let plan = CublasLtNvfp4Plan {
                        desc,
                        lay_a,
                        lay_b,
                        lay_d,
                        algo: cached_algo,
                        from_cache: true,
                    };
                    self.plans.insert(key, plan);
                    return Ok(self.plans.get(&key).unwrap());
                }
            } else {
                eprintln!(
                    "[cublaslt] cached algo is all-zero for M_pad={}, N={}, K={}; falling back to live autotune",
                    m_pad, n, k
                );
            }
            self.cached_algos.remove(&key);
            self.cache_dirty = true;
        }

        self.cache_misses += 1;

        let mut pref: cublasLtMatmulPreference_t = ptr::null_mut();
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

        let chosen_algo = res[best].algo;
        if is_valid_algo_data(&chosen_algo.data) {
            self.cached_algos.insert(key, chosen_algo.data);
            self.cache_dirty = true;
            self.flush_cache();
        }

        let plan = CublasLtNvfp4Plan {
            desc,
            lay_a,
            lay_b,
            lay_d,
            algo: chosen_algo,
            from_cache: false,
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
        let key = (m_pad, n, k);
        let a_scale = w
            .s_swz
            .as_ref()
            .ok_or_else(|| anyhow!("missing swizzled scale buffer"))?
            .as_ptr();
        let b_scale = x_swz;
        let alpha: f32 = w.s2 * w.x_s2;
        let beta: f32 = 0.0;
        let ws_bytes = self.ws.len();
        let mut st;
        let was_from_cache;
        {
            let p = self.plans.get(&key).unwrap();
            was_from_cache = p.from_cache;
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
                st = cublasLtMatmul(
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
                );
            }
        }
        if st != CUBLAS_STATUS_SUCCESS && was_from_cache {
            eprintln!(
                "[cublaslt] cached algo failed at matmul (status={}) for M_pad={}, N={}, K={}; falling back to live heuristic",
                st, m_pad, n, k
            );
            self.plans.remove(&key);
            self.cached_algos.remove(&key);
            self.cache_dirty = true;
            let _ = self.get_or_create_plan(m_pad, n, k, None)?;
            let p = self.plans.get(&key).unwrap();
            unsafe {
                cublas_check(
                    cublasLtMatmulDescSetAttribute(
                        p.desc,
                        CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                        &a_scale as *const *const c_void as *const c_void,
                        std::mem::size_of::<*const c_void>(),
                    ),
                    "set A_SCALE_POINTER (fallback)",
                )?;
                cublas_check(
                    cublasLtMatmulDescSetAttribute(
                        p.desc,
                        CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                        &b_scale as *const *const c_void as *const c_void,
                        std::mem::size_of::<*const c_void>(),
                    ),
                    "set B_SCALE_POINTER (fallback)",
                )?;
                st = cublasLtMatmul(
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
                );
            }
        }
        cublas_check(st, "cublasLtMatmul(NVFP4)")?;
        Ok(())
    }
}

impl Drop for CublasLtNvfp4Engine {
    fn drop(&mut self) {
        self.flush_cache();
        self.plans.clear();
        if !self.lt.is_null() {
            unsafe {
                let _ = cublasLtDestroy(self.lt);
            }
            self.lt = ptr::null_mut();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn sample_entries() -> HashMap<(i32, i32, i32), [u64; 8]> {
        let mut map = HashMap::new();
        map.insert(
            (128, 4096, 4096),
            [1, 2, 3, 4, 5, 6, 7, 8],
        );
        map.insert(
            (16, 11008, 4096),
            [
                0xdead_beef_cafe_babe,
                0x1122_3344_5566_7788,
                0,
                42,
                0,
                0,
                99,
                u64::MAX,
            ],
        );
        map
    }

    fn unique_temp_dir(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!(
            "muse_cublaslt_cache_test_{}_{}_{}",
            label,
            std::process::id(),
            nanos
        ))
    }

    #[test]
    fn test_round_trip_serialization() {
        let driver_ver = 12080;
        let ws_bytes = 32 * 1024 * 1024u64;
        let entries = sample_entries();

        let bytes = serialize_plan_cache(driver_ver, ws_bytes, &entries);
        assert_eq!(bytes.len(), CACHE_HEADER_LEN + entries.len() * CACHE_ENTRY_LEN);
        assert_eq!(&bytes[0..8], CACHE_MAGIC);

        let decoded = deserialize_plan_cache(&bytes, driver_ver, ws_bytes)
            .expect("round-trip deserialization must succeed");
        assert_eq!(decoded, entries);
    }

    #[test]
    fn test_invalidation_on_driver_version_mismatch() {
        let ws_bytes = 32 * 1024 * 1024u64;
        let entries = sample_entries();
        let bytes = serialize_plan_cache(12080, ws_bytes, &entries);

        let err = deserialize_plan_cache(&bytes, 12090, ws_bytes)
            .expect_err("driver_version mismatch must invalidate cache");
        assert!(err.contains("driver_version mismatch"));
    }

    #[test]
    fn test_invalidation_on_workspace_bytes_mismatch() {
        let driver_ver = 12080;
        let entries = sample_entries();
        let bytes = serialize_plan_cache(driver_ver, 32 * 1024 * 1024, &entries);

        let err = deserialize_plan_cache(&bytes, driver_ver, 64 * 1024 * 1024)
            .expect_err("workspace_bytes mismatch must invalidate cache");
        assert!(err.contains("workspace_bytes mismatch"));
    }

    #[test]
    fn test_corrupt_and_truncated_graceful_fallback() {
        let driver_ver = 12080;
        let ws_bytes = 32 * 1024 * 1024u64;
        let valid = serialize_plan_cache(driver_ver, ws_bytes, &sample_entries());

        assert!(deserialize_plan_cache(&valid[..10], driver_ver, ws_bytes).is_err());

        let mut bad_magic = valid.clone();
        bad_magic[0] = b'X';
        assert!(deserialize_plan_cache(&bad_magic, driver_ver, ws_bytes).is_err());

        assert!(deserialize_plan_cache(&valid[..valid.len() - 5], driver_ver, ws_bytes).is_err());

        let mut extra = valid.clone();
        extra.push(0xAA);
        assert!(deserialize_plan_cache(&extra, driver_ver, ws_bytes).is_err());

        let dir = unique_temp_dir("corrupt");
        fs::create_dir_all(&dir).unwrap();
        let corrupt_path = dir.join("cublaslt_plans.bin");
        fs::write(&corrupt_path, &valid[..valid.len() - 7]).unwrap();

        let loaded = load_plan_cache_file(&corrupt_path, driver_ver, ws_bytes);
        assert!(loaded.is_empty());

        let missing = load_plan_cache_file(&dir.join("missing.bin"), driver_ver, ws_bytes);
        assert!(missing.is_empty());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_atomic_save_and_reload() {
        let driver_ver = 12080;
        let ws_bytes = 32 * 1024 * 1024u64;
        let dir = unique_temp_dir("atomic");
        let path = dir.join("nested").join("cublaslt_plans.bin");

        let mut entries = sample_entries();
        save_plan_cache_atomic(&path, driver_ver, ws_bytes, &entries)
            .expect("atomic save must succeed");
        assert!(path.exists());
        assert!(!temp_cache_path(&path).exists());

        let loaded = load_plan_cache_file(&path, driver_ver, ws_bytes);
        assert_eq!(loaded, entries);

        entries.insert((64, 2048, 8192), [9, 8, 7, 6, 5, 4, 3, 2]);
        save_plan_cache_atomic(&path, driver_ver, ws_bytes, &entries)
            .expect("atomic overwrite must succeed");
        assert!(!temp_cache_path(&path).exists());

        let reloaded = load_plan_cache_file(&path, driver_ver, ws_bytes);
        assert_eq!(reloaded, entries);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_resolve_cache_path_env_precedence() {
        assert_eq!(
            resolve_cache_path_from(Some("0"), Some("/xdg"), Some("/home/u")),
            None
        );
        assert_eq!(
            resolve_cache_path_from(Some("off"), Some("/xdg"), Some("/home/u")),
            None
        );
        assert_eq!(
            resolve_cache_path_from(Some("OFF"), Some("/xdg"), Some("/home/u")),
            None
        );
        assert_eq!(
            resolve_cache_path_from(Some("/custom/plans.bin"), Some("/xdg"), Some("/home/u")),
            Some(PathBuf::from("/custom/plans.bin"))
        );
        assert_eq!(
            resolve_cache_path_from(None, Some("/xdg"), Some("/home/u")),
            Some(PathBuf::from("/xdg/muse-glimmer-5090/cublaslt_plans.bin"))
        );
        assert_eq!(
            resolve_cache_path_from(None, None, Some("/home/u")),
            Some(PathBuf::from("/home/u/.cache/muse-glimmer-5090/cublaslt_plans.bin"))
        );
        assert_eq!(resolve_cache_path_from(None, None, None), None);
    }
}
