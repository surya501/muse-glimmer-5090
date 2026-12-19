use anyhow::{Context, Result};
use serde_json::Value;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct ModelTokenConfig {
    pub bos_token_id: Option<i32>,
    pub eos_token_ids: Vec<i32>,
}

fn collect_token_ids(val: &Value, out: &mut Vec<i32>) {
    match val {
        Value::Number(n) => {
            if let Some(id) = n.as_i64() {
                let id = id as i32;
                if !out.contains(&id) {
                    out.push(id);
                }
            }
        }
        Value::Array(arr) => {
            for item in arr {
                if let Some(id) = item.as_i64() {
                    let id = id as i32;
                    if !out.contains(&id) {
                        out.push(id);
                    }
                }
            }
        }
        _ => {}
    }
}

pub fn load_token_config(target_dir: &Path) -> Result<ModelTokenConfig> {
    let config_path = target_dir.join("config.json");
    let raw = fs::read_to_string(&config_path)
        .with_context(|| format!("Failed to read {}", config_path.display()))?;
    let cfg: Value = serde_json::from_str(&raw)
        .with_context(|| format!("Failed to parse {}", config_path.display()))?;

    let mut eos_token_ids = Vec::new();
    let mut bos_token_id = None;

    if let Some(v) = cfg.get("bos_token_id").and_then(|v| v.as_i64()) {
        bos_token_id = Some(v as i32);
    }
    if let Some(v) = cfg.get("eos_token_id") {
        collect_token_ids(v, &mut eos_token_ids);
    }

    if let Some(tc) = cfg.get("text_config") {
        if bos_token_id.is_none() {
            if let Some(v) = tc.get("bos_token_id").and_then(|v| v.as_i64()) {
                bos_token_id = Some(v as i32);
            }
        }
        if let Some(v) = tc.get("eos_token_id") {
            collect_token_ids(v, &mut eos_token_ids);
        }
    }

    let gen_cfg_path = target_dir.join("generation_config.json");
    if gen_cfg_path.exists() {
        if let Ok(gen_raw) = fs::read_to_string(&gen_cfg_path) {
            if let Ok(gen_cfg) = serde_json::from_str::<Value>(&gen_raw) {
                if bos_token_id.is_none() {
                    if let Some(v) = gen_cfg.get("bos_token_id").and_then(|v| v.as_i64()) {
                        bos_token_id = Some(v as i32);
                    }
                }
                if let Some(v) = gen_cfg.get("eos_token_id") {
                    collect_token_ids(v, &mut eos_token_ids);
                }
            }
        }
    }

    if eos_token_ids.is_empty() {
        // Fallback to Muse-Glimmer default EOS IDs if absent from config.json
        eos_token_ids.extend_from_slice(&[200001, 200008]);
    }

    Ok(ModelTokenConfig {
        bos_token_id,
        eos_token_ids,
    })
}
