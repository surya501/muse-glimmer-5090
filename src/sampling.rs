//! Pure-Rust sampling configuration, validation, seeded PRNG, per-slot token history,
//! and exact speculative rejection-sampling helpers.
//!
//! # TODO(cuda): Target Logit-Warping & Sampling Kernel
//!
//! Non-greedy sampling, repetition/presence/frequency penalties, and `top_logprobs`
//! require a fused CUDA kernel on the RTX 5090 (`sm_120a`) target verification logits:
//!
//! ```text
//! TODO(cuda): muse_target_sample_logits_bf16
//!   Inputs:
//!     - buf_logits      : bf16[T_verify, VOCAB_SIZE]  (target LM-head output)
//!     - draft_tokens    : i32[T_verify]               (speculative proposal token per verify slot)
//!     - slot_map        : i32[T_verify]               (batch slot index per ragged verify token)
//!     - sparse_history  : (i32, u32)[] + offsets      (per-slot TokenHistory::as_sparse_pairs())
//!     - params          : SamplingParams[]            (per-slot temperature, top_p, top_k, min_p,
//!                                                      repetition/presence/frequency penalties)
//!     - rng_u           : f32[T_verify]               (uniform [0, 1) draws from SlotRng)
//!   Pipeline per verify row t in 0..T_verify:
//!     1. Apply repetition_penalty, presence_penalty, and frequency_penalty using sparse_history.
//!     2. Divide logits by temperature (> 0.0) and compute stable softmax probabilities.
//!     3. Filter distribution by min_p, top_k, and top_p (nucleus) and renormalize p_target.
//!     4. Record p_target(draft_tokens[t]) for exact Leviathan/Chen rejection sampling against
//!        q_draft recovered via step_proposal_probs(d_surv_probs).
//!     5. Sample residual/bonus token from p_target (or norm(max(0, p_target - q_draft))) using rng_u[t].
//!     6. Optionally emit top_logprobs (up to 20 (token_id, logprob) pairs) when requested.
//!   Outputs:
//!     - p_target_draft  : f32[T_verify]               (target probability of draft_tokens[t])
//!     - sampled_tok     : i32[T_verify]               (sampled residual/bonus token)
//!     - top_logprobs    : optional (i32, f32)[T_verify, top_k_lp]
//! ```

use serde::Deserialize;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

/// OpenAI-compatible sampling request fields (all optional; missing or `null` falls back to defaults).
#[derive(Debug, Default, Clone, Deserialize)]
pub struct SamplingRequest {
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub min_p: Option<f32>,
    #[serde(default)]
    pub repetition_penalty: Option<f32>,
    #[serde(default)]
    pub presence_penalty: Option<f32>,
    #[serde(default)]
    pub frequency_penalty: Option<f32>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub logprobs: Option<bool>,
    #[serde(default)]
    pub top_logprobs: Option<usize>,
}

impl SamplingRequest {
    pub fn into_params(self) -> SamplingParams {
        let defaults = SamplingParams::default();
        SamplingParams {
            temperature: self.temperature.unwrap_or(defaults.temperature),
            top_p: self.top_p.unwrap_or(defaults.top_p),
            top_k: self.top_k.unwrap_or(defaults.top_k),
            min_p: self.min_p.unwrap_or(defaults.min_p),
            repetition_penalty: self
                .repetition_penalty
                .unwrap_or(defaults.repetition_penalty),
            presence_penalty: self.presence_penalty.unwrap_or(defaults.presence_penalty),
            frequency_penalty: self.frequency_penalty.unwrap_or(defaults.frequency_penalty),
            seed: self.seed,
            logprobs: self.logprobs.unwrap_or(defaults.logprobs),
            top_logprobs: self.top_logprobs,
        }
    }
}

/// Validated sampling controls for a single generation request.
#[derive(Debug, Clone, PartialEq)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub seed: Option<u64>,
    pub logprobs: bool,
    pub top_logprobs: Option<usize>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            seed: None,
            logprobs: false,
            top_logprobs: None,
        }
    }
}

impl SamplingParams {
    /// Validate all numeric ranges and finiteness constraints.
    pub fn validate(&self) -> Result<(), String> {
        if !self.temperature.is_finite() || !(0.0..=2.0).contains(&self.temperature) {
            return Err(format!(
                "Invalid `temperature` ({}): expected a finite value in [0.0, 2.0].",
                self.temperature
            ));
        }
        if !self.top_p.is_finite() || self.top_p <= 0.0 || self.top_p > 1.0 {
            return Err(format!(
                "Invalid `top_p` ({}): expected a finite value in (0.0, 1.0].",
                self.top_p
            ));
        }
        if !self.min_p.is_finite() || !(0.0..=1.0).contains(&self.min_p) {
            return Err(format!(
                "Invalid `min_p` ({}): expected a finite value in [0.0, 1.0].",
                self.min_p
            ));
        }
        if !self.repetition_penalty.is_finite() || self.repetition_penalty <= 0.0 {
            return Err(format!(
                "Invalid `repetition_penalty` ({}): expected a finite value > 0.0.",
                self.repetition_penalty
            ));
        }
        if !self.presence_penalty.is_finite() || !(-2.0..=2.0).contains(&self.presence_penalty) {
            return Err(format!(
                "Invalid `presence_penalty` ({}): expected a finite value in [-2.0, 2.0].",
                self.presence_penalty
            ));
        }
        if !self.frequency_penalty.is_finite() || !(-2.0..=2.0).contains(&self.frequency_penalty) {
            return Err(format!(
                "Invalid `frequency_penalty` ({}): expected a finite value in [-2.0, 2.0].",
                self.frequency_penalty
            ));
        }
        if let Some(n) = self.top_logprobs {
            if n > 20 {
                return Err(format!(
                    "Invalid `top_logprobs` ({}): expected a value <= 20.",
                    n
                ));
            }
        }
        Ok(())
    }

    /// Returns `true` when the request can execute on the fast greedy argmax path.
    pub fn is_greedy(&self) -> bool {
        self.temperature == 0.0
            && self.repetition_penalty == 1.0
            && self.presence_penalty == 0.0
            && self.frequency_penalty == 0.0
            && !self.logprobs
            && self.top_logprobs.is_none()
    }
}

static DEFAULT_SEED_COUNTER: AtomicU64 = AtomicU64::new(1);

fn default_entropy_seed() -> u64 {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0x243f_6a88_85a3_08d3);
    let seq = DEFAULT_SEED_COUNTER.fetch_add(1, Ordering::Relaxed);
    nanos ^ seq.wrapping_mul(0x9e37_79b9_7f4a_7c15)
}

/// Deterministic SplitMix64 per-slot PRNG for reproducible stochastic sampling.
// Scaffolding wired for the upcoming TODO(cuda) target logit-sampling kernel.
#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct SlotRng {
    state: u64,
}

#[allow(dead_code)]
impl SlotRng {
    pub fn new(seed: Option<u64>) -> Self {
        Self {
            state: seed.unwrap_or_else(default_entropy_seed),
        }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform `f32` sample in `[0.0, 1.0)` using the top 24 random bits.
    pub fn next_f32(&mut self) -> f32 {
        const INV_2_24: f32 = 1.0 / ((1u32 << 24) as f32);
        ((self.next_u64() >> 40) as f32) * INV_2_24
    }
}

/// Per-slot sparse token frequency table for repetition, presence, and frequency penalties.
// Scaffolding wired for the upcoming TODO(cuda) target logit-sampling kernel.
#[allow(dead_code)]
#[derive(Debug, Default, Clone)]
pub struct TokenHistory {
    counts: HashMap<i32, u32>,
}

#[allow(dead_code)]
impl TokenHistory {
    pub fn new() -> Self {
        Self {
            counts: HashMap::new(),
        }
    }

    pub fn record_token(&mut self, token_id: i32) {
        let entry = self.counts.entry(token_id).or_insert(0);
        *entry = entry.saturating_add(1);
    }

    pub fn record_slice(&mut self, tokens: &[i32]) {
        for &tok in tokens {
            self.record_token(tok);
        }
    }

    pub fn clear(&mut self) {
        self.counts.clear();
    }

    /// Return `(token_id, count)` pairs sorted by `token_id` for deterministic GPU upload.
    pub fn as_sparse_pairs(&self) -> Vec<(i32, u32)> {
        let mut pairs: Vec<(i32, u32)> = self.counts.iter().map(|(&k, &v)| (k, v)).collect();
        pairs.sort_unstable_by_key(|&(tok, _)| tok);
        pairs
    }
}

/// Exact Leviathan/Chen speculative rejection test.
///
/// Accepts the draft token with probability `min(1.0, p_target / max(q_draft, 1e-12))`
/// given a uniform draw `u` in `[0.0, 1.0)`.
// Scaffolding wired for the upcoming TODO(cuda) target logit-sampling kernel.
#[allow(dead_code)]
pub fn speculative_accept(p_target: f32, q_draft: f32, u: f32) -> bool {
    u < (p_target / q_draft.max(1e-12)).min(1.0)
}

/// Recover per-step draft proposal probabilities `q_draft[j] = surv[j] / surv[j - 1]`
/// from DSpark's cumulative survival probabilities (`d_surv_probs`).
// Scaffolding wired for the upcoming TODO(cuda) target logit-sampling kernel.
#[allow(dead_code)]
pub fn step_proposal_probs(cum_surv: &[f32]) -> Vec<f32> {
    let mut out = Vec::with_capacity(cum_surv.len());
    let mut prev = 1.0f32;
    for &s in cum_surv {
        let q = if prev <= 1e-12 {
            0.0
        } else {
            (s / prev).clamp(0.0, 1.0)
        };
        out.push(q);
        prev = s;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_params_are_valid_and_greedy() {
        let p = SamplingParams::default();
        assert!(p.validate().is_ok());
        assert!(p.is_greedy());
    }

    #[test]
    fn sampling_request_deserializes_omitted_and_null_fields() {
        let req: SamplingRequest =
            serde_json::from_str(r#"{"temperature": null, "top_p": 0.9}"#).unwrap();
        let params = req.into_params();
        assert_eq!(params.temperature, 0.0);
        assert_eq!(params.top_p, 0.9);
        assert_eq!(params.top_k, 0);
        assert_eq!(params.min_p, 0.0);
        assert_eq!(params.repetition_penalty, 1.0);
        assert!(params.validate().is_ok());
        assert!(params.is_greedy());
    }

    #[test]
    fn validate_checks_all_bounds_and_finiteness() {
        let mut p = SamplingParams::default();
        p.temperature = -0.1;
        assert!(p.validate().is_err());
        p.temperature = 2.01;
        assert!(p.validate().is_err());
        p.temperature = f32::NAN;
        assert!(p.validate().is_err());
        p.temperature = 2.0;
        assert!(p.validate().is_ok());

        p.top_p = 0.0;
        assert!(p.validate().is_err());
        p.top_p = 1.01;
        assert!(p.validate().is_err());
        p.top_p = f32::INFINITY;
        assert!(p.validate().is_err());
        p.top_p = 0.95;
        assert!(p.validate().is_ok());

        p.min_p = -0.01;
        assert!(p.validate().is_err());
        p.min_p = 1.01;
        assert!(p.validate().is_err());
        p.min_p = 0.05;
        assert!(p.validate().is_ok());

        p.repetition_penalty = 0.0;
        assert!(p.validate().is_err());
        p.repetition_penalty = -1.0;
        assert!(p.validate().is_err());
        p.repetition_penalty = 1.15;
        assert!(p.validate().is_ok());

        p.presence_penalty = -2.1;
        assert!(p.validate().is_err());
        p.presence_penalty = 2.1;
        assert!(p.validate().is_err());
        p.presence_penalty = -2.0;
        assert!(p.validate().is_ok());

        p.frequency_penalty = -2.1;
        assert!(p.validate().is_err());
        p.frequency_penalty = 2.1;
        assert!(p.validate().is_err());
        p.frequency_penalty = 2.0;
        assert!(p.validate().is_ok());

        p.top_logprobs = Some(21);
        assert!(p.validate().is_err());
        p.top_logprobs = Some(20);
        assert!(p.validate().is_ok());
    }

    #[test]
    fn is_greedy_detects_non_greedy_controls() {
        let base = SamplingParams::default();
        assert!(base.is_greedy());

        let mut p = base.clone();
        p.temperature = 0.7;
        assert!(!p.is_greedy());

        let mut p = base.clone();
        p.repetition_penalty = 1.1;
        assert!(!p.is_greedy());

        let mut p = base.clone();
        p.presence_penalty = 0.5;
        assert!(!p.is_greedy());

        let mut p = base.clone();
        p.frequency_penalty = -0.2;
        assert!(!p.is_greedy());

        let mut p = base.clone();
        p.logprobs = true;
        assert!(!p.is_greedy());

        let mut p = base.clone();
        p.top_logprobs = Some(5);
        assert!(!p.is_greedy());

        // Seed, top_p, top_k, min_p with temperature == 0 and no penalties/logprobs stay greedy.
        let mut p = base;
        p.seed = Some(42);
        p.top_p = 0.9;
        p.top_k = 40;
        p.min_p = 0.05;
        assert!(p.is_greedy());
    }

    #[test]
    fn slot_rng_is_deterministic_and_in_unit_interval() {
        let mut a = SlotRng::new(Some(12345));
        let mut b = SlotRng::new(Some(12345));
        let mut c = SlotRng::new(Some(54321));

        let mut any_diff_c = false;
        for _ in 0..256 {
            let va = a.next_f32();
            let vb = b.next_f32();
            let vc = c.next_f32();
            assert_eq!(va, vb);
            assert!((0.0..1.0).contains(&va));
            assert!((0.0..1.0).contains(&vc));
            if va != vc {
                any_diff_c = true;
            }
        }
        assert!(any_diff_c);
    }

    #[test]
    fn token_history_tracks_and_clears_counts() {
        let mut h = TokenHistory::new();
        h.record_slice(&[10, 5, 10, 42]);
        h.record_token(5);
        h.record_token(10);
        assert_eq!(h.as_sparse_pairs(), vec![(5, 2), (10, 3), (42, 1)]);

        h.clear();
        assert!(h.as_sparse_pairs().is_empty());
    }

    #[test]
    fn speculative_accept_matches_leviathan_chen_rule() {
        // When p_target >= q_draft, acceptance probability is 1.0 (any u in [0, 1) accepts).
        assert!(speculative_accept(0.8, 0.5, 0.999999));
        assert!(speculative_accept(0.5, 0.5, 0.999999));

        // When p_target < q_draft, threshold is p_target / q_draft.
        assert!(speculative_accept(0.25, 0.5, 0.49));
        assert!(!speculative_accept(0.25, 0.5, 0.51));

        // Zero target probability always rejects for u >= 0.
        assert!(!speculative_accept(0.0, 0.5, 0.0));

        // Near-zero draft probability does not produce NaN/inf division issues.
        assert!(speculative_accept(1e-6, 0.0, 0.5));
    }

    #[test]
    fn step_proposal_probs_recovers_per_step_probabilities() {
        assert!(step_proposal_probs(&[]).is_empty());

        let q_expected = [0.9f32, 0.8, 0.5, 0.25];
        let mut cum = Vec::new();
        let mut acc = 1.0f32;
        for &q in &q_expected {
            acc *= q;
            cum.push(acc);
        }
        let recovered = step_proposal_probs(&cum);
        assert_eq!(recovered.len(), q_expected.len());
        for (got, want) in recovered.iter().zip(q_expected.iter()) {
            assert!((got - want).abs() < 1e-6, "got {got}, want {want}");
        }

        // Zero survival tail stays 0.0 without NaN.
        let tail = step_proposal_probs(&[0.5, 0.0, 0.0]);
        assert!((tail[0] - 0.5).abs() < 1e-6);
        assert_eq!(tail[1], 0.0);
        assert_eq!(tail[2], 0.0);
    }
}
