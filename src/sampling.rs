//! Pure-Rust sampling configuration, validation, seeded PRNG, per-slot token history,
//! target BF16 logit-warping, and exact Leviathan-Chen speculative rejection sampling.
//!
//! When all active slots use greedy decoding (`SamplingParams::is_greedy()`), the engine
//! stays on the zero-overhead GPU argmax fast path (`d_verify_ids`) without copying logits
//! to host memory. When any active slot requests non-greedy sampling (`temperature > 0`) or
//! repetition/presence/frequency penalties, only that slot's verified BF16 logit rows are
//! copied D2H and verified via exact Leviathan-Chen rejection sampling.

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

    /// Returns `true` when any token-history penalty is enabled.
    pub fn has_penalties(&self) -> bool {
        self.repetition_penalty != 1.0
            || self.presence_penalty != 0.0
            || self.frequency_penalty != 0.0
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
#[derive(Debug, Clone)]
pub struct SlotRng {
    state: u64,
}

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
#[derive(Debug, Default, Clone)]
pub struct TokenHistory {
    counts: HashMap<i32, u32>,
}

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

    pub fn is_empty(&self) -> bool {
        self.counts.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = (i32, u32)> + '_ {
        self.counts.iter().map(|(&k, &v)| (k, v))
    }

    /// Return `(token_id, count)` pairs sorted by `token_id` for deterministic inspection.
    #[allow(dead_code)]
    pub fn as_sparse_pairs(&self) -> Vec<(i32, u32)> {
        let mut pairs: Vec<(i32, u32)> = self.counts.iter().map(|(&k, &v)| (k, v)).collect();
        pairs.sort_unstable_by_key(|&(tok, _)| tok);
        pairs
    }
}

/// Convert an IEEE-754 bfloat16 bit pattern to `f32`.
#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Convert an `f32` value to IEEE-754 bfloat16 bits (round-to-nearest-even).
#[cfg(test)]
#[inline]
pub fn f32_to_bf16(val: f32) -> u16 {
    let bits = val.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7fff + lsb;
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

/// Apply repetition, presence, and frequency penalties in-place to `logits` using sparse `history`.
pub fn apply_penalties(logits: &mut [f32], params: &SamplingParams, history: &TokenHistory) {
    if !params.has_penalties() || history.is_empty() {
        return;
    }
    let rep = params.repetition_penalty;
    let pres = params.presence_penalty;
    let freq = params.frequency_penalty;
    let vocab = logits.len();
    for (tok_id, count) in history.iter() {
        if tok_id < 0 || count == 0 {
            continue;
        }
        let idx = tok_id as usize;
        if idx >= vocab {
            continue;
        }
        let l = &mut logits[idx];
        if !l.is_finite() {
            continue;
        }
        if rep != 1.0 {
            if *l > 0.0 {
                *l /= rep;
            } else {
                *l *= rep;
            }
        }
        if pres != 0.0 {
            *l -= pres;
        }
        if freq != 0.0 {
            *l -= freq * (count as f32);
        }
    }
}

/// Transform raw (already-penalized) `logits` in-place into a normalized target probability
/// distribution according to `temperature`, `top_k`, `min_p`, and `top_p`.
pub fn logits_to_target_probs_in_place(buf: &mut [f32], params: &SamplingParams) {
    if buf.is_empty() {
        return;
    }

    // Temperature == 0.0 (e.g. greedy with penalties): point mass at argmax.
    if params.temperature == 0.0 {
        let mut best_idx = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (idx, &v) in buf.iter().enumerate() {
            if v.is_finite() && v > best_val {
                best_val = v;
                best_idx = idx;
            }
        }
        buf.fill(0.0);
        buf[best_idx] = 1.0;
        return;
    }

    let inv_temp = 1.0f32 / params.temperature;
    let mut max_val = f32::NEG_INFINITY;
    for v in buf.iter_mut() {
        if v.is_finite() {
            let scaled = *v * inv_temp;
            *v = scaled;
            if scaled > max_val {
                max_val = scaled;
            }
        } else {
            *v = f32::NEG_INFINITY;
        }
    }
    if !max_val.is_finite() {
        buf.fill(0.0);
        buf[0] = 1.0;
        return;
    }

    let mut sum = 0.0f64;
    for v in buf.iter_mut() {
        if v.is_finite() {
            let e = (*v - max_val).exp();
            *v = e;
            sum += e as f64;
        } else {
            *v = 0.0;
        }
    }
    if sum <= 0.0 || !sum.is_finite() {
        buf.fill(0.0);
        buf[0] = 1.0;
        return;
    }
    let inv_sum = (1.0 / sum) as f32;
    for p in buf.iter_mut() {
        *p *= inv_sum;
    }

    let needs_filter =
        (params.top_k > 0 && params.top_k < buf.len()) || params.min_p > 0.0 || params.top_p < 1.0;
    if !needs_filter {
        return;
    }

    let mut candidates: Vec<(usize, f32)> = buf
        .iter()
        .enumerate()
        .filter_map(|(i, &p)| if p > 0.0 { Some((i, p)) } else { None })
        .collect();
    if candidates.is_empty() {
        buf.fill(0.0);
        buf[0] = 1.0;
        return;
    }

    // 1. top_k filtering (O(V) selection).
    if params.top_k > 0 && params.top_k < candidates.len() {
        let k = params.top_k;
        candidates
            .select_nth_unstable_by(k, |a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        candidates.truncate(k);
    }

    // 2. min_p filtering relative to the top surviving probability.
    if params.min_p > 0.0 {
        let mut best = candidates[0];
        for &c in &candidates[1..] {
            if c.1 > best.1 || (c.1 == best.1 && c.0 < best.0) {
                best = c;
            }
        }
        let thresh = params.min_p * best.1;
        candidates.retain(|&(_, p)| p >= thresh);
        if candidates.is_empty() {
            candidates.push(best);
        }
    }

    // 3. top_p (nucleus) filtering on normalized surviving mass.
    if params.top_p < 1.0 {
        candidates.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let total: f64 = candidates.iter().map(|&(_, p)| p as f64).sum();
        let cutoff_mass = (params.top_p as f64) * total;
        let mut cum = 0.0f64;
        let mut keep = 1usize;
        for (i, &(_, p)) in candidates.iter().enumerate() {
            cum += p as f64;
            keep = i + 1;
            if cum >= cutoff_mass {
                break;
            }
        }
        candidates.truncate(keep);
    }

    // 4. Renormalize and write back to `buf`.
    buf.fill(0.0);
    let final_sum: f64 = candidates.iter().map(|&(_, p)| p as f64).sum();
    if final_sum <= 0.0 || !final_sum.is_finite() {
        buf[candidates[0].0] = 1.0;
        return;
    }
    let inv_final = 1.0 / final_sum;
    for &(idx, p) in &candidates {
        buf[idx] = ((p as f64) * inv_final) as f32;
    }
}

/// Convert a single BF16 logit row to a normalized target probability distribution in `probs_out`.
pub fn compute_target_probs_bf16(
    logits_bf16: &[u16],
    params: &SamplingParams,
    history: &TokenHistory,
    probs_out: &mut Vec<f32>,
) {
    probs_out.clear();
    probs_out.reserve(logits_bf16.len());
    probs_out.extend(logits_bf16.iter().map(|&bits| bf16_to_f32(bits)));
    apply_penalties(probs_out, params, history);
    logits_to_target_probs_in_place(probs_out, params);
}

/// Sample a token ID from a normalized probability distribution `probs` using `u in [0.0, 1.0)`.
pub fn sample_categorical(probs: &[f32], u: f32) -> i32 {
    if probs.is_empty() {
        return 0;
    }
    let target = (u.clamp(0.0, 1.0 - f32::EPSILON)) as f64;
    let mut cum = 0.0f64;
    let mut last_nonzero = 0usize;
    for (idx, &p) in probs.iter().enumerate() {
        if p > 0.0 {
            last_nonzero = idx;
            cum += p as f64;
            if target < cum {
                return idx as i32;
            }
        }
    }
    last_nonzero as i32
}

/// Sample a corrected token from the exact Leviathan-Chen residual distribution
/// `norm(max(0, p_target(x) - 1[x == rejected_tok])) = p_target(x) / (1 - p_target(rejected_tok))`
/// for `x != rejected_tok`.
pub fn sample_residual_one_hot(probs: &[f32], rejected_tok: i32, u: f32) -> i32 {
    if probs.is_empty() {
        return rejected_tok;
    }
    let rej = if rejected_tok >= 0 {
        Some(rejected_tok as usize)
    } else {
        None
    };
    let mut rem_sum = 0.0f64;
    for (idx, &p) in probs.iter().enumerate() {
        if Some(idx) != rej && p > 0.0 {
            rem_sum += p as f64;
        }
    }
    if rem_sum <= 0.0 {
        return rejected_tok;
    }
    let target = (u.clamp(0.0, 1.0 - f32::EPSILON)) as f64 * rem_sum;
    let mut cum = 0.0f64;
    let mut last_nonzero = rej.unwrap_or(0);
    for (idx, &p) in probs.iter().enumerate() {
        if Some(idx) != rej && p > 0.0 {
            last_nonzero = idx;
            cum += p as f64;
            if target < cum {
                return idx as i32;
            }
        }
    }
    last_nonzero as i32
}

/// Exact Leviathan-Chen speculative verification step for a deterministic (one-hot)
/// draft proposal `draft_tok` against target distribution `p_target`.
///
/// Since the draft model proposes a single deterministic candidate `d` (`q(d) = 1`, `q(x != d) = 0`),
/// accepting `d` with probability `min(1, p(d)/1) = p(d)` and on rejection sampling from
/// `r(x) = p(x) / (1 - p(d))` for `x != d` preserves the exact marginal target distribution `p(x)`.
///
/// Returns `Ok(())` if `draft_tok` is accepted, or `Err(corrected_tok)` if rejected.
pub fn speculative_verify_one_hot(
    p_target: &[f32],
    draft_tok: i32,
    rng: &mut SlotRng,
) -> Result<(), i32> {
    let p_draft = if draft_tok >= 0 && (draft_tok as usize) < p_target.len() {
        p_target[draft_tok as usize]
    } else {
        0.0
    };
    let u_accept = rng.next_f32();
    if speculative_accept(p_draft, 1.0, u_accept) {
        Ok(())
    } else {
        let u_res = rng.next_f32();
        Err(sample_residual_one_hot(p_target, draft_tok, u_res))
    }
}

/// Exact Leviathan/Chen speculative rejection test.
///
/// Accepts the draft token with probability `min(1.0, p_target / max(q_draft, 1e-12))`
/// given a uniform draw `u` in `[0.0, 1.0)`.
pub fn speculative_accept(p_target: f32, q_draft: f32, u: f32) -> bool {
    u < (p_target / q_draft.max(1e-12)).min(1.0)
}

/// Recover per-step draft proposal probabilities `q_draft[j] = surv[j] / surv[j - 1]`
/// from DSpark's cumulative survival probabilities (`d_surv_probs`).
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

    #[test]
    fn bf16_roundtrip_and_greedy_temperature_zero() {
        let raw = [0.5f32, 3.25, -1.5, 2.0];
        let bf16: Vec<u16> = raw.iter().map(|&v| f32_to_bf16(v)).collect();
        for (&r, &b) in raw.iter().zip(bf16.iter()) {
            assert!((bf16_to_f32(b) - r).abs() < 1e-2);
        }

        let params = SamplingParams::default();
        assert!(params.is_greedy());
        let mut probs = Vec::new();
        compute_target_probs_bf16(&bf16, &params, &TokenHistory::new(), &mut probs);
        assert_eq!(probs, vec![0.0, 1.0, 0.0, 0.0]);
        assert_eq!(sample_categorical(&probs, 0.0), 1);
        assert_eq!(sample_categorical(&probs, 0.9999), 1);
    }

    #[test]
    fn seeded_sampling_is_deterministic_and_distinct_seeds_diverge() {
        let logits_bf16: Vec<u16> = [1.0f32, 1.2, 0.9, 1.1, 0.8, 1.05]
            .iter()
            .map(|&v| f32_to_bf16(v))
            .collect();
        let params_a = SamplingParams {
            temperature: 0.9,
            seed: Some(2026),
            ..SamplingParams::default()
        };
        let params_b = SamplingParams {
            temperature: 0.9,
            seed: Some(9999),
            ..SamplingParams::default()
        };
        let mut probs = Vec::new();
        compute_target_probs_bf16(&logits_bf16, &params_a, &TokenHistory::new(), &mut probs);

        let mut rng_a1 = SlotRng::new(params_a.seed);
        let mut rng_a2 = SlotRng::new(params_a.seed);
        let mut rng_b = SlotRng::new(params_b.seed);

        let seq_a1: Vec<i32> = (0..64)
            .map(|_| sample_categorical(&probs, rng_a1.next_f32()))
            .collect();
        let seq_a2: Vec<i32> = (0..64)
            .map(|_| sample_categorical(&probs, rng_a2.next_f32()))
            .collect();
        let seq_b: Vec<i32> = (0..64)
            .map(|_| sample_categorical(&probs, rng_b.next_f32()))
            .collect();

        assert_eq!(seq_a1, seq_a2);
        assert_ne!(seq_a1, seq_b);
    }

    #[test]
    fn top_k_top_p_and_min_p_zero_out_excluded_tokens() {
        // Softmax at T=1.0 for [4.0, 3.0, 2.0, 1.0, 0.0]:
        // exp([0, -1, -2, -3, -4]) ~= [1.0, 0.3679, 0.1353, 0.0498, 0.0183]
        // normalized ~= [0.6364, 0.2341, 0.0861, 0.0317, 0.0117]
        let logits_bf16: Vec<u16> = [4.0f32, 3.0, 2.0, 1.0, 0.0]
            .iter()
            .map(|&v| f32_to_bf16(v))
            .collect();
        let history = TokenHistory::new();

        // top_k = 2 keeps only indices 0 and 1.
        let p_topk = SamplingParams {
            temperature: 1.0,
            top_k: 2,
            ..SamplingParams::default()
        };
        let mut probs = Vec::new();
        compute_target_probs_bf16(&logits_bf16, &p_topk, &history, &mut probs);
        assert!(probs[0] > 0.0 && probs[1] > 0.0);
        assert_eq!(probs[2], 0.0);
        assert_eq!(probs[3], 0.0);
        assert_eq!(probs[4], 0.0);
        let sum: f32 = probs.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5);

        // top_p = 0.85 keeps indices 0 (0.636) and 1 (cum 0.871 >= 0.85), zeroes 2..5.
        let p_topp = SamplingParams {
            temperature: 1.0,
            top_p: 0.85,
            ..SamplingParams::default()
        };
        compute_target_probs_bf16(&logits_bf16, &p_topp, &history, &mut probs);
        assert!(probs[0] > 0.0 && probs[1] > 0.0);
        assert_eq!(probs[2], 0.0);
        assert_eq!(probs[3], 0.0);
        assert_eq!(probs[4], 0.0);
        let sum: f32 = probs.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5);

        // min_p = 0.20 => threshold = 0.20 * 0.6364 = 0.1273; keeps 0 (0.636) and 1 (0.234),
        // excludes 2 (0.086), 3 (0.032), 4 (0.012).
        let p_minp = SamplingParams {
            temperature: 1.0,
            min_p: 0.20,
            ..SamplingParams::default()
        };
        compute_target_probs_bf16(&logits_bf16, &p_minp, &history, &mut probs);
        assert!(probs[0] > 0.0 && probs[1] > 0.0);
        assert_eq!(probs[2], 0.0);
        assert_eq!(probs[3], 0.0);
        assert_eq!(probs[4], 0.0);
        let sum: f32 = probs.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5);
    }

    #[test]
    fn penalties_lower_probabilities_of_seen_tokens() {
        let logits_bf16: Vec<u16> = [2.0f32, 2.0, -1.0, -1.0]
            .iter()
            .map(|&v| f32_to_bf16(v))
            .collect();
        let mut history = TokenHistory::new();
        history.record_slice(&[0, 0, 0, 2]); // tok 0 seen 3x, tok 2 seen 1x; toks 1 & 3 unseen

        // 1. repetition_penalty > 1.0 shrinks positive logit (tok 0) and deepens negative logit (tok 2).
        let p_rep = SamplingParams {
            temperature: 1.0,
            repetition_penalty: 1.5,
            ..SamplingParams::default()
        };
        let mut probs = Vec::new();
        compute_target_probs_bf16(&logits_bf16, &p_rep, &history, &mut probs);
        assert!(
            probs[0] < probs[1],
            "p[0]={} should be < p[1]={}",
            probs[0],
            probs[1]
        );
        assert!(
            probs[2] < probs[3],
            "p[2]={} should be < p[3]={}",
            probs[2],
            probs[3]
        );

        // 2. presence_penalty lowers seen tokens (0 and 2) equally regardless of count.
        let p_pres = SamplingParams {
            temperature: 1.0,
            presence_penalty: 1.0,
            ..SamplingParams::default()
        };
        compute_target_probs_bf16(&logits_bf16, &p_pres, &history, &mut probs);
        assert!(probs[0] < probs[1]);
        assert!(probs[2] < probs[3]);

        // 3. frequency_penalty lowers higher-count token 0 more strongly than 1x token 2.
        let mut logits_eq = [2.0f32, 2.0, 2.0, 2.0];
        let p_freq = SamplingParams {
            temperature: 1.0,
            frequency_penalty: 0.5,
            ..SamplingParams::default()
        };
        apply_penalties(&mut logits_eq, &p_freq, &history);
        assert!((logits_eq[0] - 0.5).abs() < 1e-6); // 2.0 - 0.5 * 3
        assert!((logits_eq[2] - 1.5).abs() < 1e-6); // 2.0 - 0.5 * 1
        assert!((logits_eq[1] - 2.0).abs() < 1e-6); // unseen
    }

    #[test]
    fn speculative_verify_one_hot_preserves_exact_marginal_target_distribution() {
        let target_probs = [0.05f32, 0.15, 0.45, 0.25, 0.10];
        let draws = 20_000usize;

        // Test across multiple draft proposals (rare token 0, medium token 1, dominant token 2).
        for &draft_tok in &[0i32, 1, 2, 4] {
            let mut rng = SlotRng::new(Some(0xA11CE_0000 + draft_tok as u64));
            let mut counts = [0usize; 5];
            for _ in 0..draws {
                let emitted = match speculative_verify_one_hot(&target_probs, draft_tok, &mut rng) {
                    Ok(()) => draft_tok,
                    Err(corrected) => corrected,
                };
                counts[emitted as usize] += 1;
            }
            for (tok, &expected_p) in target_probs.iter().enumerate() {
                let empirical_p = counts[tok] as f32 / draws as f32;
                let err = (empirical_p - expected_p).abs();
                assert!(
                    err < 0.015,
                    "draft_tok={draft_tok}, tok={tok}: empirical={empirical_p:.4}, expected={expected_p:.4}, err={err:.4}"
                );
            }
        }
    }
}
