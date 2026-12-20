use crate::config::load_token_config;
use crate::engine::{Engine, EngineConfig, Init};
use crate::sampling::{SamplingParams, SamplingRequest};
use crate::tools::{
    esc, esc_header, format_assistant_tool_calls_turn, format_tool_output_turn,
    parse_function_calls, render_recipient_block, render_tool_system_block, resolve_tools,
    AssistantToolCall, ParsedToolCall, ToolDefinition,
};
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::io::{self, Read};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tiny_http::{Header, Method, Request, Response, Server, StatusCode};
use tokenizers::Tokenizer;

const MAX_REQUEST_BODY_BYTES: usize = 16 * 1024 * 1024;
const SSE_POLL_INTERVAL: Duration = Duration::from_millis(50);

#[derive(Debug, Clone, Copy)]
struct RequestLimits {
    cache_cap: usize,
    k_blk: usize,
    max_prompt_len: usize,
    default_max_tokens: usize,
}

impl RequestLimits {
    fn new(
        cache_cap: usize,
        k_blk: usize,
        max_prompt_len: usize,
        default_max_tokens: usize,
    ) -> Self {
        Self {
            cache_cap,
            k_blk,
            max_prompt_len,
            default_max_tokens,
        }
    }

    fn effective_max_prompt_tokens(self) -> usize {
        let kv_limit = self.cache_cap.saturating_sub(self.k_blk);
        if self.max_prompt_len > 0 {
            kv_limit.min(self.max_prompt_len)
        } else {
            kv_limit
        }
    }
}

pub struct ServeOptions {
    pub target: PathBuf,
    pub draft: PathBuf,
    pub host: String,
    pub port: u16,
    pub batch_size: usize,
    pub k_blk: usize,
    pub dspark_budget: usize,
    pub cache_cap: usize,
    pub max_prompt_len: usize,
    pub default_max_tokens: usize,
    pub model_id: String,
}

#[derive(Deserialize, Default)]
struct ChatMessage {
    role: String,
    #[serde(default)]
    content: serde_json::Value,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    tool_call_id: Option<String>,
    #[serde(default)]
    tool_calls: Option<Vec<AssistantToolCall>>,
    #[serde(default)]
    reasoning_content: Option<String>,
    #[serde(default)]
    reasoning: Option<String>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum StopParam {
    Single(String),
    Multi(Vec<String>),
}

impl StopParam {
    fn into_vec(self) -> Vec<String> {
        match self {
            StopParam::Single(s) if !s.is_empty() => vec![s],
            StopParam::Multi(v) => v.into_iter().filter(|s| !s.is_empty()).collect(),
            _ => Vec::new(),
        }
    }
}

#[derive(Deserialize, Default)]
struct StreamOptions {
    #[serde(default)]
    include_usage: bool,
}

#[derive(Deserialize, Default)]
struct ReasoningOptions {
    #[serde(default)]
    effort: Option<String>,
}

#[derive(Deserialize, Default)]
struct ChatTemplateKwargs {
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    reasoning_strength: Option<serde_json::Value>,
}

#[derive(Deserialize)]
struct ChatCompletionRequest {
    #[serde(default)]
    model: Option<String>,
    messages: Vec<ChatMessage>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    max_completion_tokens: Option<usize>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    stream_options: Option<StreamOptions>,
    #[serde(default)]
    stop: Option<StopParam>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    reasoning: Option<ReasoningOptions>,
    #[serde(default)]
    chat_template_kwargs: Option<ChatTemplateKwargs>,
    #[serde(default)]
    response_format: Option<serde_json::Value>,
    #[serde(default)]
    tools: Option<Vec<ToolDefinition>>,
    #[serde(default)]
    tool_choice: Option<serde_json::Value>,
    #[serde(flatten)]
    sampling: SamplingRequest,
}

#[derive(Deserialize)]
struct CompletionRequest {
    #[serde(default)]
    model: Option<String>,
    prompt: String,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    stream_options: Option<StreamOptions>,
    #[serde(default)]
    stop: Option<StopParam>,
    #[serde(flatten)]
    sampling: SamplingRequest,
}

#[derive(Serialize)]
struct OpenAiErrorBody {
    error: OpenAiErrorDetail,
}

#[derive(Serialize)]
struct OpenAiErrorDetail {
    message: String,
    #[serde(rename = "type")]
    err_type: &'static str,
}

#[derive(Debug, Clone, Copy)]
struct RequestTimings {
    ttft_ms: f64,
    prefill_tok_s: f64,
    decode_tok_s: f64,
}

enum TokenEvent {
    Delta(String),
    ReasoningDelta(String),
    ToolCall {
        index: usize,
        call: ParsedToolCall,
    },
    Finished {
        finish_reason: &'static str,
        prompt_tokens: usize,
        completion_tokens: usize,
        timings: RequestTimings,
    },
    Error(String),
}

/// Shared cooperative cancellation flag between an HTTP/SSE request handler
/// and the GPU scheduler / active decode slot.
#[derive(Clone)]
struct CancelToken {
    cancelled: Arc<AtomicBool>,
}

impl CancelToken {
    fn new() -> Self {
        Self {
            cancelled: Arc::new(AtomicBool::new(false)),
        }
    }

    fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }
}

/// RAII guard for an active HTTP/SSE client request.
/// On any exit path (normal finish, client disconnect, write error, timeout, or panic),
/// `Drop` always decrements `active_http_requests` and—unless marked completed—signals
/// cancellation to the GPU worker and increments `requests_cancelled`.
struct RequestCancelGuard {
    cancel: CancelToken,
    metrics: Arc<ServerMetrics>,
    completed: bool,
}

impl RequestCancelGuard {
    fn acquire(cancel: CancelToken, metrics: Arc<ServerMetrics>) -> Self {
        metrics.active_http_requests.fetch_add(1, Ordering::Relaxed);
        Self {
            cancel,
            metrics,
            completed: false,
        }
    }

    fn mark_completed(&mut self) {
        self.completed = true;
    }
}

impl Drop for RequestCancelGuard {
    fn drop(&mut self) {
        if !self.completed {
            self.cancel.cancel();
            self.metrics
                .requests_cancelled
                .fetch_add(1, Ordering::Relaxed);
        }
        self.metrics
            .active_http_requests
            .fetch_sub(1, Ordering::Relaxed);
    }
}

/// Lightweight RAII guard that signals cancellation if a helper thread unwinds unexpectedly.
struct CancelOnDrop {
    cancel: CancelToken,
    armed: bool,
}

impl CancelOnDrop {
    fn new(cancel: CancelToken) -> Self {
        Self {
            cancel,
            armed: true,
        }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        if self.armed {
            self.cancel.cancel();
        }
    }
}

/// RAII guard tracking a request waiting in the GPU admission queue.
/// Guarantees `metrics.queued_requests` is decremented whether the request is
/// admitted, cancelled, rejected on send failure, or dropped on worker exit/panic.
struct QueuedRequestGuard {
    metrics: Arc<ServerMetrics>,
}

impl QueuedRequestGuard {
    fn acquire(metrics: Arc<ServerMetrics>) -> Self {
        metrics.queued_requests.fetch_add(1, Ordering::Relaxed);
        Self { metrics }
    }
}

impl Drop for QueuedRequestGuard {
    fn drop(&mut self) {
        self.metrics.queued_requests.fetch_sub(1, Ordering::Relaxed);
    }
}

/// RAII guard for an active GPU decode slot.
/// Guarantees `metrics.active_slots` is always decremented on normal completion,
/// client disconnect, decode error, worker shutdown, or panic unwind.
struct ActiveSlotGuard {
    cancel: CancelToken,
    metrics: Arc<ServerMetrics>,
    finished: bool,
}

impl ActiveSlotGuard {
    fn acquire(cancel: CancelToken, metrics: Arc<ServerMetrics>) -> Self {
        metrics.active_slots.fetch_add(1, Ordering::Relaxed);
        Self {
            cancel,
            metrics,
            finished: false,
        }
    }

    fn mark_finished(&mut self) {
        self.finished = true;
    }
}

impl Drop for ActiveSlotGuard {
    fn drop(&mut self) {
        if !self.finished {
            self.cancel.cancel();
        }
        self.metrics.active_slots.fetch_sub(1, Ordering::Relaxed);
    }
}

struct PendingRequest {
    prompt_ids: Vec<i32>,
    max_tokens: usize,
    stops: Vec<String>,
    parse_channels: bool,
    tools: Vec<ToolDefinition>,
    sampling: SamplingParams,
    arrived_at: Instant,
    cancel: CancelToken,
    tx: mpsc::Sender<TokenEvent>,
    _queue_guard: QueuedRequestGuard,
}

struct ActiveSlot {
    prompt_tokens: usize,
    emitted_u32: Vec<u32>,
    prev_text: String,
    prev_reasoning: String,
    latest_content: String,
    latest_reasoning: String,
    stop_hit: bool,
    emitted_tool_calls: usize,
    stops: Vec<String>,
    parse_channels: bool,
    tools: Vec<ToolDefinition>,
    ttft_ms: f64,
    prefill_tok_s: f64,
    first_token_at: Instant,
    cancel: CancelToken,
    tx: mpsc::Sender<TokenEvent>,
    guard: ActiveSlotGuard,
}

struct ServerMetrics {
    started_at: Instant,
    slot_capacity: usize,
    active_slots: AtomicUsize,
    active_http_requests: AtomicUsize,
    queued_requests: AtomicUsize,
    requests_ok: AtomicU64,
    requests_err: AtomicU64,
    requests_cancelled: AtomicU64,
    prompt_tokens_total: AtomicU64,
    generated_tokens_total: AtomicU64,
    ttft_us_sum: AtomicU64,
    ttft_count: AtomicU64,
    decode_rounds_total: AtomicU64,
    decode_round_us_sum: AtomicU64,
    decode_active_stream_rounds: AtomicU64,
    dspark_accepted_total: AtomicU64,
    dspark_verified_total: AtomicU64,
}

impl ServerMetrics {
    fn new(slot_capacity: usize) -> Self {
        Self {
            started_at: Instant::now(),
            slot_capacity,
            active_slots: AtomicUsize::new(0),
            active_http_requests: AtomicUsize::new(0),
            queued_requests: AtomicUsize::new(0),
            requests_ok: AtomicU64::new(0),
            requests_err: AtomicU64::new(0),
            requests_cancelled: AtomicU64::new(0),
            prompt_tokens_total: AtomicU64::new(0),
            generated_tokens_total: AtomicU64::new(0),
            ttft_us_sum: AtomicU64::new(0),
            ttft_count: AtomicU64::new(0),
            decode_rounds_total: AtomicU64::new(0),
            decode_round_us_sum: AtomicU64::new(0),
            decode_active_stream_rounds: AtomicU64::new(0),
            dspark_accepted_total: AtomicU64::new(0),
            dspark_verified_total: AtomicU64::new(0),
        }
    }

    fn render_prometheus(&self) -> String {
        let uptime = self.started_at.elapsed().as_secs_f64();
        let active = self.active_slots.load(Ordering::Relaxed);
        let active_http = self.active_http_requests.load(Ordering::Relaxed);
        let queued = self.queued_requests.load(Ordering::Relaxed);
        let req_ok = self.requests_ok.load(Ordering::Relaxed);
        let req_err = self.requests_err.load(Ordering::Relaxed);
        let req_cancelled = self.requests_cancelled.load(Ordering::Relaxed);
        let prompt_toks = self.prompt_tokens_total.load(Ordering::Relaxed);
        let gen_toks = self.generated_tokens_total.load(Ordering::Relaxed);
        let ttft_s = self.ttft_us_sum.load(Ordering::Relaxed) as f64 * 1e-6;
        let ttft_n = self.ttft_count.load(Ordering::Relaxed);
        let rounds = self.decode_rounds_total.load(Ordering::Relaxed);
        let round_s = self.decode_round_us_sum.load(Ordering::Relaxed) as f64 * 1e-6;
        let stream_rounds = self.decode_active_stream_rounds.load(Ordering::Relaxed);
        let acc = self.dspark_accepted_total.load(Ordering::Relaxed);
        let ver = self.dspark_verified_total.load(Ordering::Relaxed);
        let eff = if ver > 0 {
            acc as f64 / ver as f64
        } else {
            0.0
        };
        let mean_acc = if stream_rounds > 0 {
            acc as f64 / stream_rounds as f64
        } else {
            0.0
        };

        format!(
            "# HELP muse_server_uptime_seconds Server uptime in seconds.\n\
             # TYPE muse_server_uptime_seconds gauge\n\
             muse_server_uptime_seconds {uptime:.3}\n\
             # HELP muse_slots_capacity Configured concurrent request slot capacity (B).\n\
             # TYPE muse_slots_capacity gauge\n\
             muse_slots_capacity {cap}\n\
             # HELP muse_requests_active Currently active GPU decode slots.\n\
             # TYPE muse_requests_active gauge\n\
             muse_requests_active {active}\n\
             # HELP muse_http_requests_active Currently active HTTP/SSE inference handlers.\n\
             # TYPE muse_http_requests_active gauge\n\
             muse_http_requests_active {active_http}\n\
             # HELP muse_requests_queued Requests waiting in the admission queue.\n\
             # TYPE muse_requests_queued gauge\n\
             muse_requests_queued {queued}\n\
             # HELP muse_requests_total Total HTTP inference requests by status.\n\
             # TYPE muse_requests_total counter\n\
             muse_requests_total{{status=\"ok\"}} {req_ok}\n\
             muse_requests_total{{status=\"error\"}} {req_err}\n\
             muse_requests_total{{status=\"cancelled\"}} {req_cancelled}\n\
             # HELP muse_tokens_prompt_total Total prompt tokens processed.\n\
             # TYPE muse_tokens_prompt_total counter\n\
             muse_tokens_prompt_total {prompt_toks}\n\
             # HELP muse_tokens_generated_total Total generated tokens emitted.\n\
             # TYPE muse_tokens_generated_total counter\n\
             muse_tokens_generated_total {gen_toks}\n\
             # HELP muse_ttft_seconds Time to first token across admitted requests.\n\
             # TYPE muse_ttft_seconds summary\n\
             muse_ttft_seconds_sum {ttft_s:.6}\n\
             muse_ttft_seconds_count {ttft_n}\n\
             # HELP muse_decode_rounds_total Total speculative decode rounds executed.\n\
             # TYPE muse_decode_rounds_total counter\n\
             muse_decode_rounds_total {rounds}\n\
             # HELP muse_decode_round_seconds_sum Cumulative GPU decode round time in seconds.\n\
             # TYPE muse_decode_round_seconds_sum counter\n\
             muse_decode_round_seconds_sum {round_s:.6}\n\
             # HELP muse_dspark_accepted_tokens_total Total accepted speculative tokens.\n\
             # TYPE muse_dspark_accepted_tokens_total counter\n\
             muse_dspark_accepted_tokens_total {acc}\n\
             # HELP muse_dspark_verified_slots_total Total target verification slots executed.\n\
             # TYPE muse_dspark_verified_slots_total counter\n\
             muse_dspark_verified_slots_total {ver}\n\
             # HELP muse_dspark_verify_efficiency Fraction of verified slots accepted (0..1).\n\
             # TYPE muse_dspark_verify_efficiency gauge\n\
             muse_dspark_verify_efficiency {eff:.4}\n\
             # HELP muse_dspark_mean_accepted_tokens Mean accepted tokens per active stream round.\n\
             # TYPE muse_dspark_mean_accepted_tokens gauge\n\
             muse_dspark_mean_accepted_tokens {mean_acc:.4}\n",
            cap = self.slot_capacity,
        )
    }
}

/// Trim any incomplete trailing `<|...` special-token fragment so control tags never flash in SSE.
fn trim_trailing_partial_tag(s: &str) -> &str {
    if let Some(pos) = s.rfind("<|") {
        if !s[pos..].contains("|>") {
            return &s[..pos];
        }
    }
    if s.ends_with('<') {
        return &s[..s.len() - 1];
    }
    s
}

/// Extract the recipient name from a channel header such as `to=self` or `to=get_weather`.
fn extract_channel_recipient(header: &str) -> &str {
    if let Some(pos) = header.find("to=") {
        let after = &header[pos + 3..];
        after.split_whitespace().next().unwrap_or("")
    } else {
        header.trim()
    }
}

/// Find the earliest byte offset in `text` where any non-empty stop string matches.
fn find_earliest_stop(text: &str, stops: &[String]) -> Option<usize> {
    stops
        .iter()
        .filter(|s| !s.is_empty())
        .filter_map(|s| text.find(s.as_str()))
        .min()
}

/// Return the longest prefix of `text` that cannot be the start of any stop string in `stops`,
/// holding back any trailing suffix that matches a proper prefix of a stop string (up to
/// `max_stop_len - 1` bytes, respecting UTF-8 char boundaries).
fn stop_safe_prefix<'a>(text: &'a str, stops: &[String]) -> &'a str {
    let max_stop_len = stops.iter().map(|s| s.len()).max().unwrap_or(0);
    if max_stop_len <= 1 || text.is_empty() {
        return text;
    }
    let mut start = text.len().saturating_sub(max_stop_len - 1);
    while start < text.len() && !text.is_char_boundary(start) {
        start += 1;
    }
    for (rel_idx, _) in text[start..].char_indices() {
        let idx = start + rel_idx;
        let suffix = &text[idx..];
        if stops
            .iter()
            .any(|s| s.len() > suffix.len() && s.starts_with(suffix))
        {
            return &text[..idx];
        }
    }
    text
}

/// Parse Muse-Glimmer channel-tagged output (`to=self<|message|>...<|eom|><|start|>assistant to=user<|message|>...`
/// or `to=<tool_name><|message|><atem:function_calls>...`) into
/// `(reasoning_so_far, content_so_far, completed_tool_calls)`.
fn split_thinking_channels_inner(
    raw: &str,
    tools: &[ToolDefinition],
    is_final: bool,
) -> (String, String, Vec<ParsedToolCall>) {
    let mut reasoning = String::new();
    let mut content = String::new();
    let mut tool_raw = String::new();
    let mut rest = raw;

    loop {
        // Strip leading control prefixes if present
        let trimmed = rest.trim_start_matches(|c: char| c == '\n' || c == '\r' || c == ' ');
        if let Some(after) = trimmed.strip_prefix("<|start|>assistant") {
            rest = after;
            continue;
        }
        if let Some(after) = trimmed.strip_prefix("<|eom|>") {
            rest = after;
            continue;
        }
        if let Some(after) = trimmed.strip_prefix("<|eot|>") {
            rest = after;
            continue;
        }
        if let Some(after) = trimmed.strip_prefix("<|end_of_text|>") {
            rest = after;
            continue;
        }

        // Look for `to=<recipient><|message|>` header
        if let Some(msg_idx) = trimmed.find("<|message|>") {
            let header = trimmed[..msg_idx].trim();
            let recipient = extract_channel_recipient(header);
            let body_start = &trimmed[msg_idx + "<|message|>".len()..];
            let end_idx = ["<|eom|>", "<|eot|>", "<|end_of_text|>"]
                .iter()
                .filter_map(|m| body_start.find(m))
                .min();
            let (segment, next) = match end_idx {
                Some(idx) => (&body_start[..idx], &body_start[idx..]),
                None if is_final => (body_start, ""),
                None => (trim_trailing_partial_tag(body_start), ""),
            };
            if recipient == "self" {
                reasoning.push_str(segment);
            } else if recipient == "user" || recipient == "commentary" || tools.is_empty() {
                content.push_str(segment);
            } else {
                tool_raw.push_str(segment);
                tool_raw.push('\n');
            }
            if next.is_empty() {
                break;
            }
            rest = next;
        } else {
            // Still receiving the channel header (e.g. ` to=self`); hold until `<|message|>` arrives.
            break;
        }
    }

    let tool_calls = if tool_raw.is_empty() {
        Vec::new()
    } else {
        parse_function_calls(&tool_raw, tools)
    };

    (reasoning, content, tool_calls)
}

fn split_thinking_channels(
    raw: &str,
    tools: &[ToolDefinition],
) -> (String, String, Vec<ParsedToolCall>) {
    split_thinking_channels_inner(raw, tools, false)
}

impl ActiveSlot {
    fn is_cancelled(&self) -> bool {
        self.cancel.is_cancelled()
    }

    fn mark_finished(&mut self) {
        self.guard.mark_finished();
    }

    fn final_finish_reason(&self, base_reason: &'static str) -> &'static str {
        if self.emitted_tool_calls > 0 && base_reason == "stop" {
            "tool_calls"
        } else {
            base_reason
        }
    }

    fn finish_timings(&self) -> RequestTimings {
        let decode_tokens = self.emitted_u32.len().saturating_sub(1);
        let decode_s = self.first_token_at.elapsed().as_secs_f64();
        let decode_tok_s = if decode_tokens > 0 && decode_s > 0.0 {
            decode_tokens as f64 / decode_s
        } else {
            0.0
        };
        RequestTimings {
            ttft_ms: self.ttft_ms,
            prefill_tok_s: self.prefill_tok_s,
            decode_tok_s,
        }
    }

    fn emit_content_with_stops(&mut self, content: &str, latest_full: String) -> bool {
        if !self.stops.is_empty() {
            if let Some(pos) = find_earliest_stop(content, &self.stops) {
                let clean = &content[..pos];
                self.stop_hit = true;
                self.latest_content = clean.to_string();
                if clean.len() > self.prev_text.len() && clean.starts_with(&self.prev_text) {
                    let delta = clean[self.prev_text.len()..].to_string();
                    self.prev_text = clean.to_string();
                    let _ = self.tx.send(TokenEvent::Delta(delta));
                }
                return false;
            }
        }
        self.latest_content = latest_full;
        let emit_up_to = if self.stops.is_empty() {
            content
        } else {
            stop_safe_prefix(content, &self.stops)
        };
        if emit_up_to.len() > self.prev_text.len() && emit_up_to.starts_with(&self.prev_text) {
            let delta = emit_up_to[self.prev_text.len()..].to_string();
            self.prev_text = emit_up_to.to_string();
            if self.tx.send(TokenEvent::Delta(delta)).is_err() {
                return false; // Client disconnected
            }
        }
        true
    }

    fn process_decoded_text(&mut self, decoded: &str) -> bool {
        if self.parse_channels {
            let (reasoning, content, tool_calls) =
                split_thinking_channels_inner(decoded, &self.tools, false);
            let (reasoning_final, content_final, _) =
                split_thinking_channels_inner(decoded, &self.tools, true);
            if reasoning.len() > self.prev_reasoning.len()
                && reasoning.starts_with(&self.prev_reasoning)
            {
                let delta = reasoning[self.prev_reasoning.len()..].to_string();
                self.prev_reasoning = reasoning;
                if self.tx.send(TokenEvent::ReasoningDelta(delta)).is_err() {
                    return false;
                }
            }
            self.latest_reasoning = reasoning_final;
            if tool_calls.len() > self.emitted_tool_calls {
                for (idx, call) in tool_calls
                    .into_iter()
                    .enumerate()
                    .skip(self.emitted_tool_calls)
                {
                    if self
                        .tx
                        .send(TokenEvent::ToolCall { index: idx, call })
                        .is_err()
                    {
                        return false;
                    }
                    self.emitted_tool_calls = idx + 1;
                }
            }
            return self.emit_content_with_stops(&content, content_final);
        }

        self.emit_content_with_stops(decoded, decoded.to_string())
    }

    /// Flush any trailing text held back for multi-token stop-string prefix matching or
    /// `trim_trailing_partial_tag` (e.g. a genuine trailing `<`) before emitting `Finished`.
    fn flush_pending(&mut self) {
        if self.is_cancelled() || self.stop_hit {
            return;
        }
        if self.parse_channels
            && self.latest_reasoning.len() > self.prev_reasoning.len()
            && self.latest_reasoning.starts_with(&self.prev_reasoning)
        {
            let delta = self.latest_reasoning[self.prev_reasoning.len()..].to_string();
            self.prev_reasoning = self.latest_reasoning.clone();
            let _ = self.tx.send(TokenEvent::ReasoningDelta(delta));
        }
        let final_content = if self.stops.is_empty() {
            self.latest_content.as_str()
        } else {
            match find_earliest_stop(&self.latest_content, &self.stops) {
                Some(pos) => &self.latest_content[..pos],
                None => self.latest_content.as_str(),
            }
        };
        if final_content.len() > self.prev_text.len() && final_content.starts_with(&self.prev_text)
        {
            let delta = final_content[self.prev_text.len()..].to_string();
            self.prev_text = final_content.to_string();
            let _ = self.tx.send(TokenEvent::Delta(delta));
        }
    }

    fn push_token(&mut self, tok: i32, eos_ids: &[i32], tokenizer: &Tokenizer) -> bool {
        if self.is_cancelled() {
            return false;
        }
        if eos_ids.contains(&tok) {
            return true;
        }
        let Ok(tok_u32) = u32::try_from(tok) else {
            return false;
        };
        self.emitted_u32.push(tok_u32);
        let skip_special = !self.parse_channels;
        if let Ok(decoded) = tokenizer.decode(&self.emitted_u32, skip_special) {
            if decoded.ends_with('\u{FFFD}') {
                return true;
            }
            return self.process_decoded_text(&decoded);
        }
        true
    }
}

/// Streaming `Read` adapter over an `mpsc::Receiver<Vec<u8>>` for chunked SSE responses.
/// Owns `RequestCancelGuard` so client disconnect, socket write error, or panic drops
/// the guard immediately and cancels the backing GPU slot.
struct ChannelReader {
    rx: mpsc::Receiver<Vec<u8>>,
    buf: Vec<u8>,
    pos: usize,
    stream_finished: Arc<AtomicBool>,
    guard: RequestCancelGuard,
}

impl ChannelReader {
    fn new(
        rx: mpsc::Receiver<Vec<u8>>,
        stream_finished: Arc<AtomicBool>,
        guard: RequestCancelGuard,
    ) -> Self {
        Self {
            rx,
            buf: Vec::new(),
            pos: 0,
            stream_finished,
            guard,
        }
    }
}

impl Read for ChannelReader {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        while self.pos >= self.buf.len() {
            match self.rx.recv() {
                Ok(chunk) if chunk.is_empty() => continue,
                Ok(chunk) => {
                    self.buf = chunk;
                    self.pos = 0;
                }
                Err(_) => {
                    if self.stream_finished.load(Ordering::Acquire) {
                        self.guard.mark_completed();
                    }
                    return Ok(0);
                }
            }
        }
        let n = (self.buf.len() - self.pos).min(out.len());
        out[..n].copy_from_slice(&self.buf[self.pos..self.pos + n]);
        self.pos += n;
        Ok(n)
    }
}

#[derive(Debug)]
enum BodyReadError {
    TooLarge { max_bytes: usize },
    InvalidUtf8(std::string::FromUtf8Error),
    Io(io::Error),
}

/// Read an HTTP request body up to `max_bytes` bytes and validate UTF-8.
/// Checks both the declared `Content-Length` (if present) and the actual stream length
/// so chunked or spoofed payloads cannot OOM host memory.
fn read_bounded_body<R: Read>(
    reader: R,
    content_length: Option<usize>,
    max_bytes: usize,
) -> std::result::Result<String, BodyReadError> {
    if let Some(len) = content_length {
        if len > max_bytes {
            return Err(BodyReadError::TooLarge { max_bytes });
        }
    }
    let prealloc = content_length.unwrap_or(0).min(max_bytes).min(64 * 1024);
    let mut buf = Vec::with_capacity(prealloc);
    let limit = (max_bytes as u64).saturating_add(1);
    reader
        .take(limit)
        .read_to_end(&mut buf)
        .map_err(BodyReadError::Io)?;
    if buf.len() > max_bytes {
        return Err(BodyReadError::TooLarge { max_bytes });
    }
    String::from_utf8(buf).map_err(BodyReadError::InvalidUtf8)
}

fn validate_chat_messages(messages: &[ChatMessage]) -> std::result::Result<(), String> {
    if messages.is_empty() {
        return Err("`messages` must be non-empty".to_string());
    }
    for (idx, msg) in messages.iter().enumerate() {
        if msg.role.trim().is_empty() {
            return Err(format!("`messages[{}].role` must be non-empty", idx));
        }
    }
    Ok(())
}

/// Validate parsed `SamplingParams` for live serving endpoints.
/// Returns `Err((400, msg))` on out-of-range/non-finite parameters and `Err((501, msg))`
/// for unimplemented response-formatting fields (`logprobs` / `top_logprobs`).
fn validate_serve_sampling(params: &SamplingParams) -> std::result::Result<(), (u16, String)> {
    if let Err(msg) = params.validate() {
        return Err((400, msg));
    }
    if params.logprobs || params.top_logprobs.is_some() {
        return Err((
            501,
            "`logprobs` and `top_logprobs` response fields are not yet supported.".to_string(),
        ));
    }
    Ok(())
}

/// Validate tokenized prompt length against KV `cache_cap` and `k_blk`,
/// and validate/clamp `max_tokens` to the remaining KV cache budget
/// (`cache_cap - prompt_tokens`) so generation can never overflow GPU KV cache.
fn validate_prompt_and_max_tokens(
    prompt_tokens: usize,
    requested_max_tokens: Option<usize>,
    default_max_tokens: usize,
    limits: RequestLimits,
) -> std::result::Result<usize, String> {
    if prompt_tokens == 0 {
        return Err("Prompt tokenized to 0 tokens".to_string());
    }
    if let Some(0) = requested_max_tokens {
        return Err("`max_tokens` must be >= 1".to_string());
    }
    let max_prompt = limits.effective_max_prompt_tokens();
    if prompt_tokens >= limits.cache_cap || prompt_tokens > max_prompt {
        return Err(format!(
            "Prompt length ({} tokens) exceeds maximum allowed ({} tokens; cache_cap={}, k_blk={})",
            prompt_tokens, max_prompt, limits.cache_cap, limits.k_blk
        ));
    }
    let remaining_budget = limits.cache_cap.saturating_sub(prompt_tokens);
    if remaining_budget == 0 {
        return Err(format!(
            "Prompt length ({} tokens) leaves no remaining KV cache budget (cache_cap={})",
            prompt_tokens, limits.cache_cap
        ));
    }
    let raw_max = match requested_max_tokens {
        Some(n) => n.max(1),
        None if default_max_tokens == 0 => remaining_budget,
        None => default_max_tokens,
    };
    Ok(raw_max.min(remaining_budget))
}

fn unix_ts() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Convert days since Unix epoch (1970-01-01) to proleptic Gregorian `(year, month, day)`.
/// Howard Hinnant's `civil_from_days` algorithm (public domain).
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    (y, m as u32, d as u32)
}

fn current_utc_date() -> String {
    let days = (unix_ts() / 86_400) as i64;
    let (y, m, d) = civil_from_days(days);
    format!("{:04}-{:02}-{:02}", y, m, d)
}

fn request_wants_timings(headers: &[Header]) -> bool {
    headers.iter().any(|h| {
        h.field
            .as_str()
            .as_str()
            .eq_ignore_ascii_case("x-muse-timings")
            && h.value.as_str().trim() == "1"
    })
}

fn format_timings_header(t: RequestTimings) -> String {
    let round2 = |v: f64| (v * 100.0).round() / 100.0;
    serde_json::json!({
        "ttft_ms": round2(t.ttft_ms),
        "prefill_tok_s": round2(t.prefill_tok_s),
        "decode_tok_s": round2(t.decode_tok_s),
    })
    .to_string()
}

fn cors_headers(content_type: &str) -> Vec<Header> {
    vec![
        Header::from_bytes(&b"Content-Type"[..], content_type.as_bytes()).unwrap(),
        Header::from_bytes(&b"Access-Control-Allow-Origin"[..], &b"*"[..]).unwrap(),
        Header::from_bytes(&b"Access-Control-Allow-Headers"[..], &b"*"[..]).unwrap(),
        Header::from_bytes(
            &b"Access-Control-Allow-Methods"[..],
            &b"GET, POST, OPTIONS"[..],
        )
        .unwrap(),
    ]
}

fn send_json_with_headers(
    req: Request,
    status: u16,
    body: &impl Serialize,
    extra_headers: Vec<Header>,
) {
    let payload = serde_json::to_string(body).unwrap_or_else(|_| "{}".to_string());
    let mut resp = Response::from_string(payload)
        .with_status_code(StatusCode(status))
        .with_header(Header::from_bytes(&b"Content-Type"[..], &b"application/json"[..]).unwrap())
        .with_header(Header::from_bytes(&b"Access-Control-Allow-Origin"[..], &b"*"[..]).unwrap())
        .with_header(Header::from_bytes(&b"Access-Control-Allow-Headers"[..], &b"*"[..]).unwrap())
        .with_header(
            Header::from_bytes(
                &b"Access-Control-Allow-Methods"[..],
                &b"GET, POST, OPTIONS"[..],
            )
            .unwrap(),
        );
    for header in extra_headers {
        resp = resp.with_header(header);
    }
    let _ = req.respond(resp);
}

fn send_json(req: Request, status: u16, body: &impl Serialize) {
    send_json_with_headers(req, status, body, Vec::new());
}

fn send_error(req: Request, status: u16, msg: impl Into<String>) {
    send_json(
        req,
        status,
        &OpenAiErrorBody {
            error: OpenAiErrorDetail {
                message: msg.into(),
                err_type: if status >= 500 {
                    "server_error"
                } else {
                    "invalid_request_error"
                },
            },
        },
    );
}

fn extract_text_content(val: &serde_json::Value) -> String {
    match val {
        serde_json::Value::String(s) => s.clone(),
        serde_json::Value::Array(arr) => {
            let mut out = String::new();
            for item in arr {
                if let Some(t) = item.get("text").and_then(|v| v.as_str()) {
                    out.push_str(t);
                }
            }
            out
        }
        _ => String::new(),
    }
}

fn parse_reasoning_effort(val: Option<&str>) -> std::result::Result<Option<u32>, String> {
    match val.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        None | Some("none") | Some("off") => Ok(None),
        Some("low") => Ok(Some(8)),
        Some("medium") => Ok(Some(32)),
        Some("high") => Ok(Some(256)),
        Some("xhigh") => Ok(Some(512)),
        Some(other) => Err(format!(
            "Unsupported reasoning_effort '{}'. Expected one of: none, low, medium, high, xhigh.",
            other
        )),
    }
}

fn parse_reasoning_strength_value(
    val: &serde_json::Value,
) -> std::result::Result<Option<Option<u32>>, String> {
    match val {
        serde_json::Value::Null => Ok(None),
        serde_json::Value::String(s) => parse_reasoning_effort(Some(s)).map(Some),
        serde_json::Value::Number(n) => match n.as_u64() {
            Some(0) => Ok(Some(None)),
            Some(8) => Ok(Some(Some(8))),
            Some(32) => Ok(Some(Some(32))),
            Some(256) => Ok(Some(Some(256))),
            Some(512) => Ok(Some(Some(512))),
            _ => Err(format!(
                "Unsupported reasoning_strength '{}'. Expected one of: none, low, medium, high, xhigh (or 8, 32, 256, 512).",
                val
            )),
        },
        other => Err(format!(
            "Unsupported reasoning_strength '{}'. Expected one of: none, low, medium, high, xhigh.",
            other
        )),
    }
}

/// Resolve reasoning strength from OpenAI `reasoning_effort`, OpenRouter `reasoning.effort`,
/// `chat_template_kwargs.reasoning_effort`, and `chat_template_kwargs.reasoning_strength`.
/// Returns `Err` (HTTP 400) if multiple controls are provided and disagree.
fn resolve_reasoning_strength(
    req: &ChatCompletionRequest,
) -> std::result::Result<Option<u32>, String> {
    let mut controls: Vec<Option<u32>> = Vec::new();
    if let Some(ref effort) = req.reasoning_effort {
        controls.push(parse_reasoning_effort(Some(effort))?);
    }
    if let Some(ref effort) = req.reasoning.as_ref().and_then(|r| r.effort.as_ref()) {
        controls.push(parse_reasoning_effort(Some(effort))?);
    }
    if let Some(ref kwargs) = req.chat_template_kwargs {
        if let Some(ref effort) = kwargs.reasoning_effort {
            controls.push(parse_reasoning_effort(Some(effort))?);
        }
        if let Some(ref strength_val) = kwargs.reasoning_strength {
            if let Some(parsed) = parse_reasoning_strength_value(strength_val)? {
                controls.push(parsed);
            }
        }
    }
    if let Some(&first) = controls.first() {
        if controls[1..].iter().any(|&v| v != first) {
            return Err("Conflicting reasoning effort controls".to_string());
        }
        Ok(first)
    } else {
        Ok(None)
    }
}

fn extract_response_format_json_schema(
    response_format: Option<&serde_json::Value>,
) -> Option<&serde_json::Value> {
    let rf = response_format?.as_object()?;
    if rf.get("type").and_then(|v| v.as_str()) != Some("json_schema") {
        return None;
    }
    let js = rf.get("json_schema")?.as_object()?;
    let schema = js.get("schema")?;
    if schema.is_object() {
        Some(schema)
    } else {
        None
    }
}

fn rewrite_reasoning_effort(s: &str) -> String {
    let s = s
        .replace("Reasoning effort", "Reasoning strength")
        .replace("Reasoning Effort", "Reasoning Strength")
        .replace("reasoning effort", "reasoning strength")
        .replace("REASONING EFFORT", "REASONING STRENGTH");
    let needle = "reasoning effort";
    let lower = s.to_ascii_lowercase();
    if !lower.contains(needle) {
        return s;
    }
    let mut out = String::with_capacity(s.len() + 16);
    let mut last = 0;
    for (idx, _) in lower.match_indices(needle) {
        out.push_str(&s[last..idx]);
        out.push_str("Reasoning strength");
        last = idx + needle.len();
    }
    out.push_str(&s[last..]);
    out
}

fn build_tool_call_id_map(messages: &[ChatMessage]) -> HashMap<String, String> {
    let mut call_id_to_name = HashMap::new();
    for msg in messages {
        if let Some(calls) = msg.tool_calls.as_deref() {
            for call in calls {
                if !call.id.is_empty() && !call.function.name.is_empty() {
                    call_id_to_name.insert(call.id.clone(), call.function.name.clone());
                }
            }
        }
    }
    call_id_to_name
}

fn append_chat_messages(
    prompt: &mut String,
    messages: &[ChatMessage],
    call_id_to_name: &HashMap<String, String>,
) -> std::result::Result<(), String> {
    for (idx, msg) in messages.iter().enumerate() {
        let end_token =
            if messages.get(idx + 1).map(|next| next.role.as_str()) == Some(msg.role.as_str()) {
                "<|eom|>"
            } else {
                "<|eot|>"
            };
        let raw_content = extract_text_content(&msg.content);
        let body = esc(&raw_content);
        match msg.role.as_str() {
            "system" | "developer" => {
                prompt.push_str("<|start|>");
                prompt.push_str(msg.role.as_str());
                prompt.push_str("<|message|>");
                prompt.push_str(&body);
                prompt.push_str(end_token);
            }
            "user" => {
                prompt.push_str("<|start|>user<|message|>");
                prompt.push_str(&body);
                prompt.push_str(end_token);
            }
            "assistant" => {
                let reasoning = msg
                    .reasoning_content
                    .as_deref()
                    .filter(|s| !s.is_empty())
                    .or_else(|| msg.reasoning.as_deref().filter(|s| !s.is_empty()));
                let calls = msg.tool_calls.as_deref().filter(|c| !c.is_empty());
                if let Some(r) = reasoning {
                    let r_end = if calls.is_none() && body.is_empty() {
                        end_token
                    } else {
                        "<|eom|>"
                    };
                    prompt.push_str("<|start|>assistant to=self<|message|>");
                    prompt.push_str(&esc(r));
                    prompt.push_str(r_end);
                }
                if let Some(calls) = calls {
                    prompt.push_str(&format_assistant_tool_calls_turn(
                        &raw_content,
                        calls,
                        end_token,
                    ));
                } else if !body.is_empty() || reasoning.is_none() {
                    prompt.push_str("<|start|>assistant to=user<|message|>");
                    prompt.push_str(&body);
                    prompt.push_str(end_token);
                }
            }
            "tool" => {
                let turn = format_tool_output_turn(
                    msg.name.as_deref(),
                    msg.tool_call_id.as_deref(),
                    &raw_content,
                    call_id_to_name,
                    end_token,
                )?;
                prompt.push_str(&turn);
            }
            other => {
                prompt.push_str("<|start|>");
                prompt.push_str(&esc_header(other));
                prompt.push_str("<|message|>");
                prompt.push_str(&body);
                prompt.push_str(end_token);
            }
        }
    }
    Ok(())
}

/// Format OpenAI `messages[]` using Muse-Glimmer's native turn markers.
/// When `reasoning_strength` is `Some(8|32|256|512)`, `tools` is non-empty, or `json_schema`
/// is present, injects Meta's system header in exact `chat_template.jinja` order:
/// Identity -> Knowledge cutoff -> Current date -> instructions -> tools -> response_format
/// json_schema -> Reasoning strength -> Valid recipients.
fn format_chat_prompt_with_date(
    messages: &[ChatMessage],
    reasoning_strength: Option<u32>,
    tools: &[ToolDefinition],
    json_schema: Option<&serde_json::Value>,
    current_date: &str,
) -> std::result::Result<String, String> {
    let call_id_to_name = build_tool_call_id_map(messages);
    let mut prompt = String::from("<|begin_of_text|>");

    if reasoning_strength.is_some() || !tools.is_empty() || json_schema.is_some() {
        let mut sys_parts: Vec<String> = vec![
            "You are an open source large language model trained by Meta Superintelligence Labs"
                .to_string(),
            "Knowledge cutoff: 2026-02-28.".to_string(),
        ];
        if !current_date.is_empty() {
            sys_parts.push(format!("Current date: {}.", current_date));
        }
        let mut start_idx = 0usize;
        let mut instructions: Option<String> = None;
        if let Some(first) = messages.first() {
            if first.role == "system" || first.role == "developer" {
                let rewritten =
                    rewrite_reasoning_effort(&esc(&extract_text_content(&first.content)));
                if !rewritten.is_empty() {
                    sys_parts.push(rewritten.clone());
                }
                instructions = Some(rewritten);
                start_idx = 1;
            }
        }
        if !tools.is_empty() {
            sys_parts.push(render_tool_system_block(tools));
        }
        if let Some(schema) = json_schema {
            if let Ok(schema_str) = serde_json::to_string(schema) {
                sys_parts.push(format!(
                    "In your final response to the user's latest message the output must adhere to the following json schema: {}",
                    esc(&schema_str)
                ));
            }
        }
        if let Some(strength) = reasoning_strength {
            let already_has = instructions
                .as_deref()
                .map(|s| s.to_ascii_lowercase().contains("reasoning strength:"))
                .unwrap_or(false);
            if !already_has {
                sys_parts.push(format!("Reasoning strength: {}.", strength));
            }
        }
        sys_parts.push(render_recipient_block(tools));

        prompt.push_str("<|start|>system<|message|>");
        prompt.push_str(&sys_parts.join("\n\n"));
        prompt.push_str("<|eot|>");

        append_chat_messages(&mut prompt, &messages[start_idx..], &call_id_to_name)?;
        prompt.push_str("<|start|>assistant");
        return Ok(prompt);
    }

    append_chat_messages(&mut prompt, messages, &call_id_to_name)?;
    prompt.push_str("<|start|>assistant to=user<|message|>");
    Ok(prompt)
}

fn format_chat_prompt(
    messages: &[ChatMessage],
    reasoning_strength: Option<u32>,
    tools: &[ToolDefinition],
    json_schema: Option<&serde_json::Value>,
) -> std::result::Result<String, String> {
    format_chat_prompt_with_date(
        messages,
        reasoning_strength,
        tools,
        json_schema,
        &current_utc_date(),
    )
}

fn bind_http_server(host: &str, port: u16) -> Result<Server> {
    let addr = format!("{}:{}", host, port);
    Server::http(&addr).map_err(|e| {
        let is_in_use = e
            .downcast_ref::<io::Error>()
            .map(|io_err| io_err.kind() == io::ErrorKind::AddrInUse)
            .unwrap_or(false)
            || e.to_string().to_ascii_lowercase().contains("address already in use");
        if is_in_use {
            let next_port = port.checked_add(1).unwrap_or(port.saturating_sub(1));
            anyhow::anyhow!(
                "Failed to bind HTTP server on {}: address already in use (EADDRINUSE).\n  \
                 Hint: Another process is already listening on port {}. Stop it or pass `--port {}`.",
                addr,
                port,
                next_port
            )
        } else {
            anyhow::anyhow!("Failed to bind HTTP server on {}: {}", addr, e)
        }
    })
}

pub fn run_server(opts: ServeOptions) -> Result<()> {
    // Bind TCP listener before loading model weights so EADDRINUSE fails immediately.
    let addr = format!("{}:{}", opts.host, opts.port);
    let server = bind_http_server(&opts.host, opts.port)?;

    let tok_cfg = load_token_config(&opts.target)?;
    let tokenizer = Arc::new(
        Tokenizer::from_file(opts.target.join("tokenizer.json"))
            .map_err(|e| anyhow::anyhow!("Failed to load tokenizer.json: {}", e))?,
    );

    let request_limits = RequestLimits::new(
        opts.cache_cap,
        opts.k_blk,
        opts.max_prompt_len,
        opts.default_max_tokens,
    );
    let effective_max_prompt = request_limits.effective_max_prompt_tokens();
    let model_id = Arc::new(opts.model_id.clone());
    let cfg = EngineConfig {
        target_dir: opts.target.clone(),
        draft_dir: opts.draft.clone(),
        batch_size: opts.batch_size,
        k_blk: opts.k_blk,
        dspark_budget: opts.dspark_budget,
        cache_cap: opts.cache_cap,
        max_prompt_len: effective_max_prompt,
    };

    let (req_tx, req_rx) = mpsc::channel::<PendingRequest>();
    let (ready_tx, ready_rx) = mpsc::channel::<Result<(f64, f64, f64)>>();
    let metrics = Arc::new(ServerMetrics::new(opts.batch_size));

    let worker_tok = Arc::clone(&tokenizer);
    let worker_metrics = Arc::clone(&metrics);
    let bos_token_id: Option<i32> = tok_cfg.bos_token_id.into();
    let eos_ids = tok_cfg.eos_token_ids.clone();

    // Dedicated GPU worker thread (CUDA context + captured graphs stay thread-local).
    thread::spawn(move || {
        let init_res =
            (|| -> Result<(crate::engine::Engine<crate::engine::Ready>, (f64, f64, f64))> {
                let engine = Engine::<Init>::new(cfg)?;
                let summary = engine.vram_summary_gib();
                let ready = engine.autotune()?.prepare_serve()?;
                Ok((ready, summary))
            })();

        let mut engine = match init_res {
            Ok((eng, summary)) => {
                let _ = ready_tx.send(Ok(summary));
                eng
            }
            Err(e) => {
                let _ = ready_tx.send(Err(e));
                return;
            }
        };

        let b_count = engine.batch_size();
        let mut scratch = engine.new_serve_scratch();
        let mut slots: Vec<Option<ActiveSlot>> = (0..b_count).map(|_| None).collect();
        let mut slot_max_new: Vec<usize> = vec![0; b_count];

        let admit = |engine: &mut crate::engine::Engine<crate::engine::Ready>,
                     slots: &mut [Option<ActiveSlot>],
                     slot_max_new: &mut [usize],
                     b: usize,
                     req: PendingRequest,
                     eos_ids: &[i32],
                     tokenizer: &Tokenizer,
                     metrics: &Arc<ServerMetrics>| {
            let PendingRequest {
                prompt_ids,
                max_tokens,
                stops,
                parse_channels,
                tools,
                sampling,
                arrived_at,
                cancel,
                tx,
                _queue_guard,
            } = req;
            drop(_queue_guard);

            // Skip GPU prefill entirely if the client disconnected while queued.
            if cancel.is_cancelled() {
                return;
            }

            let prompt_tokens = prompt_ids.len();
            let prefill_start = Instant::now();
            match engine.prefill_slot_for_serve(b, &prompt_ids, eos_ids, max_tokens, sampling) {
                Ok((tok0_opt, finish_opt)) => {
                    let first_token_at = Instant::now();
                    metrics
                        .prompt_tokens_total
                        .fetch_add(prompt_tokens as u64, Ordering::Relaxed);
                    let ttft_dur = arrived_at.elapsed();
                    let ttft_us = ttft_dur.as_micros() as u64;
                    let ttft_ms = ttft_dur.as_secs_f64() * 1000.0;
                    let prefill_s = first_token_at.duration_since(prefill_start).as_secs_f64();
                    let prefill_tok_s = if prefill_s > 0.0 {
                        prompt_tokens as f64 / prefill_s
                    } else {
                        0.0
                    };
                    metrics.ttft_us_sum.fetch_add(ttft_us, Ordering::Relaxed);
                    metrics.ttft_count.fetch_add(1, Ordering::Relaxed);

                    let mut active = ActiveSlot {
                        prompt_tokens,
                        emitted_u32: Vec::with_capacity(max_tokens.min(1024)),
                        prev_text: String::new(),
                        prev_reasoning: String::new(),
                        latest_content: String::new(),
                        latest_reasoning: String::new(),
                        stop_hit: false,
                        emitted_tool_calls: 0,
                        stops,
                        parse_channels,
                        tools,
                        ttft_ms,
                        prefill_tok_s,
                        first_token_at,
                        cancel: cancel.clone(),
                        tx,
                        guard: ActiveSlotGuard::acquire(cancel, Arc::clone(metrics)),
                    };
                    let mut stopped_early = false;
                    if let Some(tok0) = tok0_opt {
                        metrics
                            .generated_tokens_total
                            .fetch_add(1, Ordering::Relaxed);
                        if !active.push_token(tok0, eos_ids, tokenizer) {
                            stopped_early = true;
                        }
                    }
                    if let Some(reason) = finish_opt {
                        active.flush_pending();
                        active.mark_finished();
                        if !active.is_cancelled() {
                            metrics.requests_ok.fetch_add(1, Ordering::Relaxed);
                            let _ = active.tx.send(TokenEvent::Finished {
                                finish_reason: active.final_finish_reason(reason),
                                prompt_tokens,
                                completion_tokens: active.emitted_u32.len(),
                                timings: active.finish_timings(),
                            });
                        }
                    } else if stopped_early {
                        engine.mark_slot_done(b);
                        active.flush_pending();
                        active.mark_finished();
                        if !active.is_cancelled() {
                            metrics.requests_ok.fetch_add(1, Ordering::Relaxed);
                            let _ = active.tx.send(TokenEvent::Finished {
                                finish_reason: active.final_finish_reason("stop"),
                                prompt_tokens,
                                completion_tokens: active.emitted_u32.len(),
                                timings: active.finish_timings(),
                            });
                        }
                    } else {
                        slot_max_new[b] = max_tokens;
                        slots[b] = Some(active);
                    }
                }
                Err(e) => {
                    metrics.requests_err.fetch_add(1, Ordering::Relaxed);
                    let _ = tx.send(TokenEvent::Error(e.to_string()));
                }
            }
        };

        loop {
            // If all slots are idle, block until at least one request arrives.
            if !engine.has_active_slots() {
                match req_rx.recv() {
                    Ok(first) => {
                        admit(
                            &mut engine,
                            &mut slots,
                            &mut slot_max_new,
                            0,
                            first,
                            &eos_ids,
                            &worker_tok,
                            &worker_metrics,
                        );
                    }
                    Err(_) => break,
                }
            }

            // Fill any other free slots non-blockingly so concurrent requests batch immediately.
            let mut admit_state = (&mut engine, &mut slots, &mut slot_max_new);
            if !fill_free_slots(
                b_count,
                &req_rx,
                &mut admit_state,
                |(eng, sl, _), b| eng.is_slot_free(b) && sl[b].is_none(),
                |(eng, sl, max_new), b, req| {
                    admit(
                        eng,
                        sl,
                        max_new,
                        b,
                        req,
                        &eos_ids,
                        &worker_tok,
                        &worker_metrics,
                    );
                },
            ) {
                return;
            }

            if !engine.has_active_slots() {
                continue;
            }

            match engine.step_serve_round(&mut scratch, &slot_max_new, &eos_ids, |b, tok| {
                worker_metrics
                    .generated_tokens_total
                    .fetch_add(1, Ordering::Relaxed);
                if let Some(slot) = slots[b].as_mut() {
                    slot.push_token(tok, &eos_ids, &worker_tok)
                } else {
                    false
                }
            }) {
                Ok(outcome) => {
                    worker_metrics
                        .decode_rounds_total
                        .fetch_add(1, Ordering::Relaxed);
                    worker_metrics
                        .decode_round_us_sum
                        .fetch_add((outcome.round_ms * 1000.0) as u64, Ordering::Relaxed);
                    worker_metrics
                        .decode_active_stream_rounds
                        .fetch_add(outcome.active_streams as u64, Ordering::Relaxed);
                    worker_metrics
                        .dspark_accepted_total
                        .fetch_add(outcome.tokens_accepted as u64, Ordering::Relaxed);
                    worker_metrics
                        .dspark_verified_total
                        .fetch_add(outcome.verified_slots as u64, Ordering::Relaxed);

                    for (b, reason) in outcome.finished {
                        if let Some(mut slot) = slots[b].take() {
                            slot.flush_pending();
                            slot.mark_finished();
                            if !slot.is_cancelled() {
                                worker_metrics.requests_ok.fetch_add(1, Ordering::Relaxed);
                                let final_reason = slot.final_finish_reason(reason);
                                let timings = slot.finish_timings();
                                let _ = slot.tx.send(TokenEvent::Finished {
                                    finish_reason: final_reason,
                                    prompt_tokens: slot.prompt_tokens,
                                    completion_tokens: slot.emitted_u32.len(),
                                    timings,
                                });
                            }
                        }
                    }
                }
                Err(e) => {
                    eprintln!("[serve] GPU decode round error: {:#}", e);
                    engine.abort_all_slots();
                    for slot_opt in slots.iter_mut() {
                        if let Some(slot) = slot_opt.take() {
                            worker_metrics.requests_err.fetch_add(1, Ordering::Relaxed);
                            let _ = slot.tx.send(TokenEvent::Error(e.to_string()));
                        }
                    }
                }
            }
        }
    });

    let (v_t, v_d, load_s) = ready_rx
        .recv()
        .context("GPU worker exited during startup")??;

    let mode = if opts.dspark_budget > 0 {
        format!(
            "DSpark (B={}, K={}, T={})",
            opts.batch_size, opts.k_blk, opts.dspark_budget
        )
    } else {
        format!("Fixed-K (B={}, K={})", opts.batch_size, opts.k_blk)
    };
    eprintln!(
        "Loaded Target ({:.2} GiB) + Draft ({:.2} GiB) in {:.2} s | {} | cache_cap={}",
        v_t, v_d, load_s, mode, opts.cache_cap
    );
    eprintln!("OpenAI-compatible server listening on http://{}", addr);
    eprintln!("  GET  /health");
    eprintln!("  GET  /metrics              (Prometheus text format)");
    eprintln!("  GET  /v1/models");
    eprintln!("  POST /v1/chat/completions  (stream: true/false)");
    eprintln!("  POST /v1/completions       (stream: true/false)");

    let req_counter = Arc::new(AtomicU64::new(1));

    for request in server.incoming_requests() {
        let tx = req_tx.clone();
        let tok = Arc::clone(&tokenizer);
        let ctr = Arc::clone(&req_counter);
        let met = Arc::clone(&metrics);
        let mid = Arc::clone(&model_id);
        let limits = request_limits;
        thread::spawn(move || {
            handle_http_request(request, tx, tok, ctr, met, limits, mid, bos_token_id)
        });
    }

    Ok(())
}

/// Drain `rx` non-blockingly into any free slots, looping per slot so already-cancelled or
/// immediately-finished requests do not leave a slot empty for a full decode round.
/// Returns `false` if the request channel is disconnected.
fn fill_free_slots<S, T>(
    b_count: usize,
    rx: &mpsc::Receiver<T>,
    state: &mut S,
    mut is_free: impl FnMut(&S, usize) -> bool,
    mut admit_slot: impl FnMut(&mut S, usize, T),
) -> bool {
    'fill: for b in 0..b_count {
        while is_free(state, b) {
            match rx.try_recv() {
                Ok(req) => admit_slot(state, b, req),
                Err(mpsc::TryRecvError::Empty) => break 'fill,
                Err(mpsc::TryRecvError::Disconnected) => return false,
            }
        }
    }
    true
}

fn handle_http_request(
    mut req: Request,
    worker_tx: mpsc::Sender<PendingRequest>,
    tokenizer: Arc<Tokenizer>,
    counter: Arc<AtomicU64>,
    metrics: Arc<ServerMetrics>,
    limits: RequestLimits,
    model_id: Arc<String>,
    bos_token_id: Option<i32>,
) {
    let url = req.url().split('?').next().unwrap_or(req.url()).to_string();
    let method = req.method().clone();
    let want_timings = request_wants_timings(req.headers());

    if method == Method::Options {
        let resp = Response::empty(StatusCode(204))
            .with_header(
                Header::from_bytes(&b"Access-Control-Allow-Origin"[..], &b"*"[..]).unwrap(),
            )
            .with_header(
                Header::from_bytes(&b"Access-Control-Allow-Headers"[..], &b"*"[..]).unwrap(),
            )
            .with_header(
                Header::from_bytes(
                    &b"Access-Control-Allow-Methods"[..],
                    &b"GET, POST, OPTIONS"[..],
                )
                .unwrap(),
            );
        let _ = req.respond(resp);
        return;
    }

    if method == Method::Get && url == "/health" {
        send_json(
            req,
            200,
            &serde_json::json!({
                "status": "ok",
                "active_slots": metrics.active_slots.load(Ordering::Relaxed),
                "queued_requests": metrics.queued_requests.load(Ordering::Relaxed),
                "slot_capacity": metrics.slot_capacity
            }),
        );
        return;
    }

    if method == Method::Get && url == "/metrics" {
        let body = metrics.render_prometheus();
        let resp = Response::from_string(body)
            .with_status_code(StatusCode(200))
            .with_header(
                Header::from_bytes(
                    &b"Content-Type"[..],
                    &b"text/plain; version=0.0.4; charset=utf-8"[..],
                )
                .unwrap(),
            );
        let _ = req.respond(resp);
        return;
    }

    if method == Method::Get && url == "/v1/models" {
        send_json(
            req,
            200,
            &serde_json::json!({
                "object": "list",
                "data": [{
                    "id": model_id.as_str(),
                    "object": "model",
                    "created": unix_ts(),
                    "owned_by": "meta-models"
                }]
            }),
        );
        return;
    }

    if method != Method::Post || (url != "/v1/chat/completions" && url != "/v1/completions") {
        send_error(req, 404, format!("Unknown endpoint: {} {}", method, url));
        return;
    }

    let content_len = req.body_length();
    let body = match read_bounded_body(req.as_reader(), content_len, MAX_REQUEST_BODY_BYTES) {
        Ok(b) => b,
        Err(BodyReadError::TooLarge { max_bytes }) => {
            metrics.requests_err.fetch_add(1, Ordering::Relaxed);
            send_error(
                req,
                413,
                format!(
                    "Request body exceeds maximum allowed size of {} bytes",
                    max_bytes
                ),
            );
            return;
        }
        Err(BodyReadError::InvalidUtf8(e)) => {
            metrics.requests_err.fetch_add(1, Ordering::Relaxed);
            send_error(req, 400, format!("Request body is not valid UTF-8: {}", e));
            return;
        }
        Err(BodyReadError::Io(e)) => {
            metrics.requests_err.fetch_add(1, Ordering::Relaxed);
            send_error(req, 400, format!("Failed to read request body: {}", e));
            return;
        }
    };

    let is_chat = url == "/v1/chat/completions";
    let (
        model_name,
        prompt_str,
        requested_max_tokens,
        default_max_tokens,
        stream,
        include_usage,
        stops,
        parse_channels,
        tools,
        sampling_params,
    ) = if is_chat {
        match serde_json::from_str::<ChatCompletionRequest>(&body) {
            Ok(parsed) => {
                if let Err(msg) = validate_chat_messages(&parsed.messages) {
                    metrics.requests_err.fetch_add(1, Ordering::Relaxed);
                    send_error(req, 400, msg);
                    return;
                }
                if parsed.max_completion_tokens == Some(0) || parsed.max_tokens == Some(0) {
                    metrics.requests_err.fetch_add(1, Ordering::Relaxed);
                    send_error(req, 400, "`max_tokens` must be >= 1");
                    return;
                }
                let reasoning_strength = match resolve_reasoning_strength(&parsed) {
                    Ok(v) => v,
                    Err(msg) => {
                        metrics.requests_err.fetch_add(1, Ordering::Relaxed);
                        send_error(req, 400, msg);
                        return;
                    }
                };
                let resolved_tools = match resolve_tools(parsed.tools, parsed.tool_choice.as_ref())
                {
                    Ok(v) => v,
                    Err(msg) => {
                        metrics.requests_err.fetch_add(1, Ordering::Relaxed);
                        send_error(req, 400, msg);
                        return;
                    }
                };
                let json_schema =
                    extract_response_format_json_schema(parsed.response_format.as_ref());
                let req_max_tok = parsed.max_completion_tokens.or(parsed.max_tokens);
                let stops = parsed.stop.map(|s| s.into_vec()).unwrap_or_default();
                let inc_usage = parsed
                    .stream_options
                    .map(|o| o.include_usage)
                    .unwrap_or(false);
                let prompt = match format_chat_prompt(
                    &parsed.messages,
                    reasoning_strength,
                    &resolved_tools,
                    json_schema,
                ) {
                    Ok(p) => p,
                    Err(msg) => {
                        metrics.requests_err.fetch_add(1, Ordering::Relaxed);
                        send_error(req, 400, msg);
                        return;
                    }
                };
                let parse_ch = reasoning_strength.is_some()
                    || !resolved_tools.is_empty()
                    || json_schema.is_some();
                (
                    parsed.model.unwrap_or_else(|| (*model_id).clone()),
                    prompt,
                    req_max_tok,
                    limits.default_max_tokens,
                    parsed.stream,
                    inc_usage,
                    stops,
                    parse_ch,
                    resolved_tools,
                    parsed.sampling.into_params(),
                )
            }
            Err(e) => {
                metrics.requests_err.fetch_add(1, Ordering::Relaxed);
                send_error(req, 400, format!("Invalid JSON body: {}", e));
                return;
            }
        }
    } else {
        match serde_json::from_str::<CompletionRequest>(&body) {
            Ok(parsed) => {
                if parsed.prompt.is_empty() {
                    metrics.requests_err.fetch_add(1, Ordering::Relaxed);
                    send_error(req, 400, "`prompt` must be non-empty");
                    return;
                }
                if parsed.max_tokens == Some(0) {
                    metrics.requests_err.fetch_add(1, Ordering::Relaxed);
                    send_error(req, 400, "`max_tokens` must be >= 1");
                    return;
                }
                let stops = parsed.stop.map(|s| s.into_vec()).unwrap_or_default();
                let inc_usage = parsed
                    .stream_options
                    .map(|o| o.include_usage)
                    .unwrap_or(false);
                (
                    parsed.model.unwrap_or_else(|| (*model_id).clone()),
                    parsed.prompt,
                    parsed.max_tokens,
                    limits.default_max_tokens,
                    parsed.stream,
                    inc_usage,
                    stops,
                    false,
                    Vec::new(),
                    parsed.sampling.into_params(),
                )
            }
            Err(e) => {
                metrics.requests_err.fetch_add(1, Ordering::Relaxed);
                send_error(req, 400, format!("Invalid JSON body: {}", e));
                return;
            }
        }
    };

    if let Err((status, msg)) = validate_serve_sampling(&sampling_params) {
        metrics.requests_err.fetch_add(1, Ordering::Relaxed);
        send_error(req, status, msg);
        return;
    }

    let enc = match tokenizer.encode(prompt_str.as_str(), !is_chat) {
        Ok(e) => e,
        Err(e) => {
            metrics.requests_err.fetch_add(1, Ordering::Relaxed);
            send_error(req, 400, format!("Tokenization failed: {}", e));
            return;
        }
    };
    let mut prompt_ids: Vec<i32> = enc.get_ids().iter().map(|&id| id as i32).collect();
    if !is_chat {
        if let Some(bos) = bos_token_id {
            if !prompt_ids.is_empty() && prompt_ids[0] != bos {
                prompt_ids.insert(0, bos);
            }
        }
    }
    let max_tokens = match validate_prompt_and_max_tokens(
        prompt_ids.len(),
        requested_max_tokens,
        default_max_tokens,
        limits,
    ) {
        Ok(v) => v,
        Err(msg) => {
            metrics.requests_err.fetch_add(1, Ordering::Relaxed);
            send_error(req, 400, msg);
            return;
        }
    };

    let cancel_token = CancelToken::new();
    let mut req_guard = RequestCancelGuard::acquire(cancel_token.clone(), Arc::clone(&metrics));
    let queue_guard = QueuedRequestGuard::acquire(Arc::clone(&metrics));
    let (tok_tx, tok_rx) = mpsc::channel::<TokenEvent>();
    if worker_tx
        .send(PendingRequest {
            prompt_ids,
            max_tokens,
            stops,
            parse_channels,
            tools,
            sampling: sampling_params,
            arrived_at: Instant::now(),
            cancel: cancel_token.clone(),
            tx: tok_tx,
            _queue_guard: queue_guard,
        })
        .is_err()
    {
        req_guard.mark_completed();
        metrics.requests_err.fetch_add(1, Ordering::Relaxed);
        send_error(req, 503, "Inference worker is not running");
        return;
    }

    let req_id = format!(
        "{}-{}",
        if is_chat { "chatcmpl" } else { "cmpl" },
        counter.fetch_add(1, Ordering::Relaxed)
    );
    let created = unix_ts();

    if stream {
        let (sse_tx, sse_rx) = mpsc::channel::<Vec<u8>>();
        let model_clone = model_name.clone();
        let req_id_clone = req_id.clone();
        let stream_finished = Arc::new(AtomicBool::new(false));
        let stream_finished_writer = Arc::clone(&stream_finished);
        let sse_cancel = cancel_token.clone();

        thread::spawn(move || {
            let mut panic_guard = CancelOnDrop::new(sse_cancel.clone());
            if is_chat {
                let first = serde_json::json!({
                    "id": req_id_clone,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_clone,
                    "choices": [{
                        "index": 0,
                        "delta": { "role": "assistant" },
                        "finish_reason": null
                    }]
                });
                if sse_tx
                    .send(format!("data: {}\n\n", first).into_bytes())
                    .is_err()
                {
                    return;
                }
            }

            loop {
                match tok_rx.recv_timeout(SSE_POLL_INTERVAL) {
                    Ok(ev) => match ev {
                        TokenEvent::ReasoningDelta(text) => {
                            let chunk = serde_json::json!({
                                "id": req_id_clone,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_clone,
                                "choices": [{
                                    "index": 0,
                                    "delta": { "reasoning_content": text },
                                    "finish_reason": null
                                }]
                            });
                            if sse_tx
                                .send(format!("data: {}\n\n", chunk).into_bytes())
                                .is_err()
                            {
                                return;
                            }
                        }
                        TokenEvent::ToolCall { index, call } => {
                            let chunk = serde_json::json!({
                                "id": req_id_clone,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_clone,
                                "choices": [{
                                    "index": 0,
                                    "delta": {
                                        "tool_calls": [call.to_openai_delta_json(index)]
                                    },
                                    "finish_reason": null
                                }]
                            });
                            if sse_tx
                                .send(format!("data: {}\n\n", chunk).into_bytes())
                                .is_err()
                            {
                                return;
                            }
                        }
                        TokenEvent::Delta(text) => {
                            let chunk = if is_chat {
                                serde_json::json!({
                                    "id": req_id_clone,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": model_clone,
                                    "choices": [{
                                        "index": 0,
                                        "delta": { "content": text },
                                        "finish_reason": null
                                    }]
                                })
                            } else {
                                serde_json::json!({
                                    "id": req_id_clone,
                                    "object": "text_completion",
                                    "created": created,
                                    "model": model_clone,
                                    "choices": [{
                                        "index": 0,
                                        "text": text,
                                        "finish_reason": null
                                    }]
                                })
                            };
                            if sse_tx
                                .send(format!("data: {}\n\n", chunk).into_bytes())
                                .is_err()
                            {
                                return;
                            }
                        }
                        TokenEvent::Finished {
                            finish_reason,
                            prompt_tokens,
                            completion_tokens,
                            timings: _,
                        } => {
                            let chunk = if is_chat {
                                serde_json::json!({
                                    "id": req_id_clone,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": model_clone,
                                    "choices": [{
                                        "index": 0,
                                        "delta": {},
                                        "finish_reason": finish_reason
                                    }]
                                })
                            } else {
                                serde_json::json!({
                                    "id": req_id_clone,
                                    "object": "text_completion",
                                    "created": created,
                                    "model": model_clone,
                                    "choices": [{
                                        "index": 0,
                                        "text": "",
                                        "finish_reason": finish_reason
                                    }]
                                })
                            };
                            let _ = sse_tx.send(format!("data: {}\n\n", chunk).into_bytes());
                            if include_usage {
                                let usage_chunk = serde_json::json!({
                                    "id": req_id_clone,
                                    "object": if is_chat { "chat.completion.chunk" } else { "text_completion" },
                                    "created": created,
                                    "model": model_clone,
                                    "choices": [],
                                    "usage": {
                                        "prompt_tokens": prompt_tokens,
                                        "completion_tokens": completion_tokens,
                                        "total_tokens": prompt_tokens + completion_tokens
                                    }
                                });
                                let _ =
                                    sse_tx.send(format!("data: {}\n\n", usage_chunk).into_bytes());
                            }
                            let _ = sse_tx.send(b"data: [DONE]\n\n".to_vec());
                            stream_finished_writer.store(true, Ordering::Release);
                            break;
                        }
                        TokenEvent::Error(msg) => {
                            let err = serde_json::json!({
                                "error": { "message": msg, "type": "server_error" }
                            });
                            let _ = sse_tx.send(format!("data: {}\n\n", err).into_bytes());
                            let _ = sse_tx.send(b"data: [DONE]\n\n".to_vec());
                            stream_finished_writer.store(true, Ordering::Release);
                            break;
                        }
                    },
                    Err(mpsc::RecvTimeoutError::Timeout) => {
                        if sse_cancel.is_cancelled() {
                            break;
                        }
                    }
                    Err(mpsc::RecvTimeoutError::Disconnected) => {
                        if !sse_cancel.is_cancelled() {
                            let err = serde_json::json!({
                                "error": {
                                    "message": "Inference worker disconnected unexpectedly",
                                    "type": "server_error"
                                }
                            });
                            let _ = sse_tx.send(format!("data: {}\n\n", err).into_bytes());
                            let _ = sse_tx.send(b"data: [DONE]\n\n".to_vec());
                            stream_finished_writer.store(true, Ordering::Release);
                        }
                        break;
                    }
                }
            }
            panic_guard.disarm();
        });

        let mut headers = cors_headers("text/event-stream");
        headers.push(Header::from_bytes(&b"Cache-Control"[..], &b"no-cache"[..]).unwrap());
        headers.push(Header::from_bytes(&b"X-Accel-Buffering"[..], &b"no"[..]).unwrap());
        let resp = Response::new(
            StatusCode(200),
            headers,
            ChannelReader::new(sse_rx, stream_finished, req_guard),
            None,
            None,
        );
        let _ = req.respond(resp);
    } else {
        let mut full_text = String::new();
        let mut full_reasoning = String::new();
        let mut tool_calls: Vec<ParsedToolCall> = Vec::new();
        let mut finish_reason = "stop";
        let mut prompt_tokens = 0usize;
        let mut completion_tokens = 0usize;
        let mut req_timings: Option<RequestTimings> = None;
        let mut finished = false;

        while let Ok(ev) = tok_rx.recv() {
            match ev {
                TokenEvent::Delta(t) => full_text.push_str(&t),
                TokenEvent::ReasoningDelta(r) => full_reasoning.push_str(&r),
                TokenEvent::ToolCall { call, .. } => tool_calls.push(call),
                TokenEvent::Finished {
                    finish_reason: fr,
                    prompt_tokens: pt,
                    completion_tokens: ct,
                    timings,
                } => {
                    finish_reason = fr;
                    prompt_tokens = pt;
                    completion_tokens = ct;
                    req_timings = Some(timings);
                    finished = true;
                    break;
                }
                TokenEvent::Error(msg) => {
                    req_guard.mark_completed();
                    send_error(req, 500, msg);
                    return;
                }
            }
        }

        if !finished {
            req_guard.mark_completed();
            metrics.requests_err.fetch_add(1, Ordering::Relaxed);
            send_error(req, 503, "Inference worker disconnected unexpectedly");
            return;
        }

        let resp_json = if is_chat {
            let content_val = if !tool_calls.is_empty() && full_text.is_empty() {
                serde_json::Value::Null
            } else {
                serde_json::Value::String(full_text)
            };
            let mut msg_obj = serde_json::json!({
                "role": "assistant",
                "content": content_val
            });
            if !full_reasoning.is_empty() {
                msg_obj["reasoning_content"] = serde_json::Value::String(full_reasoning);
            }
            if !tool_calls.is_empty() {
                msg_obj["tool_calls"] = serde_json::Value::Array(
                    tool_calls.iter().map(|c| c.to_openai_json()).collect(),
                );
            }
            serde_json::json!({
                "id": req_id,
                "object": "chat.completion",
                "created": created,
                "model": model_name,
                "choices": [{
                    "index": 0,
                    "message": msg_obj,
                    "finish_reason": finish_reason
                }],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens
                }
            })
        } else {
            serde_json::json!({
                "id": req_id,
                "object": "text_completion",
                "created": created,
                "model": model_name,
                "choices": [{
                    "index": 0,
                    "text": full_text,
                    "finish_reason": finish_reason
                }],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens
                }
            })
        };
        let mut extra_headers = Vec::new();
        if want_timings {
            if let Some(timings) = req_timings {
                let header_val = format_timings_header(timings);
                if let Ok(hdr) = Header::from_bytes(&b"X-Muse-Timings"[..], header_val.as_bytes()) {
                    extra_headers.push(hdr);
                }
            }
        }
        send_json_with_headers(req, 200, &resp_json, extra_headers);
        req_guard.mark_completed();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::{AssistantFunctionCall, FunctionDefinition};

    fn sample_tools() -> Vec<ToolDefinition> {
        vec![ToolDefinition {
            tool_type: "function".to_string(),
            function: FunctionDefinition {
                name: "get_weather".to_string(),
                description: Some("Get current weather for a city".to_string()),
                parameters: Some(serde_json::json!({
                    "type": "object",
                    "properties": {
                        "location": { "type": "string" },
                        "unit": { "type": "string" }
                    },
                    "required": ["location"]
                })),
            },
            name: None,
            description: None,
            tools: None,
        }]
    }

    #[test]
    fn format_chat_prompt_with_tools_ends_with_assistant_header() {
        let msgs = vec![ChatMessage {
            role: "user".to_string(),
            content: serde_json::json!("What is the weather in Tokyo?"),
            ..Default::default()
        }];
        let tools = sample_tools();
        let prompt = format_chat_prompt_with_date(&msgs, None, &tools, None, "2026-04-01").unwrap();
        assert!(prompt.contains("Current date: 2026-04-01."));
        assert!(prompt.contains("Here are the functions available in JSONSchema format:"));
        assert!(prompt.contains(
            "# Valid recipients: \"self\", \"commentary\", \"[func_name] (e.g., get_weather)\", \"user\"."
        ));
        assert!(prompt.ends_with("<|start|>assistant"));
        assert!(!prompt.ends_with("to=user<|message|>"));
    }

    #[test]
    fn format_chat_prompt_handles_tool_roundtrip_history() {
        let msgs = vec![
            ChatMessage {
                role: "user".to_string(),
                content: serde_json::json!("Weather in Tokyo?"),
                ..Default::default()
            },
            ChatMessage {
                role: "assistant".to_string(),
                content: serde_json::Value::Null,
                tool_calls: Some(vec![AssistantToolCall {
                    id: "call_0".to_string(),
                    call_type: "function".to_string(),
                    function: AssistantFunctionCall {
                        name: "get_weather".to_string(),
                        arguments: "{\"location\":\"Tokyo\"}".to_string(),
                    },
                }]),
                ..Default::default()
            },
            ChatMessage {
                role: "tool".to_string(),
                content: serde_json::json!("{\"temp_c\": 21}"),
                tool_call_id: Some("call_0".to_string()),
                ..Default::default()
            },
        ];
        let prompt =
            format_chat_prompt_with_date(&msgs, None, &sample_tools(), None, "2026-04-01").unwrap();
        assert!(
            prompt.contains("<|start|>assistant to=get_weather<|message|><atem:function_calls>")
        );
        assert!(prompt.contains("<|start|>tool get_weather<|message|><tool_output name=\"get_weather\">\n{\"temp_c\": 21}\n</tool_output><|eot|>"));
    }

    #[test]
    fn system_prompt_order_and_reasoning_effort_rewrite_dedup() {
        let msgs = vec![
            ChatMessage {
                role: "system".to_string(),
                content: serde_json::json!("Be helpful. Reasoning effort: 64."),
                ..Default::default()
            },
            ChatMessage {
                role: "user".to_string(),
                content: serde_json::json!("Hi"),
                ..Default::default()
            },
        ];
        let schema = serde_json::json!({
            "type": "object",
            "properties": { "answer": { "type": "string" } }
        });
        let prompt = format_chat_prompt_with_date(
            &msgs,
            Some(256),
            &sample_tools(),
            Some(&schema),
            "2026-04-15",
        )
        .unwrap();

        let p_id = prompt
            .find("You are an open source large language model trained by Meta Superintelligence Labs")
            .unwrap();
        let p_cutoff = prompt.find("Knowledge cutoff: 2026-02-28.").unwrap();
        let p_date = prompt.find("Current date: 2026-04-15.").unwrap();
        let p_instr = prompt.find("Be helpful. Reasoning strength: 64.").unwrap();
        let p_tools = prompt.find("// Function schemas").unwrap();
        let p_schema = prompt
            .find("In your final response to the user's latest message the output must adhere to the following json schema:")
            .unwrap();
        let p_recip = prompt.find("# Valid recipients:").unwrap();

        assert!(p_id < p_cutoff);
        assert!(p_cutoff < p_date);
        assert!(p_date < p_instr);
        assert!(p_instr < p_tools);
        assert!(p_tools < p_schema);
        assert!(p_schema < p_recip);
        // Because instructions already contained `Reasoning strength:`, no duplicate `Reasoning strength: 256.` is appended.
        assert!(!prompt.contains("Reasoning strength: 256."));

        // Without pre-existing reasoning strength, Reasoning strength: 256. appears after json_schema and before Valid recipients.
        let msgs2 = vec![
            ChatMessage {
                role: "developer".to_string(),
                content: serde_json::json!("Always be concise."),
                ..Default::default()
            },
            ChatMessage {
                role: "user".to_string(),
                content: serde_json::json!("Hi"),
                ..Default::default()
            },
        ];
        let prompt2 = format_chat_prompt_with_date(
            &msgs2,
            Some(256),
            &sample_tools(),
            Some(&schema),
            "2026-04-15",
        )
        .unwrap();
        let p2_schema = prompt2
            .find("In your final response to the user's latest message the output must adhere to the following json schema:")
            .unwrap();
        let p2_strength = prompt2.find("Reasoning strength: 256.").unwrap();
        let p2_recip = prompt2.find("# Valid recipients:").unwrap();
        assert!(p2_schema < p2_strength);
        assert!(p2_strength < p2_recip);
    }

    #[test]
    fn reasoning_controls_accept_all_sources_and_reject_conflicts() {
        let ok_openrouter: ChatCompletionRequest = serde_json::from_str(
            r#"{"messages":[{"role":"user","content":"hi"}],"reasoning":{"effort":"high"}}"#,
        )
        .unwrap();
        assert_eq!(
            resolve_reasoning_strength(&ok_openrouter).unwrap(),
            Some(256)
        );

        let ok_kwargs: ChatCompletionRequest = serde_json::from_str(
            r#"{"messages":[{"role":"user","content":"hi"}],"chat_template_kwargs":{"reasoning_effort":"xhigh","reasoning_strength":"xhigh"}}"#,
        )
        .unwrap();
        assert_eq!(resolve_reasoning_strength(&ok_kwargs).unwrap(), Some(512));

        let ok_matching_all: ChatCompletionRequest = serde_json::from_str(
            r#"{"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"medium","reasoning":{"effort":"medium"},"chat_template_kwargs":{"reasoning_strength":32}}"#,
        )
        .unwrap();
        assert_eq!(
            resolve_reasoning_strength(&ok_matching_all).unwrap(),
            Some(32)
        );

        let conflict_or: ChatCompletionRequest = serde_json::from_str(
            r#"{"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"low","reasoning":{"effort":"high"}}"#,
        )
        .unwrap();
        assert!(resolve_reasoning_strength(&conflict_or)
            .unwrap_err()
            .contains("Conflicting"));

        let conflict_kwargs: ChatCompletionRequest = serde_json::from_str(
            r#"{"messages":[{"role":"user","content":"hi"}],"reasoning":{"effort":"high"},"chat_template_kwargs":{"reasoning_strength":"low"}}"#,
        )
        .unwrap();
        assert!(resolve_reasoning_strength(&conflict_kwargs)
            .unwrap_err()
            .contains("Conflicting"));
    }

    #[test]
    fn multiturn_reasoning_replay_eom_developer_and_unresolvable_tool_error() {
        let msgs = vec![
            ChatMessage {
                role: "user".to_string(),
                content: serde_json::json!("Part 1"),
                ..Default::default()
            },
            ChatMessage {
                role: "user".to_string(),
                content: serde_json::json!("Part 2"),
                ..Default::default()
            },
            ChatMessage {
                role: "developer".to_string(),
                content: serde_json::json!("Mid-turn developer note"),
                ..Default::default()
            },
            ChatMessage {
                role: "assistant".to_string(),
                content: serde_json::json!("Final answer"),
                reasoning_content: Some("Step by step thinking".to_string()),
                ..Default::default()
            },
        ];
        let prompt = format_chat_prompt_with_date(&msgs, Some(8), &[], None, "2026-04-15").unwrap();
        assert!(prompt.contains(
            "<|start|>user<|message|>Part 1<|eom|><|start|>user<|message|>Part 2<|eot|>"
        ));
        assert!(prompt.contains("<|start|>developer<|message|>Mid-turn developer note<|eot|>"));
        assert!(prompt.contains(
            "<|start|>assistant to=self<|message|>Step by step thinking<|eom|><|start|>assistant to=user<|message|>Final answer<|eot|>"
        ));

        // Unresolvable tool message returns Err (mapped to HTTP 400).
        let bad_tool_msgs = vec![
            ChatMessage {
                role: "user".to_string(),
                content: serde_json::json!("Hi"),
                ..Default::default()
            },
            ChatMessage {
                role: "tool".to_string(),
                content: serde_json::json!("result"),
                tool_call_id: Some("missing_call".to_string()),
                ..Default::default()
            },
        ];
        assert!(
            format_chat_prompt_with_date(&bad_tool_msgs, None, &[], None, "2026-04-15").is_err()
        );
    }

    #[test]
    fn civil_from_days_matches_known_dates() {
        assert_eq!(civil_from_days(0), (1970, 1, 1));
        assert_eq!(civil_from_days(11_017), (2000, 3, 1));
        assert_eq!(civil_from_days(19_782), (2024, 2, 29));
        assert_eq!(civil_from_days(20_512), (2026, 2, 28));
    }

    #[test]
    fn timings_header_detection_and_formatting() {
        let hdr_on = vec![Header::from_bytes(&b"x-muse-timings"[..], &b"1"[..]).unwrap()];
        let hdr_off = vec![Header::from_bytes(&b"X-Muse-Timings"[..], &b"0"[..]).unwrap()];
        assert!(request_wants_timings(&hdr_on));
        assert!(!request_wants_timings(&hdr_off));
        assert!(!request_wants_timings(&[]));

        let formatted = format_timings_header(RequestTimings {
            ttft_ms: 12.345,
            prefill_tok_s: 4567.891,
            decode_tok_s: 345.678,
        });
        let v: serde_json::Value = serde_json::from_str(&formatted).unwrap();
        assert_eq!(v["ttft_ms"], serde_json::json!(12.35));
        assert_eq!(v["prefill_tok_s"], serde_json::json!(4567.89));
        assert_eq!(v["decode_tok_s"], serde_json::json!(345.68));
    }

    #[test]
    fn split_channels_routes_reasoning_commentary_and_parallel_tools() {
        let tools = sample_tools();
        let raw = " to=self<|message|>Need Tokyo and Paris weather.<|eom|>\
                   <|start|>assistant to=commentary<|message|>Checking weather...<|eom|>\
                   <|start|>assistant to=get_weather<|message|><atem:function_calls>\n\
                   <atem:invoke name=\"get_weather\">\n\
                   <atem:parameter name=\"location\">Tokyo</atem:parameter>\n\
                   </atem:invoke>\n\
                   </atem:function_calls><|eom|>\
                   <|start|>assistant to=get_weather<|message|><atem:function_calls>\n\
                   <atem:invoke name=\"get_weather\">\n\
                   <atem:parameter name=\"location\">Paris</atem:parameter>\n\
                   </atem:invoke>\n\
                   </atem:function_calls><|eot|>";

        let (reasoning, content, calls) = split_thinking_channels(raw, &tools);
        assert_eq!(reasoning, "Need Tokyo and Paris weather.");
        assert_eq!(content, "Checking weather...");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].id, "call_0");
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(calls[0].arguments, "{\"location\":\"Tokyo\"}");
        assert_eq!(calls[1].id, "call_1");
        assert_eq!(calls[1].arguments, "{\"location\":\"Paris\"}");
    }

    #[test]
    fn read_bounded_body_enforces_size_limit_and_utf8() {
        let ok = read_bounded_body(io::Cursor::new(b"{\"hello\":\"world\"}"), Some(17), 64)
            .expect("valid body within limit");
        assert_eq!(ok, "{\"hello\":\"world\"}");

        let exact = read_bounded_body(io::Cursor::new(b"abcd"), None, 4)
            .expect("exact max_bytes should succeed");
        assert_eq!(exact, "abcd");

        // Declared Content-Length over limit rejects immediately.
        let err_cl = read_bounded_body(io::Cursor::new(b"short"), Some(1024), 16);
        assert!(matches!(
            err_cl,
            Err(BodyReadError::TooLarge { max_bytes: 16 })
        ));

        // Chunked / missing Content-Length over limit rejects without reading unbounded bytes.
        let oversized = vec![b'a'; 64];
        let err_stream = read_bounded_body(io::Cursor::new(oversized), None, 32);
        assert!(matches!(
            err_stream,
            Err(BodyReadError::TooLarge { max_bytes: 32 })
        ));

        // Invalid UTF-8 bytes are rejected cleanly.
        let bad_utf8 = vec![0xff, 0xfe, 0xfd];
        let err_utf8 = read_bounded_body(io::Cursor::new(bad_utf8), Some(3), 64);
        assert!(matches!(err_utf8, Err(BodyReadError::InvalidUtf8(_))));
    }

    #[test]
    fn validate_prompt_and_max_tokens_prevents_kv_overflow() {
        let limits = RequestLimits::new(2048, 8, 2040, 0);

        // Zero prompt tokens rejected.
        assert!(validate_prompt_and_max_tokens(0, Some(16), 512, limits).is_err());

        // Zero max_tokens rejected.
        assert!(validate_prompt_and_max_tokens(10, Some(0), 512, limits).is_err());

        // Prompt at or above cache_cap rejected.
        assert!(validate_prompt_and_max_tokens(2048, Some(16), 512, limits).is_err());
        assert!(validate_prompt_and_max_tokens(4096, Some(16), 512, limits).is_err());

        // Prompt + k_blk > cache_cap rejected.
        assert!(validate_prompt_and_max_tokens(2041, Some(16), 512, limits).is_err());

        // Prompt at exact kv_limit succeeds and clamps max_tokens to remaining budget.
        let clamped_edge = validate_prompt_and_max_tokens(2040, Some(100), 512, limits)
            .expect("exact kv_limit should be accepted");
        assert_eq!(clamped_edge, 8);
        assert!(2040 + clamped_edge <= limits.cache_cap);

        // Requested max_tokens larger than remaining budget is clamped.
        let clamped = validate_prompt_and_max_tokens(2000, Some(1000), 512, limits)
            .expect("oversized max_tokens should clamp");
        assert_eq!(clamped, 48);

        // Default max_tokens is also clamped when remaining budget is smaller.
        let clamped_default = validate_prompt_and_max_tokens(2020, None, 512, limits)
            .expect("default max_tokens should clamp");
        assert_eq!(clamped_default, 28);

        // Default max_tokens = 0 uses full remaining KV cache budget (cache_cap - prompt_tokens).
        let full_budget = validate_prompt_and_max_tokens(500, None, 0, limits)
            .expect("default_max_tokens=0 should use remaining budget");
        assert_eq!(full_budget, 1548);

        // Smaller explicit max_prompt_len cap is respected.
        let tight = RequestLimits::new(2048, 8, 128, 0);
        assert!(validate_prompt_and_max_tokens(129, Some(16), 512, tight).is_err());
        assert_eq!(
            validate_prompt_and_max_tokens(128, Some(64), 512, tight).unwrap(),
            64
        );
    }

    #[test]
    fn validates_messages_malformed_json_and_non_finite_floats() {
        assert!(validate_chat_messages(&[]).is_err());
        assert!(validate_chat_messages(&[ChatMessage {
            role: "   ".to_string(),
            content: serde_json::json!("hi"),
            ..Default::default()
        }])
        .is_err());

        // Malformed JSON and bare NaN/Infinity fail deserialization cleanly.
        assert!(serde_json::from_str::<ChatCompletionRequest>("{not valid json").is_err());
        assert!(serde_json::from_str::<ChatCompletionRequest>(
            r#"{"messages":[{"role":"user","content":"hi"}],"temperature":NaN}"#
        )
        .is_err());
        assert!(serde_json::from_str::<ChatCompletionRequest>(
            r#"{"messages":[{"role":"user","content":"hi"}],"temperature":Infinity}"#
        )
        .is_err());

        // Float that overflows f32 to +inf is rejected by SamplingParams::validate().
        let parsed: ChatCompletionRequest = serde_json::from_str(
            r#"{"messages":[{"role":"user","content":"hi"}],"temperature":1e50}"#,
        )
        .expect("serde parses 1e50 as f32::INFINITY");
        let params = parsed.sampling.into_params();
        assert!(params.temperature.is_infinite());
        assert!(params.validate().is_err());
    }

    #[test]
    fn raii_guards_release_metrics_and_cancel_on_normal_disconnect_and_panic() {
        let metrics = Arc::new(ServerMetrics::new(4));

        // 1. Normal completion does not cancel.
        let cancel_ok = CancelToken::new();
        {
            let mut req_g = RequestCancelGuard::acquire(cancel_ok.clone(), Arc::clone(&metrics));
            let q_g = QueuedRequestGuard::acquire(Arc::clone(&metrics));
            assert_eq!(metrics.active_http_requests.load(Ordering::Relaxed), 1);
            assert_eq!(metrics.queued_requests.load(Ordering::Relaxed), 1);
            drop(q_g);
            assert_eq!(metrics.queued_requests.load(Ordering::Relaxed), 0);

            let mut slot_g = ActiveSlotGuard::acquire(cancel_ok.clone(), Arc::clone(&metrics));
            assert_eq!(metrics.active_slots.load(Ordering::Relaxed), 1);
            slot_g.mark_finished();
            drop(slot_g);
            assert_eq!(metrics.active_slots.load(Ordering::Relaxed), 0);

            req_g.mark_completed();
        }
        assert!(!cancel_ok.is_cancelled());
        assert_eq!(metrics.active_http_requests.load(Ordering::Relaxed), 0);
        assert_eq!(metrics.requests_cancelled.load(Ordering::Relaxed), 0);

        // 2. Client disconnect (drop without mark_completed) cancels and decrements.
        let cancel_dc = CancelToken::new();
        {
            let _req_g = RequestCancelGuard::acquire(cancel_dc.clone(), Arc::clone(&metrics));
            assert_eq!(metrics.active_http_requests.load(Ordering::Relaxed), 1);
        }
        assert!(cancel_dc.is_cancelled());
        assert_eq!(metrics.active_http_requests.load(Ordering::Relaxed), 0);
        assert_eq!(metrics.requests_cancelled.load(Ordering::Relaxed), 1);

        // 3. Panic unwind cleans up all guards and sets cancellation.
        let cancel_panic = CancelToken::new();
        let panic_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _req_g = RequestCancelGuard::acquire(cancel_panic.clone(), Arc::clone(&metrics));
            let _q_g = QueuedRequestGuard::acquire(Arc::clone(&metrics));
            let _slot_g = ActiveSlotGuard::acquire(cancel_panic.clone(), Arc::clone(&metrics));
            let _helper_g = CancelOnDrop::new(cancel_panic.clone());
            assert_eq!(metrics.active_http_requests.load(Ordering::Relaxed), 1);
            assert_eq!(metrics.queued_requests.load(Ordering::Relaxed), 1);
            assert_eq!(metrics.active_slots.load(Ordering::Relaxed), 1);
            panic!("simulated handler panic");
        }));
        assert!(panic_res.is_err());
        assert!(cancel_panic.is_cancelled());
        assert_eq!(metrics.active_http_requests.load(Ordering::Relaxed), 0);
        assert_eq!(metrics.queued_requests.load(Ordering::Relaxed), 0);
        assert_eq!(metrics.active_slots.load(Ordering::Relaxed), 0);
        assert_eq!(metrics.requests_cancelled.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn channel_reader_cancels_on_mid_stream_drop_and_completes_on_clean_eof() {
        let metrics = Arc::new(ServerMetrics::new(4));

        // Mid-stream client disconnect: ChannelReader dropped before stream_finished=true.
        let cancel_mid = CancelToken::new();
        let finished_mid = Arc::new(AtomicBool::new(false));
        let (tx, rx) = mpsc::channel::<Vec<u8>>();
        tx.send(b"data: chunk1\n\n".to_vec()).unwrap();
        {
            let guard = RequestCancelGuard::acquire(cancel_mid.clone(), Arc::clone(&metrics));
            let mut reader = ChannelReader::new(rx, Arc::clone(&finished_mid), guard);
            let mut buf = [0u8; 64];
            let n = reader.read(&mut buf).unwrap();
            assert_eq!(&buf[..n], b"data: chunk1\n\n");
            // Drop reader early without EOF / stream_finished.
        }
        assert!(cancel_mid.is_cancelled());
        assert_eq!(metrics.active_http_requests.load(Ordering::Relaxed), 0);
        assert_eq!(metrics.requests_cancelled.load(Ordering::Relaxed), 1);

        // Clean SSE completion: stream_finished=true and sender closes.
        let cancel_ok = CancelToken::new();
        let finished_ok = Arc::new(AtomicBool::new(false));
        let (tx2, rx2) = mpsc::channel::<Vec<u8>>();
        tx2.send(b"data: [DONE]\n\n".to_vec()).unwrap();
        finished_ok.store(true, Ordering::Release);
        drop(tx2);
        {
            let guard = RequestCancelGuard::acquire(cancel_ok.clone(), Arc::clone(&metrics));
            let mut reader = ChannelReader::new(rx2, Arc::clone(&finished_ok), guard);
            let mut all = Vec::new();
            reader.read_to_end(&mut all).unwrap();
            assert_eq!(all, b"data: [DONE]\n\n");
        }
        assert!(!cancel_ok.is_cancelled());
        assert_eq!(metrics.active_http_requests.load(Ordering::Relaxed), 0);
        assert_eq!(metrics.requests_cancelled.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn fill_free_slots_skips_cancelled_and_early_stopped_requests() {
        #[derive(Debug, PartialEq, Eq)]
        enum MockReq {
            Cancelled,
            EarlyStop(u32),
            Live(u32),
        }

        let (tx, rx) = mpsc::channel();
        tx.send(MockReq::Cancelled).unwrap();
        tx.send(MockReq::EarlyStop(1)).unwrap();
        tx.send(MockReq::Live(10)).unwrap();
        tx.send(MockReq::Cancelled).unwrap();
        tx.send(MockReq::Live(20)).unwrap();

        let mut slots: Vec<Option<u32>> = vec![None, None];
        let mut early_stopped = Vec::new();
        let mut state = (&mut slots, &mut early_stopped);

        let connected = fill_free_slots(
            2,
            &rx,
            &mut state,
            |(sl, _), b| sl[b].is_none(),
            |(sl, stopped), b, req| match req {
                MockReq::Cancelled => {}
                MockReq::EarlyStop(id) => stopped.push((b, id)),
                MockReq::Live(id) => sl[b] = Some(id),
            },
        );
        assert!(connected);
        assert_eq!(slots, vec![Some(10), Some(20)]);
        assert_eq!(early_stopped, vec![(0, 1)]);

        // Disconnected channel with a free slot returns false.
        drop(tx);
        slots[0] = None;
        let mut state2 = (&mut slots, &mut early_stopped);
        let connected_after_drop = fill_free_slots(
            2,
            &rx,
            &mut state2,
            |(sl, _), b| sl[b].is_none(),
            |_, _, _| {},
        );
        assert!(!connected_after_drop);
    }

    fn make_test_slot(
        stops: Vec<String>,
        parse_channels: bool,
    ) -> (ActiveSlot, mpsc::Receiver<TokenEvent>) {
        let metrics = Arc::new(ServerMetrics::new(1));
        let cancel = CancelToken::new();
        let (tx, rx) = mpsc::channel();
        let slot = ActiveSlot {
            prompt_tokens: 1,
            emitted_u32: Vec::new(),
            prev_text: String::new(),
            prev_reasoning: String::new(),
            latest_content: String::new(),
            latest_reasoning: String::new(),
            stop_hit: false,
            emitted_tool_calls: 0,
            stops,
            parse_channels,
            tools: Vec::new(),
            ttft_ms: 0.0,
            prefill_tok_s: 0.0,
            first_token_at: Instant::now(),
            cancel: cancel.clone(),
            tx,
            guard: ActiveSlotGuard::acquire(cancel, metrics),
        };
        (slot, rx)
    }

    #[test]
    fn multitoken_stop_string_holds_partial_prefix_and_never_leaks() {
        let (mut slot, rx) = make_test_slot(vec!["END_HERE".to_string()], false);
        assert!(slot.process_decoded_text("Hello END"));
        assert!(!slot.process_decoded_text("Hello END_HERE"));
        slot.flush_pending();

        let emitted: String = rx
            .try_iter()
            .filter_map(|ev| match ev {
                TokenEvent::Delta(s) => Some(s),
                _ => None,
            })
            .collect();
        assert_eq!(emitted, "Hello ");

        // Partial stop prefix at EOS is flushed cleanly when stop never completes.
        let (mut slot_eos, rx_eos) = make_test_slot(vec!["END_HERE".to_string()], false);
        assert!(slot_eos.process_decoded_text("Hello END"));
        let before_flush: String = rx_eos
            .try_iter()
            .filter_map(|ev| match ev {
                TokenEvent::Delta(s) => Some(s),
                _ => None,
            })
            .collect();
        assert_eq!(before_flush, "Hello ");
        slot_eos.flush_pending();
        let after_flush: String = rx_eos
            .try_iter()
            .filter_map(|ev| match ev {
                TokenEvent::Delta(s) => Some(s),
                _ => None,
            })
            .collect();
        assert_eq!(after_flush, "END");
    }

    #[test]
    fn earliest_stop_match_wins_regardless_of_list_order() {
        let (mut slot, rx) = make_test_slot(vec!["SECOND".to_string(), "FIRST".to_string()], false);
        assert!(!slot.process_decoded_text("hello FIRST middle SECOND"));
        slot.flush_pending();

        let emitted: String = rx
            .try_iter()
            .filter_map(|ev| match ev {
                TokenEvent::Delta(s) => Some(s),
                _ => None,
            })
            .collect();
        assert_eq!(emitted, "hello ");
    }

    #[test]
    fn trailing_partial_angle_bracket_is_flushed_on_eos() {
        let (mut slot, rx) = make_test_slot(Vec::new(), true);
        assert!(slot.process_decoded_text(" to=user<|message|>x <"));

        let before_flush: String = rx
            .try_iter()
            .filter_map(|ev| match ev {
                TokenEvent::Delta(s) => Some(s),
                _ => None,
            })
            .collect();
        assert_eq!(before_flush, "x ");

        slot.flush_pending();
        let after_flush: String = rx
            .try_iter()
            .filter_map(|ev| match ev {
                TokenEvent::Delta(s) => Some(s),
                _ => None,
            })
            .collect();
        assert_eq!(after_flush, "<");
    }

    #[test]
    fn split_channels_uses_earliest_end_marker_and_reasoning_only_turn_uses_eot() {
        let (_, content, _) =
            split_thinking_channels(" to=user<|message|>first<|eot|>trailing<|eom|>", &[]);
        assert_eq!(content, "first");

        let msgs = vec![
            ChatMessage {
                role: "user".to_string(),
                content: serde_json::json!("Think only"),
                ..Default::default()
            },
            ChatMessage {
                role: "assistant".to_string(),
                content: serde_json::Value::Null,
                reasoning_content: Some("Internal thought only".to_string()),
                ..Default::default()
            },
            ChatMessage {
                role: "user".to_string(),
                content: serde_json::json!("Next"),
                ..Default::default()
            },
        ];
        let prompt = format_chat_prompt_with_date(&msgs, Some(8), &[], None, "2026-04-15").unwrap();
        assert!(prompt.contains(
            "<|start|>assistant to=self<|message|>Internal thought only<|eot|><|start|>user<|message|>Next<|eot|>"
        ));
    }

    #[test]
    fn request_limits_zero_max_prompt_len_uses_full_kv_budget() {
        let limits = RequestLimits::new(2048, 8, 0, 0);
        assert_eq!(limits.effective_max_prompt_tokens(), 2040);
    }

    #[test]
    fn sampling_request_parses_and_validates_for_chat_and_completions() {
        let chat: ChatCompletionRequest = serde_json::from_str(
            r#"{
                "messages": [{"role": "user", "content": "hi"}],
                "temperature": 0.7,
                "top_p": 0.9,
                "top_k": 40,
                "min_p": 0.05,
                "repetition_penalty": 1.15,
                "presence_penalty": 0.2,
                "frequency_penalty": 0.3,
                "seed": 123456
            }"#,
        )
        .unwrap();
        let params = chat.sampling.into_params();
        assert!(validate_serve_sampling(&params).is_ok());
        assert!(!params.is_greedy());
        assert_eq!(params.temperature, 0.7);
        assert_eq!(params.top_p, 0.9);
        assert_eq!(params.top_k, 40);
        assert_eq!(params.min_p, 0.05);
        assert_eq!(params.repetition_penalty, 1.15);
        assert_eq!(params.presence_penalty, 0.2);
        assert_eq!(params.frequency_penalty, 0.3);
        assert_eq!(params.seed, Some(123456));

        let cmpl: CompletionRequest = serde_json::from_str(
            r#"{
                "prompt": "hello",
                "temperature": 0.8,
                "top_p": 0.95,
                "top_k": 20,
                "seed": 77
            }"#,
        )
        .unwrap();
        let cmpl_params = cmpl.sampling.into_params();
        assert!(validate_serve_sampling(&cmpl_params).is_ok());
        assert!(!cmpl_params.is_greedy());
        assert_eq!(cmpl_params.seed, Some(77));

        // Invalid values rejected with HTTP 400.
        for body in [
            r#"{"prompt":"hi","temperature":-0.1}"#,
            r#"{"prompt":"hi","temperature":2.5}"#,
            r#"{"prompt":"hi","top_p":0.0}"#,
            r#"{"prompt":"hi","top_p":1.5}"#,
            r#"{"prompt":"hi","min_p":-0.1}"#,
            r#"{"prompt":"hi","repetition_penalty":0.0}"#,
            r#"{"prompt":"hi","presence_penalty":3.0}"#,
            r#"{"prompt":"hi","frequency_penalty":-3.0}"#,
        ] {
            let parsed: CompletionRequest = serde_json::from_str(body).unwrap();
            let err = validate_serve_sampling(&parsed.sampling.into_params()).unwrap_err();
            assert_eq!(err.0, 400, "expected 400 for body {body}, got {:?}", err);
        }

        // Non-finite NaN directly on SamplingParams is rejected with 400.
        let nan_params = SamplingParams {
            temperature: f32::NAN,
            ..SamplingParams::default()
        };
        assert_eq!(validate_serve_sampling(&nan_params).unwrap_err().0, 400);

        // Logprobs response fields remain 501 until response formatting is wired.
        let lp_req: CompletionRequest =
            serde_json::from_str(r#"{"prompt":"hi","logprobs":true}"#).unwrap();
        assert_eq!(
            validate_serve_sampling(&lp_req.sampling.into_params())
                .unwrap_err()
                .0,
            501
        );
    }
}
