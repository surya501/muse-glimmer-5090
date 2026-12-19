use crate::config::load_token_config;
use crate::engine::{Engine, EngineConfig, Init};
use crate::sampling::SamplingRequest;
use crate::tools::{
    format_assistant_tool_calls_turn, format_tool_output_turn, parse_function_calls,
    render_recipient_block, render_tool_system_block, resolve_tools, AssistantToolCall,
    ParsedToolCall, ToolDefinition,
};
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::io::{self, Read};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc};
use std::thread;
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use tiny_http::{Header, Method, Request, Response, Server, StatusCode};
use tokenizers::Tokenizer;

const MODEL_ID: &str = "muse-glimmer-1.5-30b-nvfp4";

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
}

#[derive(Deserialize)]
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
    },
    Error(String),
}

struct PendingRequest {
    prompt_ids: Vec<i32>,
    max_tokens: usize,
    stops: Vec<String>,
    parse_channels: bool,
    tools: Vec<ToolDefinition>,
    arrived_at: Instant,
    tx: mpsc::Sender<TokenEvent>,
}

struct ActiveSlot {
    prompt_tokens: usize,
    emitted_u32: Vec<u32>,
    prev_text: String,
    prev_reasoning: String,
    emitted_tool_calls: usize,
    stops: Vec<String>,
    parse_channels: bool,
    tools: Vec<ToolDefinition>,
    tx: mpsc::Sender<TokenEvent>,
}

struct ServerMetrics {
    started_at: Instant,
    slot_capacity: usize,
    active_slots: AtomicUsize,
    queued_requests: AtomicUsize,
    requests_ok: AtomicU64,
    requests_err: AtomicU64,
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
            queued_requests: AtomicUsize::new(0),
            requests_ok: AtomicU64::new(0),
            requests_err: AtomicU64::new(0),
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
        let queued = self.queued_requests.load(Ordering::Relaxed);
        let req_ok = self.requests_ok.load(Ordering::Relaxed);
        let req_err = self.requests_err.load(Ordering::Relaxed);
        let prompt_toks = self.prompt_tokens_total.load(Ordering::Relaxed);
        let gen_toks = self.generated_tokens_total.load(Ordering::Relaxed);
        let ttft_s = self.ttft_us_sum.load(Ordering::Relaxed) as f64 * 1e-6;
        let ttft_n = self.ttft_count.load(Ordering::Relaxed);
        let rounds = self.decode_rounds_total.load(Ordering::Relaxed);
        let round_s = self.decode_round_us_sum.load(Ordering::Relaxed) as f64 * 1e-6;
        let stream_rounds = self.decode_active_stream_rounds.load(Ordering::Relaxed);
        let acc = self.dspark_accepted_total.load(Ordering::Relaxed);
        let ver = self.dspark_verified_total.load(Ordering::Relaxed);
        let eff = if ver > 0 { acc as f64 / ver as f64 } else { 0.0 };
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
             # HELP muse_requests_queued Requests waiting in the admission queue.\n\
             # TYPE muse_requests_queued gauge\n\
             muse_requests_queued {queued}\n\
             # HELP muse_requests_total Total HTTP inference requests by status.\n\
             # TYPE muse_requests_total counter\n\
             muse_requests_total{{status=\"ok\"}} {req_ok}\n\
             muse_requests_total{{status=\"error\"}} {req_err}\n\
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

/// Parse Muse-Glimmer channel-tagged output (`to=self<|message|>...<|eom|><|start|>assistant to=user<|message|>...`
/// or `to=<tool_name><|message|><atem:function_calls>...`) into
/// `(reasoning_so_far, content_so_far, completed_tool_calls)`.
fn split_thinking_channels(raw: &str, tools: &[ToolDefinition]) -> (String, String, Vec<ParsedToolCall>) {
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
            let end_idx = body_start
                .find("<|eom|>")
                .or_else(|| body_start.find("<|eot|>"))
                .or_else(|| body_start.find("<|end_of_text|>"));
            let (segment, next) = match end_idx {
                Some(idx) => (&body_start[..idx], &body_start[idx..]),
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

impl ActiveSlot {
    fn final_finish_reason(&self, base_reason: &'static str) -> &'static str {
        if self.emitted_tool_calls > 0 && base_reason == "stop" {
            "tool_calls"
        } else {
            base_reason
        }
    }

    fn push_token(&mut self, tok: i32, eos_ids: &[i32], tokenizer: &Tokenizer) -> bool {
        if eos_ids.contains(&tok) {
            return true;
        }
        self.emitted_u32.push(tok as u32);
        if self.parse_channels {
            if let Ok(raw) = tokenizer.decode(&self.emitted_u32, false) {
                if raw.ends_with('\u{FFFD}') {
                    return true;
                }
                let (reasoning, content, tool_calls) = split_thinking_channels(&raw, &self.tools);
                if reasoning.len() > self.prev_reasoning.len()
                    && reasoning.starts_with(&self.prev_reasoning)
                {
                    let delta = reasoning[self.prev_reasoning.len()..].to_string();
                    self.prev_reasoning = reasoning;
                    if self.tx.send(TokenEvent::ReasoningDelta(delta)).is_err() {
                        return false;
                    }
                }
                if tool_calls.len() > self.emitted_tool_calls {
                    for (idx, call) in tool_calls
                        .into_iter()
                        .enumerate()
                        .skip(self.emitted_tool_calls)
                    {
                        if self.tx.send(TokenEvent::ToolCall { index: idx, call }).is_err() {
                            return false;
                        }
                        self.emitted_tool_calls = idx + 1;
                    }
                }
                for stop in &self.stops {
                    if let Some(pos) = content.find(stop.as_str()) {
                        let clean = &content[..pos];
                        if clean.len() > self.prev_text.len()
                            && clean.starts_with(&self.prev_text)
                        {
                            let delta = clean[self.prev_text.len()..].to_string();
                            self.prev_text = clean.to_string();
                            let _ = self.tx.send(TokenEvent::Delta(delta));
                        }
                        return false;
                    }
                }
                if content.len() > self.prev_text.len() && content.starts_with(&self.prev_text) {
                    let delta = content[self.prev_text.len()..].to_string();
                    self.prev_text = content;
                    if self.tx.send(TokenEvent::Delta(delta)).is_err() {
                        return false;
                    }
                }
            }
            return true;
        }

        if let Ok(full) = tokenizer.decode(&self.emitted_u32, true) {
            if full.ends_with('\u{FFFD}') {
                return true;
            }
            // Check stop strings
            for stop in &self.stops {
                if let Some(pos) = full.find(stop.as_str()) {
                    let clean = &full[..pos];
                    if clean.len() > self.prev_text.len() && clean.starts_with(&self.prev_text) {
                        let delta = clean[self.prev_text.len()..].to_string();
                        self.prev_text = clean.to_string();
                        let _ = self.tx.send(TokenEvent::Delta(delta));
                    }
                    return false;
                }
            }
            if full.len() > self.prev_text.len() && full.starts_with(&self.prev_text) {
                let delta = full[self.prev_text.len()..].to_string();
                self.prev_text = full;
                if self.tx.send(TokenEvent::Delta(delta)).is_err() {
                    return false; // Client disconnected
                }
            }
        }
        true
    }
}

/// Streaming `Read` adapter over an `mpsc::Receiver<Vec<u8>>` for chunked SSE responses.
struct ChannelReader {
    rx: mpsc::Receiver<Vec<u8>>,
    buf: Vec<u8>,
    pos: usize,
}

impl ChannelReader {
    fn new(rx: mpsc::Receiver<Vec<u8>>) -> Self {
        Self {
            rx,
            buf: Vec::new(),
            pos: 0,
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
                Err(_) => return Ok(0),
            }
        }
        let n = (self.buf.len() - self.pos).min(out.len());
        out[..n].copy_from_slice(&self.buf[self.pos..self.pos + n]);
        self.pos += n;
        Ok(n)
    }
}

fn unix_ts() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn cors_headers(content_type: &str) -> Vec<Header> {
    vec![
        Header::from_bytes(&b"Content-Type"[..], content_type.as_bytes()).unwrap(),
        Header::from_bytes(&b"Access-Control-Allow-Origin"[..], &b"*"[..]).unwrap(),
        Header::from_bytes(&b"Access-Control-Allow-Headers"[..], &b"*"[..]).unwrap(),
        Header::from_bytes(&b"Access-Control-Allow-Methods"[..], &b"GET, POST, OPTIONS"[..])
            .unwrap(),
    ]
}

fn send_json(req: Request, status: u16, body: &impl Serialize) {
    let payload = serde_json::to_string(body).unwrap_or_else(|_| "{}".to_string());
    let resp = Response::from_string(payload)
        .with_status_code(StatusCode(status))
        .with_header(Header::from_bytes(&b"Content-Type"[..], &b"application/json"[..]).unwrap())
        .with_header(Header::from_bytes(&b"Access-Control-Allow-Origin"[..], &b"*"[..]).unwrap())
        .with_header(Header::from_bytes(&b"Access-Control-Allow-Headers"[..], &b"*"[..]).unwrap())
        .with_header(
            Header::from_bytes(&b"Access-Control-Allow-Methods"[..], &b"GET, POST, OPTIONS"[..])
                .unwrap(),
        );
    let _ = req.respond(resp);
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

fn esc_special(s: &str) -> String {
    s.replace("<|", "< |")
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

fn append_chat_messages(prompt: &mut String, messages: &[ChatMessage]) {
    let mut call_id_to_name: HashMap<String, String> = HashMap::new();

    for msg in messages {
        let raw_content = extract_text_content(&msg.content);
        let body = esc_special(&raw_content);
        match msg.role.as_str() {
            "system" | "developer" => {
                prompt.push_str("<|start|>system<|message|>");
                prompt.push_str(&body);
                prompt.push_str("<|eot|>");
            }
            "user" => {
                prompt.push_str("<|start|>user<|message|>");
                prompt.push_str(&body);
                prompt.push_str("<|eot|>");
            }
            "assistant" => {
                if let Some(calls) = msg.tool_calls.as_deref().filter(|c| !c.is_empty()) {
                    prompt.push_str(&format_assistant_tool_calls_turn(
                        &raw_content,
                        calls,
                        &mut call_id_to_name,
                    ));
                } else {
                    prompt.push_str("<|start|>assistant to=user<|message|>");
                    prompt.push_str(&body);
                    prompt.push_str("<|eot|>");
                }
            }
            "tool" => {
                prompt.push_str(&format_tool_output_turn(
                    msg.name.as_deref(),
                    msg.tool_call_id.as_deref(),
                    &raw_content,
                    &call_id_to_name,
                ));
            }
            other => {
                prompt.push_str("<|start|>");
                prompt.push_str(&esc_special(other));
                prompt.push_str("<|message|>");
                prompt.push_str(&body);
                prompt.push_str("<|eot|>");
            }
        }
    }
}

/// Format OpenAI `messages[]` using Muse-Glimmer's native turn markers.
/// When `reasoning_strength` is `Some(8|32|256|512)` or `tools` is non-empty, injects
/// Meta's system header, optional reasoning strength, tool schemas, and recipient rules,
/// and opens `<|start|>assistant` so the model routes to `to=self`, `to=<tool_name>`, or `to=user`.
fn format_chat_prompt(
    messages: &[ChatMessage],
    reasoning_strength: Option<u32>,
    tools: &[ToolDefinition],
) -> String {
    let mut prompt = String::from("<|begin_of_text|>");

    if reasoning_strength.is_some() || !tools.is_empty() {
        let mut sys_parts: Vec<String> = vec![
            "You are an open source large language model trained by Meta Superintelligence Labs"
                .to_string(),
            "Knowledge cutoff: 2026-02-28.".to_string(),
        ];
        let mut start_idx = 0usize;
        if let Some(first) = messages.first() {
            if first.role == "system" || first.role == "developer" {
                let body = esc_special(&extract_text_content(&first.content));
                if !body.is_empty() {
                    sys_parts.push(body);
                }
                start_idx = 1;
            }
        }
        if let Some(strength) = reasoning_strength {
            sys_parts.push(format!("Reasoning strength: {}.", strength));
        }
        if !tools.is_empty() {
            sys_parts.push(render_tool_system_block(tools));
        }
        sys_parts.push(render_recipient_block(tools));

        prompt.push_str("<|start|>system<|message|>");
        prompt.push_str(&sys_parts.join("\n\n"));
        prompt.push_str("<|eot|>");

        append_chat_messages(&mut prompt, &messages[start_idx..]);
        prompt.push_str("<|start|>assistant");
        return prompt;
    }

    append_chat_messages(&mut prompt, messages);
    prompt.push_str("<|start|>assistant to=user<|message|>");
    prompt
}

pub fn run_server(opts: ServeOptions) -> Result<()> {
    let tok_cfg = load_token_config(&opts.target)?;
    let tokenizer = Arc::new(
        Tokenizer::from_file(opts.target.join("tokenizer.json"))
            .map_err(|e| anyhow::anyhow!("Failed to load tokenizer.json: {}", e))?,
    );

    let cfg = EngineConfig {
        target_dir: opts.target.clone(),
        draft_dir: opts.draft.clone(),
        batch_size: opts.batch_size,
        k_blk: opts.k_blk,
        dspark_budget: opts.dspark_budget,
        cache_cap: opts.cache_cap,
        max_prompt_len: opts.max_prompt_len.min(opts.cache_cap.saturating_sub(opts.k_blk)),
    };

    let (req_tx, req_rx) = mpsc::channel::<PendingRequest>();
    let (ready_tx, ready_rx) = mpsc::channel::<Result<(f64, f64, f64)>>();
    let metrics = Arc::new(ServerMetrics::new(opts.batch_size));

    let worker_tok = Arc::clone(&tokenizer);
    let worker_metrics = Arc::clone(&metrics);
    let eos_ids = tok_cfg.eos_token_ids.clone();

    // Dedicated GPU worker thread (CUDA context + captured graphs stay thread-local).
    thread::spawn(move || {
        let init_res = (|| -> Result<(crate::engine::Engine<crate::engine::Ready>, (f64, f64, f64))> {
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
                     metrics: &ServerMetrics| {
            metrics.queued_requests.fetch_sub(1, Ordering::Relaxed);
            let prompt_tokens = req.prompt_ids.len();
            match engine.prefill_slot_for_serve(b, &req.prompt_ids, eos_ids, req.max_tokens) {
                Ok((tok0_opt, finish_opt)) => {
                    metrics
                        .prompt_tokens_total
                        .fetch_add(prompt_tokens as u64, Ordering::Relaxed);
                    let ttft_us = req.arrived_at.elapsed().as_micros() as u64;
                    metrics.ttft_us_sum.fetch_add(ttft_us, Ordering::Relaxed);
                    metrics.ttft_count.fetch_add(1, Ordering::Relaxed);

                    let mut active = ActiveSlot {
                        prompt_tokens,
                        emitted_u32: Vec::with_capacity(req.max_tokens.min(1024)),
                        prev_text: String::new(),
                        prev_reasoning: String::new(),
                        emitted_tool_calls: 0,
                        stops: req.stops,
                        parse_channels: req.parse_channels,
                        tools: req.tools,
                        tx: req.tx,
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
                        metrics.requests_ok.fetch_add(1, Ordering::Relaxed);
                        let _ = active.tx.send(TokenEvent::Finished {
                            finish_reason: active.final_finish_reason(reason),
                            prompt_tokens,
                            completion_tokens: active.emitted_u32.len(),
                        });
                    } else if stopped_early {
                        metrics.requests_ok.fetch_add(1, Ordering::Relaxed);
                        let _ = active.tx.send(TokenEvent::Finished {
                            finish_reason: active.final_finish_reason("stop"),
                            prompt_tokens,
                            completion_tokens: active.emitted_u32.len(),
                        });
                    } else {
                        slot_max_new[b] = req.max_tokens;
                        slots[b] = Some(active);
                        metrics.active_slots.fetch_add(1, Ordering::Relaxed);
                    }
                }
                Err(e) => {
                    metrics.requests_err.fetch_add(1, Ordering::Relaxed);
                    let _ = req.tx.send(TokenEvent::Error(e.to_string()));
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
            for b in 0..b_count {
                if engine.is_slot_free(b) && slots[b].is_none() {
                    match req_rx.try_recv() {
                        Ok(req) => {
                            admit(
                                &mut engine,
                                &mut slots,
                                &mut slot_max_new,
                                b,
                                req,
                                &eos_ids,
                                &worker_tok,
                                &worker_metrics,
                            );
                        }
                        Err(mpsc::TryRecvError::Empty) => break,
                        Err(mpsc::TryRecvError::Disconnected) => return,
                    }
                }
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
                        if let Some(slot) = slots[b].take() {
                            worker_metrics.active_slots.fetch_sub(1, Ordering::Relaxed);
                            worker_metrics.requests_ok.fetch_add(1, Ordering::Relaxed);
                            let final_reason = slot.final_finish_reason(reason);
                            let _ = slot.tx.send(TokenEvent::Finished {
                                finish_reason: final_reason,
                                prompt_tokens: slot.prompt_tokens,
                                completion_tokens: slot.emitted_u32.len(),
                            });
                        }
                    }
                }
                Err(e) => {
                    eprintln!("[serve] GPU decode round error: {:#}", e);
                    for slot_opt in slots.iter_mut() {
                        if let Some(slot) = slot_opt.take() {
                            worker_metrics.active_slots.fetch_sub(1, Ordering::Relaxed);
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
    let addr = format!("{}:{}", opts.host, opts.port);
    let server = Server::http(&addr)
        .map_err(|e| anyhow::anyhow!("Failed to bind HTTP server on {}: {}", addr, e))?;

    let mode = if opts.dspark_budget > 0 {
        format!("DSpark (B={}, K={}, T={})", opts.batch_size, opts.k_blk, opts.dspark_budget)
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
        thread::spawn(move || handle_http_request(request, tx, tok, ctr, met));
    }

    Ok(())
}

fn handle_http_request(
    mut req: Request,
    worker_tx: mpsc::Sender<PendingRequest>,
    tokenizer: Arc<Tokenizer>,
    counter: Arc<AtomicU64>,
    metrics: Arc<ServerMetrics>,
) {
    let url = req.url().split('?').next().unwrap_or(req.url()).to_string();
    let method = req.method().clone();

    if method == Method::Options {
        let resp = Response::empty(StatusCode(204))
            .with_header(Header::from_bytes(&b"Access-Control-Allow-Origin"[..], &b"*"[..]).unwrap())
            .with_header(Header::from_bytes(&b"Access-Control-Allow-Headers"[..], &b"*"[..]).unwrap())
            .with_header(
                Header::from_bytes(&b"Access-Control-Allow-Methods"[..], &b"GET, POST, OPTIONS"[..])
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
                    "id": MODEL_ID,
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

    let mut body = String::new();
    if let Err(e) = req.as_reader().read_to_string(&mut body) {
        metrics.requests_err.fetch_add(1, Ordering::Relaxed);
        send_error(req, 400, format!("Failed to read request body: {}", e));
        return;
    }

    let is_chat = url == "/v1/chat/completions";
    let (
        model_name,
        prompt_str,
        max_tokens,
        stream,
        include_usage,
        stops,
        parse_channels,
        tools,
        sampling_params,
    ) = if is_chat {
        match serde_json::from_str::<ChatCompletionRequest>(&body) {
            Ok(parsed) => {
                if parsed.messages.is_empty() {
                    metrics.requests_err.fetch_add(1, Ordering::Relaxed);
                    send_error(req, 400, "`messages` must be non-empty");
                    return;
                }
                let reasoning_strength = match parse_reasoning_effort(parsed.reasoning_effort.as_deref()) {
                    Ok(v) => v,
                    Err(msg) => {
                        metrics.requests_err.fetch_add(1, Ordering::Relaxed);
                        send_error(req, 400, msg);
                        return;
                    }
                };
                let resolved_tools = match resolve_tools(parsed.tools, parsed.tool_choice.as_ref()) {
                    Ok(v) => v,
                    Err(msg) => {
                        metrics.requests_err.fetch_add(1, Ordering::Relaxed);
                        send_error(req, 400, msg);
                        return;
                    }
                };
                let max_tok = parsed
                    .max_completion_tokens
                    .or(parsed.max_tokens)
                    .unwrap_or(512);
                let stops = parsed.stop.map(|s| s.into_vec()).unwrap_or_default();
                let inc_usage = parsed.stream_options.map(|o| o.include_usage).unwrap_or(false);
                let prompt = format_chat_prompt(&parsed.messages, reasoning_strength, &resolved_tools);
                let parse_ch = reasoning_strength.is_some() || !resolved_tools.is_empty();
                (
                    parsed.model.unwrap_or_else(|| MODEL_ID.to_string()),
                    prompt,
                    max_tok,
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
                let stops = parsed.stop.map(|s| s.into_vec()).unwrap_or_default();
                let inc_usage = parsed.stream_options.map(|o| o.include_usage).unwrap_or(false);
                (
                    parsed.model.unwrap_or_else(|| MODEL_ID.to_string()),
                    parsed.prompt,
                    parsed.max_tokens.unwrap_or(256),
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

    if let Err(msg) = sampling_params.validate() {
        metrics.requests_err.fetch_add(1, Ordering::Relaxed);
        send_error(req, 400, msg);
        return;
    }
    if !sampling_params.is_greedy() {
        metrics.requests_err.fetch_add(1, Ordering::Relaxed);
        send_error(
            req,
            501,
            "Non-greedy sampling (temperature > 0), repetition/presence/frequency penalties, and logprobs are pending the CUDA target logit-sampling kernel (TODO(cuda)). Omit sampling parameters or set temperature=0 to use greedy decoding.",
        );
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
    let prompt_ids: Vec<i32> = enc.get_ids().iter().map(|&id| id as i32).collect();
    if prompt_ids.is_empty() {
        metrics.requests_err.fetch_add(1, Ordering::Relaxed);
        send_error(req, 400, "Prompt tokenized to 0 tokens");
        return;
    }

    let (tok_tx, tok_rx) = mpsc::channel::<TokenEvent>();
    metrics.queued_requests.fetch_add(1, Ordering::Relaxed);
    if worker_tx
        .send(PendingRequest {
            prompt_ids,
            max_tokens,
            stops,
            parse_channels,
            tools,
            arrived_at: Instant::now(),
            tx: tok_tx,
        })
        .is_err()
    {
        metrics.queued_requests.fetch_sub(1, Ordering::Relaxed);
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

        thread::spawn(move || {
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

            while let Ok(ev) = tok_rx.recv() {
                match ev {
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
                            let _ = sse_tx.send(format!("data: {}\n\n", usage_chunk).into_bytes());
                        }
                        let _ = sse_tx.send(b"data: [DONE]\n\n".to_vec());
                        break;
                    }
                    TokenEvent::Error(msg) => {
                        let err = serde_json::json!({
                            "error": { "message": msg, "type": "invalid_request_error" }
                        });
                        let _ = sse_tx.send(format!("data: {}\n\n", err).into_bytes());
                        let _ = sse_tx.send(b"data: [DONE]\n\n".to_vec());
                        break;
                    }
                }
            }
        });

        let mut headers = cors_headers("text/event-stream");
        headers.push(Header::from_bytes(&b"Cache-Control"[..], &b"no-cache"[..]).unwrap());
        headers.push(Header::from_bytes(&b"X-Accel-Buffering"[..], &b"no"[..]).unwrap());
        let resp = Response::new(StatusCode(200), headers, ChannelReader::new(sse_rx), None, None);
        let _ = req.respond(resp);
    } else {
        let mut full_text = String::new();
        let mut full_reasoning = String::new();
        let mut tool_calls: Vec<ParsedToolCall> = Vec::new();
        let mut finish_reason = "stop";
        let mut prompt_tokens = 0usize;
        let mut completion_tokens = 0usize;

        while let Ok(ev) = tok_rx.recv() {
            match ev {
                TokenEvent::Delta(t) => full_text.push_str(&t),
                TokenEvent::ReasoningDelta(r) => full_reasoning.push_str(&r),
                TokenEvent::ToolCall { call, .. } => tool_calls.push(call),
                TokenEvent::Finished {
                    finish_reason: fr,
                    prompt_tokens: pt,
                    completion_tokens: ct,
                } => {
                    finish_reason = fr;
                    prompt_tokens = pt;
                    completion_tokens = ct;
                    break;
                }
                TokenEvent::Error(msg) => {
                    send_error(req, 400, msg);
                    return;
                }
            }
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
        send_json(req, 200, &resp_json);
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
        }]
    }

    #[test]
    fn format_chat_prompt_with_tools_ends_with_assistant_header() {
        let msgs = vec![ChatMessage {
            role: "user".to_string(),
            content: serde_json::json!("What is the weather in Tokyo?"),
            name: None,
            tool_call_id: None,
            tool_calls: None,
        }];
        let tools = sample_tools();
        let prompt = format_chat_prompt(&msgs, None, &tools);
        assert!(prompt.contains("Here are the functions available in JSONSchema format:"));
        assert!(prompt.contains("# Valid recipients: \"self\", \"commentary\", \"get_weather\", \"user\"."));
        assert!(prompt.ends_with("<|start|>assistant"));
        assert!(!prompt.ends_with("to=user<|message|>"));
    }

    #[test]
    fn format_chat_prompt_handles_tool_roundtrip_history() {
        let msgs = vec![
            ChatMessage {
                role: "user".to_string(),
                content: serde_json::json!("Weather in Tokyo?"),
                name: None,
                tool_call_id: None,
                tool_calls: None,
            },
            ChatMessage {
                role: "assistant".to_string(),
                content: serde_json::Value::Null,
                name: None,
                tool_call_id: None,
                tool_calls: Some(vec![AssistantToolCall {
                    id: "call_0".to_string(),
                    call_type: "function".to_string(),
                    function: AssistantFunctionCall {
                        name: "get_weather".to_string(),
                        arguments: "{\"location\":\"Tokyo\"}".to_string(),
                    },
                }]),
            },
            ChatMessage {
                role: "tool".to_string(),
                content: serde_json::json!("{\"temp_c\": 21}"),
                name: None,
                tool_call_id: Some("call_0".to_string()),
                tool_calls: None,
            },
        ];
        let prompt = format_chat_prompt(&msgs, None, &sample_tools());
        assert!(prompt.contains("<|start|>assistant to=get_weather<|message|><atem:function_calls>"));
        assert!(prompt.contains("<|start|>tool get_weather<|message|><tool_output name=\"get_weather\">\n{\"temp_c\": 21}\n</tool_output><|eot|>"));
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
}
