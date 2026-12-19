//! Native Muse-Glimmer OpenAI Tool / Function Calling support.
//!
//! Translates between OpenAI Chat Completions `tools`, `tool_calls`, and `role: "tool"`
//! messages and Muse-Glimmer's native `<atem:function_calls>` / `<atem:invoke>` /
//! `<atem:parameter>` / `<tool_output>` format.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::HashMap;

fn default_function_type() -> String {
    "function".to_string()
}

/// Deserialize `function.arguments` from either a JSON string (standard OpenAI)
/// or an inline JSON object/value.
fn deserialize_arguments<'de, D>(deserializer: D) -> Result<String, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let val = Value::deserialize(deserializer)?;
    match val {
        Value::String(s) => Ok(s),
        Value::Null => Ok("{}".to_string()),
        other => serde_json::to_string(&other).map_err(serde::de::Error::custom),
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ToolDefinition {
    #[serde(rename = "type", default = "default_function_type")]
    pub tool_type: String,
    pub function: FunctionDefinition,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct FunctionDefinition {
    pub name: String,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub parameters: Option<Value>,
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
pub struct AssistantToolCall {
    #[serde(default)]
    pub id: String,
    #[serde(rename = "type", default = "default_function_type")]
    pub call_type: String,
    pub function: AssistantFunctionCall,
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
pub struct AssistantFunctionCall {
    pub name: String,
    #[serde(default, deserialize_with = "deserialize_arguments")]
    pub arguments: String,
}

/// A parsed tool call ready for OpenAI `choices[0].message.tool_calls` or SSE `delta.tool_calls`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParsedToolCall {
    pub id: String,
    pub name: String,
    /// Valid JSON object string matching OpenAI's `function.arguments`.
    pub arguments: String,
}

impl ParsedToolCall {
    pub fn to_openai_json(&self) -> Value {
        serde_json::json!({
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": self.arguments,
            }
        })
    }

    pub fn to_openai_delta_json(&self, index: usize) -> Value {
        serde_json::json!({
            "index": index,
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": self.arguments,
            }
        })
    }
}

/// Resolved effective tool list after applying `tool_choice`.
pub fn resolve_tools(
    tools: Option<Vec<ToolDefinition>>,
    tool_choice: Option<&Value>,
) -> Result<Vec<ToolDefinition>, String> {
    let tools = tools.unwrap_or_default();
    if tools.is_empty() {
        return Ok(Vec::new());
    }

    match tool_choice {
        None => Ok(tools),
        Some(Value::String(s)) => match s.trim().to_ascii_lowercase().as_str() {
            "none" => Ok(Vec::new()),
            "auto" | "required" => Ok(tools),
            other => Err(format!(
                "Unsupported tool_choice '{}'. Expected 'none', 'auto', 'required', or a function selector object.",
                other
            )),
        },
        Some(Value::Object(map)) => {
            if let Some(name) = map
                .get("function")
                .and_then(|f| f.get("name"))
                .and_then(|n| n.as_str())
            {
                let filtered: Vec<ToolDefinition> = tools
                    .into_iter()
                    .filter(|t| t.function.name == name)
                    .collect();
                if filtered.is_empty() {
                    return Err(format!(
                        "tool_choice requested function '{}' which is not in `tools`",
                        name
                    ));
                }
                Ok(filtered)
            } else {
                Ok(tools)
            }
        }
        Some(_) => Err("Invalid `tool_choice`: expected string or object.".to_string()),
    }
}

fn esc_special(s: &str) -> String {
    s.replace("<|", "< |")
}

#[derive(Serialize)]
struct PromptFunctionSchema<'a> {
    name: &'a str,
    description: &'a str,
    parameters: Value,
}

/// Render the Muse-Glimmer tool definition block for the system prompt.
pub fn render_tool_system_block(tools: &[ToolDefinition]) -> String {
    let mut out = String::from(
        "In this environment you have access to a set of tools you can use to answer the user's question.\n\n\
         You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n\
         <atem:function_calls>\n\
         <atem:invoke name=\"$FUNCTION_NAME\">\n\
         <atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n\
         ...\n\
         </atem:invoke>\n\
         </atem:function_calls>\n\n\
         String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n\
         Here are the functions available in JSONSchema format:\n\
         // Tool metadata\n\
         {\"name\": \"\", \"description\": \"\"}\n\
         // Function schemas\n",
    );

    for tool in tools {
        let schema = PromptFunctionSchema {
            name: &tool.function.name,
            description: tool.function.description.as_deref().unwrap_or(""),
            parameters: tool.function.parameters.clone().unwrap_or_else(|| {
                serde_json::json!({
                    "type": "object",
                    "properties": {}
                })
            }),
        };
        if let Ok(line) = serde_json::to_string(&schema) {
            out.push_str(&esc_special(&line));
            out.push('\n');
        }
    }

    out.push_str(
        "\nTool Use Constraints:\n\
         You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.",
    );
    out
}

/// Render the Muse-Glimmer recipient instructions block (with or without tools).
pub fn render_recipient_block(tools: &[ToolDefinition]) -> String {
    if tools.is_empty() {
        "Use the appropriate recipient for each message:\n\n\
         - \"self\": private reasoning and tool planning.\n\
         - \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n\
         - \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n\
         # Valid recipients: \"self\", \"commentary\", \"user\"."
            .to_string()
    } else {
        let mut recipients = Vec::with_capacity(tools.len() + 3);
        recipients.push("\"self\"".to_string());
        recipients.push("\"commentary\"".to_string());
        for tool in tools {
            recipients.push(format!("\"{}\"", esc_special(&tool.function.name)));
        }
        recipients.push("\"user\"".to_string());

        format!(
            "Use the appropriate recipient for each message:\n\n\
             - \"self\": private reasoning and tool planning.\n\
             - \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n\
             - \"tool\" or \"[tool name]\": the name of the tool to call.\n\
             - \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n\
             # Valid recipients: {}.",
            recipients.join(", ")
        )
    }
}

/// Format a `role: "tool"` message into Muse-Glimmer's native `<tool_output>` turn.
pub fn format_tool_output_turn(
    name: Option<&str>,
    tool_call_id: Option<&str>,
    content: &str,
    call_id_to_name: &HashMap<String, String>,
) -> String {
    let resolved_name = name
        .filter(|s| !s.is_empty())
        .map(|s| s.to_string())
        .or_else(|| {
            tool_call_id.and_then(|id| call_id_to_name.get(id).cloned())
        })
        .unwrap_or_else(|| "tool".to_string());

    let safe_name = esc_special(&resolved_name);
    let safe_content = esc_special(content);
    format!(
        "<|start|>tool {name}<|message|><tool_output name=\"{name}\">\n{body}\n</tool_output><|eot|>",
        name = safe_name,
        body = safe_content
    )
}

/// Format an `assistant` message that contains `tool_calls` (and optional leading text content).
pub fn format_assistant_tool_calls_turn(
    leading_content: &str,
    calls: &[AssistantToolCall],
    call_id_to_name: &mut HashMap<String, String>,
) -> String {
    let mut out = String::new();

    if !leading_content.is_empty() {
        out.push_str("<|start|>assistant to=commentary<|message|>");
        out.push_str(&esc_special(leading_content));
        out.push_str("<|eom|>");
    }

    for (idx, call) in calls.iter().enumerate() {
        if !call.id.is_empty() {
            call_id_to_name.insert(call.id.clone(), call.function.name.clone());
        }
        let fn_name = esc_special(&call.function.name);
        out.push_str("<|start|>assistant to=");
        out.push_str(&fn_name);
        out.push_str("<|message|><atem:function_calls>\n<atem:invoke name=\"");
        out.push_str(&fn_name);
        out.push_str("\">\n");

        if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(&call.function.arguments) {
            for (k, v) in &map {
                let param_val = match v {
                    Value::String(s) => esc_special(s),
                    Value::Null => "null".to_string(),
                    Value::Bool(b) => b.to_string(),
                    Value::Number(n) => n.to_string(),
                    Value::Array(_) | Value::Object(_) => {
                        esc_special(&serde_json::to_string(v).unwrap_or_default())
                    }
                };
                out.push_str("<atem:parameter name=\"");
                out.push_str(&esc_special(k));
                out.push_str("\">");
                out.push_str(&param_val);
                out.push_str("</atem:parameter>\n");
            }
        }

        out.push_str("</atem:invoke>\n</atem:function_calls>");
        if idx + 1 == calls.len() {
            out.push_str("<|eot|>");
        } else {
            out.push_str("<|eom|>");
        }
    }

    out
}

/// Extract the `name` attribute from a tag header slice (the text between `<atem:...` and `>`).
fn extract_name_attr(tag_attrs: &str) -> Option<String> {
    let bytes = tag_attrs.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        // Look for `name` followed by optional whitespace and `=`
        if tag_attrs[i..].starts_with("name") {
            let prev_ok = i == 0
                || bytes[i - 1].is_ascii_whitespace()
                || bytes[i - 1] == b'<';
            let mut j = i + 4;
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if prev_ok && j < bytes.len() && bytes[j] == b'=' {
                j += 1;
                while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                if j < bytes.len() && (bytes[j] == b'"' || bytes[j] == b'\'') {
                    let quote = bytes[j];
                    let start = j + 1;
                    if let Some(rel_end) = tag_attrs[start..].find(quote as char) {
                        return Some(tag_attrs[start..start + rel_end].to_string());
                    }
                } else {
                    // Unquoted fallback up to whitespace
                    let start = j;
                    while j < bytes.len() && !bytes[j].is_ascii_whitespace() {
                        j += 1;
                    }
                    if j > start {
                        return Some(tag_attrs[start..j].to_string());
                    }
                }
            }
        }
        i += 1;
    }
    None
}

/// Look up the declared JSON Schema type(s) for a parameter of `fn_name`.
fn lookup_param_schema_types<'a>(
    tools: &'a [ToolDefinition],
    fn_name: &str,
    param_name: &str,
) -> Option<Vec<&'a str>> {
    let tool = tools.iter().find(|t| t.function.name == fn_name)?;
    let params = tool.function.parameters.as_ref()?;
    let prop = params.get("properties")?.get(param_name)?;
    match prop.get("type")? {
        Value::String(s) => Some(vec![s.as_str()]),
        Value::Array(arr) => {
            let types: Vec<&str> = arr.iter().filter_map(|v| v.as_str()).collect();
            if types.is_empty() {
                None
            } else {
                Some(types)
            }
        }
        _ => None,
    }
}

/// Coerce a raw `<atem:parameter>` text value into a `serde_json::Value` using the
/// tool's JSON Schema if available, or safe heuristic parsing otherwise.
/// Spaces in string values are never stripped.
fn coerce_parameter_value(raw: &str, schema_types: Option<&[&str]>) -> Value {
    if let Some(types) = schema_types {
        let trimmed = raw.trim();
        if types.contains(&"null") && trimmed == "null" {
            return Value::Null;
        }
        // If schema explicitly specifies only "string" (or ["string", "null"] when not "null"),
        // preserve raw string verbatim without stripping spaces or coercing digits/booleans.
        let non_null: Vec<&str> = types.iter().copied().filter(|&t| t != "null").collect();
        if non_null.as_slice() == ["string"] {
            return Value::String(raw.to_string());
        }
        for &ty in &non_null {
            match ty {
                "boolean" => {
                    if trimmed.eq_ignore_ascii_case("true") {
                        return Value::Bool(true);
                    }
                    if trimmed.eq_ignore_ascii_case("false") {
                        return Value::Bool(false);
                    }
                }
                "integer" => {
                    if let Ok(n) = trimmed.parse::<i64>() {
                        return Value::Number(n.into());
                    }
                }
                "number" => {
                    if let Ok(n) = trimmed.parse::<i64>() {
                        return Value::Number(n.into());
                    }
                    if let Ok(f) = trimmed.parse::<f64>() {
                        if let Some(num) = serde_json::Number::from_f64(f) {
                            return Value::Number(num);
                        }
                    }
                }
                "array" => {
                    if let Ok(v @ Value::Array(_)) = serde_json::from_str::<Value>(trimmed) {
                        return v;
                    }
                }
                "object" => {
                    if let Ok(v @ Value::Object(_)) = serde_json::from_str::<Value>(trimmed) {
                        return v;
                    }
                }
                "string" => {
                    return Value::String(raw.to_string());
                }
                _ => {}
            }
        }
        return Value::String(raw.to_string());
    }

    // Heuristic coercion when no schema type is available:
    // preserve strings with intentional leading/trailing whitespace as strings.
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Value::String(raw.to_string());
    }
    if (trimmed.starts_with('[') && trimmed.ends_with(']'))
        || (trimmed.starts_with('{') && trimmed.ends_with('}'))
    {
        if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
            return v;
        }
    }
    if raw == trimmed {
        if trimmed == "true" {
            return Value::Bool(true);
        }
        if trimmed == "false" {
            return Value::Bool(false);
        }
        if trimmed == "null" {
            return Value::Null;
        }
        if let Ok(n) = trimmed.parse::<i64>() {
            return Value::Number(n.into());
        }
        if let Ok(f) = trimmed.parse::<f64>() {
            if f.is_finite() {
                if let Some(num) = serde_json::Number::from_f64(f) {
                    return Value::Number(num);
                }
            }
        }
    }
    Value::String(raw.to_string())
}

/// Parse all complete `<atem:invoke name="...">...</atem:invoke>` calls inside one or more
/// `<atem:function_calls>` blocks (or raw invoke blocks) into OpenAI-ready `ParsedToolCall`s.
pub fn parse_function_calls(raw: &str, tools: &[ToolDefinition]) -> Vec<ParsedToolCall> {
    let mut results = Vec::new();
    let mut rest = raw;

    while let Some(invoke_start) = rest.find("<atem:invoke") {
        let after_tag_name = &rest[invoke_start + "<atem:invoke".len()..];
        let Some(open_end) = after_tag_name.find('>') else {
            break;
        };
        let attrs = &after_tag_name[..open_end];
        let body_and_rest = &after_tag_name[open_end + 1..];

        let Some(close_idx) = body_and_rest.find("</atem:invoke>") else {
            // Incomplete invoke block (still streaming) — stop here and wait for closing tag.
            break;
        };

        let invoke_body = &body_and_rest[..close_idx];
        rest = &body_and_rest[close_idx + "</atem:invoke>".len()..];

        let Some(fn_name) = extract_name_attr(attrs) else {
            continue;
        };

        let mut args_map = Map::new();
        let mut p_rest = invoke_body;
        while let Some(p_start) = p_rest.find("<atem:parameter") {
            let after_p_tag = &p_rest[p_start + "<atem:parameter".len()..];
            let Some(p_open_end) = after_p_tag.find('>') else {
                break;
            };
            let p_attrs = &after_p_tag[..p_open_end];
            let p_body_and_rest = &after_p_tag[p_open_end + 1..];
            let Some(p_close_idx) = p_body_and_rest.find("</atem:parameter>") else {
                break;
            };
            let raw_val = &p_body_and_rest[..p_close_idx];
            p_rest = &p_body_and_rest[p_close_idx + "</atem:parameter>".len()..];

            if let Some(param_name) = extract_name_attr(p_attrs) {
                let schema_types = lookup_param_schema_types(tools, &fn_name, &param_name);
                let coerced = coerce_parameter_value(raw_val, schema_types.as_deref());
                args_map.insert(param_name, coerced);
            }
        }

        let arguments = serde_json::to_string(&Value::Object(args_map))
            .unwrap_or_else(|_| "{}".to_string());
        let id = format!("call_{}", results.len());
        results.push(ParsedToolCall {
            id,
            name: fn_name,
            arguments,
        });
    }

    results
}

#[cfg(test)]
mod tests {
    use super::*;

    fn weather_tool() -> ToolDefinition {
        ToolDefinition {
            tool_type: "function".to_string(),
            function: FunctionDefinition {
                name: "get_weather".to_string(),
                description: Some("Get the current weather in a given location".to_string()),
                parameters: Some(serde_json::json!({
                    "type": "object",
                    "properties": {
                        "location": { "type": "string", "description": "City and state" },
                        "unit": { "type": "string", "enum": ["celsius", "fahrenheit"] },
                        "days": { "type": "integer" },
                        "include_hourly": { "type": "boolean" },
                        "tags": { "type": "array", "items": { "type": "string" } },
                        "options": { "type": "object" }
                    },
                    "required": ["location"]
                })),
            },
        }
    }

    #[test]
    fn renders_tool_system_and_recipient_blocks() {
        let tools = vec![weather_tool()];
        let sys = render_tool_system_block(&tools);
        assert!(sys.contains("<atem:function_calls>"));
        assert!(sys.contains("<atem:invoke name=\"$FUNCTION_NAME\">"));
        assert!(sys.contains("// Tool metadata\n{\"name\": \"\", \"description\": \"\"}"));
        assert!(sys.contains("// Function schemas\n{\"name\":\"get_weather\""));
        assert!(sys.contains("Tool Use Constraints:"));

        let rec = render_recipient_block(&tools);
        assert!(rec.contains("- \"tool\" or \"[tool name]\": the name of the tool to call."));
        assert!(rec.contains("# Valid recipients: \"self\", \"commentary\", \"get_weather\", \"user\"."));
    }

    #[test]
    fn parses_single_function_call_with_schema_coercion() {
        let tools = vec![weather_tool()];
        let raw = "<atem:function_calls>\n\
                   <atem:invoke name=\"get_weather\">\n\
                   <atem:parameter name=\"location\">  San Francisco, CA  </atem:parameter>\n\
                   <atem:parameter name=\"days\">5</atem:parameter>\n\
                   <atem:parameter name=\"include_hourly\">true</atem:parameter>\n\
                   <atem:parameter name=\"tags\">[\"wind\", \"uv\"]</atem:parameter>\n\
                   <atem:parameter name=\"options\">{\"metric\": true, \"precision\": 2}</atem:parameter>\n\
                   </atem:invoke>\n\
                   </atem:function_calls>";

        let calls = parse_function_calls(raw, &tools);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].id, "call_0");
        assert_eq!(calls[0].name, "get_weather");

        let args: Value = serde_json::from_str(&calls[0].arguments).unwrap();
        // Spaces for string parameters are never stripped!
        assert_eq!(args["location"], Value::String("  San Francisco, CA  ".to_string()));
        assert_eq!(args["days"], serde_json::json!(5));
        assert_eq!(args["include_hourly"], serde_json::json!(true));
        assert_eq!(args["tags"], serde_json::json!(["wind", "uv"]));
        assert_eq!(args["options"], serde_json::json!({"metric": true, "precision": 2}));
    }

    #[test]
    fn preserves_numeric_string_when_schema_is_string() {
        let tools = vec![weather_tool()];
        let raw = "<atem:function_calls>\n\
                   <atem:invoke name=\"get_weather\">\n\
                   <atem:parameter name=\"location\">94107</atem:parameter>\n\
                   </atem:invoke>\n\
                   </atem:function_calls>";
        let calls = parse_function_calls(raw, &tools);
        let args: Value = serde_json::from_str(&calls[0].arguments).unwrap();
        assert_eq!(args["location"], Value::String("94107".to_string()));
    }

    #[test]
    fn parses_parallel_function_calls_and_multiline_params() {
        let raw = "<atem:function_calls>\n\
                   <atem:invoke name=\"run_python\">\n\
                   <atem:parameter name=\"code\">def add(a, b):\n    return a + b\nprint(add(1, 2))</atem:parameter>\n\
                   <atem:parameter name=\"timeout\">30</atem:parameter>\n\
                   </atem:invoke>\n\
                   </atem:function_calls>\n\
                   <atem:function_calls>\n\
                   <atem:invoke name=\"get_weather\">\n\
                   <atem:parameter name=\"location\">Tokyo</atem:parameter>\n\
                   </atem:invoke>\n\
                   </atem:function_calls>";

        let calls = parse_function_calls(raw, &[]);
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].id, "call_0");
        assert_eq!(calls[0].name, "run_python");
        let args0: Value = serde_json::from_str(&calls[0].arguments).unwrap();
        assert_eq!(args0["code"], "def add(a, b):\n    return a + b\nprint(add(1, 2))");
        assert_eq!(args0["timeout"], 30);

        assert_eq!(calls[1].id, "call_1");
        assert_eq!(calls[1].name, "get_weather");
        let args1: Value = serde_json::from_str(&calls[1].arguments).unwrap();
        assert_eq!(args1["location"], "Tokyo");
    }

    #[test]
    fn ignores_incomplete_streaming_invoke_until_closed() {
        let partial = "<atem:function_calls>\n\
                       <atem:invoke name=\"get_weather\">\n\
                       <atem:parameter name=\"location\">Lon";
        assert!(parse_function_calls(partial, &[]).is_empty());

        let complete = "<atem:function_calls>\n\
                        <atem:invoke name=\"get_weather\">\n\
                        <atem:parameter name=\"location\">London</atem:parameter>\n\
                        </atem:invoke>";
        let calls = parse_function_calls(complete, &[]);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "get_weather");
    }

    #[test]
    fn round_trips_assistant_tool_calls_and_tool_output_turns() {
        let mut id_map = HashMap::new();
        let calls = vec![
            AssistantToolCall {
                id: "call_0".to_string(),
                call_type: "function".to_string(),
                function: AssistantFunctionCall {
                    name: "get_weather".to_string(),
                    arguments: "{\"location\":\"Tokyo\",\"unit\":\"celsius\"}".to_string(),
                },
            },
            AssistantToolCall {
                id: "call_1".to_string(),
                call_type: "function".to_string(),
                function: AssistantFunctionCall {
                    name: "get_weather".to_string(),
                    arguments: "{\"location\":\"Paris\"}".to_string(),
                },
            },
        ];

        let rendered_assistant =
            format_assistant_tool_calls_turn("Checking both cities.", &calls, &mut id_map);
        assert!(rendered_assistant
            .starts_with("<|start|>assistant to=commentary<|message|>Checking both cities.<|eom|>"));
        assert!(rendered_assistant.contains("<|start|>assistant to=get_weather<|message|><atem:function_calls>"));
        assert!(rendered_assistant.contains("<atem:parameter name=\"location\">Tokyo</atem:parameter>"));
        assert!(rendered_assistant.contains("</atem:function_calls><|eom|><|start|>assistant to=get_weather"));
        assert!(rendered_assistant.ends_with("</atem:function_calls><|eot|>"));

        // Re-parse the rendered assistant turn back into ParsedToolCalls
        let reparsed = parse_function_calls(&rendered_assistant, &[weather_tool()]);
        assert_eq!(reparsed.len(), 2);
        assert_eq!(reparsed[0].name, "get_weather");
        assert_eq!(reparsed[1].name, "get_weather");

        // Format role: "tool" resolving name via tool_call_id
        let tool_turn = format_tool_output_turn(
            None,
            Some("call_0"),
            "{\"temp_c\": 22, \"condition\": \"sunny\"}",
            &id_map,
        );
        assert_eq!(
            tool_turn,
            "<|start|>tool get_weather<|message|><tool_output name=\"get_weather\">\n{\"temp_c\": 22, \"condition\": \"sunny\"}\n</tool_output><|eot|>"
        );
    }

    #[test]
    fn resolve_tools_handles_tool_choice_modes() {
        let tools = vec![weather_tool()];
        assert!(resolve_tools(Some(tools.clone()), Some(&serde_json::json!("none")))
            .unwrap()
            .is_empty());
        assert_eq!(
            resolve_tools(Some(tools.clone()), Some(&serde_json::json!("auto")))
                .unwrap()
                .len(),
            1
        );
        assert_eq!(
            resolve_tools(
                Some(tools.clone()),
                Some(&serde_json::json!({"type": "function", "function": {"name": "get_weather"}}))
            )
            .unwrap()
            .len(),
            1
        );
        assert!(resolve_tools(
            Some(tools),
            Some(&serde_json::json!({"type": "function", "function": {"name": "missing"}}))
        )
        .is_err());
    }
}
