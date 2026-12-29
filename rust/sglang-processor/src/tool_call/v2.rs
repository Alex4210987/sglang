//! Synchronous `dynamo-parsers-v2` tool-call parsing shared by `parser`
//! (`sglang-server`) and `openai` (`sgl-router` / `/generate` lowering).

#[cfg(feature = "openai")]
use std::sync::{Mutex, PoisonError};

#[cfg(feature = "parser")]
use dynamo_parsers_v2::ToolParseResult;
use dynamo_parsers_v2::tool_calling::traits::Result as ParseResult;
use dynamo_parsers_v2::{self as v2, Tool, ToolParser, UnifiedParserExt};
#[cfg(feature = "openai")]
use serde_json::Value;

#[cfg(feature = "openai")]
use super::{Parsed, ToolCallItem, ToolDetector};
#[cfg(feature = "openai")]
use crate::kimi_k3_format::partial_suffix_len;

/// Map SGLang tool-parser aliases onto Dynamo's tool-parser names.
pub fn dynamo_tool_parser_name(parser: &str) -> &str {
    match parser {
        "llama3" => "llama3_json",
        "qwen" => "qwen25",
        "glm" => "glm47",
        "minimax-m2" => "minimax_m2",
        other => other,
    }
}

/// Special tokens a parser leaves as content after a call; they are dropped.
pub(crate) fn post_tool_terminal_markers(parser: Option<&str>) -> &'static [&'static str] {
    match parser.map(dynamo_tool_parser_name) {
        Some("qwen25") => &["<|im_end|>"],
        Some("glm47") => &["<|user|>", "<|endoftext|>", "<|observation|>"],
        _ => &[],
    }
}

// V2's tool-only API takes decoded text, after the independent reasoning split.
// Harmony needs V1's channel handoff. The Python ports keep their own wire format.
#[cfg(feature = "parser")]
pub(crate) fn v2_family(parser: &str) -> Option<&'static str> {
    match dynamo_tool_parser_name(parser) {
        "glm47" => Some("glm47"),
        "qwen25" | "hermes" => Some("hermes"),
        "deepseek_v4" | "deepseek-v4" | "deepseekv4" => Some("deepseek_v4"),
        "minimax_m2" => Some("minimax_m2"),
        "minimax_m3" | "minimax-m3" | "minimax_m3_nom" | "minimax-m3-nom" => Some("minimax_m3"),
        "gemma4" | "gemma-4" => Some("gemma4"),
        "kimi_k2" => Some("kimi_k2"),
        _ => None,
    }
}

/// Exact Python `FunctionCallParser.ToolCallParserEnum` names qualified for
/// synchronous `dynamo-parsers-v2` parsing on the `openai` `/generate` path.
///
/// Disqualified families remain fail-closed to Python until upstream
/// `dynamo-parsers-v2` matches SGLang's Python detectors:
/// - `glm47`: `ebnf_full_assistant` grammar unsupported on `/generate`
/// - `glm`: Python `Glm4MoeDetector` differs from V2 `glm47`
/// - `minimax-m2`: V2 bare `<invoke>` prose backoff and value `.trim()`
/// - `minimax-m3`: `parses_without_tools`
/// - `gemma4`: V2 `Marker::BareInvoke` drops prose on `call:name{...}`, wipes
///   bare unquoted strings to `{}`, and drops prose after literal `<|tool_call>`
/// - `kimi_k2`: V2 drops bare-counter IDs, emits non-JSON args as calls, and
///   suppresses trailing prose via `BareRecoveryLatch`
/// - `deepseekv4` / `deepseekv41`: token-ID recipe parsing (`deepseek_output`)
#[cfg(feature = "openai")]
fn openai_v2_family(parser: &str) -> Option<&'static str> {
    match parser {
        "qwen" | "hermes" => Some("hermes"),
        _ => None,
    }
}

#[cfg(feature = "openai")]
pub(crate) fn supports_openai_tool_parser(parser: &str) -> bool {
    openai_v2_family(parser).is_some()
}

pub(crate) enum V2Parser {
    #[cfg_attr(not(feature = "parser"), allow(dead_code))]
    Native(Box<dyn ToolParser>),
    Unified(
        Box<dyn v2::UnifiedParser>,
        #[cfg_attr(not(feature = "parser"), allow(dead_code))] Option<String>,
    ),
}

impl V2Parser {
    pub(crate) fn new(family: &str, tools: &[Tool], guided: bool) -> ParseResult<Self> {
        // M3 also consumes <mm:think>; Hermes only has a unified parser in V2.
        // Start in response mode after our reasoning split.
        if matches!(family, "minimax_m3" | "hermes") {
            let mut parser = v2::create_unified_parser_for_family(family, tools)?;
            parser.initialize_request(v2::UnifiedParserInit {
                starting_state: v2::UnifiedParserStartingState::Response,
                // Even a named choice is an array of {name, parameters} in SGLang.
                // V2's named_tool mode would instead expect a bare arguments object.
                tool_output_mode: if guided {
                    v2::UnifiedToolOutputMode::GuidedJson { named_tool: None }
                } else {
                    v2::UnifiedToolOutputMode::Native
                },
                invalid_guided_payload: v2::InvalidGuidedPayloadPolicy::RecoverAsText,
                ..Default::default()
            })?;
            return Ok(Self::Unified(parser, None));
        }
        v2::create_tool_parser_for_family(family, tools).map(Self::Native)
    }

    #[cfg(feature = "parser")]
    pub(crate) fn parse(&mut self, part: Option<&str>) -> ParseResult<ToolParseResult> {
        match self {
            Self::Native(parser) => match part {
                Some(text) => parser.push(text),
                None => parser.finish(),
            },
            Self::Unified(parser, separator) => {
                let mut events = match part {
                    Some(text) => parser.push(text)?,
                    None => parser.finish()?.events,
                };
                // A newline between adjacent envelopes separates calls. Keep it
                // if the next event is prose or EOF, even across chunk boundaries.
                for event in &mut events {
                    match event {
                        v2::UnifiedParserEvent::ToolCall(call) => {
                            *separator = call.complete.then(String::new);
                        }
                        v2::UnifiedParserEvent::Text(text) => {
                            if let Some(prefix) = separator {
                                if text.trim().is_empty() {
                                    prefix.push_str(text);
                                    text.clear();
                                } else {
                                    text.insert_str(0, prefix);
                                    *separator = None;
                                }
                            }
                        }
                        _ => {}
                    }
                }
                let mut result = ToolParseResult::from_deltas(events);
                if part.is_none()
                    && let Some(tail) = separator.take()
                {
                    result.normal_text.push_str(&tail);
                }
                Ok(result)
            }
        }
    }

    /// Push or finish and return ordered events without collapsing prose before
    /// and after tool calls into a single `normal_text` buffer.
    #[cfg(feature = "openai")]
    fn parse_ordered(&mut self, part: Option<&str>) -> ParseResult<Vec<v2::UnifiedParserEvent>> {
        match self {
            Self::Unified(parser, _) => match part {
                Some(text) => parser.push(text),
                None => Ok(parser.finish()?.events),
            },
            Self::Native(parser) => {
                let result = match part {
                    Some(text) => parser.push(text)?,
                    None => parser.finish()?,
                };
                let mut events = Vec::with_capacity(result.calls.len() + 1);
                if !result.normal_text.is_empty() {
                    events.push(v2::UnifiedParserEvent::Text(result.normal_text));
                }
                for call in result.calls {
                    events.push(v2::UnifiedParserEvent::ToolCall(call));
                }
                Ok(events)
            }
        }
    }

    #[cfg(feature = "parser")]
    pub(crate) fn id(&self, index: usize) -> String {
        let id = match self {
            Self::Native(parser) => parser.tool_call_id(index),
            Self::Unified(parser, _) => parser.tool_call_id(index),
        };
        id.map(str::to_owned).unwrap_or_else(super::tool_call_id)
    }
}

#[cfg(feature = "openai")]
fn v2_tools_from_values(tools: &[Value]) -> Vec<Tool> {
    tools
        .iter()
        .filter_map(|tool| {
            let function = tool.get("function")?;
            let name = function.get("name")?.as_str()?.to_owned();
            let parameters = function.get("parameters").cloned().unwrap_or(Value::Null);
            let strict = function.get("strict").and_then(Value::as_bool);
            Some(Tool {
                name,
                description: None,
                parameters,
                strict,
            })
        })
        .collect()
}

/// Build a [`ToolDetector`] backed by synchronous `dynamo-parsers-v2` for a
/// qualified Python `--tool-call-parser` name.
#[cfg(feature = "openai")]
pub(crate) fn v2_tool_detector(parser: &str, tools: &[Value]) -> Option<Box<dyn ToolDetector>> {
    let family = openai_v2_family(parser)?;
    Some(Box::new(V2ToolDetector::new(
        parser,
        family,
        v2_tools_from_values(tools),
    )))
}

#[cfg(feature = "openai")]
struct V2ToolDetector {
    parser_name: &'static str,
    family: &'static str,
    markers: &'static [&'static str],
    tools: Vec<Tool>,
    // Lazily constructed on streaming so unary parsing does not allocate twice.
    // Hosts keep responders in `Sync` state; reached only via `get_mut`, so it never locks.
    parser: Mutex<Option<V2Parser>>,
    pending: Option<(usize, String, String)>,
    marker_buf: String,
    post_call_ws: Option<String>,
    opener_tail: String,
    saw_tool_block: bool,
    emitted: i64,
}

#[cfg(feature = "openai")]
impl V2ToolDetector {
    fn new(parser: &str, family: &'static str, tools: Vec<Tool>) -> Self {
        let parser_name = match parser {
            "qwen" => "qwen",
            _ => "hermes",
        };
        Self {
            parser_name,
            family,
            markers: post_tool_terminal_markers(Some(parser)),
            tools,
            parser: Mutex::new(None),
            pending: None,
            marker_buf: String::new(),
            post_call_ws: None,
            opener_tail: String::new(),
            saw_tool_block: false,
            emitted: 0,
        }
    }

    /// Strip complete post-call terminal markers (e.g. Qwen's `<|im_end|>`)
    /// with a chunk-boundary holdback, never deleting surrounding prose whitespace.
    fn strip_post_tool_markers(&mut self, text: &str, flush: bool) -> String {
        if self.markers.is_empty() {
            return text.to_owned();
        }
        self.marker_buf.push_str(text);
        let mut buf = std::mem::take(&mut self.marker_buf);
        loop {
            let mut changed = false;
            for marker in self.markers {
                if buf.contains(marker) {
                    buf = buf.replace(marker, "");
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        if !flush {
            let holdback = partial_suffix_len(&buf, self.markers);
            if holdback > 0 {
                let split = buf.len() - holdback;
                self.marker_buf.push_str(&buf[split..]);
                buf.truncate(split);
            }
        }
        buf
    }

    fn push_normal(&mut self, normal: &mut String, text: &str, flush: bool) {
        let cleaned = if self.saw_tool_block {
            self.strip_post_tool_markers(text, flush)
        } else {
            text.to_owned()
        };
        if cleaned.is_empty() {
            return;
        }
        if let Some(ws) = &mut self.post_call_ws {
            if cleaned.trim().is_empty() {
                ws.push_str(&cleaned);
                return;
            }
            let prefix = self.post_call_ws.take().unwrap_or_default();
            normal.push_str(&prefix);
        }
        normal.push_str(&cleaned);
    }

    fn track_opener(&mut self, part: &str, normal: &mut String) {
        if self.markers.is_empty() {
            return;
        }
        const OPENER: &str = "<tool_call>";
        self.opener_tail.push_str(part);
        if self.opener_tail.contains(OPENER) {
            self.saw_tool_block = true;
            if !self.marker_buf.is_empty() {
                self.push_normal(normal, "", true);
            }
            self.post_call_ws = Some(String::new());
            self.opener_tail.clear();
            return;
        }
        let keep = partial_suffix_len(&self.opener_tail, &[OPENER]);
        let drop_len = self.opener_tail.len() - keep;
        self.opener_tail.drain(..drop_len);
    }
}

#[cfg(feature = "openai")]
fn accepts_call(family: &str, tools: &[Tool], name: &str) -> bool {
    if name.is_empty() {
        return false;
    }
    // Python's `BaseFormatDetector.parse_base_json` (`qwen`/`hermes`) drops
    // undeclared tool names.
    if family == "hermes" && !tools.is_empty() {
        tools.iter().any(|tool| tool.name == name)
    } else {
        true
    }
}

#[cfg(feature = "openai")]
impl ToolDetector for V2ToolDetector {
    fn has_tool_call(&self, text: &str) -> bool {
        match self.parser_name {
            // `Qwen25Detector.bot_token` requires the newline after `<tool_call>`.
            "qwen" => text.contains("<tool_call>\n"),
            "hermes" => text.contains("<tool_call>"),
            _ => false,
        }
    }

    fn parse_non_stream(&self, text: &str) -> Parsed {
        let mut fresh = V2ToolDetector::new(self.parser_name, self.family, self.tools.clone());
        let mut normal = String::new();
        let mut calls = Vec::new();
        for (segment_normal, segment_calls) in fresh.parse_stream_segments(text, true) {
            normal.push_str(&segment_normal);
            calls.extend(segment_calls);
        }
        (normal, calls)
    }

    fn parse_stream(&mut self, text: &str, flush: bool) -> Parsed {
        let mut normal = String::new();
        let mut calls = Vec::new();
        for (segment_normal, segment_calls) in self.parse_stream_segments(text, flush) {
            normal.push_str(&segment_normal);
            calls.extend(segment_calls);
        }
        (normal, calls)
    }

    fn parse_stream_segments(&mut self, text: &str, flush: bool) -> Vec<Parsed> {
        {
            let slot = self
                .parser
                .get_mut()
                .unwrap_or_else(PoisonError::into_inner);
            if slot.is_none() {
                match V2Parser::new(self.family, &self.tools, false) {
                    Ok(parser) => *slot = Some(parser),
                    Err(error) => {
                        tracing::warn!(%error, family = self.family, "v2 tool parser construction failed");
                        return (!text.is_empty())
                            .then(|| (text.to_owned(), Vec::new()))
                            .into_iter()
                            .collect();
                    }
                }
            }
        }
        let mut segments = Vec::new();
        let mut normal = String::new();
        // Split at `>` so malformed `<tool_call>...` blocks mark `saw_tool_block`
        // after any pre-call prose has been emitted, while ordered Unified events
        // preserve pre-call vs post-call ordering even without a closing `</tool_call>`.
        for part in text
            .split_inclusive('>')
            .map(Some)
            .chain(flush.then_some(None))
        {
            let events = self
                .parser
                .get_mut()
                .unwrap_or_else(PoisonError::into_inner)
                .as_mut()
                .expect("initialized above")
                .parse_ordered(part)
                .unwrap_or_else(|error| {
                    tracing::warn!(%error, family = self.family, "v2 tool call parsing failed");
                    Vec::new()
                });
            for event in events {
                match event {
                    v2::UnifiedParserEvent::Text(chunk)
                    | v2::UnifiedParserEvent::Reasoning(chunk) => {
                        self.push_normal(&mut normal, &chunk, false);
                    }
                    v2::UnifiedParserEvent::ToolCallAbandoned { tool_index } => {
                        self.saw_tool_block = true;
                        if !self.marker_buf.is_empty() {
                            self.push_normal(&mut normal, "", true);
                        }
                        self.post_call_ws = Some(String::new());
                        if self
                            .pending
                            .as_ref()
                            .is_some_and(|(i, _, _)| *i == tool_index)
                        {
                            self.pending = None;
                        }
                    }
                    v2::UnifiedParserEvent::ToolCall(delta) => {
                        let index = delta.tool_index;
                        if self.pending.as_ref().is_some_and(|(i, _, _)| *i != index) {
                            self.pending = None;
                        }
                        let (_, name, args) = self
                            .pending
                            .get_or_insert_with(|| (index, String::new(), String::new()));
                        if let Some(delta_name) = delta.name {
                            *name = delta_name;
                        }
                        args.push_str(&delta.arguments);
                        if !delta.complete {
                            continue;
                        }
                        let (_, name, parameters) = self.pending.take().unwrap();
                        self.saw_tool_block = true;
                        // Drain any held marker prefix before accepting OR dropping the
                        // call so text before and after a dropped call cannot fuse.
                        if !self.marker_buf.is_empty() {
                            self.push_normal(&mut normal, "", true);
                        }
                        self.post_call_ws = Some(String::new());
                        if !accepts_call(self.family, &self.tools, &name) {
                            continue;
                        }
                        let call = ToolCallItem {
                            tool_index: self.emitted,
                            name,
                            parameters,
                        };
                        self.emitted += 1;
                        segments.push((std::mem::take(&mut normal), vec![call]));
                    }
                    v2::UnifiedParserEvent::MessageStart(_)
                    | v2::UnifiedParserEvent::MessageEnd => {}
                }
            }
            if let Some(part) = part {
                self.track_opener(part, &mut normal);
            } else {
                // Flush any truncated partial marker at EOF; drop trailing whitespace-only
                // post-call separators (e.g. `</tool_call>\n`) when no prose followed.
                if !self.marker_buf.is_empty() {
                    self.push_normal(&mut normal, "", true);
                }
                self.post_call_ws = None;
            }
        }
        if !normal.is_empty() {
            segments.push((normal, Vec::new()));
        }
        segments
    }
}

#[cfg(all(test, feature = "openai"))]
mod tests {
    use serde_json::json;

    use super::*;

    fn weather_tools() -> Vec<Value> {
        vec![json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "days": {"type": "integer"},
                        "metric": {"type": "boolean"}
                    }
                }
            }
        })]
    }

    #[test]
    fn v2_tool_detector_parses_unary_and_stream_for_qualified_families() {
        let tools = weather_tools();
        let cases: &[(&str, &[&str], &str)] = &[
            (
                "qwen",
                &[
                    "Hi! <tool_call>\n{\"name\":\"get_weather\",\"arguments\":",
                    "{\"city\":\"Paris\",\"days\":3,\"metric\":true}}\n</tool_call>\n<|im_",
                    "end|>",
                ],
                "Hi! ",
            ),
            (
                "hermes",
                &[
                    "<tool_call>\n{\"name\":\"get_weather\",\"arguments\":",
                    "{\"city\":\"Paris\",\"days\":3,\"metric\":true}}\n</tool_call>",
                ],
                "",
            ),
        ];
        for &(parser, chunks, want_normal) in cases {
            let full = chunks.concat();
            let detector = v2_tool_detector(parser, &tools).expect(parser);
            assert!(detector.has_tool_call(&full), "{parser}");
            let (normal, calls) = detector.parse_non_stream(&full);
            assert_eq!(normal, want_normal, "{parser} unary normal");
            assert_eq!(calls.len(), 1, "{parser} unary calls");
            assert_eq!(calls[0].name, "get_weather", "{parser}");
            assert_eq!(
                serde_json::from_str::<Value>(&calls[0].parameters).unwrap(),
                json!({"city": "Paris", "days": 3, "metric": true}),
                "{parser}"
            );

            let mut streaming = v2_tool_detector(parser, &tools).expect(parser);
            let mut streamed_normal = String::new();
            let mut streamed_calls = Vec::new();
            for (i, chunk) in chunks.iter().enumerate() {
                let (n, c) = streaming.parse_stream(chunk, i + 1 == chunks.len());
                streamed_normal.push_str(&n);
                streamed_calls.extend(c);
            }
            assert_eq!(streamed_normal, want_normal, "{parser} stream normal");
            assert_eq!(streamed_calls, calls, "{parser} stream calls");
        }
        // Disqualified / divergent / non-Python names stay None.
        for rejected in [
            "glm",
            "minimax-m2",
            "gemma4",
            "kimi_k2",
            "qwen25",
            "glm47",
            "flint",
            "minimax-m3",
            "deepseekv4",
        ] {
            assert!(v2_tool_detector(rejected, &tools).is_none(), "{rejected}");
        }
    }

    #[test]
    fn v2_tool_detector_preserves_event_order_markers_and_dense_indices() {
        let tools = weather_tools();
        let qwen = v2_tool_detector("qwen", &tools).unwrap();

        // Qwen `has_tool_call` requires `<tool_call>\n`; literal `<tool_call>` is prose.
        assert!(!qwen.has_tool_call("Explain <tool_call> syntax here."));

        // Truncated, malformed, and undeclared blocks trigger `has_tool_call` and
        // preserve pre-call prose while stripping both markup and trailing `<|im_end|>`.
        for raw in [
            "Intro <tool_call>\n{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Par",
            "Intro <tool_call>\nnot-json\n</tool_call><|im_end|>",
            "Intro <tool_call>\n{\"name\":\"undeclared\",\"arguments\":{}}\n</tool_call><|im_end|>",
        ] {
            assert!(qwen.has_tool_call(raw), "{raw}");
            let (normal, calls) = qwen.parse_non_stream(raw);
            assert!(calls.is_empty(), "{raw} -> {calls:?}");
            assert_eq!(normal, "Intro ", "{raw}");
        }

        // Missing `</tool_call>` still orders pre-call prose, call, and post-call prose
        // and strips `<|im_end|>` after the call.
        let (no_close_normal, no_close_calls) = qwen.parse_non_stream(
            "<tool_call>\n{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\"}}<|im_end|>",
        );
        assert_eq!(no_close_normal, "");
        assert_eq!(no_close_calls.len(), 1);
        let mut no_close_stream = v2_tool_detector("qwen", &tools).unwrap();
        let segs = no_close_stream.parse_stream_segments(
            "Before <tool_call>\n{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\"}} After",
            true,
        );
        assert_eq!(segs.len(), 2, "{segs:?}");
        assert_eq!(segs[0].0, "Before ");
        assert_eq!(segs[0].1.len(), 1);
        assert_eq!(segs[1], (" After".to_owned(), Vec::new()));

        // Trailing `\n` after `</tool_call>` (when stop-trim removes `<|im_end|>`) is dropped.
        let (nl_normal, nl_calls) = qwen.parse_non_stream(
            "<tool_call>\n{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\"}}\n</tool_call>\n",
        );
        assert_eq!(nl_normal, "");
        assert_eq!(nl_calls.len(), 1);

        // Chunk-split `<|im_end|>` inside prose keeps surrounding spaces intact.
        let mut space_stream = v2_tool_detector("qwen", &tools).unwrap();
        let mut out = String::new();
        for (i, chunk) in [
            "<tool_call>\n{\"name\":\"get_weather\",\"arguments\":{}}\n</tool_call>hello",
            " <|im_",
            "end|>world",
        ]
        .iter()
        .enumerate()
        {
            let (n, _) = space_stream.parse_stream(chunk, i == 2);
            out.push_str(&n);
        }
        assert_eq!(out, "hello world");

        // Pre-call `<|im_end|>` is untouched; cross-call `<|im_` + dropped call + `end|>`
        // never fuses; accepted call after dropped undeclared call keeps dense `tool_index: 0`.
        let (pre_normal, pre_calls) = qwen.parse_non_stream(
            "<|im_end|> before <tool_call>\n{\"name\":\"undeclared\",\"arguments\":{}}\n</tool_call><tool_call>\n{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\"}}\n</tool_call><|im_end|><|im_end|>",
        );
        assert_eq!(pre_normal, "<|im_end|> before ");
        assert_eq!(pre_calls.len(), 1);
        assert_eq!(pre_calls[0].tool_index, 0);

        for raw in [
            "<tool_call>\n{\"name\":\"get_weather\",\"arguments\":{}}\n</tool_call><|im_<tool_call>\n{\"name\":\"undeclared\",\"arguments\":{}}\n</tool_call>end|>",
            "<tool_call>\n{\"name\":\"get_weather\",\"arguments\":{}}\n</tool_call><|im_<tool_call>\nnot-json\n</tool_call>end|>",
        ] {
            let (cross_normal, cross_calls) = qwen.parse_non_stream(raw);
            assert_eq!(cross_calls.len(), 1, "{raw}");
            assert_eq!(cross_normal, "<|im_end|>", "{raw}");
        }
        let (bad_nl_normal, bad_nl_calls) =
            qwen.parse_non_stream("Intro <tool_call>\nnot-json\n</tool_call>\n");
        assert!(bad_nl_calls.is_empty());
        assert_eq!(bad_nl_normal, "Intro ");
    }
}
