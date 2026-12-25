use std::collections::HashMap;
use std::fs;
use std::path::Path;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use fancy_regex::Regex;
use serde::Deserialize;

use crate::error::InferError;

const DEFAULT_PRETOKENIZE_REGEX: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const QWEN4_BASE_VOCAB: usize = 248_044;
const QWEN4_RESERVED_SPECIALS: usize = 276;

const IM_START: &str = "<|im_start|>";
const IM_END: &str = "<|im_end|>";
const TOOL_CALL_O: &str = "<tool_call>";
const TOOL_CALL_C: &str = "</tool_call>";
const THINK_O: &str = "<think>";
const THINK_C: &str = "</think>";

pub use droska_infer_proto::tokenizer::{
    ChatMessage, ChatRole, ParsedAssistantResponse, ReasoningEffort, ToolCall,
};

#[derive(Deserialize)]
struct RawAddedToken {
    content: String,
}

#[derive(Deserialize)]
struct RawTokenizerConfig {
    #[serde(default)]
    pretokenize_regex: Option<String>,
    #[serde(default)]
    added_tokens_decoder: HashMap<String, RawAddedToken>,
}

/// Pure-Rust tiktoken BPE tokenizer and Qwen4 chat protocol encoder/parser.
pub struct Qwen4Tokenizer {
    encoder: HashMap<Vec<u8>, u32>,
    decoder: Vec<Vec<u8>>,
    special_encoder: HashMap<String, u32>,
    pat_regex: Regex,
    special_regex: Option<Regex>,
}

/// Encoded chat prompt along with cumulative token counts at the end of each input message.
pub struct EncodedChat {
    pub token_ids: Vec<u32>,
    /// `message_ends[k]` is the cumulative token count in `token_ids` immediately after
    /// rendering normalized input message `k` (including the prepended reasoning-effort + tools
    /// system block before index 0).
    pub message_ends: Vec<usize>,
}

struct Segment<'a> {
    text: String,
    allow_special: bool,
    _marker: std::marker::PhantomData<&'a str>,
}

impl Qwen4Tokenizer {
    /// Load `tiktoken.model` and `tokenizer_config.json` from a model snapshot directory.
    pub fn load(snapshot_dir: &Path) -> Result<Self, InferError> {
        let tiktoken_raw = fs::read_to_string(snapshot_dir.join("tiktoken.model"))?;
        let mut base_entries: Vec<(Vec<u8>, u32)> = Vec::new();
        for line in tiktoken_raw.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let (b64, rank_str) = trimmed.split_once(' ').ok_or_else(|| {
                InferError::Tokenizer(format!("malformed tiktoken.model line: {trimmed}"))
            })?;
            let bytes = BASE64
                .decode(b64)
                .map_err(|err| InferError::Tokenizer(format!("base64 decode error: {err}")))?;
            let rank: u32 = rank_str.parse().map_err(|err| {
                InferError::Tokenizer(format!("invalid BPE rank '{rank_str}': {err}"))
            })?;
            base_entries.push((bytes, rank));
        }

        const MAX_VOCAB_SIZE: usize = 1_048_576;
        let num_base = base_entries.len();
        let mut encoder = HashMap::with_capacity(num_base);
        let mut seen_ranks = vec![false; num_base];
        let mut max_id = num_base.saturating_sub(1);

        for &(ref bytes, rank) in &base_entries {
            if (rank as usize) >= num_base {
                return Err(InferError::Tokenizer(format!(
                    "non-contiguous base BPE rank {rank} >= {num_base}"
                )));
            }
            if seen_ranks[rank as usize] {
                return Err(InferError::Tokenizer(format!(
                    "duplicate base BPE rank {rank}"
                )));
            }
            seen_ranks[rank as usize] = true;
            if encoder.insert(bytes.clone(), rank).is_some() {
                return Err(InferError::Tokenizer(format!(
                    "duplicate base BPE byte sequence for rank {rank}"
                )));
            }
        }

        let tok_cfg_path = snapshot_dir.join("tokenizer_config.json");
        let tok_cfg: RawTokenizerConfig = if tok_cfg_path.is_file() {
            serde_json::from_str(&fs::read_to_string(&tok_cfg_path)?)?
        } else {
            RawTokenizerConfig {
                pretokenize_regex: None,
                added_tokens_decoder: HashMap::new(),
            }
        };

        let mut known_specials: HashMap<usize, String> = HashMap::new();
        for (id_str, tok) in tok_cfg.added_tokens_decoder {
            let id: usize = id_str.parse().map_err(|err| {
                InferError::Tokenizer(format!("invalid added_token id '{id_str}': {err}"))
            })?;
            if id >= MAX_VOCAB_SIZE {
                return Err(InferError::Tokenizer(format!(
                    "added_token id {id} exceeds max vocab size {MAX_VOCAB_SIZE}"
                )));
            }
            known_specials.insert(id, tok.content);
            if id > max_id {
                max_id = id;
            }
        }

        let vocab_size = if num_base == QWEN4_BASE_VOCAB {
            (num_base + QWEN4_RESERVED_SPECIALS).max(max_id + 1)
        } else {
            num_base.max(max_id + 1)
        };
        if vocab_size > MAX_VOCAB_SIZE {
            return Err(InferError::Tokenizer(format!(
                "computed vocab_size {vocab_size} exceeds max vocab size {MAX_VOCAB_SIZE}"
            )));
        }

        let mut decoder = vec![Vec::new(); vocab_size];
        for (bytes, rank) in base_entries {
            decoder[rank as usize] = bytes;
        }

        let mut special_encoder = HashMap::new();
        for (id, slot) in decoder.iter_mut().enumerate().take(vocab_size).skip(num_base) {
            let content = known_specials
                .remove(&id)
                .unwrap_or_else(|| format!("<|reserved_token_{id}|>"));
            *slot = content.as_bytes().to_vec();
            special_encoder.insert(content, id as u32);
        }
        for (id, content) in known_specials {
            decoder[id] = content.as_bytes().to_vec();
            special_encoder.insert(content, id as u32);
        }

        let pat_str = tok_cfg
            .pretokenize_regex
            .as_deref()
            .unwrap_or(DEFAULT_PRETOKENIZE_REGEX);
        let pat_regex = Regex::new(pat_str).map_err(|err| {
            InferError::Tokenizer(format!("failed to compile pretokenize regex: {err}"))
        })?;

        let special_regex = if special_encoder.is_empty() {
            None
        } else {
            let mut keys: Vec<&str> = special_encoder.keys().map(String::as_str).collect();
            keys.sort_unstable_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
            let pattern = keys
                .into_iter()
                .map(|k| fancy_regex::escape(k).into_owned())
                .collect::<Vec<_>>()
                .join("|");
            Some(Regex::new(&pattern).map_err(|err| {
                InferError::Tokenizer(format!("failed to compile special token regex: {err}"))
            })?)
        };

        Ok(Self {
            encoder,
            decoder,
            special_encoder,
            pat_regex,
            special_regex,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.decoder.len()
    }

    pub fn special_token_id(&self, token: &str) -> Option<u32> {
        self.special_encoder.get(token).copied()
    }

    /// Encode text into token IDs, optionally recognizing protocol control tokens.
    pub fn tokenize_segment(&self, text: &str, allow_special: bool) -> Result<Vec<u32>, InferError> {
        let mut out = Vec::new();
        if !allow_special {
            self.encode_ordinary_into(text, &mut out)?;
            return Ok(out);
        }
        let Some(re) = &self.special_regex else {
            self.encode_ordinary_into(text, &mut out)?;
            return Ok(out);
        };

        let mut last = 0usize;
        for matched in re.find_iter(text) {
            let m = matched.map_err(|err| InferError::Tokenizer(err.to_string()))?;
            if m.start() > last {
                self.encode_ordinary_into(&text[last..m.start()], &mut out)?;
            }
            let special_str = &text[m.start()..m.end()];
            let id = self.special_encoder[special_str];
            out.push(id);
            last = m.end();
        }
        if last < text.len() {
            self.encode_ordinary_into(&text[last..], &mut out)?;
        }
        Ok(out)
    }

    fn encode_ordinary_into(&self, text: &str, out: &mut Vec<u32>) -> Result<(), InferError> {
        for matched in self.pat_regex.find_iter(text) {
            let m = matched.map_err(|err| InferError::Tokenizer(err.to_string()))?;
            let piece = &text[m.start()..m.end()];
            let bytes = piece.as_bytes();
            if let Some(&id) = self.encoder.get(bytes) {
                out.push(id);
            } else {
                byte_pair_merge(bytes, &self.encoder, out)?;
            }
        }
        Ok(())
    }

    /// Decode a slice of token IDs into raw bytes.
    pub fn decode_bytes(&self, token_ids: &[u32]) -> Result<Vec<u8>, InferError> {
        let mut bytes = Vec::new();
        for &id in token_ids {
            let piece = self.decoder.get(id as usize).ok_or_else(|| {
                InferError::Tokenizer(format!("token ID {id} out of vocabulary range"))
            })?;
            bytes.extend_from_slice(piece);
        }
        Ok(bytes)
    }

    /// Decode a slice of token IDs into UTF-8 text (lossy on split multi-byte sequences).
    pub fn decode(&self, token_ids: &[u32]) -> Result<String, InferError> {
        let bytes = self.decode_bytes(token_ids)?;
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    /// Render a conversation and optional tool schemas into Qwen4 token IDs.
    pub fn encode_chat(
        &self,
        messages: &[ChatMessage],
        tools: &[serde_json::Value],
        add_generation_prompt: bool,
        reasoning_effort: ReasoningEffort,
        preserve_thinking: bool,
    ) -> Result<Vec<u32>, InferError> {
        Ok(self
            .encode_chat_with_boundaries(
                messages,
                tools,
                add_generation_prompt,
                reasoning_effort,
                preserve_thinking,
            )?
            .token_ids)
    }

    /// Render a conversation and optional tool schemas into Qwen4 token IDs, recording exact
    /// cumulative token offsets at the end of each input message.
    pub fn encode_chat_with_boundaries(
        &self,
        messages: &[ChatMessage],
        tools: &[serde_json::Value],
        add_generation_prompt: bool,
        reasoning_effort: ReasoningEffort,
        preserve_thinking: bool,
    ) -> Result<EncodedChat, InferError> {
        let mut msgs = normalize_messages(messages, preserve_thinking);
        let tools_norm = normalize_tools(tools)?;

        msgs.insert(
            0,
            ChatMessage::system(format!(
                "Reasoning effort is set to {}.",
                reasoning_effort.as_str()
            )),
        );

        let tools_target = if tools_norm.is_empty() { None } else { Some(0usize) };
        let mut segs: Vec<Segment<'_>> = Vec::new();
        let mut token_ids = Vec::new();
        let mut message_ends = Vec::with_capacity(messages.len());

        for (i, msg) in msgs.iter().enumerate() {
            segs.clear();
            match msg.role {
                ChatRole::System => {
                    let attached = if tools_target == Some(i) {
                        Some(tools_norm.as_slice())
                    } else {
                        None
                    };
                    render_system(&mut segs, msg, attached)?;
                }
                ChatRole::User => {
                    push_sp(&mut segs, format!("{IM_START}user\n"));
                    if let Some(content) = &msg.content {
                        push_dt(&mut segs, content.clone());
                    }
                    push_sp(&mut segs, format!("{IM_END}\n"));
                }
                ChatRole::Assistant => {
                    render_assistant(&mut segs, msg)?;
                }
                ChatRole::Tool => {
                    push_sp(&mut segs, format!("{IM_START}tool\n"));
                    if let Some(content) = &msg.content {
                        push_dt(&mut segs, content.clone());
                    }
                    push_sp(&mut segs, format!("\n{IM_END}\n"));
                }
            }
            for seg in &segs {
                token_ids.extend(self.tokenize_segment(&seg.text, seg.allow_special)?);
            }
            if i >= 1 {
                message_ends.push(token_ids.len());
            }
        }

        if add_generation_prompt {
            segs.clear();
            push_generation_prompt(&mut segs, reasoning_effort);
            for seg in &segs {
                token_ids.extend(self.tokenize_segment(&seg.text, seg.allow_special)?);
            }
        }

        Ok(EncodedChat {
            token_ids,
            message_ends,
        })
    }

    /// Encode only the incremental suffix appending one or more `tool` turns and assistant prompt after `<|im_end|>`.
    pub fn encode_tool_turns_suffix(
        &self,
        tool_outputs: &[&str],
        reasoning_effort: ReasoningEffort,
    ) -> Result<Vec<u32>, InferError> {
        if tool_outputs.is_empty() {
            return Err(InferError::InvalidConfig(
                "encode_tool_turns_suffix requires at least one tool output".into(),
            ));
        }
        let mut segs: Vec<Segment<'_>> = Vec::new();
        push_sp(&mut segs, "\n".to_string());
        for &tool_output in tool_outputs {
            push_sp(&mut segs, format!("{IM_START}tool\n"));
            push_dt(&mut segs, tool_output.to_string());
            push_sp(&mut segs, format!("\n{IM_END}\n"));
        }
        push_generation_prompt(&mut segs, reasoning_effort);
        self.tokenize_segments(&segs)
    }

    /// Encode only the incremental suffix appending a single `tool` turn and assistant prompt after `<|im_end|>`.
    pub fn encode_tool_turn_suffix(
        &self,
        tool_output: &str,
        reasoning_effort: ReasoningEffort,
    ) -> Result<Vec<u32>, InferError> {
        self.encode_tool_turns_suffix(&[tool_output], reasoning_effort)
    }

    /// Encode only the incremental suffix appending a single `user` turn and assistant prompt after `<|im_end|>`.
    pub fn encode_user_turn_suffix(
        &self,
        user_message: &str,
        reasoning_effort: ReasoningEffort,
    ) -> Result<Vec<u32>, InferError> {
        let mut segs: Vec<Segment<'_>> = Vec::new();
        push_sp(&mut segs, "\n".to_string());
        push_sp(&mut segs, format!("{IM_START}user\n"));
        push_dt(&mut segs, user_message.to_string());
        push_sp(&mut segs, format!("{IM_END}\n"));
        push_generation_prompt(&mut segs, reasoning_effort);
        self.tokenize_segments(&segs)
    }

    fn tokenize_segments(&self, segs: &[Segment<'_>]) -> Result<Vec<u32>, InferError> {
        let mut token_ids = Vec::new();
        for seg in segs {
            token_ids.extend(self.tokenize_segment(&seg.text, seg.allow_special)?);
        }
        Ok(token_ids)
    }

    /// Parse generated assistant tokens when the prompt pre-filled `<think>` (and `</think>` when Off).
    pub fn parse_generated_turn(
        &self,
        generated_ids: &[u32],
        reasoning_effort: ReasoningEffort,
    ) -> Result<ParsedAssistantResponse, InferError> {
        let full = self.prepend_think_prefix(generated_ids, reasoning_effort)?;
        self.parse_assistant_response_ids(&full)
    }

    /// Parse generated assistant tokens using tool schemas to preserve string-typed XML parameters verbatim.
    pub fn parse_generated_turn_with_tools(
        &self,
        generated_ids: &[u32],
        reasoning_effort: ReasoningEffort,
        tools: &[serde_json::Value],
    ) -> Result<ParsedAssistantResponse, InferError> {
        let full = self.prepend_think_prefix(generated_ids, reasoning_effort)?;
        self.parse_assistant_response_ids_with_tools(&full, tools)
    }

    fn prepend_think_prefix(
        &self,
        generated_ids: &[u32],
        reasoning_effort: ReasoningEffort,
    ) -> Result<Vec<u32>, InferError> {
        let think_o = self.special_token_id(THINK_O).ok_or_else(|| {
            InferError::Tokenizer(format!("missing protocol control token {THINK_O}"))
        })?;
        let mut full = Vec::with_capacity(generated_ids.len() + 2);
        full.push(think_o);
        if reasoning_effort == ReasoningEffort::Off {
            let think_c = self.special_token_id(THINK_C).ok_or_else(|| {
                InferError::Tokenizer(format!("missing protocol control token {THINK_C}"))
            })?;
            full.push(think_c);
        }
        full.extend_from_slice(generated_ids);
        Ok(full)
    }

    /// Parse generated assistant token IDs into reasoning text, content, and XML tool calls.
    pub fn parse_assistant_response_ids(
        &self,
        token_ids: &[u32],
    ) -> Result<ParsedAssistantResponse, InferError> {
        self.parse_assistant_response_ids_inner(token_ids, &[], true)
    }

    /// Parse generated assistant token IDs using tool schemas to preserve string-typed XML parameters verbatim.
    ///
    /// When `tools` is empty, `<tool_call>` blocks are not parsed and all post-`</think>` tokens are
    /// decoded directly as `content`.
    pub fn parse_assistant_response_ids_with_tools(
        &self,
        token_ids: &[u32],
        tools: &[serde_json::Value],
    ) -> Result<ParsedAssistantResponse, InferError> {
        self.parse_assistant_response_ids_inner(token_ids, tools, !tools.is_empty())
    }

    fn parse_assistant_response_ids_inner(
        &self,
        token_ids: &[u32],
        tools: &[serde_json::Value],
        parse_tool_calls: bool,
    ) -> Result<ParsedAssistantResponse, InferError> {
        let req_id = |tok: &str| {
            self.special_token_id(tok).ok_or_else(|| {
                InferError::Tokenizer(format!("missing protocol control token {tok}"))
            })
        };
        let think_o = req_id(THINK_O)?;
        let think_c = req_id(THINK_C)?;
        let tc_o = req_id(TOOL_CALL_O)?;
        let tc_c = req_id(TOOL_CALL_C)?;
        let im_end = req_id(IM_END)?;

        let ids = match token_ids.iter().position(|&id| id == im_end) {
            Some(end_idx) => &token_ids[..end_idx],
            None => token_ids,
        };

        let mut start = 0usize;
        let reasoning_content = if ids.first() == Some(&think_o) {
            let rel_close = ids[1..]
                .iter()
                .position(|&id| id == think_c)
                .ok_or_else(|| {
                    InferError::Tokenizer(format!("incomplete assistant block: missing {THINK_C}"))
                })?;
            let close = 1 + rel_close;
            let text = self.decode(&ids[1..close])?;
            start = close + 1;
            Some(text)
        } else {
            None
        };

        if !parse_tool_calls {
            let text = self.decode(&ids[start..])?;
            let content = if text.is_empty() { None } else { Some(text) };
            return Ok(ParsedAssistantResponse {
                reasoning_content,
                content,
                tool_calls: Vec::new(),
            });
        }

        let first_tc = ids[start..]
            .iter()
            .position(|&id| id == tc_o)
            .map_or(ids.len(), |rel| start + rel);
        let prefix = self.decode(&ids[start..first_tc])?;
        let mut content = if prefix.is_empty() { None } else { Some(prefix) };

        let mut tool_calls = Vec::new();
        let mut pos = first_tc;
        while pos < ids.len() {
            let rel_close = ids[pos + 1..]
                .iter()
                .position(|&id| id == tc_c)
                .ok_or_else(|| {
                    InferError::Tokenizer(format!(
                        "incomplete assistant block: missing {TOOL_CALL_C}"
                    ))
                })?;
            let close = pos + 1 + rel_close;
            let body = self.decode(&ids[pos + 1..close])?;
            tool_calls.push(parse_tool_call_body_with_tools(&body, tools)?);
            let gap_start = close + 1;
            let next_tc = ids[gap_start..]
                .iter()
                .position(|&id| id == tc_o)
                .map_or(ids.len(), |rel| gap_start + rel);
            if gap_start < next_tc {
                let gap = self.decode(&ids[gap_start..next_tc])?;
                let trimmed_gap = gap.trim();
                if !trimmed_gap.is_empty() {
                    match &mut content {
                        Some(existing) if !existing.trim().is_empty() => {
                            if !existing.ends_with('\n') {
                                existing.push('\n');
                            }
                            existing.push_str(trimmed_gap);
                        }
                        _ => {
                            content = Some(trimmed_gap.to_owned());
                        }
                    }
                }
            }
            pos = next_tc;
        }

        Ok(ParsedAssistantResponse {
            reasoning_content,
            content,
            tool_calls,
        })
    }
}

fn byte_pair_merge(
    bytes: &[u8],
    encoder: &HashMap<Vec<u8>, u32>,
    out: &mut Vec<u32>,
) -> Result<(), InferError> {
    if bytes.is_empty() {
        return Ok(());
    }
    if bytes.len() == 1 {
        let id = encoder.get(bytes).copied().ok_or_else(|| {
            InferError::Tokenizer(format!("byte {:?} missing from BPE vocab", bytes))
        })?;
        out.push(id);
        return Ok(());
    }

    let n = bytes.len();
    let mut start: Vec<usize> = (0..n).collect();
    let mut end: Vec<usize> = (1..=n).collect();
    let mut prev: Vec<usize> = (0..n)
        .map(|i| if i == 0 { usize::MAX } else { i - 1 })
        .collect();
    let mut next: Vec<usize> = (0..n)
        .map(|i| if i + 1 == n { usize::MAX } else { i + 1 })
        .collect();
    let mut alive = vec![true; n];

    let mut heap = std::collections::BinaryHeap::new();
    for i in 0..n - 1 {
        if let Some(&rank) = encoder.get(&bytes[start[i]..end[i + 1]]) {
            heap.push(std::cmp::Reverse((rank, start[i], i, i + 1, end[i + 1])));
        }
    }

    while let Some(std::cmp::Reverse((_rank, _left_start, left, right, right_end))) = heap.pop() {
        if !alive[left] || !alive[right] || next[left] != right || end[right] != right_end {
            continue;
        }
        end[left] = end[right];
        alive[right] = false;
        let after = next[right];
        next[left] = after;
        if after != usize::MAX {
            prev[after] = left;
        }
        let p = prev[left];
        if p != usize::MAX
            && let Some(&r) = encoder.get(&bytes[start[p]..end[left]])
        {
            heap.push(std::cmp::Reverse((r, start[p], p, left, end[left])));
        }
        if after != usize::MAX
            && let Some(&r) = encoder.get(&bytes[start[left]..end[after]])
        {
            heap.push(std::cmp::Reverse((r, start[left], left, after, end[after])));
        }
    }

    let _ = &mut start;
    let mut cur = 0usize;
    while cur != usize::MAX {
        let piece = &bytes[start[cur]..end[cur]];
        let id = encoder.get(piece).copied().ok_or_else(|| {
            InferError::Tokenizer(format!("byte sequence {:?} missing from BPE vocab", piece))
        })?;
        out.push(id);
        cur = next[cur];
    }
    Ok(())
}

fn push_generation_prompt(segs: &mut Vec<Segment<'_>>, reasoning_effort: ReasoningEffort) {
    push_sp(segs, format!("{IM_START}assistant\n"));
    push_sp(segs, THINK_O.to_string());
    if reasoning_effort == ReasoningEffort::Off {
        push_sp(segs, THINK_C.to_string());
    }
}

fn push_sp(segs: &mut Vec<Segment<'_>>, text: String) {
    if !text.is_empty() {
        segs.push(Segment {
            text,
            allow_special: true,
            _marker: std::marker::PhantomData,
        });
    }
}

fn push_dt(segs: &mut Vec<Segment<'_>>, text: String) {
    if !text.is_empty() {
        segs.push(Segment {
            text,
            allow_special: false,
            _marker: std::marker::PhantomData,
        });
    }
}

fn normalize_messages(messages: &[ChatMessage], preserve_thinking: bool) -> Vec<ChatMessage> {
    let mut msgs = messages.to_vec();
    if !preserve_thinking
        && let Some(last_user) = msgs.iter().rposition(|m| m.role == ChatRole::User)
    {
        for m in &mut msgs[..last_user] {
            if m.role == ChatRole::Assistant {
                m.reasoning_content = None;
            }
        }
    }
    reorder_tool_results(msgs)
}

fn reorder_tool_results(messages: Vec<ChatMessage>) -> Vec<ChatMessage> {
    let mut out = Vec::with_capacity(messages.len());
    let mut id_pos: HashMap<String, usize> = HashMap::new();
    let mut i = 0usize;

    while i < messages.len() {
        if messages[i].role == ChatRole::Assistant {
            id_pos.clear();
            for (pos, tc) in messages[i].tool_calls.iter().enumerate() {
                if let Some(id) = &tc.id {
                    id_pos.entry(id.clone()).or_insert(pos);
                }
            }
            out.push(messages[i].clone());
            i += 1;
            continue;
        }
        if messages[i].role != ChatRole::Tool {
            out.push(messages[i].clone());
            i += 1;
            continue;
        }

        let start = i;
        while i < messages.len() && messages[i].role == ChatRole::Tool {
            i += 1;
        }
        let run = &messages[start..i];
        let mut keyed: Vec<(usize, usize, ChatMessage)> = Vec::with_capacity(run.len());
        let mut unresolved = false;
        for (off, msg) in run.iter().enumerate() {
            match msg.tool_call_id.as_ref().and_then(|cid| id_pos.get(cid)) {
                Some(&pos) => keyed.push((pos, off, msg.clone())),
                None => {
                    unresolved = true;
                    break;
                }
            }
        }
        if unresolved {
            out.extend_from_slice(run);
        } else {
            keyed.sort_unstable_by_key(|&(pos, off, _)| (pos, off));
            out.extend(keyed.into_iter().map(|(_, _, m)| m));
        }
    }
    out
}

fn normalize_tools(tools: &[serde_json::Value]) -> Result<Vec<serde_json::Value>, InferError> {
    let mut out = Vec::with_capacity(tools.len());
    for t in tools {
        let obj = t.as_object().ok_or_else(|| {
            InferError::InvalidConfig("each tool schema must be a JSON object".into())
        })?;
        if obj.get("type").and_then(|v| v.as_str()) == Some("function") && obj.contains_key("function")
        {
            out.push(t.clone());
        } else if let Some(func) = obj.get("function") {
            out.push(serde_json::json!({ "type": "function", "function": func }));
        } else {
            out.push(serde_json::json!({ "type": "function", "function": t }));
        }
    }
    Ok(out)
}

fn write_python_json(val: &serde_json::Value, out: &mut String) -> Result<(), InferError> {
    match val {
        serde_json::Value::Array(arr) => {
            out.push('[');
            for (i, item) in arr.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_python_json(item, out)?;
            }
            out.push(']');
        }
        serde_json::Value::Object(map) => {
            out.push('{');
            for (i, (k, v)) in map.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                out.push_str(&serde_json::to_string(k)?);
                out.push_str(": ");
                write_python_json(v, out)?;
            }
            out.push('}');
        }
        scalar => {
            out.push_str(&serde_json::to_string(scalar)?);
        }
    }
    Ok(())
}

fn to_python_json_string(val: &serde_json::Value) -> Result<String, InferError> {
    let mut out = String::new();
    write_python_json(val, &mut out)?;
    Ok(out)
}

fn render_system(
    segs: &mut Vec<Segment<'_>>,
    msg: &ChatMessage,
    tools: Option<&[serde_json::Value]>,
) -> Result<(), InferError> {
    push_sp(segs, format!("{IM_START}{}\n", msg.role.as_str()));
    let has_content = msg.content.as_deref().is_some_and(|c| !c.is_empty());
    if let Some(content) = &msg.content {
        push_dt(segs, content.clone());
    }
    if let Some(tools_list) = tools
        && !tools_list.is_empty()
    {
        if has_content {
            push_sp(segs, "\n\n".to_string());
        }
        push_sp(
            segs,
            "# Tools\n\n\
             You may call one or more functions to assist with the user query.\n\n\
             You are provided with function signatures within <tools></tools> XML tags:\n\
             <tools>\n"
                .to_string(),
        );
        for t in tools_list {
            push_dt(segs, to_python_json_string(t)?);
            push_sp(segs, "\n".to_string());
        }
        push_sp(
            segs,
            "</tools>\n\nIf you choose to call a function, use exactly this format:\n".to_string(),
        );
        push_sp(segs, format!("{TOOL_CALL_O}\n"));
        push_dt(
            segs,
            "<function={function-name}>\n\
             <parameter={parameter-name}>\n\
             {parameter-value}\n\
             </parameter>\n\
             </function>\n"
                .to_string(),
        );
        push_sp(segs, TOOL_CALL_C.to_string());
    }
    push_sp(segs, format!("{IM_END}\n"));
    Ok(())
}

fn render_assistant(segs: &mut Vec<Segment<'_>>, msg: &ChatMessage) -> Result<(), InferError> {
    push_sp(segs, format!("{IM_START}assistant\n"));
    let reasoning = msg.reasoning_content.as_deref().unwrap_or("").trim();
    push_sp(segs, THINK_O.to_string());
    push_dt(segs, reasoning.to_string());
    push_sp(segs, THINK_C.to_string());

    if let Some(content) = &msg.content {
        let trimmed = content.trim();
        if !trimmed.is_empty() {
            push_dt(segs, trimmed.to_string());
        }
    }

    for tc in &msg.tool_calls {
        let mut body = format!("<function={}>\n", tc.name);
        if let Some(obj) = tc.arguments.as_object() {
            for (k, v) in obj {
                let val_str = match v.as_str() {
                    Some(s) => s.to_string(),
                    None => to_python_json_string(v)?,
                };
                body.push_str("<parameter=");
                body.push_str(k);
                body.push_str(">\n");
                body.push_str(&val_str);
                body.push_str("\n</parameter>\n");
            }
        }
        body.push_str("</function>\n");
        push_sp(segs, format!("{TOOL_CALL_O}\n"));
        push_dt(segs, body);
        push_sp(segs, TOOL_CALL_C.to_string());
    }

    push_sp(segs, IM_END.to_string());
    push_sp(segs, "\n".to_string());
    Ok(())
}

fn is_valid_xml_tool_ident(s: &str) -> bool {
    !s.is_empty()
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-' || b == b'.')
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ParamTypeKind {
    StringOnly,
    NullableString,
    JsonRequired,
    Unknown,
}

fn param_type_kind(
    tools: &[serde_json::Value],
    fn_name: &str,
    param_key: &str,
) -> ParamTypeKind {
    let Some(func) = tools.iter().find_map(|t| {
        let candidate = t.get("function").unwrap_or(t);
        (candidate.get("name").and_then(|v| v.as_str()) == Some(fn_name)).then_some(candidate)
    }) else {
        return ParamTypeKind::Unknown;
    };
    let Some(ty) = func
        .get("parameters")
        .and_then(|p| p.get("properties"))
        .and_then(|p| p.get(param_key))
        .and_then(|p| p.get("type"))
    else {
        return ParamTypeKind::Unknown;
    };
    match ty {
        serde_json::Value::String(s) if s == "string" => ParamTypeKind::StringOnly,
        serde_json::Value::String(s)
            if matches!(
                s.as_str(),
                "array" | "object" | "boolean" | "integer" | "number" | "null"
            ) =>
        {
            ParamTypeKind::JsonRequired
        }
        serde_json::Value::Array(arr) if !arr.is_empty() => {
            let strs: Vec<&str> = arr.iter().filter_map(|v| v.as_str()).collect();
            if strs.len() != arr.len() {
                return ParamTypeKind::Unknown;
            }
            if strs == ["string"] {
                ParamTypeKind::StringOnly
            } else if strs.len() == 2 && strs.contains(&"string") && strs.contains(&"null") {
                ParamTypeKind::NullableString
            } else if !strs.contains(&"string") {
                ParamTypeKind::JsonRequired
            } else {
                ParamTypeKind::Unknown
            }
        }
        _ => ParamTypeKind::Unknown,
    }
}

#[cfg(test)]
fn parse_tool_call_body(raw_inner: &str) -> Result<ToolCall, InferError> {
    parse_tool_call_body_with_tools(raw_inner, &[])
}

fn parse_tool_call_body_with_tools(
    raw_inner: &str,
    tools: &[serde_json::Value],
) -> Result<ToolCall, InferError> {
    let trimmed = raw_inner.strip_prefix('\n').or_else(|| raw_inner.strip_prefix("\r\n")).unwrap_or(raw_inner);
    let rest = trimmed.strip_prefix("<function=").ok_or_else(|| {
        InferError::Tokenizer(format!("malformed tool call (missing <function=): {raw_inner:?}"))
    })?;
    let name_end = rest.find('>').ok_or_else(|| {
        InferError::Tokenizer(format!("malformed tool call function tag: {raw_inner:?}"))
    })?;
    let name = rest[..name_end].to_string();
    if !is_valid_xml_tool_ident(&name) {
        return Err(InferError::Tokenizer(format!(
            "invalid tool name in <function=...>: {name:?} (put arguments in <parameter=KEY>...</parameter> tags)"
        )));
    }
    let after_header = &rest[name_end + 1..];
    let after_nl = after_header
        .strip_prefix("\r\n")
        .or_else(|| after_header.strip_prefix('\n'))
        .unwrap_or(after_header);
    let body = after_nl
        .strip_suffix("</function>\r\n")
        .or_else(|| after_nl.strip_suffix("</function>\n"))
        .or_else(|| after_nl.strip_suffix("</function>"))
        .ok_or_else(|| {
            InferError::Tokenizer(format!("malformed tool call (missing </function>): {raw_inner:?}"))
        })?;

    let mut args = serde_json::Map::new();
    let mut cursor = body;
    while let Some(param_start) = cursor.find("<parameter=") {
        let between = &cursor[..param_start];
        if !between.trim().is_empty() {
            let snippet: String = between.trim().chars().take(80).collect();
            return Err(InferError::Tokenizer(format!(
                "unexpected content outside <parameter=...> in <function={name}>: {snippet:?} (use <parameter=KEY>\\nVALUE\\n</parameter> tags)"
            )));
        }
        let after_tag = &cursor[param_start + "<parameter=".len()..];
        let key_end = after_tag.find('>').ok_or_else(|| {
            InferError::Tokenizer(format!("malformed parameter tag in tool call: {body:?}"))
        })?;
        let key = after_tag[..key_end].to_string();
        if !is_valid_xml_tool_ident(&key) {
            return Err(InferError::Tokenizer(format!(
                "invalid parameter name in <parameter=...>: {key:?}"
            )));
        }
        let after_key = &after_tag[key_end + 1..];
        let val_start = after_key
            .strip_prefix("\r\n")
            .or_else(|| after_key.strip_prefix('\n'))
            .unwrap_or(after_key);
        let close_idx = val_start.find("</parameter>").ok_or_else(|| {
            InferError::Tokenizer(format!("unclosed <parameter={key}> in tool call"))
        })?;
        let raw_slice = &val_start[..close_idx];
        let raw_val = raw_slice
            .strip_suffix("\r\n")
            .or_else(|| raw_slice.strip_suffix('\n'))
            .unwrap_or(raw_slice);
        let parsed = match param_type_kind(tools, &name, &key) {
            ParamTypeKind::StringOnly => serde_json::Value::String(raw_val.to_string()),
            ParamTypeKind::NullableString => {
                if raw_val == "null" {
                    serde_json::Value::Null
                } else {
                    serde_json::Value::String(raw_val.to_string())
                }
            }
            ParamTypeKind::JsonRequired => {
                serde_json::from_str::<serde_json::Value>(raw_val).map_err(|err| {
                    InferError::Tokenizer(format!(
                        "invalid JSON for parameter '{key}' in <function={name}>: {err}"
                    ))
                })?
            }
            ParamTypeKind::Unknown => serde_json::from_str::<serde_json::Value>(raw_val)
                .unwrap_or_else(|_| serde_json::Value::String(raw_val.to_string())),
        };
        args.insert(key, parsed);
        cursor = &val_start[close_idx + "</parameter>".len()..];
    }
    if !cursor.trim().is_empty() {
        let snippet: String = cursor.trim().chars().take(80).collect();
        return Err(InferError::Tokenizer(format!(
            "unexpected content outside <parameter=...> in <function={name}>: {snippet:?} (use <parameter=KEY>\\nVALUE\\n</parameter> tags)"
        )));
    }

    Ok(ToolCall {
        id: None,
        name,
        arguments: serde_json::Value::Object(args),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DEFAULT_MODEL_REPO, resolve_hf_snapshot};
    use std::path::PathBuf;

    fn make_temp_dir(label: &str) -> PathBuf {
        let mut rnd = [0u8; 4];
        getrandom::fill(&mut rnd).unwrap();
        let dir = std::env::temp_dir().join(format!(
            "droska_tok_test_{label}_{}",
            u32::from_le_bytes(rnd)
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn synthetic_bpe_special_chat_and_tool_parse() {
        let dir = make_temp_dir("synth");
        let mut lines = Vec::new();
        for b in 0u8..=255 {
            lines.push(format!("{} {b}", BASE64.encode([b])));
        }
        // Multi-byte merge tokens
        let merges = [
            b"Reasoning effort is set to high.".as_slice(),
            b"Reasoning effort is set to low.".as_slice(),
            b"Reasoning effort is set to off.".as_slice(),
            b"system".as_slice(),
            b"user".as_slice(),
            b"assistant".as_slice(),
            b"tool".as_slice(),
            b"hi".as_slice(),
        ];
        for (i, m) in merges.iter().enumerate() {
            lines.push(format!("{} {}", BASE64.encode(m), 256 + i));
        }
        fs::write(dir.join("tiktoken.model"), lines.join("\r\n")).unwrap();

        let specials = [
            (264, "<|endoftext|>"),
            (265, "<|im_start|>"),
            (266, "<|im_end|>"),
            (267, "<tool_call>"),
            (268, "</tool_call>"),
            (269, "<think>"),
            (270, "</think>"),
        ];
        let mut atd = serde_json::Map::new();
        for (id, text) in specials {
            atd.insert(id.to_string(), serde_json::json!({ "content": text }));
        }
        fs::write(
            dir.join("tokenizer_config.json"),
            serde_json::json!({ "added_tokens_decoder": atd }).to_string(),
        )
        .unwrap();

        let tok = Qwen4Tokenizer::load(&dir).unwrap();
        assert_eq!(tok.vocab_size(), 271);

        // User data cannot inject control tokens
        let injected = tok.tokenize_segment("<think>", false).unwrap();
        assert!(!injected.contains(&269));
        assert_eq!(tok.tokenize_segment("<think>", true).unwrap(), vec![269]);

        // Chat encoding with reasoning off pre-fills <think></think>
        let off_ids = tok
            .encode_chat(
                &[ChatMessage::user("hi <think>")],
                &[],
                true,
                ReasoningEffort::Off,
                true,
            )
            .unwrap();
        assert!(off_ids.ends_with(&[265, 261, b'\n' as u32, 269, 270]));
        assert_eq!(off_ids.iter().filter(|&&id| id == 269).count(), 1);

        // Parse assistant response containing reasoning, content, and XML tool call
        let mut resp_ids = vec![269];
        resp_ids.extend(tok.tokenize_segment("plan step", false).unwrap());
        resp_ids.push(270);
        resp_ids.extend(tok.tokenize_segment("calling", false).unwrap());
        resp_ids.push(267);
        resp_ids.extend(
            tok.tokenize_segment(
                "\n<function=read>\n<parameter=limit>\n42\n</parameter>\n<parameter=path>\nsrc/main.rs\n</parameter>\n</function>\n",
                false,
            )
            .unwrap(),
        );
        resp_ids.push(268);
        resp_ids.push(266);

        let parsed = tok.parse_assistant_response_ids(&resp_ids).unwrap();
        assert_eq!(parsed.reasoning_content.as_deref(), Some("plan step"));
        assert_eq!(parsed.content.as_deref(), Some("calling"));
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].name, "read");
        assert_eq!(parsed.tool_calls[0].arguments["limit"], serde_json::json!(42));
        assert_eq!(
            parsed.tool_calls[0].arguments["path"],
            serde_json::json!("src/main.rs")
        );

        // Incremental tool-turn suffix matches full multi-turn encode_chat token-for-token
        let tool_schema = serde_json::json!({
            "type": "function",
            "function": {
                "name": "bash",
                "parameters": { "type": "object" }
            }
        });
        let sys = ChatMessage::system("Sys prompt.");
        let usr = ChatMessage::user("Action: do x");
        let tool_out = "{\"exit_code\":0}";

        for effort in [ReasoningEffort::Low, ReasoningEffort::Off] {
            let prefix = tok
                .encode_chat(
                    &[sys.clone(), usr.clone()],
                    std::slice::from_ref(&tool_schema),
                    true,
                    effort,
                    true,
                )
                .unwrap();

            let mut gen_ids = Vec::new();
            if effort != ReasoningEffort::Off {
                gen_ids.extend(tok.tokenize_segment("think", false).unwrap());
                gen_ids.push(270); // </think>
            }
            gen_ids.push(267); // <tool_call>
            gen_ids.extend(
                tok.tokenize_segment("\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n", false)
                    .unwrap(),
            );
            gen_ids.push(268); // </tool_call>

            let suffix = tok.encode_tool_turn_suffix(tool_out, effort).unwrap();
            let mut incremental = Vec::new();
            incremental.extend_from_slice(&prefix);
            incremental.extend_from_slice(&gen_ids);
            incremental.push(266); // <|im_end|>
            incremental.extend_from_slice(&suffix);

            let asst_msg = ChatMessage {
                role: ChatRole::Assistant,
                content: None,
                reasoning_content: (effort != ReasoningEffort::Off).then(|| "think".to_owned()),
                tool_calls: vec![ToolCall {
                    id: None,
                    name: "bash".to_owned(),
                    arguments: serde_json::json!({ "command": "ls" }),
                }],
                tool_call_id: None,
            };
            let tool_msg = ChatMessage {
                role: ChatRole::Tool,
                content: Some(tool_out.to_owned()),
                reasoning_content: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
            };
            let full = tok
                .encode_chat(
                    &[sys.clone(), usr.clone(), asst_msg.clone(), tool_msg],
                    std::slice::from_ref(&tool_schema),
                    true,
                    effort,
                    true,
                )
                .unwrap();
            assert_eq!(incremental, full, "suffix mismatch for {effort:?}");

            // Multi-tool suffix matches two consecutive ChatRole::Tool messages token-for-token
            let tool_out_2 = "{\"exit_code\":1}";
            let multi_suffix = tok
                .encode_tool_turns_suffix(&[tool_out, tool_out_2], effort)
                .unwrap();
            let mut inc_multi = Vec::new();
            inc_multi.extend_from_slice(&prefix);
            inc_multi.extend_from_slice(&gen_ids);
            inc_multi.push(266);
            inc_multi.extend_from_slice(&multi_suffix);

            let full_multi = tok
                .encode_chat(
                    &[
                        sys.clone(),
                        usr.clone(),
                        asst_msg,
                        ChatMessage {
                            role: ChatRole::Tool,
                            content: Some(tool_out.to_owned()),
                            reasoning_content: None,
                            tool_calls: Vec::new(),
                            tool_call_id: None,
                        },
                        ChatMessage {
                            role: ChatRole::Tool,
                            content: Some(tool_out_2.to_owned()),
                            reasoning_content: None,
                            tool_calls: Vec::new(),
                            tool_call_id: None,
                        },
                    ],
                    std::slice::from_ref(&tool_schema),
                    true,
                    effort,
                    true,
                )
                .unwrap();
            assert_eq!(inc_multi, full_multi, "multi-tool suffix mismatch for {effort:?}");

            let parsed_turn = tok.parse_generated_turn(&gen_ids, effort).unwrap();
            assert_eq!(parsed_turn.tool_calls.len(), 1);
            assert_eq!(parsed_turn.tool_calls[0].name, "bash");
            assert_eq!(parsed_turn.tool_calls[0].arguments["command"], "ls");
        }
        assert!(
            tok.encode_tool_turns_suffix(&[], ReasoningEffort::Low)
                .is_err()
        );

        for effort in [
            ReasoningEffort::Off,
            ReasoningEffort::Low,
            ReasoningEffort::High,
        ] {
            let sys = ChatMessage::system("sys");
            let usr = ChatMessage::user("hello");
            let asst = ChatMessage {
                role: ChatRole::Assistant,
                content: Some("thinking".to_owned()),
                reasoning_content: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
            };
            let nudge = "Emit a tool call.";
            let mut inc = tok
                .encode_chat(
                    &[sys.clone(), usr.clone(), asst.clone()],
                    &[],
                    false,
                    effort,
                    false,
                )
                .unwrap();
            // Simulate generate_turn stopping on <|im_end|> without the trailing '\n'.
            assert_eq!(inc.pop(), tok.tokenize_segment("\n", false).unwrap().pop());
            let suffix = tok.encode_user_turn_suffix(nudge, effort).unwrap();
            inc.extend_from_slice(&suffix);

            let full = tok
                .encode_chat(
                    &[sys, usr, asst, ChatMessage::user(nudge)],
                    &[],
                    true,
                    effort,
                    true,
                )
                .unwrap();
            assert_eq!(inc, full, "user-turn suffix mismatch for {effort:?}");
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    #[ignore]
    fn real_qwen4_tokenizer_matches_reference() {
        let snap = resolve_hf_snapshot(DEFAULT_MODEL_REPO).unwrap();
        let tok = Qwen4Tokenizer::load(&snap).unwrap();
        assert_eq!(tok.vocab_size(), 248_320);
        assert_eq!(tok.special_token_id("<|im_end|>"), Some(248_046));
        assert_eq!(tok.special_token_id("<|endoftext|>"), Some(248_044));

        assert_eq!(
            tok.tokenize_segment("The capital of France is", false).unwrap(),
            vec![760, 6511, 314, 9338, 369]
        );
        assert_eq!(
            tok.tokenize_segment("Hello, world! 12345 <think>", false)
                .unwrap(),
            vec![9419, 11, 1814, 0, 220, 16, 17, 18, 19, 20, 361, 26003, 29]
        );
        assert_eq!(
            tok.tokenize_segment("Hello, world! 12345 <think>", true)
                .unwrap(),
            vec![9419, 11, 1814, 0, 220, 16, 17, 18, 19, 20, 220, 248068]
        );
        assert_eq!(
            tok.tokenize_segment("fn main() {\n    println!(\"hi\");\n}\n", false)
                .unwrap(),
            vec![8556, 1822, 363, 313, 198, 262, 13356, 16715, 5834, 4876, 198, 92, 198]
        );
        assert_eq!(
            tok.encode_chat(
                &[ChatMessage::user(
                    "Write a Python function to merge two sorted linked lists. <think>"
                )],
                &[],
                true,
                ReasoningEffort::High,
                true,
            )
            .unwrap(),
            vec![
                248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198,
                248045, 846, 198, 7734, 264, 12654, 709, 310, 10562, 1330, 10300, 10278,
                11140, 13, 361, 26003, 29, 248046, 198, 248045, 74455, 198, 248068
            ]
        );
        assert_eq!(
            tok.encode_chat(
                &[ChatMessage::user("What is 2 + 2?")],
                &[],
                true,
                ReasoningEffort::Off,
                true,
            )
            .unwrap(),
            vec![
                248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 974, 13, 248046, 198,
                248045, 846, 198, 3710, 369, 220, 17, 478, 220, 17, 30, 248046, 198,
                248045, 74455, 198, 248068, 248069
            ]
        );
    }

    #[test]
    fn parse_tool_call_body_picks_earliest_lf_or_crlf_parameter_close() {
        let body = "<function=edit>\n<parameter=a>\nv1\n</parameter>\n<parameter=b>\nv2\r\n</parameter>\n</function>\n";
        let tc = parse_tool_call_body(body).unwrap();
        assert_eq!(tc.name, "edit");
        assert_eq!(tc.arguments["a"], "v1");
        assert_eq!(tc.arguments["b"], "v2");
    }

    #[test]
    fn load_rejects_duplicate_bpe_rank_and_oversized_added_token_id() {
        let mut rnd = [0u8; 4];
        getrandom::fill(&mut rnd).unwrap();
        let dir = std::env::temp_dir().join(format!(
            "droska_tok_val_{}",
            u32::from_le_bytes(rnd)
        ));
        fs::create_dir_all(&dir).unwrap();

        let a = BASE64.encode(b"a");
        let b = BASE64.encode(b"b");
        fs::write(dir.join("tiktoken.model"), format!("{a} 0\n{b} 0\n")).unwrap();
        assert!(matches!(
            Qwen4Tokenizer::load(&dir),
            Err(InferError::Tokenizer(_))
        ));

        fs::write(dir.join("tiktoken.model"), format!("{a} 0\n{b} 1\n")).unwrap();
        fs::write(
            dir.join("tokenizer_config.json"),
            serde_json::json!({
                "added_tokens_decoder": {
                    "2000000": { "content": "<|boom|>" }
                }
            })
            .to_string(),
        )
        .unwrap();
        assert!(matches!(
            Qwen4Tokenizer::load(&dir),
            Err(InferError::Tokenizer(_))
        ));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn byte_pair_merge_matches_naive_on_long_repetitive_input() {
        let mut encoder = HashMap::new();
        encoder.insert(b"a".to_vec(), 0);
        encoder.insert(b"b".to_vec(), 1);
        encoder.insert(b"ab".to_vec(), 2);
        encoder.insert(b"ba".to_vec(), 3);
        encoder.insert(b"aba".to_vec(), 4);
        encoder.insert(b"abab".to_vec(), 5);
        encoder.insert(b"ababab".to_vec(), 6);

        let input = "ab".repeat(512);
        let bytes = input.as_bytes();

        let mut fast = Vec::new();
        byte_pair_merge(bytes, &encoder, &mut fast).unwrap();

        let mut cuts: Vec<usize> = (0..=bytes.len()).collect();
        while cuts.len() > 2 {
            let mut best_rank = u32::MAX;
            let mut best_idx = None;
            for i in 0..cuts.len() - 2 {
                if let Some(&rank) = encoder.get(&bytes[cuts[i]..cuts[i + 2]])
                    && rank < best_rank
                {
                    best_rank = rank;
                    best_idx = Some(i);
                }
            }
            match best_idx {
                Some(i) => {
                    cuts.remove(i + 1);
                }
                None => break,
            }
        }
        let naive: Vec<u32> = (0..cuts.len() - 1)
            .map(|i| encoder[&bytes[cuts[i]..cuts[i + 1]]])
            .collect();
        assert_eq!(fast, naive);
    }

    #[test]
    fn parse_tool_call_body_accepts_optional_parameter_newlines() {
        let standard = "<function=read_file>\n<parameter=path>\n/foo\n</parameter>\n</function>\n";
        let inline_start = "<function=read_file>\n<parameter=path>/foo\n</parameter>\n</function>\n";
        let fully_inline = "<function=read_file><parameter=path>/foo</parameter></function>";
        for raw in [standard, inline_start, fully_inline] {
            let tc = parse_tool_call_body(raw).unwrap();
            assert_eq!(tc.name, "read_file");
            assert_eq!(tc.arguments, serde_json::json!({ "path": "/foo" }));
        }

        let multiline = "<function=edit_file>\n<parameter=new_text>line1\nline2\n</parameter>\n</function>\n";
        let tc = parse_tool_call_body(multiline).unwrap();
        assert_eq!(tc.name, "edit_file");
        assert_eq!(tc.arguments, serde_json::json!({ "new_text": "line1\nline2" }));
    }

    #[test]
    fn parse_tool_call_body_rejects_invalid_function_and_parameter_names() {
        let html_attrs = "<function=ticket__edit_file ticket_subject=\"foo\" path=\"a.py\">\n</function>";
        assert!(matches!(
            parse_tool_call_body(html_attrs),
            Err(InferError::Tokenizer(_))
        ));

        let json_in_fn = "<function=list_dir({\"path\": \"/tmp\"})>\n</function>";
        assert!(matches!(
            parse_tool_call_body(json_in_fn),
            Err(InferError::Tokenizer(_))
        ));

        let bad_param = "<function=list_dir>\n<parameter=show_hidden-false</parameter>>\n</function>";
        assert!(matches!(
            parse_tool_call_body(bad_param),
            Err(InferError::Tokenizer(_))
        ));

        let valid = "<function=rust__rename_symbol>\n<parameter=my-param.v1>\n42\n</parameter>\n</function>";
        let tc = parse_tool_call_body(valid).unwrap();
        assert_eq!(tc.name, "rust__rename_symbol");
        assert_eq!(tc.arguments, serde_json::json!({ "my-param.v1": 42 }));

        let raw_json_body = "<function=ticket__edit_file>\n{\"ticket_subject\": \"x\"}\n</function>";
        assert!(matches!(
            parse_tool_call_body(raw_json_body),
            Err(InferError::Tokenizer(_))
        ));

        let stray_after = "<function=ticket__edit_file>\n<parameter=path>a.py</parameter>\nrationale>\nhi\n</parameter>\n</function>";
        assert!(matches!(
            parse_tool_call_body(stray_after),
            Err(InferError::Tokenizer(_))
        ));

        let stray_before = "<function=ticket__edit_file>\n<path>a.py</path><parameter=a>1</parameter>\n</function>";
        assert!(matches!(
            parse_tool_call_body(stray_before),
            Err(InferError::Tokenizer(_))
        ));

        let zero_arg = "<function=ping>\n</function>";
        let tc_zero = parse_tool_call_body(zero_arg).unwrap();
        assert_eq!(tc_zero.name, "ping");
        assert_eq!(tc_zero.arguments, serde_json::json!({}));
    }

    #[test]
    fn parse_tool_call_body_with_tools_preserves_raw_string_parameters() {
        let tools = vec![serde_json::json!({
            "type": "function",
            "function": {
                "name": "ticket__edit_file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "ticket_subject": { "type": "string" },
                        "old_text": { "type": "string" },
                        "new_text": { "type": "string" },
                        "replace_all": { "type": "boolean" },
                        "count": { "type": "integer" },
                        "note": { "type": ["string", "null"] }
                    }
                }
            }
        })];

        let multiline = "<function=ticket__edit_file>\n\
            <parameter=ticket_subject>\nImplement has_close_elements\n</parameter>\n\
            <parameter=old_text>\n    \"\"\"Docstring\"\"\"\n    pass\n</parameter>\n\
            <parameter=new_text>\n    \"\"\"Docstring\"\"\"\n    return False\n</parameter>\n\
            <parameter=replace_all>\nfalse\n</parameter>\n\
            <parameter=count>\n3\n</parameter>\n\
            <parameter=note>\nnull\n</parameter>\n\
            </function>\n";
        let tc = parse_tool_call_body_with_tools(multiline, &tools).unwrap();
        assert_eq!(tc.name, "ticket__edit_file");
        assert_eq!(tc.arguments["ticket_subject"], serde_json::json!("Implement has_close_elements"));
        assert_eq!(
            tc.arguments["old_text"],
            serde_json::json!("    \"\"\"Docstring\"\"\"\n    pass")
        );
        assert_eq!(
            tc.arguments["new_text"],
            serde_json::json!("    \"\"\"Docstring\"\"\"\n    return False")
        );
        assert_eq!(tc.arguments["replace_all"], serde_json::json!(false));
        assert_eq!(tc.arguments["count"], serde_json::json!(3));
        assert_eq!(tc.arguments["note"], serde_json::Value::Null);

        for raw_json_like in ["\"hello\"", "{}", "[]", "true", "42"] {
            let xml = format!(
                "<function=ticket__edit_file>\n<parameter=old_text>\n{raw_json_like}\n</parameter>\n<parameter=note>\n{raw_json_like}\n</parameter>\n</function>"
            );
            let parsed = parse_tool_call_body_with_tools(&xml, &tools).unwrap();
            assert_eq!(parsed.arguments["old_text"], serde_json::Value::String(raw_json_like.to_owned()));
            assert_eq!(parsed.arguments["note"], serde_json::Value::String(raw_json_like.to_owned()));
        }
    }

    #[test]
    fn parse_tool_call_body_with_tools_rejects_invalid_json_for_non_string_parameters() {
        let tools = vec![serde_json::json!({
            "type": "function",
            "function": {
                "name": "demo_tool",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "items": { "type": "array" },
                        "flag": { "type": "boolean" },
                        "limit": { "type": ["integer", "null"] }
                    }
                }
            }
        })];

        let bad_array = "<function=demo_tool>\n<parameter=items>\n[{\"description\": \"foo.\")}]\n</parameter>\n</function>";
        let Err(InferError::Tokenizer(msg)) = parse_tool_call_body_with_tools(bad_array, &tools)
        else {
            panic!("expected tokenizer error for malformed array JSON");
        };
        assert!(msg.contains("invalid JSON for parameter"), "got: {msg}");
        assert!(msg.contains("items"), "got: {msg}");

        let bad_bool = "<function=demo_tool>\n<parameter=flag>\ntru\n</parameter>\n</function>";
        assert!(matches!(
            parse_tool_call_body_with_tools(bad_bool, &tools),
            Err(InferError::Tokenizer(_))
        ));

        let bad_int = "<function=demo_tool>\n<parameter=limit>\nabc\n</parameter>\n</function>";
        assert!(matches!(
            parse_tool_call_body_with_tools(bad_int, &tools),
            Err(InferError::Tokenizer(_))
        ));

        let valid_nullable = "<function=demo_tool>\n<parameter=limit>\n42\n</parameter>\n</function>";
        assert_eq!(
            parse_tool_call_body_with_tools(valid_nullable, &tools)
                .unwrap()
                .arguments["limit"],
            serde_json::json!(42)
        );
        let valid_null = "<function=demo_tool>\n<parameter=limit>\nnull\n</parameter>\n</function>";
        assert_eq!(
            parse_tool_call_body_with_tools(valid_null, &tools)
                .unwrap()
                .arguments["limit"],
            serde_json::Value::Null
        );

        let unknown_param = "<function=demo_tool>\n<parameter=extra>\nnot-json\n</parameter>\n</function>";
        assert_eq!(
            parse_tool_call_body_with_tools(unknown_param, &tools)
                .unwrap()
                .arguments["extra"],
            serde_json::Value::String("not-json".to_owned())
        );
    }

    #[test]
    fn to_python_json_string_matches_python_json_dumps_spacing() {
        let val = serde_json::json!({
            "a": [1, true, null, "hi"],
            "b": { "nested": "x", "num": 3 }
        });
        assert_eq!(
            to_python_json_string(&val).unwrap(),
            r#"{"a": [1, true, null, "hi"], "b": {"nested": "x", "num": 3}}"#
        );
    }

    fn load_minimal_test_tokenizer(label: &str) -> (PathBuf, Qwen4Tokenizer) {
        let dir = make_temp_dir(label);
        let mut lines = Vec::new();
        for b in 0u8..=255 {
            lines.push(format!("{} {b}", BASE64.encode([b])));
        }
        fs::write(dir.join("tiktoken.model"), lines.join("\n")).unwrap();
        fs::write(
            dir.join("tokenizer_config.json"),
            serde_json::json!({
                "added_tokens_decoder": {
                    "256": { "content": "<|endoftext|>" },
                    "257": { "content": "<|im_start|>" },
                    "258": { "content": "<|im_end|>" },
                    "259": { "content": "<tool_call>" },
                    "260": { "content": "</tool_call>" },
                    "261": { "content": "<think>" },
                    "262": { "content": "</think>" }
                }
            })
            .to_string(),
        )
        .unwrap();
        let tok = Qwen4Tokenizer::load(&dir).unwrap();
        (dir, tok)
    }

    #[test]
    fn parse_with_empty_tools_treats_tool_call_tokens_as_literal_content() {
        let (dir, tok) = load_minimal_test_tokenizer("empty_tools_literal");
        let think_o = tok.special_token_id("<think>").unwrap();
        let think_c = tok.special_token_id("</think>").unwrap();
        let tc_o = tok.special_token_id("<tool_call>").unwrap();
        let tc_c = tok.special_token_id("</tool_call>").unwrap();
        let im_end = tok.special_token_id("<|im_end|>").unwrap();

        // Unclosed <tool_call> token in prose when tools is empty must NOT fail
        let mut ids = vec![think_o];
        ids.extend(tok.tokenize_segment("explaining syntax", false).unwrap());
        ids.push(think_c);
        ids.extend(tok.tokenize_segment("Use ", false).unwrap());
        ids.push(tc_o);
        ids.extend(tok.tokenize_segment(" to invoke tools.", false).unwrap());
        ids.push(im_end);

        let parsed = tok.parse_assistant_response_ids_with_tools(&ids, &[]).unwrap();
        assert_eq!(parsed.reasoning_content.as_deref(), Some("explaining syntax"));
        assert_eq!(parsed.content.as_deref(), Some("Use <tool_call> to invoke tools."));
        assert!(parsed.tool_calls.is_empty());

        // Even a complete <tool_call>...</tool_call> block stays literal content when tools is empty
        let mut complete = vec![think_o, think_c];
        complete.push(tc_o);
        complete.extend(tok.tokenize_segment("\n<function=ping></function>\n", false).unwrap());
        complete.push(tc_c);
        complete.push(im_end);

        let parsed2 = tok
            .parse_assistant_response_ids_with_tools(&complete, &[])
            .unwrap();
        assert!(parsed2.tool_calls.is_empty());
        assert_eq!(
            parsed2.content.as_deref(),
            Some("<tool_call>\n<function=ping></function>\n</tool_call>")
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn parse_with_tools_collects_trailing_text_and_still_rejects_malformed_blocks() {
        let (dir, tok) = load_minimal_test_tokenizer("trailing_text");
        let think_o = tok.special_token_id("<think>").unwrap();
        let think_c = tok.special_token_id("</think>").unwrap();
        let tc_o = tok.special_token_id("<tool_call>").unwrap();
        let tc_c = tok.special_token_id("</tool_call>").unwrap();
        let im_end = tok.special_token_id("<|im_end|>").unwrap();

        let tools = vec![serde_json::json!({
            "type": "function",
            "function": {
                "name": "read_file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string" },
                        "limit": { "type": "integer" }
                    }
                }
            }
        })];

        // Valid tool call + trailing non-whitespace text (no prefix)
        let mut ids = vec![think_o];
        ids.extend(tok.tokenize_segment("plan", false).unwrap());
        ids.push(think_c);
        ids.push(tc_o);
        ids.extend(
            tok.tokenize_segment("\n<function=read_file>\n<parameter=path>\na.rs\n</parameter>\n</function>\n", false)
                .unwrap(),
        );
        ids.push(tc_c);
        ids.extend(tok.tokenize_segment("\nI will read a.rs now.", false).unwrap());
        ids.push(im_end);

        let parsed = tok
            .parse_assistant_response_ids_with_tools(&ids, &tools)
            .unwrap();
        assert_eq!(parsed.reasoning_content.as_deref(), Some("plan"));
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].name, "read_file");
        assert_eq!(parsed.tool_calls[0].arguments["path"], serde_json::json!("a.rs"));
        assert_eq!(parsed.content.as_deref(), Some("I will read a.rs now."));

        // Prefix + tool call + between text + second tool call + trailing text
        let mut multi = vec![think_o, think_c];
        multi.extend(tok.tokenize_segment("Start.", false).unwrap());
        multi.push(tc_o);
        multi.extend(
            tok.tokenize_segment("\n<function=read_file>\n<parameter=path>\na.rs\n</parameter>\n</function>\n", false)
                .unwrap(),
        );
        multi.push(tc_c);
        multi.extend(tok.tokenize_segment("\nMiddle.\n", false).unwrap());
        multi.push(tc_o);
        multi.extend(
            tok.tokenize_segment("\n<function=read_file>\n<parameter=path>\nb.rs\n</parameter>\n</function>\n", false)
                .unwrap(),
        );
        multi.push(tc_c);
        multi.extend(tok.tokenize_segment(" End.", false).unwrap());
        multi.push(im_end);

        let parsed_multi = tok
            .parse_assistant_response_ids_with_tools(&multi, &tools)
            .unwrap();
        assert_eq!(parsed_multi.tool_calls.len(), 2);
        assert_eq!(parsed_multi.tool_calls[0].arguments["path"], serde_json::json!("a.rs"));
        assert_eq!(parsed_multi.tool_calls[1].arguments["path"], serde_json::json!("b.rs"));
        assert_eq!(parsed_multi.content.as_deref(), Some("Start.\nMiddle.\nEnd."));

        // Whitespace-only gap between/after tool calls keeps content None
        let mut ws_only = vec![think_o, think_c];
        ws_only.push(tc_o);
        ws_only.extend(
            tok.tokenize_segment("\n<function=read_file>\n<parameter=path>\na.rs\n</parameter>\n</function>\n", false)
                .unwrap(),
        );
        ws_only.push(tc_c);
        ws_only.extend(tok.tokenize_segment("\n  \n", false).unwrap());
        ws_only.push(im_end);
        let parsed_ws = tok
            .parse_assistant_response_ids_with_tools(&ws_only, &tools)
            .unwrap();
        assert_eq!(parsed_ws.tool_calls.len(), 1);
        assert_eq!(parsed_ws.content, None);

        // Missing </tool_call> is still rejected
        let mut unclosed = vec![think_o, think_c, tc_o];
        unclosed.extend(
            tok.tokenize_segment("\n<function=read_file>\n<parameter=path>\na.rs\n</parameter>\n</function>\n", false)
                .unwrap(),
        );
        unclosed.push(im_end);
        assert!(matches!(
            tok.parse_assistant_response_ids_with_tools(&unclosed, &tools),
            Err(InferError::Tokenizer(_))
        ));

        // Bad <function=...> is still rejected
        let mut bad_fn = vec![think_o, think_c, tc_o];
        bad_fn.extend(tok.tokenize_segment("\n<function=bad name!></function>\n", false).unwrap());
        bad_fn.push(tc_c);
        bad_fn.extend(tok.tokenize_segment("trailing", false).unwrap());
        bad_fn.push(im_end);
        assert!(matches!(
            tok.parse_assistant_response_ids_with_tools(&bad_fn, &tools),
            Err(InferError::Tokenizer(_))
        ));

        // Bad typed parameter is still rejected
        let mut bad_param = vec![think_o, think_c, tc_o];
        bad_param.extend(
            tok.tokenize_segment("\n<function=read_file>\n<parameter=limit>\nnot_int\n</parameter>\n</function>\n", false)
                .unwrap(),
        );
        bad_param.push(tc_c);
        bad_param.push(im_end);
        assert!(matches!(
            tok.parse_assistant_response_ids_with_tools(&bad_param, &tools),
            Err(InferError::Tokenizer(_))
        ));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn encode_chat_with_boundaries_matches_standalone_prefixes() {
        let (dir, tok) = load_minimal_test_tokenizer("boundaries");
        let tools = vec![serde_json::json!({
            "type": "function",
            "function": {
                "name": "read_file",
                "parameters": {
                    "type": "object",
                    "properties": { "path": { "type": "string" } },
                    "required": ["path"]
                }
            }
        })];
        let sys = ChatMessage::system("You are a helper.");
        let hist_u = ChatMessage::user("first question");
        let hist_a = ChatMessage::assistant(
            Some("first answer".to_owned()),
            Some("thinking".to_owned()),
            Vec::new(),
        );
        let usr2 = ChatMessage::user("second question");
        let msgs = vec![sys.clone(), hist_u.clone(), hist_a.clone(), usr2];

        let encoded = tok
            .encode_chat_with_boundaries(&msgs, &tools, true, ReasoningEffort::High, true)
            .unwrap();
        let plain = tok
            .encode_chat(&msgs, &tools, true, ReasoningEffort::High, true)
            .unwrap();
        assert_eq!(encoded.token_ids, plain);
        assert_eq!(encoded.message_ends.len(), msgs.len());

        let sys_only = tok
            .encode_chat(
                std::slice::from_ref(&sys),
                &tools,
                false,
                ReasoningEffort::High,
                true,
            )
            .unwrap();
        assert_eq!(&encoded.token_ids[..encoded.message_ends[0]], sys_only.as_slice());

        let with_history = tok
            .encode_chat(&[sys, hist_u, hist_a], &tools, false, ReasoningEffort::High, true)
            .unwrap();
        assert_eq!(
            &encoded.token_ids[..encoded.message_ends[2]],
            with_history.as_slice()
        );

        let _ = fs::remove_dir_all(&dir);
    }
}
