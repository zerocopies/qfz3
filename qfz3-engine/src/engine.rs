// engine.rs — library facade over the Z3 Quantum-Flow inference path.
// Wraps ForwardPass + Tokenizer + MappedModel behind a synchronous API
// consumed by buzz-router's LocalZ3Provider. The mock is dead.
//
// SAFETY NOTE: Engine holds ggml raw pointers via ForwardPass and is NOT
// Send/Sync by default. LocalZ3Provider serializes all access behind a
// Mutex and asserts Send/Sync itself. ggml contexts are not thread-affine,
// so mutex-serialized access is sound. Document-level invariant: never
// touch Engine from two threads without that mutex.

use std::path::PathBuf;

use crate::generate::{
    build_chat_tokens_with_system, build_followup_chat_tokens, run_generation_captured,
    run_generation_captured_streaming, DraftSpec, GenerateConfig,
};
use crate::gguf::{GgufHeader, GgufValue};
use crate::graph::ForwardPass;
use crate::graph::KVType;
use crate::loader::MappedModel;
use crate::logits::SamplingConfig;
use crate::speculate::{DraftModel, DEFAULT_DRAFT_TOKENS};
use crate::tokenizer::Tokenizer;

/// Why generation stopped. Surfacing MaxTokens explicitly kills the
/// silent-truncation defect at the source.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    EndOfTurn,
    MaxTokens,
}

/// Rich generation result — tokenizer-true counts, honest stop reason.
#[derive(Debug)]
pub struct GenOutput {
    pub text: String,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub prompt_ms: f64,
    pub generate_ms: f64,
    pub stop_reason: StopReason,
}

/// One chat turn as cached: the user message and the exact token ids the
/// model generated for it. Replaying framing(user) ++ reply_ids for every
/// turn reproduces the KV-cache content byte-for-byte — the invariant that
/// makes prefix reuse and eviction-by-reconstruction exact.
#[derive(Debug, Clone)]
struct TurnRecord {
    user: String,
    reply_ids: Vec<u32>,
}

/// A message in an externally-owned conversation (server mode).
#[derive(Debug, Clone)]
pub struct ConversationMessage {
    pub role: String,
    pub content: String,
}

pub struct Engine {
    fwd: ForwardPass,
    tokenizer: Tokenizer,
    model: MappedModel,
    pub system_prompt: String,
    pub context_len: usize,
    /// Sampling configuration applied to every generation. Defaults to
    /// `SamplingConfig::default()`; override with `set_sampling`.
    pub sampling: SamplingConfig,
    /// Fixed RNG seed for reproducible sampling. None = seed from system time.
    pub seed: Option<u64>,
    /// JSON-constrained decoding (see json.rs).
    json_mode: bool,
    /// Chat history in cache order: one record per completed framing + reply.
    turns: Vec<TurnRecord>,
    /// Authoritative mirror of the token ids currently held in the KV cache
    /// (kv.head == cache_ids.len() whenever generation is not in flight).
    cache_ids: Vec<u32>,
    /// Optional small draft model for speculative decoding. Its KV cache
    /// mirrors the target's (same absolute positions); run_prefixed keeps the
    /// heads in lockstep.
    draft: Option<DraftModel>,
    /// Tokens the draft proposes per verify round.
    pub draft_tokens: usize,
}

impl Engine {
    /// Load model + tokenizer + forward pass. Signature preserved from the
    /// MVP shell so LocalZ3Provider compiles unchanged.
    pub fn load(
        model_path: &str,
        context_len: usize,
        system_prompt: Option<&str>,
    ) -> Result<Self, String> {
        Self::load_with_threads(model_path, context_len, system_prompt, None)
    }

    /// Like `load`, but overrides the CPU-backend thread count. `None` pins to
    /// the machine's physical core count.
    pub fn load_with_threads(
        model_path: &str,
        context_len: usize,
        system_prompt: Option<&str>,
        n_threads: Option<usize>,
    ) -> Result<Self, String> {
        Self::load_with_draft(
            model_path,
            None,
            context_len,
            system_prompt,
            n_threads,
            KVType::F32,
        )
    }

    /// Like `load_with_threads`, but also loads an optional draft model for
    /// speculative decoding (~2x CPU decode when the draft is a small sibling
    /// with the same tokenizer, e.g. Qwen2.5-0.5B drafting for Qwen2.5-1.5B).
    /// A draft that fails to load or is tokenizer-incompatible disables
    /// speculation; the error is surfaced so the caller can decide.
    pub fn load_with_draft(
        model_path: &str,
        draft_path: Option<&str>,
        context_len: usize,
        system_prompt: Option<&str>,
        n_threads: Option<usize>,
        kv_type: KVType,
    ) -> Result<Self, String> {
        let path = PathBuf::from(model_path);

        let header = GgufHeader::from_file(&path).map_err(|e| {
            format!(
                "Could not load the local model at:\n  {}\n\n\
                This usually means the model file doesn't exist yet. To fix this:\n  \
                1. Download a GGUF model (e.g. from huggingface.co)\n  \
                2. Run: buzz-cli --setup\n  \
                3. Enter the full path to the downloaded .gguf file\n\n\
                (original error: {})",
                model_path, e
            )
        })?;
        let model = MappedModel::load(&path).map_err(|e| format!("mmap model: {}", e))?;
        let tokenizer =
            build_tokenizer_from_header(&header).map_err(|e| format!("tokenizer: {}", e))?;
        let fwd = ForwardPass::with_threads(&model, context_len as i64, n_threads, kv_type)
            .map_err(|e| format!("forward pass: {}", e))?;

        let draft = match draft_path {
            Some(p) if !p.is_empty() => Some(DraftModel::load(
                p,
                &tokenizer,
                context_len,
                n_threads,
                kv_type,
            )?),
            _ => None,
        };

        Ok(Engine {
            fwd,
            tokenizer,
            model,
            system_prompt: system_prompt.unwrap_or("").to_string(),
            context_len,
            sampling: SamplingConfig::default(),
            seed: None,
            json_mode: false,
            turns: Vec::new(),
            cache_ids: Vec::new(),
            draft,
            draft_tokens: DEFAULT_DRAFT_TOKENS,
        })
    }

    /// Draft-model status for /stats: (loaded, proposed-per-round).
    pub fn draft_info(&self) -> (bool, usize) {
        (
            self.draft.is_some(),
            if self.draft.is_some() { self.draft_tokens } else { 0 },
        )
    }

    /// Override sampling for all subsequent generations.
    pub fn set_sampling(&mut self, sampling: SamplingConfig) {
        self.sampling = sampling;
    }

    /// Model name from GGUF metadata, or "qfz3-local" if absent.
    pub fn model_name(&self) -> &str {
        self.model.header.model_name().unwrap_or("qfz3-local")
    }

    /// KV cache occupancy: (used slots, capacity).
    pub fn kv_usage(&self) -> (usize, usize) {
        (self.fwd.kv.head as usize, self.fwd.kv.n_ctx as usize)
    }

    /// KV cache storage: (format label, allocated bytes).
    pub fn kv_info(&self) -> (&'static str, usize) {
        (
            self.fwd.kv.kv_type.label(),
            self.fwd.kv.bytes_total,
        )
    }

    /// Fix the sampling RNG seed for reproducible outputs. `None` re-seeds
    /// from system time on each generation.
    pub fn set_seed(&mut self, seed: Option<u64>) {
        self.seed = seed;
    }

    /// Constrain generations to structurally valid JSON. Also holds EOS back
    /// until the JSON is complete, forcing open brackets/strings to close.
    pub fn set_json_mode(&mut self, on: bool) {
        self.json_mode = on;
    }

    /// Token ids framing a new user turn: the first turn carries BOS + the
    /// system prompt, follow-ups first close the previous reply.
    fn turn_framing(&self, prompt: &str, is_first: bool) -> Vec<u32> {
        if is_first {
            build_chat_tokens_with_system(prompt, &self.system_prompt, &self.tokenizer)
        } else {
            build_followup_chat_tokens(prompt, &self.tokenizer)
        }
    }

    /// Rebuild the exact token sequence a list of turns occupies in the KV
    /// cache: framing(user) ++ reply_ids per turn, with kept[0] framed as a
    /// first turn. Must stay in lockstep with what the decode loop appends —
    /// drift never breaks correctness (the LCP recomputes what is actually
    /// shared), it only degrades prefix reuse.
    fn encode_turns(&self, kept: &[TurnRecord]) -> Vec<u32> {
        let mut ids = Vec::new();
        for (i, turn) in kept.iter().enumerate() {
            ids.extend_from_slice(&self.turn_framing(&turn.user, i == 0));
            ids.extend_from_slice(&turn.reply_ids);
        }
        ids
    }

    /// Decide the full token sequence the KV cache should hold once the new
    /// turn is framed: the cached conversation, or a shorter reconstructed
    /// prefix if eviction is needed. Preferring the cached prefix is the whole
    /// point — the LCP match in run_prefixed turns every shared token into
    /// skipped prefill work, including after eviction (the reconstructed kept
    /// turns are usually still a prefix of the cache).
    fn prepare_candidate(&mut self, prompt: &str) -> Result<Vec<u32>, String> {
        // Reserve ~25% of the context window for generated output tokens.
        let available = self.context_len.saturating_sub(self.context_len / 4);

        let new_ids = self.turn_framing(prompt, self.turns.is_empty());
        if self.cache_ids.len() + new_ids.len() <= available {
            let mut candidate = self.cache_ids.clone();
            candidate.extend_from_slice(&new_ids);
            return Ok(candidate);
        }

        // Sliding-window eviction: drop oldest turns until the reconstructed
        // history plus the new framing fit. When every turn is dropped, the
        // new turn becomes the first turn of a fresh conversation and is
        // framed accordingly.
        let mut kept_count = self.turns.len();
        let kept_ids = loop {
            let kept = &self.turns[self.turns.len() - kept_count..];
            let ids = self.encode_turns(kept);
            let framing = self.turn_framing(prompt, kept.is_empty());
            if ids.len() + framing.len() <= available {
                break ids;
            }
            if kept_count == 0 {
                // Even alone the new turn exceeds the window — proceed and let
                // the cache-full stop in the decode loop bound it.
                break ids;
            }
            kept_count -= 1;
        };
        let mut candidate = kept_ids;
        candidate.extend_from_slice(&self.turn_framing(prompt, kept_count == 0));

        let dropped = self.turns.len() - kept_count;
        if dropped > 0 {
            eprintln!(
                "[Z.1] context window full — dropping {} old turn(s), keeping {}",
                dropped, kept_count
            );
        }
        Ok(candidate)
    }

    /// Real inference with honest metadata.
    pub fn generate_rich(&mut self, prompt: &str, max_tokens: i32) -> Result<GenOutput, String> {
        let (stats, text) = self.generate_inner(prompt, max_tokens, false, None)?;
        Ok(to_output(stats, text, max_tokens))
    }

    /// Same as generate_rich, but calls on_token for each decoded piece
    /// as it is generated, so a caller can stream output incrementally
    /// instead of waiting for the full reply.
    pub fn generate_streaming(
        &mut self,
        prompt: &str,
        max_tokens: i32,
        on_token: impl FnMut(&str),
    ) -> Result<GenOutput, String> {
        let mut cb = on_token;
        let (stats, text) = self.generate_inner(prompt, max_tokens, true, Some(&mut cb))?;
        Ok(to_output(stats, text, max_tokens))
    }

    fn generate_inner(
        &mut self,
        prompt: &str,
        max_tokens: i32,
        streaming: bool,
        on_token: Option<&mut dyn FnMut(&str)>,
    ) -> Result<(crate::generate::GenerateStats, String), String> {
        let candidate = self.prepare_candidate(prompt)?;
        self.turns.push(TurnRecord {
            user: prompt.to_string(),
            reply_ids: Vec::new(),
        });
        match self.run_prefixed(candidate, max_tokens, streaming, on_token) {
            Ok((stats, text, gen_ids)) => {
                if let Some(turn) = self.turns.last_mut() {
                    turn.reply_ids = gen_ids;
                }
                Ok((stats, text))
            }
            Err(e) => {
                // Roll the bookkeeping back; run_prefixed already left
                // cache_ids/kv.head consistent at the shared prefix.
                self.turns.pop();
                Err(e)
            }
        }
    }

    /// Run one generation over a candidate token sequence, reusing whatever
    /// prefix the KV cache already holds.
    ///
    /// The cache is append-only with absolute positions, so any prefix of the
    /// cached sequence stays valid: truncation is just a head move, and only
    /// the tokens after the longest common prefix are prefilled. On success
    /// `cache_ids` is extended to the candidate plus the generated ids, keeping
    /// the mirror in lockstep with the cache. On error it is left truncated at
    /// the shared prefix, which still matches the cache.
    fn run_prefixed(
        &mut self,
        candidate: Vec<u32>,
        max_tokens: i32,
        streaming: bool,
        on_token: Option<&mut dyn FnMut(&str)>,
    ) -> Result<(crate::generate::GenerateStats, String, Vec<u32>), String> {
        if candidate.is_empty() {
            return Err("prompt is empty".to_string());
        }

        let lcp = longest_common_prefix(&self.cache_ids, &candidate);
        self.cache_ids.truncate(lcp);
        self.fwd.kv.head = lcp as i64;
        // The draft's cache mirrors the target's — same rewind.
        if let Some(d) = self.draft.as_mut() {
            d.fwd.kv.head = lcp as i64;
        }

        // Empty delta means the exact sequence is already cached; prefill needs
        // at least one token, so re-prefill the final one (idempotent — the
        // same token overwrites its own KV entry).
        let start = if candidate.len() == lcp { lcp - 1 } else { lcp };
        let delta = &candidate[start..];

        let cfg = GenerateConfig {
            max_new_tokens: max_tokens.max(1) as usize,
            sampling: self.sampling.clone(),
            seed: self.seed,
            context_len: self.context_len,
            print_timing: false,
            json_mode: self.json_mode,
            ..Default::default()
        };

        let mut spec = self
            .draft
            .as_mut()
            .filter(|_| !self.json_mode)
            .map(|d| DraftSpec {
                draft: d,
                k: self.draft_tokens.max(1),
            });
        let spec = spec.as_mut();
        let result = if streaming {
            run_generation_captured_streaming(
                delta,
                &mut self.fwd,
                &self.model,
                &self.tokenizer,
                &cfg,
                on_token.unwrap(),
                spec,
            )
        } else {
            run_generation_captured(delta, &mut self.fwd, &self.model, &self.tokenizer, &cfg, spec)
        };

        match result {
            Ok((stats, text, gen_ids)) => {
                self.cache_ids.extend_from_slice(&candidate[lcp..]);
                self.cache_ids.extend_from_slice(&gen_ids);
                Ok((stats, text, gen_ids))
            }
            Err(e) => Err(e.to_string()),
        }
    }

    /// Back-compat shim for existing callers: (text, generated_tokens).
    /// The i32 is now a tokenizer-true count — word-count metering is gone.
    pub fn generate_sync(
        &mut self,
        prompt: &str,
        max_tokens: i32,
    ) -> Result<(String, i32), String> {
        let out = self.generate_rich(prompt, max_tokens)?;
        Ok((out.text, out.completion_tokens as i32))
    }

    /// Clear conversation state (KV cache + turn history).
    pub fn reset(&mut self) {
        self.fwd.reset_kv();
        if let Some(d) = self.draft.as_mut() {
            d.fwd.reset_kv();
        }
        self.turns.clear();
        self.cache_ids.clear();
    }

    /// Back-compat no-op: resources are freed on drop by their owners.
    pub fn close(&mut self) {}

    /// Generate a reply for an externally-owned message list (server mode).
    ///
    /// The engine's internal chat history is NOT touched — the caller owns the
    /// message list and resends it in full on every request. The prefix KV
    /// cache makes that cheap: whatever prefix the resent conversation shares
    /// with the cached one is reused and only the new tail is prefilled. An
    /// echoed assistant message is re-encoded with the tokenizer and may
    /// differ slightly from the ids originally generated; the LCP absorbs the
    /// tail mismatch. Keep one mode per Engine: mixing this with generate_rich
    /// / generate_streaming thrashes the shared cache (results stay correct,
    /// prefill work does not).
    pub fn generate_conversation(
        &mut self,
        messages: &[ConversationMessage],
        max_tokens: i32,
    ) -> Result<GenOutput, String> {
        self.generate_conversation_inner(messages, max_tokens, false, None)
    }

    /// Streaming variant of `generate_conversation`.
    pub fn generate_conversation_streaming(
        &mut self,
        messages: &[ConversationMessage],
        max_tokens: i32,
        on_token: impl FnMut(&str),
    ) -> Result<GenOutput, String> {
        let mut cb = on_token;
        self.generate_conversation_inner(messages, max_tokens, true, Some(&mut cb))
    }

    fn generate_conversation_inner(
        &mut self,
        messages: &[ConversationMessage],
        max_tokens: i32,
        streaming: bool,
        on_token: Option<&mut dyn FnMut(&str)>,
    ) -> Result<GenOutput, String> {
        let candidate = encode_conversation(messages, &self.system_prompt, &self.tokenizer)?;
        let (stats, text) = self
            .run_prefixed(candidate, max_tokens, streaming, on_token)
            .map(|(s, t, _)| (s, t))?;
        Ok(to_output(stats, text, max_tokens))
    }
}

fn to_output(
    stats: crate::generate::GenerateStats,
    text: String,
    max_tokens: i32,
) -> GenOutput {
    GenOutput {
        text,
        prompt_tokens: stats.prompt_tokens,
        completion_tokens: stats.generated_tokens,
        prompt_ms: stats.prompt_ms,
        generate_ms: stats.generate_ms,
        stop_reason: if stats.generated_tokens >= max_tokens.max(1) as usize {
            StopReason::MaxTokens
        } else {
            StopReason::EndOfTurn
        },
    }
}

/// Length of the longest shared prefix of two id sequences.
fn longest_common_prefix(a: &[u32], b: &[u32]) -> usize {
    let n = a.len().min(b.len());
    let mut i = 0;
    while i < n && a[i] == b[i] {
        i += 1;
    }
    i
}

/// Encode an OpenAI-style message list into the exact token sequence the KV
/// cache should hold, mirroring the engine's own chat framing: the first user
/// turn is framed with the system prompt, later user turns as follow-ups, and
/// assistant messages are inserted raw (they sit unframed in the cache, as
/// the decode loop wrote them).
pub(crate) fn encode_conversation(
    messages: &[ConversationMessage],
    default_system: &str,
    tok: &Tokenizer,
) -> Result<Vec<u32>, String> {
    let mut ids = Vec::new();
    let mut system = default_system.to_string();
    let mut first_user_seen = false;
    for msg in messages {
        match msg.role.as_str() {
            "system" => {
                if first_user_seen {
                    return Err("system message must precede the first user message".to_string());
                }
                system = msg.content.clone();
            }
            "user" => {
                if first_user_seen {
                    ids.extend_from_slice(&build_followup_chat_tokens(&msg.content, tok));
                } else {
                    ids.extend_from_slice(&build_chat_tokens_with_system(
                        &msg.content,
                        &system,
                        tok,
                    ));
                    first_user_seen = true;
                }
            }
            "assistant" => {
                if !first_user_seen {
                    return Err("assistant message must follow a user message".to_string());
                }
                ids.extend_from_slice(&tok.encode_no_bos(&msg.content));
            }
            other => return Err(format!("unsupported role \"{other}\"")),
        }
    }
    if !first_user_seen {
        return Err("message list must contain at least one user message".to_string());
    }
    Ok(ids)
}

// ── GGUF → tokenizer plumbing ────────────────────────────────────────────────
// build_tokenizer_from_header mirrors main.rs::build_tokenizer; the extract_*
// helpers below are copied VERBATIM from main.rs by the writer script.

pub(crate) fn build_tokenizer_from_header(
    header: &GgufHeader,
) -> Result<Tokenizer, Box<dyn std::error::Error>> {
    let tokens: Vec<String> = extract_string_array(&header.metadata, "tokenizer.ggml.tokens")?;
    let scores: Vec<f32> =
        extract_f32_array(&header.metadata, "tokenizer.ggml.scores").unwrap_or_default();
    let types: Vec<u32> =
        extract_u32_array(&header.metadata, "tokenizer.ggml.token_type").unwrap_or_default();
    let merges: Vec<String> =
        extract_string_array(&header.metadata, "tokenizer.ggml.merges").unwrap_or_default();
    Ok(Tokenizer::from_gguf_parts(
        &tokens, &scores, &types, &merges,
    )?)
}

fn extract_string_array(
    meta: &std::collections::HashMap<String, GgufValue>,
    key: &str,
) -> Result<Vec<String>, Box<dyn std::error::Error>> {
    match meta.get(key) {
        Some(GgufValue::Array(arr)) => {
            let mut result = Vec::new();
            for v in arr {
                if let GgufValue::String(s) = v {
                    result.push(s.clone());
                }
            }
            Ok(result)
        }
        None => Err(format!("missing {}", key).into()),
        _ => Err(format!("{} is not a string array", key).into()),
    }
}

fn extract_f32_array(
    meta: &std::collections::HashMap<String, GgufValue>,
    key: &str,
) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
    match meta.get(key) {
        Some(GgufValue::Array(arr)) => {
            let mut result = Vec::new();
            for v in arr {
                if let GgufValue::F32(f) = v {
                    result.push(*f);
                }
            }
            Ok(result)
        }
        None => Ok(Vec::new()),
        _ => Err(format!("{} is not an f32 array", key).into()),
    }
}

fn extract_u32_array(
    meta: &std::collections::HashMap<String, GgufValue>,
    key: &str,
) -> Result<Vec<u32>, Box<dyn std::error::Error>> {
    match meta.get(key) {
        Some(GgufValue::Array(arr)) => {
            let mut result = Vec::new();
            for v in arr {
                if let GgufValue::U32(u) = v {
                    result.push(*u);
                }
            }
            Ok(result)
        }
        None => Ok(Vec::new()),
        _ => Err(format!("{} is not a u32 array", key).into()),
    }
}

// ─── Tests ──────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::Tokenizer;

    fn chatml_tokenizer() -> Tokenizer {
        let tokens = vec![
            "<unk>".to_string(),
            "<|im_start|>".to_string(),
            "<|im_end|>".to_string(),
            "h".to_string(),
            "e".to_string(),
            "l".to_string(),
            "o".to_string(),
            "hello".to_string(),
            " ".to_string(),
        ];
        let scores = vec![0.0; tokens.len()];
        let types = vec![2, 3, 3, 1, 1, 1, 1, 1, 1];
        let merges = vec!["h e".to_string(), "he l".to_string(), "hel l".to_string()];
        Tokenizer::from_gguf_parts(&tokens, &scores, &types, &merges).unwrap()
    }

    fn cm(role: &str, content: &str) -> ConversationMessage {
        ConversationMessage {
            role: role.to_string(),
            content: content.to_string(),
        }
    }

    #[test]
    fn lcp_empty_and_disjoint() {
        assert_eq!(longest_common_prefix(&[], &[1, 2, 3]), 0);
        assert_eq!(longest_common_prefix(&[1, 2, 3], &[]), 0);
        assert_eq!(longest_common_prefix(&[1, 2], &[3, 4]), 0);
    }

    #[test]
    fn lcp_partial_full_and_prefix() {
        assert_eq!(longest_common_prefix(&[1, 2, 3, 4], &[1, 2, 9]), 2);
        assert_eq!(longest_common_prefix(&[1, 2, 3], &[1, 2, 3]), 3);
        assert_eq!(longest_common_prefix(&[1, 2], &[1, 2, 3, 4]), 2);
        assert_eq!(longest_common_prefix(&[1, 2, 3, 4], &[1, 2]), 2);
    }

    #[test]
    fn encode_conversation_single_user_is_first_turn_framing() {
        let tok = chatml_tokenizer();
        let msgs = vec![cm("user", "hello")];
        let ids = encode_conversation(&msgs, "sys prompt", &tok).unwrap();
        assert_eq!(ids, build_chat_tokens_with_system("hello", "sys prompt", &tok));
    }

    #[test]
    fn encode_conversation_system_overrides_default() {
        let tok = chatml_tokenizer();
        let with_client = encode_conversation(&[cm("system", "be terse"), cm("user", "hi")], "default", &tok).unwrap();
        let expected = build_chat_tokens_with_system("hi", "be terse", &tok);
        assert_eq!(with_client, expected);
        assert_ne!(with_client, build_chat_tokens_with_system("hi", "default", &tok));
    }

    #[test]
    fn encode_conversation_assistant_turns_sit_raw_between_framings() {
        let tok = chatml_tokenizer();
        let msgs = vec![
            cm("system", "sys"),
            cm("user", "hello"),
            cm("assistant", "hello"),
            cm("user", "more"),
        ];
        let ids = encode_conversation(&msgs, "", &tok).unwrap();
        let mut expected = build_chat_tokens_with_system("hello", "sys", &tok);
        expected.extend_from_slice(&tok.encode_no_bos("hello"));
        expected.extend_from_slice(&build_followup_chat_tokens("more", &tok));
        assert_eq!(ids, expected);
    }

    #[test]
    fn encode_conversation_rejects_bad_shapes() {
        let tok = chatml_tokenizer();
        assert!(encode_conversation(&[], "", &tok).is_err());
        assert!(encode_conversation(&[cm("assistant", "hi")], "", &tok).is_err());
        assert!(encode_conversation(&[cm("system", "s")], "", &tok).is_err());
        assert!(encode_conversation(&[cm("user", "hi"), cm("system", "s")], "", &tok).is_err());
        assert!(encode_conversation(&[cm("tool", "x")], "", &tok).is_err());
    }

    #[test]
    fn encode_conversation_is_deterministic_for_identical_input() {
        let tok = chatml_tokenizer();
        let msgs = vec![cm("user", "hello"), cm("assistant", "hello"), cm("user", "hello")];
        let a = encode_conversation(&msgs, "", &tok).unwrap();
        let b = encode_conversation(&msgs, "", &tok).unwrap();
        assert_eq!(a, b);
    }
}
