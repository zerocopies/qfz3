// generate.rs — autoregressive generation loop for the B1 inference path
//
// Two entry points:
//   generate()       — single-shot. Resets KV cache before and after.
//   generate_turn()  — multi-turn chat. Does NOT reset KV cache; each turn's
//                       tokens are appended via prefill() starting at the
//                       current kv.head, so conversation history persists
//                       across turns for free (the persistent decode graph
//                       already supports this).

use std::io::{self, Write};
use std::sync::OnceLock;

/// Returns true if Z1_TRACE=1 is set in the environment. Cached after first call.
fn trace_enabled() -> bool {
    static TRACE: OnceLock<bool> = OnceLock::new();
    *TRACE.get_or_init(|| std::env::var("Z1_TRACE").map(|v| v == "1").unwrap_or(false))
}
use std::time::Instant;

use crate::graph::{ForwardError, ForwardPass};
use crate::loader::MappedModel;
use crate::logits::{
    distribution, prob_of, rng_seed_from_time, sample_from, sample_token, Distribution, LogitError,
    SamplingConfig,
};
use crate::speculate::{accept, sample_correction, uniform, DraftModel};
use crate::tokenizer::Tokenizer;

// ── Error type ────────────────────────────────────────────────────────────────

#[derive(Debug)]
pub enum GenerateError {
    Forward(ForwardError),
    Logit(LogitError),
    Io(io::Error),
    EmptyPrompt,
    ContextLengthExceeded { max: usize },
    ContextFull { used: i64, max: i64 },
}

impl std::fmt::Display for GenerateError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Forward(e)  => write!(f, "forward pass error: {e}"),
            Self::Logit(e)    => write!(f, "logit error: {e}"),
            Self::Io(e)       => write!(f, "I/O error: {e}"),
            Self::EmptyPrompt => write!(f, "prompt is empty"),
            Self::ContextLengthExceeded { max } =>
                write!(f, "context length exceeded (max {max} tokens)"),
            Self::ContextFull { used, max } =>
                write!(f, "conversation context full ({used}/{max} tokens) — use /reset to start a new conversation"),
        }
    }
}

impl std::error::Error for GenerateError {}
impl From<ForwardError> for GenerateError {
    fn from(e: ForwardError) -> Self {
        Self::Forward(e)
    }
}
impl From<LogitError> for GenerateError {
    fn from(e: LogitError) -> Self {
        Self::Logit(e)
    }
}
impl From<io::Error> for GenerateError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

// ── Generation config ─────────────────────────────────────────────────────────

#[derive(Debug, Clone)]
pub struct GenerateConfig {
    pub max_new_tokens: usize,
    pub sampling: SamplingConfig,
    pub context_len: usize,
    pub print_timing: bool,
    pub add_bos: bool,
    pub chat_template: bool,
    /// Fixed RNG seed for reproducible sampling. None = seed from system time.
    pub seed: Option<u64>,
    /// Constrain output to structurally valid JSON (see json.rs).
    pub json_mode: bool,
}

impl Default for GenerateConfig {
    fn default() -> Self {
        Self {
            max_new_tokens: 512,
            sampling: SamplingConfig::default(),
            context_len: 4096,
            print_timing: true,
            add_bos: true,
            chat_template: true,
            seed: None,
            json_mode: false,
        }
    }
}

// ── Generation statistics ─────────────────────────────────────────────────────

#[derive(Debug, Default)]
pub struct GenerateStats {
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub prompt_ms: f64,
    pub generate_ms: f64,
    /// Speculative decoding: verify rounds run.
    pub draft_rounds: usize,
    /// Speculative decoding: tokens the draft proposed.
    pub draft_proposed: usize,
    /// Speculative decoding: proposals the target accepted.
    pub draft_accepted: usize,
}

impl GenerateStats {
    pub fn tokens_per_second(&self) -> f64 {
        if self.generate_ms < 1.0 {
            return 0.0;
        }
        self.generated_tokens as f64 / (self.generate_ms / 1000.0)
    }

    /// Draft acceptance rate over proposed tokens (0.0 when speculation never ran).
    pub fn draft_acceptance(&self) -> f64 {
        if self.draft_proposed == 0 {
            return 0.0;
        }
        self.draft_accepted as f64 / self.draft_proposed as f64
    }
}

impl std::fmt::Display for GenerateStats {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "\n\n[Z.1] prompt: {} tokens ({:.0}ms) | generated: {} tokens ({:.0}ms, {:.2} tok/s)",
            self.prompt_tokens,
            self.prompt_ms,
            self.generated_tokens,
            self.generate_ms,
            self.tokens_per_second(),
        )?;
        if self.draft_rounds > 0 {
            write!(
                f,
                " | speculative: {} rounds, {:.0}% drafts accepted",
                self.draft_rounds,
                100.0 * self.draft_acceptance(),
            )?;
        }
        Ok(())
    }
}

// ─── Speculative decoding ─────────────────────────────────────────────────────

/// Borrowed draft model + proposal count handed into the generation loop.
pub struct DraftSpec<'a> {
    pub draft: &'a mut DraftModel,
    /// Tokens the draft proposes per verify round.
    pub k: usize,
}

/// One speculative verify round.
struct SpecRound {
    /// Tokens to emit: the round's seed token plus every accepted draft.
    tokens: Vec<u32>,
    /// Sampled-but-not-emitted continuation (correction or bonus token).
    next_token: u32,
    /// An accepted draft was EOS — stop after emitting.
    hit_eos: bool,
    draft_proposed: usize,
    draft_accepted: usize,
}

/// Shared per-call context for a speculative verify round.
struct RoundCtx<'a> {
    fwd: &'a mut ForwardPass,
    model: &'a MappedModel,
    tok: &'a Tokenizer,
    sampling: &'a SamplingConfig,
    recent: &'a [u32],
    rng: &'a mut u64,
}

/// Run one speculative verify round. `next_token` must be sampled but not yet
/// emitted or processed by either cache. Returns None when speculation should
/// be disabled for the rest of this call (capacity exhausted) — both caches
/// are left with the same head either way.
fn spec_round(
    ctx: &mut RoundCtx<'_>,
    sp: &mut DraftSpec<'_>,
    next_token: u32,
) -> Result<Option<SpecRound>, GenerateError> {
    let RoundCtx {
        fwd,
        model,
        tok,
        sampling,
        recent,
        rng,
    } = ctx;
    let draft = &mut sp.draft;
    let draft_k = sp.k;
    let fwd = &mut **fwd;
    let rng = &mut **rng;
    let h = fwd.kv.head;
    let drafted = draft.propose(next_token, sampling, recent, rng, draft_k);
    if drafted.is_empty() {
        return Ok(None);
    }
    if h + (drafted.len() + 1) as i64 > fwd.kv.n_ctx {
        // Not enough room for the verify batch — rewind the draft and fall
        // back to the plain per-token path.
        draft.fwd.kv.head = h;
        return Ok(None);
    }

    let mut inputs = vec![next_token as i32];
    inputs.extend(drafted.iter().map(|(t, _)| *t as i32));
    let mut all_logits = fwd
        .forward_all(model, &inputs, h as i32)
        .map_err(|e| ForwardError::AllocationFailed(e.to_string()))?;

    let mut accepted: Vec<u32> = Vec::new();
    let mut hit_eos = false;
    let mut rejection: Option<(Distribution, Distribution)> = None;
    for (i, (d_tok, q_dist)) in drafted.iter().enumerate() {
        let mut p_logits = std::mem::take(&mut all_logits[i]);
        let p = distribution(&mut p_logits, sampling, recent)?;
        let u = uniform(rng);
        if accept(prob_of(&p, *d_tok), prob_of(q_dist, *d_tok), u) {
            accepted.push(*d_tok);
            if tok.is_eos(*d_tok) {
                hit_eos = true;
                break;
            }
        } else {
            rejection = Some((p, q_dist.clone()));
            break;
        }
    }

    let n_accepted = accepted.len();
    let (correction, head_after) = if hit_eos {
        (None, h + n_accepted as i64)
    } else if n_accepted == drafted.len() {
        // All drafts accepted — the target already processed the last one
        // inside the verify batch, so the bonus token comes from its logits.
        let mut bonus_logits = std::mem::take(&mut all_logits[drafted.len()]);
        let bonus = sample_from(&distribution(&mut bonus_logits, sampling, recent)?, rng);
        // Bring the draft's cache level with the target's: it never processed
        // the final drafted token (propose() samples it without decoding it).
        let last_drafted = drafted.last().map(|(t, _)| *t).unwrap_or(next_token);
        let _ = draft.fwd.decode_one(last_drafted, &draft.model);
        (Some(bonus), h + (n_accepted + 1) as i64)
    } else {
        let (p, q) = rejection.expect("rejection recorded");
        let c = sample_correction(&p, &q, rng);
        (Some(c), h + (n_accepted + 1) as i64)
    };

    // Keep only the seed + accepted tokens in both caches; the correction is
    // processed by the next round (or the plain path).
    fwd.kv.head = head_after;
    draft.fwd.kv.head = head_after;

    let mut tokens = Vec::with_capacity(n_accepted + 1);
    tokens.push(next_token);
    tokens.extend(accepted);
    let next = correction.unwrap_or(next_token);
    Ok(Some(SpecRound {
        tokens,
        next_token: next,
        hit_eos,
        draft_proposed: drafted.len(),
        draft_accepted: n_accepted,
    }))
}

// ── Core generation loop (shared by both entry points) ────────────────────────
//
// Runs prefill on `turn_ids`, then decodes until EOS or max_new_tokens.
// Does NOT reset the KV cache — caller decides whether to reset.

fn run_generation(
    turn_ids: &[u32],
    fwd: &mut ForwardPass,
    model: &MappedModel,
    tok: &Tokenizer,
    cfg: &GenerateConfig,
) -> Result<GenerateStats, GenerateError> {
    let (stats, _text, _ids) =
        run_generation_inner(turn_ids, fwd, model, tok, cfg, false, None, None)?;
    Ok(stats)
}

/// Like `run_generation`, but also returns the decoded text of the generated
/// tokens and suppresses `[Z.1 DEBUG]` lines + streaming to stdout. Used by
/// the bench/dev-harness for correctness checks (e.g. "does it say Paris?").
pub fn run_generation_captured(
    turn_ids: &[u32],
    fwd: &mut ForwardPass,
    model: &MappedModel,
    tok: &Tokenizer,
    cfg: &GenerateConfig,
    spec: Option<&mut DraftSpec<'_>>,
) -> Result<(GenerateStats, String, Vec<u32>), GenerateError> {
    run_generation_inner(turn_ids, fwd, model, tok, cfg, true, None, spec)
}

/// Same as run_generation_captured, but calls on_token for each decoded
/// piece as it's generated - used by Engine::generate_streaming.
pub fn run_generation_captured_streaming(
    turn_ids: &[u32],
    fwd: &mut ForwardPass,
    model: &MappedModel,
    tok: &Tokenizer,
    cfg: &GenerateConfig,
    on_token: &mut dyn FnMut(&str),
    spec: Option<&mut DraftSpec<'_>>,
) -> Result<(GenerateStats, String, Vec<u32>), GenerateError> {
    let (stats, text, ids) =
        run_generation_inner(turn_ids, fwd, model, tok, cfg, true, Some(on_token), spec)?;
    Ok((stats, text, ids))
}

/// Mask logits of tokens that would break the JSON grammar to -inf. Returns
/// false when nothing survives (vocabulary can't continue the JSON) — the
/// caller then samples unconstrained rather than poisoning the softmax.
fn json_mask_step(
    constraint: &mut crate::json::JsonConstraint,
    logits: &mut [f32],
    token_texts: &[Option<String>],
    tok: &Tokenizer,
) -> bool {
    let mut any = false;
    for (id, l) in logits.iter_mut().enumerate() {
        let keep = if tok.is_eos(id as u32) {
            constraint.is_complete()
        } else {
            match token_texts.get(id).and_then(|t| t.as_deref()) {
                Some(text) => constraint.accepts(text),
                None => false,
            }
        };
        if keep {
            any = true;
        } else {
            *l = f32::NEG_INFINITY;
        }
    }
    any
}

#[allow(clippy::too_many_arguments)]
fn run_generation_inner(
    turn_ids: &[u32],
    fwd: &mut ForwardPass,
    model: &MappedModel,
    tok: &Tokenizer,
    cfg: &GenerateConfig,
    quiet: bool,
    mut on_token: Option<&mut dyn FnMut(&str)>,
    mut spec: Option<&mut DraftSpec<'_>>,
) -> Result<(GenerateStats, String, Vec<u32>), GenerateError> {
    if turn_ids.is_empty() {
        return Err(GenerateError::EmptyPrompt);
    }

    // ── Capacity check against the actual KV cache, not cfg.context_len ────────
    let n_ctx = fwd.kv.n_ctx;
    let used = fwd.kv.head;
    let needed = turn_ids.len() as i64;
    if used + needed > n_ctx {
        return Err(GenerateError::ContextFull {
            used: used + needed,
            max: n_ctx,
        });
    }

    let prompt_t0 = Instant::now();

    if !quiet && trace_enabled() {
        eprint!("[Z.1 DEBUG] turn tokens ({}): ", turn_ids.len());
        for id in turn_ids.iter() {
            eprint!("{} ", id);
        }
        eprintln!();
    }
    let prompt_token_count = turn_ids.len();

    // Prefill appends at fwd.kv.head — existing history is preserved.
    let mut logits = fwd.prefill(turn_ids, model)?;
    let prompt_ms = prompt_t0.elapsed().as_secs_f64() * 1000.0;

    // Keep the draft's cache in lockstep with the target's: same tokens, same
    // absolute positions. A failure here just disables speculation for this
    // call — the plain per-token path below never touches the draft.
    if let Some(sp) = spec.as_mut() {
        if sp.draft.fwd.prefill(turn_ids, &sp.draft.model).is_err() {
            spec = None;
        }
    }

    let mut json_c = if cfg.json_mode {
        Some(crate::json::JsonConstraint::new())
    } else {
        None
    };
    let token_texts: Vec<Option<String>> = if json_c.is_some() {
        (0..tok.vocab_size())
            .map(|i| tok.decode_one(i as u32))
            .collect()
    } else {
        Vec::new()
    };

    let mut rng = cfg.seed.filter(|&s| s != 0).unwrap_or_else(rng_seed_from_time);
    let mut recent_tokens: Vec<u32> = Vec::new();

    if let Some(c) = json_c.as_mut() {
        let mut masked = logits.clone();
        if json_mask_step(c, &mut masked, &token_texts, tok) {
            logits = masked;
        }
    }
    let mut next_token = sample_token(&mut logits, &cfg.sampling, &recent_tokens, &mut rng)?;
    if let Some(c) = json_c.as_mut() {
        if let Some(text) = tok.decode_one(next_token) {
            c.advance(&text);
        }
    }
    if !quiet && trace_enabled() {
        eprintln!(
            "[Z.1 DEBUG] first token id: {} decode: {:?}",
            next_token,
            tok.decode_one(next_token)
        );
    }

    let gen_t0 = Instant::now();
    let mut generated = 0usize;
    let mut generated_ids: Vec<u32> = Vec::new();
    let mut draft_rounds = 0usize;
    let mut draft_proposed = 0usize;
    let mut draft_accepted = 0usize;
    let stdout = io::stdout();
    let mut text = String::new();
    if !quiet {
        println!();
    }

    let mut spec_active = spec.is_some() && json_c.is_none();
    loop {
        if tok.is_eos(next_token) {
            break;
        }
        if generated >= cfg.max_new_tokens {
            break;
        }
        if fwd.kv.head >= n_ctx {
            break;
        } // cache full — stop gracefully

        // ─── Speculative round: draft proposes, target verifies in one batch ───
        if spec_active {
            let mut ctx = RoundCtx {
                fwd,
                model,
                tok,
                sampling: &cfg.sampling,
                recent: &recent_tokens,
                rng: &mut rng,
            };
            let round = spec_round(&mut ctx, spec.as_mut().expect("spec active"), next_token)?;
            match round {
                Some(round) => {
                    if !quiet && trace_enabled() {
                        eprintln!(
                            "[Z.1 DIAG] spec round: proposed={} accepted={} hit_eos={}",
                            round.draft_proposed, round.draft_accepted, round.hit_eos
                        );
                    }
                    draft_rounds += 1;
                    draft_proposed += round.draft_proposed;
                    draft_accepted += round.draft_accepted;
                    let budget = cfg.max_new_tokens - generated;
                    let mut hit_stop = round.hit_eos;
                    for (n, &t) in round.tokens.iter().enumerate() {
                        if n >= budget {
                            break;
                        }
                        if tok.is_eos(t) {
                            hit_stop = true;
                            break; // EOS is never emitted
                        }
                        if let Some(piece) = tok.decode_one(t) {
                            if let Some(cb) = on_token.as_deref_mut() {
                                cb(&piece);
                            }
                            if quiet {
                                text.push_str(&piece);
                            } else {
                                let mut handle = stdout.lock();
                                handle.write_all(piece.as_bytes())?;
                                handle.flush()?;
                            }
                        }
                        generated_ids.push(t);
                        recent_tokens.push(t);
                        if recent_tokens.len() > 64 {
                            recent_tokens.remove(0);
                        }
                        generated += 1;
                    }
                    if hit_stop || generated >= cfg.max_new_tokens {
                        break;
                    }
                    next_token = round.next_token;
                    continue;
                }
                None => spec_active = false, // capacity exhausted — plain path
            }
        }

        if let Some(piece) = tok.decode_one(next_token) {
            if let Some(cb) = on_token.as_deref_mut() {
                cb(&piece);
            }
            if quiet {
                text.push_str(&piece);
            } else {
                let mut handle = stdout.lock();
                handle.write_all(piece.as_bytes())?;
                handle.flush()?;
            }
        }

        generated_ids.push(next_token);
        recent_tokens.push(next_token);
        if recent_tokens.len() > 64 {
            recent_tokens.remove(0);
        }

        logits = fwd.decode_one(next_token, model)?;
        generated += 1;

        if let Some(c) = json_c.as_mut() {
            let mut masked = logits.clone();
            if json_mask_step(c, &mut masked, &token_texts, tok) {
                logits = masked;
            }
        }
        next_token = sample_token(&mut logits, &cfg.sampling, &recent_tokens, &mut rng)?;
        if let Some(c) = json_c.as_mut() {
            if let Some(text) = tok.decode_one(next_token) {
                c.advance(&text);
            }
        }
    }

    let generate_ms = gen_t0.elapsed().as_secs_f64() * 1000.0;
    let stats = GenerateStats {
        prompt_tokens: prompt_token_count,
        generated_tokens: generated,
        prompt_ms,
        generate_ms,
        draft_rounds,
        draft_proposed,
        draft_accepted,
    };

    if cfg.print_timing && !quiet {
        eprintln!("{stats}");
    }
    Ok((stats, text, generated_ids))
}

// ── Single-shot generation ──────────────────────────────────────────────────
//
// Resets the KV cache before AND after, so each call starts from a clean
// context. Used by --prompt and --bench.

pub fn generate(
    prompt: &str,
    fwd: &mut ForwardPass,
    model: &MappedModel,
    tok: &Tokenizer,
    cfg: &GenerateConfig,
) -> Result<GenerateStats, GenerateError> {
    if prompt.trim().is_empty() {
        return Err(GenerateError::EmptyPrompt);
    }

    // Ensure a clean slate regardless of prior state
    fwd.reset_kv();

    let prompt_ids: Vec<u32> = if cfg.chat_template {
        build_chat_tokens(prompt, tok)
    } else {
        tok.encode(prompt, cfg.add_bos)
    };
    if prompt_ids.is_empty() {
        return Err(GenerateError::EmptyPrompt);
    }
    if prompt_ids.len() >= cfg.context_len {
        return Err(GenerateError::ContextLengthExceeded {
            max: cfg.context_len,
        });
    }

    let stats = run_generation(&prompt_ids, fwd, model, tok, cfg)?;

    // Reset after so the next single-shot call also starts clean
    fwd.reset_kv();
    Ok(stats)
}

// ── Multi-turn chat generation ────────────────────────────────────────────────
//
// `turn_number` is 0 for the first message in a conversation, 1+ for
// follow-ups. The first turn includes BOS + system prompt; follow-ups are
// just the user message + assistant header, appended to the existing cache.
//
// Does NOT reset the KV cache — conversation history persists until /reset
// (caller calls fwd.reset_kv() explicitly) or the cache fills up
// (ContextFull error).

pub fn generate_turn(
    user_message: &str,
    turn_number: usize,
    fwd: &mut ForwardPass,
    model: &MappedModel,
    tok: &Tokenizer,
    cfg: &GenerateConfig,
) -> Result<GenerateStats, GenerateError> {
    if user_message.trim().is_empty() {
        return Err(GenerateError::EmptyPrompt);
    }

    let turn_ids: Vec<u32> = if turn_number == 0 {
        build_chat_tokens(user_message, tok)
    } else {
        build_followup_chat_tokens(user_message, tok)
    };

    run_generation(&turn_ids, fwd, model, tok, cfg)
}

// ── Llama 3.1 chat template ───────────────────────────────────────────────────

// Special token IDs for Llama 3.1
const T_NEWLINES_LLAMA: u32 = 271; // "\n\n" in llama-3 vocab

/// Which instruct format a model expects, decided by what special tokens
/// actually exist in its vocab (authoritative, arch-string-independent).
#[derive(Clone, Copy, PartialEq, Debug)]
enum ChatFormat {
    ChatML,
    Llama3,
    Gemma,
}

fn detect_chat_format(tok: &Tokenizer) -> ChatFormat {
    if tok.special_id("<start_of_turn>").is_some() {
        ChatFormat::Gemma
    } else if tok.special_id("<|im_start|>").is_some() {
        ChatFormat::ChatML
    } else {
        ChatFormat::Llama3
    }
}

const SYSTEM_PROMPT: &str = "You are a helpful AI assistant.";

/// Build the token sequence for the FIRST turn of a conversation:
/// system + user, plus the assistant-open framing, in the model's own format.
pub fn build_chat_tokens(user_message: &str, tok: &Tokenizer) -> Vec<u32> {
    build_chat_tokens_with_system(user_message, SYSTEM_PROMPT, tok)
}

/// Like `build_chat_tokens`, but with a caller-supplied system prompt. The
/// framing must be deterministic for a given (system, user) pair — prefix
/// KV-cache reuse depends on it.
pub fn build_chat_tokens_with_system(
    user_message: &str,
    system_prompt: &str,
    tok: &Tokenizer,
) -> Vec<u32> {
    match detect_chat_format(tok) {
        ChatFormat::ChatML => build_chatml_first(user_message, system_prompt, tok),
        ChatFormat::Llama3 => build_llama3_first(user_message, system_prompt, tok),
        ChatFormat::Gemma => build_gemma_first(user_message, system_prompt, tok),
    }
}

/// Build a FOLLOW-UP turn: just the new user message + assistant-open framing,
/// with NO BOS and NO system prompt. Appended to the existing KV cache.
pub fn build_followup_chat_tokens(user_message: &str, tok: &Tokenizer) -> Vec<u32> {
    let ids = match detect_chat_format(tok) {
        ChatFormat::ChatML => build_chatml_followup(user_message, tok),
        ChatFormat::Llama3 => build_llama3_followup(user_message, tok),
        ChatFormat::Gemma => build_gemma_followup(user_message, tok),
    };
    if std::env::var("Z1_TOK_TRACE").ok().as_deref() == Some("1") {
        eprintln!("[Z.1 TOKTRACE] followup ids ({}): {:?}", ids.len(), ids);
        let decoded: Vec<String> = ids
            .iter()
            .map(|&id| tok.decode_one(id).unwrap_or_else(|| format!("<{id}>")))
            .collect();
        eprintln!("[Z.1 TOKTRACE] followup decoded: {:?}", decoded);
    }
    ids
}

// ── ChatML (qwen2, and most non-llama instruct models) ──────────────────────
// <|im_start|>role\n{content}<|im_end|>\n ... <|im_start|>assistant\n

fn build_chatml_first(user_message: &str, system_prompt: &str, tok: &Tokenizer) -> Vec<u32> {
    let im_start = tok
        .special_id("<|im_start|>")
        .expect("ChatML: <|im_start|> missing");
    let im_end = tok
        .special_id("<|im_end|>")
        .expect("ChatML: <|im_end|> missing");
    let mut ids: Vec<u32> = Vec::new();

    // System
    ids.push(im_start);
    ids.extend_from_slice(&tok.encode_no_bos(&format!("system\n{system_prompt}")));
    ids.push(im_end);
    ids.extend_from_slice(&tok.encode_no_bos("\n"));

    // User
    ids.push(im_start);
    ids.extend_from_slice(&tok.encode_no_bos(&format!("user\n{user_message}")));
    ids.push(im_end);
    ids.extend_from_slice(&tok.encode_no_bos("\n"));

    // Assistant open
    ids.push(im_start);
    ids.extend_from_slice(&tok.encode_no_bos("assistant\n"));

    ids
}

fn build_chatml_followup(user_message: &str, tok: &Tokenizer) -> Vec<u32> {
    let im_start = tok
        .special_id("<|im_start|>")
        .expect("ChatML: <|im_start|> missing");
    let im_end = tok
        .special_id("<|im_end|>")
        .expect("ChatML: <|im_end|> missing");
    let mut ids: Vec<u32> = Vec::new();

    // Close the model's previous reply, in case its <|im_end|> was consumed as
    // the stop token and never written to the KV cache.
    ids.push(im_end);
    ids.extend_from_slice(&tok.encode_no_bos("\n"));

    ids.push(im_start);
    ids.extend_from_slice(&tok.encode_no_bos(&format!("user\n{user_message}")));
    ids.push(im_end);
    ids.extend_from_slice(&tok.encode_no_bos("\n"));

    ids.push(im_start);
    ids.extend_from_slice(&tok.encode_no_bos("assistant\n"));

    ids
}

// ── Llama 3 (header format) ─────────────────────────────────────────────────
// <|begin_of_text|><|start_header_id|>role<|end_header_id|>\n\n{content}<|eot_id|>

fn build_llama3_first(user_message: &str, system_prompt: &str, tok: &Tokenizer) -> Vec<u32> {
    let bos = tok.special_id("<|begin_of_text|>").unwrap_or(128_000);
    let sh = tok.special_id("<|start_header_id|>").unwrap_or(128_006);
    let eh = tok.special_id("<|end_header_id|>").unwrap_or(128_007);
    let eot = tok.special_id("<|eot_id|>").unwrap_or(128_009);
    let mut ids: Vec<u32> = Vec::new();

    ids.push(bos);

    // System
    ids.push(sh);
    ids.extend_from_slice(&tok.encode_no_bos("system"));
    ids.push(eh);
    ids.extend_from_slice(&tok.encode_no_bos(&format!("\n\n{system_prompt}")));
    ids.push(eot);

    // User
    ids.push(sh);
    ids.extend_from_slice(&tok.encode_no_bos("user"));
    ids.push(eh);
    ids.extend_from_slice(&tok.encode_no_bos(&format!("\n\n{user_message}")));
    ids.push(eot);

    // Assistant open
    ids.push(sh);
    ids.extend_from_slice(&tok.encode_no_bos("assistant"));
    ids.push(eh);
    ids.push(T_NEWLINES_LLAMA);

    ids
}

fn build_llama3_followup(user_message: &str, tok: &Tokenizer) -> Vec<u32> {
    let sh = tok.special_id("<|start_header_id|>").unwrap_or(128_006);
    let eh = tok.special_id("<|end_header_id|>").unwrap_or(128_007);
    let eot = tok.special_id("<|eot_id|>").unwrap_or(128_009);
    let mut ids: Vec<u32> = Vec::new();

    // Close the model's previous reply, in case its <|eot_id|> was consumed as
    // the stop token and never written to the KV cache.
    ids.push(eot);

    ids.push(sh);
    ids.extend_from_slice(&tok.encode_no_bos("user"));
    ids.push(eh);
    ids.extend_from_slice(&tok.encode_no_bos(&format!("\n\n{user_message}")));
    ids.push(eot);

    ids.push(sh);
    ids.extend_from_slice(&tok.encode_no_bos("assistant"));
    ids.push(eh);
    ids.push(T_NEWLINES_LLAMA);

    ids
}

pub fn llama3_chat_template(user_message: &str) -> String {
    // Kept for compatibility but build_chat_tokens is preferred
    user_message.to_string()
}

// ─── Gemma (turn format) ─────────────────────────────────────────────────
// <bos><start_of_turn>user\n{content}<end_of_turn>\n<start_of_turn>model\n
// Gemma has no system role — a system prompt is folded into the first user
// turn, matching llama.cpp's gemma chat template.

fn build_gemma_first(user_message: &str, system_prompt: &str, tok: &Tokenizer) -> Vec<u32> {
    let bos = tok.special_id("<bos>").unwrap_or(2);
    let sot = tok
        .special_id("<start_of_turn>")
        .expect("Gemma: <start_of_turn> missing");
    let eot = tok
        .special_id("<end_of_turn>")
        .expect("Gemma: <end_of_turn> missing");
    let mut ids: Vec<u32> = Vec::new();

    ids.push(bos);
    ids.push(sot);
    ids.extend_from_slice(&tok.encode_no_bos("user\n"));
    if !system_prompt.trim().is_empty() {
        ids.extend_from_slice(&tok.encode_no_bos(&format!("{system_prompt}\n\n")));
    }
    ids.extend_from_slice(&tok.encode_no_bos(user_message));
    ids.push(eot);
    ids.extend_from_slice(&tok.encode_no_bos("\n"));

    ids.push(sot);
    ids.extend_from_slice(&tok.encode_no_bos("model\n"));

    ids
}

fn build_gemma_followup(user_message: &str, tok: &Tokenizer) -> Vec<u32> {
    let sot = tok
        .special_id("<start_of_turn>")
        .expect("Gemma: <start_of_turn> missing");
    let eot = tok
        .special_id("<end_of_turn>")
        .expect("Gemma: <end_of_turn> missing");
    let mut ids: Vec<u32> = Vec::new();

    // Close the model's previous reply, in case its <end_of_turn> was consumed
    // as the stop token and never written to the KV cache.
    ids.push(eot);
    ids.extend_from_slice(&tok.encode_no_bos("\n"));

    ids.push(sot);
    ids.extend_from_slice(&tok.encode_no_bos(&format!("user\n{user_message}")));
    ids.push(eot);
    ids.extend_from_slice(&tok.encode_no_bos("\n"));

    ids.push(sot);
    ids.extend_from_slice(&tok.encode_no_bos("model\n"));

    ids
}

// ── Session (multi-turn) ──────────────────────────────────────────────────────
//
// Tracks turn count so generate_turn() knows whether to include BOS+system.
// The KV cache itself (in ForwardPass) holds the actual conversation state.

pub struct Session {
    pub turn_count: usize,
    pub context_len: usize,
}

impl Session {
    pub fn new(context_len: usize) -> Self {
        Self {
            turn_count: 0,
            context_len,
        }
    }
    pub fn is_empty(&self) -> bool {
        self.turn_count == 0
    }
    pub fn record_turn(&mut self) {
        self.turn_count += 1;
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chat_template_format() {
        let out = llama3_chat_template("Hello");
        assert!(out.contains("Hello"));
    }

    #[test]
    fn generate_stats_display() {
        let stats = GenerateStats {
            prompt_tokens: 20,
            generated_tokens: 100,
            prompt_ms: 500.0,
            generate_ms: 71_000.0,
        ..Default::default()
        };
        assert!((stats.tokens_per_second() - 100.0 / 71.0).abs() < 0.1);
    }

    #[test]
    fn session_turn_tracking() {
        let mut s = Session::new(512);
        assert!(s.is_empty());
        s.record_turn();
        assert!(!s.is_empty());
        assert_eq!(s.turn_count, 1);
    }
}
