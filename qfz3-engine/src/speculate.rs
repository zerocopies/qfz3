// speculate.rs — speculative decoding with a small draft model
//
// The draft model (typically a 0.5B sibling of the target, same tokenizer)
// autoregressively proposes k tokens; the target verifies them in one batched
// forward and accepts the longest prefix it agrees with. Accepted tokens cost
// one batched prefill instead of k+1 sequential target decodes — the ~2x CPU
// decode win. Rejection sampling (Leviathan et al. 2023) makes the output
// distribution identical to plain sampling from the target.
//
// The draft's KV cache mirrors the target's: same absolute positions, same
// head moves (the engine rewinds both to the common prefix each turn), so a
// rejected draft is just a head rewind — stale rows beyond the head are
// masked and overwritten.

use std::path::Path;

use crate::logits::SamplingConfig;
use crate::gguf::GgufHeader;
use crate::graph::{ForwardPass, KVType};
use crate::loader::MappedModel;
use crate::logits::{distribution, residual, sample_from, Distribution};
use crate::tokenizer::Tokenizer;

/// Default number of tokens the draft proposes per verify round.
pub const DEFAULT_DRAFT_TOKENS: usize = 4;

// ─── Pure decision maths (unit-testable, no model needed) ─────────────────────

/// Speculative-sampling accept test: accept the drafted token with probability
/// min(1, p(token)/q(token)). `u` must be uniform in [0, 1).
pub fn accept(p_tok: f32, q_tok: f32, u: f32) -> bool {
    if q_tok <= 0.0 {
        // Draft never proposed this (defensive); accept — p is authoritative.
        return true;
    }
    if p_tok >= q_tok {
        return true;
    }
    u < p_tok / q_tok
}

/// Uniform draw in [0, 1) from the xorshift64 state.
#[inline]
pub fn uniform(rng: &mut u64) -> f32 {
    let x = {
        let mut s = *rng;
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        *rng = s;
        s
    };
    (x >> 11) as f32 / (1u64 << 53) as f32
}

/// Sample the correction token after a rejection: from normalized max(p − q, 0)
/// when that mass is positive, else from p itself.
pub fn sample_correction(p: &Distribution, q: &Distribution, rng: &mut u64) -> u32 {
    match residual(p, q) {
        Some(r) => sample_from(&r, rng),
        None => sample_from(p, rng),
    }
}

// ─── Draft model ──────────────────────────────────────────────────────────────

pub struct DraftModel {
    pub fwd: ForwardPass,
    pub model: MappedModel,
    pub tokenizer: Tokenizer,
}

impl DraftModel {
    /// Load a draft model and check it can speculate for `target_tokenizer`:
    /// token ids must mean the same thing in both models.
    pub fn load(
        path: &str,
        target_tokenizer: &Tokenizer,
        context_len: usize,
        n_threads: Option<usize>,
        kv_type: KVType,
    ) -> Result<Self, String> {
        let p = Path::new(path);
        let header = GgufHeader::from_file(p).map_err(|e| format!("draft model: {e}"))?;
        let model = MappedModel::load(p).map_err(|e| format!("draft mmap: {e}"))?;
        let tokenizer = crate::engine::build_tokenizer_from_header(&header)
            .map_err(|e| format!("draft tokenizer: {e}"))?;
        if tokenizer.vocab_size() != target_tokenizer.vocab_size() {
            return Err(format!(
                "draft model is incompatible with the target: vocab sizes differ \
                 (draft {}, target {}) — speculative decoding needs the same \
                 tokenizer (e.g. Qwen2.5-0.5B drafting for Qwen2.5-1.5B)",
                tokenizer.vocab_size(),
                target_tokenizer.vocab_size()
            ));
        }
        let fwd = ForwardPass::with_threads(&model, context_len as i64, n_threads, kv_type)
            .map_err(|e| format!("draft forward pass: {e}"))?;
        Ok(DraftModel {
            fwd,
            model,
            tokenizer,
        })
    }

    /// Autoregressively propose up to `k` tokens after `start_token`, returning
    /// (token, draft distribution) pairs — the full distribution is needed for
    /// the exact residual correction after a rejection. Stops early on EOS or
    /// when the draft's cache runs out of room. The final proposed token is
    /// sampled but NOT decoded into the draft's cache (the target's verify
    /// batch covers it; the round syncs the draft when it's accepted).
    pub fn propose(
        &mut self,
        start_token: u32,
        sampling: &SamplingConfig,
        recent: &[u32],
        rng: &mut u64,
        k: usize,
    ) -> Vec<(u32, Distribution)> {
        let mut out = Vec::with_capacity(k);
        let mut cur = start_token;
        let n_ctx = self.fwd.kv.n_ctx;
        for _ in 0..k {
            if self.fwd.kv.head >= n_ctx {
                break;
            }
            let mut logits = match self.fwd.decode_one(cur, &self.model) {
                Ok(l) => l,
                Err(_) => break,
            };
            let dist = match distribution(&mut logits, sampling, recent) {
                Ok(d) => d,
                Err(_) => break,
            };
            let tok = sample_from(&dist, rng);
            out.push((tok, dist));
            cur = tok;
            if self.tokenizer.is_eos(tok) {
                break;
            }
        }
        out
    }
}

// ─── Tests ────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::logits::sample_token;

    #[test]
    fn accept_when_target_at_least_as_likely() {
        assert!(accept(0.5, 0.5, 0.999));
        assert!(accept(0.9, 0.1, 0.0));
        // p < q: accept iff u < p/q
        assert!(accept(0.2, 0.8, 0.1));
        assert!(!accept(0.2, 0.8, 0.5));
    }

    #[test]
    fn zero_draft_prob_defensively_accepts() {
        assert!(accept(0.3, 0.0, 0.999));
    }

    #[test]
    fn uniform_in_range() {
        let mut rng = 42u64;
        for _ in 0..1000 {
            let u = uniform(&mut rng);
            assert!((0.0..1.0).contains(&u));
        }
    }

    #[test]
    fn correction_when_p_equals_q_falls_back_to_p() {
        // Identical distributions → residual is empty → sample from p.
        let indices = vec![3usize, 7, 11];
        let probs = vec![0.5f32, 0.3, 0.2];
        let d = Distribution {
            indices: indices.clone(),
            probs: probs.clone(),
        };
        let mut rng = 7u64;
        for _ in 0..50 {
            let t = sample_correction(&d, &d, &mut rng);
            assert!(indices.contains(&(t as usize)));
        }
    }

    #[test]
    fn correction_excludes_rejected_token_when_p_smaller() {
        // p: {A: 0.5, B: 0.5}; q: {A: 1.0} → residual = {B: 1.0}
        let p = Distribution {
            indices: vec![1usize, 2],
            probs: vec![0.5, 0.5],
        };
        let q = Distribution {
            indices: vec![1usize],
            probs: vec![1.0],
        };
        let mut rng = 99u64;
        for _ in 0..50 {
            assert_eq!(sample_correction(&p, &q, &mut rng), 2);
        }
    }

    #[test]
    fn distribution_and_sample_token_agree_on_support() {
        // sample_token must only ever return tokens present in distribution().
        let cfg = SamplingConfig {
            temperature: 0.8,
            top_p: 0.9,
            top_k: Some(5),
            repeat_penalty: 1.0,
            min_p: 0.0,
        };
        let mut rng = 3u64;
        for _ in 0..200 {
            let mut logits: Vec<f32> = (0..100).map(|i| ((i * 37) % 23) as f32 * 0.1).collect();
            let dist = distribution(&mut logits, &cfg, &[]).unwrap();
            let mut logits2: Vec<f32> = (0..100).map(|i| ((i * 37) % 23) as f32 * 0.1).collect();
            let t = sample_token(&mut logits2, &cfg, &[], &mut rng).unwrap();
            assert!(dist.indices.contains(&(t as usize)));
        }
    }
}
