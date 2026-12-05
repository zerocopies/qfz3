/// Z.1 — graph.rs  [Graph-reuse edition]
///
/// Two execution paths:
///   prefill()    — full prompt; local graph rebuilt each call (once per generation)
///   decode_one() — single token; persistent pre-built graph, reused every step
///
/// KV cache tensors are allocated in a proper backend buffer so both
/// ggml_cpy (prefill) and ggml_backend_tensor_set (decode) can write to them.
use std::ffi::c_void;
use std::sync::OnceLock;

/// Returns true if Z1_TRACE=1 is set in the environment. Cached after first call.
/// Gates the [Z.1 DIAG] per-token diagnostic prints — useful during debugging,
/// noisy for normal runs and benchmarks.
fn trace_enabled() -> bool {
    static TRACE: OnceLock<bool> = OnceLock::new();
    *TRACE.get_or_init(|| std::env::var("Z1_TRACE").map(|v| v == "1").unwrap_or(false))
}
use libc::c_int;
use std::fmt;

use anyhow::{bail, Result};

use crate::ggml_ffi::{self as ffi, GgmlInitParams};
use crate::loader::MappedModel;

// ── Error types ───────────────────────────────────────────────────────────────

#[derive(Debug)]
pub enum ForwardError {
    ShapeMismatch { expected: usize, got: usize },
    MissingTensor(String),
    ComputeFailed(i32),
    AllocationFailed(String),
}

impl fmt::Display for ForwardError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ShapeMismatch { expected, got } => {
                write!(f, "shape mismatch: expected {expected}, got {got}")
            }
            Self::MissingTensor(name) => write!(f, "missing tensor: {name}"),
            Self::ComputeFailed(status) => write!(f, "compute failed with status {status}"),
            Self::AllocationFailed(msg) => write!(f, "allocation failed: {msg}"),
        }
    }
}
impl std::error::Error for ForwardError {}

// ── Tensor dims (b3534 layout: ne[4] at byte offset 16) ──────────────────────

unsafe fn tensor_dims(t: *const ffi::ggml_tensor) -> [i64; 4] {
    let p = (t as *const u8).add(16) as *const i64;
    [*p, *p.add(1), *p.add(2), *p.add(3)]
}

// ── Hyperparameters ───────────────────────────────────────────────────────────

pub struct LlamaHparams {
    pub n_vocab: i64,
    pub n_embd: i64,
    pub n_head: i64,
    pub n_head_kv: i64,
    pub n_layer: i64,
    pub n_ff: i64,
    pub n_rot: i64,
    pub freq_base: f32,
    pub rms_norm_eps: f32,
    /// ggml rope mode: 0 = normal (llama), 2 = NEOX (qwen2, phi, etc.)
    pub rope_mode: i32,
}

impl LlamaHparams {
    pub fn from_model(model: &MappedModel) -> Self {
        let arch = model.header.architecture().unwrap_or("llama");
        let meta = &model.header.metadata;
        let get_u32 =
            |key: &str| -> i64 { meta.get(key).and_then(|v| v.as_u32()).unwrap_or(0) as i64 };
        let get_f32 = |key: &str, default: f32| -> f32 {
            meta.get(key)
                .and_then(|v| {
                    if let crate::gguf::GgufValue::F32(f) = v {
                        Some(*f)
                    } else {
                        None
                    }
                })
                .unwrap_or(default)
        };
        // vocab_size is optional GGUF metadata (and was wrongly hardcoded to the
        // llama prefix); fall back to token_embd.weight's second dim, which is
        // authoritative for any arch.
        let n_vocab = {
            let v = get_u32(&format!("{}.vocab_size", arch));
            if v > 0 {
                v
            } else {
                model
                    .tensor("token_embd.weight")
                    .map(|t| unsafe { tensor_dims(t)[1] })
                    .unwrap_or(0)
            }
        };
        LlamaHparams {
            n_vocab,
            n_embd: get_u32(&format!("{}.embedding_length", arch)),
            n_head: get_u32(&format!("{}.attention.head_count", arch)),
            n_head_kv: get_u32(&format!("{}.attention.head_count_kv", arch)),
            n_layer: get_u32(&format!("{}.block_count", arch)),
            n_ff: get_u32(&format!("{}.feed_forward_length", arch)),
            // rope.dimension_count is optional metadata (absent in many qwen2
            // GGUFs); when missing, rope spans the full head dim.
            n_rot: {
                let r = get_u32(&format!("{}.rope.dimension_count", arch));
                if r > 0 {
                    r
                } else {
                    get_u32(&format!("{}.embedding_length", arch))
                        / get_u32(&format!("{}.attention.head_count", arch)).max(1)
                }
            },
            freq_base: get_f32(&format!("{}.rope.freq_base", arch), 500000.0),
            rms_norm_eps: get_f32(&format!("{}.attention.layer_norm_rms_epsilon", arch), 1e-5),
            // [REMEMBER: rope_mode must be 2 (NEOX) for Qwen2 -- Llama uses 0, mixing these silently breaks generation]
            rope_mode: if arch.starts_with("qwen") { 2 } else { 0 },
        }
    }
    pub fn head_dim(&self) -> i64 {
        self.n_embd / self.n_head
    }
}

// ── KV cache ──────────────────────────────────────────────────────────────────
//
// Tensors are allocated in a proper backend buffer (not ggml's internal pool).
// This is required so that both ggml_cpy (prefill, inside graph) and
// ggml_backend_tensor_set (decode, outside graph) can write to them.
//
// Layouts (chosen to match llama.cpp's non-flash-attention KV handling):
//   K cache: [n_head_kv*head_dim, n_ctx+1]  -- value-major, one row per position
//   V cache: [n_ctx+1, n_head_kv*head_dim]  -- position-major
// Position-major V is what lets attention read it as a zero-copy strided view
// whose contraction dim (ne0) is the position axis: mul_mat(v_view, kq) with
// A.ne0 == B.ne0 == kv_len. A value-major V cache cannot be viewed that way
// (ggml views inherit nb0 = element size, so the position axis can't become
// the contraction dim) -- which is exactly the bug the layout probe caught.
//
// [REMEMBER: ggml's dup kernel ABORTS on quantized-src cpy, so quantized
//  cache rows can never be dequantized in-graph -- reads go through mul_mat,
//  which natively consumes quantized src0 and auto-converts the F32 operand.]

/// Storage format of the KV cache. Quantized modes store K as Q8_0/Q4_0 and
/// V as F16 (this ggml can only consume quantized V through flash attention,
/// which the engine doesn't use -- llama.cpp enforces the same restriction).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KVType {
    F32,
    Q8_0,
    Q4_0,
}

impl KVType {
    pub fn parse(s: &str) -> Option<KVType> {
        match s.to_ascii_lowercase().as_str() {
            "f32" | "f16" => Some(KVType::F32),
            "q8_0" => Some(KVType::Q8_0),
            "q4_0" => Some(KVType::Q4_0),
            _ => None,
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            KVType::F32 => "f32",
            KVType::Q8_0 => "q8_0",
            KVType::Q4_0 => "q4_0",
        }
    }

    fn k_type_id(&self) -> i32 {
        match self {
            KVType::F32 => 0,
            KVType::Q8_0 => 8, // GGML_TYPE_Q8_0
            KVType::Q4_0 => 2, // GGML_TYPE_Q4_0
        }
    }

    fn k_quantized(&self) -> bool {
        !matches!(self, KVType::F32)
    }
}

pub struct KVCache {
    pub ctx: *mut ffi::ggml_context,          // tensor descriptors
    pub data_buf: ffi::ggml_backend_buffer_t, // actual data storage
    pub k: Vec<*mut ffi::ggml_tensor>,
    pub v: Vec<*mut ffi::ggml_tensor>,
    pub n_ctx: i64,
    pub head: i64,
    /// Active storage format (may have fallen back from the requested one).
    pub kv_type: KVType,
    /// K tensors: [n_head_kv*head_dim, n_ctx+1], one row per position.
    pub k_row_bytes: usize,
    /// Byte stride of one K head inside a row (view_3d nb2).
    pub k_head_row_bytes: usize,
    /// V tensors: element size (4 f32 / 2 f16).
    pub v_elem: usize,
    /// V tensors: byte stride between positions (also the value-axis step).
    pub v_pos_stride: usize,
    /// V tensors: byte stride of one head (view_3d nb2).
    pub v_head_stride: usize,
    /// Total cache bytes allocated (for /stats).
    pub bytes_total: usize,
}
unsafe impl Send for KVCache {}

impl KVCache {
    /// n_layers  — number of transformer layers
    /// n_head_kv — number of KV heads (e.g. 8 for GQA)
    /// head_dim  — dimension per head (e.g. 128)
    /// n_ctx     — maximum context length
    /// backend   — must be the same backend used by the inference graph
    ///
    /// Each K/V tensor gets one extra scratch row at index n_ctx: the
    /// persistent decode graph copies the current token's K/V there (fixed
    /// offset, in-graph) so self-attention sees it without a rebuild.
    #[allow(clippy::not_unsafe_ptr_arg_deref)]
    pub fn new(
        n_layers: usize,
        n_head_kv: i64,
        head_dim: i64,
        n_ctx: i64,
        backend: ffi::ggml_backend_t,
        kv_type: KVType,
    ) -> Self {
        let vals = (n_head_kv * head_dim) as usize;

        // K storage: one row per position in the cache's own format.
        let k_type_id = kv_type.k_type_id();
        let k_row_bytes = crate::kvquant::row_bytes(k_type_id, vals);
        let k_head_row_bytes = crate::kvquant::row_bytes(k_type_id, head_dim as usize);
        // V storage: position-major; F16 whenever the cache is quantized.
        let v_type_id = if kv_type.k_quantized() { 1 } else { 0 }; // GGML_TYPE_F16 / F32
        let v_elem = if kv_type.k_quantized() { 2 } else { 4 };
        let v_pos_stride = v_elem * ((n_ctx + 1) as usize);
        let v_head_stride = v_pos_stride * head_dim as usize;

        let k_bytes = k_row_bytes * (n_ctx + 1) as usize;
        let v_bytes = v_pos_stride * vals;
        // Pad per-tensor regions to 64 bytes so every backend_tensor_alloc
        // offset stays alignment-safe regardless of block sizes.
        let k_pad = (k_bytes + 63) & !63;
        let v_pad = (v_bytes + 63) & !63;
        let total_data = (k_pad + v_pad) * n_layers + 1024;
        let bytes_total = total_data - 1024;

        // Allocate data in a backend-registered buffer so buffer pointer is non-NULL
        let data_buf = unsafe { ffi::ggml_backend_alloc_buffer(backend, total_data) };
        let buf_base = unsafe { ffi::ggml_backend_buffer_get_base(data_buf) } as usize;

        // Small context for tensor descriptors only (no data in this context)
        let ctx = unsafe {
            ffi::ggml_init(GgmlInitParams {
                mem_size: (n_layers * 2 + 16) * 512,
                mem_buffer: std::ptr::null_mut(),
                no_alloc: true,
            })
        };

        let mut k = Vec::with_capacity(n_layers);
        let mut v = Vec::with_capacity(n_layers);

        for i in 0..n_layers {
            unsafe {
                let kt = ffi::ggml_new_tensor_2d(ctx, k_type_id, vals as i64, n_ctx + 1);
                ffi::ggml_backend_tensor_alloc(
                    data_buf,
                    kt,
                    (buf_base + i * k_pad) as *mut c_void,
                );
                k.push(kt);

                // Position-major: ne = [n_ctx+1, n_head_kv*head_dim]
                let vt = ffi::ggml_new_tensor_2d(ctx, v_type_id, n_ctx + 1, vals as i64);
                ffi::ggml_backend_tensor_alloc(
                    data_buf,
                    vt,
                    (buf_base + n_layers * k_pad + i * v_pad) as *mut c_void,
                );
                v.push(vt);
            }
        }

        // Zero-initialise so unused positions are benign. All-zero bytes are a
        // valid zero in every supported format (f32/f16 +0.0, d=0 blocks).
        let zeros_k = vec![0u8; k_bytes];
        let zeros_v = vec![0u8; v_bytes];
        for i in 0..n_layers {
            unsafe {
                ffi::ggml_backend_tensor_set(
                    k[i],
                    zeros_k.as_ptr() as *const c_void,
                    0,
                    k_bytes,
                );
                ffi::ggml_backend_tensor_set(
                    v[i],
                    zeros_v.as_ptr() as *const c_void,
                    0,
                    v_bytes,
                );
            }
        }

        KVCache {
            ctx,
            data_buf,
            k,
            v,
            n_ctx,
            head: 0,
            kv_type,
            k_row_bytes,
            k_head_row_bytes,
            v_elem,
            v_pos_stride,
            v_head_stride,
            bytes_total,
        }
    }

    pub fn clear(&mut self) {
        self.head = 0;
    }
}

impl Drop for KVCache {
    fn drop(&mut self) {
        unsafe {
            ffi::ggml_free(self.ctx);
            ffi::ggml_backend_buffer_free(self.data_buf);
        }
    }
}

// ── Main graph struct ─────────────────────────────────────────────────────────

pub struct LlamaGraph {
    pub hp: LlamaHparams,
    pub backend: ffi::ggml_backend_t,
    pub kv: KVCache,

    // ── Persistent decode graph (built once on first decode_one call) ─────────
    d_built: bool,
    d_inp_ctx: *mut ffi::ggml_context,
    d_ctx: *mut ffi::ggml_context,
    d_graph: *mut ffi::ggml_cgraph,
    d_galloc: ffi::ggml_gallocr_t,
    d_inp_buf: ffi::ggml_backend_buffer_t,
    d_token: *mut ffi::ggml_tensor,
    d_pos: *mut ffi::ggml_tensor,
    d_mask: *mut ffi::ggml_tensor,
    d_logits: *mut ffi::ggml_tensor,
    d_k_out: Vec<*mut ffi::ggml_tensor>,
    d_v_out: Vec<*mut ffi::ggml_tensor>,
    d_disabled: bool,
    d_verified: bool,
}
unsafe impl Send for LlamaGraph {}

impl LlamaGraph {
    pub fn new(model: &MappedModel, n_ctx: i64) -> Result<Self> {
        Self::with_threads(model, n_ctx, None, KVType::F32)
    }

    /// Like `new`, but overrides the CPU-backend thread count. `None` pins to
    /// the machine's physical core count (falls back to logical parallelism
    /// where the OS doesn't expose physical topology). `kv_type` selects the
    /// KV cache storage format; quantized formats need head_dim and the GQA
    /// row width divisible by the 32-element quant block, so unsupported
    /// geometries silently fall back to F32 with a log line.
    pub fn with_threads(
        model: &MappedModel,
        n_ctx: i64,
        n_threads: Option<usize>,
        kv_type: KVType,
    ) -> Result<Self> {
        let hp = LlamaHparams::from_model(model);
        let backend = unsafe { ffi::ggml_backend_cpu_init() };
        if backend.is_null() {
            bail!("[Z.1 Graph] ggml_backend_cpu_init failed");
        }
        let threads = n_threads
            .filter(|&n| n >= 1)
            .unwrap_or_else(crate::threads::detect_physical_cores);
        unsafe { ffi::ggml_backend_cpu_set_n_threads(backend, threads as c_int) };
        log::info!("[Z.1 Graph] CPU backend threads pinned to {threads}");
        log::info!(
            "[Z.1 Graph] layers={} embd={} heads={}/{} ff={} rot={} freq_base={}",
            hp.n_layer,
            hp.n_embd,
            hp.n_head,
            hp.n_head_kv,
            hp.n_ff,
            hp.n_rot,
            hp.freq_base
        );
        // Q8_0/Q4_0 blocks span 32 consecutive values along ne0; both the K
        // row width (ne0 of the stored tensor) and the per-head split done by
        // the attention views must land on block boundaries.
        let kv_type = if kv_type.k_quantized()
            && (hp.head_dim() % 32 != 0 || (hp.n_head_kv * hp.head_dim()) % 32 != 0)
        {
            log::warn!(
                "[Z.1 Graph] {} KV cache unsupported for head_dim={} n_head_kv={} (needs multiples of 32) -- using f32",
                kv_type.label(),
                hp.head_dim(),
                hp.n_head_kv
            );
            KVType::F32
        } else {
            kv_type
        };

        // Pass backend so KV tensors land in a backend-registered buffer
        let kv = KVCache::new(
            hp.n_layer as usize,
            hp.n_head_kv,
            hp.head_dim(),
            n_ctx,
            backend,
            kv_type,
        );
        log::info!(
            "[Z.1 Graph] KV cache: {} K + {} V, {:.1} MB ({} layers, n_ctx={})",
            kv.kv_type.label(),
            if kv.kv_type.k_quantized() { "f16" } else { "f32" },
            kv.bytes_total as f64 / (1024.0 * 1024.0),
            hp.n_layer,
            n_ctx
        );
        Ok(LlamaGraph {
            hp,
            backend,
            kv,
            d_built: false,
            d_inp_ctx: std::ptr::null_mut(),
            d_ctx: std::ptr::null_mut(),
            d_graph: std::ptr::null_mut(),
            d_galloc: std::ptr::null_mut(),
            d_inp_buf: std::ptr::null_mut(),
            d_token: std::ptr::null_mut(),
            d_pos: std::ptr::null_mut(),
            d_mask: std::ptr::null_mut(),
            d_logits: std::ptr::null_mut(),
            d_k_out: Vec::new(),
            d_v_out: Vec::new(),
            d_disabled: false,
            d_verified: false,
        })
    }

    // ── Build the persistent single-token decode graph ────────────────────────
    //
    // n_tokens=1, kv_len=n_ctx+1 (fixed: full cache + scratch row for self).
    // d_mask gates which cache positions are attended to. K/V for the new
    // token are written into the scratch row (index n_ctx) in-graph before
    // attention runs, and into the real cache slot (kv_head) by Rust after
    // execution, for future steps.

    fn build_decode_graph(&mut self, model: &MappedModel) -> Result<()> {
        let hp = &self.hp;
        let n_ctx = self.kv.n_ctx;
        let hd = hp.head_dim();
        let n_tokens = 1i64;
        let k_row_bytes = self.kv.k_row_bytes;
        let k_head_row_bytes = self.kv.k_head_row_bytes;
        let v_elem = self.kv.v_elem;
        let v_pos_stride = self.kv.v_pos_stride;
        let v_head_stride = self.kv.v_head_stride;

        // Input buffer: token(4B) + gap + pos(4B) + gap + mask((n_ctx+1)×4B)
        let mask_bytes = ((n_ctx + 1) * 4) as usize;
        let inp_buf_size = 128 + mask_bytes + 256;
        let inp_buf = unsafe { ffi::ggml_backend_alloc_buffer(self.backend, inp_buf_size) };
        if inp_buf.is_null() {
            bail!("[Z.1 Decode] input buffer alloc failed");
        }
        let inp_base = unsafe { ffi::ggml_backend_buffer_get_base(inp_buf) } as usize;

        let inp_ctx = unsafe {
            ffi::ggml_init(GgmlInitParams {
                mem_size: 8192,
                mem_buffer: std::ptr::null_mut(),
                no_alloc: true,
            })
        };
        if inp_ctx.is_null() {
            unsafe {
                ffi::ggml_backend_buffer_free(inp_buf);
            }
            bail!("[Z.1 Decode] inp_ctx alloc failed");
        }

        let d_token = unsafe { ffi::ggml_new_tensor_1d(inp_ctx, 26, n_tokens) };
        unsafe {
            ffi::ggml_backend_tensor_alloc(inp_buf, d_token, inp_base as *mut c_void);
        }

        let d_pos = unsafe { ffi::ggml_new_tensor_1d(inp_ctx, 26, n_tokens) };
        unsafe {
            ffi::ggml_backend_tensor_alloc(inp_buf, d_pos, (inp_base + 64) as *mut c_void);
        }

        // mask [n_ctx+1, 1] f32 — added to kq inside soft_max_ext; index
        // n_ctx is the scratch row (self-attention)
        let d_mask = unsafe { ffi::ggml_new_tensor_2d(inp_ctx, 0, n_ctx + 1, 1) };
        unsafe {
            ffi::ggml_backend_tensor_alloc(inp_buf, d_mask, (inp_base + 128) as *mut c_void);
        }

        // Initialise mask: all positions invalid
        let neg_inf = vec![-10000.0f32; (n_ctx + 1) as usize];
        unsafe {
            ffi::ggml_backend_tensor_set(d_mask, neg_inf.as_ptr() as *const c_void, 0, mask_bytes);
        }

        // Compute graph context — persistent for the session
        let ctx = unsafe {
            ffi::ggml_init(GgmlInitParams {
                mem_size: 128 * 1024 * 1024,
                mem_buffer: std::ptr::null_mut(),
                no_alloc: true,
            })
        };
        if ctx.is_null() {
            unsafe {
                ffi::ggml_free(inp_ctx);
                ffi::ggml_backend_buffer_free(inp_buf);
            }
            bail!("[Z.1 Decode] graph ctx alloc failed");
        }

        let graph = unsafe { ffi::ggml_new_graph_custom(ctx, 16384, false) };

        let embd_w = model
            .tensor("token_embd.weight")
            .ok_or_else(|| anyhow::anyhow!("token_embd.weight not found"))?;
        let mut cur = unsafe { ffi::ggml_get_rows(ctx, embd_w, d_token) };

        let mut d_k_out = Vec::with_capacity(hp.n_layer as usize);
        let mut d_v_out = Vec::with_capacity(hp.n_layer as usize);

        for layer in 0..hp.n_layer as usize {
            let t = |name: &str| -> Result<*mut ffi::ggml_tensor> {
                model
                    .layer_tensor(layer, name)
                    .ok_or_else(|| anyhow::anyhow!("blk.{}.{} not found", layer, name))
            };

            // Attention norm + QKV projections
            let normed = unsafe {
                ffi::ggml_mul(
                    ctx,
                    ffi::ggml_rms_norm(ctx, cur, hp.rms_norm_eps),
                    t("attn_norm.weight")?,
                )
            };
            let q = unsafe { ffi::ggml_mul_mat(ctx, t("attn_q.weight")?, normed) };
            let k = unsafe { ffi::ggml_mul_mat(ctx, t("attn_k.weight")?, normed) };
            let v = unsafe { ffi::ggml_mul_mat(ctx, t("attn_v.weight")?, normed) };
            // Optional QKV biases (present in qwen2-family models; absent in llama)
            let q = match model.layer_tensor(layer, "attn_q.bias") {
                Some(b) => unsafe { ffi::ggml_add(ctx, q, b) },
                None => q,
            };
            let k = match model.layer_tensor(layer, "attn_k.bias") {
                Some(b) => unsafe { ffi::ggml_add(ctx, k, b) },
                None => k,
            };
            let v = match model.layer_tensor(layer, "attn_v.bias") {
                Some(b) => unsafe { ffi::ggml_add(ctx, v, b) },
                None => v,
            };

            let q = unsafe { ffi::ggml_reshape_3d(ctx, q, hd, hp.n_head, n_tokens) };
            let k = unsafe { ffi::ggml_reshape_3d(ctx, k, hd, hp.n_head_kv, n_tokens) };
            let v = unsafe { ffi::ggml_reshape_3d(ctx, v, hd, hp.n_head_kv, n_tokens) };

            // RoPE
            let q = unsafe {
                ffi::ggml_rope_ext(
                    ctx,
                    q,
                    d_pos,
                    std::ptr::null_mut(),
                    hp.n_rot as c_int,
                    hp.rope_mode as c_int,
                    131072,
                    hp.freq_base,
                    1.0,
                    0.0,
                    1.0,
                    32.0,
                    1.0,
                )
            };
            let k = unsafe {
                ffi::ggml_rope_ext(
                    ctx,
                    k,
                    d_pos,
                    std::ptr::null_mut(),
                    hp.n_rot as c_int,
                    hp.rope_mode as c_int,
                    131072,
                    hp.freq_base,
                    1.0,
                    0.0,
                    1.0,
                    32.0,
                    1.0,
                )
            };

            // K/V for current token — output tensors written to cache after execution
            let k_flat = unsafe {
                ffi::ggml_reshape_2d(ctx, ffi::ggml_cont(ctx, k), hp.n_head_kv * hd, n_tokens)
            };
            let v_flat = unsafe {
                ffi::ggml_reshape_2d(ctx, ffi::ggml_cont(ctx, v), hp.n_head_kv * hd, n_tokens)
            };
            unsafe {
                ffi::ggml_set_output(k_flat);
                ffi::ggml_set_output(v_flat);
                ffi::ggml_build_forward_expand(graph, k_flat);
                ffi::ggml_build_forward_expand(graph, v_flat);
            }
            d_k_out.push(k_flat);
            d_v_out.push(v_flat);

            // Copy the current token's K/V into the fixed scratch row (index
            // n_ctx) so self-attention sees it. These cpy nodes are expanded
            // before the attention nodes, so ggml executes them first.
            let k_scratch = unsafe {
                ffi::ggml_view_2d(
                    ctx,
                    self.kv.k[layer],
                    hp.n_head_kv * hd,
                    1,
                    k_row_bytes,
                    n_ctx as usize * k_row_bytes,
                )
            };
            // V cache is position-major, so the scratch "row" is a single
            // position (column of values); the f32 [vals, 1] output is
            // transposed to [1, vals] before the copy.
            let v_scratch = unsafe {
                ffi::ggml_view_2d(
                    ctx,
                    self.kv.v[layer],
                    1,
                    hp.n_head_kv * hd,
                    v_pos_stride,
                    n_ctx as usize * v_elem,
                )
            };
            let v_flat_t = unsafe { ffi::ggml_transpose(ctx, v_flat) };
            let k_cpy = unsafe { ffi::ggml_cpy(ctx, k_flat, k_scratch) };
            let v_cpy = unsafe { ffi::ggml_cpy(ctx, v_flat_t, v_scratch) };
            unsafe {
                ffi::ggml_build_forward_expand(graph, k_cpy);
                ffi::ggml_build_forward_expand(graph, v_cpy);
            }

            // Read the full cache (history + scratch row) as strided 3d views —
            // zero-copy, same logical layout as forward()'s reshape+permute
            // chains: K [hd, n_ctx+1, n_head_kv], V [n_ctx+1, hd, n_head_kv].
            let k_cache = self.kv.k[layer];
            let v_cache = self.kv.v[layer];
            let k_perm = unsafe {
                ffi::ggml_view_3d(
                    ctx,
                    k_cache,
                    hd,
                    n_ctx + 1,
                    hp.n_head_kv,
                    k_row_bytes,
                    k_head_row_bytes,
                    0,
                )
            };
            // Position-major V: view(l, d, h) = V[position l, value h*hd + d],
            // so mul_mat contracts over positions directly.
            let v_perm = unsafe {
                ffi::ggml_view_3d(
                    ctx,
                    v_cache,
                    n_ctx + 1,
                    hd,
                    hp.n_head_kv,
                    v_pos_stride,
                    v_head_stride,
                    0,
                )
            };

            // Attention — mask applied inside soft_max_ext
            let scale = 1.0 / (hd as f32).sqrt();
            let q_perm = unsafe { ffi::ggml_permute(ctx, q, 0, 2, 1, 3) };

            let kq = unsafe { ffi::ggml_scale(ctx, ffi::ggml_mul_mat(ctx, k_perm, q_perm), scale) };
            let kq = unsafe { ffi::ggml_soft_max_ext(ctx, kq, d_mask, 1.0, 0.0) };
            let av = unsafe { ffi::ggml_mul_mat(ctx, v_perm, kq) };
            let av = unsafe {
                ffi::ggml_reshape_2d(
                    ctx,
                    ffi::ggml_cont(ctx, ffi::ggml_permute(ctx, av, 0, 2, 1, 3)),
                    hp.n_embd,
                    n_tokens,
                )
            };

            let attn = unsafe { ffi::ggml_mul_mat(ctx, t("attn_output.weight")?, av) };
            cur = unsafe { ffi::ggml_add(ctx, cur, attn) };

            // FFN SwiGLU
            let ffn_in = unsafe {
                ffi::ggml_mul(
                    ctx,
                    ffi::ggml_rms_norm(ctx, cur, hp.rms_norm_eps),
                    t("ffn_norm.weight")?,
                )
            };
            let gate = unsafe {
                ffi::ggml_silu(ctx, ffi::ggml_mul_mat(ctx, t("ffn_gate.weight")?, ffn_in))
            };
            let up = unsafe { ffi::ggml_mul_mat(ctx, t("ffn_up.weight")?, ffn_in) };
            let ffn = unsafe {
                ffi::ggml_mul_mat(ctx, t("ffn_down.weight")?, ffi::ggml_mul(ctx, gate, up))
            };
            cur = unsafe { ffi::ggml_add(ctx, cur, ffn) };
        }

        // Final norm + lm_head
        let out_norm = model
            .tensor("output_norm.weight")
            .ok_or_else(|| anyhow::anyhow!("output_norm.weight not found"))?;
        cur =
            unsafe { ffi::ggml_mul(ctx, ffi::ggml_rms_norm(ctx, cur, hp.rms_norm_eps), out_norm) };
        let lm_head = model
            .tensor("output.weight")
            .or_else(|| model.tensor("token_embd.weight"))
            .ok_or_else(|| anyhow::anyhow!("output.weight or token_embd.weight not found"))?;
        let d_logits = unsafe { ffi::ggml_mul_mat(ctx, lm_head, cur) };
        unsafe {
            ffi::ggml_set_output(d_logits);
            ffi::ggml_build_forward_expand(graph, d_logits);
        }

        // Allocate intermediates — one-time cost
        let buft = unsafe { ffi::ggml_backend_cpu_buffer_type() };
        let galloc = unsafe { ffi::ggml_gallocr_new(buft) };
        if galloc.is_null() {
            unsafe {
                ffi::ggml_free(inp_ctx);
                ffi::ggml_free(ctx);
                ffi::ggml_backend_buffer_free(inp_buf);
            }
            bail!("[Z.1 Decode] gallocr_new failed");
        }
        let ok = unsafe { ffi::ggml_gallocr_alloc_graph(galloc, graph) };
        if !ok {
            unsafe {
                ffi::ggml_gallocr_free(galloc);
                ffi::ggml_free(inp_ctx);
                ffi::ggml_free(ctx);
                ffi::ggml_backend_buffer_free(inp_buf);
            }
            bail!("[Z.1 Decode] gallocr_alloc_graph failed");
        }

        self.d_inp_ctx = inp_ctx;
        self.d_ctx = ctx;
        self.d_graph = graph;
        self.d_galloc = galloc;
        self.d_inp_buf = inp_buf;
        self.d_token = d_token;
        self.d_pos = d_pos;
        self.d_mask = d_mask;
        self.d_logits = d_logits;
        self.d_k_out = d_k_out;
        self.d_v_out = d_v_out;
        self.d_built = true;

        log::info!(
            "[Z.1 Decode] persistent decode graph built (n_ctx={}, layers={})",
            n_ctx,
            hp.n_layer
        );
        Ok(())
    }

    // ── Execute the persistent decode graph for one token ─────────────────────

    fn execute_decode(&mut self, token_id: u32, model: &MappedModel) -> Result<Vec<f32>> {
        if !self.d_built {
            self.build_decode_graph(model)?;
        }

        let hp = &self.hp;
        let hd = hp.head_dim();
        let n_ctx = self.kv.n_ctx;
        let kv_head = self.kv.head;

        if kv_head >= n_ctx {
            bail!("[Z.1 Decode] KV cache full ({}/{})", kv_head, n_ctx);
        }

        // Update inputs
        let tok = token_id as i32;
        unsafe {
            ffi::ggml_backend_tensor_set(self.d_token, &tok as *const i32 as *const c_void, 0, 4);
        }

        let pos = kv_head as i32;
        unsafe {
            ffi::ggml_backend_tensor_set(self.d_pos, &pos as *const i32 as *const c_void, 0, 4);
        }

        // Update mask: kv_head history positions + scratch row (self) valid,
        // everything else masked (-1e4)
        let mask_bytes = ((n_ctx + 1) * 4) as usize;
        let mut mask = vec![-10000.0f32; (n_ctx + 1) as usize];
        for m in mask.iter_mut().take(kv_head as usize) {
            *m = 0.0;
        }
        mask[n_ctx as usize] = 0.0;
        unsafe {
            ffi::ggml_backend_tensor_set(
                self.d_mask,
                mask.as_ptr() as *const c_void,
                0,
                mask_bytes,
            );
        }

        // Execute — no graph rebuild, no realloc
        let status = unsafe { ffi::ggml_backend_graph_compute(self.backend, self.d_graph) };
        if status != 0 {
            bail!("[Z.1 Decode] compute failed status={}", status);
        }

        // Write K/V for this token into the cache at position kv_head. The
        // graph already copied both into the fixed scratch rows in-graph; the
        // real slot's offset moves every step, so it is written from Rust in
        // the cache's own storage format.
        let kv_elem = (hp.n_head_kv * hd) as usize;
        let k_row_bytes = self.kv.k_row_bytes;
        let v_elem = self.kv.v_elem;
        let v_pos_stride = self.kv.v_pos_stride;
        let mut buf = vec![0.0f32; kv_elem];
        let mut kq_bytes = vec![0u8; k_row_bytes];
        let mut vh = [0u8; 2];
        for layer in 0..hp.n_layer as usize {
            unsafe {
                ffi::ggml_backend_tensor_get(
                    self.d_k_out[layer],
                    buf.as_mut_ptr() as *mut c_void,
                    0,
                    kv_elem * 4,
                );
                match self.kv.kv_type {
                    KVType::F32 => {
                        ffi::ggml_backend_tensor_set(
                            self.kv.k[layer],
                            buf.as_ptr() as *const c_void,
                            kv_head as usize * k_row_bytes,
                            k_row_bytes,
                        );
                    }
                    KVType::Q8_0 | KVType::Q4_0 => {
                        if self.kv.kv_type == KVType::Q8_0 {
                            crate::kvquant::quantize_row_q8_0(&buf, &mut kq_bytes);
                        } else {
                            crate::kvquant::quantize_row_q4_0(&buf, &mut kq_bytes);
                        }
                        ffi::ggml_backend_tensor_set(
                            self.kv.k[layer],
                            kq_bytes.as_ptr() as *const c_void,
                            kv_head as usize * k_row_bytes,
                            k_row_bytes,
                        );
                    }
                }

                ffi::ggml_backend_tensor_get(
                    self.d_v_out[layer],
                    buf.as_mut_ptr() as *mut c_void,
                    0,
                    kv_elem * 4,
                );
                // Position-major V: each value lives at its own strided offset.
                for (i, &val) in buf.iter().enumerate() {
                    let off = kv_head as usize * v_elem + i * v_pos_stride;
                    if v_elem == 2 {
                        let h = crate::kvquant::f32_to_f16(val).to_le_bytes();
                        vh.copy_from_slice(&h);
                        ffi::ggml_backend_tensor_set(
                            self.kv.v[layer],
                            vh.as_ptr() as *const c_void,
                            off,
                            2,
                        );
                    } else {
                        ffi::ggml_backend_tensor_set(
                            self.kv.v[layer],
                            &val as *const f32 as *const c_void,
                            off,
                            4,
                        );
                    }
                }
            }
        }

        self.kv.head = (kv_head + 1).min(n_ctx);

        // Read logits
        let n_vocab = hp.n_vocab as usize;
        let mut out = vec![0.0f32; n_vocab];
        unsafe {
            ffi::ggml_backend_tensor_get(
                self.d_logits,
                out.as_mut_ptr() as *mut c_void,
                0,
                n_vocab * 4,
            );
        }

        // ── DIAGNOSTIC: decode step state + argmax (Z1_TRACE=1) ────────────────
        if trace_enabled() {
            let (amax, mval) =
                out.iter()
                    .enumerate()
                    .fold(
                        (0usize, f32::MIN),
                        |(bi, bv), (i, &v)| if v > bv { (i, v) } else { (bi, bv) },
                    );
            // First few elements of mask, to verify it's not all -10000
            let mut mask_sample = vec![0.0f32; 4];
            unsafe {
                ffi::ggml_backend_tensor_get(
                    self.d_mask,
                    mask_sample.as_mut_ptr() as *mut c_void,
                    0,
                    16,
                );
            }
            eprintln!("[Z.1 DIAG] decode: token_in={} kv_head={} pos={} new_kv_head={} mask[0..4]={:?} argmax={} val={:.3}",
                tok, kv_head, pos, self.kv.head, mask_sample, amax, mval);
        }

        Ok(out)
    }

    // ── Prefill: full prompt, local graph (rebuilt each call) ─────────────────

    pub fn forward(&mut self, model: &MappedModel, tokens: &[i32], pos: i32) -> Result<Vec<f32>> {
        self.forward_impl(model, tokens, pos, false)
    }

    /// Forward over every position, returning per-position logits. Used by
    /// speculative verification, which needs a target distribution at each
    /// drafted position, not just the last.
    pub fn forward_all(
        &mut self,
        model: &MappedModel,
        tokens: &[i32],
        pos: i32,
    ) -> Result<Vec<Vec<f32>>> {
        let flat = self.forward_impl(model, tokens, pos, true)?;
        let n_vocab = self.hp.n_vocab as usize;
        Ok(flat.chunks_exact(n_vocab).map(|c| c.to_vec()).collect())
    }

    fn forward_impl(
        &mut self,
        model: &MappedModel,
        tokens: &[i32],
        pos: i32,
        project_all: bool,
    ) -> Result<Vec<f32>> {
        let hp = &self.hp;
        let n_tokens = tokens.len() as i64;
        let tok_bytes = n_tokens as usize * 4;
        let kv_head_pf = self.kv.head;
        let kv_len_pf = kv_head_pf + n_tokens;
        let mask_bytes = (kv_len_pf * n_tokens) as usize * 4;
        let inp_buf = unsafe {
            ffi::ggml_backend_alloc_buffer(self.backend, tok_bytes * 2 + mask_bytes + 384)
        };
        if inp_buf.is_null() {
            bail!("[Z.1 Graph] ggml_backend_alloc_buffer failed");
        }
        let inp_base = unsafe { ffi::ggml_backend_buffer_get_base(inp_buf) } as usize;

        let inp_ctx = unsafe {
            ffi::ggml_init(GgmlInitParams {
                mem_size: 4096,
                mem_buffer: std::ptr::null_mut(),
                no_alloc: true,
            })
        };
        if inp_ctx.is_null() {
            unsafe {
                ffi::ggml_backend_buffer_free(inp_buf);
            }
            bail!("[Z.1 Graph] inp_ctx alloc failed");
        }

        let inp_tokens = unsafe { ffi::ggml_new_tensor_1d(inp_ctx, 26, n_tokens) };
        unsafe {
            ffi::ggml_backend_tensor_alloc(inp_buf, inp_tokens, inp_base as *mut c_void);
            ffi::ggml_backend_tensor_set(
                inp_tokens,
                tokens.as_ptr() as *const c_void,
                0,
                tok_bytes,
            );
        }

        let pos_offset = (tok_bytes + 63) & !63;
        let positions: Vec<i32> = (pos..pos + n_tokens as i32).collect();
        let inp_pos = unsafe { ffi::ggml_new_tensor_1d(inp_ctx, 26, n_tokens) };
        unsafe {
            ffi::ggml_backend_tensor_alloc(
                inp_buf,
                inp_pos,
                (inp_base + pos_offset) as *mut c_void,
            );
            ffi::ggml_backend_tensor_set(
                inp_pos,
                positions.as_ptr() as *const c_void,
                0,
                tok_bytes,
            );
        }
        // Causal mask [kv_len, n_tokens]: query i sees keys 0..=kv_head+i.
        let mask_offset = ((pos_offset + tok_bytes) + 63) & !63;
        let inp_mask = unsafe { ffi::ggml_new_tensor_2d(inp_ctx, 0, kv_len_pf, n_tokens) };
        {
            let mut mask = vec![0.0f32; (kv_len_pf * n_tokens) as usize];
            for i in 0..n_tokens {
                for j in (kv_head_pf + i + 1)..kv_len_pf {
                    mask[(i * kv_len_pf + j) as usize] = f32::NEG_INFINITY;
                }
            }
            unsafe {
                ffi::ggml_backend_tensor_alloc(
                    inp_buf,
                    inp_mask,
                    (inp_base + mask_offset) as *mut c_void,
                );
                ffi::ggml_backend_tensor_set(
                    inp_mask,
                    mask.as_ptr() as *const c_void,
                    0,
                    mask_bytes,
                );
            }
        }

        let ctx = unsafe {
            ffi::ggml_init(GgmlInitParams {
                mem_size: 64 * 1024 * 1024,
                mem_buffer: std::ptr::null_mut(),
                no_alloc: true,
            })
        };
        if ctx.is_null() {
            unsafe {
                ffi::ggml_free(inp_ctx);
                ffi::ggml_backend_buffer_free(inp_buf);
            }
            bail!("[Z.1 Graph] graph ctx alloc failed");
        }

        let graph = unsafe { ffi::ggml_new_graph_custom(ctx, 8192, false) };

        let embd_w = model
            .tensor("token_embd.weight")
            .ok_or_else(|| anyhow::anyhow!("token_embd.weight not found"))?;
        let mut cur = unsafe { ffi::ggml_get_rows(ctx, embd_w, inp_tokens) };

        let hd = hp.head_dim();
        let kv_head = self.kv.head;
        let kv_len = kv_head + n_tokens;
        let k_row_bytes = self.kv.k_row_bytes;
        let k_head_row_bytes = self.kv.k_head_row_bytes;
        let v_elem = self.kv.v_elem;
        let v_pos_stride = self.kv.v_pos_stride;
        let v_head_stride = self.kv.v_head_stride;

        if kv_len > self.kv.n_ctx {
            unsafe {
                ffi::ggml_free(ctx);
                ffi::ggml_free(inp_ctx);
                ffi::ggml_backend_buffer_free(inp_buf);
            }
            bail!(
                "[Z.1 Graph] KV cache overflow: {} > {}",
                kv_len,
                self.kv.n_ctx
            );
        }

        for layer in 0..hp.n_layer as usize {
            let t = |name: &str| -> Result<*mut ffi::ggml_tensor> {
                model
                    .layer_tensor(layer, name)
                    .ok_or_else(|| anyhow::anyhow!("blk.{}.{} not found", layer, name))
            };

            let normed = unsafe {
                ffi::ggml_mul(
                    ctx,
                    ffi::ggml_rms_norm(ctx, cur, hp.rms_norm_eps),
                    t("attn_norm.weight")?,
                )
            };
            let q = unsafe { ffi::ggml_mul_mat(ctx, t("attn_q.weight")?, normed) };
            let k = unsafe { ffi::ggml_mul_mat(ctx, t("attn_k.weight")?, normed) };
            let v = unsafe { ffi::ggml_mul_mat(ctx, t("attn_v.weight")?, normed) };
            // Optional QKV biases (present in qwen2-family models; absent in llama)
            let q = match model.layer_tensor(layer, "attn_q.bias") {
                Some(b) => unsafe { ffi::ggml_add(ctx, q, b) },
                None => q,
            };
            let k = match model.layer_tensor(layer, "attn_k.bias") {
                Some(b) => unsafe { ffi::ggml_add(ctx, k, b) },
                None => k,
            };
            let v = match model.layer_tensor(layer, "attn_v.bias") {
                Some(b) => unsafe { ffi::ggml_add(ctx, v, b) },
                None => v,
            };

            let q = unsafe { ffi::ggml_reshape_3d(ctx, q, hd, hp.n_head, n_tokens) };
            let k = unsafe { ffi::ggml_reshape_3d(ctx, k, hd, hp.n_head_kv, n_tokens) };
            let v = unsafe { ffi::ggml_reshape_3d(ctx, v, hd, hp.n_head_kv, n_tokens) };

            let q = unsafe {
                ffi::ggml_rope_ext(
                    ctx,
                    q,
                    inp_pos,
                    std::ptr::null_mut(),
                    hp.n_rot as c_int,
                    hp.rope_mode as c_int,
                    131072,
                    hp.freq_base,
                    1.0,
                    0.0,
                    1.0,
                    32.0,
                    1.0,
                )
            };
            let k = unsafe {
                ffi::ggml_rope_ext(
                    ctx,
                    k,
                    inp_pos,
                    std::ptr::null_mut(),
                    hp.n_rot as c_int,
                    hp.rope_mode as c_int,
                    131072,
                    hp.freq_base,
                    1.0,
                    0.0,
                    1.0,
                    32.0,
                    1.0,
                )
            };

            // Write K/V into cache via ggml_cpy
            let k_flat = unsafe {
                ffi::ggml_reshape_2d(ctx, ffi::ggml_cont(ctx, k), hp.n_head_kv * hd, n_tokens)
            };
            let v_flat = unsafe {
                ffi::ggml_reshape_2d(ctx, ffi::ggml_cont(ctx, v), hp.n_head_kv * hd, n_tokens)
            };

            let k_write = unsafe {
                ffi::ggml_view_2d(
                    ctx,
                    self.kv.k[layer],
                    hp.n_head_kv * hd,
                    n_tokens,
                    k_row_bytes,
                    kv_head as usize * k_row_bytes,
                )
            };
            // V cache is position-major: the [vals, n_tokens] f32 block is
            // transposed to [n_tokens, vals] so one cache row per token lands
            // in the position-major layout.
            let v_write = unsafe {
                ffi::ggml_view_2d(
                    ctx,
                    self.kv.v[layer],
                    n_tokens,
                    hp.n_head_kv * hd,
                    v_pos_stride,
                    kv_head as usize * v_elem,
                )
            };
            let v_flat_t = unsafe { ffi::ggml_transpose(ctx, v_flat) };

            let k_cpy = unsafe { ffi::ggml_cpy(ctx, k_flat, k_write) };
            let v_cpy = unsafe { ffi::ggml_cpy(ctx, v_flat_t, v_write) };
            unsafe {
                ffi::ggml_build_forward_expand(graph, k_cpy);
                ffi::ggml_build_forward_expand(graph, v_cpy);
            }

            // Read K/V history [0..kv_len] as zero-copy strided views --
            // identical semantics to the decode graph's attention inputs, and
            // valid for every cache format (mul_mat consumes quantized src0
            // natively and auto-converts the F32 operand).
            let scale = 1.0 / (hd as f32).sqrt();
            let q_perm = unsafe { ffi::ggml_permute(ctx, q, 0, 2, 1, 3) };
            let k_perm = unsafe {
                ffi::ggml_view_3d(
                    ctx,
                    self.kv.k[layer],
                    hd,
                    kv_len,
                    hp.n_head_kv,
                    k_row_bytes,
                    k_head_row_bytes,
                    0,
                )
            };
            let v_perm = unsafe {
                ffi::ggml_view_3d(
                    ctx,
                    self.kv.v[layer],
                    kv_len,
                    hd,
                    hp.n_head_kv,
                    v_pos_stride,
                    v_head_stride,
                    0,
                )
            };

            let kq = unsafe { ffi::ggml_scale(ctx, ffi::ggml_mul_mat(ctx, k_perm, q_perm), scale) };
            let kq = unsafe { ffi::ggml_soft_max_ext(ctx, kq, inp_mask, 1.0, 0.0) };
            let av = unsafe { ffi::ggml_mul_mat(ctx, v_perm, kq) };
            let av = unsafe {
                ffi::ggml_reshape_2d(
                    ctx,
                    ffi::ggml_cont(ctx, ffi::ggml_permute(ctx, av, 0, 2, 1, 3)),
                    hp.n_embd,
                    n_tokens,
                )
            };

            let attn = unsafe { ffi::ggml_mul_mat(ctx, t("attn_output.weight")?, av) };
            cur = unsafe { ffi::ggml_add(ctx, cur, attn) };

            let ffn_in = unsafe {
                ffi::ggml_mul(
                    ctx,
                    ffi::ggml_rms_norm(ctx, cur, hp.rms_norm_eps),
                    t("ffn_norm.weight")?,
                )
            };
            let gate = unsafe {
                ffi::ggml_silu(ctx, ffi::ggml_mul_mat(ctx, t("ffn_gate.weight")?, ffn_in))
            };
            let up = unsafe { ffi::ggml_mul_mat(ctx, t("ffn_up.weight")?, ffn_in) };
            let ffn = unsafe {
                ffi::ggml_mul_mat(ctx, t("ffn_down.weight")?, ffi::ggml_mul(ctx, gate, up))
            };
            cur = unsafe { ffi::ggml_add(ctx, cur, ffn) };
        }

        let out_norm = model
            .tensor("output_norm.weight")
            .ok_or_else(|| anyhow::anyhow!("output_norm.weight not found"))?;
        cur =
            unsafe { ffi::ggml_mul(ctx, ffi::ggml_rms_norm(ctx, cur, hp.rms_norm_eps), out_norm) };

        let lm_head = model
            .tensor("output.weight")
            .or_else(|| model.tensor("token_embd.weight"))
            .ok_or_else(|| anyhow::anyhow!("output.weight or token_embd.weight not found"))?;
        // project_all=false runs only the final token's hidden state through
        // the lm_head (prefill cost); true projects every position (speculative
        // verification needs a distribution per position). cur is [n_embd,
        // n_tokens]; the projection output is [n_vocab, n_positions].
        let proj_in = if project_all {
            cur
        } else {
            unsafe {
                let row_bytes = ffi::ggml_element_size(cur) * hp.n_embd as usize;
                ffi::ggml_view_2d(
                    ctx,
                    cur,
                    hp.n_embd,
                    1,
                    row_bytes,
                    row_bytes * (n_tokens as usize - 1),
                )
            }
        };
        let logits = unsafe { ffi::ggml_mul_mat(ctx, lm_head, proj_in) };
        unsafe {
            ffi::ggml_set_output(logits);
            ffi::ggml_build_forward_expand(graph, logits);
        }
        let buft = unsafe { ffi::ggml_backend_cpu_buffer_type() };
        let galloc = unsafe { ffi::ggml_gallocr_new(buft) };
        if galloc.is_null() {
            unsafe {
                ffi::ggml_free(ctx);
                ffi::ggml_free(inp_ctx);
                ffi::ggml_backend_buffer_free(inp_buf);
            }
            bail!("[Z.1 Graph] gallocr_new failed");
        }
        let ok = unsafe { ffi::ggml_gallocr_alloc_graph(galloc, graph) };
        if !ok {
            unsafe {
                ffi::ggml_gallocr_free(galloc);
                ffi::ggml_free(ctx);
                ffi::ggml_free(inp_ctx);
                ffi::ggml_backend_buffer_free(inp_buf);
            }
            bail!("[Z.1 Graph] gallocr_alloc_graph failed");
        }

        let status = unsafe { ffi::ggml_backend_graph_compute(self.backend, graph) };
        if status != 0 {
            unsafe {
                ffi::ggml_gallocr_free(galloc);
                ffi::ggml_free(ctx);
                ffi::ggml_free(inp_ctx);
                ffi::ggml_backend_buffer_free(inp_buf);
            }
            bail!("[Z.1 Graph] compute failed status={}", status);
        }

        self.kv.head = kv_len.min(self.kv.n_ctx);

        let n_vocab = hp.n_vocab as usize;
        let n_proj = if project_all { n_tokens as usize } else { 1 };
        let mut out = vec![0.0f32; n_vocab * n_proj];
        unsafe {
            ffi::ggml_backend_tensor_get(
                logits,
                out.as_mut_ptr() as *mut c_void,
                0,
                n_vocab * n_proj * 4,
            );
        }

        // ── DIAGNOSTIC: argmax of prefill output (Z1_TRACE=1) ───────────────────
        if trace_enabled() {
            let diag = &out[out.len() - n_vocab..];
            let (amax, mval) =
                diag.iter()
                    .enumerate()
                    .fold(
                        (0usize, f32::MIN),
                        |(bi, bv), (i, &v)| if v > bv { (i, v) } else { (bi, bv) },
                    );
            eprintln!("[Z.1 DIAG] prefill done: kv_head_before={} kv_len={} new_kv_head={} argmax={} val={:.3}",
                kv_head, kv_len, self.kv.head, amax, mval);
        }

        unsafe {
            ffi::ggml_gallocr_free(galloc);
            ffi::ggml_free(ctx);
            ffi::ggml_free(inp_ctx);
            ffi::ggml_backend_buffer_free(inp_buf);
        }
        Ok(out)
    }

    pub fn reset_kv(&mut self) {
        self.kv.clear();
    }

    pub fn prefill(
        &mut self,
        token_ids: &[u32],
        model: &MappedModel,
    ) -> Result<Vec<f32>, ForwardError> {
        if token_ids.is_empty() {
            return Err(ForwardError::AllocationFailed(
                "empty token sequence".into(),
            ));
        }
        let tokens: Vec<i32> = token_ids.iter().map(|&t| t as i32).collect();
        // [REMEMBER: pos must be self.kv.head, not a hardcoded 0 -- hardcoding 0 was
        // the real root cause of broken multi-turn, correct only by coincidence on
        // the first turn since kv.head starts at 0 there]
        let pos = self.kv.head as i32;
        self.forward(model, &tokens, pos)
            .map_err(|e| ForwardError::AllocationFailed(e.to_string()))
    }

    /// Single-token decode. Uses the persistent pre-built graph (no rebuild,
    /// no realloc per step). On the first call, logits are verified against
    /// the per-call rebuild path; any mismatch permanently falls back, so a
    /// persistent-graph defect degrades to the proven path instead of
    /// corrupting generation.
    pub fn decode_one(
        &mut self,
        token_id: u32,
        model: &MappedModel,
    ) -> Result<Vec<f32>, ForwardError> {
        if self.d_disabled {
            return self
                .forward(model, &[token_id as i32], self.kv.head as i32)
                .map_err(|e| ForwardError::AllocationFailed(e.to_string()));
        }
        let kv_head = self.kv.head;
        let p_logits = match self.execute_decode(token_id, model) {
            Ok(l) => l,
            Err(e) => {
                log::warn!(
                    "[Z.1 Decode] persistent graph failed ({}); falling back to per-call graph",
                    e
                );
                self.d_disabled = true;
                return self
                    .forward(model, &[token_id as i32], self.kv.head as i32)
                    .map_err(|e| ForwardError::AllocationFailed(e.to_string()));
            }
        };
        if !self.d_verified {
            self.d_verified = true;
            // Re-run the same token through the rebuild path. execute_decode
            // already wrote this token's K/V at kv_head and advanced head to
            // kv_head+1; rewinding and re-running forward() rewrites the
            // identical K/V at the identical slot, so cache state is
            // consistent whichever result we keep.
            self.kv.head = kv_head;
            match self.forward(model, &[token_id as i32], kv_head as i32) {
                Ok(r_logits) => {
                    let max_diff = p_logits
                        .iter()
                        .zip(r_logits.iter())
                        .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
                    let argmax = |v: &[f32]| {
                        v.iter()
                            .enumerate()
                            .fold((0usize, f32::MIN), |(bi, bv), (i, &x)| {
                                if x > bv { (i, x) } else { (bi, bv) }
                            })
                            .0
                    };
                    if argmax(&p_logits) != argmax(&r_logits) || max_diff > 0.05 {
                        log::warn!(
                            "[Z.1 Decode] parity check failed (max|Δ|={max_diff:.3e}); \
                             persistent graph disabled"
                        );
                        self.d_disabled = true;
                        return Ok(r_logits);
                    }
                    log::info!(
                        "[Z.1 Decode] parity check passed (max|Δ|={max_diff:.2e}); \
                         persistent graph active"
                    );
                }
                Err(e) => {
                    log::warn!(
                        "[Z.1 Decode] parity rebuild failed ({}); keeping persistent result",
                        e
                    );
                    self.kv.head = (kv_head + 1).min(self.kv.n_ctx);
                }
            }
        }
        Ok(p_logits)
    }
}

impl Drop for LlamaGraph {
    fn drop(&mut self) {
        if self.d_built {
            unsafe {
                ffi::ggml_gallocr_free(self.d_galloc);
                ffi::ggml_free(self.d_ctx);
                ffi::ggml_free(self.d_inp_ctx);
                ffi::ggml_backend_buffer_free(self.d_inp_buf);
            }
        }
        unsafe {
            ffi::ggml_backend_free(self.backend);
        }
        log::info!("[Z.1 Graph] dropped.");
    }
}

pub type ForwardPass = LlamaGraph;
