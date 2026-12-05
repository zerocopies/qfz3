/// Z.1 — loader.rs
///
/// Option B1: Zero-copy model loader.
/// Wraps the mmap region as a ggml CPU backend buffer and points
/// each tensor's data pointer directly into the mmap.
/// No heap allocation for weights.
use std::collections::HashMap;
use std::ffi::CString;
use std::path::Path;

use anyhow::{bail, Context, Result};

use crate::ggml_ffi::{
    self as ffi, ggml_backend_buffer, ggml_backend_buffer_free, ggml_backend_cpu_buffer_from_ptr,
    ggml_backend_tensor_alloc, ggml_context, ggml_free, ggml_init, ggml_new_tensor, ggml_nbytes,
    ggml_set_name, GgmlInitParams, GgmlType,
};
use crate::gguf::GgufHeader;
use crate::mapper::FileMapper;

/// Well-known GGML type ids from newer/patched llama.cpp ecosystems that this
/// engine's vendored ggml does not implement.
fn custom_type_name(id: u32) -> Option<&'static str> {
    match id {
        142 => Some("PQ2_0 (PrismML ternary)"),
        143 => Some("PTQ1_0 (PrismML ternary)"),
        _ => None,
    }
}

/// Reject models whose weights use GGML type ids the vendored ggml can't
/// interpret. Without this, ggml_new_tensor would assert (or compute garbage
/// sizes) on load. llama.cpp fails the same way — unknown types are a hard
/// error, never a silent skip, because the graph almost certainly needs the
/// tensor.
pub(crate) fn check_tensor_types(header: &GgufHeader) -> Result<()> {
    let unknown: Vec<String> = header
        .tensors
        .iter()
        .filter(|ti| GgmlType::from(ti.ggml_type) == GgmlType::Unknown)
        .map(|ti| match custom_type_name(ti.ggml_type) {
            Some(name) => format!("'{}' (type {} = {})", ti.name, ti.ggml_type, name),
            None => format!("'{}' (type {})", ti.name, ti.ggml_type),
        })
        .collect();
    if unknown.is_empty() {
        return Ok(());
    }
    let shown = unknown.iter().take(5).cloned().collect::<Vec<_>>().join(", ");
    bail!(
        "[Z.1 Loader] unsupported tensor type(s): {shown} — {}/{} tensors use quantization \
         formats this engine's ggml build doesn't implement. For PrismML ternary models \
         (PQ2_0/PTQ1_0) run them with llama.cpp b11556+ (the Q2_0 files) or the PrismML fork; \
         or convert this model to a standard quant (q4_K_M, q5_K_M, q8_0, f16).",
        unknown.len(),
        header.tensors.len()
    );
}

pub struct MappedModel {
    pub file_mapper: FileMapper,
    pub ggml_ctx: *mut ggml_context,
    pub weight_buf: *mut ggml_backend_buffer,
    pub tensors: HashMap<String, *mut ffi::ggml_tensor>,
    pub header: GgufHeader,
}

unsafe impl Send for MappedModel {}
unsafe impl Sync for MappedModel {}

impl MappedModel {
    pub fn load(path: &Path) -> Result<Self> {
        // 1. Parse header (no weights)
        let header = GgufHeader::from_file(path).context("Failed to parse GGUF header")?;
        check_tensor_types(&header)?;

        log::info!(
            "[Z.1 Loader] GGUF v{}: {} tensors, data offset={}",
            header.version,
            header.n_tensors,
            header.data_offset
        );

        // 2. Memory-map the full file
        let file_mapper = FileMapper::open(path).context("Failed to mmap model file")?;

        let mmap_base = file_mapper.ptr.as_ptr() as usize;
        let file_size = file_mapper.total_size;

        log::info!(
            "[Z.1 Loader] mmap base=0x{:x}, size={:.2} GiB",
            mmap_base,
            file_size as f64 / (1u64 << 30) as f64
        );

        // 3. Wrap mmap as ggml CPU buffer — zero copy, zero heap
        let weight_buf =
            unsafe { ggml_backend_cpu_buffer_from_ptr(file_mapper.ptr.as_ptr(), file_size) };
        if weight_buf.is_null() {
            bail!("[Z.1 Loader] ggml_backend_cpu_buffer_from_ptr returned null");
        }
        log::info!("[Z.1 Loader] ggml weight buffer wraps mmap — 0 heap bytes for weights.");

        // 4. ggml context for tensor descriptors only (~100 KiB)
        let desc_mem = (header.n_tensors as usize + 16) * 512;
        let ggml_ctx = unsafe {
            ggml_init(GgmlInitParams {
                mem_size: desc_mem,
                mem_buffer: std::ptr::null_mut(),
                no_alloc: true,
            })
        };
        if ggml_ctx.is_null() {
            bail!("[Z.1 Loader] ggml_init returned null");
        }

        // 5. Create tensors and point them into the mmap
        let data_base = mmap_base + header.data_offset as usize;
        let mut tensors = HashMap::with_capacity(header.tensors.len());
        let mut skipped = 0usize;

        for ti in &header.tensors {
            let tensor_addr = data_base + ti.offset as usize;
            let ggml_type = GgmlType::from(ti.ggml_type);

            if ggml_type == GgmlType::Unknown {
                log::warn!(
                    "[Z.1 Loader] Unknown type {} for '{}', skipping.",
                    ti.ggml_type,
                    ti.name
                );
                skipped += 1;
                continue;
            }
            if tensor_addr >= mmap_base + file_size {
                log::warn!("[Z.1 Loader] '{}' offset out of bounds, skipping.", ti.name);
                skipped += 1;
                continue;
            }

            let mut ne = [1i64; 4];
            for (i, &d) in ti.dims.iter().enumerate().take(4) {
                ne[i] = d as i64;
            }
            let ndim = ti.dims.len().max(1) as libc::c_int;

            let tensor = unsafe { ggml_new_tensor(ggml_ctx, ggml_type as i32, ndim, ne.as_ptr()) };
            if tensor.is_null() {
                log::warn!("[Z.1 Loader] ggml_new_tensor null for '{}'.", ti.name);
                skipped += 1;
                continue;
            }

            // End-of-tensor bounds check: the declared shape must fit inside
            // the mmap. Without this, a corrupted header points tensor data
            // past the file and inference reads adjacent (unmapped) memory.
            let tensor_end = tensor_addr + unsafe { ggml_nbytes(tensor) };
            if tensor_end > mmap_base + file_size {
                log::warn!(
                    "[Z.1 Loader] '{}' ({:.1} MiB at offset {}) extends past end of file, skipping.",
                    ti.name,
                    unsafe { ggml_nbytes(tensor) } as f64 / (1024.0 * 1024.0),
                    ti.offset
                );
                skipped += 1;
                continue;
            }

            let c_name = CString::new(ti.name.as_str()).unwrap_or_default();
            unsafe { ggml_set_name(tensor, c_name.as_ptr()) };

            // Zero-copy injection: tensor->data = mmap_base + data_offset + tensor_offset
            unsafe {
                ggml_backend_tensor_alloc(weight_buf, tensor, tensor_addr as *mut std::ffi::c_void);
            }

            tensors.insert(ti.name.clone(), tensor);
        }

        log::info!(
            "[Z.1 Loader] {} tensors loaded ({} skipped). Heap for weights: 0 bytes.",
            tensors.len(),
            skipped
        );

        Ok(MappedModel {
            file_mapper,
            ggml_ctx,
            weight_buf,
            tensors,
            header,
        })
    }

    pub fn tensor(&self, name: &str) -> Option<*mut ffi::ggml_tensor> {
        self.tensors.get(name).copied()
    }

    pub fn layer_tensor(&self, layer: usize, suffix: &str) -> Option<*mut ffi::ggml_tensor> {
        self.tensor(&format!("blk.{}.{}", layer, suffix))
    }

    pub fn n_layers(&self) -> usize {
        self.header.layer_count().unwrap_or(32) as usize
    }

    pub fn n_embd(&self) -> usize {
        self.header.embedding_length().unwrap_or(4096) as usize
    }

    pub fn print_tensor_summary(&self) {
        log::info!("[Z.1 Loader] {} tensors loaded.", self.tensors.len());
        let mut names: Vec<&String> = self.tensors.keys().collect();
        names.sort();
        for name in names.iter().take(10) {
            log::debug!("[Z.1 Loader]   {}", name);
        }
        if names.len() > 10 {
            log::debug!("[Z.1 Loader]   ... and {} more.", names.len() - 10);
        }
    }
}

impl Drop for MappedModel {
    fn drop(&mut self) {
        unsafe {
            ggml_free(self.ggml_ctx);
            ggml_backend_buffer_free(self.weight_buf);
        }
        log::info!("[Z.1 Loader] MappedModel dropped. All weight memory released.");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::TensorInfo;
    use std::collections::HashMap;

    fn header_with(types: Vec<(&str, u32)>) -> GgufHeader {
        GgufHeader {
            version: 3,
            n_tensors: types.len() as u64,
            metadata: HashMap::new(),
            tensors: types
                .into_iter()
                .map(|(name, t)| TensorInfo {
                    name: name.into(),
                    dims: vec![4, 4],
                    ggml_type: t,
                    offset: 0,
                })
                .collect(),
            data_offset: 0,
        }
    }

    #[test]
    fn accepts_standard_quant_types() {
        let h = header_with(vec![
            ("token_embd.weight", 8),
            ("blk.0.attn_q.weight", 12),
            ("output.weight", 0),
        ]);
        assert!(check_tensor_types(&h).is_ok());
    }

    #[test]
    fn rejects_prism_ternary_types_with_actionable_error() {
        let h = header_with(vec![
            ("token_embd.weight", 8),
            ("blk.0.attn_q.weight", 142),
            ("blk.0.ffn_up.weight", 143),
        ]);
        let err = format!("{}", check_tensor_types(&h).unwrap_err());
        assert!(err.contains("142"), "{err}");
        assert!(err.contains("PQ2_0"), "{err}");
        assert!(err.contains("PTQ1_0"), "{err}");
        assert!(err.contains("llama.cpp"), "{err}");
        assert!(err.contains("2/3 tensors"), "{err}");
    }

    #[test]
    fn rejects_unmapped_unknown_type_ids() {
        let h = header_with(vec![("blk.0.attn_q.weight", 999)]);
        let err = format!("{}", check_tensor_types(&h).unwrap_err());
        assert!(err.contains("(type 999)"), "{err}");
    }
}
