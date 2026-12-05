/// Z.1 — gguf.rs
///
/// Parses the GGUF v1/v2/v3 file header to extract metadata and tensor
/// descriptors *without* loading any weight data into RAM.
///
/// Spec: https://github.com/ggerganov/ggml/blob/master/docs/gguf.md
use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufReader, Read, Seek};
use std::path::Path;

// ── Magic & version ───────────────────────────────────────────────────────────
const GGUF_MAGIC: u32 = 0x46554747; // "GGUF" in little-endian
const SUPPORTED_VERSIONS: [u32; 3] = [1, 2, 3];

// Safety limits for untrusted input: a malformed/hostile GGUF must produce a
// clean parse error, never a huge allocation, a hang, or a panic.
const MAX_STRING_LEN: u64 = 4 * 1024 * 1024; // 4 MiB — vocab strings are short; metadata strings longer
const MAX_ARRAY_LEN: u64 = 64 * 1024 * 1024; // 64M elements — largest vocab arrays are ~260k
const MAX_KV_PAIRS: u64 = 100_000;
const MAX_TENSORS: u64 = 1_000_000;
const MAX_DIMS: usize = 8; // ggml supports up to 4; allow headroom

fn invalid_data(msg: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

// ── Value types as defined in the GGUF spec ───────────────────────────────────
#[derive(Debug, Clone, PartialEq)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    U64(u64),
    I64(i64),
    F64(f64),
    Bool(bool),
    String(String),
    Array(Vec<GgufValue>),
}

impl GgufValue {
    pub fn as_str(&self) -> Option<&str> {
        if let GgufValue::String(s) = self {
            Some(s)
        } else {
            None
        }
    }
    pub fn as_u32(&self) -> Option<u32> {
        if let GgufValue::U32(v) = self {
            Some(*v)
        } else {
            None
        }
    }
    pub fn as_u64(&self) -> Option<u64> {
        if let GgufValue::U64(v) = self {
            Some(*v)
        } else {
            None
        }
    }
}

// ── Tensor descriptor (no data, just shape + offset) ─────────────────────────
#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    /// Shape in each dimension.
    pub dims: Vec<u64>,
    /// GGML quantization type id.
    pub ggml_type: u32,
    /// Byte offset from the start of the tensor-data section.
    pub offset: u64,
}

impl TensorInfo {
    /// Total number of elements (product of all dimensions).
    pub fn n_elements(&self) -> u64 {
        self.dims.iter().product()
    }
}

// ── Top-level header ──────────────────────────────────────────────────────────
#[derive(Debug)]
pub struct GgufHeader {
    pub version: u32,
    pub n_tensors: u64,
    pub metadata: HashMap<String, GgufValue>,
    pub tensors: Vec<TensorInfo>,
    /// Byte offset in the file where tensor data begins (after the header).
    pub data_offset: u64,
}

impl GgufHeader {
    /// Parse the GGUF header from `path`.  Weights are *not* loaded.
    pub fn from_file(path: &Path) -> io::Result<Self> {
        let file = File::open(path)?;
        let mut r = BufReader::new(file);
        Self::from_reader(&mut r)
    }

    /// Parse the GGUF header from any reader. Public so the fuzz target can
    /// exercise the parser directly on untrusted bytes.
    pub fn from_reader<R: Read + Seek>(r: &mut R) -> io::Result<Self> {
        Self::parse(r)
    }

    fn parse<R: Read + Seek>(r: &mut R) -> io::Result<Self> {
        // Magic
        let magic = read_u32(r)?;
        if magic != GGUF_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("not a GGUF file (magic = 0x{:08X})", magic),
            ));
        }

        // Version
        let version = read_u32(r)?;
        if !SUPPORTED_VERSIONS.contains(&version) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported GGUF version {}", version),
            ));
        }

        let n_tensors = if version == 1 {
            read_u32(r)? as u64
        } else {
            read_u64(r)?
        };
        let n_kv = if version == 1 {
            read_u32(r)? as u64
        } else {
            read_u64(r)?
        };
        if n_kv > MAX_KV_PAIRS {
            return Err(invalid_data(format!(
                "GGUF declares {n_kv} metadata key-value pairs (limit {MAX_KV_PAIRS})"
            )));
        }
        if n_tensors > MAX_TENSORS {
            return Err(invalid_data(format!(
                "GGUF declares {n_tensors} tensors (limit {MAX_TENSORS})"
            )));
        }

        // Metadata key-value pairs
        let mut metadata = HashMap::with_capacity(n_kv.min(1024) as usize);
        for _ in 0..n_kv {
            let key = read_gguf_string(r)?;
            let value = read_gguf_value(r, version)?;
            metadata.insert(key, value);
        }

        // Tensor descriptors
        let mut tensors = Vec::with_capacity(n_tensors.min(4096) as usize);
        for _ in 0..n_tensors {
            let name = read_gguf_string(r)?;
            let n_dims = read_u32(r)? as usize;
            if n_dims == 0 || n_dims > MAX_DIMS {
                return Err(invalid_data(format!(
                    "tensor '{}' declares {n_dims} dimensions (limit {MAX_DIMS})",
                    name
                )));
            }
            let mut dims = vec![0u64; n_dims];
            for d in dims.iter_mut() {
                *d = if version == 1 {
                    read_u32(r)? as u64
                } else {
                    read_u64(r)?
                };
            }
            let ggml_type = read_u32(r)?;
            let offset = read_u64(r)?;
            tensors.push(TensorInfo {
                name,
                dims,
                ggml_type,
                offset,
            });
        }

        // Align to the declared boundary to find the start of tensor data.
        let pos = r.stream_position()?;
        let alignment = metadata
            .get("general.alignment")
            .and_then(|v| v.as_u32())
            .unwrap_or(32) as u64;
        if alignment == 0 {
            return Err(invalid_data(
                "general.alignment must be non-zero".to_string(),
            ));
        }
        let data_offset = pos
            .checked_add(alignment - 1)
            .and_then(|p| p.checked_div(alignment))
            .and_then(|q| q.checked_mul(alignment))
            .ok_or_else(|| invalid_data("data offset overflows u64".to_string()))?;

        Ok(GgufHeader {
            version,
            n_tensors,
            metadata,
            tensors,
            data_offset,
        })
    }

    // ── Convenience accessors ─────────────────────────────────────────────────

    pub fn model_name(&self) -> Option<&str> {
        self.metadata.get("general.name").and_then(|v| v.as_str())
    }

    pub fn architecture(&self) -> Option<&str> {
        self.metadata
            .get("general.architecture")
            .and_then(|v| v.as_str())
    }

    pub fn context_length(&self) -> Option<u32> {
        // Key varies by architecture, e.g. "llama.context_length"
        let arch = self.architecture().unwrap_or("llama");
        self.metadata
            .get(&format!("{}.context_length", arch))
            .and_then(|v| v.as_u32())
    }

    pub fn embedding_length(&self) -> Option<u32> {
        let arch = self.architecture().unwrap_or("llama");
        self.metadata
            .get(&format!("{}.embedding_length", arch))
            .and_then(|v| v.as_u32())
    }

    pub fn layer_count(&self) -> Option<u32> {
        let arch = self.architecture().unwrap_or("llama");
        self.metadata
            .get(&format!("{}.block_count", arch))
            .and_then(|v| v.as_u32())
    }

    pub fn print_summary(&self) {
        log::info!("── GGUF Header ──────────────────────────────");
        log::info!("  Version    : {}", self.version);
        log::info!("  Model      : {}", self.model_name().unwrap_or("unknown"));
        log::info!(
            "  Arch       : {}",
            self.architecture().unwrap_or("unknown")
        );
        log::info!("  Layers     : {}", self.layer_count().unwrap_or(0));
        log::info!("  Context    : {}", self.context_length().unwrap_or(0));
        log::info!("  Tensors    : {}", self.n_tensors);
        log::info!("  Data offset: {} bytes", self.data_offset);
        log::info!("─────────────────────────────────────────────");
    }
}

// ── Low-level readers ─────────────────────────────────────────────────────────

fn read_u8<R: Read>(r: &mut R) -> io::Result<u8> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}
fn read_u16<R: Read>(r: &mut R) -> io::Result<u16> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)?;
    Ok(u16::from_le_bytes(b))
}
fn read_u32<R: Read>(r: &mut R) -> io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}
fn read_u64<R: Read>(r: &mut R) -> io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}
fn read_f32<R: Read>(r: &mut R) -> io::Result<f32> {
    Ok(f32::from_le_bytes(read_u32(r)?.to_le_bytes()))
}
fn read_f64<R: Read>(r: &mut R) -> io::Result<f64> {
    Ok(f64::from_le_bytes(read_u64(r)?.to_le_bytes()))
}

fn read_gguf_string<R: Read>(r: &mut R) -> io::Result<String> {
    let len = read_u64(r)?;
    if len > MAX_STRING_LEN {
        return Err(invalid_data(format!(
            "GGUF string length {len} exceeds limit {MAX_STRING_LEN}"
        )));
    }
    let mut buf = vec![0u8; len as usize];
    r.read_exact(&mut buf)?;
    String::from_utf8(buf).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}

fn read_gguf_value<R: Read + Seek>(r: &mut R, version: u32) -> io::Result<GgufValue> {
    let type_id = read_u32(r)?;
    match type_id {
        0 => Ok(GgufValue::U8(read_u8(r)?)),
        1 => Ok(GgufValue::I8(read_u8(r)? as i8)),
        2 => Ok(GgufValue::U16(read_u16(r)?)),
        3 => Ok(GgufValue::I16(read_u16(r)? as i16)),
        4 => Ok(GgufValue::U32(read_u32(r)?)),
        5 => Ok(GgufValue::I32(read_u32(r)? as i32)),
        6 => Ok(GgufValue::F32(read_f32(r)?)),
        7 => Ok(GgufValue::Bool(read_u8(r)? != 0)),
        8 => Ok(GgufValue::String(read_gguf_string(r)?)),
        9 => {
            // Array: element type + count + elements
            let elem_type = read_u32(r)?;
            let count = if version == 1 {
                read_u32(r)? as u64
            } else {
                read_u64(r)?
            };
            if count > MAX_ARRAY_LEN {
                return Err(invalid_data(format!(
                    "GGUF array length {count} exceeds limit {MAX_ARRAY_LEN}"
                )));
            }
            let mut arr = Vec::with_capacity(count.min(4096) as usize);
            for _ in 0..count {
                // Temporarily wrap type_id back so we can recurse.
                // We do this by writing the elem_type into a local buffer.
                let elem = read_gguf_value_by_type(r, elem_type)?;
                arr.push(elem);
            }
            Ok(GgufValue::Array(arr))
        }
        10 => Ok(GgufValue::U64(read_u64(r)?)),
        11 => Ok(GgufValue::I64(read_u64(r)? as i64)),
        12 => Ok(GgufValue::F64(read_f64(r)?)),
        other => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unknown GGUF value type {}", other),
        )),
    }
}

fn read_gguf_value_by_type<R: Read + Seek>(r: &mut R, type_id: u32) -> io::Result<GgufValue> {
    match type_id {
        0 => Ok(GgufValue::U8(read_u8(r)?)),
        1 => Ok(GgufValue::I8(read_u8(r)? as i8)),
        2 => Ok(GgufValue::U16(read_u16(r)?)),
        3 => Ok(GgufValue::I16(read_u16(r)? as i16)),
        4 => Ok(GgufValue::U32(read_u32(r)?)),
        5 => Ok(GgufValue::I32(read_u32(r)? as i32)),
        6 => Ok(GgufValue::F32(read_f32(r)?)),
        7 => Ok(GgufValue::Bool(read_u8(r)? != 0)),
        8 => Ok(GgufValue::String(read_gguf_string(r)?)),
        10 => Ok(GgufValue::U64(read_u64(r)?)),
        11 => Ok(GgufValue::I64(read_u64(r)? as i64)),
        12 => Ok(GgufValue::F64(read_f64(r)?)),
        other => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unsupported array element type {}", other),
        )),
    }
}

// ─── Tests: untrusted-input hardening ────────────────────────────────────────

#[cfg(test)]
mod hardening_tests {
    use super::*;
    use std::io::Cursor;

    fn le32(v: u32) -> Vec<u8> {
        v.to_le_bytes().to_vec()
    }
    fn le64(v: u64) -> Vec<u8> {
        v.to_le_bytes().to_vec()
    }
    fn gguf_str(s: &str) -> Vec<u8> {
        let mut v = le64(s.len() as u64);
        v.extend_from_slice(s.as_bytes());
        v
    }

    /// Minimal valid v3 GGUF: magic, version, 0 tensors, no data.
    /// If `kv` is Some, exactly one metadata key-value pair is declared.
    fn minimal_header(kv: Option<Vec<u8>>) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        b.extend_from_slice(&le32(3));
        b.extend_from_slice(&le64(0)); // n_tensors
        b.extend_from_slice(&le64(if kv.is_some() { 1 } else { 0 }));
        if let Some(entry) = kv {
            b.extend_from_slice(&entry);
        }
        b
    }

    fn kv_u32(key: &str, value: u32) -> Vec<u8> {
        let mut e = gguf_str(key);
        e.extend_from_slice(&le32(4)); // u32
        e.extend_from_slice(&le32(value));
        e
    }

    fn parse_ok(bytes: Vec<u8>) -> GgufHeader {
        GgufHeader::parse(&mut Cursor::new(bytes)).expect("should parse")
    }

    fn parse_err(bytes: Vec<u8>) -> io::Error {
        GgufHeader::parse(&mut Cursor::new(bytes)).expect_err("should fail")
    }

    #[test]
    fn valid_minimal_header_parses() {
        let h = parse_ok(minimal_header(None));
        assert_eq!(h.version, 3);
        assert_eq!(h.n_tensors, 0);
        assert_eq!(h.tensors.len(), 0);
    }

    #[test]
    fn rejects_zero_alignment() {
        let err = parse_err(minimal_header(Some(kv_u32("general.alignment", 0))));
        assert!(err.to_string().contains("non-zero"));
    }

    #[test]
    fn rejects_oversized_string_length() {
        let mut kv = gguf_str("test.bad");
        kv.extend_from_slice(&le32(8)); // string type
        kv.extend_from_slice(&le64(u64::MAX)); // string length
        let err = parse_err(minimal_header(Some(kv)));
        assert!(err.to_string().contains("exceeds limit"));
    }

    #[test]
    fn rejects_oversized_array_count() {
        let mut kv = gguf_str("test.array");
        kv.extend_from_slice(&le32(9)); // array type
        kv.extend_from_slice(&le32(0)); // elem type u8
        kv.extend_from_slice(&le64(u64::MAX)); // count
        let err = parse_err(minimal_header(Some(kv)));
        assert!(err.to_string().contains("exceeds limit"));
    }

    #[test]
    fn rejects_unknown_value_type() {
        let mut kv = gguf_str("test.bad");
        kv.extend_from_slice(&le32(99)); // unknown type
        let err = parse_err(minimal_header(Some(kv)));
        assert!(err.to_string().contains("unknown GGUF value type"));
    }

    #[test]
    fn rejects_zero_tensor_dims() {
        let mut b = minimal_header(None);
        // Declare one tensor with n_dims = 0
        let tensor_count_pos = 8; // magic(4) + version(4)
        b[tensor_count_pos..tensor_count_pos + 8].copy_from_slice(&le64(1));
        b.extend_from_slice(&gguf_str("blk.0.weight"));
        b.extend_from_slice(&le32(0)); // n_dims = 0
        let err = parse_err(b);
        assert!(err.to_string().contains("dimensions"));
    }

    #[test]
    fn rejects_excessive_tensor_count() {
        let mut b = Vec::new();
        b.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        b.extend_from_slice(&le32(3));
        b.extend_from_slice(&le64(u64::MAX)); // n_tensors
        b.extend_from_slice(&le64(0)); // n_kv
        let err = parse_err(b);
        assert!(err.to_string().contains("tensors (limit"));
    }

    #[test]
    fn rejects_excessive_kv_count() {
        let mut b = Vec::new();
        b.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        b.extend_from_slice(&le32(3));
        b.extend_from_slice(&le64(0));
        b.extend_from_slice(&le64(u64::MAX)); // n_kv
        let err = parse_err(b);
        assert!(err.to_string().contains("key-value pairs (limit"));
    }

    #[test]
    fn rejects_bad_magic_and_version() {
        let mut b = b"NOPE".to_vec();
        b.extend_from_slice(&le32(3));
        assert!(parse_err(b).to_string().contains("not a GGUF"));

        let mut b = minimal_header(None);
        b[4..8].copy_from_slice(&le32(99));
        assert!(parse_err(b).to_string().contains("unsupported GGUF version"));
    }

    #[test]
    fn rejects_truncated_input() {
        let full = minimal_header(None);
        for cut in [0usize, 4, 9, 15, full.len() - 1] {
            assert!(GgufHeader::parse(&mut Cursor::new(full[..cut].to_vec())).is_err());
        }
    }
}
