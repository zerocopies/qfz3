//! Fuzz target for the GGUF header parser.
//!
//! GGUF files are untrusted input — the parser must never allocate
//! unboundedly, hang, or panic on hostile bytes. Run with:
//!
//!     cargo +nightly fuzz run gguf_parse -- -max_len=4096
#![no_main]
use libfuzzer_sys::fuzz_target;
use qfz3_engine::gguf::GgufHeader;

fuzz_target!(|data: &[u8]| {
    let mut cursor = std::io::Cursor::new(data.to_vec());
    let _ = GgufHeader::from_reader(&mut cursor);
});
