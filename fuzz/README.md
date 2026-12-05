# Fuzzing

Fuzz harness for the untrusted-input surface: the GGUF header parser.

```bash
cargo install cargo-fuzz
cargo +nightly fuzz run gguf_parse -- -max_len=4096
```

The parser is expected to return `Ok(header)` or a clean `Err` on any input —
never panic, allocate unboundedly, or loop forever. `gguf.rs` enforces caps on
declared string/array/kv/tensor counts and validates alignment/offsets for
exactly this reason; the corpus in `corpus/` (ignored) accumulates inputs that
survive.
