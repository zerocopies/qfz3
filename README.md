# qfz3 — Zero-Copy Local LLM Inference Engine

[![Rust](https://img.shields.io/badge/rust-1.75+-orange?logo=rust)](https://www.rust-lang.org/)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue)](LICENSE)
[![CI](https://github.com/zerocopies/qfz3/actions/workflows/build.yml/badge.svg)](https://github.com/zerocopies/qfz3/actions/workflows/build.yml)

**A literally zero-copy local LLM inference engine — built from scratch in Rust.**

qfz3 is the project; **`qfz3-engine`** is the library/binary crate it ships (renamed from `qfz3` — see [Project structure](#project-structure)). It's a custom inference engine for running quantized large language models locally, with **no dependency on llama.cpp's high-level API**. It implements its own compute graph, KV cache management, batched prefill, and autoregressive decode loop directly on top of ggml primitives.

Built and maintained by [Zero Copies](https://github.com/zerocopies) — engineered for resource-constrained hardware without compromising on correctness.

> **Perfect for:** Laptops, servers, edge devices, or any system where memory bandwidth matters, and where running inference on-device (not in someone else's cloud) is the point.

---

## What makes it different

Most local inference tools are **wrappers around llama.cpp**. qfz3 is **not**. It owns its entire forward pass — from GGUF weight loading through memory-mapped tensors, to the compute graph, KV cache, and token sampling.

### Key design decisions

- **Zero-copy weight loading** — model weights are memory-mapped directly from disk. No heap allocation for weights, ever.
- **Contiguous KV cache** — a single backend-allocated buffer for all layers; K/V tensors are views into fixed offsets. Zero-copy writes via `ggml_cpy`.
- **Quantized KV cache** — `--kv-cache q8_0` or `--kv-cache q4_0` stores the K cache in ggml's native Q8_0/Q4_0 block format (V stays f16), cutting per-token KV bytes from 8×embd to 2.1×/1.1× — roughly 2.5–3x more context in the same RAM. Quantization happens on the Rust side with row quantizers ported bit-exactly from ggml's reference kernels (verified against `ggml_quantize_chunk`), so ggml's `mul_mat` vec_dot kernels consume the cache unmodified; the f32 decode outputs are transposed into an f16 position-major cache by the graph's zero-copy `cpy` path.
- **Batched prefill, streaming decode** — all prompt tokens processed in a single graph pass with a causal mask; `Engine::generate_streaming` yields tokens as they're produced instead of returning one complete string.
- **Arch-aware chat templating** — instruct format (ChatML vs. Llama-3 headers) is detected from what special tokens actually exist in a model's vocab, not hardcoded per-family. Same principle applies throughout: vocab size, rope dimensions, and EOS tokens are all resolved from the model's own metadata rather than assumed. This is also what let Qwen2 support land without per-family special-casing (see [Models supported](#models-supported)).
- **Prefix KV cache** — the KV cache is append-only with absolute positions, so any prefix of the cached conversation stays valid. Each turn computes the longest common prefix between the cache and the next prompt, truncates the cache head to it, and prefills only the delta — multi-turn time-to-first-token drops from O(history) to O(new tokens). Eviction rides the same mechanism: when the window fills, the oldest turns are dropped and the kept turns are *reconstructed* from exact recorded token ids — which usually still matches a prefix of the cache, so eviction reuses cached KV instead of re-prefilling from scratch.
- **Real multi-turn with sliding-window eviction** — conversation state (KV cache + turn records) persists across turns; follow-up messages append rather than reprocessing history from scratch. When a conversation grows past the context window, the oldest turns are evicted and the sequence is rebuilt from what remains, instead of hard-failing once the window fills up.
- **Thread count pinned to physical cores** — the ggml CPU backend is pinned to the machine's *physical* core count (detected at runtime from the kernel's CPU topology on Linux, falling back to logical parallelism) rather than left at ggml's default, which can pick the hyperthreaded count. Override with `--threads N`. Benchmarked ~6-9% faster decode in back-to-back A/B runs; see `graph.rs` for the measurement.
- **Grammar-constrained (JSON) sampling** — `--json` / `/json` / `response_format: json_object` mask tokens against a JSON prefix validator before sampling: structure (objects, arrays, strings, escapes, literals) is strict, EOS is held until the JSON is complete, and the mask drops itself rather than NaN-ing if the vocabulary can't continue.
- **Speculative decoding** — `--draft-model <path>` loads a small sibling model (same tokenizer, e.g. Qwen2.5-0.5B drafting for a 1.5B target). The draft autoregressively proposes k tokens (`--draft-tokens`, default 4); the target verifies them in one batched forward and accepts the longest agreeing prefix, with rejection sampling (Leviathan et al. 2023) keeping the output distribution identical to plain sampling. Accepted tokens cost one batched prefill instead of sequential decodes — typically ~2x decode throughput on CPU, scaling with the draft acceptance rate shown in generation stats and `/stats`.
- **OpenAI-compatible local server** — `--serve` exposes `POST /v1/chat/completions` (JSON or SSE streaming), `GET /v1/models`, and `GET /health` on `127.0.0.1` only, so anything that speaks the OpenAI API can use qfz3 as a drop-in local backend.

---

## Models supported

| Model | Status |
|-------|--------|
| **Llama 3.1 / 3.2 (Q4_K_M)** | ✅ Working — single-shot and multi-turn |
| **Qwen2.5-Coder (1.5B / 3B)** | ✅ Working — single-shot and multi-turn |
| Phi-3-mini | 🔧 Not yet supported (fused QKV split needed) |

Qwen2 support required fixing a chain of llama-only assumptions that don't hold across architectures: vocab size, rope dimension count and mode (NEOX vs. normal), QKV attention biases, and the prefill causal mask. All of these now resolve from GGUF metadata / vocab contents rather than being hardcoded, so adding the next architecture should be materially easier than this one was.

---

## Quick start

### Requirements

- Rust 1.75+
- Linux (tested on Linux Mint)
- A GGUF model file (e.g., from [Hugging Face](https://huggingface.co/models?other=gguf))

### Build

```bash
git clone --recurse-submodules https://github.com/zerocopies/qfz3
cd qfz3
# if you cloned without --recurse-submodules:
git submodule update --init --recursive
cargo build --release --manifest-path qfz3-engine/Cargo.toml
```

The binary is named after the crate: `target/release/qfz3-engine` (not `qfz3` — see the package rename note above).

### Run

```bash
# Single-shot
target/release/qfz3-engine -m /path/to/model.gguf -p "Your prompt here"

# Interactive multi-turn chat
target/release/qfz3-engine -m /path/to/model.gguf --chat
```

### Chat commands

```
/help    — list all chat commands
/stats   — KV cache usage, sampling settings, conversation state
/json    — toggle JSON-constrained output (/json on, /json off)
/reset   — clear conversation memory and KV cache
/quit    — exit (also /exit or Ctrl-D)
```

Unknown `/` commands are caught with a hint instead of being sent to the model. Sampling knobs (temperature, top-p, top-k, min-p, repeat-penalty, seed, threads, context-len) are CLI flags — see the table above.

Run with no arguments on an interactive terminal and you get the dotted light-red→purple qfz3 logo plus a **launch menu** — arrow keys move the highlighted row, Enter selects (chat / prompt / serve / bench / dump / help), q or Esc cancels. Piped or `NO_COLOR` sessions fall back to plain `--help` text.

### CLI flags

```
-m, --model <path>       Path to GGUF model file
-p, --prompt <text>      Single-shot prompt (non-interactive)
-c, --chat               Interactive multi-turn chat REPL
    --serve              Run an OpenAI-compatible HTTP API on 127.0.0.1
    --port <N>           Port for --serve [default: 8080]
-b, --bench               Run benchmark harness
-n, --max-tokens <N>     Max tokens to generate [default: 512]
-t, --temperature <f>    Sampling temperature [default: 0.7]
    --top-p <f>          Nucleus sampling threshold [default: 0.9]
    --top-k <N>          Top-k sampling (0 disables) [default: 40]
    --min-p <f>          Min-p sampling threshold [default: 0 (off)]
    --repeat-penalty <f> Repetition penalty [default: 1.1]
    --seed <N>           Fixed RNG seed for reproducible output
    --json               Constrain output to valid JSON
    --threads <N>        CPU threads [default: physical core count]
    --context-len <N>    KV cache context length [default: 4096]
    --draft-model <path> Enable speculative decoding with a small draft model
    --draft-tokens <N>   Tokens the draft proposes per round [default: 4]
    --kv-cache <fmt>     KV cache format: f32, q8_0 or q4_0 [default: f32]
```

### OpenAI-compatible server

```bash
target/release/qfz3-engine -m /path/to/model.gguf --serve --port 8080

curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Explain KV caching in one paragraph"}], "max_tokens": 256}'

# streaming (SSE)
curl -sN http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Write a haiku about RAM"}], "stream": true}'
```

`GET /stats` reports process-lifetime counters — uptime, requests served, tokens generated, last decode tok/s, and KV-cache occupancy — from any HTTP client.

Per-request sampling overrides (`temperature`, `top_p`, `top_k`, `min_p`, `repeat_penalty`, `seed`) are honored in the request body, and `"response_format": {"type": "json_object"}` constrains the reply to structurally valid JSON via grammar masking — tokens that would break the JSON grammar are masked before sampling, and EOS is held back until the JSON is complete so open brackets and strings are always closed. The API is stateless in the OpenAI sense — send the full message list each time — but the engine is not: the prefix KV cache matches the resent conversation against the cached one and prefills only the new tail, so repeated multi-turn requests pay prefill for their delta, not the whole history. The server binds `127.0.0.1` only — it is a local endpoint, not a network service.

---

## Project structure

```
qfz3/
├── qfz3-engine/
│   ├── src/
│   │   ├── graph.rs       — compute graph (ForwardPass): prefill, decode, attention
│   │   ├── generate.rs    — sampling loop, chat templating, multi-turn session logic
│   │   ├── engine.rs       — public Engine API (load, generate_rich, generate_conversation, reset), prefix KV cache + sliding-window turn eviction
│   │   ├── loader.rs      — GGUF loader + zero-copy mmap
│   │   ├── tokenizer.rs   — BPE tokenizer, vocab-derived special tokens
│   │   ├── logits.rs      — sampling (temperature, top-p, top-k, min-p, repetition penalty, seed)
│   │   ├── speculate.rs   — speculative decoding: draft model proposes, target verifies in one batched forward (rejection sampling)
│   │   ├── kvquant.rs     — f32→f16 RNE conversion + bit-exact Q8_0/Q4_0 row quantizers for the KV cache
│   │   ├── gguf.rs        — GGUF format parser
│   │   ├── ggml_ffi.rs    — raw ggml bindings
│   │   ├── threads.rs     — physical-core detection for CPU thread pinning
│   │   ├── server.rs      — OpenAI-compatible HTTP API (--serve)
│   │   └── main.rs        — CLI entrypoint
│   └── Cargo.toml
├── vendor/llama.cpp/      — git submodule: upstream ggml pinned to llama.cpp b3534 (compute backend only)
├── LICENSE
└── README.md
```

qfz3 is one component of the **Zero Copies** stack. [buzz-cli](https://github.com/zerocopies/buzz-cli) is the router/TUI product built on top of it, handling local-vs-cloud dispatch, sensitivity-based routing policy, and the interactive chat interface end users actually see. buzz-cli pulls in `qfz3-engine` as a git dependency for local inference — it doesn't vendor or reimplement any of this.

---

## Testing & CI

224 tests currently pass across the workspace (unit + stress tests for the tokenizer, mapper, logits/sampling, GGUF hardening, conversation encoding/prefix matching, the HTTP server's message mapping/SSE framing, KV quantizer bit-exactness against ggml's reference kernels, and byte-level KV cache layout probes against the vendored ggml). Every push and PR runs, via GitHub Actions:

```bash
cargo build --release   # ubuntu + macos (see note below)
cargo test --workspace
cargo clippy --workspace -- -D warnings
```

> **Platform note:** the loader (`mapper.rs`) is Unix-only (mmap, `std::os::unix`), so the engine currently builds and runs on Linux and macOS only. Windows support requires a Windows memory-mapping path and is on the roadmap.

Clippy and the full test suite are enforced on every push — previously CI only built the workspace, so regressions in test coverage or lint cleanliness could land silently.

To run the same checks locally:

```bash
cargo test --workspace
cargo clippy --workspace -- -D warnings
```

### Benchmarking

`thread_bench.py` is the A/B harness that produced the thread-pinning number above: it toggles the pinned block in `graph.rs` in and out, rebuilds, runs N times per configuration, and reports mean decode tok/s.

```bash
python3 thread_bench.py [n_runs]   # defaults to 5 runs per configuration
```

Requires a local GGUF model — defaults to `~/qfz3/ai_playground/qwen2.5-coder-1.5b-q4_K_M.gguf`; override with `QFZ3_BENCH_MODEL=/path/to/model.gguf` if that file isn't present on your machine.

---

## Roadmap

- [ ] Phi-3 fused QKV support
- [x] Persistent decode graph — built once on the first decode step, then reused with zero rebuilds and zero re-allocs. Self-attention works via a fixed scratch row in the KV cache written in-graph before attention runs, and attention reads the cache through zero-copy strided views. A one-time runtime parity check against the rebuild path permanently falls back if logits ever diverge.
- [x] Quantized KV cache — `--kv-cache q8_0|q4_0` stores K in ggml-native block format (V as f16), fitting ~2.5–3x more context in the same RAM; Rust-side quantizers are bit-exact with ggml's reference kernels.
- [ ] Batched decode (multiple sequences)
- [ ] macOS & Windows support (CI builds all three; only Linux is actively used/tested day-to-day)

---

## Contributing

Contributions are welcome — model architecture support, performance work, documentation, and tests are all valuable. See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines, and [GOVERNANCE.md](GOVERNANCE.md) for how decisions get made.

---

## License

Apache 2.0 — see [LICENSE](LICENSE)

---

*Part of the [Zero Copies](https://github.com/zerocopies) product family.
