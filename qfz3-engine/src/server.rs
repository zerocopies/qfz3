//! server.rs — OpenAI-compatible HTTP API over the local engine.
//!
//! Endpoints:
//!   GET  /health                — liveness probe
//!   GET  /v1/models             — loaded model descriptor
//!   POST /v1/chat/completions   — chat completion (JSON or SSE stream)
//!
//! The API is stateless: every request carries the full message list and the
//! engine prefills it as a single turn. This keeps `Engine` single-owner (it
//! is not Sync) without a session store; clients that want multi-turn reuse
//! the same message list they already maintain for any OpenAI-style API.
//!
//! Bound to 127.0.0.1 only — this is a local inference endpoint, not a
//! network service. Requests are handled sequentially, matching the engine's
//! single-threaded execution model.

use std::io::Read;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc;
use std::sync::Mutex;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use tiny_http::{Header, Method, Request, Response, Server};

use crate::engine::{Engine, StopReason};

#[derive(Debug, Deserialize)]
struct ChatMessage {
    role: String,
    content: String,
}

#[derive(Debug, Deserialize)]
struct ChatCompletionRequest {
    messages: Vec<ChatMessage>,
    #[serde(default)]
    stream: bool,
    max_tokens: Option<i32>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<usize>,
    min_p: Option<f32>,
    repeat_penalty: Option<f32>,
    seed: Option<u64>,
}

#[derive(Debug, Serialize)]
struct Usage {
    prompt_tokens: usize,
    completion_tokens: usize,
    total_tokens: usize,
}

#[derive(Debug, Serialize)]
struct ChoiceMessage {
    role: &'static str,
    content: String,
}

#[derive(Debug, Serialize)]
struct Choice {
    index: u32,
    message: ChoiceMessage,
    finish_reason: &'static str,
}

#[derive(Debug, Serialize)]
struct ChatCompletionResponse {
    id: String,
    object: &'static str,
    created: u64,
    model: String,
    choices: Vec<Choice>,
    usage: Usage,
}

#[derive(Debug, Serialize)]
struct Delta {
    #[serde(skip_serializing_if = "Option::is_none")]
    role: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<String>,
}

#[derive(Debug, Serialize)]
struct StreamChoice {
    index: u32,
    delta: Delta,
    finish_reason: Option<&'static str>,
}

#[derive(Debug, Serialize)]
struct Chunk {
    id: String,
    object: &'static str,
    created: u64,
    model: String,
    choices: Vec<StreamChoice>,
}

static REQUEST_SEQ: AtomicU64 = AtomicU64::new(0);

/// Process-lifetime counters surfaced on `GET /stats`.
struct ServerStats {
    started: Instant,
    requests_served: AtomicU64,
    tokens_generated: AtomicU64,
    /// Decode speed of the most recent completed generation, in tok/s.
    last_tokens_per_sec: Mutex<f64>,
}

impl ServerStats {
    fn new() -> Self {
        Self {
            started: Instant::now(),
            requests_served: AtomicU64::new(0),
            tokens_generated: AtomicU64::new(0),
            last_tokens_per_sec: Mutex::new(0.0),
        }
    }

    fn record(&self, out: &crate::engine::GenOutput) {
        self.requests_served.fetch_add(1, Ordering::Relaxed);
        self.tokens_generated
            .fetch_add(out.completion_tokens as u64, Ordering::Relaxed);
        if out.generate_ms > 0.0 {
            let tps = out.completion_tokens as f64 / (out.generate_ms / 1000.0);
            if let Ok(mut slot) = self.last_tokens_per_sec.lock() {
                *slot = tps;
            }
        }
    }

    fn snapshot(&self, kv: (usize, usize), model: &str) -> serde_json::Value {
        serde_json::json!({
            "uptime_seconds": self.started.elapsed().as_secs(),
            "requests_served": self.requests_served.load(Ordering::Relaxed),
            "tokens_generated": self.tokens_generated.load(Ordering::Relaxed),
            "last_tokens_per_sec": *self.last_tokens_per_sec.lock().unwrap_or_else(|e| e.into_inner()),
            "kv_cache_used": kv.0,
            "kv_cache_capacity": kv.1,
            "model": model,
        })
    }
}

fn completion_id() -> String {
    format!("chatcmpl-qfz3-{}", REQUEST_SEQ.fetch_add(1, Ordering::Relaxed))
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Flatten the OpenAI message list into a single prompt string for the
/// engine's stateless single-turn path. Prior turns are rendered as a
/// transcript; the final user message is passed through verbatim.
fn flatten_messages(messages: &[ChatMessage]) -> Result<String, String> {
    if messages.is_empty() {
        return Err("messages must not be empty".to_string());
    }
    let last = messages.last().unwrap();
    if last.role != "user" {
        return Err("last message must have role 'user'".to_string());
    }

    let prior = &messages[..messages.len() - 1];
    let prior_has_content = prior.iter().any(|m| !m.content.trim().is_empty());
    let mut prompt = String::new();
    if prior_has_content {
        prompt.push_str("Previous conversation:\n");
        for m in prior {
            let label = match m.role.as_str() {
                "system" => "System",
                "assistant" => "Assistant",
                _ => "User",
            };
            if !m.content.trim().is_empty() {
                prompt.push_str(&format!("{label}: {}\n", m.content.trim()));
            }
        }
        prompt.push('\n');
    }
    prompt.push_str(last.content.trim());
    Ok(prompt)
}

fn json_header() -> Header {
    Header::from_bytes("Content-Type", "application/json").unwrap()
}

fn sse_header() -> Header {
    Header::from_bytes("Content-Type", "text/event-stream").unwrap()
}

fn error_response(request: Request, status: u16, message: &str) {
    let body = serde_json::json!({
        "error": { "message": message, "type": "invalid_request_error" }
    });
    let _ = request.respond(
        Response::from_string(body.to_string())
            .with_status_code(status)
            .with_header(json_header()),
    );
}

fn apply_sampling_overrides(engine: &mut Engine, req: &ChatCompletionRequest) {
    let mut sampling = engine.sampling.clone();
    if let Some(t) = req.temperature {
        sampling.temperature = t.max(1e-6);
    }
    if let Some(p) = req.top_p {
        sampling.top_p = p.clamp(0.01, 1.0);
    }
    if let Some(k) = req.top_k {
        sampling.top_k = if k == 0 { None } else { Some(k) };
    }
    if let Some(p) = req.min_p {
        sampling.min_p = p.clamp(0.0, 1.0);
    }
    if let Some(p) = req.repeat_penalty {
        sampling.repeat_penalty = p.max(1.0);
    }
    engine.set_sampling(sampling);
    engine.set_seed(req.seed);
}

/// Blocking Read adapter over the SSE frame channel. Returns 0 (EOF) when the
/// sender is dropped, which is what terminates the chunked HTTP response.
struct SseReader {
    rx: mpsc::Receiver<String>,
    buf: Vec<u8>,
    eof: bool,
}

impl Read for SseReader {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        loop {
            if self.buf.is_empty() {
                if self.eof {
                    return Ok(0);
                }
                match self.rx.recv() {
                    Ok(frame) => self.buf = frame.into_bytes(),
                    Err(_) => {
                        self.eof = true;
                        return Ok(0);
                    }
                }
            }
            let n = self.buf.len().min(out.len());
            if n == 0 {
                continue;
            }
            out[..n].copy_from_slice(&self.buf[..n]);
            self.buf.drain(..n);
            return Ok(n);
        }
    }
}

fn sse_frame(data: &str) -> String {
    format!("data: {data}\n\n")
}

fn handle_chat_completions(
    engine: &mut Engine,
    stats: &ServerStats,
    mut request: Request,
    model_name: &str,
) {
    let mut body = Vec::new();
    if request.as_reader().read_to_end(&mut body).is_err() {
        error_response(request, 400, "could not read request body");
        return;
    }
    let req: ChatCompletionRequest = match serde_json::from_slice(&body) {
        Ok(r) => r,
        Err(e) => {
            error_response(request, 400, &format!("invalid JSON body: {e}"));
            return;
        }
    };

    let prompt = match flatten_messages(&req.messages) {
        Ok(p) => p,
        Err(e) => {
            error_response(request, 400, &e);
            return;
        }
    };

    apply_sampling_overrides(engine, &req);
    let max_tokens = req.max_tokens.unwrap_or(512);

    if !req.stream {
        match engine.generate_rich(&prompt, max_tokens) {
            Ok(out) => {
                stats.record(&out);
                let response = ChatCompletionResponse {
                    id: completion_id(),
                    object: "chat.completion",
                    created: unix_now(),
                    model: model_name.to_string(),
                    choices: vec![Choice {
                        index: 0,
                        message: ChoiceMessage {
                            role: "assistant",
                            content: out.text,
                        },
                        finish_reason: match out.stop_reason {
                            StopReason::EndOfTurn => "stop",
                            StopReason::MaxTokens => "length",
                        },
                    }],
                    usage: Usage {
                        prompt_tokens: out.prompt_tokens,
                        completion_tokens: out.completion_tokens,
                        total_tokens: out.prompt_tokens + out.completion_tokens,
                    },
                };
                let _ = request.respond(
                    Response::from_string(serde_json::to_string(&response).unwrap_or_default())
                        .with_header(json_header()),
                );
            }
            Err(e) => {
                error_response(request, 500, &format!("generation failed: {e}"));
            }
        }
        return;
    }

    // Streaming: the main thread generates and feeds SSE frames through a
    // channel; a worker thread owns the Request and streams them out as
    // chunked transfer-encoding. Request is not Sync-shared — the worker only
    // touches the Request, the main thread only touches the Engine.
    let id = completion_id();
    let created = unix_now();
    let model = model_name.to_string();
    let (tx, rx) = mpsc::channel::<String>();
    let reader = SseReader {
        rx,
        buf: Vec::new(),
        eof: false,
    };

    let worker = std::thread::spawn(move || {
        let response = Response::new(
            tiny_http::StatusCode(200),
            vec![sse_header()],
            reader,
            None,
            None,
        );
        if let Err(e) = request.respond(response) {
            eprintln!("[Z.1 Server] SSE response failed: {e}");
        }
    });

    let send = |tx: &mpsc::Sender<String>, frame: String| {
        if tx.send(frame).is_err() {
            // Client disconnected; abort generation by draining is unnecessary —
            // generation continues but frames are discarded.
        }
    };

    let mut first = true;
    let result = engine.generate_streaming(&prompt, max_tokens, |piece| {
        let role = if first {
            first = false;
            Some("assistant")
        } else {
            None
        };
        let chunk = Chunk {
            id: id.clone(),
            object: "chat.completion.chunk",
            created,
            model: model.clone(),
            choices: vec![StreamChoice {
                index: 0,
                delta: Delta {
                    role,
                    content: Some(piece.to_string()),
                },
                finish_reason: None,
            }],
        };
        send(&tx, sse_frame(&serde_json::to_string(&chunk).unwrap_or_default()));
    });

    let finish_reason = match &result {
        Ok(out) => match out.stop_reason {
            StopReason::EndOfTurn => "stop",
            StopReason::MaxTokens => "length",
        },
        Err(_) => "stop",
    };

    let chunk = Chunk {
        id: id.clone(),
        object: "chat.completion.chunk",
        created,
        model,
        choices: vec![StreamChoice {
            index: 0,
            delta: Delta {
                role: None,
                content: None,
            },
            finish_reason: Some(finish_reason),
        }],
    };
    send(&tx, sse_frame(&serde_json::to_string(&chunk).unwrap_or_default()));
    send(&tx, sse_frame("[DONE]"));
    drop(tx); // EOF for the reader — response terminates

    if let Ok(out) = &result {
        stats.record(out);
    } else if let Err(e) = &result {
        eprintln!("[Z.1 Server] generation error (stream may be truncated): {e}");
    }
    let _ = worker.join();
}

/// Run the HTTP server loop until the process is killed. Binds 127.0.0.1.
pub fn serve(engine: &mut Engine, port: u16) -> Result<(), String> {
    let addr = format!("127.0.0.1:{port}");
    let server = Server::http(&addr).map_err(|e| format!("could not bind {addr}: {e}"))?;
    let model_name = engine.model_name().to_string();
    let stats = ServerStats::new();

    eprintln!("[Z.1 Server] listening on http://{addr} (OpenAI-compatible)");
    eprintln!("[Z.1 Server]   POST /v1/chat/completions | GET /v1/models | GET /stats | GET /health");

    for request in server.incoming_requests() {
        let method = request.method().clone();
        let url = request.url().to_string();
        let path = url.split('?').next().unwrap_or("").to_string();

        match method {
            Method::Get if path == "/health" => {
                let body = serde_json::json!({ "status": "ok" });
                let _ = request.respond(
                    Response::from_string(body.to_string()).with_header(json_header()),
                );
            }
            Method::Get if path == "/stats" => {
                let body = stats.snapshot(engine.kv_usage(), &model_name);
                let _ = request.respond(
                    Response::from_string(body.to_string()).with_header(json_header()),
                );
            }
            Method::Get if path == "/v1/models" => {
                let body = serde_json::json!({
                    "object": "list",
                    "data": [{ "id": model_name, "object": "model", "owned_by": "qfz3" }]
                });
                let _ = request.respond(
                    Response::from_string(body.to_string()).with_header(json_header()),
                );
            }
            Method::Post if path == "/v1/chat/completions" => {
                handle_chat_completions(engine, &stats, request, &model_name);
            }
            Method::Get | Method::Post => {
                error_response(request, 404, &format!("unknown path {path}"));
            }
            _ => {
                error_response(request, 405, "method not allowed");
            }
        }
    }
    Ok(())
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn msg(role: &str, content: &str) -> ChatMessage {
        ChatMessage {
            role: role.to_string(),
            content: content.to_string(),
        }
    }

    #[test]
    fn flatten_single_user_message() {
        let msgs = vec![msg("user", "Hello there")];
        let p = flatten_messages(&msgs).unwrap();
        assert_eq!(p, "Hello there");
    }

    #[test]
    fn flatten_with_history_and_system() {
        let msgs = vec![
            msg("system", "Be terse."),
            msg("user", "Hi"),
            msg("assistant", "Hello!"),
            msg("user", "What is 2+2?"),
        ];
        let p = flatten_messages(&msgs).unwrap();
        assert!(p.contains("Previous conversation:"));
        assert!(p.contains("System: Be terse."));
        assert!(p.contains("Assistant: Hello!"));
        assert!(p.ends_with("What is 2+2?"));
    }

    #[test]
    fn flatten_rejects_empty_and_non_user_final() {
        assert!(flatten_messages(&[]).is_err());
        let msgs = vec![msg("assistant", "hi")];
        assert!(flatten_messages(&msgs).is_err());
    }

    #[test]
    fn sse_reader_streams_frames_then_eof() {
        let (tx, rx) = mpsc::channel::<String>();
        let mut reader = SseReader {
            rx,
            buf: Vec::new(),
            eof: false,
        };
        tx.send("data: a\n\n".to_string()).unwrap();
        tx.send("data: [DONE]\n\n".to_string()).unwrap();
        drop(tx);

        let mut out = Vec::new();
        reader.read_to_end(&mut out).unwrap();
        assert_eq!(String::from_utf8(out).unwrap(), "data: a\n\ndata: [DONE]\n\n");
    }
}
