use std::io::{self, BufRead, IsTerminal, Write};
use std::path::PathBuf;
use std::process;

use qfz3_engine::engine::Engine;
use qfz3_engine::graph::KVType;
use qfz3_engine::gguf::GgufHeader;
use qfz3_engine::server;

mod banner;
mod menu;

const DEFAULT_MODEL: &str = "ai_playground/qwen2.5-coder-3b-q4_K_M.gguf";

#[derive(Debug, Default)]
struct Args {
    model_path: Option<PathBuf>,
    prompt: Option<String>,
    chat: bool,
    bench: bool,
    dump: bool,
    serve: bool,
    max_tokens: Option<i32>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<usize>,
    min_p: Option<f32>,
    repeat_penalty: Option<f32>,
    seed: Option<u64>,
    json: bool,
    threads: Option<usize>,
    port: Option<u16>,
    context_len: Option<usize>,
    draft_model: Option<PathBuf>,
    draft_tokens: Option<usize>,
    kv_cache: Option<String>,
    help: bool,
}

fn parse_args() -> Args {
    let mut a = Args::default();
    let raw: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < raw.len() {
        match raw[i].as_str() {
            "--model" | "-m" => {
                i += 1;
                a.model_path = raw.get(i).map(PathBuf::from);
            }
            "--prompt" | "-p" => {
                i += 1;
                a.prompt = raw.get(i).cloned();
            }
            "--chat" | "-c" => a.chat = true,
            "--bench" | "-b" => a.bench = true,
            "--dump" => a.dump = true,
            "--serve" => a.serve = true,
            "--help" | "-h" => a.help = true,
            "--max-tokens" | "-n" => {
                i += 1;
                a.max_tokens = raw.get(i).and_then(|s| s.parse().ok());
            }
            "--temperature" | "-t" => {
                i += 1;
                a.temperature = raw.get(i).and_then(|s| s.parse().ok());
            }
            "--top-p" => {
                i += 1;
                a.top_p = raw.get(i).and_then(|s| s.parse().ok());
            }
            "--top-k" => {
                i += 1;
                a.top_k = raw.get(i).and_then(|s| s.parse().ok());
            }
            "--min-p" => {
                i += 1;
                a.min_p = raw.get(i).and_then(|s| s.parse().ok());
            }
            "--repeat-penalty" => {
                i += 1;
                a.repeat_penalty = raw.get(i).and_then(|s| s.parse().ok());
            }
            "--seed" => {
                i += 1;
                a.seed = raw.get(i).and_then(|s| s.parse().ok());
            }
            "--json" => a.json = true,
            "--threads" => {
                i += 1;
                a.threads = raw.get(i).and_then(|s| s.parse().ok());
            }
            "--port" => {
                i += 1;
                a.port = raw.get(i).and_then(|s| s.parse().ok());
            }
            "--context-len" => {
                i += 1;
                a.context_len = raw.get(i).and_then(|s| s.parse().ok());
            }
            "--draft-model" => {
                i += 1;
                a.draft_model = raw.get(i).map(PathBuf::from);
            }
            "--draft-tokens" => {
                i += 1;
                a.draft_tokens = raw.get(i).and_then(|s| s.parse().ok());
            }
            "--kv-cache" => {
                i += 1;
                a.kv_cache = raw.get(i).cloned();
            }
            other => eprintln!("[Z.1] warning: unknown argument '{other}'"),
        }
        i += 1;
    }
    a
}

fn print_help() {
    println!(
        r#"
Z.1 — Local LLM inference engine

USAGE:
    qfz3 [OPTIONS]

CHAT COMMANDS (interactive mode):
    /help                    List chat commands
    /stats                   KV cache usage, sampling settings, conversation state
    /reset                   Clear conversation memory and KV cache
    /quit                    Exit (also /exit or Ctrl-D)

OPTIONS:
    -m, --model <path>       Path to GGUF model file [default: {DEFAULT_MODEL}]
    -p, --prompt <text>      Single-shot prompt (non-interactive)
    -c, --chat               Interactive multi-turn chat REPL
        --serve              Run an OpenAI-compatible HTTP API on 127.0.0.1
        --port <N>           Port for --serve [default: 8080]
    -b, --bench              Run benchmark harness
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
        --draft-model <path> Enable speculative decoding with a small draft
                             model (same tokenizer family, e.g. a 0.5B draft
                             for a 1.5B target)
        --draft-tokens <N>   Tokens the draft proposes per round [default: 4]
        --kv-cache <fmt>     KV cache format: f32, q8_0 or q4_0 (K quantized,
                             V f16) — fits ~2.5-3x more context in the same RAM
    -h, --help               Print this help

EXAMPLES:
    qfz3 --prompt "Hello, who are you?"
    qfz3 --chat
    qfz3 --bench
    qfz3 --serve --port 8080
    qfz3 --chat --draft-model qwen2.5-0.5b-instruct-q4_k_m.gguf
    qfz3 --chat --kv-cache q8_0
    curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \\
      -d '{{"messages":[{{"role":"user","content":"Hello"}}]}}'
    qfz3 -m ai_playground/gemma-2-2b-it-abliterated.Q5_K_M.gguf -p "Explain RLHF"
"#
    );
}

/// Interactive launcher: a highlighted, keyboard-navigable mode picker so
/// every feature has a visible, selectable entry point. Arrow keys move,
/// Enter selects, q/Esc/Ctrl-C cancels.
fn launch_menu(args: &mut Args) -> bool {
    let choice = menu::pick(
        "What should Z.1 do?",
        &[
            "Chat — interactive multi-turn session",
            "Prompt — one-shot generation",
            "Serve — OpenAI-compatible API on 127.0.0.1",
            "Bench — regression check + decode speed",
            "Dump — inspect GGUF header",
            "Help — print all flags and options",
        ],
    );
    match choice {
        Some(0) => {
            args.chat = true;
            true
        }
        Some(1) => {
            print!("Prompt: ");
            let _ = io::stdout().flush();
            let mut line = String::new();
            if io::stdin().lock().read_line(&mut line).unwrap_or(0) == 0 {
                return false;
            }
            let p = line.trim().to_string();
            if p.is_empty() {
                return false;
            }
            args.prompt = Some(p);
            true
        }
        Some(2) => {
            args.serve = true;
            true
        }
        Some(3) => {
            args.bench = true;
            true
        }
        Some(4) => {
            args.dump = true;
            true
        }
        Some(5) => {
            print_help();
            false
        }
        _ => {
            println!("Goodbye.");
            false
        }
    }
}

fn apply_sampling_flags(engine: &mut Engine, args: &Args) {
    let mut sampling = engine.sampling.clone();
    if let Some(t) = args.temperature {
        if t <= 0.0 {
            eprintln!("[Z.1] error: --temperature must be > 0");
            process::exit(2);
        }
        sampling.temperature = t;
    }
    if let Some(p) = args.top_p {
        sampling.top_p = p.clamp(0.01, 1.0);
    }
    if let Some(k) = args.top_k {
        sampling.top_k = if k == 0 { None } else { Some(k) };
    }
    if let Some(p) = args.min_p {
        sampling.min_p = p.clamp(0.0, 1.0);
    }
    if let Some(p) = args.repeat_penalty {
        sampling.repeat_penalty = p.max(1.0);
    }
    if let Err(e) = sampling.validate() {
        eprintln!("[Z.1] error: invalid sampling configuration: {e}");
        process::exit(2);
    }
    engine.set_sampling(sampling);
    engine.set_seed(args.seed);
    if args.json {
        engine.set_json_mode(true);
    }
}

fn main() {
    let mut args = parse_args();

    if args.help {
        banner::print_logo();
        print_help();
        return;
    }

    let mut logo_shown = false;
    if !args.chat && !args.bench && !args.dump && !args.serve && args.prompt.is_none() {
        if io::stdin().is_terminal() && io::stdout().is_terminal() {
            banner::print_logo();
            logo_shown = true;
            if !launch_menu(&mut args) {
                return;
            }
        } else {
            print_help();
            return;
        }
    }

    if (args.chat || args.serve) && !logo_shown {
        banner::print_logo();
    }

    let model_path = args
        .model_path
        .clone()
        .unwrap_or_else(|| PathBuf::from(DEFAULT_MODEL));

    if args.dump {
        let header = GgufHeader::from_file(&model_path).unwrap();
        println!(
            "Version: {}, Tensors: {}, Data offset: {}",
            header.version, header.n_tensors, header.data_offset
        );
        let mut names: Vec<&str> = header.tensors.iter().map(|t| t.name.as_str()).collect();
        names.sort();
        for n in &names {
            println!("  {}", n);
        }
        return;
    }

    let context_len = args.context_len.unwrap_or(4096);

    // Load model
    eprint!("[Z.1] Loading {} … ", model_path.display());
    let _ = io::stderr().flush();

    let kv_type = match args.kv_cache.as_deref() {
        Some(s) => match KVType::parse(s) {
            Some(t) => t,
            None => {
                eprintln!("[Z.1] warning: unknown KV cache format '{s}' — using f32");
                KVType::F32
            }
        },
        None => KVType::F32,
    };

    let mut engine = match Engine::load_with_draft(
        model_path.to_str().unwrap(),
        args.draft_model.as_deref().and_then(|p| p.to_str()),
        context_len,
        None,
        args.threads,
        kv_type,
    ) {
        Ok(e) => {
            eprintln!("OK");
            e
        }
        Err(e) => {
            eprintln!("FAILED: {e}");
            process::exit(1);
        }
    };

    apply_sampling_flags(&mut engine, &args);
    if let Some(k) = args.draft_tokens {
        engine.draft_tokens = k.max(1);
    }
    if engine.draft_info().0 {
        eprintln!(
            "[Z.1] speculative decoding ON — draft proposes {} tokens/round",
            engine.draft_tokens
        );
    }
    let (kv_label, kv_bytes) = engine.kv_info();
    eprintln!(
        "[Z.1] KV cache: {} — {:.1} MB",
        kv_label,
        kv_bytes as f64 / (1024.0 * 1024.0)
    );

    let max_tokens = args.max_tokens.unwrap_or(512);

    if args.bench {
        // Bench: single-shot "The capital of France is" then 3x speed test
        eprintln!("[Z.1] Benchmark mode\n");

        // Phase 1: regression
        eprintln!("── Phase 1: regression ──");
        match engine.generate_rich("The capital of France is", 10) {
            Ok(out) => {
                let pass = out.text.to_lowercase().contains("paris");
                eprintln!(
                    "  result: {:?} prefill={:.0}ms  {}",
                    out.text,
                    out.prompt_ms,
                    if pass { "PASS" } else { "FAIL" }
                );
            }
            Err(e) => {
                eprintln!("  FAIL: {e}");
                return;
            }
        }
        engine.reset();

        // Phase 2: speed
        eprintln!("\n── Phase 2: decode speed (3 runs) ──");
        for run in 1..=3 {
            match engine.generate_rich("Explain transformer attention briefly.", max_tokens) {
                Ok(out) => {
                    let tps = if out.generate_ms > 0.0 {
                        out.completion_tokens as f64 / (out.generate_ms / 1000.0)
                    } else {
                        0.0
                    };
                    eprintln!(
                        "  run {run}: {:.2} tok/s | {} tokens | {:.0}ms decode",
                        tps, out.completion_tokens, out.generate_ms
                    );
                }
                Err(e) => eprintln!("  run {run}: ERROR {e}"),
            }
            engine.reset();
        }
        return;
    }

    if args.serve {
        let port = args.port.unwrap_or(8080);
        if let Err(e) = server::serve(&mut engine, port) {
            eprintln!("[Z.1] server error: {e}");
            process::exit(1);
        }
        return;
    }

    if args.chat {
        // Interactive chat
        let mut engine_json_mode = args.json;
        println!("[Z.1] Interactive chat — type your message, Enter to send.");
        println!("[Z.1] /help = all commands  |  /reset = new conversation  |  /quit = exit\n");

        let stdin = io::stdin();
        loop {
            print!("You: ");
            let _ = io::stdout().flush();
            let mut line = String::new();
            match stdin.lock().read_line(&mut line) {
                Ok(0) | Err(_) => {
                    println!("\n[Z.1] Goodbye.");
                    break;
                }
                Ok(_) => {}
            }
            let trimmed = line.trim().to_string();
            if trimmed.is_empty() {
                continue;
            }
            if trimmed == "/help" {
                println!(
                    "\nCommands:\n  \
                     /help    — this list\n  \
                     /stats   — KV cache usage, sampling settings, conversation state\n  \
                     /json    — toggle JSON-constrained output (/json on, /json off)\n  \
                     /reset   — clear conversation memory and KV cache\n  \
                     /quit    — exit (also /exit or Ctrl-D)\n\n\
                     Sampling knobs (temperature, top-p, top-k, min-p, repeat-penalty, \
                     seed, threads, context-len) are set as CLI flags — run `qfz3 --help`.\n"
                );
                continue;
            }
            if trimmed == "/stats" {
                let (used, cap) = engine.kv_usage();
                let (kv_label, kv_bytes) = engine.kv_info();
                let s = &engine.sampling;
                let top_k = match s.top_k {
                    Some(k) => k.to_string(),
                    None => "off".to_string(),
                };
                let (has_draft, dk) = engine.draft_info();
                println!(
                    "\nKV cache:  {used}/{cap} tokens ({:.0}% full)  [{}, {:.1} MB]\n\
                     Sampling:  temp={}  top-p={}  top-k={top_k}  min-p={}  repeat-penalty={}\n\
                     Speculative: {}\n\
                     Seed:      {}\n",
                    100.0 * used as f64 / cap.max(1) as f64,
                    kv_label,
                    kv_bytes as f64 / (1024.0 * 1024.0),
                    s.temperature,
                    s.top_p,
                    s.min_p,
                    s.repeat_penalty,
                    if has_draft {
                        format!("on — draft proposes {dk} tokens/round")
                    } else {
                        "off (load a draft with --draft-model <path>)".to_string()
                    },
                    engine
                        .seed
                        .map(|v| v.to_string())
                        .unwrap_or_else(|| "random (time-based)".to_string()),
                );
                continue;
            }
            if trimmed == "/json" || trimmed == "/json on" || trimmed == "/json off" {
                let on = match trimmed.as_str() {
                    "/json on" => true,
                    "/json off" => false,
                    _ => !engine_json_mode,
                };
                engine.set_json_mode(on);
                engine_json_mode = on;
                eprintln!(
                    "[Z.1] JSON-constrained output {}",
                    if on { "ON — replies will be valid JSON" } else { "OFF" }
                );
                continue;
            }
            if trimmed == "/reset" {
                engine.reset();
                eprintln!("[Z.1] Conversation reset.");
                continue;
            }
            if trimmed == "/quit" || trimmed == "/exit" {
                println!("[Z.1] Goodbye.");
                break;
            }
            if trimmed.starts_with('/') {
                eprintln!("[Z.1] unknown command '{trimmed}' — /help lists commands");
                continue;
            }

            print!("Z.1:  ");
            let _ = io::stdout().flush();

            match engine.generate_rich(&trimmed, max_tokens) {
                Ok(out) => {
                    print!("{}", out.text);
                    let _ = io::stdout().flush();
                    eprintln!(
                        "\n  [{} tok, {:.0}ms]",
                        out.completion_tokens, out.generate_ms
                    );
                }
                Err(e) => eprintln!("\n[Z.1] error: {e}"),
            }
        }
        return;
    }

    // Single-shot
    if let Some(ref prompt) = args.prompt {
        eprint!("[Z.1] Generating … ");
        let _ = io::stderr().flush();

        match engine.generate_rich(prompt, max_tokens) {
            Ok(out) => {
                println!("{}", out.text);
                eprintln!(
                    "\n[Z.1] {} prompt tokens, {} generated ({:.0}ms prefill, {:.0}ms decode)",
                    out.prompt_tokens, out.completion_tokens, out.prompt_ms, out.generate_ms
                );
            }
            Err(e) => {
                eprintln!("FAILED: {e}");
                process::exit(1);
            }
        }
    }
}
