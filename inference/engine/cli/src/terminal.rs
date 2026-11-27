use magnitude_chat::output::{Completion, OutputEvent, Termination, TimingSnapshot};
use magnitude_chat::request::{
    AssistantTurn, Conversation, Entry, OutputFormat, PromptCache, SamplingControls, Tools,
    UserPart,
};
use magnitude_chat::{
    ChatInput, EndOfGeneration, GenerationControls, GenerationRequest, ReasoningIntent,
};
use magnitude_engine::chat::{self, SessionEvent, SessionLimits};
use magnitude_engine::invocation::{InvocationSource, SingleEngine};
use serde_json::json;
use std::io::{self, BufRead, IsTerminal, Write};
use std::num::{NonZeroU32, NonZeroUsize};
use std::time::Instant;

pub(crate) const BENCH_PROMPT: &str = "What is the capital of France? Answer in one sentence.";

pub(crate) const DEFAULT_SAMPLING: SamplingControls = SamplingControls {
    temperature: 0.0,
    top_p: 1.0,
    top_k: 0,
    min_p: 0.0,
    repetition_penalty: 1.0,
    presence_penalty: 0.0,
    frequency_penalty: 0.0,
    seed: 0,
};

pub(crate) struct Generation {
    pub(crate) max_tokens: NonZeroU32,
    pub(crate) reasoning: ReasoningIntent,
    pub(crate) sampling: SamplingControls,
}

fn request(
    entries: Vec<Entry>,
    generation: &Generation,
    benchmark: bool,
) -> Result<GenerationRequest, String> {
    Ok(GenerationRequest {
        input: ChatInput {
            conversation: Conversation::new(None, entries).map_err(|error| error.to_string())?,
            tools: Tools::none(),
            reasoning: generation.reasoning.clone(),
            output: OutputFormat::Text,
            template_arguments: Default::default(),
        },
        controls: GenerationControls {
            max_output_tokens: Some(generation.max_tokens),
            sampling: generation.sampling,
            stops: Vec::new(),
            end_of_generation: if benchmark {
                EndOfGeneration::Suppress
            } else {
                EndOfGeneration::Stop
            },
            reasoning_budget: None,
            prompt_cache: if benchmark {
                PromptCache::Disabled
            } else {
                PromptCache::Allowed
            },
        },
    })
}

async fn generate(
    engine: &SingleEngine,
    limits: SessionLimits,
    request: GenerationRequest,
    mut output: impl FnMut(OutputEvent, Option<TimingSnapshot>) -> io::Result<()>,
) -> Result<Completion, String> {
    let invocation = engine
        .resolve(engine.name())
        .await
        .map_err(|error| error.to_string())?;
    let (sender, mut events) = tokio::sync::mpsc::channel(32);
    let collect = async move {
        while let Some(event) = events.recv().await {
            match event {
                SessionEvent::Output { event, snapshot } => {
                    output(event, snapshot).map_err(|error| error.to_string())?
                }
                SessionEvent::Completed(completion) => return Ok(completion),
                SessionEvent::Failed(error) => return Err(error.to_string()),
                SessionEvent::Progress(_) | SessionEvent::Admitted { .. } => {}
            }
        }
        Err("generation ended without a completion".into())
    };
    let ((), result) = tokio::join!(chat::generate(invocation, request, limits, sender), collect);
    result
}

fn user(text: String) -> Entry {
    Entry::User(vec![UserPart::Text(text)])
}

struct Markdown {
    terminal: bool,
    line: String,
    code_block: bool,
}

impl Markdown {
    fn new(terminal: bool) -> Self {
        Self {
            terminal,
            line: String::new(),
            code_block: false,
        }
    }

    fn write(&mut self, out: &mut impl Write, text: &str) -> io::Result<()> {
        if !self.terminal {
            out.write_all(text.as_bytes())?;
            return out.flush();
        }
        for ch in text.chars() {
            if ch == '\n' {
                self.render_line(out)?;
                writeln!(out)?;
            } else if !ch.is_control() || ch == '\t' {
                self.line.push(ch);
                // Bound latency on long lines without a Markdown boundary.
                if self.line.len() >= 512 {
                    self.render_line(out)?;
                }
            }
        }
        out.flush()
    }

    fn render_line(&mut self, out: &mut impl Write) -> io::Result<()> {
        let line = self.line.as_str();
        if line.trim_start().starts_with("```") {
            self.code_block = !self.code_block;
            write!(out, "\x1b[2m{line}\x1b[0m")?;
        } else if self.code_block {
            write!(out, "\x1b[36m{line}\x1b[0m")?;
        } else if let Some(heading) = line.strip_prefix('#').and_then(|tail| {
            tail.trim_start_matches('#').strip_prefix(' ')
        }) {
            write!(out, "\x1b[1m{heading}\x1b[0m")?;
        } else {
            let body = if let Some(item) = line.strip_prefix("- ").or_else(|| line.strip_prefix("* ")) {
                write!(out, "• ")?;
                item
            } else {
                line
            };
            inline(out, body)?;
        }
        self.line.clear();
        Ok(())
    }

    fn finish(&mut self, out: &mut impl Write) -> io::Result<()> {
        if !self.line.is_empty() {
            self.render_line(out)?;
        }
        self.code_block = false;
        out.flush()
    }
}

fn inline(out: &mut impl Write, mut line: &str) -> io::Result<()> {
    while let Some(start) = line.find(['*', '`']) {
        let tail = &line[start..];
        let (marker, style) = if tail.starts_with("**") {
            ("**", "\x1b[1m")
        } else if tail.starts_with('`') {
            ("`", "\x1b[36m")
        } else {
            out.write_all(line.as_bytes().get(..=start).unwrap())?;
            line = &tail[1..];
            continue;
        };
        let after = &tail[marker.len()..];
        out.write_all(&line.as_bytes()[..start])?;
        if let Some(end) = after.find(marker) {
            write!(out, "{style}{}\x1b[0m", &after[..end])?;
            line = &after[end + marker.len()..];
        } else {
            out.write_all(marker.as_bytes())?;
            line = after;
        }
    }
    out.write_all(line.as_bytes())
}

fn decode_rate(tokens: u64, decode_ms: f64) -> Option<f64> {
    (decode_ms > 0.0).then(|| tokens.saturating_sub(1) as f64 * 1000.0 / decode_ms)
}

fn termination(reason: &Termination) -> &'static str {
    match reason {
        Termination::Natural => "end of generation",
        Termination::StopSequence(_) => "stop sequence",
        Termination::OutputLimit => "token limit",
        Termination::ToolCalls => "tool calls",
    }
}

fn statistics(reason: &str, snapshot: TimingSnapshot) {
    let rate = decode_rate(snapshot.generated_tokens, snapshot.timings.decode_ms)
        .map_or_else(|| "n/a".into(), |rate| format!("{rate:.2} tok/s"));
    eprintln!(
        "[{reason}] {} prompt ({} cached), {} generated, TTFT {:.0} ms, decode {rate}",
        snapshot.prompt_tokens,
        snapshot.cached_prompt_tokens,
        snapshot.generated_tokens,
        snapshot.timings.time_to_first_token_ms,
    );
}

async fn reply(
    engine: &SingleEngine,
    limits: SessionLimits,
    entries: Vec<Entry>,
    generation: &Generation,
    interactive: bool,
    out: &mut io::StdoutLock<'_>,
) -> Result<Option<AssistantTurn>, String> {
    let mut reasoning = String::new();
    let mut text = String::new();
    let mut markdown = Markdown::new(out.is_terminal());
    let mut latest = None;
    // The session future owns preparation and decoding state. Keep the
    // cancellation select from copying that state into its stack frame.
    let run = Box::pin(generate(
        engine,
        limits,
        request(entries, generation, false)?,
        |event, snapshot| {
            if snapshot.is_some() {
                latest = snapshot;
            }
            match event {
                OutputEvent::ReasoningDelta(delta) => {
                    if interactive {
                        if reasoning.is_empty() {
                            write!(out, "[thinking] ")?;
                        }
                        markdown.write(out, &delta)?;
                    }
                    reasoning.push_str(&delta);
                }
                OutputEvent::TextDelta(delta) => {
                    if interactive && text.is_empty() && !reasoning.is_empty() {
                        markdown.finish(out)?;
                        writeln!(out)?;
                    }
                    markdown.write(out, &delta)?;
                    text.push_str(&delta);
                }
                _ => {}
            }
            Ok(())
        },
    ));
    let result = if interactive {
        tokio::select! {
            biased;
            signal = tokio::signal::ctrl_c() => signal.map(|()| None).map_err(|error| error.to_string()),
            result = run => result.map(Some),
        }
    } else {
        run.await.map(Some)
    };
    markdown.finish(out).map_err(|error| error.to_string())?;
    writeln!(out).map_err(|error| error.to_string())?;
    let Some(completion) = result? else {
        if let Some(snapshot) = latest {
            statistics("interrupted", snapshot);
        } else {
            eprintln!("[interrupted]");
        }
        return Ok(None);
    };
    statistics(termination(&completion.termination), completion.snapshot());
    Ok(Some(AssistantTurn {
        reasoning: (!reasoning.is_empty()).then_some(reasoning),
        text: (!text.is_empty()).then_some(text),
        tool_calls: Vec::new(),
    }))
}

pub(crate) async fn chat(
    engine: SingleEngine,
    limits: SessionLimits,
    prompt: Option<String>,
    generation: Generation,
) -> Result<(), String> {
    let mut out = io::stdout().lock();
    if let Some(prompt) = prompt {
        let _ = reply(
            &engine,
            limits,
            vec![user(prompt)],
            &generation,
            false,
            &mut out,
        )
        .await?;
        return Ok(());
    }

    let mut input = io::stdin().lock();
    let interactive = input.is_terminal();
    let mut history = Vec::new();
    let mut line = String::new();
    loop {
        if interactive {
            write!(out, "> ")
                .and_then(|()| out.flush())
                .map_err(|error| error.to_string())?;
        }
        line.clear();
        if input
            .read_line(&mut line)
            .map_err(|error| error.to_string())?
            == 0
        {
            return Ok(());
        }
        let prompt = line.trim_end_matches(['\r', '\n']);
        match prompt.trim() {
            "/exit" => return Ok(()),
            "/reset" => history.clear(),
            "/help" => {
                writeln!(out, "/help  Show commands\n/reset Clear chat history\n/exit  Quit\nCtrl+C interrupts a reply.")
                    .map_err(|error| error.to_string())?;
            }
            "" => {}
            command if command.starts_with('/') => {
                eprintln!("Unknown command. Use /help to list commands.");
            }
            _ => {
                history.push(user(prompt.to_owned()));
                match reply(
                    &engine,
                    limits,
                    history.clone(),
                    &generation,
                    interactive,
                    &mut out,
                )
                .await
                {
                    Ok(Some(turn)) => history.push(Entry::Assistant(turn)),
                    Ok(None) => {
                        let _ = history.pop();
                    }
                    Err(error) if interactive => {
                        let _ = history.pop();
                        eprintln!("\nmagnitude-engine: {error}");
                    }
                    Err(error) => return Err(error),
                }
            }
        }
    }
}

pub(crate) async fn bench(
    engine: SingleEngine,
    limits: SessionLimits,
    prompt: Option<String>,
    generation: Generation,
    runs: NonZeroUsize,
) -> Result<(), String> {
    let prompt = prompt.unwrap_or_else(|| BENCH_PROMPT.to_owned());
    let request = request(vec![user(prompt)], &generation, true)?;
    for round in 1..=runs.get() {
        let started = Instant::now();
        let completion = generate(&engine, limits, request.clone(), |_, _| Ok(())).await?;
        let Completion { usage, timings, .. } = &completion;
        println!(
            "{}",
            json!({
                "round": round,
                "prompt_tokens": usage.input_tokens,
                "output_tokens": usage.output_tokens,
                "prefill_ms": timings.prompt_ms,
                "decode_ms": timings.decode_ms,
                "decode_tokens_per_second": decode_rate(usage.output_tokens, timings.decode_ms),
                "ttft_ms": timings.time_to_first_token_ms,
                "wall_ms": started.elapsed().as_secs_f64() * 1000.0,
                "draft_tokens": timings.draft_tokens,
                "accepted_draft_tokens": timings.accepted_draft_tokens,
                "termination": termination(&completion.termination),
            })
        );
    }
    Ok(())
}
