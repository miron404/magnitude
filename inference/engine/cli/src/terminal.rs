use magnitude_chat::output::{Completion, OutputEvent};
use magnitude_chat::request::{
    AssistantTurn, Conversation, Entry, OutputFormat, PromptCache, SamplingControls, Tools,
    UserPart,
};
use magnitude_chat::{ChatInput, EndOfGeneration, GenerationControls, GenerationRequest};
use magnitude_engine::chat::{self, SessionEvent, SessionLimits};
use magnitude_engine::invocation::{InvocationSource, SingleEngine};
use serde_json::json;
use std::io::{self, BufRead, IsTerminal, Write};
use std::num::{NonZeroU32, NonZeroUsize};
use std::time::Instant;

pub(crate) const BENCH_PROMPT: &str = "What is the capital of France? Answer in one sentence.";

fn request(
    entries: Vec<Entry>,
    max_tokens: NonZeroU32,
    benchmark: bool,
) -> Result<GenerationRequest, String> {
    Ok(GenerationRequest {
        input: ChatInput {
            conversation: Conversation::new(None, entries).map_err(|error| error.to_string())?,
            tools: Tools::none(),
            reasoning: Default::default(),
            output: OutputFormat::Text,
            template_arguments: Default::default(),
        },
        controls: GenerationControls {
            max_output_tokens: Some(max_tokens),
            sampling: SamplingControls {
                temperature: 0.0,
                top_p: 1.0,
                top_k: 0,
                min_p: 0.0,
                repetition_penalty: 1.0,
                presence_penalty: 0.0,
                frequency_penalty: 0.0,
                seed: 0,
            },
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
    mut output: impl FnMut(OutputEvent) -> io::Result<()>,
) -> Result<Completion, String> {
    let invocation = engine
        .resolve(engine.name())
        .await
        .map_err(|error| error.to_string())?;
    let (sender, mut events) = tokio::sync::mpsc::channel(32);
    let collect = async move {
        while let Some(event) = events.recv().await {
            match event {
                SessionEvent::Output { event, .. } => {
                    output(event).map_err(|error| error.to_string())?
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

fn write_delta(out: &mut impl Write, text: &str, terminal: bool) -> io::Result<()> {
    if terminal {
        let visible: String = text
            .chars()
            .filter(|ch| !ch.is_control() || matches!(ch, '\n' | '\t'))
            .collect();
        out.write_all(visible.as_bytes())?;
    } else {
        out.write_all(text.as_bytes())?;
    }
    out.flush()
}

async fn reply(
    engine: &SingleEngine,
    limits: SessionLimits,
    entries: Vec<Entry>,
    max_tokens: NonZeroU32,
    interactive: bool,
    out: &mut io::StdoutLock<'_>,
) -> Result<AssistantTurn, String> {
    let mut reasoning = String::new();
    let mut text = String::new();
    let terminal = out.is_terminal();
    generate(
        engine,
        limits,
        request(entries, max_tokens, false)?,
        |event| {
            match event {
                OutputEvent::ReasoningDelta(delta) => {
                    if interactive {
                        if reasoning.is_empty() {
                            write!(out, "[thinking] ")?;
                        }
                        write_delta(out, &delta, terminal)?;
                    }
                    reasoning.push_str(&delta);
                }
                OutputEvent::TextDelta(delta) => {
                    if interactive && text.is_empty() && !reasoning.is_empty() {
                        writeln!(out)?;
                    }
                    write_delta(out, &delta, terminal)?;
                    text.push_str(&delta);
                }
                _ => {}
            }
            Ok(())
        },
    )
    .await?;
    writeln!(out).map_err(|error| error.to_string())?;
    Ok(AssistantTurn {
        reasoning: (!reasoning.is_empty()).then_some(reasoning),
        text: (!text.is_empty()).then_some(text),
        tool_calls: Vec::new(),
    })
}

pub(crate) async fn chat(
    engine: SingleEngine,
    limits: SessionLimits,
    prompt: Option<String>,
    max_tokens: NonZeroU32,
) -> Result<(), String> {
    let mut out = io::stdout().lock();
    if let Some(prompt) = prompt {
        reply(
            &engine,
            limits,
            vec![user(prompt)],
            max_tokens,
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
            "" => {}
            _ => {
                history.push(user(prompt.to_owned()));
                match reply(
                    &engine,
                    limits,
                    history.clone(),
                    max_tokens,
                    interactive,
                    &mut out,
                )
                .await
                {
                    Ok(turn) => history.push(Entry::Assistant(turn)),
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
    max_tokens: NonZeroU32,
    runs: NonZeroUsize,
) -> Result<(), String> {
    let prompt = prompt.unwrap_or_else(|| BENCH_PROMPT.to_owned());
    let request = request(vec![user(prompt)], max_tokens, true)?;
    for round in 1..=runs.get() {
        let started = Instant::now();
        let Completion { usage, timings, .. } =
            generate(&engine, limits, request.clone(), |_| Ok(())).await?;
        println!(
            "{}",
            json!({
                "round": round,
                "prompt_tokens": usage.input_tokens,
                "output_tokens": usage.output_tokens,
                "prefill_ms": timings.prompt_ms,
                "decode_ms": timings.decode_ms,
                "decode_tokens_per_second": (timings.decode_ms > 0.0).then(|| usage.output_tokens.saturating_sub(1) as f64 * 1000.0 / timings.decode_ms),
                "ttft_ms": timings.time_to_first_token_ms,
                "wall_ms": started.elapsed().as_secs_f64() * 1000.0,
                "draft_tokens": timings.draft_tokens,
                "accepted_draft_tokens": timings.accepted_draft_tokens,
            })
        );
    }
    Ok(())
}
