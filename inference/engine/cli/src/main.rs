//! Local model loading and the native CLI entry points.
#[cfg(feature = "server")]
mod api;
mod terminal;

use magnitude_chat::ReasoningIntent;
use magnitude_engine::chat::SessionLimits;
use magnitude_engine::composition::{EngineConfiguration, start_in_process};
use magnitude_engine::invocation::SingleEngine;
use magnitude_engine::options::{
    DraftPolicy, ModelMethod, ModelPolicy, PackageOptions, ProjectorSelection,
    standard_service_limits,
};
use magnitude_engine::telemetry::log_to_stderr;
use magnitude_engine::worker::transport::stdio_worker_transport;
use magnitude_engine::worker::{WorkerExit, serve_worker};
use magnitude_executor::platform::{DeviceRequest, ReleaseRate};
use magnitude_executor::{ExecutionPath, TuningSettings, WeightBound};
use magnitude_state::KvCodec;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::num::{NonZeroU32, NonZeroUsize};
use std::path::PathBuf;
use std::time::{Duration, Instant};

enum Mode {
    Chat {
        prompt: Option<String>,
        generation: terminal::Generation,
    },
    Bench {
        prompt: Option<String>,
        generation: terminal::Generation,
        runs: NonZeroUsize,
    },
    #[cfg(feature = "server")]
    Serve(SocketAddr),
}

struct Options {
    mode: Mode,
    target_shards: Vec<PathBuf>,
    projector: ProjectorSelection,
    draft: Option<PathBuf>,
    served_model: String,
    context_tokens: Option<usize>,
    output_capacity: usize,
    prefill_tokens: usize,
    method: ModelMethod,
    mtp_proposals: Option<u8>,
    draft_policy: Option<DraftPolicy>,
    kv_codec: Option<KvCodec>,
    numerical_profile: Option<magnitude_executor::NumericalProfile>,
    lookahead: bool,
    weight_bound: Option<WeightBound>,
    device: DeviceRequest,
    kernel_cache: Option<PathBuf>,
    tuning: TuningSettings,
    tuning_trace: Option<PathBuf>,
}

const USAGE: &str = "Usage: magnitude-engine [chat|bench|serve] --model TARGET.gguf [OPTIONS]

  chat    Read turns from the terminal (default), or use --prompt for one turn
  bench   Measure a fixed generation workload in process (--runs, default 3)
  serve   Serve OpenAI Chat Completions over loopback (build with --features server)

  --prompt TEXT --max-tokens N                      Chat and bench only
  --no-thinking | --thinking on|off                Set the chat template's reasoning mode
  --temperature T --top-p P --top-k K              Chat and bench sampling (T=0 is greedy)
  --repetition-penalty P --seed N                   Chat and bench sampling
  --host IP --port N --served-model NAME            Serve only, loopback by default
  --model FILE                                     Repeat for GGUF shards
  --device cpu|auto|vulkan|SELECTOR                 CPU by default, Vulkan is opt-in
  --projector FILE | --no-projector
  --draft FILE --method auto|plain|mtp|dflash|dspark|dflash2|lilicorr
  --mtp-proposals N --draft-budget JSON|adaptive
  --context-tokens N --output-capacity N --prefill-tokens N
  --kv-codec dense|affine-k8v4 --numerical-profile JSON_FILE --lookahead on|off
  --weight-cap BYTES | --device-room BYTES
  --cache-dir DIR --tuning-budget SECONDS --fresh-tuning --tuning-trace FILE";

fn server_mode(address: SocketAddr) -> Result<Mode, String> {
    #[cfg(feature = "server")]
    {
        Ok(Mode::Serve(address))
    }
    #[cfg(not(feature = "server"))]
    {
        let _ = address;
        Err("serve requires a build with --features server".into())
    }
}

fn loopback(host: &str) -> Result<IpAddr, String> {
    if host == "localhost" {
        return Ok(Ipv4Addr::LOCALHOST.into());
    }
    host.parse::<IpAddr>()
        .ok()
        .filter(IpAddr::is_loopback)
        .ok_or_else(|| "--host requires a loopback IP address or localhost".into())
}

/// The load's one weight bound, `given`: `--weight-cap` and `--device-room`
/// bound the weights in ways of their own, so a load takes one of them.
fn bound(set: Option<WeightBound>, given: WeightBound) -> Result<Option<WeightBound>, String> {
    match set {
        None => Ok(Some(given)),
        Some(_) => Err("--weight-cap and --device-room are one bound each: give one, once".into()),
    }
}

/// `on` or `off`.
fn switch(flag: &str, value: &str) -> Result<bool, String> {
    match value {
        "on" => Ok(true),
        "off" => Ok(false),
        other => Err(format!("{flag} takes on or off, not {other}")),
    }
}

fn value(flag: &str, args: &mut impl Iterator<Item = String>) -> Result<String, String> {
    args.next()
        .ok_or_else(|| format!("{flag} requires a value"))
}

fn number<T: std::str::FromStr>(
    flag: &str,
    args: &mut impl Iterator<Item = String>,
) -> Result<T, String>
where
    T::Err: std::fmt::Display,
{
    value(flag, args)?
        .parse()
        .map_err(|error| format!("{flag}: {error}"))
}

fn parse(args: impl Iterator<Item = String>) -> Result<Options, String> {
    let mut args = args.peekable();
    let command = match args.peek().map(String::as_str) {
        Some("chat" | "bench" | "serve") => args.next(),
        _ => None,
    };
    let mut prompt = None;
    let mut max_tokens = None;
    let mut runs = None;
    let mut reasoning = None;
    let mut sampling = None;
    let defaults = ModelPolicy::default();
    let mut target_shards = Vec::new();
    let mut projector = ProjectorSelection::Discover;
    let mut draft = None;
    let mut host = None;
    let mut port = None;
    let mut served_model = None;
    let mut context_tokens = None;
    let mut output_capacity = 256;
    let mut prefill_tokens = standard_service_limits().prefill_tokens;
    let mut method = ModelMethod::Auto;
    let mut mtp_proposals = None;
    let mut draft_policy = None;
    let mut kv_codec = defaults.kv_codec;
    let mut numerical_profile = defaults.numerical_profile;
    let mut lookahead = defaults.lookahead;
    let mut weight_bound = defaults.weight_bound;
    let mut device = DeviceRequest::Backend(seismic::BackendName::Cpu);
    let mut kernel_cache = None;
    let mut tuning = TuningSettings::STANDARD;
    let mut tuning_trace = None;
    while let Some(flag) = args.next() {
        match flag.as_str() {
            "--model" => target_shards.push(PathBuf::from(value(&flag, &mut args)?)),
            "--projector" => {
                projector = ProjectorSelection::Explicit(PathBuf::from(value(&flag, &mut args)?))
            }
            "--no-projector" => projector = ProjectorSelection::Disabled,
            "--draft" => draft = Some(PathBuf::from(value(&flag, &mut args)?)),
            "--prompt" => prompt = Some(value(&flag, &mut args)?),
            "--max-tokens" => max_tokens = Some(number(&flag, &mut args)?),
            "--runs" => runs = Some(number(&flag, &mut args)?),
            "--no-thinking" => reasoning = Some(ReasoningIntent::Disabled),
            "--thinking" => {
                reasoning = Some(if switch(&flag, &value(&flag, &mut args)?)? {
                    ReasoningIntent::Enabled
                } else {
                    ReasoningIntent::Disabled
                });
            }
            "--temperature" => {
                sampling.get_or_insert(terminal::DEFAULT_SAMPLING).temperature =
                    number(&flag, &mut args)?;
            }
            "--top-p" => {
                sampling.get_or_insert(terminal::DEFAULT_SAMPLING).top_p =
                    number(&flag, &mut args)?;
            }
            "--top-k" => {
                sampling.get_or_insert(terminal::DEFAULT_SAMPLING).top_k =
                    number(&flag, &mut args)?;
            }
            "--repetition-penalty" => {
                sampling.get_or_insert(terminal::DEFAULT_SAMPLING).repetition_penalty =
                    number(&flag, &mut args)?;
            }
            "--seed" => {
                sampling.get_or_insert(terminal::DEFAULT_SAMPLING).seed =
                    number(&flag, &mut args)?;
            }
            "--host" => host = Some(loopback(&value(&flag, &mut args)?)?),
            "--port" => port = Some(number(&flag, &mut args)?),
            "--served-model" => served_model = Some(value(&flag, &mut args)?),
            "--context-tokens" => context_tokens = Some(number(&flag, &mut args)?),
            "--output-capacity" => output_capacity = number(&flag, &mut args)?,
            "--prefill-tokens" => prefill_tokens = number(&flag, &mut args)?,
            "--method" => {
                let name = value(&flag, &mut args)?;
                method = ModelMethod::named(&name)
                    .ok_or_else(|| format!("unknown generation method: {name}"))?;
            }
            "--mtp-proposals" => mtp_proposals = Some(number(&flag, &mut args)?),
            "--draft-budget" => {
                let budget = value(&flag, &mut args)?;
                draft_policy = Some(if budget == "adaptive" {
                    DraftPolicy::Adaptive
                } else {
                    DraftPolicy::Fixed(
                        serde_json::from_str(&budget)
                            .map_err(|error| format!("--draft-budget: {error}"))?,
                    )
                });
            }
            "--kv-codec" => kv_codec = Some(value(&flag, &mut args)?.parse()?),
            "--numerical-profile" => {
                let path = value(&flag, &mut args)?;
                numerical_profile =
                    Some(magnitude_executor::NumericalProfile::read(path.as_ref())?);
            }
            "--lookahead" => lookahead = switch(&flag, &value(&flag, &mut args)?)?,
            "--weight-cap" => {
                weight_bound = bound(weight_bound, WeightBound::Cap(number(&flag, &mut args)?))?
            }
            "--device-room" => {
                weight_bound = bound(weight_bound, WeightBound::Room(number(&flag, &mut args)?))?
            }
            "--device" => {
                device = value(&flag, &mut args)?
                    .parse()
                    .map_err(|error| format!("--device: {error}"))?
            }
            "--cache-dir" => kernel_cache = Some(PathBuf::from(value(&flag, &mut args)?)),
            "--tuning-budget" => {
                let seconds: f64 = number(&flag, &mut args)?;
                tuning.budget = Duration::try_from_secs_f64(seconds)
                    .ok()
                    .filter(|budget| !budget.is_zero())
                    .ok_or("--tuning-budget takes a positive number of seconds")?;
            }
            "--fresh-tuning" => tuning.fresh = true,
            "--tuning-trace" => tuning_trace = Some(PathBuf::from(value(&flag, &mut args)?)),
            "--version" | "-V" => {
                println!("magnitude-engine {}", env!("CARGO_PKG_VERSION"));
                std::process::exit(0);
            }
            "--help" | "-h" => {
                println!("{USAGE}");
                std::process::exit(0);
            }
            other => return Err(format!("unknown flag: {other} (try --help)")),
        }
    }
    let listener_options = host.is_some() || port.is_some();
    // The upstream benchmark adapter requests its listener with --host/--port.
    let serve = command.as_deref() == Some("serve") || (command.is_none() && listener_options);
    let mode = if serve {
        if prompt.is_some() || max_tokens.is_some() || runs.is_some() || reasoning.is_some() || sampling.is_some() {
            return Err("prompt, sampling, reasoning and benchmark flags require chat or bench".into());
        }
        server_mode(SocketAddr::new(
            host.unwrap_or(Ipv4Addr::LOCALHOST.into()),
            port.unwrap_or(8080),
        ))?
    } else {
        if listener_options || served_model.is_some() {
            return Err("--host, --port, and --served-model require serve".into());
        }
        let bench = command.as_deref() == Some("bench");
        let sampling = sampling.unwrap_or(terminal::DEFAULT_SAMPLING);
        sampling.shaping()?;
        let generation = terminal::Generation {
            max_tokens: max_tokens.unwrap_or(NonZeroU32::new(if bench { 64 } else { 256 }).unwrap()),
            reasoning: reasoning.unwrap_or_default(),
            sampling,
        };
        if bench {
            Mode::Bench {
                prompt,
                generation,
                runs: runs.unwrap_or(NonZeroUsize::new(3).unwrap()),
            }
        } else {
            if runs.is_some() {
                return Err("--runs requires bench".into());
            }
            Mode::Chat { prompt, generation }
        }
    };
    let backend = match device {
        DeviceRequest::Automatic => None,
        DeviceRequest::Backend(backend) => Some(backend),
        DeviceRequest::Selector(selector) => Some(selector.backend()),
    };
    match backend {
        Some(seismic::BackendName::Vulkan) if !cfg!(feature = "vulkan") => {
            return Err("Vulkan requires a build with --features vulkan".into());
        }
        Some(seismic::BackendName::Cuda | seismic::BackendName::Metal) => {
            return Err("the Linux CLI supports CPU and Vulkan devices".into());
        }
        _ => {}
    }
    if target_shards.is_empty() {
        return Err("--model is required".into());
    }
    let served_model = match served_model {
        Some(name) => name,
        None => target_shards[0]
            .file_stem()
            .map(|name| name.to_string_lossy().into_owned())
            .ok_or("--served-model is required when the model path has no file name")?,
    };
    if context_tokens == Some(0) || output_capacity == 0 || prefill_tokens == 0 {
        return Err("context, output capacity, and prefill tokens must be positive".into());
    }
    Ok(Options {
        mode,
        target_shards,
        projector,
        draft,
        served_model,
        context_tokens,
        output_capacity,
        prefill_tokens,
        method,
        mtp_proposals,
        draft_policy,
        kv_codec,
        numerical_profile,
        lookahead,
        weight_bound,
        device,
        kernel_cache,
        tuning,
        tuning_trace,
    })
}

/// The argument this executable runs the engine's worker under: what it
/// starts itself as for a model's Prepare.
const WORKER_ARGUMENT: &str = "--worker";

fn main() {
    magnitude_executor::main("magnitude-main", start)
}

fn start() {
    if std::env::args().nth(1).as_deref() == Some(WORKER_ARGUMENT) {
        if let Err(error) = log_to_stderr() {
            eprintln!("magnitude-engine: {error}");
            std::process::exit(1);
        }
        let served = serve_worker(stdio_worker_transport());
        let code = match &served.exit {
            WorkerExit::Prepared | WorkerExit::Shutdown => 0,
            exit => {
                eprintln!("magnitude-engine: worker ended: {exit:?}");
                1
            }
        };
        served.end_process(code);
    }
    if let Err(error) = run() {
        eprintln!("magnitude-engine: {error}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let load_started = Instant::now();
    let options = parse(std::env::args().skip(1))?;
    log_to_stderr()?;
    let mut service = standard_service_limits();
    service.prefill_tokens = options.prefill_tokens;
    // The machine's figures live in the kernel cache, keyed by its host.
    let topology = match &options.kernel_cache {
        Some(_) => Some(
            seismic::Devices::discover(&[])
                .map_err(|error| error.to_string())?
                .topology(),
        ),
        None => None,
    };
    let release = ReleaseRate::of_machine(options.kernel_cache.as_deref().zip(topology.as_deref()));
    let mut resolved = EngineConfiguration {
        package: PackageOptions {
            target_shards: options.target_shards,
            projector: options.projector,
            draft: options.draft,
        },
        model: ModelPolicy {
            draft_policy: options.draft_policy,
            method: options.method,
            mtp_proposals: options.mtp_proposals,
            kv_codec: options.kv_codec,
            lookahead: options.lookahead,
            exported_logits_rows: 0,
            numerical_profile: options.numerical_profile,
            weight_bound: options.weight_bound,
            record_routes: false,
        },
        context_tokens: options.context_tokens,
        service,
        path: ExecutionPath::Native,
        device: options.device,
        kernel_cache: options.kernel_cache,
        release,
    }
    .resolve()
    .map_err(|error| error.to_string())?;
    resolved.manifest.tuning = options.tuning;
    resolved.manifest.tuning_trace = options.tuning_trace;
    tracing::info!(seconds = load_started.elapsed().as_secs_f64(), "resolved model");
    let geometry = &resolved.host.definition().decoder;
    let (context_tokens, vocabulary) = (geometry.context_limit, geometry.vocabulary);
    #[cfg(feature = "server")]
    let drafting = api::drafting(&resolved.manifest)?;
    let worker_started = Instant::now();
    let mut reported = None;
    let mut worker = std::process::Command::new(
        std::env::current_exe().map_err(|error| format!("locating this executable: {error}"))?,
    );
    #[cfg(unix)]
    if matches!(options.mode, Mode::Chat { prompt: None, .. }) {
        use std::os::unix::process::CommandExt;
        // Terminal SIGINT belongs to the chat, whose request drop cancels the worker.
        worker.process_group(0);
    }
    worker.arg(WORKER_ARGUMENT);
    let ready = start_in_process(resolved, worker, |progress| {
        // Each step once; its measured progress repeats per unit and weight.
        let step = std::mem::discriminant(&progress);
        if reported != Some(step) {
            reported = Some(step);
            tracing::info!(?progress, "loading model");
        }
    })
    .map_err(|error| error.to_string())?;
    tracing::info!(seconds = worker_started.elapsed().as_secs_f64(), "worker ready");
    let backend = ready.ready_info().backend;
    let (host, engine, _) = ready.into_parts();
    let limits = SessionLimits {
        output_capacity: options.output_capacity,
        max_output_bytes: 8 << 20,
    };
    tracing::info!(
        model = %options.served_model,
        backend = backend.as_str(),
        context_tokens,
        vocabulary,
        seconds = load_started.elapsed().as_secs_f64(),
        "model ready"
    );
    let runtime = seismic_threads_tokio::runtime().map_err(|error| error.to_string())?;
    #[cfg(feature = "server")]
    let identity = api::Identity::new(
        options.served_model.clone(),
        context_tokens,
        vocabulary,
        drafting,
        engine.clone(),
    );
    let engine = SingleEngine::new(options.served_model, host, engine);
    runtime.block_on(async move {
        match options.mode {
            Mode::Chat { prompt, generation } => {
                terminal::chat(engine, limits, prompt, generation).await
            }
            Mode::Bench {
                prompt,
                generation,
                runs,
            } => terminal::bench(engine, limits, prompt, generation, runs).await,
            #[cfg(feature = "server")]
            Mode::Serve(address) => api::serve(engine, limits, identity, address).await,
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn listener_addresses_are_loopback_literals() {
        for host in ["localhost", "127.0.0.1", "::1"] {
            assert!(loopback(host).unwrap().is_loopback());
        }
        for host in ["0.0.0.0", "::", "192.0.2.1", "example.org"] {
            assert!(loopback(host).is_err());
        }
    }

    #[test]
    fn terminal_defaults_to_cpu_and_rejects_zero_runs() {
        let options = parse(["--model", "local.gguf"].into_iter().map(String::from)).unwrap();
        assert!(matches!(options.mode, Mode::Chat { .. }));
        assert_eq!(
            options.device,
            DeviceRequest::Backend(seismic::BackendName::Cpu)
        );
        assert!(
            parse(
                ["bench", "--model", "local.gguf", "--runs", "0"]
                    .into_iter()
                    .map(String::from)
            )
            .is_err()
        );
    }
}
