//! Local diagnostic events. The CLI subscriber writes to standard error.

use magnitude_chat::conformance::Conformance;

/// The level `RUST_LOG` sets, `warn` where it is unset or empty: every
/// Magnitude process's log filter. A `RUST_LOG` that is no filter is refused.
pub fn log_filter() -> Result<tracing_subscriber::EnvFilter, String> {
    tracing_subscriber::EnvFilter::builder()
        .with_default_directive(tracing_subscriber::filter::LevelFilter::WARN.into())
        .from_env()
        .map_err(|error| format!("RUST_LOG is not a log filter: {error}"))
}

/// Whether log lines written to standard error carry ANSI colour: only when
/// it is a terminal, so a redirected log holds plain text.
pub fn stderr_ansi() -> bool {
    std::io::IsTerminal::is_terminal(&std::io::stderr())
}

/// Write this process's events to standard error, at [`log_filter`]'s level:
/// the subscriber of a process that has no owner of its own for them.
pub fn log_to_stderr() -> Result<(), String> {
    let filter = log_filter()?;
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_ansi(stderr_ansi())
        .with_env_filter(filter)
        .init();
    Ok(())
}

/// Record structural metadata about the compiled grammar.
pub(crate) fn span_grammar(report: &magnitude_grammar::CompileReport) {
    tracing::debug!(?report, "compiled output grammar");
}

pub(crate) fn span_relaxations(relaxations: &[magnitude_chat::Relaxation]) {
    tracing::debug!(count = relaxations.len(), "loosened output schemas");
}

pub(crate) fn span_nonconforming_output(subject: &str, conformance: &Conformance) {
    match conformance {
        Conformance::Conforms => {}
        Conformance::Unenforced { violations, .. } => {
            tracing::debug!(subject, count = violations.len(), "output failed schema validation");
        }
        Conformance::GrammarDefect { violations } => {
            tracing::warn!(subject, count = violations.len(), "output grammar admitted an invalid value");
        }
    }
}
