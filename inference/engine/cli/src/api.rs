use axum::Json;
use axum::Router;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use futures_util::future::BoxFuture;
use magnitude_engine::chat::SessionLimits;
use magnitude_engine::invocation::{InvocationSource, SingleEngine};
use magnitude_engine::options::ExecutionManifest;
use magnitude_engine::worker::EngineClient;
use magnitude_serving::engine::{EngineHost, EngineInvocation};
use magnitude_serving::{
    HostChat, LoadProgress, ModelInvocation, ServedModels, Serving, ServingError,
};
use serde_json::json;
use std::net::SocketAddr;
use std::sync::Arc;

/// The standalone engine's one served model.
struct Standalone {
    engine: SingleEngine,
    limits: SessionLimits,
}

impl ServedModels for Standalone {
    fn invoke(
        &self,
        model: &str,
        _progress: Option<LoadProgress>,
    ) -> BoxFuture<'_, Result<Box<dyn ModelInvocation>, ServingError>> {
        let model = model.to_owned();
        Box::pin(async move {
            let invocation = self.engine.resolve(&model).await?;
            Ok(Box::new(EngineInvocation::new(invocation, self.limits))
                as Box<dyn ModelInvocation>)
        })
    }

    fn host(&self, model: &str) -> BoxFuture<'_, Result<Arc<dyn HostChat>, ServingError>> {
        let model = model.to_owned();
        Box::pin(async move {
            let invocation = self.engine.resolve(&model).await?;
            Ok(Arc::new(EngineHost::new(invocation.host)) as Arc<dyn HostChat>)
        })
    }
}

/// What `/health` and `/v1/models` report.
#[derive(Clone)]
pub(crate) struct Identity {
    model: String,
    context_tokens: u64,
    vocabulary: u64,
    /// What the load decodes with (`drafting`).
    drafting: serde_json::Value,
    engine: EngineClient,
}

/// What a load decodes with, as its resolved policy states it
/// (`ModelPolicy::resolve`): the method it serves (`plain` for a load that
/// drafts nothing, a drafter it could not admit included), the widest draft a
/// round may propose, and how rounds take their budget: `Adaptive` (each
/// round chooses), `{"Fixed": {"generated", "verified"}}`, or null for a
/// plain load or a fixed width alone (every round proposes `proposals`).
pub(crate) fn drafting(manifest: &ExecutionManifest) -> Result<serde_json::Value, String> {
    let model = &manifest.model;
    Ok(json!({
        "method": model.served_method(&manifest.definition)?.name(),
        "proposals": model.method.proposals(),
        "policy": model.draft_policy,
    }))
}

async fn health(State(identity): State<Identity>) -> Response {
    match identity.engine.check() {
        Ok(()) => Json(json!({
            "model": identity.model,
            "context_tokens": identity.context_tokens,
            "vocabulary": identity.vocabulary,
            "drafting": identity.drafting,
            "ready": true,
        }))
        .into_response(),
        Err(error) => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"error": {"message": error.to_string(), "type": "server_error"}})),
        )
            .into_response(),
    }
}

async fn models(State(identity): State<Identity>) -> Json<serde_json::Value> {
    Json(json!({
        "object": "list",
        "data": [{"id": identity.model, "object": "model", "created": 0, "owned_by": "magnitude"}],
    }))
}

async fn memory(State(identity): State<Identity>) -> Response {
    match identity.engine.observe().await {
        Ok(observation) => Json(json!(observation)).into_response(),
        Err(error) => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"error": {"message": error.to_string(), "type": "server_error"}})),
        )
            .into_response(),
    }
}

impl Identity {
    pub(crate) fn new(
        model: String,
        context_tokens: u64,
        vocabulary: u64,
        drafting: serde_json::Value,
        engine: EngineClient,
    ) -> Self {
        Self {
            model,
            context_tokens,
            vocabulary,
            drafting,
            engine,
        }
    }
}

pub(crate) async fn serve(
    engine: SingleEngine,
    limits: SessionLimits,
    identity: Identity,
    address: SocketAddr,
) -> Result<(), String> {
    let serving = Serving::new(Arc::new(Standalone { engine, limits }));
    let app = Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(models))
        .route("/v1/memory", get(memory))
        .with_state(identity)
        .merge(
            Router::new()
                .route(
                    "/v1/count",
                    post(magnitude_serving::chat::count_chat_tokens),
                )
                .with_state(serving.clone()),
        )
        .merge(
            Router::new()
                .route(
                    "/v1/chat/completions",
                    post(magnitude_serving::chat::chat_completions),
                )
                .layer(axum::extract::DefaultBodyLimit::max(
                    magnitude_serving::MAX_HTTP_BODY_BYTES,
                ))
                .with_state(serving),
        );
    let listener = tokio::net::TcpListener::bind(address)
        .await
        .map_err(|error| format!("binding {address}: {error}"))?;
    let address = listener.local_addr().map_err(|error| error.to_string())?;
    eprintln!("magnitude-engine: serving http://{address}/v1/chat/completions");
    axum::serve(listener, app)
        .await
        .map_err(|error| error.to_string())
}
