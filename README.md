# Magnitude Lite

A local GGUF inference CLI for Linux x86‑64, derived from Magnitude's Rust engine. The build produces one executable, `magnitude-engine`. It uses the CPU by default. Vulkan acceleration and the loopback OpenAI API are Cargo features.

## Build from source

Install the Rust toolchain pinned in [`inference/rust-toolchain.toml`](inference/rust-toolchain.toml) and a native C/C++ toolchain with C++17 support. On Debian or Ubuntu the system build package is `build-essential`. Cargo compiles the vendored C/C++ sources through the system compiler.

```sh
rustup toolchain install 1.91.1 --profile minimal --component rustfmt --component clippy
cd inference
cargo fetch --locked --target x86_64-unknown-linux-gnu
cargo build --locked --offline --release
```

`cargo fetch` acquires checksum-pinned crate source archives. You can copy that Cargo cache to a disconnected build machine with the same installed toolchain. The release build runs offline. The executable is `inference/target/release/magnitude-engine` relative to the repository root.

To build the loopback API, use `cargo build --locked --offline --release --features server`. To build Vulkan support, use `--features vulkan`, or `--features server,vulkan` for both. Vulkan needs a system Vulkan loader and a suitable installed ICD at runtime. The shader compiler and SPIR-V tools build from source. The CPU build skips those components.

## Run locally

From the repository root, provide your own compatible GGUF with tokenizer metadata and a chat template.

```sh
inference/target/release/magnitude-engine chat \
  --model /path/to/model.gguf --context-tokens 4096

inference/target/release/magnitude-engine chat \
  --model /path/to/model.gguf --context-tokens 4096 \
  --no-thinking --temperature 0.7 --top-p 0.95 --top-k 40 \
  --repetition-penalty 1.05 --seed 42 --prompt 'Explain why the sky is blue.'

inference/target/release/magnitude-engine bench \
  --model /path/to/model.gguf --context-tokens 4096 \
  --max-tokens 64 --runs 3
```

In the terminal, enter one turn per line. Use `/help` to list commands, `/reset` to clear history, and `/exit` or EOF to quit. Ctrl+C interrupts the current generation and discards that turn from history. Chat writes the stop reason, input and output token counts, time to first token, and decode rate to stderr. Terminal output styles headings, bullets, bold, and code. Redirected stdout preserves the generated Markdown.

`--no-thinking` and `--thinking on|off` select a template-supported reasoning mode. Chat and bench use the model template's default mode unless requested. Temperature defaults to 0 for greedy decoding. Use a positive temperature for sampling with `--top-p`, `--top-k`, and `--seed`. Set `RUST_LOG=info` to see model loading and engine diagnostics.

`bench` loads once and prints JSON per round with token counts, prefill and decode durations, time to first token, request wall time, termination reason, and speculative-decoding counts. Each round starts with a fresh prompt and suppresses EOS for a fixed generation workload. The context setting must fit the model's declared limit. Omitting it uses the model's declared limit.

- Repeat `--model` to supply all shards of a GGUF. `--projector FILE` supplies a local vision projector. `--no-projector` turns off sibling projector discovery.
- For text chat with an Ollama-format Gemma 4 blob, use its existing local file as `--model` with `--no-projector`. Recognized inline vision data is left unused. A bundled Gemma 4 instruction template is available for that format when the file carries no template.
- Pass `--device vulkan` to select Vulkan in a build with Vulkan support. `--device auto` selects a usable accelerator and falls back to CPU.
- Pass `--cache-dir DIR` to retain local tuning records. `--tuning-budget SECONDS`, `--fresh-tuning`, and `--tuning-trace FILE` control preparation. A cold tuning run can take substantially longer than a cached load.
- The engine retains native quantized-weight inference, KV codecs, MoE expert streaming, and host/disk placement. `--weight-cap BYTES` or `--device-room BYTES` constrains placement. The planner chooses a feasible placement for the model and storage it discovers.
- `--method auto` uses an admitted draft supplied with `--draft FILE` or the target model's built-in prediction head. `--method plain` selects ordinary decoding. `--help` lists the supported methods and tuning controls.

### Optional loopback API

```sh
inference/target/release/magnitude-engine serve \
  --model /path/to/model.gguf --context-tokens 4096 \
  --served-model local --port 8080

curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"local","messages":[{"role":"user","content":"Say hello."}],"max_completion_tokens":64}'
```

The server accepts loopback addresses only. It provides `/v1/models`, `/v1/chat/completions` with JSON or streaming responses, and local diagnostics. Image input uses embedded data URLs. The application has no updater, download client, or telemetry exporter. See the [source and dependency audit](inference/AUDIT.md) for the trust boundary around native code and driver selection.

### Linux CI artifacts

The `Magnitude Lite Linux` workflow builds CPU and server+Vulkan archives from source. Each archive includes `magnitude-engine` and its `SHA256SUMS`. Check the downloaded archive with `sha256sum -c ARCHIVE.tar.gz.sha256`, then extract it and check the executable with `sha256sum -c SHA256SUMS` in the extracted directory. [GitHub Actions runs](https://github.com/miron404/magnitude/actions/workflows/magnitude-lite-linux.yml)

The engine is licensed under [Apache 2.0](LICENSE). See [NOTICE](NOTICE) for upstream and vendored-source attribution.
