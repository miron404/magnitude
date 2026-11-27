# Linux CLI source and dependency audit

## Build boundary

The upstream baseline is `252f74a01e48bb18885654cf74b9fc5e95e02004`. Its Rust entry point is `inference/engine/cli`, independently of the Bun release pipeline. The fork makes that target the default member, with `evaluation/harness` available for `mrig`. Cargo resolves the engine, executor, model families, chat/templates, generation, scheduling, state, kernels, Seismic and their path dependencies. The isolated filesystem/process helpers in `service/utils` are part of that graph.

The workspace excludes the hosted service, model acquisition, desktop launcher, update pipeline, web UI, TypeScript packages, agent integrations and Python bindings from the source build. Their upstream source remains in the checkout for reference. The native template implementation is vendored in `engine/templates/native`. The fork drops the dangling `native/llama-cpp-rs` gitlink, which the CLI does not use.

To reproduce the Linux dependency inventory from `inference/`:

```sh
cargo tree --locked --offline -p magnitude-engine-cli \
  --target x86_64-unknown-linux-gnu --edges normal,build
cargo tree --locked --offline -p magnitude-engine-cli \
  --target x86_64-unknown-linux-gnu --edges normal,build --features server,vulkan
```

Build and runtime closures use workspace paths and checksum-pinned crates.io source. Comparing unique package names and versions in the Linux normal/build closure gives 344 for the unmodified CLI, 253 for the CPU build, 287 with `server`, 262 with `vulkan`, and 296 with both. The full workspace lock also includes the dependencies of optional features and development targets. For local-model checks, `mrig script` can run a test against a GGUF already on the host. Catalog-backed instruments depend on the upstream acquisition tool, which is outside this workspace.

## Network and vendor libraries

- The original CLI installed an OTLP HTTP trace exporter, defaulting to `http://127.0.0.1:27686/v1/traces` and accepting an arbitrary `--telemetry` URL. The fork removes the exporter, SDK, API instrumentation and endpoint flag. Diagnostic events go to stderr under `RUST_LOG`. In-memory executor counters still feed the scheduling and tuning logic.
- The CLI closure excludes `reqwest`, `hf-hub`, OpenTelemetry, TLS clients, the release updater and the NVRTC downloader. The API build adds an inbound HTTP listener, restricted to literal loopback IPs or the exact alias `localhost`, which maps directly to `127.0.0.1`. The request handlers accept base64 image data and reject image URLs that would require a fetch. The JSON Schema dependency disables HTTP and file resolution through its Cargo features. Tool-call output is returned as data for the client.
- Upstream release packaging staged NVIDIA's proprietary NVRTC redistributable. The Linux CLI uses Cargo directly. The remaining CUDA source in Seismic shares one disabled-by-default boundary for loading CUDA, NVRTC and NVML. The CLI exposes CPU and Vulkan. Its Cargo features do not enable the NVIDIA loader. The Metal runtime is conditional on macOS.
- The Vulkan feature loads the system Vulkan loader and may load installed ICDs at discovery, including when a CPU device is subsequently selected. The loader, driver and environment overrides are outside the app's source boundary. Use the default CPU build for an executable with no GPU driver discovery. For a source-built Vulkan stack, use the system loader with a Mesa ICD.

The upstream integration paths reviewed include `cli/src/commands/update-runtime.ts`, `desktop/src/main.ts`, `packages/release/scripts/build/nvrtc.ts` and `inference/service/server/src/telemetry.rs`. They are outside the CLI build closure. In the `server` build, Axum selects Hyper's server feature.

## Native build, embedded data and unsafe boundaries

| Area | Source and review findings |
| --- | --- |
| Project `build.rs` | Engine and backend identity scripts hash local sources, the lock, target and compiler. Their subprocesses query local `rustc`, `cargo metadata --offline --no-deps`, or the C++ compiler. Seismic and kernel scripts generate Rust, tables, manifests and checked kernel bundles in Cargo's `OUT_DIR`. The template build passes an explicit local C++ file list to `cc`. |
| Registry native builds | `onig_sys` builds Oniguruma from source by default. With Vulkan, `glslang-sys` and `spirv-tools-sys` compile their bundled C++ source via `cc`. Cranelift generators supply the CPU compiler. `spm_precompiled` is Rust source that parses serialized SentencePiece normalization tables. Build scripts and proc macros execute with the builder's privileges, so the locked sources and toolchain are part of the build trust boundary. |
| Embedded assets | Checked kernel bundles and Vulkan tables are generated from repository source. GGUF header fixtures, quantization test vectors and compressed test inputs are development data. The tracked inference tree contains no ELF, PE, Mach‑O, WASM, static library or SPIR‑V object by the corresponding file signatures. The executable loads checkpoints supplied by the caller. Registry archives include two Windows DLLs in `libloading/tests` and two SPIR-V shaders in `spirv-tools/tests`. These are dependency test inputs outside the Linux CLI targets. |
| GGUF and SSD | Local headers provide tensor geometry, offsets and quantization types. File I/O and mapping in `engine/artifacts` and `seismic/io` take these through Rust parsers and OS calls. Local model contents, CPU SIMD layout assumptions, Linux direct I/O, mappings and concurrent expert transfers remain important memory-safety surfaces. |
| Templates and model output | A narrow Rust/C++ ABI passes strings and owned results to the extracted renderer and parser in `engine/templates/native`. Templates and generated tokens are data interpreted by that code. Interactive text rendering filters terminal control characters. |
| Executable memory | Native CPU kernels and the Cranelift path use raw pointers, SIMD and executable pages. `seismic/backends/cpu/src/toolchain.rs` lays out objects and applies relocations before making pages executable. Seismic's program store can reuse executable artifacts. Treat its cache directory as executable content under the same user's control. |
| Device and worker boundary | Vulkan uses `ash`, the system loader and driver FFI. Tuning and preparation use a worker mode of the same executable over local stdio. The worker protocol validates frames and manifests. Model placement, speculation, kernels and tuning algorithms remain in the engine. |

This review covered the reachable Cargo graph, native entry points, asset signatures and network call sites. Rust `unsafe`, third-party C/C++ and Vulkan drivers remain outside a proof of memory safety. Source redistribution retains the root Apache 2.0 license and vendored attribution. Binary redistribution also requires retaining the notices from the resolved crate sources and their bundled code.

## Validation

The unmodified Rust CLI built with Rust 1.91.1 using `cargo build --locked --offline --release -p magnitude-engine-cli`. The `mrig` baseline `20261126T223851Z-script-b8f66d` ran before removing the exporter or changing the Cargo graph. The test used CPU, plain decoding, a 512-token context, a 32-token prefill quantum and three greedy 32-token completions with prompt caching disabled. The original median decode rate was 12.74 tokens/s. Request wall time was 2.65–2.75 s. All three requests produced the same assistant reasoning text.

The test fixture was Qwen3.5-0.8B Q4_K_M with SHA-256 `bd258782e35f7f458f8aced1adc053e6e92e89bc735ba3be89d38a06121dc517`. [Fixture and source revision](https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/blob/5aea8824cba95d22990acc6ea66c2c1909530650/Qwen3.5-0.8B-Q4_K_M.gguf)

After removing CLI exporter setup, `mrig` run `20261126T224144Z-script-5b7273` matched the original assistant output, finish reason, token usage and model health report. This is a correctness check of the same CPU load and request.

The final `server` release build succeeded offline. `mrig` run `20261126T231713Z-script-9f77d0` repeated the parity check, verified streaming Chat Completions, listed the model and confirmed that an external image URL returned HTTP 400. The native benchmark generated 32 tokens. A pseudoterminal test exercised chat, `/reset` and `/exit`.

The API and benchmark runs were traced with `strace -f` across the CLI and its preparation worker. The traces showed zero outbound IP connections or sends to explicit IP destinations, zero NVIDIA driver loads, and zero IP sockets in benchmark mode. `readelf` reported an x86‑64 ELF executable linked to the standard GNU C and C++ runtime libraries. The traced run verifies behavior under the selected workload, with timing affected by tracing.

The two CLI unit tests and scoped release Clippy checks for both the default CPU configuration and `server,vulkan` passed in `mrig` run `20261126T232140Z-script-809ce2`. The VM exposes no `/dev/dri` device. Vulkan coverage here is compilation. Runtime coverage is one dense quantized CPU model, including a cold preparation and its cached reload. MoE streaming, SSD offload and speculative decoding retain their engine implementations and were outside this workload.

## Ollama Gemma 4 compatibility

The strict parser at upstream revision `252f74a` rejected the eight Ollama vision keys. The published 26B Q4_K_M header also contains inline vision tensors, marks its Gemma BPE tokenizer as `llama` with pre-tokenizer `gemma4`, and omits the embedded chat template. The decoder excludes only the eight known vision metadata keys and the verified inline vision tensor namespace and projector role. It still checks every text tensor, including expert geometry and scale weights. The bundled chat template is the existing upstream Gemma 4 instruction template. [Ollama model](https://ollama.com/huihui_ai/gemma-4-abliterated:26b) · [Ollama GGUF compatibility code](https://github.com/ollama/ollama/blob/main/llama/compat/llama-ollama-compat.cpp)

## Comparing CPU decode

The hardware report of 18.85 tokens/s for Lite and 26.14 tokens/s for Ollama puts Lite about 28% behind on that workload. The original 12.74 tokens/s measurement above used a different host and a 32-token run. The fork leaves Qwen's numerical graph, CPU kernels, expert placement, and scheduler in place. Its benchmark suppresses EOS, disables prefix reuse, and divides the output tokens after the first by the engine's measured decode duration. Compare the same GGUF SHA, rendered prompt and token counts, context, sampling, speculative mode, warmed tuning state, and permitted physical cores. Magnitude selects its CPU pool from the process affinity and CPU quota. Runner timings and the previous VM result each describe their own workload.

Linux CI measures three 128-token CPU rounds through `mrig` after checking an actual chat response. The test log includes TTFT, measured decode time and request wall time so each timing boundary can be compared separately.
