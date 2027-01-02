# ovutils

[![PyPI](https://img.shields.io/pypi/v/ovutils)](https://pypi.org/project/ovutils/)
[![Python](https://img.shields.io/pypi/pyversions/ovutils)](https://pypi.org/project/ovutils/)
[![License](https://img.shields.io/badge/license-Apache_2.0-blue.svg)](LICENSE)

Run OpenVINO GenAI models from the terminal or an OpenAI-compatible API.
No virtual environment or project setup is required.

## Quick start

Install [`uv`](https://docs.astral.sh/uv/getting-started/installation/) and make sure `uvx` is available.
Python 3.11 through 3.15 is supported.

Start with a local OpenVINO GenAI model directory:

```bash
uvx ovutils run ./Phi-3.5-mini-instruct-openvino-int4
```

Then try an OpenVINO-ready Hugging Face repository:

```bash
uvx ovutils run qwen3
```

`qwen3` is a friendly alias for
`OpenVINO/Qwen3-0.6B-int4-ov`, a compact INT4 model suitable for a first CPU
test. Browse more [OpenVINO LLM repositories](https://huggingface.co/collections/OpenVINO/llm),
or use a full repository ID when you want to select a specific model and
quantization:

```bash
uvx ovutils run OpenVINO/Qwen3-0.6B-int4-ov
```

GGUF is also supported when you already have a local file:

```bash
uvx ovutils run ./model.gguf
```

Model sources can be explicit:

```bash
uvx ovutils run hf:org/model
uvx ovutils run hf:org/model@main
uvx ovutils run ov:OpenVINO/org-model
uvx ovutils run gguf:./model.gguf
uvx ovutils run file:./openvino-model
```

Bare model names default to Hugging Face.

Search Hugging Face text-generation models:

```bash
uvx ovutils search qwen
uvx ovutils search coder --openvino
```

The configured Hugging Face token or `HF_TOKEN`/`HF_HUB_TOKEN` is used
automatically for private repositories and model search.

Linux, macOS, and Windows are supported wherever both `uvx` and OpenVINO provide
compatible wheels. Hardware support depends on the selected OpenVINO device.

## OpenAI-compatible API

Start a server:

```bash
uvx ovutils serve qwen3
```

It listens on `http://127.0.0.1:8000` by default.

The loopback default is intentionally the only unauthenticated exposure mode.
To bind to another interface, provide a Bearer API token:

```bash
uvx ovutils serve org/model --host 0.0.0.0 --api-token "$OVUTILS_API_TOKEN"
```

Non-loopback hosts are rejected unless a Bearer token is configured. Loopback
hosts such as `127.0.0.1`, `localhost`, and `::1` remain the safe default.

You can also set `OVUTILS_API_TOKEN` and use the token in API requests:

```bash
curl http://127.0.0.1:8000/v1/models \
  -H "Authorization: Bearer $OVUTILS_API_TOKEN"
```

For a container or reverse-proxy deployment, keep ovutils bound to loopback
inside the container/network namespace and let the proxy terminate TLS:

```bash
OVUTILS_API_TOKEN="$(openssl rand -hex 32)"
export OVUTILS_API_TOKEN

uvx ovutils serve org/model --host 127.0.0.1 --port 8000
```

Do not expose the listener directly over an untrusted network. Store
`OVUTILS_API_TOKEN` in the process environment or a secret manager, and avoid
passing it as command output or in shell history. In a reverse proxy, forward
`Authorization` unchanged and enable TLS, request size limits, and access logs.

Generation limits can be configured per server:

```bash
uvx ovutils serve org/model \
  --api-token "$OVUTILS_API_TOKEN" \
  --request-timeout 300 \
  --concurrency-limit 1
```

`--request-timeout` returns HTTP 504 when one generation exceeds its deadline.
`--concurrency-limit` returns HTTP 429 when no request slot is available.
The defaults are 300 seconds and one concurrent generation.

The timeout is one deadline for the complete request, including generation
startup and streaming. If timeout occurs after SSE or NDJSON headers are
already sent, ovutils terminates the stream and emits a timeout error event
instead of changing the already-established HTTP status.

Every response includes `X-Request-ID`. The identifier can be included in
support requests and matches structured server lifecycle logs. Logs do not
include API tokens, authorization headers, prompts, or generated responses.

## Stability in 0.6.0

ovutils 0.6.0 keeps one concurrency slot occupied for the complete lifetime of
chat and text streams. Overlapping streams share the same limit, and excess
requests return HTTP 429.

Each request has one monotonic timeout budget that includes generation startup
and streaming. Requests that expire before headers are sent return HTTP 504.
Streaming requests that expire after headers are sent end with a timeout error
event.

Usage responses include `prompt_tokens`, `completion_tokens`, and
`total_tokens`. They also identify whether counts come from a provider,
native tokenizer encoding, or a deterministic estimated fallback.

This is a lightweight, single-model development and proof-of-concept server.
It is designed for quick iteration: try models from Hugging Face or local
OpenVINO files, chat through the terminal or API, and move through ideas quickly.
It intentionally does not aim to reproduce the scaling, batching, hot-reload,
metrics, Kubernetes, or classic-model serving features of production model
servers.

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "OpenVINO/Qwen3-0.6B-int4-ov",
    "messages": [{"role": "user", "content": "Hello"}],
    "stream": false
  }'
```

Available endpoints:

- `GET /health`
- `GET /v1/models`
- `POST /v1/chat/completions`
- `POST /v1/completions`

Both chat and text completion endpoints support `stream: true`.

Ollama-compatible API endpoints are also available:

- `GET /api/tags`
- `POST /api/show`
- `POST /api/chat`
- `POST /api/generate`

For example:

```bash
curl http://127.0.0.1:8000/api/generate \
  -H "Content-Type: application/json" \
  -d '{"model":"OpenVINO/Qwen3-0.6B-int4-ov","prompt":"Hello","stream":false}'
```

## Production model serving

For production deployments, large-model infrastructure, continuous batching,
classic deep-learning models, Kubernetes, or OpenVINO hardware scaling,
use [OpenVINO Model Server (OVMS)](https://docs.openvino.ai/2026/model-server/ovms_what_is_openvino_model_server.html).

OVMS provides a production-grade C++ server with Docker and bare-metal
packages for Linux and Windows. Its first deployment may take more setup and
time than a lightweight `uvx` proof of concept, but it provides features for
enterprise serving and Intel-optimized production workloads.

Run the terminal chat and API together with the same loaded model:

```bash
uvx ovutils serve qwen3 \
  --host 127.0.0.1 --port 8000 --chat
```

## Common options

```bash
# Select CPU or another available OpenVINO device
uvx ovutils run qwen3 --device GPU

# Use a local OpenVINO model directory
uvx ovutils run ./Phi-3.5-mini-instruct-openvino-int4 --device CPU

# Use a local GGUF file
uvx ovutils run ./model.gguf --device GPU

# Custom API address
uvx ovutils serve qwen3 \
  --host 0.0.0.0 --port 8000
```

`ovutils` defaults to CPU. Use `/devices` in the terminal chat to inspect
devices reported by the local OpenVINO runtime, or run:

```bash
uvx ovutils search-devices
```

The command lists only devices discovered as available on the local machine,
including GPU indexes and optimization capabilities. It also prints a usable
`--device` selector for each option. `devices` is a shorthand alias.

For a gated Hugging Face repository:

```bash
export HF_TOKEN="hf_..."
uvx ovutils run org/private-model
```

On Windows PowerShell, set the token with `$env:HF_TOKEN = "hf_..."`.

## Setup and aliases

Configure a Hugging Face token and friendly model aliases:

```bash
uvx ovutils setup
```

Setup can also store a Bearer API token, default host and port, generation
timeout, and concurrency limit. API tokens are saved with restricted
configuration-file permissions. Environment variables take precedence:

- `OVUTILS_API_TOKEN`
- `OVUTILS_CONFIG_DIR`

Configuration is stored with restricted permissions in:

- Linux/macOS: `~/.config/ovutils/config.json`
- Windows: `%APPDATA%\ovutils\config.json`

Set `OVUTILS_CONFIG_DIR` to use another configuration directory.

Report security vulnerabilities privately through the
[security policy](SECURITY.md). Do not use public issues for vulnerability
reports.

## Optional features

Extras are installed only when explicitly requested.

### Terminal UI

Adds Rich Markdown and Prompt Toolkit input with command history:

```bash
uvx "ovutils[tui]" qwen3
```

The base command falls back to standard terminal input and output.

### Export raw Hugging Face models

```bash
uvx "ovutils[export]" export OpenBMB/MiniCPM5-2B \
  --weight-format int4 \
  --push-to-hub \
  --repo-id your-name/MiniCPM5-2B-openvino
```

Forward additional `optimum-cli export openvino` flags with
`--export-arg KEY=VALUE`:

```bash
uvx "ovutils[export]" export OpenBMB/MiniCPM5-2B \
  --weight-format int4 \
  --export-arg dataset=wikitext2 \
  --export-arg ratio=1.0
```

### Vision, audio, or everything

```bash
uvx "ovutils[vision]" OpenVINO/Phi-3.5-vision-instruct-int4-ov
uvx "ovutils[audio]" OpenVINO/whisper-large-v3-int4-ov
uvx "ovutils[all]" OpenVINO/Phi-3.5-vision-instruct-int4-ov
```

## Model behavior

- Hugging Face repository IDs are downloaded automatically.
- Existing OpenVINO IR and GGUF models are used directly.
- Raw PyTorch or Safetensors repositories require `ovutils[export]`.
- Chat requests use the model tokenizer's native `apply_chat_template` when
  available.
- Terminal chat and the HTTP server share one `LLMPipeline` instance.
- Generation requests are serialized to prevent concurrent use of one pipeline.

OpenVINO GPU compiled kernels are cached in `~/.cache/ovutils/cl_cache`.
Set `OVUTILS_CACHE_DIR` to override the cache location.

Passing a local `.gguf` file sets `GGUF_READER=FRONTEND` automatically for
OpenVINO 2026.5 and newer.

## Experimental AMD IREE backend

Check local engine, Vulkan, AMD, and IREE readiness before running an AMD
smoke test:

```bash
uvx ovutils diagnose
```

The diagnostic command is read-only. It reports Python compatibility, AMD/RX
7600 detection, Vulkan, OpenVINO, IREE modules, and IREE compiler tools.

Backend selection defaults to `--backend auto`. Auto mode uses OpenVINO by
default and selects IREE only for a registered experimental model profile and
a verified Vulkan device target. Use `--backend iree` only to deliberately
test an experimental combination.

### Colab CPU-only compatibility record

The following compatibility data was recorded in a CPU-only Google Colab run:

| Model | IREE ONNX import | IREE CPU compile | Result |
|---|---:|---:|---|
| Xenova/distilgpt2 | Passed | Passed | 327,825,716-byte ONNX graph |
| Qwen/Qwen3-0.6B FP16 export | Passed | Passed | 1,310,822,236-byte ONNX graph |

The Qwen3 FP16 IREE import took approximately 535 seconds in the recorded
run. Both CPU-only VMFB files were produced and the Qwen3 FP16 graph imported
and compiled successfully. Memory was stable enough to complete the run in the
13 GB Colab environment with IREE 3.15.0 and Python 3.13.

The FP16 Qwen3 export also completed with an Optimum numerical-tolerance
warning. Its logits and present KV-cache outputs differed from the reference
model beyond the strict `1e-05` comparison, so this is a compatibility result,
not a generated-output quality certification.

This result establishes CPU-only IREE ONNX compatibility. It does **not**
prove Vulkan/RX 7600 execution, Vulkan throughput, RX 7600 VRAM usage, or local
generation output. The dynamic INT8 Qwen3 artifact was invalid for ONNX Runtime
and was not submitted as an IREE success. INT4 export was not validated in this
run.

### Local RX 7600 baseline record

A local RX 7600 run completed the DistilGPT-2 IREE warmup and eight-prompt
harness. VMFB import, Vulkan VMFB load, and repeated invocation all
completed. However, every answer consisted of repeated comma punctuation
instead of useful text. This run is therefore recorded as an infrastructure
baseline only, not as a generation-quality pass.

The local IREE 3.14.0/RADV environment produced 8/8 harness invocations at
1.53–1.74 tokens/second, but a later quality guard rejected the one-prompt
comma-only output. This profile remains blocked for generation-quality
verification.

The harness now rejects answers made from a single repeated character or from
an unusually repetitive character set. The RX 7600 baseline must pass this
quality guard, not just return a non-empty string, before it is promoted to a
verified IREE profile.

For RX 7600 follow-up, run the same two model profiles locally with
`--backend iree --device rx7600` or `--device Vulkan`, then record compilation
time, load behavior, generation output, tokens/second, and peak VRAM.

`ovutils` is preparing a separate IREE backend for AMD GPUs on Linux.
The backend will use Vulkan SPIR-V compilation without ROCm or HIP.

For a tested DistilGPT-2 ONNX repository:

```bash
uvx --python 3.13 --from "ovutils[iree]" ovutils run distilgpt2 \
  --backend iree --device Vulkan
```

An ONNX model must expose a compatible decoder graph. OpenVINO IR, GGUF, and
PyTorch files are not loaded directly by IREE. The IREE backend therefore needs
the ONNX model and tokenizer to be available locally or downloaded during setup,
plus a compiled VMFB artifact or an automated first-run compile step.

The first IREE development milestone is a small decoder-only ONNX model with
explicit KV-cache inputs and outputs. This keeps chat generation separate from
kernel compilation and allows the existing terminal and HTTP server interfaces
to remain shared.

IREE support is experimental and should be installed explicitly:

```bash
uvx --python 3.13 --from "ovutils[iree]" ovutils run Xenova/distilgpt2 \
  --backend iree --device Vulkan
```

AMD RX 7600 (RDNA3/gfx1102) testing has confirmed ONNX import, IREE Vulkan
compilation, and one-step DistilGPT-2-style decoder execution.

The proposed backend name is `iree`, not `ort-iree`. ONNX Runtime and IREE are
separate runtimes: ONNX Runtime remains a possible future execution-provider
integration, while IREE is the Vulkan compiler and runtime target used here.

### Release status

IREE support is available only through the optional extra and should be treated
as experimental. OpenVINO remains the default and is recommended for production
OpenVINO deployments.

## Research and acknowledgements

ovutils builds on open-source runtimes and model communities whose work made
this backend research possible:

- [OpenVINO](https://github.com/openvinotoolkit/openvino) and
  [OpenVINO GenAI](https://github.com/openvinotoolkit/openvino.genai) provide
  the default CPU, GGUF, Intel GPU, and Intel NPU execution path.
- [IREE](https://github.com/iree-org/iree) provides the Vulkan/SPIR-V compiler
  and runtime used by the experimental AMD backend.
- [Khronos Vulkan](https://www.vulkan.org/) provides the vendor-neutral GPU
  compute API.
- [AMD](https://github.com/ROCm) provides Radeon GPU support, while
  [Mesa RADV](https://gitlab.freedesktop.org/mesa/mesa) provides the open-source
  Linux Vulkan driver used during RX 7600 testing.
- [ONNX](https://github.com/onnx/onnx) provides the portable model format used
  for IREE graph import and evaluation.
- [Hugging Face Hub](https://github.com/huggingface/huggingface_hub) provides
  model downloads, revisions, tokenizer assets, and shared caching.
- [Xenova/distilgpt2](https://huggingface.co/Xenova/distilgpt2) supplied the
  small decoder-only ONNX graph used for the successful RX 7600 Vulkan
  compile/execution test.
- [MLC-LLM](https://github.com/mlc-ai/mlc-llm) and
  [Apache TVM](https://github.com/apache/tvm) were evaluated as an alternative
  Vulkan/TVM LLM path.
- [llama.cpp](https://github.com/ggml-org/llama.cpp) and
  [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) informed
  Vulkan and HIP/ROCm backend comparisons.
- [MNN](https://github.com/alibaba/MNN) and
  [ONNX Runtime](https://github.com/microsoft/onnxruntime) were reviewed as
  lightweight AMD and ONNX execution alternatives.

IREE and MLC research notes are kept in dedicated branches so implementation
work can be separated from experimental conclusions:

- [IREE AMD/RX 7600 research branch](https://github.com/snappercayt/ovutils/tree/research/iree-amd-vulkan)
- [MLC-LLM AMD/RX 7600 research branch](https://github.com/snappercayt/ovutils/tree/research/mlc-llm-amd)

## Model download cache

Downloaded Hugging Face models use the standard Hugging Face cache:

- Linux/macOS: `~/.cache/huggingface/hub`
- Windows: `%USERPROFILE%\.cache\huggingface\hub`
- Xet transfer staging: `~/.cache/huggingface/xet` (Linux/macOS)

Set `HF_HOME` to move the Hugging Face cache. ovutils conversion output is
stored separately below `HF_HOME/ovutils`, and GPU kernel cache remains at
`~/.cache/ovutils/cl_cache` unless `OVUTILS_CACHE_DIR` is set.

Interrupted downloads are normally kept so they can resume instead of restarting
from zero. Hugging Face stores download progress in blobs with names ending in
`.incomplete`, while Xet may keep staging data under `~/.cache/huggingface/xet`.
ovutils does not automatically delete partial downloads. A failed or interrupted
download can be restarted by running the same model command again.

Inspect and manage the shared Hugging Face cache:

```bash
uvx --from huggingface-hub hf cache ls
uvx --from huggingface-hub hf cache rm --help
```

## Run from GitHub

Before installing or testing a version that has not reached PyPI:

```bash
uvx --from git+https://github.com/snappercayt/ovutils \
  ovutils qwen3
```

## Development

```bash
git clone https://github.com/snappercayt/ovutils.git
cd ovutils
uv sync --group dev
uv run pytest
uv run ruff check src tests
uv run ty check
uv build
```

Releases are built and published from `v*` tags through GitHub Actions.
