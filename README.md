# ovutils

Zero-config CLI chat and OpenAI-compatible server for OpenVINO GenAI.

## Requirements

- Python 3.11–3.15
- Linux, macOS, or Windows
- Enough disk space for model weights and converted OpenVINO IR files

## Install and run

Run directly from GitHub before PyPI publication:

```bash
uvx --from git+https://github.com/snappercayt/ovutils ovutils lfm2.5
```

```bash
uvx ovutils lfm2.5
```

This is shorthand for an interactive chat:

```bash
uvx ovutils run lfm2.5
uvx ovutils chat lfm2.5
```

Use another device or an explicit Hugging Face model:

```bash
uvx ovutils run Qwen/Qwen2.5-1.5B-Instruct --device GPU
```

## OpenAI-compatible server

```bash
uvx ovutils serve lfm2.5 --host 127.0.0.1 --port 8000
```

To chat in the terminal and serve the same OpenAI-compatible API at the same
time, use:

```bash
uvx ovutils serve lfm2.5 --host 127.0.0.1 --port 8000 --chat
```

Both interfaces share the same loaded `LLMPipeline` instance. Requests are
serialized with a thread lock so the model weights are not loaded twice.

Endpoints:

- `GET /v1/models`
- `POST /v1/chat/completions`
- `POST /v1/completions`
- `GET /health`

Example:

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"LiquidAI/LFM2.5-1.2B-Instruct","messages":[{"role":"user","content":"Hello"}],"stream":false}'
```

Both OpenAI chat and text completion endpoints support `stream: true`.

## Model behavior

ovutils resolves aliases and Hugging Face IDs, downloads the repository, and uses
it directly when it contains `openvino_model.xml`. If the repository contains
PyTorch or Safetensors weights instead, ovutils requires an external
`optimum-cli` conversion tool if it is available. Standard OpenVINO-ready
Hugging Face repositories do not require conversion or a PyTorch/CUDA stack.

Set `HF_TOKEN` for gated Hugging Face models.

## Shared model and local GGUF support

Terminal chat and the HTTP server share a single `LLMPipeline` instance.
Generation requests are serialized with a process lock so model weights are
loaded once.

OpenVINO GPU compiled kernels are cached in
`~/.cache/ovutils/cl_cache`. Override the cache directory with
`OVUTILS_CACHE_DIR`.

A local GGUF file is supported directly:

```bash
uvx ovutils run ./model.gguf --device GPU
```

Passing `.gguf` sets `GGUF_READER=FRONTEND` automatically for OpenVINO 2026.5+.

## Native chat templates

`ChatEngine` uses `pipe.get_tokenizer().apply_chat_template(...)` when the
selected model provides it. This applies the model-specific architecture
template automatically; a simple role/content fallback is used if the tokenizer
does not expose a chat template.

## Releases

Create and push a version tag to publish an `ovutils` release:

```bash
git tag v0.2.0
git push origin v0.2.0
```

The GitHub Actions release workflow validates, builds wheel and source
distributions, creates a GitHub Release, and publishes to PyPI through trusted
publishing.

Before the first release, configure a PyPI trusted publisher for
`snappercayt/ovutils`, workflow `release.yml`, and environment `pypi`.

## Setup and model aliases

Run the interactive setup:

```bash
uvx ovutils setup
```

Setup stores the Hugging Face token locally with restrictive permissions and
allows you to create friendly model aliases in `~/.config/ovutils/config.json`.
Set `OVUTILS_CONFIG_DIR` to use a different configuration directory.

## Export models to OpenVINO

Install the export extra:

```bash
uvx 'ovutils[export]' export OpenBMB/MiniCPM5-2B \
  --weight-format int4 \
  --push-to-hub \
  --repo-id your-name/MiniCPM5-2B-openvino
```

## Lightweight extras

```bash
uvx "ovutils[tui]" lfm2.5
uvx "ovutils[vision]" gemma4
uvx "ovutils[audio]" whisper
uvx "ovutils[all]" gemma4
```

With the export extra installed, a bare Hugging Face model ID also exports and
syncs it to Hugging Face:

```bash
uvx 'ovutils[export]' OpenBMB/MiniCPM5-2B
```

Additional `optimum-cli export openvino` flags can be forwarded:

```bash
uvx 'ovutils[export]' export OpenBMB/MiniCPM5-2B \
  --export-arg dataset=wikitext2 \
  --export-arg ratio=1.0
```
