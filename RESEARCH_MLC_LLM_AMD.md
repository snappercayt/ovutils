# MLC-LLM AMD GPU Research

## Status

Deferred for RX 7600 Linux support. MLC-LLM did not complete model compilation or
generation in the local test environment.

Revisit this backend when MLC-LLM/TVM releases a fix for Vulkan JIT compilation
on this hardware or a precompiled RX 7600 model library is available.

## Hardware

- GPU: AMD Radeon RX 7600
- PCI device: Navi 33 / `0x7480`
- Vulkan implementation: Mesa RADV 25.2.8
- Vulkan API: 1.4.318
- CPU: Intel/AMD mixed local environment
- `vulkaninfo` confirmed `AMD Radeon RX 7600 (RADV NAVI33)`
- `rocminfo` was unavailable
- `CUDA`, `Metal`, `ROCm`, and `OpenCL` TVM devices were not available

## Test model

Prebuilt Hugging Face repository:

```text
mlc-ai/Qwen2.5-Coder-0.5B-Instruct-q4f16_1-MLC
```

The model configuration identified it as:

- Architecture: Qwen2
- Parameters: 0.5B
- Quantization: `q4f16_1`
- Context window: 32,768

The 277 MB model download and required files completed successfully.

## Runtime setup

Tested with MLC-LLM and `mlc-ai` nightly CPU/Vulkan wheels:

```text
mlc_llm_nightly_cpu-0.26.dev6
mlc_ai_nightly_cpu-0.26.dev246
```

Runtime environments:

- Python 3.12
- Python 3.13
- Isolated `/tmp` virtual environments
- No CUDA, NVIDIA, or ROCm packages installed intentionally

TVM device discovery confirmed:

```text
CPU: available
Vulkan: available
OpenCL: unavailable
CUDA: unavailable
Metal: unavailable
ROCm: unavailable
```

## Result

MLC-LLM detected the RX 7600 Vulkan target and loaded the Qwen2 model
configuration. It began TVM compilation and reached the Dlight low-level
optimization stage.

At that point, the native TVM process segfaulted:

```text
!!!!!!! Segfault encountered !!!!!!!
...
running TVM Dlight low-level optimizations
```

The failure reproduced under both Python 3.12 and Python 3.13. MLC-LLM then
reported that its JIT compilation output was not produced and did not reach chat
generation or benchmarking.

## Why this is deferred

- No working Vulkan inference was demonstrated.
- First-run JIT compilation adds substantial setup and native complexity.
- The current CPU/Vulkan package pulls a much larger Python dependency environment
  than `ovutils` normally requires.
- The alternative would be to use MLC model conversion and TVM compilation,
  which conflicts with the goal of keeping `ovutils` lightweight.
- An existing OpenVINO model cannot be used directly; it would need MLC-specific
  model conversion or an MLC-compatible prebuilt package.

## Re-evaluation criteria

Revisit MLC-LLM only if one or more of the following is true:

1. A released MLC-LLM/TVM wheel completes this Qwen2.5-Coder 0.5B Vulkan JIT
   compile on the RX 7600.
2. MLC publishes an RX 7600/RDNA3/Navi 33 precompiled Vulkan model library.
3. TVM Dlight Vulkan compilation stops crashing for this hardware and model.
4. Package installation can avoid a large CUDA/NVIDIA dependency tree while
   preserving Vulkan support.

For re-testing, run the short chat test under:

```bash
python - <<'PY'
from mlc_llm import MLCEngine

engine = MLCEngine(
    "/tmp/mlc-qwen",
    device="vulkan",
    mode="local",
)

response = engine.chat.completions.create(
    model="/tmp/mlc-qwen",
    messages=[
        {"role": "user", "content": "Reply with exactly: AMD Vulkan works"}
    ],
    max_tokens=16,
    stream=False,
)

print(response.choices[0].message.content)
engine.terminate()
PY
```
