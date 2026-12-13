# IREE AMD Vulkan Research

## Status

Promising and worthy of follow-up. IREE successfully detected the RX 7600,
compiled ONNX graphs for RDNA3/gfx1102 Vulkan targets, executed them on the GPU,
and benchmarked a 1024x1024 FP32 matmul.

An available 0.5B ONNX LLM was downloaded and inspected, but it could not reach
Vulkan compilation. The model relies heavily on Microsoft-specific ONNX custom
operators, and its MLIR import also exceeded the temporary filesystem budget.

## Hardware

- GPU: AMD Radeon RX 7600
- PCI device: Navi 33 / `0x7480`
- Vulkan implementation: Mesa RADV 25.2.8
- Vulkan API: 1.4.318
- IREE device:
  `vulkan://GPU-00000000030000000000000000000000`
- IREE feature tier: `vulkan-1.3: supported`
- Hardware memory reported: 8321499136 bytes local heap
- Relevant features:
  - FP16 storage and shader support
  - INT8 storage and shader support
  - integer dot-product support
  - 64-wide subgroups
  - cooperative-matrix support
  - buffer device address support
  - timeline semaphores

## IREE setup

Tested with IREE stable release packages:

```text
iree-base-compiler==3.14.0
iree-base-runtime==3.14.0
onnx==1.23.2
```

Installation was isolated in `/tmp/iree-bench` and did not add project dependencies.

No CUDA or ROCm runtime was used. IREE enumerated the RX 7600 through Vulkan.

## Vulkan device validation

IREE confirmed:

```text
AMD Radeon RX 7600 (RADV NAVI33)
feature_tier[vulkan-1.3]: supported
```

IREE also enumerated llvmpipe as a second Vulkan device.

## Tiny ONNX Add graph

Created a 2x2 FP32 ONNX `Add` graph, imported it to IREE MLIR, and compiled it
for the RDNA3 Vulkan target:

```bash
iree-import-onnx iree_add.onnx --opset-version 17 -o iree_add.mlir

iree-compile iree_add.mlir \
  --iree-hal-target-device=vulkan \
  --iree-vulkan-target=rdna3 \
  -o iree_add.vmfb
```

Execution on the RX 7600 returned:

```text
2x2xf32=[11 22][33 44]
```

This validates ONNX import, IREE lowering, SPIR-V generation, Vulkan dispatch,
and GPU result transfer.

## 1024x1024 ONNX MatMul

Created and compiled a 1024x1024 FP32 ONNX `MatMul` graph.

Both targets below worked:

```bash
# Generic RDNA3 target
iree-compile iree_matmul.mlir \
  --iree-hal-target-device=vulkan \
  --iree-vulkan-target=rdna3 \
  -o iree_matmul.vmfb

# Architecture target
iree-compile iree_matmul.mlir \
  --iree-hal-target-device=vulkan \
  --iree-vulkan-target=gfx1102 \
  -o iree_matmul_gfx1102.vmfb
```

Both variants executed on the RX 7600.

Repeated benchmark result:

```text
mean:   4.30 ms
median: 4.30 ms
stddev: 0.054 ms
rate:   232.737 items/s
```

The benchmark used:

```bash
iree-benchmark-module \
  --module=iree_matmul.vmfb \
  --device=vulkan://GPU-00000000030000000000000000000000 \
  --function=iree_matmul \
  --input='1024x1024xf32=0' \
  --input='1024x1024xf32=1' \
  --benchmark_repetitions=3
```

## Target result

- `rdna3`: accepted and executed.
- `gfx1102`: accepted and executed.
- `rx7600`: rejected by IREE 3.14 with `Unknown Vulkan target 'rx7600'`.

Use `rdna3` or `gfx1102` for RX 7600 builds. Generic `rdna3` is the safer
portable fallback unless architecture-specific tuning is needed.

## LLM next step

The ONNX Community repository for Qwen2.5-Coder 0.5B has an approximately
555 MB `model_q4f16.onnx` variant.

It was not downloaded because the local filesystem currently has only about
897 MB free. IREE also requires space for the MLIR import, compiler intermediates,
`.vmfb`, and runtime.

A follow-up test must:

1. Restore enough disk space for at least 1-2 GB.
2. Download a quantized ONNX decoder variant.
3. Import it with `iree-import-onnx`.
4. Compile for `gfx1102` or `rdna3`.
5. Execute at least one fixed-shape decode/prefill step.
6. Measure correctness, prefill, decode, and memory behavior.
7. Determine whether IREE has a practical KV-cache/chat wrapper or whether
   `ovutils` needs a custom generation loop.

## 0.5B ONNX attempt

The quantized ONNX model was retried after cleanup using:

```text
onnx-community/Qwen2.5-Coder-0.5B-Instruct
onnx/model_q4f16.onnx
```

The ONNX graph was approximately 545 MB and contained:

- 1296 nodes
- 485 initializers
- 24 Qwen2 KV-cache layer pairs
- `com.microsoft` custom operators, including:
  - `MatMulNBits`
  - `RotaryEmbedding`
  - `SkipSimplifiedLayerNormalization`
  - `MultiHeadAttention`
- One `SimplifiedLayerNormalization` node whose domain was incorrectly the
  default ONNX domain

The initial IREE import stopped during ONNX validation because
`SimplifiedLayerNormalization` was not registered for opset 14.

The single misplaced node was patched to `com.microsoft` in a temporary
copy. The patched model passed ONNX validation and IREE began importing it.
Import then exhausted the remaining filesystem space while producing the large
MLIR representation.

Even before the disk failure, the graph presented a significant IREE
compatibility concern: most of the Qwen decoder had Microsoft-specific operators
that require IREE lowering support or conversion to standard ONNX operators.
A supported decomposition or conversion pass would be required before Vulkan
compilation.

The test artifacts were removed. Disk space recovered from 1.4 GB to 3.0 GB.

## Integration assessment

IREE has a useful package/runtime footprint for classic ONNX graphs and no
ROCm/HIP requirement. It is therefore a credible Vulkan backend candidate for
`ovutils`.

It is not yet demonstrated for full LLM chat. The remaining risks are:

- Transformer operator coverage.
- Dynamic and fixed-shape attention support.
- KV-cache implementation.
- Quantized matmul performance on RDNA3.
- Compilation cost and generated artifact size.
- Python API and chat integration complexity.

No `ovutils` source or dependencies were changed.
