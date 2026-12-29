<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/ixapta-logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/ixapta-logo-light.svg">
    <img alt="Ixapta" src="assets/ixapta-logo-light.svg" width="96">
  </picture>
</p>

# fused-lora-bwd

Part of the [Ixapta](https://github.com/Ixapta/fused-lora-bwd) video acceleration suite.

CUDA kernels that train LoRA adapters on frozen NF4 video and image diffusion transformers. The
forward and backward passes both read one packed NF4 copy of the base weights, and the backward pass
keeps X as int8 instead of recomputing it.

Status: 0.1.0, before a stable release. Read the [caveats](#caveats) first.

## Benchmarks

One NVIDIA L4 (sm_89, 72 W), CUDA 12.6, PyTorch 2.6, bitsandbytes 0.51.0, peft 0.22.0. The last four
columns compare `ixapta_v4` and `ixapta_v4_ckpt` with the arm of the row: how many times faster they are,
and their peak VRAM relative to it. Below +0.0% they need less memory. `ckpt` means gradient
checkpointing.

### Wan 2.2 14B, 4 blocks

| Arm | ms/step | Peak MB | v4 speed | v4 VRAM | v4 ckpt speed | v4 ckpt VRAM |
|---|---|---|---|---|---|---|
| `ixapta_v4` | 431.76 | 2258.1 | 1.00x | +0.0% | 0.72x | -31.9% |
| `ixapta_v4_ckpt` | 597.86 | 1537.5 | 1.38x | +46.9% | 1.00x | +0.0% |
| `bnb_nf4` | 560.83 | 3719.8 | 1.30x | -39.3% | 0.94x | -58.7% |
| `bnb_nf4_ckpt` | 781.02 | 1844.6 | 1.81x | +22.4% | 1.31x | -16.6% |
| `bf16_compile` | 454.88 | 4532.0 | 1.05x | -50.2% | 0.76x | -66.1% |

### Flux.1-Dev 12B, 16 blocks

| Arm | ms/step | Peak MB | v4 speed | v4 VRAM | v4 ckpt speed | v4 ckpt VRAM |
|---|---|---|---|---|---|---|
| `ixapta_v4` | 909.67 | 4631.6 | 1.00x | +0.0% | 0.72x | -52.0% |
| `ixapta_v4_ckpt` | 1255.61 | 2225.2 | 1.38x | +108.1% | 1.00x | +0.0% |
| `bnb_nf4` | 1211.68 | 9021.6 | 1.33x | -48.7% | 0.97x | -75.3% |
| `bnb_nf4_ckpt` | 1669.63 | 2201.0 | 1.84x | +110.4% | 1.33x | +1.1% |
| `bf16_compile` | 961.32 | 10122.3 | 1.06x | -54.2% | 0.77x | -78.0% |

The 1.81x and 1.84x compare a run without checkpointing to one with it, and cost more VRAM. With
checkpointing on both sides the speedups are 1.31x and 1.33x, and on Flux v4 then needs +1.1% VRAM.

### Single layers

Single-layer benchmarks covered Wan projections `qkv_4k` at ranks 16, 32 and 64, and `ffn_up_4k`,
`ffn_dn_4k`, `qkv_16k` and `ffn_up_16k` at rank 32. Their raw numbers are not in this repository, so
none are published here. The benchmark below measures the same shapes.

### Correctness

Gradient cosine similarity was at least 0.99994 for linear and QKV layers and 0.99981 for the FFN.
Over 10 AdamW steps the relative loss difference stayed within 0.001914. The 4 compute-sanitizer
tools reported 0 errors, and the 15 kernels compile with 0 bytes of stack and 0 spills.

### Reproduce

```sh
python benchmarks/repro_vs_bnb_peft.py --mode dry-run-plan   # the plan only, no measurements
python benchmarks/repro_vs_bnb_peft.py --mode local-gpu      # needs CUDA and the extension
python benchmarks/repro_vs_bnb_peft.py --mode modal-l4       # needs a Modal account; costs money
python benchmarks/verify_package_regression.py               # offline release audit
```

The [benchmark](benchmarks/repro_vs_bnb_peft.py) reports variance and IQR. Its stack layout, tokens
and rank are its own, so do not expect the exact times above. The
[audit](benchmarks/verify_package_regression.py) recomputes every ratio from the raw
[ledger](src/fused_lora_bwd/release_gate.py).

## Install

Python 3.12 or newer. From a checkout:

```sh
pip install .  # kernel sources and the NumPy reference
CUDA_HOME=/usr/local/cuda pip install --no-build-isolation \
  --config-settings=--build-option=--torch-ext .  # and the PyTorch CUDA extension
```

The second command needs nvcc, PyTorch and setuptools 77. Without the `--config-settings` option,
`pip install --no-build-isolation .` still installs the kernel sources only.

## Quickstart

Move the model to its device before patching. `CUDA_V4_EXTENSION` raises an error if the extension
is not built; `NUMPY_REFERENCE` is a slow CPU reference.

```python
import torch
from fused_lora_bwd.dit_lora_adapters import (
    AdapterFormat, V4BackendMode, export_lora_safetensors, patch_dit_lora_training)

def train(transformer, batches, compute_loss):
    handle = patch_dit_lora_training(
        transformer, rank=16, alpha=16.0, target_suffixes=["to_q", "to_k", "to_v"],
        backend_mode=V4BackendMode.CUDA_V4_EXTENSION)
    print(handle.report.skipped)  # (path, reason) of the layers left alone
    optimizer = torch.optim.AdamW(handle.parameters(), lr=1e-4)
    for batch in batches:
        compute_loss(transformer, batch).backward()
        optimizer.step()
        optimizer.zero_grad()
    export_lora_safetensors(handle, "lora.safetensors", AdapterFormat.PEFT_DIFFUSERS)
```

`transformer` can be a diffusers model, also with peft layers whose adapters are still untrained.
Other trainers need the same patch call where they would add their own LoRA layers, and one of these
export formats:

```python
from fused_lora_bwd.dit_lora_adapters import AdapterFormat, export_lora_safetensors

def export_all(handle):
    export_lora_safetensors(handle, "ai_toolkit.safetensors", AdapterFormat.AI_TOOLKIT)
    export_lora_safetensors(handle, "musubi_tuner.safetensors", AdapterFormat.MUSUBI_TUNER)
    export_lora_safetensors(handle, "kohya_ss.safetensors", AdapterFormat.KOHYA_SS)
```

For Wan blocks, the fused kernels also cover RMSNorm and GELU:

```python
from fused_lora_bwd.dit_lora_adapters import (
    PatchScope, patch_dit_lora_training, resolve_dit_block_spec)
from fused_lora_bwd.dit_lora_fixtures import DitFamily

def patch_wan(transformer):
    return patch_dit_lora_training(
        transformer, rank=32, alpha=32.0, scope=PatchScope.FUSED_DIT_BLOCKS,
        block_spec=resolve_dit_block_spec(DitFamily.WAN_2_2_14B),
        backend_mode="cuda_v4_extension")
```

### ComfyUI

For all-in-one ComfyUI installation across the Ixapta video suite, use
[ComfyUI-Ixapta](https://github.com/Ixapta/ComfyUI-Ixapta).

To install standalone, install the package into ComfyUI's environment, then link or copy [comfyui_nodes](comfyui_nodes):

```sh
ln -s "$PWD/comfyui_nodes" ComfyUI/custom_nodes/comfyui_ixapta_lora_bwd
```

The nodes patch the model, run one training step and export the adapter.

## Architecture

- NF4 codes are packed into swizzled 64x64 bricks that serve both W and its transpose.
- `prmt.b32` decodes four weights at a time to int8.
- Integer products accumulate on the float-magic bias `0x4B400000`, and per-block sums of X (`rsum`)
  correct the zero point.
- The backward pass requantizes dY with `fma.rn.f16x2` around `0x6600`, two values at a time.
- The dX kernel double-buffers its tiles and needs one barrier per 64-wide block.
- `IxiRMSNormQKV` and `IxiRMSNormFFN` fuse the norm with the projections that follow it.

The sources are in [native/cuda](native/cuda/ixapta_lora_v4.cu).

## Caveats

- The 1.06x and 1.05x margins over `bf16_compile` are small and the ledger has no variance for them.
  Treat them as a tie until a rerun reports variance and IQR.
- All numbers come from partial stacks on one L4, not from full models or other GPUs.
- Layers whose `d_in` or `d_out` is not a multiple of 64 are skipped and keep their original module,
  without LoRA. Pass `unaligned_policy="reject"` to get an error instead.
- The kernels need sm_80 or newer instructions. The extension is built for sm_86, sm_89, sm_90 and
  sm_120. Only sm_89 was benchmarked.

Before v1.0.0:

- [ ] Stress real checkpoints with activation outliers of 30 to 50 sigma.
- [ ] Rerun the benchmark from a clean wheel, and pass the audit a `--receipt` with the variance and
  IQR of the 1.06x margin, a clean sanitizer run and matching source and PTX digests.
- [ ] Record the raw single-layer numbers.

## License

[MIT](LICENSE)
