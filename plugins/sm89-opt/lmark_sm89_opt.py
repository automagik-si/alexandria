"""Non-destructive vLLM SM89 kernel optimization plugin overlay (`vllm.general_plugins`).

Loaded via PYTHONPATH with zero edits to vLLM site-packages. Each lever is opt-in via
environment variables so it can be benchmarked independently:

- `LMARK_SM89_LL_GEMM=1`: enables `use_qkv_bmm` and `use_sm12x_bf16_ll_gemm`
  from `vllm.models.inkling2.nvidia.ops.ll_gemm_sm120` on SM89 (Ada, CC 8.9)
  in addition to SM120.
- `LMARK_SM89_NO_TMA=1`: raises `vllm.models.inkling2.nvidia.ops.linear.TMA_MIN_TOKENS`
  to `1 << 30` on GPUs below SM90 so `BATCH >= 2048` uses `_k_group_kernel`
  instead of crashing on Hopper TMA (`TensorDescriptor`).
"""
from __future__ import annotations

import hashlib
import importlib
import os
from pathlib import Path
import sys

SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

_CALLER_MODULES = (
    "vllm.models.inkling2.nvidia.ops.linear",
    "vllm.models.inkling2.nvidia.loop",
    "vllm.models.inkling2.nvidia.model",
    "vllm.models.inkling2.nvidia.sconv",
    "vllm.models.inkling2.nvidia.attention",
)


def _sm89_or_sm120(platform) -> bool:
    return bool(
        platform.is_device_capability_family(120)
        or platform.is_device_capability_family(89)
        or (platform.has_device_capability(89) and not platform.has_device_capability(90))
    )


def apply_ll_gemm_sm89(ll_mod, platform) -> None:
    """Patch `use_qkv_bmm` and `use_sm12x_bf16_ll_gemm` on `ll_mod` to allow SM89."""
    import torch

    max_m = ll_mod.MAX_M

    def use_qkv_bmm_sm89(x_q, x_k, x_v, w) -> bool:
        return (
            x_q.is_cuda
            and x_q.ndim == 2
            and 0 < x_q.shape[0] <= max_m
            and x_q.shape == x_k.shape == x_v.shape
            and x_q.dtype == x_k.dtype == x_v.dtype == w.dtype == torch.bfloat16
            and x_q.stride(1) == x_k.stride(1) == x_v.stride(1) == w.stride(1) == 1
            and _sm89_or_sm120(platform)
        )

    def use_sm12x_bf16_ll_gemm_sm89(x, weight, bias=None) -> bool:
        if weight.ndim == 2:
            shapes_ok = x.ndim >= 2
            m = x.numel() // max(x.shape[-1], 1)
        else:
            shapes_ok = weight.ndim == 3 and x.ndim == 3 and x.shape[0] == weight.shape[0]
            m = x.shape[-2] if x.ndim >= 2 else 0
        return (
            shapes_ok
            and x.is_cuda
            and weight.device == x.device
            and x.dtype == weight.dtype == torch.bfloat16
            and x.shape[-1] == weight.shape[-1]
            and x.stride(-1) == weight.stride(-1) == 1
            and 0 < m <= max_m
            and (
                bias is None
                or (
                    bias.dtype == torch.bfloat16
                    and bias.device == x.device
                    and bias.stride(0) == 1
                )
            )
            and _sm89_or_sm120(platform)
        )

    ll_mod.use_qkv_bmm = use_qkv_bmm_sm89
    ll_mod.use_sm12x_bf16_ll_gemm = use_sm12x_bf16_ll_gemm_sm89
    for mod_name in _CALLER_MODULES:
        mod = sys.modules.get(mod_name)
        if mod is None:
            continue
        if hasattr(mod, "use_qkv_bmm"):
            mod.use_qkv_bmm = use_qkv_bmm_sm89
        if hasattr(mod, "use_sm12x_bf16_ll_gemm"):
            mod.use_sm12x_bf16_ll_gemm = use_sm12x_bf16_ll_gemm_sm89


def apply_no_tma_below_sm90(linear_mod, platform) -> bool:
    """Disable Hopper TMA dispatch in `linear.k_group_partials` below SM90."""
    if not platform.has_device_capability(90):
        linear_mod.TMA_MIN_TOKENS = 1 << 30
        return True
    return False


def install() -> None:
    """`vllm.general_plugins` entry point invoked in API server, EngineCore, and workers."""
    want_ll = os.environ.get("LMARK_SM89_LL_GEMM", "0") == "1"
    want_no_tma = os.environ.get("LMARK_SM89_NO_TMA", "0") == "1"
    if not (want_ll or want_no_tma):
        return
    from vllm.logger import init_logger
    from vllm.platforms import current_platform

    logger = init_logger("vllm.lmark_sm89_opt")
    applied: list[str] = []
    if want_ll:
        ll_mod = importlib.import_module("vllm.models.inkling2.nvidia.ops.ll_gemm_sm120")
        apply_ll_gemm_sm89(ll_mod, current_platform)
        applied.append("ll_gemm_sm89")
    if want_no_tma:
        linear_mod = importlib.import_module("vllm.models.inkling2.nvidia.ops.linear")
        if apply_no_tma_below_sm90(linear_mod, current_platform):
            applied.append("no_tma_below_sm90")
    logger.info(
        "lmark sm89-opt %s installed in pid %d: levers=%s",
        SHA256,
        os.getpid(),
        ",".join(applied) or "none",
    )
