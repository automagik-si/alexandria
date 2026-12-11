# SPDX-License-Identifier: Apache-2.0
"""Apply Watch Your Norms (Ebing & Glavaš, EMNLP 2026) to SGLang TopK.

With routed expert count r = top_k - num_shared_topk_slots, training expert
count k_train, and w = out.topk_weights, the following three lines implement
Eq. 4.

    probs = torch.softmax(router_logits.float(), dim=-1)
    mass_r, mass_train = (probs.topk(k, dim=-1).values.sum(-1, keepdim=True) for k in (r, k_train))
    w[:, :r].mul_((mass_r / mass_train.clamp_min(1e-8)).to(w.dtype))

This rescales only the routed slice w[:, :r] in place so both router-written
and appended shared columns w[:, r:] stay untouched. At r == k_train,
token_alpha skips cleanly even when num_shared_topk_slots > 0. Scaling stays
on device during CUDA graph capture and replay. global_alpha applies the Eq. 3
scalar from W1_GLOBAL_ALPHA to the same routed slice.
"""

from __future__ import annotations

import math
import os
from functools import wraps
from typing import Any


def install_w1_topk_hook() -> bool:
    """Install the configured hook once per process and return whether it is active."""
    mode = os.environ.get("W1_NORM_MODE", "")
    if mode not in ("token_alpha", "global_alpha"):
        return False

    import torch
    from sglang.srt.layers.moe.topk import TopK

    if getattr(TopK, "_w1_norm_patched", False):
        return True

    k_train, global_alpha = 8, 1.0
    if mode == "token_alpha":
        k_train = int(os.environ.get("W1_K_TRAIN", "8"))
        if k_train < 1:
            raise ValueError("W1_K_TRAIN must be a positive integer")
    else:
        global_alpha = float(os.environ.get("W1_GLOBAL_ALPHA", "1.0"))
        if not math.isfinite(global_alpha):
            raise ValueError("W1_GLOBAL_ALPHA must be finite")

    def wrap_forward(forward):
        @wraps(forward)
        def wrapped(self: Any, hidden_states: Any, router_logits: Any, *args: Any, **kwargs: Any) -> Any:
            out = forward(self, hidden_states, router_logits, *args, **kwargs)
            shared_slots = max(0, int(getattr(self.topk_config, "num_shared_topk_slots", 0) or 0))
            r = int(self.topk_config.top_k) - shared_slots
            w = getattr(out, "topk_weights", None)
            if r <= 0 or w is None or w.ndim != 2 or w.shape[1] < r:
                return out

            if mode == "global_alpha":
                if global_alpha != 1.0:
                    w[:, :r].mul_(global_alpha)
            elif r != k_train and router_logits is not None and router_logits.shape[-1] >= max(r, k_train):
                probs = torch.softmax(router_logits.float(), dim=-1)
                mass_r, mass_train = (probs.topk(k, dim=-1).values.sum(-1, keepdim=True) for k in (r, k_train))
                w[:, :r].mul_((mass_r / mass_train.clamp_min(1e-8)).to(w.dtype))
            return out

        return wrapped

    TopK.forward_cuda = wrap_forward(TopK.forward_cuda)
    TopK.forward_native = wrap_forward(TopK.forward_native)
    TopK._w1_norm_patched = True
    print(f"[W1-Hook] Installed Watch Your Norms TopK hook (mode={mode}, k_train={k_train}, global_alpha={global_alpha})", flush=True)
    return True
