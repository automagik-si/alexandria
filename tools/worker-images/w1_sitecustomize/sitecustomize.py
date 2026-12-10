# SPDX-License-Identifier: Apache-2.0
"""Enable the SGLang TopK hook at Python startup when requested."""

import os

if os.environ.get("W1_NORM_MODE") in ("token_alpha", "global_alpha"):
    try:
        from sglang_norm_topk_hook import install_w1_topk_hook

        install_w1_topk_hook()
    except Exception as exc:
        # Python normally logs sitecustomize errors and continues startup.
        raise SystemExit("Could not install the requested SGLang TopK hook") from exc
