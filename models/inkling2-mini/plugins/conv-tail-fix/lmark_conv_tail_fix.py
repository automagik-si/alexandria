"""Prefix-cache boundary fix for `INKLING_CONV_TAIL=1` (`vllm.general_plugins`).

Tail-only conv-state allocation (`_ConvTailManager`) backs only the trailing
blocks of each request. A prefix-cache hit on a 64-token boundary needs the
conv block ending on that boundary because the next step reads the 3 prior
positions. Without this plugin, only prompts ending 0-2 tokens past a 64-token
boundary hit the prefix cache.

`ConvTailBoundaryManager` keeps the tail-only allocation and additionally backs
every conv block ending on a 64-token hit boundary, restoring full prefix-cache
reuse across all prompt lengths at a cost of ~17 blocks per conv group.

Loaded non-destructively via PYTHONPATH (`vllm.general_plugins`); zero edits to
vLLM site-packages are required beyond the base SM89 patch.
"""
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path

from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.v1.core.single_type_kv_cache_manager import DFlashSlidingWindowManager, SlidingWindowManager
from vllm.v1.kv_cache_interface import KVCacheLayerConfig

logger = init_logger("vllm.lmark_conv_tail_fix")

PATCH6_MODULE = "vllm.models.inkling.nvidia.sconv_swa_attn"
PATCH6_MANAGER = "_ConvTailManager"
BOUNDARY_TOKENS = 64
SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


class ConvTailBoundaryManager(DFlashSlidingWindowManager):
    """Tail-only conv-state manager whose prefix cache hits like the plain sliding window."""

    @dataclass(frozen=True, slots=True)
    class Params(DFlashSlidingWindowManager.Params):
        boundary_tokens: int = BOUNDARY_TOKENS

    find_longest_cache_hit = classmethod(SlidingWindowManager.find_longest_cache_hit.__func__)
    reachable_block_mask = classmethod(SlidingWindowManager.reachable_block_mask.__func__)

    @classmethod
    def boundary_blocks(cls, config, block_size, max_in_flight_tokens, max_model_len):
        params = config.params
        window = SlidingWindowManager.max_admission_blocks(
            config, block_size, max_in_flight_tokens + params.num_lookahead_tokens, max_model_len)
        return cdiv(window, params.boundary_tokens // block_size), window

    @classmethod
    def max_admission_blocks(cls, config, block_size, max_in_flight_tokens, max_model_len):
        params = config.params
        assert isinstance(params, ConvTailBoundaryManager.Params)
        if params.boundary_tokens % block_size:
            raise ValueError(f"conv-tail fix: block size {block_size} does not divide boundary {params.boundary_tokens}")
        tails = super().max_admission_blocks(config, block_size, max_in_flight_tokens, max_model_len)
        boundary, window = cls.boundary_blocks(config, block_size, max_in_flight_tokens, max_model_len)
        return min(window, tails + boundary)

    def __init__(self, kv_cache_group, **kwargs):
        super().__init__(kv_cache_group, **kwargs)
        boundary = self.manager_config.params.boundary_tokens
        if boundary % self.block_size or self.scheduler_block_size % boundary:
            raise ValueError(f"conv-tail fix: hit boundary {boundary} does not fit block size {self.block_size}")
        self.boundary_tokens = boundary
        self.blocks_per_boundary = boundary // self.block_size
        logger.info_once(
            "conv-tail fix %s: conv-state KV groups managed by ConvTailBoundaryManager, at most %s blocks/req (boundary %d)",
            SHA256[:16],
            self.max_admission_blocks_per_request,
            boundary,
            scope="process",
        )

    def num_boundary_blocks(self, first, last):
        return max(last // self.blocks_per_boundary - first // self.blocks_per_boundary, 0)

    def get_num_blocks_to_allocate(self, request_id, num_tokens, new_computed_blocks, total_computed_tokens,
                                   num_local_computed_tokens, num_tokens_main_model, apply_admission_cap=False,
                                   prefill_end=0):
        count = super().get_num_blocks_to_allocate(
            request_id, num_tokens, new_computed_blocks, total_computed_tokens, num_local_computed_tokens,
            num_tokens_main_model, apply_admission_cap=apply_admission_cap, prefill_end=prefill_end)
        if apply_admission_cap:
            return count
        first = len(self.req_to_blocks.get(request_id, ()))
        if request_id not in self.num_cached_block and (new_computed_blocks or total_computed_tokens > 0):
            skipped = self.get_num_skipped_tokens(total_computed_tokens) // self.block_size
            first = max(skipped, len(new_computed_blocks), total_computed_tokens // self.block_size)
        return count + self.num_boundary_blocks(first, self._num_unbacked_leading_blocks(num_tokens_main_model))

    def allocate_new_blocks(self, request_id, num_tokens, num_tokens_main_model):
        if self.cache_hit_alignment_tokens % self.boundary_tokens:
            raise ValueError(f"conv-tail fix: hits align to {self.cache_hit_alignment_tokens}, not {self.boundary_tokens}")
        req_blocks = self.req_to_blocks[request_id]
        first = len(req_blocks)
        last = self._num_unbacked_leading_blocks(num_tokens_main_model)
        kept = self.block_pool.get_new_blocks(self.num_boundary_blocks(first, last))
        if self._record_new_block_ids:
            self.new_block_ids.extend(block.block_id for block in kept)
        backed = iter(kept)
        run = [next(backed) if (index + 1) % self.blocks_per_boundary == 0 else self._null_block
               for index in range(first, last)]
        req_blocks.extend(run)
        return run + super().allocate_new_blocks(request_id, num_tokens, num_tokens_main_model)


def _layer_config(cls, spec, **params):
    if cls.__name__ == PATCH6_MANAGER and cls.__module__ == PATCH6_MODULE:
        if cls.__bases__ != (DFlashSlidingWindowManager,) or not hasattr(cls, "find_longest_cache_hit"):
            raise RuntimeError(f"conv-tail fix: unexpected {PATCH6_MANAGER} class hierarchy: {cls.__bases__}")
        logger.info_once(
            "conv-tail fix %s: conv-state layers use ConvTailBoundaryManager (boundary %d tokens)",
            SHA256[:16],
            BOUNDARY_TOKENS,
            scope="process",
        )
        cls = ConvTailBoundaryManager
    return KVCacheLayerConfig(cls.config(**params), spec)


def install():
    """`vllm.general_plugins` entry point: active when `INKLING_CONV_TAIL=1`."""
    if os.environ.get("INKLING_CONV_TAIL", "0") != "1":
        return
    if "layer_config" not in vars(DFlashSlidingWindowManager):
        DFlashSlidingWindowManager.layer_config = classmethod(_layer_config)
    logger.info("conv-tail fix %s installed in pid %d", SHA256[:16], os.getpid())
