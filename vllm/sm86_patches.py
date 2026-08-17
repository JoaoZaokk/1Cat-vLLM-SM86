# SPDX-License-Identifier: Apache-2.0
"""SM 8.6 (consumer Ampere) runtime gates for this fork.

1Cat-vLLM targets SM70/V100. This module is its SM 8.6 counterpart: GA102 and
siblings — RTX 3090, 3080 Ti, A5000, A6000. Every gate here self-skips on other
compute capabilities, so this file is inert on the fork's primary target and on
Hopper/Blackwell.

Gate naming follows the Genesis/SNDR patch registry
(github.com/Sandermage/sndr_core_engine) so a change can be traced back to the
measurement that motivated it.

Why the decisions are cached: a gate is read in more than one place that must
agree with itself — `get_kv_cache_shape` decides a layout and the forward pass
has to split that same tensor on the matching dim. Freezing the answer at first
call makes a mid-process env change unable to desynchronize them.
"""

from __future__ import annotations

import functools

from vllm import envs
from vllm.logger import init_logger
from vllm.platforms import current_platform

logger = init_logger(__name__)


@functools.cache
def sm86_enabled() -> bool:
    """Master switch for every gate in this module.

    ``VLLM_SM86_ENABLE=0`` makes the fork behave exactly like stock 1Cat, which
    is what makes an A/B trustworthy once more than one gate exists: otherwise
    "off" means "off for the flag I remembered to unset".
    """
    return envs.VLLM_SM86_ENABLE


@functools.cache
def is_sm86() -> bool:
    """True on compute capability 8.6 exactly.

    Deliberately not `is_device_capability_family(80)`: SM 8.0 is GA100, which
    has 164 KB of shared memory per SM and a much larger L2. The gates in this
    module are tuned for the GA102 budget (100 KB smem/SM, 6 MB L2) and are not
    claimed to hold on A100.
    """
    return current_platform.is_device_capability(86)


@functools.cache
def pn286_fa_layout_revert() -> bool:
    """PN286 — revert the FlashAttention KV cache layout on SM 8.6.

    vllm#42095 (merged 2026-05-27, commit 7e33081ce) flipped the FA KV cache
    shape from ``(2, num_blocks, ...)`` to ``(num_blocks, 2, ...)``, physically
    interleaving K and V within each block. On Hopper SM 9.0+ the TMA path makes
    that neutral-to-faster.

    On SM 8.6 there is no TMA and only ~6 MB of L2. The interleaved view doubles
    the outer stride of the `unbind` result, so paged decode walks K with a
    stride that straddles V, amplifying L2 prefetch misses. Under MTP the cost
    compounds: every accepted token drives another full KV read.

    Reported upstream measurement (SNDR/Genesis, 2 runs): +6.6% TPS on a 35B FP8
    dense MoE; neutral on a 27B hybrid whose MTP layer sits in a TurboQuant
    overlay group. Expect the effect here to be scaled by the share of layers
    that actually use FlashAttention — on a hybrid Qwen3.5 that is 16 of 64.

    Off with ``VLLM_SM86_PN286=0``.
    """
    if not sm86_enabled():
        return False
    if not envs.VLLM_SM86_PN286:
        return False
    if not is_sm86():
        return False
    logger.info(
        "SM86/PN286 active: FlashAttention KV cache layout reverted to "
        "(2, num_blocks, block_size, num_kv_heads, head_size). "
        "Disable with VLLM_SM86_PN286=0."
    )
    return True
