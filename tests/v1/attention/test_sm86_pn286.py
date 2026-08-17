# SPDX-License-Identifier: Apache-2.0
"""PN286 — FlashAttention KV cache layout revert on SM 8.6.

These run on CPU: the gate is forced so the layout math is exercised without a
GA102 present.

What makes this worth testing at all: a wrong `get_kv_cache_stride_order` does
not raise. It silently returns a view whose K half overlaps V, and the model
just produces worse text. So the tests write distinct patterns through the
logical view and read them back through the same physical buffer.
"""

import pytest
import torch

import vllm.sm86_patches as sm86
from vllm.v1.attention.backends.flash_attn import FlashAttentionBackend
from vllm.v1.attention.backends.utils import set_kv_cache_layout

NUM_BLOCKS, BLOCK, HEADS, DIM = 8, 16, 2, 4


@pytest.fixture
def sm86_gate(monkeypatch):
    """Force the capability gate; the env flag stays the thing under test."""
    monkeypatch.setattr(sm86, "is_sm86", lambda: True)

    def _set(enabled: bool):
        monkeypatch.setenv("VLLM_SM86_PN286", "1" if enabled else "0")
        sm86.pn286_fa_layout_revert.cache_clear()
        assert sm86.pn286_fa_layout_revert() is enabled

    yield _set
    sm86.pn286_fa_layout_revert.cache_clear()


def _allocate():
    """Mirror vllm/v1/worker/gpu/attn_utils.py: shape -> permute -> allocate."""
    shape = FlashAttentionBackend.get_kv_cache_shape(NUM_BLOCKS, BLOCK, HEADS, DIM)
    order = FlashAttentionBackend.get_kv_cache_stride_order()
    assert len(order) == len(shape)
    physical = tuple(shape[i] for i in order)
    inverse = [order.index(i) for i in range(len(order))]
    raw = torch.zeros(physical)
    return raw, raw.permute(inverse)


@pytest.fixture(autouse=True)
def _restore_layout():
    yield
    set_kv_cache_layout(None)


@pytest.mark.parametrize("layout", ["NHD", "HND"])
@pytest.mark.parametrize("enabled", [False, True])
def test_kv_split_is_lossless(sm86_gate, layout, enabled):
    """K and V must survive the shape/stride/unbind round trip intact."""
    set_kv_cache_layout(layout)
    sm86_gate(enabled)
    raw, kv = _allocate()

    expected = (
        (2, NUM_BLOCKS, BLOCK, HEADS, DIM)
        if enabled
        else (NUM_BLOCKS, 2, BLOCK, HEADS, DIM)
    )
    assert tuple(kv.shape) == expected

    split_dim = 0 if enabled else 1
    key, value = kv.unbind(split_dim)
    assert tuple(key.shape) == (NUM_BLOCKS, BLOCK, HEADS, DIM)

    key.fill_(1.0)
    value.fill_(2.0)
    key_read, value_read = kv.unbind(split_dim)
    assert (key_read == 1.0).all(), "K aliases V"
    assert (value_read == 2.0).all(), "V aliases K"
    assert (kv != 0).all(), "some cells are reachable by neither K nor V"

    half = raw.numel() // 2
    assert int((raw == 1.0).sum()) == half
    assert int((raw == 2.0).sum()) == half


@pytest.mark.parametrize("layout", ["NHD", "HND"])
@pytest.mark.parametrize("enabled", [False, True])
def test_block_dim_follows_layout(sm86_gate, layout, enabled):
    """get_kv_cache_block_dim probes with a sentinel, so it must track."""
    set_kv_cache_layout(layout)
    sm86_gate(enabled)
    block_dim = FlashAttentionBackend.get_kv_cache_block_dim(BLOCK, HEADS, DIM)
    assert block_dim == (1 if enabled else 0)


@pytest.mark.parametrize("layout", ["NHD", "HND"])
@pytest.mark.parametrize("enabled", [False, True])
def test_k_half_is_one_contiguous_run(sm86_gate, layout, enabled):
    """The reason the patch exists.

    With the stock vllm#42095 layout, K and V alternate every block, so a paged
    decode walking K strides across V the whole way. Reverting puts the K half
    in a single run. On SM 8.6 (no TMA, ~6 MB L2) that is the difference the
    patch is chasing.
    """
    set_kv_cache_layout(layout)
    sm86_gate(enabled)
    raw, kv = _allocate()
    key, value = kv.unbind(0 if enabled else 1)
    key.fill_(1.0)
    value.fill_(2.0)

    half = raw.numel() // 2
    k_is_one_run = bool((raw.flatten()[:half] == 1.0).all())
    assert k_is_one_run is enabled


@pytest.mark.parametrize("layout", ["NHD", "HND"])
def test_layers_dimension_refuses_instead_of_guessing(sm86_gate, layout):
    """No silent fallback: the KV-connector variant has no validated order."""
    set_kv_cache_layout(layout)

    sm86_gate(False)
    stock = FlashAttentionBackend.get_kv_cache_stride_order(
        include_num_layers_dimension=True
    )
    assert len(stock) == 6

    sm86_gate(True)
    with pytest.raises(NotImplementedError, match="VLLM_SM86_PN286"):
        FlashAttentionBackend.get_kv_cache_stride_order(
            include_num_layers_dimension=True
        )


def test_gate_is_inert_off_sm86(monkeypatch):
    """The flag must do nothing on hardware that is not SM 8.6."""
    monkeypatch.setattr(sm86, "is_sm86", lambda: False)
    monkeypatch.setenv("VLLM_SM86_PN286", "1")
    sm86.pn286_fa_layout_revert.cache_clear()
    try:
        assert sm86.pn286_fa_layout_revert() is False
        assert FlashAttentionBackend.get_kv_cache_shape(
            NUM_BLOCKS, BLOCK, HEADS, DIM
        ) == (NUM_BLOCKS, 2, BLOCK, HEADS, DIM)
    finally:
        sm86.pn286_fa_layout_revert.cache_clear()
