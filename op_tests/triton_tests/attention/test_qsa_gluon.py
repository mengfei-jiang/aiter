# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The gfx950 Gluon kernel of `qsa_sparse_paged_gqa` against its Triton kernel,
and the selection between the two."""

import pytest
import torch

from aiter.ops.triton.attention import qsa
from aiter.ops.triton.utils._triton import arch_info

pytestmark = pytest.mark.skipif(
    arch_info.get_arch() != "gfx950", reason="the Gluon QSA kernels are gfx950 only"
)


def _attn_case(tokens, requests, context, width, invalid, heads, seed, page=16):
    num_heads, num_kv_heads = heads
    g = torch.Generator(device="cuda").manual_seed(seed)
    pages_per_request = (context + page - 1) // page
    pages = requests * pages_per_request + 5
    shape = (pages, page, num_kv_heads, 256)
    k = (
        torch.randn(shape, dtype=torch.float32, device="cuda", generator=g) * 0.5
    ).bfloat16()
    v = (
        torch.randn(shape, dtype=torch.float32, device="cuda", generator=g) * 0.5
    ).bfloat16()
    q = torch.randn(
        (tokens, num_heads, 256), dtype=torch.float32, device="cuda", generator=g
    ).bfloat16()
    order = torch.randperm(pages, device="cuda", generator=g)
    table = order[: requests * pages_per_request].view(requests, pages_per_request)
    table = table.to(torch.int32)
    t2r = (torch.arange(tokens, device="cuda") * requests // tokens).to(torch.int32)
    # Each row selects distinct tokens of its context; some become padding.
    keys = torch.rand((tokens, context), device="cuda", generator=g)
    n = min(width, context)
    idx = torch.full((tokens, width), -1, dtype=torch.int32, device="cuda")
    idx[:, :n] = keys.argsort(dim=1)[:, :n].to(torch.int32)
    drop = torch.rand((tokens, width), device="cuda", generator=g) < invalid
    idx[drop] = -1
    return q, k, v, idx, table, t2r


def _fp8_rows(cache):
    scale = cache.float().abs().amax(-1).clamp_min(1e-12) / qsa.FP8_MAX
    rows = (cache.float() / scale[..., None]).clamp(-qsa.FP8_MAX, qsa.FP8_MAX)
    return rows.to(qsa.FP8_DTYPE), scale.contiguous()


def _spy_gluon(monkeypatch):
    """Record each call that runs the Gluon kernel."""
    calls = []
    launch = qsa._gluon_sparse_paged_gqa

    def spy(*args, **kwargs):
        calls.append(args[0].shape)
        return launch(*args, **kwargs)

    monkeypatch.setattr(qsa, "_gluon_sparse_paged_gqa", spy)
    return calls


_ATTN_CASES = [
    # tokens, requests, context, width, invalid fraction, (q heads, kv heads)
    (64, 16, 8192, 2051, 0.02, (12, 1)),  # MTP verify, 16 requests: split
    (288, 72, 16384, 2051, 0.02, (12, 1)),  # MTP verify, 72 requests
    (8, 2, 100, 103, 0.1, (12, 1)),  # short context: head and tail widths
    (4, 1, 30, 31, 0.0, (24, 2)),  # selection narrower than one tile
    (2100, 1, 4096, 2051, 0.0, (12, 1)),  # prefill chunk: no split
    (64, 16, 8192, 2051, 0.02, (6, 1)),  # 6 query heads: masked MFMA rows
    (64, 16, 8192, 2051, 0.02, (3, 1)),  # 3 query heads
    (2100, 1, 4096, 2051, 0.0, (3, 1)),  # 3 query heads, prefill chunk
]


@pytest.mark.parametrize("page", [16, 64])
@pytest.mark.parametrize("fp8", [False, True])
@pytest.mark.parametrize("case", _ATTN_CASES)
def test_gluon_gqa_matches_triton(case, fp8, page):
    *shape, heads = case
    q, k, v, idx, table, t2r = _attn_case(
        *shape, heads, seed=shape[0] + shape[3], page=page
    )
    pad = min(1, q.shape[0] - 1)
    t2r[pad] = -1  # A row without a request gives zeros.
    kwargs = {"softmax_scale": 256**-0.5}
    if fp8:
        k, kwargs["k_scale"] = _fp8_rows(k)
        v, kwargs["v_scale"] = _fp8_rows(v)
    ref = qsa.qsa_sparse_paged_gqa(q, k, v, idx, table, t2r, backend="triton", **kwargs)
    out = qsa.qsa_sparse_paged_gqa(q, k, v, idx, table, t2r, backend="gluon", **kwargs)
    assert not out[pad].any()
    keep = t2r >= 0
    torch.testing.assert_close(out[keep], ref[keep], rtol=1e-2, atol=4e-3)


def test_gluon_gqa_is_deterministic():
    q, k, v, idx, table, t2r = _attn_case(64, 16, 8192, 2051, 0.02, (12, 1), seed=5)
    first = qsa.qsa_sparse_paged_gqa(q, k, v, idx, table, t2r, backend="gluon")
    second = qsa.qsa_sparse_paged_gqa(q, k, v, idx, table, t2r, backend="gluon")
    torch.testing.assert_close(first, second, rtol=0, atol=0)


def test_gluon_gqa_takes_no_tokens():
    q, k, v, idx, table, t2r = _attn_case(4, 1, 256, 259, 0.0, (12, 1), seed=2)
    out = qsa.qsa_sparse_paged_gqa(
        q[:0], k, v, idx[:0], table, t2r[:0], backend="gluon"
    )
    assert out.shape == (0, 12, 256)


def test_default_backend_picks_gluon_for_large_batches(monkeypatch):
    calls = _spy_gluon(monkeypatch)
    q, k, v, idx, table, t2r = _attn_case(64, 16, 512, 259, 0.0, (12, 1), seed=3)
    min_programs = qsa._gluon_config()["sparse_paged_gqa"]["min_programs"]
    # One KV head: tokens x KV heads is the token count.
    big, small = min_programs, min_programs - 1
    out = qsa.qsa_sparse_paged_gqa(q[:big], k, v, idx[:big], table, t2r[:big])
    assert len(calls) == 1
    gluon = qsa.qsa_sparse_paged_gqa(
        q[:big], k, v, idx[:big], table, t2r[:big], backend="gluon"
    )
    torch.testing.assert_close(out, gluon, rtol=0, atol=0)
    calls.clear()
    out = qsa.qsa_sparse_paged_gqa(q[:small], k, v, idx[:small], table, t2r[:small])
    assert calls == []
    triton = qsa.qsa_sparse_paged_gqa(
        q[:small], k, v, idx[:small], table, t2r[:small], backend="triton"
    )
    torch.testing.assert_close(out, triton, rtol=0, atol=0)


def test_triton_backend_and_kv_splits_keep_triton(monkeypatch):
    calls = _spy_gluon(monkeypatch)
    q, k, v, idx, table, t2r = _attn_case(64, 16, 512, 259, 0.0, (12, 1), seed=8)
    qsa.qsa_sparse_paged_gqa(q, k, v, idx, table, t2r, backend="triton")
    for splits in (1, 2):
        qsa.qsa_sparse_paged_gqa(q, k, v, idx, table, t2r, kv_splits=splits)
    assert calls == []


def test_gluon_backend_rejects_unsupported_calls(monkeypatch):
    calls = _spy_gluon(monkeypatch)
    q, k, v, idx, table, t2r = _attn_case(8, 2, 256, 259, 0.0, (24, 2), seed=4)
    wide = torch.full((8, 8193), -1, dtype=torch.int32, device="cuda")
    q40 = torch.randn((8, 40, 256), dtype=torch.float32, device="cuda").bfloat16()
    q128, k128, v128 = (x[..., :128].contiguous() for x in (q, k, v))
    q16, k16, v16 = (x.half() for x in (q, k, v))
    unsupported = {
        "kv_splits": ((q, k, v, idx, table, t2r), {"kv_splits": 2}),
        "narrow selection": ((q, k, v, idx[:, :8], table, t2r), {}),
        "wide selection": ((q, k, v, wide, table, t2r), {}),
        "group of 20": ((q40, k, v, idx, table, t2r), {}),
        "head dim 128": ((q128, k128, v128, idx, table, t2r), {}),
        "int64 block table": ((q, k, v, idx, table.long(), t2r), {}),
        "fp16": ((q16, k16, v16, idx, table, t2r), {}),
    }
    for name, (args, kwargs) in unsupported.items():
        with pytest.raises(RuntimeError, match="Gluon backend requires"):
            qsa.qsa_sparse_paged_gqa(*args, backend="gluon", **kwargs)
        # The default backend runs the Triton kernel for the same call.
        qsa.qsa_sparse_paged_gqa(*args, **kwargs)
        assert calls == [], name
    qsa.qsa_sparse_paged_gqa(q, k, v, wide[:, :8192], table, t2r, backend="gluon")
    assert len(calls) == 1


def test_gluon_backend_needs_gfx950(monkeypatch):
    calls = _spy_gluon(monkeypatch)
    monkeypatch.setattr(qsa.arch_info, "get_arch", lambda: "gfx942")
    q, k, v, idx, table, t2r = _attn_case(64, 2, 256, 259, 0.0, (12, 1), seed=6)
    qsa.qsa_sparse_paged_gqa(q, k, v, idx, table, t2r)
    assert calls == []
    with pytest.raises(RuntimeError, match="Gluon backend requires"):
        qsa.qsa_sparse_paged_gqa(q, k, v, idx, table, t2r, backend="gluon")


def test_unknown_backend_raises():
    q, k, v, idx, table, t2r = _attn_case(4, 1, 256, 259, 0.0, (12, 1), seed=9)
    with pytest.raises(ValueError, match="Unknown backend"):
        qsa.qsa_sparse_paged_gqa(q, k, v, idx, table, t2r, backend="Gluon")


# -- paired tiles ------------------------------------------------------------

# Calls without a split, next to the two prefill chunks of _ATTN_CASES:
# several requests, a group of 6 query heads, a short tail width.
_NO_SPLIT_CASES = [
    (2048, 8, 4096, 2051, 0.02, (12, 1)),
    (1100, 4, 8192, 2051, 0.02, (6, 1)),
    (2100, 3, 1000, 257, 0.1, (12, 1)),
]


def _splits(tokens, kv_heads):
    """The split count of the Gluon kernel, as the wrapper computes it."""
    from aiter.jit.utils.chip_info import get_cu_num

    gqa = qsa._gluon_config()["sparse_paged_gqa"]
    return max(1, gqa["workgroups_per_cu"] * get_cu_num() // (tokens * kv_heads))


def _paired_and_single(q, k, v, idx, table, t2r, single_idx=None):
    k, k_scale = _fp8_rows(k)
    v, v_scale = _fp8_rows(v)
    out = {}
    for paired, rows in (
        (True, idx),
        (False, idx if single_idx is None else single_idx),
    ):
        out[paired] = qsa.qsa_sparse_paged_gqa(
            q,
            k,
            v,
            rows,
            table,
            t2r,
            256**-0.5,
            k_scale=k_scale,
            v_scale=v_scale,
            backend="gluon",
            paired_tiles=paired,
        )
    return out[True], out[False]


@pytest.mark.parametrize("page", [16, 64])
@pytest.mark.parametrize("case", _ATTN_CASES + _NO_SPLIT_CASES)
def test_paired_tiles_are_bit_identical(case, page):
    """Split calls keep one tile either way. Calls without a split use paired
    tiles and must give the same bits, also for an odd tile count."""
    *shape, heads = case
    q, k, v, idx, table, t2r = _attn_case(
        *shape, heads, seed=shape[0] + shape[3] + 1, page=page
    )
    t2r[min(1, q.shape[0] - 1)] = -1
    if case in _NO_SPLIT_CASES:
        assert _splits(q.shape[0], heads[1]) == 1
    paired, single = _paired_and_single(q, k, v, idx, table, t2r)
    assert torch.equal(paired, single)


def test_paired_tiles_drop_selections_outside_the_table():
    q, k, v, idx, table, t2r = _attn_case(2100, 1, 4096, 2051, 0.0, (12, 1), seed=9)
    assert _splits(q.shape[0], 1) == 1
    # Positions after the 4096 / 16 pages of the table, and negative ones.
    idx[:, :64] = 4096 + torch.arange(64, device="cuda", dtype=torch.int32) * 16
    idx[:, 64:96] = -5
    paired, single = _paired_and_single(q, k, v, idx, table, t2r)
    assert torch.equal(paired, single)


@pytest.mark.parametrize("page", [16, 64])
def test_paired_tiles_read_only_the_real_table_width(page):
    """A table of 63 columns has a TABLE_WIDTH bucket of 64. Selections on
    page 63 are in the bucket but after the real columns. Paired tiles clamp
    page reads to the real width and drop them. The single-tile reference gets
    -1 for them."""
    q, k, v, idx, table, t2r = _attn_case(
        2100, 3, 63 * page, 257, 0.02, (12, 1), seed=11, page=page
    )
    assert table.shape[1] == 63
    assert _splits(q.shape[0], 1) == 1
    idx[:, :page] = 63 * page + torch.arange(page, device="cuda", dtype=torch.int32)
    single_idx = idx.clone()
    single_idx[:, :page] = -1
    paired, single = _paired_and_single(q, k, v, idx, table, t2r, single_idx)
    assert torch.equal(paired, single)


def test_paired_tiles_change_nothing_for_bf16_and_triton():
    q, k, v, idx, table, t2r = _attn_case(2100, 1, 4096, 2051, 0.0, (12, 1), seed=12)
    for backend in ("gluon", "triton"):
        out = [
            qsa.qsa_sparse_paged_gqa(
                q, k, v, idx, table, t2r, backend=backend, paired_tiles=paired
            )
            for paired in (True, False)
        ]
        assert torch.equal(out[0], out[1]), backend
