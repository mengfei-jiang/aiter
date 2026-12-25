# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The gfx950 Gluon QSA indexer (block scores and top-k) against torch, and its
selection in `qsa_select_paged_tokens`."""

import pytest
import torch

import aiter.ops.qsa as qsa_ops
from aiter.ops.triton.attention import qsa_indexer
from aiter.ops.triton.attention.qsa import FP8_DTYPE, FP8_MAX
from aiter.ops.triton.utils._triton import arch_info

pytestmark = pytest.mark.skipif(
    arch_info.get_arch() != "gfx950", reason="the Gluon QSA indexer is gfx950 only"
)

RATIO = 4


def _index_case(rows, requests, heads, page, pages_per_request, seed, pad_rows=0):
    """Index queries, a BF16 compressed cache and the metadata of a batch. Each
    request has a contiguous run of rows near the end of its context."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    pages = requests * pages_per_request + 3
    cache = torch.randn(
        (pages, page, 1, 128), dtype=torch.float32, device="cuda", generator=g
    ).bfloat16()
    q = torch.randn(
        (rows, heads, 128), dtype=torch.float32, device="cuda", generator=g
    ).bfloat16()
    order = torch.randperm(pages, device="cuda", generator=g)
    table = order[: requests * pages_per_request].view(requests, pages_per_request)
    table = table.to(torch.int32).contiguous()
    groups = pages_per_request * page
    lens = torch.randint(
        groups * RATIO // 2, groups * RATIO, (requests,), device="cuda", generator=g
    ).to(torch.int32)
    t2r = (torch.arange(rows, device="cuda") * requests // rows).to(torch.int32)
    back = torch.randint(0, 64, (rows,), device="cuda", generator=g)
    pos = (lens[t2r.long()] - 1 - back).clamp_min(0).to(torch.int32)
    if pad_rows:
        t2r[-pad_rows:] = -1
    return q, cache, table, t2r, pos, lens


def _reference_scores(q, cache, table, t2r, pos, lens):
    """FP32 scores, -inf after the visible groups of each row."""
    requests = table.shape[0]
    page = cache.shape[1]
    slots = table.long()[:, :, None] * page + torch.arange(page, device="cuda")
    keys = cache.view(-1, cache.shape[-1]).float()[slots.view(requests, -1)]
    req = t2r.clamp_min(0).long()
    scores = torch.relu(torch.einsum("rhd,rcd->rhc", q.float(), keys[req])).sum(1)
    scores = scores / q.shape[2] ** 0.5
    visible = torch.minimum((pos + 1) // RATIO, lens[req] // RATIO).clamp_min(0)
    visible = torch.where(t2r >= 0, visible, 0)
    columns = torch.arange(scores.shape[1], device="cuda")
    return torch.where(columns < visible[:, None], scores, float("-inf")), visible


_SCORE_CASES = [
    # rows, requests, index heads, page, pages per request, padding rows
    (64, 2, 4, 64, 160, 1),
    (7, 3, 16, 16, 600, 0),
    (600, 1, 8, 64, 256, 0),  # large-batch tile
    (33, 5, 1, 4, 2048, 2),
]


@pytest.mark.parametrize("case", _SCORE_CASES)
def test_gluon_scores_match_reference(case):
    rows, requests, heads, page, pages_per_request, pad = case
    q, cache, table, t2r, pos, lens = _index_case(
        rows, requests, heads, page, pages_per_request, seed=rows, pad_rows=pad
    )
    ref, visible = _reference_scores(q, cache, table, t2r, pos, lens)
    logits = torch.full(ref.shape, float("nan"), dtype=torch.float32, device="cuda")
    qsa_indexer.qsa_index_scores(q, cache, table, t2r, pos, lens, logits, RATIO)
    mask = torch.arange(ref.shape[1], device="cuda") < visible[:, None]
    torch.testing.assert_close(logits[mask], ref[mask], rtol=1e-5, atol=1e-5)
    # The columns after the visible groups keep their values.
    assert bool(logits[~mask].isnan().all())


def test_gluon_scores_of_pages_outside_the_cache_are_zero():
    q, cache, table, t2r, pos, lens = _index_case(16, 1, 4, 64, 160, seed=3)
    pos.fill_(int(lens[0]) - 1)
    table[0, 3] = -1
    table[0, 10] = cache.shape[0]
    table[0, 50] = 1 << 30
    logits = torch.empty((16, 160 * 64), dtype=torch.float32, device="cuda")
    qsa_indexer.qsa_index_scores(q, cache, table, t2r, pos, lens, logits, RATIO)
    for page in (3, 10, 50):
        assert bool((logits[:, page * 64 : (page + 1) * 64] == 0).all())
    assert bool((logits[:, : 3 * 64] != 0).any())


@pytest.mark.parametrize("rows", [1, 300, 1100])
@pytest.mark.parametrize("topk", [16, 512, 2048, 8192])
def test_gluon_topk_matches_torch(rows, topk):
    g = torch.Generator(device="cuda").manual_seed(rows + topk)
    columns = 16384
    logits = torch.randn(
        (rows, columns), dtype=torch.float32, device="cuda", generator=g
    )
    lens = torch.tensor([columns * RATIO], dtype=torch.int32, device="cuda")
    t2r = torch.zeros(rows, dtype=torch.int32, device="cuda")
    # Rows see from 0 to all columns.
    pos = torch.randint(
        0, columns * RATIO, (rows,), device="cuda", generator=g, dtype=torch.int32
    )
    out = torch.empty((rows, topk), dtype=torch.int32, device="cuda")
    qsa_indexer.qsa_index_topk(logits, t2r, pos, lens, out, RATIO)
    visible = torch.minimum((pos + 1) // RATIO, lens[0] // RATIO)
    for row in range(rows):
        count = min(int(visible[row]), topk)
        expect = torch.topk(logits[row, : int(visible[row])], count).indices
        assert torch.equal(out[row, :count], expect.sort().values.int()), row
        assert bool((out[row, count:] == -1).all()), row


@pytest.mark.parametrize("distinct", [1, 3, 1000])
def test_gluon_topk_ties_keep_smaller_ids(distinct):
    """Few distinct scores fill the candidate list, so the kernel reads the
    full row again (the path for long candidate lists)."""
    rows, columns, topk = 4, 12288, 512
    g = torch.Generator(device="cuda").manual_seed(distinct)
    values = torch.randint(
        0, distinct, (rows, columns), device="cuda", generator=g
    ).float()
    lens = torch.tensor([columns * RATIO], dtype=torch.int32, device="cuda")
    t2r = torch.zeros(rows, dtype=torch.int32, device="cuda")
    pos = torch.full((rows,), columns * RATIO - 1, dtype=torch.int32, device="cuda")
    out = torch.empty((rows, topk), dtype=torch.int32, device="cuda")
    qsa_indexer.qsa_index_topk(values, t2r, pos, lens, out, RATIO)
    # A stable sort on the negated score puts the smaller ids first among ties.
    expect = torch.sort(-values, dim=1, stable=True).indices[:, :topk]
    assert torch.equal(out, expect.sort(dim=1).values.int())


def test_gluon_topk_skips_padding_rows():
    logits = torch.randn((3, 8192), dtype=torch.float32, device="cuda")
    t2r = torch.tensor([0, -1, 5], dtype=torch.int32, device="cuda")
    pos = torch.full((3,), 8192 * RATIO - 1, dtype=torch.int32, device="cuda")
    lens = torch.tensor([8192 * RATIO], dtype=torch.int32, device="cuda")
    out = torch.zeros((3, 64), dtype=torch.int32, device="cuda")
    qsa_indexer.qsa_index_topk(logits, t2r, pos, lens, out, RATIO)
    assert bool((out[1:] == -1).all())
    assert bool((out[0] >= 0).all())


def _spy(monkeypatch):
    """Record each call that runs the Gluon indexer."""
    calls = []
    launch = qsa_ops.qsa_select_groups

    def spy(*args, **kwargs):
        calls.append(args[0].shape[0])
        return launch(*args, **kwargs)

    monkeypatch.setattr(qsa_ops, "qsa_select_groups", spy)
    return calls


def _select(case, backend, token_topk=2048, **kwargs):
    q, cache, table, t2r, pos, lens = case
    return qsa_ops.qsa_select_paged_tokens(
        q, cache, table, t2r, pos, lens, token_topk, RATIO, backend=backend, **kwargs
    )


def _history_groups(tokens, visible, block_topk):
    """The selected groups of one expanded row (its history part)."""
    history = tokens[: min(int(visible), block_topk) * RATIO : RATIO]
    return history[history >= 0].long() // RATIO


_SELECT_CASES = [
    # rows, requests, index heads, page, pages per request
    (64, 16, 4, 64, 160),  # MTP verify: 4 rows per request
    (8, 8, 4, 64, 160),  # decode: one row per request
    (520, 2, 4, 64, 256),  # prefill
]


@pytest.mark.parametrize("case", _SELECT_CASES)
def test_select_paged_tokens_gluon_matches_triton(case, monkeypatch):
    rows, requests, heads, page, pages_per_request = case
    data = _index_case(rows, requests, heads, page, pages_per_request, seed=rows)
    triton_out = _select(data, "triton")
    calls = _spy(monkeypatch)
    gluon_out = _select(data, "gluon")
    assert calls == [rows]
    assert gluon_out.shape == triton_out.shape
    ref, visible = _reference_scores(*data)
    block_topk = 2048 // RATIO
    for row in range(rows):
        got = _history_groups(gluon_out[row], visible[row], block_topk)
        want = _history_groups(triton_out[row], visible[row], block_topk)
        assert got.numel() == want.numel() == min(int(visible[row]), block_topk)
        assert bool((got[1:] > got[:-1]).all()), row
        # The two selections differ only in ties at the threshold score.
        unselected = ref[row, : int(visible[row])].clone()
        unselected[got] = float("-inf")
        assert float(unselected.max()) <= float(ref[row, got].min()) + 1e-4, row
        # The causal tail after the history is the same.
        history_end = min(int(visible[row]), block_topk) * RATIO
        assert torch.equal(
            gluon_out[row, history_end:], triton_out[row, history_end:]
        ), row


def test_select_paged_tokens_gluon_is_causal_and_matches_single_rows():
    """A verify batch selects as each of its rows does alone."""
    q, cache, table, t2r, pos, lens = _index_case(4, 1, 4, 64, 160, seed=11)
    start = int(lens[0]) - 4
    pos = torch.arange(start, start + 4, dtype=torch.int32, device="cuda")
    batched = _select((q, cache, table, t2r, pos, lens), "gluon")
    for row in range(4):
        single = _select(
            (
                q[row : row + 1],
                cache,
                table,
                t2r[row : row + 1],
                pos[row : row + 1],
                lens.new_tensor([start + row + 1]),
            ),
            "gluon",
        )
        torch.testing.assert_close(single, batched[row : row + 1])
        visible = batched[row][batched[row] >= 0]
        assert int(visible.max()) <= start + row
        assert visible.unique().numel() == visible.numel()


@pytest.mark.parametrize("backend", [None, "triton"])
def test_default_and_triton_backends_keep_triton(backend, monkeypatch):
    """Only backend="gluon" selects the Gluon indexer, also for wide scores."""
    calls = _spy(monkeypatch)
    _select(_index_case(64, 16, 4, 64, 256, seed=4), backend)
    assert calls == []


def _fp8_rows(cache):
    scale = cache.float().abs().amax(-1).clamp_min(1e-12) / FP8_MAX
    rows = (cache.float() / scale[..., None]).clamp(-FP8_MAX, FP8_MAX)
    return rows.to(FP8_DTYPE), scale.contiguous()


def _unsupported_case(name):
    """Inputs that the Gluon indexer rejects, and extra selection arguments."""
    q, cache, table, t2r, pos, lens = _index_case(16, 4, 4, 64, 160, seed=5)
    if name == "FP8 keys":
        fp8, scale = _fp8_rows(cache)
        return (q, fp8, table, t2r, pos, lens), {"compressed_k_scale": scale}
    if name == "head dim 64":
        narrow = (q[..., :64].contiguous(), cache[..., :64].contiguous())
        return (*narrow, table, t2r, pos, lens), {}
    if name == "32 heads":
        return (q.repeat(1, 8, 1), cache, table, t2r, pos, lens), {}
    if name == "page of 2":
        pages = (table.repeat_interleave(32, 1) * 32).view(4, -1, 32)
        pages = (pages + torch.arange(32, device="cuda")).view(4, -1).int()
        return (q, cache.view(-1, 2, 1, 128), pages, t2r, pos, lens), {}
    if name == "int64 page table":
        return (q, cache, table.long(), t2r, pos, lens), {}
    assert name == "block top-k 24"
    return (q, cache, table, t2r, pos, lens), {"token_topk": 96}


@pytest.mark.parametrize(
    "name",
    [
        "FP8 keys",
        "head dim 64",
        "32 heads",
        "page of 2",
        "int64 page table",
        "block top-k 24",
    ],
)
def test_gluon_backend_rejects_unsupported_calls(name, monkeypatch):
    data, kwargs = _unsupported_case(name)
    calls = _spy(monkeypatch)
    with pytest.raises(RuntimeError, match="Gluon backend requires"):
        _select(data, "gluon", **kwargs)
    assert calls == [], name


def test_gluon_backend_needs_gfx950(monkeypatch):
    calls = _spy(monkeypatch)
    monkeypatch.setattr(qsa_indexer.arch_info, "get_arch", lambda: "gfx942")
    data = _index_case(64, 16, 4, 64, 160, seed=6)
    with pytest.raises(RuntimeError, match="Gluon backend requires"):
        _select(data, "gluon")
    assert calls == []


def test_unknown_backend_raises():
    with pytest.raises(ValueError, match="Unknown backend"):
        _select(_index_case(4, 1, 4, 64, 160, seed=7), "Gluon")
