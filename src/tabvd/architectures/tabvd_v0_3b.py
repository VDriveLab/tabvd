"""TabVD v0.3b: the network of TabVD-Small-v0.3b (architecture "tabvd_v0_3b").

Copyright (c) 2026 VDrive Lab. Licensed under the Apache License, Version 2.0.

One network serves two tasks, classification and regression, on tables given in context: a row embedding turns
each row into K readout tokens (cells become Fourier embeddings with a missing-value path, the context labels are
added, then pairs of a column block of induced attention over the rows and a row block of attention over the
feature groups), a projection maps them to the width of the in-context learning block, whose layers let every row
attend to the labeled context rows, and an attention read-out over the context rows gives class logits or, over
bins of the context targets, the quantiles of a bar distribution.

The sections of the file, in order: constants; query scaling (LogScale, GatedLogScale); rotary embedding
(RotaryEmbedding, RotaryRMSNorm); attention blocks (scaled_dot_product, Attention, QKNormBlock, InducedBlock); cell
embedding (FourierCellEmbedding, CellEmbedding); label layer (OneHotLinear); read-out, bins and quantiles
(AttentionReadout, readout_probs, readout_logits, bin_borders, target_bins, bin_edges, bin_spans, quantile_levels,
bin_quantiles, quantile_mean); row embedding (RowEmbedding); ICL block (ICLBlock); config (TabVDV0p3bConfig); network
(TabVDV0p3b, standardize_features, sdpa_context); model interface (TabVDV0p3bModel); the module contract
(parse_config, get_architecture). The modules are built without an initialization of their own: the weights always
come from a weights file.

A released architecture file is never edited: a later model generation is a new file next to this one, and this
file imports nothing from the package.

TabVD's own: the single trunk for two tasks, the label layer per task, the attention read-out over class ids and
over bins of the context targets, the bin and quantile maths, the model interface.

Based on, with modifications and new inventions:
- structured-data-models (https://github.com/NVIDIA/structured-data-models, commit b37fa272b): the cell embedding,
  the QK-normalized attention blocks, the rotary embedding, the query scaling, the row embedding, the trunk of the
  in-context learning block, the feature standardization. Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All
  rights reserved. Licensed under the Apache License, Version 2.0.
- TabFM (https://github.com/google-research/tabfm), through structured-data-models: the Fourier cell embedding.
  Copyright 2026 Google LLC. Licensed under the Apache License, Version 2.0.
- TabPFN (https://github.com/PriorLabs/TabPFN): the projection layout and the logit statement of the read-out,
  after its ManyClassDecoder. Copyright (c) 2026 Prior Labs GmbH. Licensed under the Apache License, Version 2.0.
- TabICLv2 (https://github.com/soda-inria/tabicl), through structured-data-models: the query scaling. Copyright (c)
  2025, Soda team @ Inria. Licensed under the BSD 3-Clause License; its text is reproduced above the query scaling
  classes below.

Modifications: only what a prediction computes is kept (no caches, in-place buffers, chunking, optional attention
backends, padded layouts, grouped-query variant or initialization); one trunk serves both tasks; the output head
is replaced by the attention read-out.
"""

from __future__ import annotations

import dataclasses
import math
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

# --- constants ---

NAME = "tabvd_v0_3b"  # the key in tabvd.architectures.ARCHITECTURES and the "architecture" of a weights header
TASKS = ("classification", "regression")
MAX_LAYERS = 1024  # far above any released size; bounds the time a wrong header costs before it is refused

MLP_RATIO = 2  # hidden width of the block's MLP, in channels
QK_NORM_EPS = 1e-6  # eps of the per-head RMS norms of query and key
SDPA_BATCH_LIMIT = 65_535  # CUDA attention kernels accept at most this many batch entries per call

GATE_CHANNELS = 64  # hidden width of the gate of the row blocks' query scaling
ROPE_THETA = 100_000  # base of the rotary embedding of the row blocks

NUM_BINS = 100  # the bins of the regression read-out
READOUT_HEADS, READOUT_HEAD_DIM = 8, 64
READOUT_BYTES = 2**30  # the memory budget of one chunk of query rows of the read-out
# bytes per (table, query row, context row) of a read-out chunk besides the two (heads, 4 bytes) tensors of the
# attention (scores, softmax): an allowance for the other tensors of the read
PAIR_BYTES = 64
PROB_FLOOR, PROB_OFFSET = 1e-5, 3e-5  # logits = log(clamp(p, min=PROB_FLOOR) + PROB_OFFSET)


# --- query scaling ---
# Query scalings applied to the projected query heads before scaled dot-product attention, for a key length shared
# by every query. Based on sdm/nn/scaling.py::{LogScale, GatedLogScale}.

# The query scaling is based on code that structured-data-models marks as partly derived from TabICLv2, which is
# licensed as follows:
#
# BSD 3-Clause License
#
# Copyright (c) 2025, Soda team @ Inria
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
#    list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
#    this list of conditions and the following disclaimer in the documentation
#    and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
#    contributors may be used to endorse or promote products derived from
#    this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.


class LogScale(nn.Module):
    """`query [..., S, H, C] * log(max(key_len, 1)) * head_scale[h]`, one learned coefficient per head. `key_len`:
    the number of keys the queries attend to. The logarithm is taken of the key length clamped to 1 in float32 and
    then cast to the query's dtype; the product is `query * log_key_len * head_scale` in that association."""

    def __init__(self, num_heads: int, device=None, dtype=None) -> None:
        super().__init__()
        self.head_scale = nn.Parameter(torch.empty((num_heads,), device=device, dtype=dtype))

    def forward(self, query: Tensor, *, key_len: int) -> Tensor:
        # Avoid a silently wrong result from broadcasting the head dimension.
        if query.size(-2) != self.head_scale.numel():
            raise ValueError(
                "`query.size(-2)` must equal the number of per-head scales "
                f"(got {query.size(-2)} and {self.head_scale.numel()})"
            )
        key_len_tensor = query.new_full((), key_len, dtype=torch.float32)
        log_key_len = key_len_tensor.clamp(min=1.0).log().to(query.dtype)
        head_scale = self.head_scale.to(query.dtype).reshape(*((1,) * (query.dim() - 2)), -1, 1)
        return query * log_key_len[..., None, None] * head_scale


class GatedLogScale(LogScale):
    """`LogScale` times `1 + tanh(gate(query))`; the gate reads the unscaled query."""

    def __init__(self, channels: int, num_heads: int, hidden_channels: int, device=None, dtype=None) -> None:
        super().__init__(num_heads=num_heads, device=device, dtype=dtype)
        self.gate = nn.Sequential(
            nn.Linear(channels, hidden_channels, device=device, dtype=dtype),
            nn.GELU(),
            nn.Linear(hidden_channels, channels, device=device, dtype=dtype),
        )

    def forward(self, query: Tensor, *, key_len: int) -> Tensor:
        query_scaled = super().forward(query=query, key_len=key_len)
        gate = self.gate(query.flatten(0, -2)).view_as(query)
        return query_scaled * (1 + gate.tanh())


# --- rotary embedding ---
# The rotary positional embedding in the "split_half" layout over all channels, and the RoPE-then-RMS-norm transform
# of the row blocks. Based on sdm/nn/rope.py::RotaryEmbedding and sdm/models/kumo/tabular/block.py::_RoPERMSNorm.


class RotaryEmbedding(nn.Module):
    """Rotary positional embedding of `x [..., S, H, channels]`; the position is the index along dim -3. The
    inverse frequencies are a frozen `nn.Parameter`, not a buffer: they are entries of the state dict, and the
    network shares one object between the query and key transforms of every row block."""

    def __init__(self, channels: int, theta: float = 100_000, device=None, dtype=None) -> None:
        super().__init__()
        if channels % 2 != 0:
            raise ValueError(f"'channels' must be even (got {channels})")
        self.channels = channels
        arange = torch.arange(0, channels, 2, device=device, dtype=dtype)
        inv_freq = 1.0 / (theta ** (arange / channels))
        self.inv_freq = nn.Parameter(inv_freq, requires_grad=False)

    def forward(self, x: Tensor) -> Tensor:
        if x.size(-1) != self.channels:
            raise ValueError(f"Expected {self.channels} channels (got {x.size(-1)})")
        pos = torch.arange(x.size(-3), device=x.device, dtype=torch.float32)
        freq = pos.float().unsqueeze(-1) * self.inv_freq  # [..., S, C // 2]
        sin = freq.sin().unsqueeze(-2).to(x.dtype)  # [..., S, 1, C // 2]
        cos = freq.cos().unsqueeze(-2).to(x.dtype)  # [..., S, 1, C // 2]
        x1, x2 = x[..., : self.channels].split(sin.size(-1), dim=-1)
        out1 = x1 * cos - x2 * sin
        out2 = x2 * cos + x1 * sin
        return torch.cat((out1, out2), dim=-1)


class RotaryRMSNorm(nn.Sequential):
    """`RotaryRMSNorm(rope, norm)(x) == norm(rope(x))`: a two-module `nn.Sequential` (children "0" = the rotary
    embedding, "1" = `torch.nn.RMSNorm`)."""

    def forward(self, input: Tensor) -> Tensor:  # noqa: A002
        rope, norm = self
        return norm(rope(input))


# --- attention blocks ---
# Scaled dot-product attention, multi-head attention and the two transformer blocks of the network. Based on
# sdm/nn/attention.py::{SDPA, Attention}, sdm/models/kumo/tabular/block.py::KumoTabularTransformerBlock and
# sdm/nn/set_transformer.py::InducedTransformerBlock.


def scaled_dot_product(query: Tensor, key: Tensor, value: Tensor) -> Tensor:
    """Scaled dot-product attention over arbitrary (broadcast) batch dimensions: query `[..., Q, H, C]`, key and
    value `[..., KV, H, C]` -> `[..., Q, H, C]`. Batches above SDPA_BATCH_LIMIT are sliced."""
    if query.numel() == 0:
        return query
    batch_shape = torch.broadcast_shapes(query.size()[:-3], key.size()[:-3], value.size()[:-3])
    # Broadcast and flatten batch dimensions => [B, S, H, C], then heads first => [B, H, S, C].
    query_size = query.size()[-3:]
    key_size = key.size()[-3:]
    value_size = value.size()[-3:]
    query = query.expand(batch_shape + query_size).reshape(-1, *query_size).transpose(-3, -2)
    key = key.expand(batch_shape + key_size).reshape(-1, *key_size).transpose(-3, -2)
    value = value.expand(batch_shape + value_size).reshape(-1, *value_size).transpose(-3, -2)

    def split(tensor: Tensor) -> tuple[Tensor, ...]:
        # SDPA_BATCH_LIMIT is read at call time
        if tensor.size(0) <= SDPA_BATCH_LIMIT:
            return (tensor,)
        return tensor.split(SDPA_BATCH_LIMIT, dim=0)

    outs = []
    for chunk_query, chunk_key, chunk_value in zip(split(query), split(key), split(value), strict=True):
        out = F.scaled_dot_product_attention(query=chunk_query, key=chunk_key, value=chunk_value, attn_mask=None,
                                             dropout_p=0.0, is_causal=False, scale=None)
        outs.append(out.transpose(-3, -2))
    out = outs[0] if len(outs) == 1 else torch.cat(outs)
    return out.view(batch_shape + out.size()[-3:])  # [..., Q, H, C]


class Attention(nn.Module):
    """Multi-head attention: `forward(query [..., Q, C], key_value [..., KV, C]) -> [..., Q, C]`. One `qkv_lin` of
    3C rows: rows [:C] project the query, rows [C:] project key and value in one `F.linear` followed by
    `chunk(2, -1)`. No output gate, bias on, one key/value head per query head."""

    def __init__(self, channels: int, num_heads: int, query_transform: nn.Module, key_transform: nn.Module,
                 query_scaling: nn.Module | None, device=None, dtype=None) -> None:
        super().__init__()
        if channels % num_heads != 0:
            raise ValueError(f"`channels` ({channels}) must be divisible by `num_heads` ({num_heads})")
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self.channels = channels
        self.qkv_lin = nn.Linear(channels, 3 * channels, device=device, dtype=dtype)
        self.query_transform = query_transform
        self.key_transform = key_transform
        self.query_scaling = query_scaling
        self.out_lin = nn.Linear(channels, channels, device=device, dtype=dtype)

    def forward(self, query: Tensor, key_value: Tensor) -> Tensor:
        c = self.channels
        query = F.linear(query, weight=self.qkv_lin.weight[:c], bias=self.qkv_lin.bias[:c])
        key, value = F.linear(key_value, weight=self.qkv_lin.weight[c:], bias=self.qkv_lin.bias[c:]).chunk(2, -1)
        # [..., S, C] -> [..., S, H, C // H]
        query = self.query_transform(query.unflatten(-1, [self.num_heads, self.head_dim]))
        key = key.unflatten(-1, [self.num_heads, self.head_dim])
        value = value.unflatten(-1, [self.num_heads, self.head_dim])
        key = self.key_transform(key)
        if self.query_scaling is not None:
            query = self.query_scaling(query, key_len=key.size(-3))
        out = scaled_dot_product(query, key, value)  # [..., Q, H, C // H]
        out = out.flatten(-2, -1)  # [..., Q, C]
        return self.out_lin(out)


class QKNormBlock(nn.Module):
    """Transformer block with RMS-normalized inputs and per-head RMS-normalized query and key:
    `forward(query [..., Q, C], key_value [..., KV, C]) -> [..., Q, C]`. The same `rope` object, when given, is the
    first transform of both the query and the key."""

    def __init__(self, channels: int, num_heads: int, query_scaling: nn.Module | None,
                 rope: RotaryEmbedding | None = None, device=None, dtype=None) -> None:
        super().__init__()
        query_transforms: list[nn.Module] = []
        key_transforms: list[nn.Module] = []
        if rope is not None:
            query_transforms.append(rope)
            key_transforms.append(rope)
        query_transforms.append(
            nn.RMSNorm(channels // num_heads, eps=QK_NORM_EPS, elementwise_affine=False, device=device, dtype=dtype)
        )
        key_transforms.append(
            nn.RMSNorm(channels // num_heads, eps=QK_NORM_EPS, elementwise_affine=False, device=device, dtype=dtype)
        )
        transform = nn.Sequential if rope is None else RotaryRMSNorm
        self.mlp = nn.Sequential(
            nn.RMSNorm(channels, device=device, dtype=dtype),
            nn.Linear(channels, MLP_RATIO * channels, device=device, dtype=dtype),
            nn.GELU(),
            nn.Linear(MLP_RATIO * channels, channels, device=device, dtype=dtype),
        )
        self.query_norm = nn.RMSNorm(channels, device=device, dtype=dtype)
        self.key_value_norm = nn.RMSNorm(channels, device=device, dtype=dtype)
        self.attn = Attention(channels, num_heads, transform(*query_transforms), transform(*key_transforms),
                              query_scaling, device=device, dtype=dtype)

    def forward(self, query: Tensor, key_value: Tensor) -> Tensor:
        attn_out = self.attn(self.query_norm(query), self.key_value_norm(key_value))
        tmp = torch.add(attn_out, query)
        return torch.add(tmp, self.mlp(tmp))


class InducedBlock(nn.Module):
    """Set-transformer block: `num_inducing_points` learned points attend to `key_value`, then `query` attends
    to them. `forward(query [..., Q, C], key_value [..., KV, C]) -> [..., Q, C]`."""

    def __init__(self, channels: int, num_inducing_points: int, inducing_block: QKNormBlock,
                 output_block: QKNormBlock, device=None, dtype=None) -> None:
        super().__init__()
        self.inducing_block = inducing_block
        self.output_block = output_block
        self.inducing_points = nn.Parameter(torch.empty(num_inducing_points, channels, device=device, dtype=dtype))

    def forward(self, query: Tensor, key_value: Tensor) -> Tensor:
        induced = self.inducing_block(self.inducing_points, key_value)  # [..., M, C]
        return self.output_block(query, induced)  # [..., Q, C]


# --- cell embedding ---
# Cell values to embeddings from the Fourier features of a group of cells of their row, with the missing-value
# path. Based on sdm/models/tabfm/cell_embedding.py::CellEmbedding (TabFM-derived) and
# sdm/models/kumo/tabular/cell_embedding.py::CellEmbedding.


class FourierCellEmbedding(nn.Module):
    """`forward(x [*B, R, C], categorical_mask [*B, C] bool) -> [*B, R, C, channels]`: each cell value becomes a
    `channels`-wide vector computed from the Fourier features of a group of `group_size` cells of its row (the cell
    itself and the cells `2**i - 1` columns to its right, wrapping around the table's columns); numerical and
    categorical columns use separate frequencies and projections. One matmul over the concatenated group (never one
    projection per group member and a sum); frequencies in float32; the bias summed over the group; weights cast to
    the dtype of `num_lin.weight`."""

    def __init__(self, channels: int, group_size: int, num_frequencies: int, device=None, dtype=None) -> None:
        super().__init__()
        self.channels = channels
        self.group_size = group_size
        self.num_frequencies = num_frequencies
        self.num_freq = nn.Parameter(torch.empty(group_size, num_frequencies, device=device, dtype=dtype))
        self.cat_freq = nn.Parameter(torch.empty(group_size, num_frequencies, device=device, dtype=dtype))
        self.num_lin = nn.Linear(2 * num_frequencies, channels, device=device, dtype=dtype)
        self.cat_lin = nn.Linear(2 * num_frequencies, channels, device=device, dtype=dtype)

    def group(self, x: Tensor, categorical_mask: Tensor,
              extra: dict[str, Tensor]) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
        """Feature grouping: `x [*B, R, C, G]`, mask `[*B, 1, C, G]`, every `extra [*B, R, C]` as `x`. Every column
        of `x` is a column of the table (two conditional subtractions wrap the group index while
        `2**(group_size - 1) - 1 <= 2 * C`, else a modulo)."""
        C = x.size(-1)
        index = torch.arange(C, device=x.device)
        shift = 2 ** torch.arange(self.group_size, device=x.device) - 1
        index = index.view(C, 1) + shift.view(1, self.group_size)
        # With at most two wraps, subtract instead of dividing per element.
        max_shift = 2 ** (self.group_size - 1) - 1
        if max_shift <= 2 * C:
            index = torch.where(index < C, index, index - C)
            index = torch.where(index < C, index, index - C)
        else:
            index = index % C
        x = x[..., index]  # [*B, R, C, G]
        extra = {name: value[..., index] for name, value in extra.items()}
        categorical_mask = categorical_mask[..., None, index]
        return x, categorical_mask, extra

    def forward(self, x: Tensor, categorical_mask: Tensor, **extra: Tensor) -> Tensor:
        x, categorical_mask, extra = self.group(x, categorical_mask, extra)
        # Compute Fourier features per semantic type (row-agnostic):
        freq = torch.where(
            categorical_mask.unsqueeze(-1),  # [*B, 1, C, G, 1]
            self.cat_freq.to(torch.float32),  # [G, n]
            self.num_freq.to(torch.float32),  # [G, n]
        )  # [*B, 1, C, G, n]
        # Gather weights and biases per semantic type (row-agnostic):
        dtype = self.num_lin.weight.dtype
        weight = torch.where(
            categorical_mask[..., None, None],
            self.cat_lin.weight.to(dtype).view(*(1,) * categorical_mask.dim(), *self.cat_lin.weight.size()),
            self.num_lin.weight.to(dtype).view(*(1,) * categorical_mask.dim(), *self.num_lin.weight.size()),
        )  # [*B, 1, C, G, D, 2n]
        bias = torch.where(
            categorical_mask[..., None],
            self.cat_lin.bias.view(*(1,) * categorical_mask.dim(), -1),
            self.num_lin.bias.view(*(1,) * categorical_mask.dim(), -1),
        ).sum(dim=-2)  # [*B, 1, C, D]
        bias = bias.to(dtype)
        return self.project(x, freq, weight, bias, **extra)

    def project(self, x: Tensor, freq: Tensor, weight: Tensor, bias: Tensor) -> Tensor:
        """`x [*B, R, C, G]`, `freq [*B, 1, C, G, n]`, `weight [*B, 1, C, G, D, 2n]`, `bias [*B, 1, C, D]` ->
        `[*B, R, C, D]`."""
        *B, R, C, G = x.size()
        n = freq.size(-1)
        x = x.to(torch.float32).unsqueeze(-1) * freq  # [*B, R, C, G, n]
        # Store rows within each column so the projection uses views.
        fourier = x.new_empty((*B, C, R, G, 2 * n), dtype=weight.dtype)
        fourier = fourier.transpose(-4, -3)  # [*B, R, C, G, 2n]
        fourier[..., : x.size(-1)] = x.sin()
        fourier[..., x.size(-1):] = x.cos()
        del x
        # weight: [*B, C, G*2n, D]
        weight = weight.transpose(-3, -2).flatten(-2).squeeze(-4).mT
        # fourier: [*B, C, R, G*2n]
        fourier = fourier.transpose(-4, -3).flatten(-2)
        # projected: [*B, R, C, D]
        out = torch.matmul(fourier, weight).transpose(-3, -2)
        out += bias.to(out.dtype)
        return out


class CellEmbedding(FourierCellEmbedding):
    """`FourierCellEmbedding` with the missing-value path; the first `context_size` rows give the imputation
    means. NaN cells are imputed with the NaN-ignoring mean of the context rows (0 where a column has no observed
    context cell), and `nan_lin` of the group's missing-value indicators is added after the projection."""

    def __init__(self, channels: int, group_size: int, num_frequencies: int, device=None, dtype=None) -> None:
        super().__init__(channels=channels, group_size=group_size, num_frequencies=num_frequencies, device=device,
                         dtype=dtype)
        self.nan_lin = nn.Linear(group_size, channels, bias=False, device=device, dtype=dtype)

    def forward(self, x: Tensor, categorical_mask: Tensor, *, context_size: int) -> Tensor:
        missing = x.isnan()
        observed = x[..., :context_size, :]
        impute_mean = observed.nanmean(dim=-2, keepdim=True)
        impute_mean = impute_mean.masked_fill(impute_mean.isnan(), 0.0)
        x = torch.where(missing, impute_mean, x)
        return super().forward(x, categorical_mask, missing=missing)

    def project(self, x: Tensor, freq: Tensor, weight: Tensor, bias: Tensor, *, missing: Tensor) -> Tensor:
        out = super().project(x, freq, weight, bias)
        out += self.nan_lin(missing.to(out.dtype))
        return out


# --- label layer ---
# The label layer of the class ids: `row_embedding.y_emb` and `icl_block.y_emb` are `OneHotLinear(K, D)`; the label
# layer of the regression targets is `y_lin = nn.Linear(1, D, bias=False)`. Based on
# train/kumo/tabular/train.py::OneHotLinear of structured-data-models.


class OneHotLinear(nn.Linear):
    """A linear layer of one-hot class ids: `forward(ids [...] int64) -> [..., out_features]`."""

    def forward(self, input: Tensor) -> Tensor:  # noqa: A002
        encoded = F.one_hot(input, num_classes=self.in_features)
        return super().forward(encoded.to(self.weight.dtype))


# --- read-out, bins and quantiles ---
# TabVD's own read-out, used for both tasks; the projection layout and the logit statement are based on
# tabpfn/architectures/tabpfn_v3_5.py::ManyClassDecoder (no query scaling, no pre-head MLP, one value space per
# task). What a prediction is:
#
#     q_m = W_Q h_m (query row m),  k_n = W_K h_n (context row n),  `num_heads` heads of width `head_dim`
#     A[m, n] = mean over heads of softmax_n(q_m . k_n / sqrt(head_dim))   (B, M, N), each row sums to 1
#     p_m = sum_n A[m, n] onehot(v_n)                                      (B, M, V)
#     logits_m = log(clamp(p_m, min=1e-5) + 3e-5)
#
# h is the ICL stage's final-norm output. The values v_n pass through no weights: the class ids of the context rows
# (V = the number of class logits), or for regression the bins of the context targets, cut per table at the context
# targets' own order statistics (bin_borders). No softmax scaling of the queries, no pre-head MLP, no extra norm.
# W_Q and W_K are Linear(width, heads * head_dim) with bias. The read-out runs in float32 outside autocast (the log
# of a probability floored at 1e-5 is not a bfloat16 computation).
#
# Bins (target_bins): with s the sorted context targets of a table (n rows) and K bins, the inner borders are
# b_j = s[ceil(j n / K) - 1], j = 1 .. K - 1, actual context values. A value y, first clamped to [min s, max s],
# goes to bin searchsorted(b, y, right=False): bin 0 is (-inf, b_1], bin j is (b_j, b_j+1], bin K - 1 is
# (b_K-1, +inf) (torch.bucketize's right=False, per table). The bin of a clamped value always holds a context row:
# bin 0 holds min s, and for j >= 1 the border b_j+1 (or max s for the last bin) lies in bin j. Coinciding borders
# (ties, or n < K) give empty bins, where p is 0.
#
# Quantiles (bin_quantiles): the bin distribution as a bar distribution on the table's own borders (bin_spans). Bin j
# spans [lo_j, hi_j] with lo_0 = min s, hi_K-1 = max s and the inner borders between, except that a bin whose context
# rows all share one value and that holds at least 2 of them is the point mass at that value (lo_j = hi_j = the
# value, which is its upper border): a context row sits at the upper border of its bin, so without the rule the mass
# of a tied value would spread down to the next lower border (on discrete targets, down to the next lower value).
# Its mass p_j (p renormalized, no logit floor) is uniform inside the span, a point mass where lo_j = hi_j. The
# quantile at level u inverts the piecewise-linear CDF: the first bin whose cumulative mass reaches u, linear inside
# it. A predicted quantile never leaves [min s, max s], the range of the context targets: a property of this
# read-out. A row whose probabilities are not all finite gets NaN quantiles.


class AttentionReadout(nn.Module):
    """W_Q and W_K of the read-out. attend(queries(h_query (B, M, E)), keys(h_context (B, N, E))) is the
    head-averaged attention weights A (B, M, N) float32, each row summing to 1 over the context rows. The three
    steps are separate so that a caller reads the queries out in chunks against keys projected once; they run in
    the caller's autocast state, so call them with autocast off."""

    def __init__(self, d_model: int, num_heads: int, head_dim: int, device=None, dtype=None):
        super().__init__()
        self.num_heads, self.head_dim = num_heads, head_dim
        self.q_projection = nn.Linear(d_model, num_heads * head_dim, device=device, dtype=dtype)
        self.k_projection = nn.Linear(d_model, num_heads * head_dim, device=device, dtype=dtype)

    def queries(self, h_query: Tensor) -> Tensor:
        """W_Q: (B, M, E) -> (B, M, heads, head_dim) float32."""
        b, m, _ = h_query.shape
        return self.q_projection(h_query.float()).view(b, m, self.num_heads, self.head_dim)

    def keys(self, h_context: Tensor) -> Tensor:
        """W_K: (B, N, E) -> (B, N, heads, head_dim) float32."""
        b, n, _ = h_context.shape
        return self.k_projection(h_context.float()).view(b, n, self.num_heads, self.head_dim)

    def attend(self, q: Tensor, k: Tensor) -> Tensor:
        """queries (B, M, heads, head_dim), keys (B, N, heads, head_dim) -> A (B, M, N)."""
        scores = torch.einsum("bmhd,bnhd->bhmn", q, k) / math.sqrt(self.head_dim)
        return scores.softmax(-1).mean(1)


def readout_probs(weights: Tensor, values: Tensor, num_values: int) -> Tensor:
    """A (B, M, N) and the context rows' values (B, N) in [0, num_values) -> p = A @ onehot(values) (B, M, V):
    the attention mass of each value (one batched matrix product with the (B, N, V) one-hots)."""
    onehot = F.one_hot(values.long(), num_values).to(weights.dtype)
    return torch.bmm(weights, onehot)


def readout_logits(probs: Tensor) -> Tensor:
    """The logits of the read-out's distribution: log(clamp(p, min=1e-5) + 3e-5)."""
    return torch.log(torch.clamp(probs, min=PROB_FLOOR) + PROB_OFFSET)


def bin_borders(y_context: Tensor, num_bins: int) -> Tensor:
    """(B, n) context targets -> the inner borders (B, num_bins - 1) float32 of each table: b_j = s[ceil(j n / K) - 1]
    for j = 1 .. K - 1, s the sorted targets (order statistics, so actual context values; non-decreasing)."""
    n = y_context.shape[-1]
    if n < 1 or num_bins < 1:
        raise ValueError(f"bins need at least one context row and one bin, got {n} rows and {num_bins} bins")
    s = y_context.float().sort(-1).values
    j = torch.arange(1, num_bins, device=y_context.device)
    return s[:, (j * n + num_bins - 1) // num_bins - 1]  # integer ceil(j n / K) - 1, in [0, n - 1]


def target_bins(y_context: Tensor, y: Tensor, num_bins: int) -> Tensor:
    """The bin (B, Q) int64 of each value y (B, Q) of a table, on the bins of its context targets y_context (B, n):
    y clamped to the context's [min, max], then searchsorted(bin_borders, y, right=False) (torch.bucketize's
    right=False, per table). The read-out bins the context rows with it (y = y_context)."""
    with torch.autocast(y_context.device.type, enabled=False):
        context = y_context.float()
        lo, hi = context.min(-1, keepdim=True).values, context.max(-1, keepdim=True).values
        clamped = torch.minimum(torch.maximum(y.float(), lo), hi)
        return torch.searchsorted(bin_borders(context, num_bins).contiguous(), clamped.contiguous(), right=False)


def bin_edges(y_context: Tensor, num_bins: int) -> tuple[Tensor, Tensor]:
    """(lo, hi), each (B, num_bins) float32: bin j spans [lo_j, hi_j]; lo_0 = context min, hi_K-1 = context max,
    the inner borders between (hi_j = lo_j+1). A bin with lo_j = hi_j has zero width."""
    context = y_context.float()
    inner = bin_borders(context, num_bins)
    lo = torch.cat([context.min(-1, keepdim=True).values, inner], -1)
    hi = torch.cat([inner, context.max(-1, keepdim=True).values], -1)
    return lo, hi


def bin_spans(y_context: Tensor, num_bins: int) -> tuple[Tensor, Tensor]:
    """(lo, hi), each (B, num_bins) float32: the spans of the bar distribution of bin_quantiles. bin_edges, then a
    bin whose context rows (target_bins of the context) all share one value and number at least 2 becomes the
    point mass at that value (lo_j = hi_j). The spans stay ordered: lo_j >= hi_j-1."""
    context = y_context.float()
    lo, hi = bin_edges(context, num_bins)
    bins = target_bins(context, context, num_bins)
    low = torch.full_like(hi, math.inf).scatter_reduce(-1, bins, context, "amin")  # the smallest row of each bin
    counts = torch.zeros_like(hi).scatter_add_(-1, bins, torch.ones_like(context))
    # every non-empty bin holds its upper border, so low == hi means all its rows equal hi
    return torch.where((low == hi) & (counts >= 2), hi, lo), hi


def quantile_levels(num_quantiles: int, device=None) -> Tensor:
    """The levels of the quantile outputs, linspace(0, 1, Q + 2)[1:-1] in float32 (i / 1000 for Q = 999)."""
    return torch.linspace(0.0, 1.0, num_quantiles + 2, device=device, dtype=torch.float32)[1:-1]


def bin_quantiles(probs: Tensor, y_context: Tensor, num_bins: int, levels: Tensor) -> Tensor:
    """Quantiles (B, M, L) float32 at the levels (L,) of the bar distributions probs (B, M, num_bins) on the spans
    of y_context (B, n) (bin_spans, the comment of this section). probs renormalized; per level the first bin whose
    cumulative mass reaches it, linear inside the span (a zero-width span, anywhere, is a point mass), clamped to the
    span. Sorted along L and inside [context min, context max]; NaN for a row whose probabilities are not all
    finite. Vectorized: cumsum, searchsorted, gather. Computed in float64 (a bin of small mass divides the float32
    rounding of the cumulative sum by that mass), returned in float32; the rounding to float32 keeps the order and
    the bounds (float32 values)."""
    with torch.autocast(probs.device.type, enabled=False):
        bad = ~torch.isfinite(probs).all(-1, keepdim=True)  # (B, M, 1)
        p = probs.double()
        p = p / p.sum(-1, keepdim=True).clamp_min(torch.finfo(torch.float64).tiny)
        cum = p.cumsum(-1)
        before = torch.cat([torch.zeros_like(cum[..., :1]), cum[..., :-1]], -1)
        b, m, k = p.shape
        level = levels.to(device=p.device, dtype=torch.float64).expand(b, m, -1).contiguous()
        idx = torch.searchsorted(cum.contiguous(), level, right=False).clamp_(max=k - 1)
        mass = p.gather(-1, idx)
        frac = torch.where(mass > 0, (level - before.gather(-1, idx)) / mass.clamp_min(1e-300), 0.0).clamp(0.0, 1.0)
        lo, hi = (e.double() for e in bin_spans(y_context, num_bins))
        lo = lo[:, None, :].expand(b, m, k).gather(-1, idx)
        hi = hi[:, None, :].expand(b, m, k).gather(-1, idx)
        values = torch.minimum(torch.maximum(lo + frac * (hi - lo), lo), hi).float()
        return values.masked_fill(bad, math.nan)


def quantile_mean(quantiles: Tensor) -> Tensor:
    """(..., Q) predicted quantiles -> (...) their mean: the mean of the predicted distribution. The quantiles are
    sorted first (a fix for crossing quantiles)."""
    return torch.sort(quantiles, dim=-1).values.mean(dim=-1)


# --- row embedding ---
# Cells to embeddings, the context labels added to the context rows, then pairs of a column block and a row block.
# Based on sdm/models/kumo/tabular/row_embedding.py::RowEmbedding, with a label layer per task.


def checkpointed(function, *args: Any) -> Any:
    """function(*args) through torch.utils.checkpoint (non-reentrant): its activations are recomputed in the
    backward pass instead of kept. The recomputation runs under the attention backends of the forward pass
    (sdpa_context of the device of args[0])."""
    device = args[0].device
    return checkpoint(function, *args, use_reentrant=False,
                      context_fn=lambda: (nullcontext(), sdpa_context(device)))


class RowEmbedding(nn.Module):
    """`forward(x [*B, R, C], y [*B, c], categorical_mask [*B, C]) -> [*B, R, K * D]`; the first c rows are the
    context rows and y their labels. `num_embedding_layers` pairs of a column block (induced attention over the rows
    of each feature group: every row attends to the context rows) and a row block (attention over the feature groups
    of a row and K readout tokens, with rotary positions and a gated log query scaling). The output is the K readout
    tokens of each row, normalized and flattened.
    Labels: class ids (int64) go through `y_emb` (`OneHotLinear(num_classes, D)`), regression targets (floating)
    through `y_lin` (`Linear(1, D)` without bias). `checkpointing=True` runs each column / row block pair through
    `checkpointed`."""

    def __init__(self, cfg: TabVDV0p3bConfig, *, device=None, dtype=None) -> None:
        super().__init__()
        kw = {"device": device, "dtype": dtype}
        D, H = cfg.cell_channels, cfg.num_embedding_heads
        self.channels = D
        self.cell_embedding = CellEmbedding(D, cfg.group_size, cfg.num_frequencies, **kw)
        self.y_emb = OneHotLinear(cfg.num_classes, D, **kw)
        self.readout_token = nn.Parameter(torch.empty(cfg.num_readout_tokens, D, **kw))
        # one object shared by every row block (a local: not a state-dict entry of its own)
        rope = RotaryEmbedding(D // H, theta=ROPE_THETA, **kw)
        self.col_blocks = nn.ModuleList(
            InducedBlock(D, cfg.num_inducing_points, inducing_block=QKNormBlock(D, H, LogScale(H, **kw), **kw),
                         output_block=QKNormBlock(D, H, None, **kw), **kw)
            for _ in range(cfg.num_embedding_layers))
        self.row_blocks = nn.ModuleList(
            QKNormBlock(D, H, GatedLogScale(D // H, H, GATE_CHANNELS, **kw), rope=rope, **kw)
            for _ in range(cfg.num_embedding_layers))
        self.norm = nn.RMSNorm(D, **kw)
        self.y_lin = nn.Linear(1, D, bias=False, **kw)

    def embed_labels(self, y: Tensor) -> Tensor:
        """`[*B, c, D]`: class ids (int64) through `y_emb`, regression targets (floating) through `y_lin`."""
        if y.is_floating_point():
            return self.y_lin(y.unsqueeze(-1))
        return self.y_emb(y)

    def forward(self, x: Tensor, y: Tensor, categorical_mask: Tensor, checkpointing: bool = False) -> Tensor:
        *B, R, C = x.size()
        R_train = y.size(-1)

        x = self.cell_embedding(x, categorical_mask, context_size=R_train)  # [*B, R, C, D]
        y_emb = self.embed_labels(y).unsqueeze(-2)  # [*B, R_train, 1, D]
        x[..., :R_train, :, :] += y_emb.to(x.dtype)

        for i in range(len(self.row_blocks)):
            if checkpointing:
                x = checkpointed(self.block_pair, x, i, R_train)
            else:
                x = self.block_pair(x, i, R_train)
        return self.norm(x).flatten(-2)

    def block_pair(self, x: Tensor, i: int, R_train: int) -> Tensor:
        """Column / row block pair i: `[*B, R, C, D]` (i = 0, the cell embeddings) or `[*B, R, K + C, D]` (the
        readout tokens first) -> `[*B, R, K + C, D]`, or `[*B, R, K, D]` after the last pair."""
        *B, R, _, D = x.size()
        K = self.readout_token.size(-2)
        col_block, row_block = self.col_blocks[i], self.row_blocks[i]
        last = len(self.row_blocks) - 1
        if i > 0:
            readout_token, x = x.split([K, x.size(-2) - K], dim=-2)
            readout_token = readout_token.clone()
        else:
            readout_token = self.readout_token
            readout_token = readout_token.view(*(1,) * len(B), 1, K, D)
            readout_token = readout_token.expand(*B, R, K, D)
        x = x.transpose(-2, -3)  # [*B, C, R, D]
        x = col_block(x, x[..., :R_train, :])
        x = torch.cat([readout_token.to(x.dtype), x.transpose(-2, -3)], dim=-2)  # [*B, R, K + C, D]
        return row_block(x[..., :K, :] if i == last else x, x)


# --- ICL block ---
# The in-context learning block: layers in which every row attends to the labeled context rows, an RMS norm and the
# read-out of both tasks. Based on the trunk of sdm/models/kumo/tabular/icl.py::ICLBlock; the last layer computes the
# context rows too, and upstream's two-layer head is replaced by the read-out.


class ICLBlock(nn.Module):
    """`forward(x [B, R, C], y [B, c], task) -> [B, R - c, num_classes]` class logits (task "classification", y
    int64 class ids) or `[B, R - c, num_quantiles]` quantiles (task "regression", y float targets); the first c
    rows are the context rows. The block adds the label embeddings to `x` in place. `logits=True`: for regression the
    logits of the bin distribution, `[B, R - c, NUM_BINS]`, in place of the quantiles. `checkpointing=True` runs
    each layer through `checkpointed`.

    Queries and keys of the read-out are projected once in float32 with autocast off; the query rows are read out
    in chunks of at most `READOUT_BYTES`. Labels: class ids (int64) go through `y_emb` (`OneHotLinear(num_classes,
    C)`), regression targets (floating) through `y_lin` (`Linear(1, C)` without bias)."""

    def __init__(self, cfg: TabVDV0p3bConfig, *, device=None, dtype=None) -> None:
        super().__init__()
        kw = {"device": device, "dtype": dtype}
        C, H = cfg.icl_channels, cfg.num_icl_heads
        self.num_classes = cfg.num_classes
        self.num_quantiles = cfg.num_quantiles
        self.y_emb = OneHotLinear(cfg.num_classes, C, **kw)
        self.layers = nn.ModuleList(QKNormBlock(C, H, LogScale(H, **kw), **kw) for _ in range(cfg.num_icl_layers))
        self.norm = nn.RMSNorm(C, **kw)
        self.head = AttentionReadout(C, READOUT_HEADS, READOUT_HEAD_DIM, **kw)
        self.y_lin = nn.Linear(1, C, bias=False, **kw)

    def embed_labels(self, y: Tensor) -> Tensor:
        """`[B, c, C]`: class ids (int64) through `y_emb`, regression targets (floating) through `y_lin`."""
        if y.is_floating_point():
            return self.y_lin(y.unsqueeze(-1))
        return self.y_emb(y)

    def forward(self, x: Tensor, y: Tensor, task: str, *, logits: bool = False, checkpointing: bool = False) -> Tensor:
        R_train = y.size(-1)
        x[..., :R_train, :] += self.embed_labels(y).to(x.dtype)
        for layer in self.layers:
            if checkpointing:
                x = checkpointed(layer, x, x[..., :R_train, :])
            else:
                x = layer(x, x[..., :R_train, :])
        return self.read_out(self.norm(x), y, task, logits=logits)

    def query_chunk(self, tables: int, context_rows: int) -> int:
        """Query rows per chunk for `tables` tables of `context_rows` context rows: READOUT_BYTES over the bytes one
        query row of every table takes, estimated as its context rows times (two float32 tensors over the heads,
        the scores and their softmax, plus PAIR_BYTES for the rest); at least 1."""
        per_row = max(tables * context_rows, 1) * (2 * 4 * READOUT_HEADS + PAIR_BYTES)
        return max(1, READOUT_BYTES // per_row)

    def read_out(self, h: Tensor, y: Tensor, task: str, *, logits: bool = False) -> Tensor:
        """Every row normed, h (B, R, C), and the context labels y (B, n) -> the output of the query rows,
        (B, R - n, ...): W_Q and W_K applied once, then the attention and what follows it on chunks of query
        rows. `logits=True`: the logits of the bin distribution for regression too."""
        n = y.shape[1]
        with torch.autocast(h.device.type, enabled=False):
            h, y_train = h.float(), y.float()
            q, k = self.head.queries(h[:, n:]), self.head.keys(h[:, :n])
            if task == "classification":
                values, num_values = y_train.long(), self.num_classes
            else:
                values, num_values = target_bins(y_train, y_train, NUM_BINS), NUM_BINS
            step = self.query_chunk(h.shape[0], n)
            parts = []
            for s in range(0, max(q.shape[1], 1), step):  # one (empty) chunk when there is no query row
                probs = readout_probs(self.head.attend(q[:, s:s + step], k), values, num_values)
                if task == "classification" or logits:
                    parts.append(readout_logits(probs))
                else:
                    levels = quantile_levels(self.num_quantiles, probs.device)
                    parts.append(bin_quantiles(probs, y_train, NUM_BINS, levels))
            return parts[0] if len(parts) == 1 else torch.cat(parts, 1)


# --- config ---
# The sizes of the network: the `network` object of a weights header. The size fields carry the constructor
# argument names of sdm/models/kumo/tabular/model.py::_KumoTabular.


@dataclass(frozen=True)
class TabVDV0p3bConfig:
    """The sizes of the network. Every field is a positive integer."""

    num_classes: int  # class logits: the most classes a table may have
    num_quantiles: int  # quantiles of a regression prediction
    cell_channels: int  # width D of the cell embeddings and the row embedding
    num_embedding_layers: int  # column / row block pairs of the row embedding
    num_embedding_heads: int
    num_inducing_points: int  # of each column block (induced attention)
    group_size: int  # cells per feature group of the cell embedding
    num_frequencies: int  # Fourier frequencies per group member
    num_readout_tokens: int  # K: the row representation is K * D wide
    icl_channels: int  # width of the in-context learning block
    num_icl_layers: int
    num_icl_heads: int

    def __post_init__(self) -> None:
        for f in dataclasses.fields(self):
            value = getattr(self, f.name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{f.name} must be an integer >= 1, got {value!r}")
        for name in ("num_embedding_layers", "num_icl_layers"):
            if getattr(self, name) > MAX_LAYERS:
                raise ValueError(f"{name} must be at most {MAX_LAYERS}, got {getattr(self, name)}")
        if self.cell_channels % self.num_embedding_heads != 0:
            raise ValueError(f"cell_channels ({self.cell_channels}) must be divisible by num_embedding_heads "
                             f"({self.num_embedding_heads})")
        if (self.cell_channels // self.num_embedding_heads) % 2 != 0:
            raise ValueError(f"cell_channels // num_embedding_heads ({self.cell_channels // self.num_embedding_heads})"
                             " must be even (rotary embedding)")
        if self.icl_channels % self.num_icl_heads != 0:
            raise ValueError(f"icl_channels ({self.icl_channels}) must be divisible by num_icl_heads "
                             f"({self.num_icl_heads})")

    @classmethod
    def from_dict(cls, d: Any) -> TabVDV0p3bConfig:
        """Strict: anything but an object with exactly the fields raises ValueError naming the difference."""
        if not isinstance(d, dict):
            raise ValueError(f"the network sizes must be a JSON object, got {d!r}")
        names = [f.name for f in dataclasses.fields(cls)]
        unknown = sorted(k for k in d if k not in names)
        missing = [k for k in names if k not in d]
        if unknown or missing:
            raise ValueError(f"network fields: unknown {unknown}, missing {missing}")
        return cls(**{k: d[k] for k in names})


Config = TabVDV0p3bConfig


# --- network ---
# The network of both tasks and the feature standardization. Based on sdm/models/kumo/tabular/model.py::_KumoTabular
# and (standardize_features) train/kumo/tabular/loader.py::_standardize_features of structured-data-models.


class TabVDV0p3b(nn.Module):
    """`forward(x [B, R, C] float, y [B, c], categorical_mask [B, C] bool, task) -> [B, R - c, outputs]`: the first
    c rows are the context rows; y holds their int64 class ids (task "classification": class logits) or their
    float32 targets (task "regression": quantiles, or with `logits=True` the logits of the bin distribution).

    A row embedding turns each row into K readout tokens of `cell_channels` (flattened to `K * cell_channels`),
    `row_project` maps them to `icl_channels` (identity when the widths agree), and the in-context learning block
    predicts the query rows from the labeled context rows. `gradient_checkpointing` (default False): with gradients
    enabled, every column / row block pair and every ICL layer runs through `checkpointed`; with gradients disabled
    the plain path runs."""

    def __init__(self, cfg: TabVDV0p3bConfig, *, device=None, dtype=None) -> None:
        super().__init__()
        kw = {"device": device, "dtype": dtype}
        self.cfg = cfg
        self.gradient_checkpointing = False
        self.row_embedding = RowEmbedding(cfg, **kw)
        width = cfg.cell_channels * cfg.num_readout_tokens
        if width != cfg.icl_channels:
            self.row_project = nn.Linear(width, cfg.icl_channels, **kw)
        else:
            self.row_project = nn.Identity()
        self.icl_block = ICLBlock(cfg, **kw)

    def forward(self, x: Tensor, y: Tensor, categorical_mask: Tensor, task: str, *, logits: bool = False) -> Tensor:
        checkpointing = self.gradient_checkpointing and torch.is_grad_enabled()
        x = self.row_embedding(x, y, categorical_mask, checkpointing=checkpointing)
        x = self.row_project(x)
        return self.icl_block(x, y, task, logits=logits, checkpointing=checkpointing)


def standardize_features(x: Tensor, context_size: int) -> Tensor:
    """Every column standardized on the context rows in float64 (NaN-aware mean and population variance, eps 1e-6),
    clamped to +-100, back in x's dtype. NaN stays NaN, an infinite cell becomes +-100."""
    values = x.double()
    context = values[..., :context_size, :]
    context = context.masked_fill(~context.isfinite(), torch.nan)
    mean = context.nanmean(dim=-2, keepdim=True).nan_to_num(nan=0.0)
    var = (context - mean).square().nanmean(dim=-2, keepdim=True)
    scale = var.nan_to_num(nan=0.0).sqrt() + 1e-6
    return ((values - mean) / scale).clamp(-100.0, 100.0).to(x.dtype)


def sdpa_context(device: torch.device) -> AbstractContextManager:
    """The attention backends of a call: nothing off CUDA; on CUDA flash, efficient and math, no cuDNN attention
    (whose plan cache was seen to grow host memory with every new table shape under bf16). Entered per call, so the
    choice holds for this network only."""
    if device.type != "cuda":
        return nullcontext()
    from torch.nn.attention import SDPBackend, sdpa_kernel

    return sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH])


# --- model interface ---
# One task of the network behind the model interface that the estimators and the fine-tuning code call.


class TabVDV0p3bModel(nn.Module):
    """One task of the network behind the model interface: value checks, the label dtype and the feature
    standardization (exactly once) around `self.net`. The network is the only submodule, so the state dict is
    "net." + the network's names.

    Attributes: `task`, `num_outputs` (class logits or quantiles per query row), `num_bins` (the bins of the
    regression read-out), `architecture` (NAME), `config` (the TabVDV0p3bConfig) and `gradient_checkpointing`
    (default False; the flag of the network).

    NaN cells and the categorical mask go to the network, which has its own missing-value and categorical paths.
    Features are standardized here (standardize_features) unless the caller says they are (`standardized=True`,
    the inference recipe). Regression targets are never touched here."""

    def __init__(self, net: TabVDV0p3b, task: str) -> None:
        super().__init__()
        if task not in TASKS:
            raise ValueError(f"task must be one of {TASKS}, got {task!r}")
        self.net = net
        self.task = task
        self.num_outputs = net.cfg.num_classes if task == "classification" else net.cfg.num_quantiles
        self.num_bins = NUM_BINS
        self.architecture = NAME
        self.config = net.cfg

    @property
    def gradient_checkpointing(self) -> bool:
        return self.net.gradient_checkpointing

    @gradient_checkpointing.setter
    def gradient_checkpointing(self, value: bool) -> None:
        self.net.gradient_checkpointing = bool(value)

    def context_targets(self, y_context: Tensor, c: int) -> Tensor:
        """y_context[:, :c] checked and in the network's dtype: int64 class ids in [0, num_outputs), or float32
        finite regression targets."""
        y = y_context[:, :c]
        if y.shape[1] != c:
            raise ValueError(f"y_context has {y.shape[1]} targets, context_size is {c}")
        if self.task == "regression":
            if not bool(torch.isfinite(y).all()):
                raise ValueError("y_context has non-finite regression targets")
            return y.float()
        if y.is_floating_point():
            if not bool((torch.isfinite(y) & (y >= 0) & (y == y.floor())).all()):
                raise ValueError("class ids are 0, 1, ...; y_context has negative, fractional or non-finite labels")
        elif not bool((y >= 0).all()):
            raise ValueError("class ids are 0, 1, ...; y_context has negative labels")
        k = self.num_outputs
        if int(y.max()) >= k:
            raise ValueError(f"at most {k} classes (class ids 0..{k - 1}), got class id {int(y.max())}")
        return y.long()

    def forward(self, src: tuple[Tensor, Tensor], context_size: int, *, cat_mask: Tensor | None = None,
                standardized: bool = False, output: str | None = None) -> Tensor:
        """(B, R - c, K) float32. `output=None` (prediction): class logits or quantiles. `output="logits"`
        (training): class logits for classification, the logits of the bin distribution over `num_bins` bins for
        regression."""
        if output not in (None, "logits"):
            raise ValueError(f"output must be None or 'logits', got {output!r}")
        x, y_context = src
        b, rows, cols = x.shape
        c = int(context_size)
        if b < 1 or cols < 1:
            raise ValueError(f"x must hold at least one table and one feature column, got shape {tuple(x.shape)}")
        if not 1 <= c <= rows:
            raise ValueError(f"context_size must lie in [1, {rows}] (the rows of x), got {c}")
        y = self.context_targets(y_context, c)
        if cat_mask is None:
            mask = torch.zeros(b, cols, dtype=torch.bool, device=x.device)
        else:
            mask = cat_mask.to(x.device, torch.bool).expand(b, cols)
        x = x.float()
        if not standardized:
            with torch.no_grad(), torch.autocast(x.device.type, enabled=False):
                x = standardize_features(x, c)
        with sdpa_context(x.device):
            return self.net(x, y, mask, self.task, logits=output == "logits").float()

    def bin_targets(self, y_context: Tensor, y: Tensor) -> Tensor:
        """(B, Q) int64: the bin of each value y (B, Q) on the table's bins of its context targets y_context (B, c),
        target_bins over `num_bins` bins. The regression training loss is the cross-entropy of
        `forward(..., output="logits")` against `bin_targets(y_context, y_query)`."""
        return target_bins(y_context, y, self.num_bins)


# --- module contract ---


def parse_config(network: Any) -> TabVDV0p3bConfig:
    """The `network` object of a weights header as the config; strict: ValueError naming unknown or missing fields
    or bad values."""
    return TabVDV0p3bConfig.from_dict(network)


def get_architecture(config: TabVDV0p3bConfig, task: str, device=None) -> TabVDV0p3bModel:
    """The model of one task with its tensors on `device`, not initialized."""
    return TabVDV0p3bModel(TabVDV0p3b(config, device=device), task)
