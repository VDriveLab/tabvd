"""TabVD v1.0: the network of TabVD-Small-v1.0 (architecture "tabvd_v1_0").

Copyright (c) 2026 VDrive Lab. Licensed under the Apache License, Version 2.0.

One network serves two tasks, classification and regression, on tables given in context: a row embedding turns
each row into K readout tokens (cells become Fourier embeddings with a missing-value path, the context labels are
added to the context rows and the neighbour statistics to every cell: how the labels of the context rows with a
similar value in the cell's column differ from the context mean; then pairs of a column block of induced attention
over the rows and a row block of attention over the feature groups), a projection maps them to the width of the
in-context learning block, whose layers let every row attend to the labeled context rows, and an attention read-out
over the context rows gives class logits or, over bins of the context targets, the quantiles of a bar distribution.
It is the network of TabVD v0.3b with the neighbour statistics added.

The sections of the file, in order: constants; query scaling (LogScale, GatedLogScale); rotary embedding
(RotaryEmbedding, RotaryRMSNorm); attention blocks (scaled_dot_product, Attention, QKNormBlock, InducedBlock); cell
embedding (FourierCellEmbedding, CellEmbedding); label layer (OneHotLinear); read-out, bins and quantiles
(AttentionReadout, readout_probs, readout_logits, bin_borders, target_bins, bin_edges, bin_spans, quantile_levels,
bin_quantiles, quantile_mean); neighbour statistics (neighbour_context, neighbour_lookup, neighbour_windows); row
embedding (RowEmbedding); ICL block (ICLBlock); config (TabVDV1p0Config); network (TabVDV1p0, feature_stats,
standardize_features, sdpa_context); inference path (ContextCache, infer); model interface (TabVDV1p0Model); the
module contract (parse_config, get_architecture). The modules are built without an initialization of their own: the
weights always come from a weights file.

Two paths compute the same network. The modules' `forward` is the reference: batched, differentiable, what
training and fine-tuning run. The inference path (`infer`, behind `TabVDV1p0Model.encode` and `.query`) is written
for the speed of predictions: one table, no gradients, the context rows encoded once into a ContextCache and any
number of query rows read against it. It uses the same parameters and agrees with the reference up to rounding.

A released architecture file is never edited: a later model generation is a new file next to this one, and this
file imports nothing from the package.

TabVD's own: the single trunk for two tasks, the label layer per task, the neighbour statistics of the row
embedding, the attention read-out over class ids and over bins of the context targets, the bin and quantile maths,
the model interface.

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

Modifications: only what a prediction computes is kept (no optional attention backends, padded layouts,
grouped-query variant or initialization; the context cache and the buffers of the inference path are TabVD's own);
one trunk serves both tasks; the output head is replaced by the attention read-out.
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

NAME = "tabvd_v1_0"  # the key in tabvd.architectures.ARCHITECTURES and the "architecture" of a weights header
TASKS = ("classification", "regression")
MAX_LAYERS = 1024  # far above any released size; bounds the time a wrong header costs before it is refused

MLP_RATIO = 2  # hidden width of the block's MLP, in channels
QK_NORM_EPS = 1e-6  # eps of the per-head RMS norms of query and key
SDPA_BATCH_LIMIT = 65_535  # CUDA attention kernels accept at most this many batch entries per call

GATE_CHANNELS = 64  # hidden width of the gate of the row blocks' query scaling
ROPE_THETA = 100_000  # base of the rotary embedding of the row blocks

# the two windows of the neighbour statistics, each (factor, power, least): the half-width in ranks is
# max(least, factor * n ** power) for a column of n observed context cells, so sqrt(n) a side, and 4 rows a side
STATS_WINDOWS = ((1.0, 0.5, 4.0), (0.0, 1.0, 4.0))
STATS_SHRINK = 4.0  # a window of n cells counts as n / (n + STATS_SHRINK)
NEIGHBOUR_MATMUL_ROWS = 1024  # contexts up to this length sum by a matrix product, longer ones by a cumulative sum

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
    """`FourierCellEmbedding` with the missing-value path; the context rows give the imputation means. NaN cells
    are imputed with the NaN-ignoring mean of the context rows (0 where a column has no observed context cell), and
    `nan_lin` of the group's missing-value indicators is added after the projection."""

    def __init__(self, channels: int, group_size: int, num_frequencies: int, device=None, dtype=None) -> None:
        super().__init__(channels=channels, group_size=group_size, num_frequencies=num_frequencies, device=device,
                         dtype=dtype)
        self.nan_lin = nn.Linear(group_size, channels, bias=False, device=device, dtype=dtype)

    def impute_mean(self, context: Tensor) -> Tensor:
        """`[*B, 1, C]`: the NaN-ignoring mean of every column of the context rows `[*B, c, C]`, 0 for a column
        without an observed cell."""
        mean = context.nanmean(dim=-2, keepdim=True)
        return mean.masked_fill(mean.isnan(), 0.0)

    def forward(self, x: Tensor, categorical_mask: Tensor, *, context_size: int | None = None,
                impute_mean: Tensor | None = None) -> Tensor:
        """The imputation means are those of the first `context_size` rows, or `impute_mean` (of a context that is
        not among the rows of x)."""
        missing = x.isnan()
        if impute_mean is None:
            impute_mean = self.impute_mean(x[..., :context_size, :])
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


# --- neighbour statistics ---
# For each cell, the mean label of the context rows next to it in its own column, without the row's own label, minus
# the mean label of the context, in the two windows of STATS_WINDOWS. RowEmbedding shrinks, embeds and adds them.


@dataclass
class NeighbourContext:
    """The context side of the neighbour statistics of a table: per column the observed context cells in order
    (`ordered` [*B, C, R_train], the missing ones last as +inf), their number (`count` [*B, C, 1]), the running sums
    of the labels in that order (`cum` [*B, C, K, R_train + 1]) and the mean label of the context (`prior`
    [*B, K])."""

    ordered: Tensor
    count: Tensor
    cum: Tensor
    prior: Tensor


def neighbour_context(context: Tensor, labels: Tensor) -> NeighbourContext:
    """context [*B, C, R_train] float32 (the context cells, one row per column, NaN = missing) and labels
    [*B, K, R_train] float32 (one-hot rows, or the target with K = 1) -> what neighbour_lookup reads."""
    *B, C, R_train = context.shape
    K = labels.size(-2)
    observed = ~context.isnan()  # [*B, C, R_train]
    count = observed.sum(-1, keepdim=True)  # [*B, C, 1]
    ordered, order = context.masked_fill(~observed, torch.inf).sort(-1)
    by_value = labels.unsqueeze(-3).expand(*B, C, K, R_train).gather(
        -1, order.unsqueeze(-2).expand(*B, C, K, R_train))
    # cum[..., t]: the sum of the first t labels in the order of the column's values. The two branches round
    # differently, so each context length keeps the one the weights were trained and evaluated with.
    if R_train <= NEIGHBOUR_MATMUL_ROWS:
        # a product with a triangular matrix, in float32 (the sums are counts, bf16 would round them)
        before = torch.ones(R_train, R_train + 1, device=context.device).triu(1)  # [s, t]: 1 where s < t
        with torch.autocast(context.device.type, enabled=False):
            cum = by_value @ before  # [*B, C, K, R_train + 1]
    else:
        cum = F.pad(by_value.cumsum(-1), (1, 0))
    # the divisor is a tensor, not a number: CUDA multiplies by the reciprocal of a number, which rounds differently
    prior = labels.sum(-1) / torch.full((*B, 1), R_train, device=context.device)  # [*B, K]
    return NeighbourContext(ordered, count, cum, prior)


def neighbour_lookup(state: NeighbourContext, values: Tensor, categorical: Tensor, own: Tensor | None = None,
                     own_labels: Tensor | None = None) -> tuple[list[Tensor], list[Tensor]]:
    """The windows of the cells values [*B, C, R] float32 (one row per column, NaN = missing) in the context of
    `state`; categorical [*B, C, 1] bool. own [*B, C, R] bool marks the cells that are context cells themselves and
    own_labels [*B, C, K, R] holds their labels (0 elsewhere): such a cell does not count in its own window. None
    for rows outside the context. -> (lifts, counts), one entry per window of STATS_WINDOWS: lift [*B, C, K, R] and
    count [*B, C, R], float32."""
    ordered, count, cum, prior = state.ordered, state.count, state.cum, state.prior
    *B, C, R = values.shape
    K = cum.size(-2)
    cells = values.nan_to_num(nan=0.0)
    below = torch.searchsorted(ordered, cells, right=False).clamp(max=count)  # [*B, C, R]
    upto = torch.searchsorted(ordered, cells, right=True).clamp(max=count)
    mid = (below + upto).float() * 0.5
    last = ordered.size(-1) - 1
    present = ~values.isnan() & (count > 0)
    lifts, counts = [], []
    for factor, power, least in STATS_WINDOWS:
        half = (count.float() ** power * factor).clamp(min=least)
        lo = torch.minimum(below, (mid - half).floor().clamp(min=0).long())
        hi = torch.maximum(upto, torch.minimum((mid + half).ceil().long(), count))
        # widen both ends to whole groups of equal values: the window does not depend on the order of ties
        lo = torch.searchsorted(ordered, ordered.gather(-1, lo.clamp(max=last)), right=False).clamp(max=count)
        hi = torch.searchsorted(ordered, ordered.gather(-1, (hi - 1).clamp(min=0)), right=True).clamp(max=count)
        lo, hi = torch.where(categorical, below, lo), torch.where(categorical, upto, hi)
        total = (cum.gather(-1, hi.unsqueeze(-2).expand(*B, C, K, R))
                 - cum.gather(-1, lo.unsqueeze(-2).expand(*B, C, K, R)))  # [*B, C, K, R]
        n = (hi - lo).float()
        if own is not None:
            total = total - own_labels
            n = n - own.float()
        n = n * present
        lifts.append((total / n.clamp(min=1).unsqueeze(-2) - prior[..., None, :, None]) * (n > 0).unsqueeze(-2))
        counts.append(n)
    return lifts, counts


def neighbour_windows(x: Tensor, labels: Tensor, categorical_mask: Tensor) -> tuple[list[Tensor], list[Tensor]]:
    """x [*B, R, C] (NaN = missing), labels [*B, R_train, K] of the first R_train rows, the context rows (one-hot
    rows, or the target with K = 1), categorical_mask [*B, C] -> (lifts, counts), one entry per window of
    STATS_WINDOWS: lift [*B, R, C, K] float32 and count [*B, R, C] float32.

    A window of a cell is the observed context cells of its column whose rank lies within the half-width
    max(least, factor * n ** power) of the cell's mid-rank (n: the column's observed context cells), widened to
    every context cell equal to a cell at either end of the window (so it does not depend on the order of ties); for
    a categorical column it is the context cells equal to the cell, whatever the window. count is the number of
    cells in the window without the row's own, lift the mean label over them minus the mean label of the context
    rows (0 for an empty window and for a missing cell). neighbour_context holds the context side and
    neighbour_lookup the windows of any rows; this is the two for a table whose first rows are the context."""
    *B, R, C = x.shape
    R_train = labels.size(-2)
    values = x.float().transpose(-1, -2).contiguous()  # [*B, C, R]
    labels = labels.float().transpose(-1, -2)  # [*B, K, R_train]: sums run along the last dim
    context = values[..., :R_train]
    state = neighbour_context(context, labels)
    own = F.pad(~context.isnan(), (0, R - R_train))  # [*B, C, R]: the cell is one of its own window
    own_labels = F.pad(labels, (0, R - R_train)).unsqueeze(-3) * own.unsqueeze(-2)  # [*B, C, K, R]
    categorical = categorical_mask.expand(*B, C).unsqueeze(-1)  # [*B, C, 1]
    lifts, counts = neighbour_lookup(state, values, categorical, own, own_labels)
    return ([lift.permute(*range(len(B)), -1, -3, -2) for lift in lifts],  # [*B, R, C, K]
            [n.transpose(-1, -2) for n in counts])


# --- row embedding ---
# Cells to embeddings, the context labels added to the context rows and the neighbour statistics to every cell, then
# pairs of a column block and a row block. Based on sdm/models/kumo/tabular/row_embedding.py::RowEmbedding, with a
# label layer per task and the neighbour statistics.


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
    `checkpointed`.
    Neighbour statistics (`neighbour_channel`): the lifts of `neighbour_windows`, shrunk by n / (n + STATS_SHRINK),
    are embedded through the same label layer and added to the cell embeddings through one linear layer without bias
    per window (`nl_lin`, `nl_lin2`)."""

    def __init__(self, cfg: TabVDV1p0Config, *, device=None, dtype=None) -> None:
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
        self.nl_lin = nn.Linear(D, D, bias=False, **kw)
        self.nl_lin2 = nn.Linear(D, D, bias=False, **kw)

    def embed_labels(self, y: Tensor) -> Tensor:
        """`[*B, c, D]`: class ids (int64) through `y_emb`, regression targets (floating) through `y_lin`."""
        if y.is_floating_point():
            return self.y_lin(y.unsqueeze(-1))
        return self.y_emb(y)

    def neighbour_channel(self, x: Tensor, y: Tensor, categorical_mask: Tensor) -> Tensor:
        """`[*B, R, C, D]`: the neighbour statistics of the raw cells x `[*B, R, C]` given the context labels y
        `[*B, c]`, embedded. The statistics carry no gradient; the label layers, `nl_lin` and `nl_lin2` do."""
        by_class = self.y_emb.weight.t()  # [num_classes, D]
        with torch.no_grad():
            if y.is_floating_point():
                labels = y.unsqueeze(-1)
            else:
                labels = F.one_hot(y, by_class.size(0))
            lifts, counts = neighbour_windows(x, labels, categorical_mask)
            trust = [n / (n + STATS_SHRINK) for n in counts]  # [*B, R, C] each
            lifts = [lift * t.unsqueeze(-1) for lift, t in zip(lifts, trust)]
        dtype = self.nl_lin.weight.dtype
        out = 0.0
        for lin, lift in zip((self.nl_lin, self.nl_lin2), lifts, strict=True):
            embedded = self.y_lin(lift.to(dtype)) if y.is_floating_point() else lift.to(by_class.dtype) @ by_class
            out = out + lin(embedded)
        return out

    def forward(self, x: Tensor, y: Tensor, categorical_mask: Tensor, checkpointing: bool = False) -> Tensor:
        *B, R, C = x.size()
        R_train = y.size(-1)

        raw = x
        x = self.cell_embedding(x, categorical_mask, context_size=R_train)  # [*B, R, C, D]
        y_emb = self.embed_labels(y).unsqueeze(-2)  # [*B, R_train, 1, D]
        x[..., :R_train, :, :] += y_emb.to(x.dtype)
        x = x + self.neighbour_channel(raw, y, categorical_mask).to(x.dtype)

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

    def __init__(self, cfg: TabVDV1p0Config, *, device=None, dtype=None) -> None:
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
class TabVDV1p0Config:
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
    def from_dict(cls, d: Any) -> TabVDV1p0Config:
        """Strict: anything but an object with exactly the fields raises ValueError naming the difference."""
        if not isinstance(d, dict):
            raise ValueError(f"the network sizes must be a JSON object, got {d!r}")
        names = [f.name for f in dataclasses.fields(cls)]
        unknown = sorted(k for k in d if k not in names)
        missing = [k for k in names if k not in d]
        if unknown or missing:
            raise ValueError(f"network fields: unknown {unknown}, missing {missing}")
        return cls(**{k: d[k] for k in names})


Config = TabVDV1p0Config


# --- network ---
# The network of both tasks and the feature standardization. Based on sdm/models/kumo/tabular/model.py::_KumoTabular
# and (standardize_features) train/kumo/tabular/loader.py::_standardize_features of structured-data-models.


class TabVDV1p0(nn.Module):
    """`forward(x [B, R, C] float, y [B, c], categorical_mask [B, C] bool, task) -> [B, R - c, outputs]`: the first
    c rows are the context rows; y holds their int64 class ids (task "classification": class logits) or their
    float32 targets (task "regression": quantiles, or with `logits=True` the logits of the bin distribution).

    A row embedding turns each row into K readout tokens of `cell_channels` (flattened to `K * cell_channels`),
    `row_project` maps them to `icl_channels` (identity when the widths agree), and the in-context learning block
    predicts the query rows from the labeled context rows. `gradient_checkpointing` (default False): with gradients
    enabled, every column / row block pair and every ICL layer runs through `checkpointed`; with gradients disabled
    the plain path runs."""

    def __init__(self, cfg: TabVDV1p0Config, *, device=None, dtype=None) -> None:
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


def feature_stats(context: Tensor) -> tuple[Tensor, Tensor]:
    """(mean, scale), each [..., 1, C] float64, of the columns of the context rows [..., c, C]: the NaN-aware mean
    and the population standard deviation plus 1e-6; infinite cells count as missing."""
    context = context.double()
    context = context.masked_fill(~context.isfinite(), torch.nan)
    mean = context.nanmean(dim=-2, keepdim=True).nan_to_num(nan=0.0)
    var = (context - mean).square().nanmean(dim=-2, keepdim=True)
    return mean, var.nan_to_num(nan=0.0).sqrt() + 1e-6


def apply_feature_stats(x: Tensor, stats: tuple[Tensor, Tensor]) -> Tensor:
    """x standardized by feature_stats' (mean, scale) in float64, clamped to +-100, back in x's dtype. NaN stays
    NaN, an infinite cell becomes +-100."""
    mean, scale = stats
    return ((x.double() - mean) / scale).clamp(-100.0, 100.0).to(x.dtype)


def standardize_features(x: Tensor, context_size: int) -> Tensor:
    """Every column standardized on the context rows in float64 (NaN-aware mean and population variance, eps 1e-6),
    clamped to +-100, back in x's dtype. NaN stays NaN, an infinite cell becomes +-100."""
    return apply_feature_stats(x, feature_stats(x[..., :context_size, :]))


def sdpa_context(device: torch.device) -> AbstractContextManager:
    """The attention backends of a call: nothing off CUDA; on CUDA flash, efficient and math, no cuDNN attention
    (whose plan cache was seen to grow host memory with every new table shape under bf16). Entered per call, so the
    choice holds for this network only."""
    if device.type != "cuda":
        return nullcontext()
    from torch.nn.attention import SDPBackend, sdpa_kernel

    return sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH])


# --- inference path ---
# The network for predictions without gradients: `infer` encodes the context rows once into a ContextCache and reads
# any rows out against it. It computes what the modules' `forward` computes, with the same parameters, for B tables
# of one shape at a time, and differs from `forward` in how the work is laid out:
#
# - Nothing a query row needs from the context depends on a query row: the imputation means, the neighbour
#   statistics' context side, the induced points of every column block, the keys and values of every ICL layer and
#   the keys and values of the read-out. They are the cache; a query row then costs its own tokens only.
# - The row embedding keeps its tokens as [K + C, B, R, D], a slab of rows per column. Both kinds of block read it
#   as a view: a column block as [C * B, R, D] (a column of a table per entry), a row block as [K + C, B * R, D]
#   (the rows of all tables side by side). So the readout tokens are prepended without a copy and every block
#   writes into the same buffer. A row block's rotary embedding is folded into its query and key projections (one
#   weight matrix per column position, `row_weights`), and its query and key/value norms share one normalization.
#   Its gated log scaling `query * log(S) * head_scale * (1 + tanh(gate))` is `query * sigmoid(2 * gate)` with the
#   keys of a head scaled by `2 * log(S) * head_scale`: one pass over the queries, and none over the keys, whose
#   norm takes the scale into its factor.
# - Under bfloat16 autocast torch runs an RMS norm in float32: a cast in, the norm, and a cast out by the next
#   layer, three passes over the cell tensor where one would do. The row embedding's norms over that tensor run in
#   bfloat16 instead (`rms`, torch's fused kernel: one rounding per element). That kernel slows down as the
#   normalized dimension shrinks (2.7 times a pass over the tensor for the 32 channels of a head), so the norms
#   over the channels of a head multiply by a float32 factor per vector into a bfloat16 result (`head_norm`): the
#   product is rounded once per element, as in the kernel, and the result is written in the layout the attention
#   reads. (A factor that is itself rounded to bfloat16 shifts whole attention scores, and tripled the distance to
#   float32 predictions.) Everything of the size of a row or smaller keeps the float32 norm (`rms32`), as does the
#   ICL block's stream of rows; an ICL layer's queries take their norm and log scale as one float32 factor too.
# - A block of the row embedding ends in `x + out_lin(attended)` and `+ mlp(...)`: two matrix products, two biases
#   and two adds, each of the adds a pass over the tokens that costs as much as a product. `fused_tail` gives the
#   products the adds: `addmm_` accumulates into the tokens in place, the output projection's bias is one more
#   input row (the joined heads carry a column of ones) and the MLP's second bias one more hidden unit (a unit
#   that is the same number for every token). The sums are rounded once, after the product.
# - The attention of a row block reads a short sequence per row. For short sequences torch's flash kernel spends
#   its time per sequence, not per token, and the memory-efficient kernel is up to twice as fast
#   (`row_kernel`, EFFICIENT_POSITIONS and EFFICIENT_ROWS).
# - The read-out is one attention call whose values are the one-hot labels, so the (query row, context row) weights
#   are never held in memory. On CUDA under autocast it runs in the autocast dtype like the ICL layers'
#   attention (READOUT_AUTOCAST), and its distributions are normalized again in float32; else in float32. The
#   one-hots are read in slices as wide as a head of the read-out: the width at which torch's attention takes its
#   fastest kernel (28 ms against 52 ms for 32,768 query rows over 100,000 context rows on an L40S; two slices
#   for the 100 bins of regression still beat one call of that width).

FLOAT32_EPS = torch.finfo(torch.float32).eps  # the eps of an RMS norm without one, whatever dtype it runs in
READOUT_ROWS = 32_768  # query rows per read-out call on CUDA, where the attention weights are not materialized
READOUT_WIDTH = 64  # the one-hot values are padded to a multiple of it: the head width of the read-out
# a row block's attention over at most EFFICIENT_POSITIONS tokens per row takes the memory-efficient kernel, for at
# least EFFICIENT_ROWS rows (below, what the kernel saves on the device is less than its call costs on the host)
EFFICIENT_POSITIONS, EFFICIENT_ROWS = 64, 8192
READOUT_AUTOCAST = True  # the read-out's attention in the autocast dtype on CUDA; False: always float32


@dataclass
class ContextCache:
    """What the context rows of B tables of one shape leave for their query rows (`infer`). `stats` is the model
    interface's: the feature standardization of the contexts, None for features that came standardized."""

    task: str
    rows: int  # the context rows of every table
    y: Tensor  # [B, rows] the labels as the network takes them
    mask: Tensor  # [B, C] bool, the categorical columns
    impute_mean: Tensor  # [B, 1, C]
    neighbours: NeighbourContext
    induced: list[tuple[Tensor, Tensor]]  # per column block the keys and values of its induced points [C * B, H, M, d]
    row_weights: list[tuple[Tensor, ...]]  # per row block its projections for the table's columns (`row_weights`)
    tails: list[tuple[Tensor, ...]]  # per column block and row block, in turn, its `tail_weights`
    layers: list[tuple[Tensor, Tensor]]  # per ICL layer the keys and values [B, H, rows, d]
    readout_keys: Tensor  # [B, heads, rows, head_dim]
    readout_values: Tensor  # [B, rows, V] the one-hot class or bin of every context row, V padded
    stats: tuple[Tensor, Tensor] | None = None

    @property
    def tables(self) -> int:
        return self.y.size(0)

    def tensors(self) -> list[Tensor]:
        own = [self.y, self.mask, self.impute_mean, self.readout_keys, self.readout_values,
               *(t for group in (*self.induced, *self.row_weights, *self.tails, *self.layers) for t in group),
               *dataclasses.astuple(self.neighbours)]
        return own + list(self.stats or ())

    def nbytes(self) -> int:
        """The bytes of the cache's tensors."""
        return sum(t.numel() * t.element_size() for t in self.tensors())


def rms(x: Tensor, norm: nn.RMSNorm) -> Tensor:
    """`norm(x)` computed in the dtype of x, in one pass. For float32 input it is the module's own statement."""
    weight = norm.weight
    with torch.autocast(x.device.type, enabled=False):
        return F.rms_norm(x, norm.normalized_shape, None if weight is None else weight.to(x.dtype),
                          FLOAT32_EPS if norm.eps is None else norm.eps)


def rms32(x: Tensor, norm: nn.RMSNorm) -> Tensor:
    """`norm(x)` computed in float32 whatever the dtype of x: what the module computes under autocast."""
    with torch.autocast(x.device.type, enabled=False):
        return F.rms_norm(x.float(), norm.normalized_shape, norm.weight,
                          FLOAT32_EPS if norm.eps is None else norm.eps)


def head_norm(x: Tensor, norm: nn.RMSNorm, scale: Tensor | None = None, out: Tensor | None = None) -> Tensor:
    """`norm(x)` of a norm without weights over the last dimension of x, times `scale` (float32, one number per
    vector or broadcast over the vectors), in the dtype of x: every vector is multiplied by its float32 factor, the
    product rounded once per element. Written into `out` (x itself is allowed), else into a new contiguous tensor,
    whatever view x is."""
    with torch.autocast(x.device.type, enabled=False):
        length = torch.linalg.vector_norm(x, dim=-1, keepdim=True, dtype=torch.float32)
        factor = (length * length).div_(x.size(-1)).add_(FLOAT32_EPS if norm.eps is None else norm.eps).rsqrt_()
        if scale is not None:
            factor *= scale
        return torch.mul(x, factor, out=x.new_empty(x.shape) if out is None else out)


def sdpa(query: Tensor, key: Tensor, value: Tensor) -> Tensor:
    """Scaled dot-product attention of [N, H, Q, d] over [N, H, KV, d], in slices of at most SDPA_BATCH_LIMIT of the
    N batch entries (read at call time)."""
    limit = SDPA_BATCH_LIMIT
    if query.size(0) <= limit:
        return F.scaled_dot_product_attention(query, key, value)
    return torch.cat([F.scaled_dot_product_attention(query[s:s + limit], key[s:s + limit], value[s:s + limit])
                      for s in range(0, query.size(0), limit)])


def keys_values(attn: Attention, key_value: Tensor) -> tuple[Tensor, Tensor]:
    """The key and value projections of the normed tokens key_value [N, S, C], heads in front: two contiguous
    [N, H, S, d] tensors, each with its own memory, so that a context cache that keeps the value does not hold the
    key of before its transform with it. The key is not yet transformed."""
    c = attn.channels
    kv = F.linear(key_value, attn.qkv_lin.weight[c:], attn.qkv_lin.bias[c:])
    kv = kv.view(*key_value.shape[:-1], 2, attn.num_heads, attn.head_dim)  # [N, S, 2, H, d]
    key, value = (kv[:, :, part].transpose(1, 2).contiguous() for part in range(2))
    return key, value


def block_tail(blk: QKNormBlock, attended: Tensor, x: Tensor, out: Tensor | None = None) -> Tensor:
    """What a block does after its attention: attended [..., C] (the heads joined, before `out_lin`) and the query
    tokens x -> the block's output, written into `out` when given."""
    tmp = blk.attn.out_lin(attended) + x
    norm, lin1, act, lin2 = blk.mlp
    h = lin2(act(lin1(rms(tmp, norm))))
    return tmp + h if out is None else torch.add(tmp, h, out=out)


def tail_weights(blocks: list[QKNormBlock], dtype: torch.dtype) -> list[tuple[Tensor, ...]]:
    """What `fused_tail` needs of every block (blocks of one width), in `dtype`: the output projection with its
    bias as one more input row [D + 1, D]; the MLP's first layer with one more hidden unit, which is 1 before the
    activation for every input ([W + 1, D] and [W + 1]); and the MLP's second layer with its bias on that unit
    [W + 1, D]. Computed for all blocks at once: a handful of operations whatever their number."""
    def stacked(tensors: list[Tensor]) -> Tensor:
        return torch.stack(tensors).detach().float()

    wo = stacked([blk.attn.out_lin.weight for blk in blocks]).transpose(1, 2)  # [n, D, D], inputs first
    bo = stacked([blk.attn.out_lin.bias for blk in blocks])
    w1, b1 = stacked([blk.mlp[1].weight for blk in blocks]), stacked([blk.mlp[1].bias for blk in blocks])
    w2 = stacked([blk.mlp[3].weight for blk in blocks]).transpose(1, 2)  # [n, W, D]
    b2 = stacked([blk.mlp[3].bias for blk in blocks])
    unit = blocks[0].mlp[2](torch.ones((), device=w1.device, dtype=dtype)).float()  # after the activation, as computed
    whole = (torch.cat((wo, bo[:, None]), 1), torch.cat((w1, w1.new_zeros(len(blocks), 1, w1.size(2))), 1),
             torch.cat((b1, b1.new_ones(len(blocks), 1)), 1), torch.cat((w2, b2[:, None] / unit), 1))
    return list(zip(*(t.to(dtype).contiguous().unbind(0) for t in whole), strict=True))


def fused_tail(blk: QKNormBlock, heads: Tensor, x: Tensor, weights: tuple[Tensor, ...],
               out: Tensor | None = None) -> Tensor:
    """`block_tail` for the tokens x [A, N, D] (contiguous) and the attention's output as a view heads
    [A, N, H, d], with the block's `tail_weights` in the dtype of x: the same sums, the adds done by the two
    matrix products. Written into `out` when given, which may be x itself (then x is updated in place)."""
    wo, w1, b1, w2 = weights
    norm, _, act, _ = blk.mlp
    A, N, H, d = heads.shape
    D, n = H * d, A * N
    with torch.autocast(x.device.type, enabled=False):
        joined = heads.new_empty(A, N, D + 1)  # the heads joined, and a column of ones for the bias
        joined.narrow(-1, 0, D).view(A, N, H, d).copy_(heads)
        joined.select(-1, D).fill_(1)
        joined, tokens = joined.view(n, D + 1), x.reshape(n, D)
        if out is None:
            tmp = torch.addmm(tokens, joined, wo)
        elif out.data_ptr() == x.data_ptr():
            tmp = tokens.addmm_(joined, wo)
        else:
            tmp = torch.addmm(tokens, joined, wo, out=out.view(n, D))
        del joined
        tmp.addmm_(act(F.linear(rms(tmp, norm), w1, b1)), w2)
    return tmp.view(A, N, D)


def row_kernel(device: torch.device, positions: int, rows: int) -> AbstractContextManager:
    """The attention backends of a row block over `positions` tokens of each of `rows` rows: for many short rows
    on CUDA the memory-efficient kernel first (measured on an L40S, bfloat16, 700,000 tokens: 1.5 ms against
    2.9 ms of the flash kernel for 14 tokens per row, 1.1 against 1.2 for 54, 1.5 against 1.2 for 204); else the
    caller's."""
    if device.type != "cuda" or positions > EFFICIENT_POSITIONS or rows < EFFICIENT_ROWS:
        return nullcontext()
    from torch.nn.attention import SDPBackend, sdpa_kernel

    return sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.FLASH_ATTENTION, SDPBackend.MATH],
                       set_priority=True)


def induce(col: InducedBlock, context: Tensor) -> Tensor:
    """`col.inducing_block(col.inducing_points, context)` for the context tokens [N, n, D] of N columns:
    their induced points [N, M, D]."""
    blk = col.inducing_block
    attn = blk.attn
    N, n, D = context.shape
    key, value = keys_values(attn, rms(context, blk.key_value_norm))  # [N, H, n, d]
    key = head_norm(key, attn.key_transform[0], out=key)
    points = col.inducing_points  # [M, D]
    c = attn.channels
    query = F.linear(rms32(points, blk.query_norm), attn.qkv_lin.weight[:c], attn.qkv_lin.bias[:c])
    query = rms32(query.view(-1, attn.num_heads, attn.head_dim), attn.query_transform[0])
    query = attn.query_scaling(query, key_len=n).transpose(0, 1).to(value.dtype)  # [H, M, d]
    attended = sdpa(query.expand(N, *query.shape), key, value)  # [N, H, M, d]
    return block_tail(blk, attended.transpose(1, 2).reshape(N, -1, D), points)


def column_keys(col: InducedBlock, induced: Tensor, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
    """The keys and values [N, H, M, d] that the tokens of N columns read from the induced points [N, M, D] of
    their column in `col.output_block`, in `dtype`."""
    blk = col.output_block
    key, value = keys_values(blk.attn, rms32(induced, blk.key_value_norm))
    return rms32(key, blk.attn.key_transform[0]).to(dtype), value.to(dtype)


def column_output(col: InducedBlock, x: Tensor, keys: tuple[Tensor, Tensor], tail: tuple[Tensor, ...],
                  out: Tensor | None = None) -> Tensor:
    """`col.output_block(x, induced)`: the tokens x [N, R, D] of N columns attend to the induced points of their
    column, given as their keys and values (`column_keys`). tail: the block's `tail_weights`."""
    blk = col.output_block
    attn = blk.attn
    N, R, D = x.shape
    c = attn.channels
    key, value = keys
    query = F.linear(rms(x, blk.query_norm), attn.qkv_lin.weight[:c], attn.qkv_lin.bias[:c])  # [N, R, D]
    query = head_norm(query.view(N, R, attn.num_heads, attn.head_dim).transpose(1, 2), attn.query_transform[0])
    attended = sdpa(query, key.to(query.dtype), value.to(query.dtype))  # [N, H, R, d]
    del query
    return fused_tail(blk, attended.transpose(1, 2), x, tail, out)


def rotary_weights(rope: RotaryEmbedding, weight: Tensor, bias: Tensor, positions: int,
                   num_heads: int) -> tuple[Tensor, Tensor]:
    """A projection followed by the rotary embedding of its heads, as one projection per position: weight [D, E]
    and bias [D] (D = num_heads * rope.channels) -> W [positions, E, D] and b [positions, 1, D] float32 with
    `x @ W[s] + b[s] == rope(heads of (x @ weight.T + bias)) at position s`, the heads joined."""
    half = rope.channels // 2
    pos = torch.arange(positions, device=weight.device, dtype=torch.float32)
    freq = pos.unsqueeze(-1) * rope.inv_freq.float()  # [S, half]
    cos, sin = freq.cos()[:, None, :, None], freq.sin()[:, None, :, None]  # [S, 1, half, 1]
    w = weight.float().view(num_heads, 2, half, -1)  # [H, 2, half, E]
    w1, w2 = w[:, 0], w[:, 1]
    rotated = torch.stack((w1 * cos - w2 * sin, w2 * cos + w1 * sin), dim=2)  # [S, H, 2, half, E]
    b = bias.float().view(num_heads, 2, half, 1)
    b1, b2 = b[:, 0], b[:, 1]
    shifted = torch.stack((b1 * cos - b2 * sin, b2 * cos + b1 * sin), dim=2)  # [S, H, 2, half, 1]
    return rotated.flatten(1, 3).transpose(1, 2).contiguous(), shifted.flatten(1).unsqueeze(1)


def row_weights(blk: QKNormBlock, positions: int, num_queries: int, dtype: torch.dtype) -> tuple[Tensor, ...]:
    """What a row block needs for rows of `positions` tokens, the first num_queries of them queries, apart from the
    tokens: the query and key projections with the block's norm weights and the rotary embedding folded in (W
    [n, D, D] and b [n, 1, D] each), the value projection, the last layer of the gate times 2 and the scale of
    every head's keys, 2 * log(positions) * head_scale (float32). The projections are in `dtype`."""
    attn = blk.attn
    rope, scaling = attn.query_transform[0], attn.query_scaling
    H, c = attn.num_heads, attn.channels
    weight, bias = attn.qkv_lin.weight.float(), attn.qkv_lin.bias.float()
    for_query, for_key_value = blk.query_norm.weight.float(), blk.key_value_norm.weight.float()
    query_w, query_b = rotary_weights(rope, weight[:c] * for_query, bias[:c], num_queries, H)
    key_w, key_b = rotary_weights(rope, weight[c:2 * c] * for_key_value, bias[c:2 * c], positions, H)
    log_len = weight.new_full((), float(positions)).clamp(min=1.0).log()
    last = scaling.gate[2]
    return (query_w.to(dtype), query_b.to(dtype), key_w.to(dtype), key_b.to(dtype),
            (weight[2 * c:] * for_key_value).to(dtype), bias[2 * c:].detach().clone().to(dtype),
            2.0 * last.weight.detach(), 2.0 * last.bias.detach(), 2.0 * log_len * scaling.head_scale.detach().float())


def row_attention(blk: QKNormBlock, tokens: Tensor, weights: tuple[Tensor, ...], tail: tuple[Tensor, ...],
                  num_queries: int | None = None, out: Tensor | None = None) -> Tensor:
    """A row block on the tokens [S, N, D] of N rows (a slab of rows per position): `blk(tokens[:num_queries],
    tokens)` along the positions, per row. num_queries None: every position is a query. weights: `row_weights` for
    S positions and that many queries; tail: the block's `tail_weights`."""
    attn = blk.attn
    query_norm, key_norm = attn.query_transform[1], attn.key_transform[1]
    S, N, D = tokens.shape
    Q = S if num_queries is None else num_queries
    H, d = attn.num_heads, attn.head_dim
    query_w, query_b, key_w, key_b, value_w, value_b, gate_w, gate_b, key_scale = weights
    with torch.autocast(tokens.device.type, enabled=False):  # the normalization the query and key/value norms share
        unit = F.rms_norm(tokens, (D,), None, FLOAT32_EPS if blk.query_norm.eps is None else blk.query_norm.eps)

    def heads(x: Tensor) -> Tensor:  # [n, N, D] -> a view [N, H, n, d]: the attention's layout, the rows its batch
        return x.view(x.size(0), N, H, d).permute(1, 2, 0, 3)

    query = head_norm(heads(torch.baddbmm(query_b, unit[:Q], query_w)), query_norm)  # contiguous [N, H, Q, d]
    hidden, act, _ = attn.query_scaling.gate
    gate = F.linear(act(hidden(query)), gate_w, gate_b).sigmoid_()  # 2 * sigmoid(2 * gate) == 1 + tanh(gate)
    query = torch.mul(query, gate, out=gate)
    key = head_norm(heads(torch.baddbmm(key_b, unit, key_w)), key_norm, key_scale.view(H, 1, 1))
    value = F.linear(unit, value_w, value_b)
    del unit, gate
    with row_kernel(tokens.device, S, N):
        attended = sdpa(query, key, heads(value))  # [N, H, Q, d]
    del query, key, value
    return fused_tail(blk, attended.permute(2, 0, 1, 3), tokens[:Q], tail, out)


def embed_rows(emb: RowEmbedding, x: Tensor, y: Tensor, mask: Tensor, context_rows: int,
               cache: ContextCache | None, parts: dict | None) -> Tensor:
    """The row embedding of the rows x [B, R, C] of B tables: [B, R, K * D] float32. The first context_rows rows of
    every table are its context rows with labels y [B, n] (cache None), or no row is and the context side comes
    from the cache. `parts`, when given, collects the context side for a cache."""
    B, R, C = x.shape
    n = context_rows
    cells = emb.cell_embedding
    impute_mean = cells.impute_mean(x[:, :n]) if cache is None else cache.impute_mean
    tokens = cells(x, mask, impute_mean=impute_mean).permute(2, 0, 1, 3).contiguous()  # [C, B, R, D]
    dtype, D = tokens.dtype, tokens.size(-1)
    values = x.float().transpose(1, 2).contiguous()  # [B, C, R]
    regression = y.is_floating_point()
    by_class = emb.y_emb.weight.t()  # [num_classes, D]
    own = own_labels = None
    if cache is None:
        labels = y.float().unsqueeze(1) if regression else F.one_hot(y, by_class.size(0)).transpose(1, 2).float()
        neighbours = neighbour_context(values[..., :n], labels)  # labels [B, K, n]
        own = F.pad(~values[..., :n].isnan(), (0, R - n))  # [B, C, R]
        own_labels = F.pad(labels, (0, R - n)).unsqueeze(1) * own.unsqueeze(2)  # [B, C, K, R]
        tokens[:, :, :n] += emb.embed_labels(y).to(dtype)
    else:
        neighbours = cache.neighbours
    lifts, counts = neighbour_lookup(neighbours, values, mask.unsqueeze(-1), own, own_labels)
    del own, own_labels
    for lin, lift, count in zip((emb.nl_lin, emb.nl_lin2), lifts, counts, strict=True):
        lift = (lift * (count / (count + STATS_SHRINK)).unsqueeze(-2)).permute(1, 0, 3, 2)  # [C, B, R, K]
        embedded = emb.y_lin(lift.to(emb.nl_lin.weight.dtype)) if regression else lift.to(by_class.dtype) @ by_class
        tokens += lin(embedded).to(dtype)
    del lifts, counts
    if parts is not None:
        parts.update(impute_mean=impute_mean, neighbours=neighbours, induced=[], row_weights=[])

    K = emb.readout_token.size(0)
    buffer = tokens.new_empty(K + C, B, R, D)  # the readout tokens, then the columns
    buffer[:K] = emb.readout_token.to(dtype)[:, None, None]
    by_row = buffer.view(K + C, B * R, D)  # what the row blocks read and write
    by_column = buffer[K:].view(C * B, R, D)  # what the column blocks write
    columns = tokens.view(C * B, R, D)
    last = len(emb.row_blocks) - 1
    if cache is None:  # the tails of the column and row blocks, in turn
        tails = tail_weights([blk for col, row in zip(emb.col_blocks, emb.row_blocks, strict=True)
                              for blk in (col.output_block, row)], dtype)
        if parts is not None:
            parts["tails"] = tails
    else:
        tails = cache.tails
    for i, (col, row) in enumerate(zip(emb.col_blocks, emb.row_blocks, strict=True)):
        if cache is None:
            keys = column_keys(col, induce(col, columns[:, :n]), dtype)
            weights = row_weights(row, K + C, K + C if i < last else K, dtype)
            if parts is not None:
                parts["induced"].append(keys)
                parts["row_weights"].append(weights)
        else:
            keys, weights = cache.induced[i], cache.row_weights[i]
        columns = column_output(col, columns, keys, tails[2 * i], out=by_column)
        if i < last:
            row_attention(row, by_row, weights, tails[2 * i + 1], out=by_row)
        else:
            readout = row_attention(row, by_row, weights, tails[2 * i + 1], num_queries=K)  # [K, B * R, D]
    del buffer, tokens, columns
    return rms32(readout, emb.norm).view(K, B, R, D).permute(1, 2, 0, 3).reshape(B, R, K * D)


def icl_layer(blk: QKNormBlock, x: Tensor, context_rows: int,
              cached: tuple[Tensor, Tensor] | None) -> tuple[Tensor, tuple[Tensor, Tensor]]:
    """An ICL layer on the rows x [B, R, E]: every row attends to the context rows of its table, the first
    context_rows rows of x or the cached keys and values [B, H, n, d]. Returns the rows and those keys and values."""
    attn = blk.attn
    B, R, E = x.shape
    c = attn.channels
    if cached is None:
        key, value = keys_values(attn, rms(x[:, :context_rows], blk.key_value_norm))  # [B, H, n, d]
        key = rms32(key, attn.key_transform[0]).to(value.dtype)
    else:
        key, value = cached
    query = F.linear(rms(x, blk.query_norm), attn.qkv_lin.weight[:c], attn.qkv_lin.bias[:c])
    # the per-head norm and `attn.query_scaling` (log of the key length times the head's scale) as one float32
    # factor per vector, the product rounded once into the layout the attention reads
    # (the key length is filled in on the device: a tensor made from a Python number is a host copy, which waits
    # for the device and so keeps the layers after it from being queued while the device still works)
    log_len = x.new_full((), float(key.size(-2)), dtype=torch.float32).clamp(min=1.0).log()
    scale = (log_len * attn.query_scaling.head_scale.float()).view(-1, 1, 1)
    query = head_norm(query.view(B, R, attn.num_heads, attn.head_dim).transpose(1, 2), attn.query_transform[0],
                      scale).to(value.dtype)  # [B, H, R, d]
    attended = sdpa(query, key, value)  # [B, H, R, d]
    return block_tail(blk, attended.transpose(1, 2).reshape(B, R, E), x), (key, value)


def onehot_values(ids: Tensor, width: int, dtype: torch.dtype) -> Tensor:
    """The one-hot rows [..., V] of the ids in [0, width), V = width padded to a multiple of READOUT_WIDTH."""
    return F.one_hot(ids, -(-width // READOUT_WIDTH) * READOUT_WIDTH).to(dtype)


def read_out(head: AttentionReadout, queries: Tensor, keys: Tensor, values: Tensor) -> Tensor:
    """The read-out's distributions p [B, M, V] float32 of the query rows: queries [B, heads, M, head_dim] and keys
    [B, heads, N, head_dim], values [B, N, V] the one-hot class or bin of every context row, all of one dtype. The
    attention with the one-hots as values gives every head's distribution; p is their mean, and for a dtype other
    than float32 it is normalized again. Call it with autocast off."""
    B, M, N, V = queries.size(0), queries.size(2), keys.size(2), values.size(2)
    if M == 0:
        return values.new_zeros(B, 0, V, dtype=torch.float32)
    if queries.is_cuda:
        step = READOUT_ROWS
    else:  # the attention weights of a chunk are held in memory: the rule of ICLBlock.query_chunk
        step = max(1, READOUT_BYTES // (max(B * N, 1) * (2 * 4 * head.num_heads + PAIR_BYTES)))
    # a head's width per call where torch's fastest kernel takes it (CUDA, half precision); else all in one call,
    # which computes the attention weights once
    sliced = queries.is_cuda and queries.dtype != torch.float32 and V % READOUT_WIDTH == 0
    width = READOUT_WIDTH if sliced else V
    onehots = [values[:, None, :, v:v + width].expand(B, head.num_heads, N, width) for v in range(0, V, width)]
    parts = [torch.cat([F.scaled_dot_product_attention(queries[:, :, s:s + step], keys, onehot).float().mean(1)
                        for onehot in onehots], -1) for s in range(0, M, step)]
    probs = parts[0] if len(parts) == 1 else torch.cat(parts, 1)
    if keys.dtype != torch.float32:
        probs = probs / probs.sum(-1, keepdim=True).clamp_min(torch.finfo(torch.float32).tiny)
    return probs


@torch.no_grad()
def infer(net: TabVDV1p0, x: Tensor, y: Tensor | None, categorical_mask: Tensor | None, task: str, *,
          cache: ContextCache | None = None, keep: bool = False,
          logits: bool = False) -> tuple[Tensor, ContextCache | None]:
    """The network on B tables of one shape, without gradients.

    cache None: x [B, R, C] float32 starts, in every table, with the context rows, y [B, n] holds their labels
    (int64 class ids or float32 targets) and categorical_mask [B, C] marks the categorical columns. Returns the
    output of the rows after the context rows, [B, R - n, outputs] float32, and with `keep` the ContextCache of the
    contexts (else None).

    With a cache: every row of x is a query row of the cached context of its table; y and categorical_mask are not
    read.

    Outputs as `TabVDV1p0.forward`: class logits, quantiles, or with `logits=True` the logits of the bin
    distribution for regression. Runs in the caller's autocast state."""
    emb, icl = net.row_embedding, net.icl_block
    classification = task == "classification"
    if cache is None:
        n, mask = y.size(1), categorical_mask
        parts: dict | None = {} if keep else None
    else:
        n, y, mask, parts = 0, cache.y, cache.mask, None
    B, R = x.shape[:2]
    if R == n and cache is not None:  # no row to predict
        outputs = icl.num_classes if classification else NUM_BINS if logits else icl.num_quantiles
        return x.new_zeros(B, 0, outputs, dtype=torch.float32), None
    rows = net.row_project(embed_rows(emb, x, y, mask, n, cache, parts))  # [B, R, E]
    if cache is None:
        rows[:, :n] += icl.embed_labels(y).to(rows.dtype)
    layers = []
    for i, layer in enumerate(icl.layers):
        rows, pair = icl_layer(layer, rows, n, None if cache is None else cache.layers[i])
        if parts is not None:
            layers.append(pair)
    h = rms32(rows, icl.norm)  # [B, R, E] float32
    device = x.device.type  # the read-out's dtype: the caller's autocast dtype (the rows themselves are float32)
    autocast = READOUT_AUTOCAST and device == "cuda" and torch.is_autocast_enabled(device)
    dtype = torch.get_autocast_dtype(device) if autocast else torch.float32
    with torch.autocast(device, enabled=False):
        if cache is None:
            keys = icl.head.keys(h[:, :n]).transpose(1, 2).to(dtype).contiguous()  # [B, heads, n, head_dim]
            if classification:  # the classes up to the largest label in use: the others get no attention mass
                values = onehot_values(y.long(), int(y.max()) + 1, dtype)
            else:
                values = onehot_values(target_bins(y.float(), y.float(), NUM_BINS), NUM_BINS, dtype)
        else:
            keys, values = cache.readout_keys, cache.readout_values
        queries = icl.head.queries(h[:, n:]).transpose(1, 2).to(keys.dtype).contiguous()  # [B, heads, M, head_dim]
        probs = read_out(icl.head, queries, keys, values)
        width = icl.num_classes if classification else NUM_BINS  # without the padding, and with every class
        probs = probs[..., :width] if probs.size(-1) >= width else F.pad(probs, (0, width - probs.size(-1)))
        if classification or logits:
            out = readout_logits(probs)
        elif R > n:
            out = bin_quantiles(probs, y.float(), NUM_BINS, quantile_levels(icl.num_quantiles, probs.device))
        else:
            out = probs.new_zeros(B, 0, icl.num_quantiles)
    if parts is None:
        return out, None
    return out, ContextCache(task=task, rows=n, y=y, mask=mask, impute_mean=parts["impute_mean"],
                             neighbours=parts["neighbours"], induced=parts["induced"],
                             row_weights=parts["row_weights"], tails=parts["tails"], layers=layers,
                             readout_keys=keys, readout_values=values)


# --- model interface ---
# One task of the network behind the model interface that the estimators and the fine-tuning code call.


class TabVDV1p0Model(nn.Module):
    """One task of the network behind the model interface: value checks, the label dtype and the feature
    standardization (exactly once) around `self.net`. The network is the only submodule, so the state dict is
    "net." + the network's names.

    Attributes: `task`, `num_outputs` (class logits or quantiles per query row), `num_bins` (the bins of the
    regression read-out), `architecture` (NAME), `config` (the TabVDV1p0Config) and `gradient_checkpointing`
    (default False; the flag of the network).

    NaN cells and the categorical mask go to the network, which has its own missing-value and categorical paths.
    Features are standardized here (standardize_features) unless the caller says they are (`standardized=True`,
    the inference recipe). Regression targets are never touched here."""

    def __init__(self, net: TabVDV1p0, task: str) -> None:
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

    @torch.no_grad()
    def encode(self, x_context: Tensor, y_context: Tensor, x_query: Tensor | None = None, *,
               cat_mask: Tensor | None = None, standardized: bool = False,
               keep: bool = True) -> tuple[ContextCache | None, Tensor]:
        """The inference path (`infer`): the context rows x_context (c, C) with targets y_context (c,) are encoded,
        and the query rows x_query (Q, C), when given, are predicted in the same pass. Returns the ContextCache of
        the context (None with `keep=False`) and the prediction (Q, K) float32, class logits or quantiles ((0, K)
        without query rows). `query` predicts more rows against the cache.

        B tables of one shape run as one pass: x_context (B, c, C), y_context (B, c), x_query (B, Q, C), cat_mask
        (B, C) or one for all -> the cache of all B and the predictions (B, Q, K).

        cat_mask and standardized as in `forward`. Call it in the autocast state the predictions should run in."""
        single = x_context.dim() == 2
        if single:
            x_context, x_query = x_context[None], None if x_query is None else x_query[None]
        tables, c, cols = x_context.shape
        if c < 1 or cols < 1:
            raise ValueError(f"x_context must hold at least one row and one feature column, got shape "
                             f"{tuple(x_context.shape[1:] if single else x_context.shape)}")
        y = self.context_targets(y_context.reshape(tables, -1), c)
        if cat_mask is None:
            mask = torch.zeros(tables, cols, dtype=torch.bool, device=x_context.device)
        else:
            mask = cat_mask.to(x_context.device, torch.bool).expand(tables, cols)
        x = (x_context if x_query is None else torch.cat([x_context, x_query], 1)).float()
        stats = None
        if not standardized:
            with torch.autocast(x.device.type, enabled=False):
                stats = feature_stats(x[:, :c])
                x = apply_feature_stats(x, stats)
        with sdpa_context(x.device):
            out, cache = infer(self.net, x, y, mask, self.task, keep=keep)
        if cache is not None:
            cache.stats = stats
        return cache, out[0] if single else out

    @torch.no_grad()
    def query(self, cache: ContextCache, x_query: Tensor) -> Tensor:
        """The prediction (Q, K) float32 of the query rows x_query (Q, C) against the context of `cache` (from
        `encode` of this model, in the same autocast state); for a cache of B tables x_query (B, Q, C) -> (B, Q, K),
        and (Q, C) only for a cache of one table."""
        if cache.task != self.task:
            raise ValueError(f"the cache is of a {cache.task} model, this model's task is {self.task}")
        single = x_query.dim() == 2
        x = (x_query[None] if single else x_query).float()
        if x.size(0) != cache.tables:
            raise ValueError(f"the cache holds {cache.tables} tables, x_query has the shape {tuple(x_query.shape)}")
        if cache.stats is not None:
            with torch.autocast(x.device.type, enabled=False):
                x = apply_feature_stats(x, cache.stats)
        with sdpa_context(x.device):
            out = infer(self.net, x, None, None, self.task, cache=cache)[0]
        return out[0] if single else out

    def bin_targets(self, y_context: Tensor, y: Tensor) -> Tensor:
        """(B, Q) int64: the bin of each value y (B, Q) on the table's bins of its context targets y_context (B, c),
        target_bins over `num_bins` bins. The regression training loss is the cross-entropy of
        `forward(..., output="logits")` against `bin_targets(y_context, y_query)`."""
        return target_bins(y_context, y, self.num_bins)


# --- module contract ---


def parse_config(network: Any) -> TabVDV1p0Config:
    """The `network` object of a weights header as the config; strict: ValueError naming unknown or missing fields
    or bad values."""
    return TabVDV1p0Config.from_dict(network)


def get_architecture(config: TabVDV1p0Config, task: str, device=None) -> TabVDV1p0Model:
    """The model of one task with its tensors on `device`, not initialized."""
    return TabVDV1p0Model(TabVDV1p0(config, device=device), task)
