"""The preprocessing ensemble of the TabVD recipes (tabvd.recipe): E processed views ("members") of one table, and the
step that combines the network's outputs over them.

Copyright (c) 2026 VDrive Lab. Licensed under the Apache License, Version 2.0.

The steps are those of the default inference recipe of Kumo Tabular, computed on plain tensors. On the CPU the results
are bit for bit those of structured-data-models v0.4.0 (import name `sdm`) on the tables compared; "Where it departs
from sdm" lists the exceptions. Nothing here imports sdm: tests/test_sdm_parity.py compares the two.

Based on, with modifications: structured-data-models (https://github.com/NVIDIA/structured-data-models, v0.4.0),
sdm/models/kumo/tabular/recipe.py, sdm/ensemble.py, sdm/processing/... (named at every step below). Copyright (c) 2026,
NVIDIA CORPORATION & AFFILIATES. All rights reserved. Licensed under the Apache License, Version 2.0.

Three of these steps follow other projects, through structured-data-models; the license texts are reproduced above the
numeric steps below:
- SciPy (https://github.com/scipy/scipy): the bounds of the Yeo-Johnson lambda (_yeo_johnson_bounds), after
  scipy.stats.yeojohnson_normmax. Copyright (c) 2001-2002 Enthought, Inc. 2003, SciPy Developers. All rights reserved.
  Licensed under the BSD 3-Clause License.
- scikit-learn (https://github.com/scikit-learn/scikit-learn): the test for a constant column (_constant_mask), after
  _is_constant_feature of sklearn/preprocessing/_data.py. Copyright (c) 2007-2024 The scikit-learn developers. All
  rights reserved. Licensed under the BSD 3-Clause License.
- TabICL (https://github.com/soda-inria/tabicl): the outlier clipping (clip_sigma_fit, clip_sigma_apply), after its
  OutlierRemover. Copyright (c) 2025, Soda team @ Inria. Licensed under the BSD 3-Clause License.

Modifications: only what a prediction with this recipe computes is kept (no typed tables, no semantic-type and task
dispatch, no generic processors, gradients, inverse transforms, caches or state dicts), the caller's arrays become
tensors without pandas, the order of the transform options is a parameter, the step on the regression targets can be
left out, chunks have a fixed size.

What member k does to a table, in order. Statistics come from the member's context rows only (all rows, or its own
rows under the context cap) and are applied to context and query alike. From step 4 on a missing cell enters no
statistic and stays missing. An infinite cell of a numerical column enters none of step 4's; the clamp there turns it
into -100 or 100, an ordinary value for the steps after it.

    1 cells       float32. Categorical columns become codes 0..K-1, the rank of the value among the values the
                  member's context holds; a missing value and a value the context does not hold get code -1. Codes
                  are numbers from here on, so -1 is an ordinary value, not a missing one. Every categorical column
                  with more than 50 values in the context adds a count column: log1p of the number of context rows
                  with the row's code (rows of code -1 counted together).
    2 float64     Two branches follow the same steps 3 to 6: the numerical columns, and the categorical ones (the
                  count columns, then the codes).
    3 constants   columns with one distinct value (a missing cell counts as a value of its own) or without any value
                  in the member's context are dropped; with a single context row none is.
    4 z-score     (x - mean) / (std + 1e-6), std the population one, then clamped to [-100, 100]
    5 option      options[k % len(options)], one of
                    identity   nothing
                    power      Yeo-Johnson, one lambda per column by maximum likelihood (golden-section search), then
                               the z-score of the result
                    robust     (x - median) / (75% quantile - 25% quantile), 1 for a zero range, then the smooth clip
                               x / sqrt(1 + (x / 3)^2) into [-3, 3]
                    rank       the normal quantile of the mid-rank among the context values, linearly interpolated
                               between them, constant outside their range; at most 8192 knots
    6 outliers    clamped to [low - log1p|x|, high + log1p|x|], low and high = mean -+ 4 std, computed over the values
                  within 4 std of the mean of all
    7 signs       each numerical column is negated with probability 1/2 (codes and counts are not)
    8 columns     the numerical branch, the count columns and the codes side by side, permuted, the first 500 kept;
                  float32. masks[k] is true on the code columns.

The draws, all from torch.Generator(device).manual_seed(seed), in this order:
    targets       classification: the class codes 0..K-1 (sorted classes of the member's context) are shifted
                  cyclically, code -> (code - offset) mod K; the offsets are a random permutation of 0..K-1 dealt to
                  the members one by one, a new permutation when it is used up (one pool per number of classes; one
                  class needs no draw). regression: one random sign per member, on the z-scored target; no draw with
                  target_step=False.
    signs         per member one Bernoulli(1/2) per numerical column left after step 3
    columns       two permutations a, b of 0..W-1, W the largest width over the members; member k with w columns
                  takes a', b' (the entries below w) and puts column a'[(k - b'[i]) mod w] at place i, a latin design:
                  members k < w have different columns at every place

The draws on a GPU differ from those on the CPU (a property of torch.Generator); the calls are sdm's on both.

Output step. classification: the mean over members of the class logits, then a softmax. regression: each member's
quantiles sorted, then per quantile the mean over members without the int(0.2 * E) lowest and highest.

Why the tables are grouped: without a context cap the members share one table up to step 5 and one table per option in
step 6, each processed once; with a cap every member has its own. sdm stacks the tables of one shape and column set and
reduces them in one call, and _Tables groups them in the same way, as torch does not promise that a reduction rounds
the same for another shape or memory layout.

Where it departs from sdm: sdm raises and this module returns a result (1) in fit, when under the context cap some
members but not all are left without a numerical column after step 3, and (2) for the query rows of a table without
columns, (R, 0) here. Step 1 is float32 whatever torch.set_default_dtype says; sdm follows that setting.
Agreement with sdm has been checked on the CPU only.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

SDM_OPTIONS = ("identity", "power", "robust", "rank")
MAX_COLUMNS = 500  # step 8
COUNT_ABOVE = 50  # step 1: more values than this add a count column
MAX_KNOTS = 8192  # rank option
POWER_STEPS = 44  # golden-section steps of the power option
TRIM_FRACTION = 0.2  # regression output
CHUNK_BYTES = 2**29  # temporaries of a chunked step on a GPU


# --- numeric steps ---
# Each step is a pair: <step>_fit(x) -> its statistics, <step>_apply(x, *statistics) -> the transformed x, for a stack
# of tables x [B, rows, C], every table and column on its own (statistics [B, 1, C] unless stated). The statements keep
# the calls, shapes and order of sdm's: a rewrite that is equal on paper can change the last bit.
#
# _yeo_johnson_bounds follows SciPy, which is distributed under this license:
#
# Copyright (c) 2001-2002 Enthought, Inc. 2003, SciPy Developers.
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions
# are met:
#
# 1. Redistributions of source code must retain the above copyright
#    notice, this list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above
#    copyright notice, this list of conditions and the following
#    disclaimer in the documentation and/or other materials provided
#    with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
#    contributors may be used to endorse or promote products derived
#    from this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
# "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
# LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
# A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
# OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
# SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
# LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
# DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
# THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
# _constant_mask follows scikit-learn, and clip_sigma_fit and clip_sigma_apply follow TabICL. Both projects are
# distributed under this license:
#
# BSD 3-Clause License
#
# Copyright (c) 2007-2024 The scikit-learn developers. All rights reserved.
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


def _chunk_size(num_items: int, item_bytes: int, device: torch.device) -> int:
    """Items (columns or rows) per chunk of a step whose temporaries take item_bytes per item: all of them on the
    CPU, balanced chunks of at most CHUNK_BYTES on a GPU. Every chunked step treats its items independently, so the
    size changes the peak memory only. Based on sdm/_memory.py::split_size, which takes a share of the GPU's memory."""
    if device.type != "cuda" or item_bytes == 0:
        return max(num_items, 1)
    capacity = max(CHUNK_BYTES // item_bytes, 1)
    num_chunks = max(-(-num_items // capacity), 1)
    return max(-(-num_items // num_chunks), 1)


def _isfinite(x: Tensor) -> Tensor:
    """Neither NaN nor infinite. Based on sdm/processing/numerical/_stats.py."""
    return x.gt(-math.inf).logical_and_(x.lt(math.inf))


def _ndtri(x: Tensor) -> Tensor:
    """The standard normal quantile of x. Based on sdm/processing/numerical/_stats.py (MPS lacks the operator)."""
    if x.device.type == "mps":
        return x.mul(2.0).sub_(1.0).erfinv_().mul_(math.sqrt(2.0))
    return torch.special.ndtri(x)


def _constant_mask(var: Tensor, mean: Tensor, count: Tensor) -> Tensor:
    """Columns whose variance is rounding noise. Based on sdm/processing/numerical/_stats.py, after scikit-learn."""
    eps = torch.finfo(var.dtype).eps
    return var <= count * eps * var + (count * mean * eps) ** 2


def informative_columns(x: Tensor) -> Tensor:
    """[B, C] bool, step 3: the column has a cell that differs from the first row's (NaN differs from everything) and
    is not missing throughout; every column with a single row. Based on
    sdm/processing/numerical/constant.py::DropConstantColumns."""
    if x.size(-2) <= 1:
        return x.new_ones((x.size(0), x.size(-1)), dtype=torch.bool)
    return (x != x[..., :1, :]).any(dim=-2) & ~x.isnan().all(dim=-2)


def standardize_fit(x: Tensor, eps: float) -> tuple[Tensor, Tensor]:
    """Mean and scale over the finite values, scale = population std + eps; with eps 0 a constant column has scale 1.
    Based on sdm/processing/numerical/standardize.py::Standardize."""
    finite = _isfinite(x)
    count = finite.sum(dim=-2, keepdim=True)
    finite_or_nan = x.masked_fill(~finite, torch.nan)
    mean = finite_or_nan.nansum(-2, keepdim=True).div_(count)
    mean.masked_fill_(mean.isnan(), 0.0)  # no finite value
    var = finite_or_nan.sub_(mean).square_().nansum(-2, keepdim=True)
    var /= count
    var.masked_fill_(var.isnan(), 0.0)
    scale = var.sqrt()
    if eps == 0:
        scale[_constant_mask(var, mean, count)] = 1.0
    else:
        scale.add_(eps)
    return mean, scale


def standardize_apply(x: Tensor, mean: Tensor, scale: Tensor) -> Tensor:
    return (x - mean).div_(scale)


def _yeo_johnson(x: Tensor, lambdas: Tensor, magnitude_log: Tensor | None = None, positive: Tensor | None = None,
                 exponents: Tensor | None = None, out: Tensor | None = None) -> Tensor:
    """The Yeo-Johnson transform, sign(x) * ((1 + |x|)^p - 1) / p with p = lambda for x >= 0 and 2 - lambda below,
    log1p|x| at p = 0. magnitude_log (log1p|x|) and positive (x >= 0) may be given; exponents and out are workspaces.
    Based on sdm/processing/numerical/power.py::_yeojohnson_transform."""
    eps = torch.finfo(x.dtype).eps
    two_minus_lambda = 2 - lambdas
    if magnitude_log is None:
        magnitude_log = x.abs().log1p_()
    if positive is None:
        positive = x >= 0
    exponents = torch.where(positive, lambdas, two_minus_lambda, out=exponents)
    out = torch.mul(exponents, magnitude_log, out=out)
    out.expm1_().div_(exponents)
    zero_exponent = torch.where(positive, lambdas.abs() < eps, two_minus_lambda.abs() < eps)
    torch.where(zero_exponent, magnitude_log, out, out=out)
    return out.copysign_(x)


def _yeo_johnson_bounds(x: Tensor) -> tuple[Tensor, Tensor]:
    """The interval of lambda in which the transform of 20 times the largest |x| stays representable. Based on
    sdm/processing/numerical/power.py::_yeojohnson_bounds, after SciPy's yeojohnson_normmax."""
    missing = x.isnan()
    max_abs = x.abs().nan_to_num_(nan=0.0).amax(dim=-2, keepdim=True)
    log1p_max = (20 * max_abs).log1p()
    log1p_max = torch.where(max_abs == 0, torch.ones_like(log1p_max), log1p_max)
    finfo = torch.finfo(x.dtype)
    log_eps = math.log(finfo.eps)
    positive_lower = (math.log(finfo.tiny) - log_eps) / 2 / log1p_max
    positive_upper = (math.log(finfo.max) + log_eps) / 2 / log1p_max

    negative = x < 0
    all_negative = (negative | missing).all(dim=-2, keepdim=True)
    any_negative = negative.any(dim=-2, keepdim=True)
    mixed_lower = torch.maximum(2 - positive_upper, positive_lower)
    mixed_upper = torch.minimum(2 - mixed_lower, positive_upper)
    lower = torch.where(any_negative, mixed_lower, positive_lower)
    upper = torch.where(any_negative, mixed_upper, positive_upper)
    lower = torch.where(all_negative, 2 - positive_upper, lower)
    upper = torch.where(all_negative, 2 - positive_lower, upper)
    zero = max_abs == 0
    return torch.where(zero, torch.ones_like(lower), lower), torch.where(zero, torch.ones_like(upper), upper)


def _yeo_johnson_lambdas(x: Tensor, constant: Tensor, count: Tensor) -> Tensor:
    """The lambda of the largest Yeo-Johnson log-likelihood of every column, by a golden-section search of a fixed
    number of steps over all columns at once; 1 for constant columns. Based on
    sdm/processing/numerical/power.py::{_optimize_lambdas, _yeojohnson_log_likelihood}."""
    left, right = _yeo_johnson_bounds(x)
    left = left.masked_fill(constant, 1.0)
    right = right.masked_fill(constant, 1.0)
    magnitude_log = x.abs().log1p_()
    positive = x >= 0
    log_jacobian = magnitude_log.copysign(x).nansum(dim=-2, keepdim=True)
    exponents = torch.empty_like(x)  # workspaces of every evaluation
    transformed = torch.empty_like(x)

    def log_likelihood(lambdas: Tensor) -> Tensor:
        # -n/2 log(variance of the transformed values) + (lambda - 1) sum(sign(x) log1p|x|)
        y = _yeo_johnson(x, lambdas, magnitude_log, positive, exponents, transformed)
        mean = y.nansum(dim=-2, keepdim=True).div_(count)
        variance = y.sub_(mean).square_().nansum(dim=-2, keepdim=True)
        variance /= count
        valid = variance.isfinite() & (variance >= torch.finfo(x.dtype).tiny)
        value = variance.log_().mul_(-count / 2)
        value.add_((lambdas - 1) * log_jacobian)
        return value.masked_fill_(~valid, -math.inf)

    ratio = (math.sqrt(5) - 1) / 2
    span = (right - left).mul_(ratio)
    c, d = right - span, left + span  # the inner points of the search
    fc, fd = log_likelihood(c), log_likelihood(d)
    for _ in range(POWER_STEPS):
        choose_right = torch.lt(fc, fd)
        left = torch.where(choose_right, c, left)
        right = torch.where(choose_right, right, d)
        span = torch.sub(right, left).mul_(ratio)
        c_next = torch.where(choose_right, d, torch.sub(right, span))
        d_next = torch.where(choose_right, torch.add(left, span), c)
        score = log_likelihood(torch.where(choose_right, d_next, c_next))
        fc, fd = torch.where(choose_right, fd, score), torch.where(choose_right, score, fc)
        c, d = c_next, d_next
    return (left + right).div_(2).masked_fill_(constant, 1.0)


def power_fit(x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Lambda, then mean and scale of the transformed finite values. Based on
    sdm/processing/numerical/power.py::PowerTransform."""
    finite = _isfinite(x)
    finite_or_nan = x.masked_fill(~finite, torch.nan)
    count = finite.sum(dim=-2, keepdim=True).clamp_(min=1)
    mean = finite_or_nan.nansum(-2, keepdim=True).div_(count)
    var = finite_or_nan.sub(mean).square_().nansum(-2, keepdim=True)
    var /= count
    lambdas = _yeo_johnson_lambdas(finite_or_nan, _constant_mask(var, mean, count), count)

    transformed = _yeo_johnson(finite_or_nan, lambdas)
    mean = transformed.nansum(dim=-2, keepdim=True).div_(count)
    var = transformed.sub_(mean).square_().nansum(-2, keepdim=True)
    var /= count
    scale = var.sqrt()
    scale[_constant_mask(var, mean, count)] = 1.0
    return lambdas, mean, scale


def power_apply(x: Tensor, lambdas: Tensor, mean: Tensor, scale: Tensor) -> Tensor:
    """The z-scored transform; a query cell far outside the fitted range may overflow and gets the largest float."""
    bound = torch.finfo(x.dtype).max
    return _yeo_johnson(x, lambdas).sub_(mean).div_(scale).clamp_(min=-bound, max=bound)


def robust_fit(x: Tensor) -> tuple[Tensor, Tensor]:
    """Median and interquartile range (1 where it is zero) of the finite values. Based on
    sdm/processing/numerical/robust_scale.py::RobustScale."""
    finite_or_nan = x.masked_fill(~_isfinite(x), torch.nan)
    q = finite_or_nan.new_tensor([0.25, 0.5, 0.75])
    size = _chunk_size(x.size(-1), x[..., :1].numel() * 4 * 8, x.device)
    lower, median, upper = torch.cat(
        [chunk.nanquantile(q, dim=-2, keepdim=True) for chunk in finite_or_nan.split(size, dim=-1)], dim=-1)
    return median, torch.where(lower == upper, 1.0, upper - lower)


def robust_apply(x: Tensor, median: Tensor, scale: Tensor) -> Tensor:
    """The scaled values, then x / sqrt(1 + (x / 3)^2). Based on robust_scale.py and
    sdm/processing/numerical/clip.py::Clip (method "saturate")."""
    bound = 3.0
    x = (x - median).div_(scale)
    limit = torch.finfo(x.dtype).max ** 0.5 / 2  # keeps the square finite
    unit = x.div(bound).clamp_(-limit, limit)
    return unit.square().add_(1).rsqrt_().mul(unit).mul_(bound)


def rank_fit(x: Tensor) -> tuple[Tensor, Tensor]:
    """The knots of every column: values [B, C, knots] in ascending order and their mid-rank probabilities (L + R) /
    (2 N), L and R the finite values strictly below and at or below, N their number. With more than MAX_KNOTS rows:
    the distinct values if they fit, else the rows whose probabilities are closest to evenly spaced normal quantiles.
    NaN for a column without a finite value. Based on sdm/processing/numerical/rank_gaussian.py::RankGaussian."""
    size = _chunk_size(x.size(-1), x[..., :1].numel() * 10 * x.dtype.itemsize, x.device)
    knots = []
    for chunk in x.split(size, dim=-1):
        num_rows = chunk.size(-2)
        columns = chunk.movedim(-1, -2)  # [B, C, rows]
        finite = _isfinite(columns)
        count = finite.sum(dim=-1, keepdim=True)
        values = columns.masked_fill(~finite, torch.inf)
        values = values.sort(dim=-1).values.contiguous()
        left = torch.searchsorted(values, values, right=False)
        right = torch.searchsorted(values, values, right=True)
        probabilities = (left + right).to(values.dtype) / (2 * count.clamp_min(1))
        probabilities.clamp_(max=1 - torch.finfo(x.dtype).eps)  # one would have an infinite normal quantile
        last = (count - 1).clamp_min(0)
        rows = torch.arange(num_rows, device=values.device)
        if num_rows <= MAX_KNOTS:
            positions = rows.minimum(last)
        else:
            # Up to MAX_KNOTS distinct values: the first row of each, padded with the last value.
            distinct = (left == rows).cumsum(dim=-1).sub_(1)
            num_distinct = distinct.gather(-1, last) + 1
            steps = torch.arange(MAX_KNOTS, device=values.device)
            positions = torch.searchsorted(distinct, steps.minimum(num_distinct - 1))
            # More: the rows nearest to normal quantiles spaced evenly between the extremes.
            lower = _ndtri(probabilities[..., :1])
            upper = _ndtri(probabilities.gather(-1, last))
            quantiles = torch.special.ndtr(lower.lerp(upper, steps.to(probabilities.dtype) / (MAX_KNOTS - 1)))
            above = torch.searchsorted(probabilities, quantiles).minimum(last)
            below = (above - 1).clamp_(min=0)
            closer = (quantiles - probabilities.gather(-1, below)) < (probabilities.gather(-1, above) - quantiles)
            spaced = torch.where(closer, below, above)
            spaced[..., :1] = 0
            spaced[..., -1:] = last
            positions = torch.where(num_distinct <= MAX_KNOTS, positions, spaced)
        missing = count == 0
        knots.append((values.gather(-1, positions).masked_fill_(missing, torch.nan),
                      probabilities.gather(-1, positions).masked_fill_(missing, torch.nan)))
    values, probabilities = zip(*knots, strict=True)
    return torch.cat(values, dim=-2), torch.cat(probabilities, dim=-2)


def _interpolate(x: Tensor, knots: Tensor, heights: Tensor) -> Tensor:
    """Piecewise linear interpolation of x [F, N] through (knots, heights) [F, Q], constant outside the knots. Based
    on sdm/processing/numerical/quantile.py::_batched_interp."""
    n = knots.shape[-1]
    if n == 1:
        return torch.where(knots.isnan(), torch.nan, heights).expand_as(x)
    idx = torch.searchsorted(knots, x, right=True).clamp(1, n - 1)
    x0, x1 = knots.gather(1, idx - 1), knots.gather(1, idx)
    y0, y1 = heights.gather(1, idx - 1), heights.gather(1, idx)
    denom = x1 - x0
    flat = denom == 0
    weight = (x - x0).div_(denom.masked_fill_(flat, 1)).masked_fill_(flat, 0)
    result = torch.lerp(y0, y1, weight)
    result = torch.where(x <= knots[:, :1], heights[:, :1], result)
    return torch.where(x >= knots[:, -1:], heights[:, -1:], result)


def rank_apply(x: Tensor, values: Tensor, probabilities: Tensor) -> Tensor:
    """The normal quantiles of the interpolated probabilities, NaN kept. Based on rank_gaussian.py."""
    columns = x.movedim(-1, -2)  # [B, C, rows]
    values, probabilities = values.flatten(end_dim=-2), probabilities.flatten(end_dim=-2)
    out = torch.empty_like(x)
    size = _chunk_size(columns.size(-1), columns[..., :1].numel() * 12 * values.itemsize, x.device)
    for rows, part in zip(columns.split(size, dim=-1), out.split(size, dim=-2), strict=True):
        quantiles = _interpolate(rows.flatten(end_dim=-2).contiguous(), values, probabilities)
        part.copy_(_ndtri(quantiles).reshape(rows.shape).mT).masked_fill_(rows.isnan().mT, torch.nan)
    return out


def clip_sigma_fit(x: Tensor, threshold: float = 4.0) -> tuple[Tensor, Tensor]:
    """mean -+ threshold * std of the finite values that lie within that interval of all finite values (sample std, at
    least 1e-6). Based on sdm/processing/numerical/sigma_clip.py::ClipSigma, after TabICL's OutlierRemover."""
    finite = _isfinite(x)
    count_finite = finite.sum(dim=-2, keepdim=True)
    finite_or_nan = x.masked_fill(~finite, torch.nan)
    mean = finite_or_nan.nansum(-2, keepdim=True).div_(count_finite)
    mean.masked_fill_(mean.isnan(), 0.0)
    var = finite_or_nan.sub_(mean).square_().nansum(-2, keepdim=True)
    del finite_or_nan
    var /= (count_finite - 1).clamp_(min=1)
    std = var.sqrt().clamp(min=1e-6)

    keep = (x >= mean - threshold * std).logical_and_(x <= mean + threshold * std)
    keep &= finite
    count = keep.sum(dim=-2, keepdim=True)
    kept_mean = torch.where(keep, x, 0.0).sum(-2, keepdim=True)
    kept_mean /= count.clamp(min=1)
    centered = x.sub(kept_mean).masked_fill_(~keep, 0.0)
    kept_var = centered.square_().sum(-2, keepdim=True) / (count - 1).clamp(min=1)
    kept_std = kept_var.sqrt().clamp(min=1e-6)

    mean = torch.where(count > 0, kept_mean, mean)
    std = torch.where(count > 0, kept_std, std)
    return mean - threshold * std, mean + threshold * std


def clip_sigma_apply(x: Tensor, lower: Tensor, upper: Tensor) -> Tensor:
    """x clamped to [lower - log1p|x|, upper + log1p|x|]. Based on sigma_clip.py (method "log")."""
    out = torch.empty_like(x)
    size = _chunk_size(x.size(-2), math.prod(x.size()[:-2]) * x.size(-1) * x.element_size(), x.device)
    for part, clipped in zip(x.split(size, dim=-2), out.split(size, dim=-2), strict=True):
        log_abs = part.abs().log1p_()
        torch.sub(lower, log_abs, out=clipped)
        torch.maximum(clipped, part, out=clipped)
        torch.minimum(log_abs.add_(upper), clipped, out=clipped)
    return out


OPTIONS: dict[str, tuple[Callable, Callable] | None] = {
    "identity": None,
    "power": (power_fit, power_apply),
    "robust": (robust_fit, robust_apply),
    "rank": (rank_fit, rank_apply),
}


# --- the members' tables ---


@dataclass
class _Tables:
    """The tables of the E members while they are processed: tables of one shape and column set are stacked in one
    group, and members may share a table. Based on sdm/ensemble.py::EnsembleTable (see the module docstring for why
    the grouping is kept)."""

    data: list[Tensor]  # per group [B, rows, C]
    columns: list[tuple[tuple[int, str], ...]]  # per group its columns: (feature index, "value" / "count" / "code")
    where: list[tuple[int, int]]  # per member (group, position in the group)

    def member(self, k: int) -> Tensor:
        group, position = self.where[k]
        return self.data[group][position]

    def replace(self, data: list[Tensor], columns: list | None = None) -> _Tables:
        return _Tables(data, self.columns if columns is None else columns, self.where)

    def select(self, members: list[int]) -> _Tables:
        """The tables of some members: a view of a group where their positions are evenly spaced, a copy otherwise."""
        if members == list(range(len(self.where))):
            return self
        where = [self.where[k] for k in members]
        positions: dict[int, list[int]] = {}
        for group, position in where:
            if position not in positions.setdefault(group, []):
                positions[group].append(position)
        data = []
        for group, chosen in positions.items():
            stack = self.data[group]
            step = chosen[1] - chosen[0] if len(chosen) > 1 else 1
            if chosen == list(range(stack.size(0))):
                data.append(stack)
            elif step > 0 and chosen == list(range(chosen[0], chosen[0] + step * len(chosen), step)):
                data.append(stack[chosen[0]:chosen[0] + step * len(chosen):step])
            else:
                data.append(torch.stack([stack[position] for position in chosen], dim=0))
        order = list(positions)
        return _Tables(data, [self.columns[group] for group in order],
                       [(order.index(group), positions[group].index(position)) for group, position in where])

    def repack(self, tables: Sequence[Tensor], columns: Sequence[tuple], table_of: Sequence[int],
               keys: Sequence | None = None) -> _Tables:
        """New tables [rows, C] in place of the old ones, table_of[k] the table of member k: within every present
        group, the tables of equal shape and columns (and equal keys, if given) become one group each."""
        data, new_columns, where = [], [], [(-1, -1)] * len(self.where)
        for old in range(len(self.data)):
            members = [k for k, (group, _) in enumerate(self.where) if group == old]
            alike: dict[tuple, list[int]] = {}
            for t in dict.fromkeys(table_of[k] for k in members):
                key = (columns[t], tables[t].shape, None if keys is None else keys[t])
                alike.setdefault(key, []).append(t)
            place = {}
            for stacked in alike.values():
                place.update({t: (len(data), position) for position, t in enumerate(stacked)})
                data.append(tables[stacked[0]].unsqueeze(0) if len(stacked) == 1
                            else torch.stack([tables[t] for t in stacked], dim=0))
                new_columns.append(columns[stacked[0]])
            for k in members:
                where[k] = place[table_of[k]]
        return _Tables(data, new_columns, where)


def _take_columns(x: Tensor, kept: tuple[int, ...]) -> Tensor:
    """The columns `kept` of x [..., C]. Based on sdm/tensor/table.py::TableTensor.select_columns."""
    if len(kept) == x.size(-1):
        return x
    if len(kept) <= 1:
        return x.narrow(-1, kept[0] if kept else 0, len(kept))
    return x.gather(-1, torch.tensor(kept, device=x.device).expand(*x.shape[:-1], -1))


def _moved(state, device):
    """The tensors in nested lists, tuples and dicts on `device`."""
    if isinstance(state, Tensor):
        return state.to(device)
    if isinstance(state, dict):
        return {key: _moved(value, device) for key, value in state.items()}
    if isinstance(state, (list, tuple)):
        return type(state)(_moved(value, device) for value in state)
    return state


class _NumericalSteps:
    """Steps 2 to 6 of the module docstring for one branch. Every step runs per group of tables; with fit=True it
    computes its statistics from the tables first and keeps them in `state` (per group, None for a group without
    columns), with fit=False it applies the kept ones."""

    def __init__(self, options: tuple[str, ...]):
        self.options = options
        self.state: dict = {}

    def run(self, x: _Tables, fit: bool) -> _Tables:
        x = self.drop_constants(self.cast(x), fit)
        x = self.standardize(x, fit)
        x = self.transform_options(x, fit)
        return self.clip_sigma(x, fit)

    def _step(self, name, x: _Tables, fit: bool, fit_fn: Callable, apply_fn: Callable) -> _Tables:
        if fit:
            self.state[name] = [fit_fn(data) if data.size(-1) else None for data in x.data]
        return x.replace([data if statistics is None else apply_fn(data, *statistics)
                          for data, statistics in zip(x.data, self.state[name], strict=True)])

    def cast(self, x: _Tables) -> _Tables:
        """Step 2. In float32 a few huge outliers would collapse the z-scores of all other rows onto one value. MPS
        has no float64. Based on sdm/processing/numerical/cast.py."""
        return x.replace([data.to(torch.float32 if data.device.type == "mps" else torch.float64) for data in x.data])

    def drop_constants(self, x: _Tables, fit: bool) -> _Tables:
        """Step 3, per member. Based on sdm/processing/numerical/constant.py::DropConstantColumns."""
        if fit:
            masks = [informative_columns(data).tolist() for data in x.data]
            self.state["kept"] = [tuple(j for j, keep in enumerate(masks[group][position]) if keep)
                                  for group, position in x.where]
        kept = self.state["kept"]
        if len(set(kept)) == 1:  # the groups stay as they are
            return x.replace([_take_columns(data, kept[0]) for data in x.data],
                             [tuple(columns[j] for j in kept[0]) for columns in x.columns])
        # Members with their own rows may keep different columns: those that keep the same ones form a group.
        return x.repack([_take_columns(x.member(k), kept[k]) for k in range(len(kept))],
                        [tuple(x.columns[x.where[k][0]][j] for j in kept[k]) for k in range(len(kept))],
                        range(len(kept)))

    def standardize(self, x: _Tables, fit: bool) -> _Tables:
        """Step 4: the z-score (Standardize(eps=1e-6)), then the clamp (sdm/processing/numerical/clip.py)."""
        return self._step("standardize", x, fit, lambda data: standardize_fit(data, 1e-6),
                          lambda data, mean, scale: standardize_apply(data, mean, scale).clamp(-100.0, 100.0))

    def transform_options(self, x: _Tables, fit: bool) -> _Tables:
        """Step 5: every option on the tables of its members together. Based on
        sdm/processing/common/choice.py::Choice (method "round_robin")."""
        members = len(x.where)
        tables, columns, table_of, seen = [], [], [0] * members, {}
        for o, option in enumerate(self.options[:members]):
            chosen = list(range(o, members, len(self.options)))
            out = x.select(chosen)
            if OPTIONS[option] is not None:
                out = self._step(("option", o), out, fit, *OPTIONS[option])
            for i, k in enumerate(chosen):
                if (o, out.where[i]) not in seen:
                    seen[o, out.where[i]] = len(tables)
                    tables.append(out.member(i))
                    columns.append(out.columns[out.where[i][0]])
                table_of[k] = seen[o, out.where[i]]
        return x.repack(tables, columns, table_of)

    def clip_sigma(self, x: _Tables, fit: bool) -> _Tables:
        """Step 6."""
        return self._step("clip_sigma", x, fit, clip_sigma_fit, clip_sigma_apply)


class _Categories:
    """Step 1 of the module docstring for the categorical columns: values -> codes and count columns. The values of a
    column are first numbered by the sorted values of the whole table of fit (vocabulary), then renumbered per context
    table by the values that its rows hold (lookup). Based on sdm/processing/categorical/align.py::AlignCategories
    (sort_by "value"), count.py::AddCategoryCounts and sdm/processing/common/to_numerical.py::ToNumerical."""

    def __init__(self, cat_idx: list[int]):
        self.cat_idx = cat_idx

    def index(self, X: np.ndarray, device, fit: bool) -> Tensor:
        """(rows, columns) int64: the index of every cell's value in the vocabulary of its column, -1 for a missing
        cell and for a value outside the vocabulary (0.0 and -0.0 are one value, infinities are values)."""
        if fit:
            self.vocabulary = [np.unique(X[~np.isnan(X[:, j]), j]) for j in self.cat_idx]
        index = np.full((len(X), len(self.cat_idx)), -1, dtype=np.int64)
        for i, (j, values) in enumerate(zip(self.cat_idx, self.vocabulary, strict=True)):
            if len(values):
                position = np.searchsorted(values, X[:, j]).clip(max=len(values) - 1)
                index[:, i] = np.where(values[position] == X[:, j], position, -1)
        return torch.as_tensor(index, device=device)

    def codes(self, x: _Tables, fit: bool) -> _Tables:
        """Vocabulary indices -> codes of the member's context. Tables that hold the whole vocabulary in every column
        form one group, any other table is a group of its own."""
        index = x.data[0]  # the raw tables are one group [B, rows, columns]
        observed_rows = index >= 0
        position = index.clamp_min(0)
        if fit:
            self.lookup, sizes = [], []
            for i, values in enumerate(self.vocabulary):
                counts = index.new_zeros((index.size(0), max(len(values), 1)))
                counts.scatter_add_(1, position[..., i], observed_rows[..., i].long())
                observed = counts > 0
                self.lookup.append(torch.where(observed, observed.cumsum(1) - 1, -1))
                sizes.append(observed.sum(1).tolist())
            self.sizes = list(zip(*sizes, strict=True))  # per table: the number of values of every column
        codes = torch.full_like(index, -1)
        for i, lookup in enumerate(self.lookup):
            codes[..., i] = torch.where(observed_rows[..., i], lookup.gather(1, position[..., i]), -1)
        whole = tuple(len(values) for values in self.vocabulary)
        out = x.repack([codes[b] for b in range(len(codes))], x.columns * len(codes), [b for _, b in x.where],
                       keys=[None if self.sizes[b] == whole else b for b in range(len(codes))])
        self.group_sizes = [self.sizes[x.where[out.where.index((g, 0))][1]] for g in range(len(out.data))]
        return out

    def numbers(self, x: _Tables, fit: bool) -> _Tables:
        """The count columns and the codes as float32: log1p of the number of context rows per code."""
        if fit:
            self.counts = []
            for codes, sizes in zip(x.data, self.group_sizes, strict=True):
                counted = tuple(i for i, size in enumerate(sizes) if size > COUNT_ABOVE)
                if not counted:
                    self.counts.append(None)
                    continue
                size = torch.tensor([sizes[i] for i in counted], device=codes.device)
                slots = self._slots(codes, counted, size)
                counts = torch.zeros((codes.size(0), len(counted), max(sizes[i] for i in counted) + 1),
                                     dtype=torch.long, device=codes.device)
                counts.scatter_add_(-1, slots, torch.ones_like(slots))
                self.counts.append((counted, size, counts.to(torch.float32).log1p()))
        data, columns = [], []
        for codes, names, state in zip(x.data, x.columns, self.counts, strict=True):
            numbers = codes.to(torch.float32)
            if state is not None:
                counted, size, log_counts = state
                rows = log_counts.gather(-1, self._slots(codes, counted, size)).transpose(-2, -1)
                numbers = torch.cat((rows, numbers), dim=-1)
                names = tuple((names[i][0], "count") for i in counted) + names
            data.append(numbers)
            columns.append(names)
        return x.replace(data, columns)

    @staticmethod
    def _slots(codes: Tensor, counted: tuple[int, ...], size: Tensor) -> Tensor:
        """[B, counted columns, rows]: the code, or the slot behind the column's last code for code -1."""
        codes = _take_columns(codes, counted)
        return torch.where(codes >= 0, codes, size).transpose(-2, -1)

    def run(self, x: _Tables, fit: bool) -> _Tables:
        return self.numbers(self.codes(x, fit), fit)


# --- the ensemble ---


class ProcessedMembers:
    """The members of one table: fit(X, y, cat_idx, rows) computes everything the module docstring describes, in
    x_context[k] (rows, W_k) float32, masks[k] (W_k,) bool, y_context[k] (the member's class codes int64, or its
    z-scored and sign-flipped targets float32) and classes[k] (classification: the class ids by code, as strings);
    width is the largest number of columns of a member before the cut to MAX_COLUMNS. transform(X) gives the query rows
    of every member; class_output and quantile_output combine the network's outputs.
    `options`: the transform of member k is options[k % len(options)]. The generator is seeded with `seed` on
    `device`. target_step=False: regression targets are not processed, y_context stays empty and nothing is drawn for
    them."""

    def __init__(self, num_members: int, seed: int, device, task: str, *, options: Sequence[str] = SDM_OPTIONS,
                 target_step: bool = True):
        if task not in ("classification", "regression"):
            raise ValueError(f"task must be classification or regression, got {task!r}")
        if num_members < 1:
            raise ValueError(f"num_members must be positive, got {num_members!r}")
        if not options or any(option not in OPTIONS for option in options):
            raise ValueError(f"options must be names out of {', '.join(OPTIONS)}, got {options!r}")
        self.num_members, self.seed, self.task = int(num_members), int(seed), task
        self.device = torch.device(device)
        self.options, self.target_step = tuple(options), target_step

    def fit(self, X, y, cat_idx=None, rows: np.ndarray | None = None) -> ProcessedMembers:
        """X (n, C) float, NaN missing; cat_idx: the categorical columns (any numeric codes); y (n,) class ids or
        floats, (n, 1) is taken too; rows (E, c): each member's own context rows, None: every row is every member's
        context."""
        X, y = np.asarray(X, dtype=np.float32), np.asarray(y)
        if y.shape not in ((len(X),), (len(X), 1)):
            raise ValueError(f"y must hold one value for each of the {len(X)} rows of X, got shape {y.shape}")
        y = y.reshape(-1)
        if rows is not None and len(rows) != self.num_members:
            raise ValueError(f"rows must hold the context rows of {self.num_members} members, got {len(rows)}")
        categorical = set() if cat_idx is None else {int(j) for j in cat_idx}
        if not categorical <= set(range(X.shape[1])):
            raise ValueError(f"cat_idx {sorted(categorical)} holds columns that X with {X.shape[1]} columns does not")
        self.cat_idx = [j for j in range(X.shape[1]) if j in categorical]
        self.num_idx = [j for j in range(X.shape[1]) if j not in categorical]
        self.stacked = rows is not None
        generator = torch.Generator(device=self.device).manual_seed(self.seed)
        self.numerical, self.categorical = _NumericalSteps(self.options), _NumericalSteps(self.options)
        self.categories = _Categories(self.cat_idx)
        index = None if rows is None else torch.as_tensor(np.asarray(rows), dtype=torch.int64, device=self.device)
        with torch.no_grad(), torch.autocast(self.device.type, enabled=False):
            self._fit_targets(X, y, index, generator)
            x = self._branches(X, True, index)
            self._draw_signs(x, generator)
            self._draw_columns(x, generator)
            self.x_context = self._assemble(x, len(X) if index is None else index.shape[1])
        return self

    def _fit_targets(self, X: np.ndarray, y: np.ndarray, index: Tensor | None, generator: torch.Generator) -> None:
        """y_context, classes and the draws of the targets."""
        self.y_context, self.classes = [], []
        if self.task == "classification":
            # Based on sdm/processing/categorical/{align.py::AlignCategories, shuffle.py::ShuffleCategories}.
            classes, codes = np.unique(y.astype(np.int64), return_inverse=True)
            codes = torch.as_tensor(codes, dtype=torch.int64, device=self.device)
            unused: dict[int, Tensor] = {}  # number of classes -> the offsets not dealt yet
            for k in range(self.num_members):
                present, code = torch.unique(codes if index is None else codes[index[k]], return_inverse=True)
                n = len(present)
                shift = torch.arange(n, device=self.device)
                if n > 1:
                    if len(unused.get(n, ())) == 0:
                        unused[n] = torch.randperm(n, generator=generator, device=self.device)
                    offset, unused[n] = unused[n][:1], unused[n][1:]
                    shift = (shift - offset) % n
                self.y_context.append(shift[code])
                self.classes.append(tuple(str(c) for c in classes[present[shift.argsort()].cpu().numpy()].tolist()))
            return
        if not self.target_step:
            return
        # Based on sdm/processing/numerical/{standardize.py::Standardize, flip_sign.py::FlipSign}. The target is cut
        # out of the row-major float32 block of the numerical columns and the target, so that it has sdm's stride (X
        # may be column-major, and np.concatenate would keep that).
        with np.errstate(over="ignore"):  # a target beyond float32 becomes infinite
            y = y.astype(np.float64).astype(np.float32)
        block = np.ascontiguousarray(np.concatenate([X[:, self.num_idx], y[:, None]], axis=1))
        target = torch.as_tensor(block, device=self.device).narrow(-1, len(self.num_idx), 1)
        if index is None:
            target = target.unsqueeze(0)
            target = target.expand(self.num_members, *target.size()[1:])
        else:
            target = target[index.flatten()].unflatten(0, index.shape)
        target = standardize_apply(target, *standardize_fit(target, 0.0))
        signs = [target.new_empty((1, 1)).bernoulli_(0.5, generator=generator).mul_(-2).add_(1) for _ in target]
        self.y_context = list((target * torch.stack(signs)).squeeze(-1))

    def _branches(self, X: np.ndarray, fit: bool, index: Tensor | None = None) -> list[_Tables]:
        """Steps 1 to 6 for the rows X, per branch with columns: numerical, then categorical."""
        out = []
        if self.num_idx:
            values = torch.as_tensor(X[:, self.num_idx].copy(order="C"), device=self.device)
            out.append(self.numerical.run(self._raw(values, self.num_idx, "value", index), fit))
        if self.cat_idx:
            values = self.categories.index(X, self.device, fit)
            x = self.categories.run(self._raw(values, self.cat_idx, "code", index), fit)
            out.append(self.categorical.run(x, fit))
        return out

    def _raw(self, values: Tensor, columns: list[int], kind: str, index: Tensor | None) -> _Tables:
        """The members' unprocessed tables, one group: one table for all of them, or one per member under the context
        cap (its own context rows index[k]; every member the same query rows)."""
        if not self.stacked:
            values, where = values.unsqueeze(0), [(0, 0)] * self.num_members
        else:
            values = (values.expand(len(self.x_context), *values.size()) if index is None
                      else values[index.flatten()].unflatten(0, index.shape))
            where = [(0, k) for k in range(values.size(0))]
        return _Tables([values], [tuple((j, kind) for j in columns)], where)

    def _draw_signs(self, x: list[_Tables], generator: torch.Generator) -> None:
        """Step 7: signs[k] (1, W) of +-1 for the numerical columns member k has left. Based on
        sdm/processing/numerical/flip_sign.py::FlipSign."""
        self.signs = []
        if self.num_idx:
            for k in range(len(x[0].where)):
                sign = x[0].member(k).new_empty((1, x[0].member(k).size(-1)))
                self.signs.append(sign.bernoulli_(0.5, generator=generator).mul_(-2).add_(1))

    def _draw_columns(self, x: list[_Tables], generator: torch.Generator) -> None:
        """Step 8: columns[k], the places of member k's columns in its branches side by side, and masks[k]. Based on
        sdm/processing/common/{shuffle.py::ShuffleColumns (method "latin"), select.py::SelectColumns}."""
        kinds = [[kind for tables in x for _, kind in tables.columns[tables.where[k][0]]]
                 for k in range(self.num_members)]
        widths = [len(kind) for kind in kinds]
        if max(widths) > 0:
            base_rank = torch.randperm(max(widths), generator=generator, device=self.device)
            row_rank = torch.randperm(max(widths), generator=generator, device=self.device)
        self.width = max(widths)
        self.columns, self.masks = [], []
        for k, width in enumerate(widths):
            permutation = torch.arange(width, device=self.device)
            if width > 1:
                base, rows = base_rank[base_rank < width], row_rank[row_rank < width]
                permutation = base[(k % width - rows) % width]
            self.columns.append(permutation[:MAX_COLUMNS])
            is_code = torch.tensor([kind == "code" for kind in kinds[k]], dtype=torch.bool, device=self.device)
            self.masks.append(is_code[self.columns[k]])

    def _assemble(self, x: list[_Tables], rows: int) -> list[Tensor]:
        """Steps 7 and 8 applied: per member (rows, W_k) float32."""
        if not x:  # a table without columns
            return [torch.empty((rows, 0), device=self.device) for _ in self.columns]
        out = []
        for k, columns in enumerate(self.columns):
            parts = [tables.member(k) for tables in x]
            if self.signs:
                parts[0] = parts[0] * self.signs[k]
            table = parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)
            out.append(table.index_select(-1, columns).to(torch.float32))
        return out

    def transform(self, X) -> list[Tensor]:
        """The query rows X (R, C) of every member: (R, W_k) float32 each."""
        with torch.no_grad(), torch.autocast(self.device.type, enabled=False):
            X = np.asarray(X, dtype=np.float32)
            return self._assemble(self._branches(X, False), len(X))

    def class_output(self, logits: list[Tensor]) -> Tensor:
        """Member class logits (R, K) each, column j the class the member coded j -> (R, K) probabilities of the
        classes in ascending order: the mean of the logits over members, softmax. The members must have the same
        classes. Based on sdm/processing/output/{reduce.py::AverageEstimators, softmax.py::Softmax}, which run in
        the class order of member 0."""
        first = self.classes[0]
        if any(set(classes) != set(first) for classes in self.classes):
            raise ValueError("the members' contexts hold different sets of classes, their logits cannot be averaged")
        with torch.no_grad(), torch.autocast(self.device.type, enabled=False):
            aligned = []
            for classes, out in zip(self.classes, logits, strict=True):
                if out.shape[-1] != len(classes):
                    raise ValueError(f"expected {len(classes)} logits per row, got {out.shape[-1]}")
                order = torch.tensor([classes.index(c) for c in first], device=out.device)
                aligned.append(out.float().index_select(-1, order))
            mean = aligned[0] if len(aligned) == 1 else torch.stack(aligned).mean(dim=0)
            probabilities = torch.softmax(mean / 1.0, dim=-1).reshape(-1, len(first))
        return probabilities[:, torch.as_tensor(np.argsort([int(c) for c in first]), device=probabilities.device)]

    def quantile_output(self, quantiles: list[Tensor]) -> Tensor:
        """Member quantiles (R, Q) each -> (R, Q): sorted per member, then the trimmed mean over members. Based on
        sdm/processing/output/{sort.py::SortQuantiles, reduce.py::AverageEstimators (trim_fraction 0.2)}."""
        with torch.no_grad(), torch.autocast(self.device.type, enabled=False):
            out = torch.stack([q.float() for q in quantiles]).sort(dim=-1).values
            if len(out) == 1:
                return out[0].reshape(-1, out.size(-1))
            cut = int(TRIM_FRACTION * len(out))
            if cut > 0:
                out = out.sort(dim=0).values[cut:len(out) - cut]
            return out.mean(dim=0).reshape(-1, out.size(-1))

    def to(self, device) -> ProcessedMembers:
        """Move every fitted tensor to `device`; later calls run there."""
        self.device = torch.device(device)
        for name in ("x_context", "masks", "y_context", "signs", "columns"):
            setattr(self, name, _moved(getattr(self, name, []), self.device))
        if hasattr(self, "numerical"):
            for part in (self.numerical, self.categorical):
                part.state = _moved(part.state, self.device)
            for name in ("lookup", "counts"):
                if hasattr(self.categories, name):
                    setattr(self.categories, name, _moved(getattr(self.categories, name), self.device))
        return self
