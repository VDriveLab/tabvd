"""The network of every architecture on its own: the model interface of both tasks (prediction, training logits, bin
targets, gradient checkpointing), the read-out functions, and the neighbour statistics of v1.0."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F
from tiny import TINY_NETWORKS, tiny_model

import tabvd
from tabvd.architectures import ARCHITECTURES, tabvd_v0_3b, tabvd_v1_0

TASKS = ["classification", "regression"]
CLASSES = {"tabvd_v0_3b": (tabvd_v0_3b.TabVDV0p3b, tabvd_v0_3b.TabVDV0p3bModel, tabvd_v0_3b.TabVDV0p3bConfig),
           "tabvd_v1_0": (tabvd_v1_0.TabVDV1p0, tabvd_v1_0.TabVDV1p0Model, tabvd_v1_0.TabVDV1p0Config)}


def inputs(task: str, b: int = 2, rows: int = 30, cols: int = 4, c: int = 20, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(b, rows, cols, generator=g)
    x[0, 3, 1] = float("nan")
    if task == "classification":
        y = torch.randint(0, 5, (b, c), generator=g).float()
    else:
        y = torch.randn(b, c, generator=g)
    return x, y, c


def test_load_gives_the_registered_architecture(arch_file, architecture):
    model = tabvd.load_network(arch_file, "classification")
    module, sizes = ARCHITECTURES[architecture], TINY_NETWORKS[architecture]
    net, interface, config = CLASSES[architecture]
    assert type(model) is interface and type(model.net) is net and type(model.config) is module.Config is config
    assert model.num_outputs == sizes["num_classes"]
    assert model.architecture == architecture and model.config == module.parse_config(sizes)
    assert model.num_bins == 100 and model.gradient_checkpointing is False
    assert tabvd.load_network(arch_file, "regression").num_outputs == sizes["num_quantiles"]


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_output_shapes(arch_file, task):
    model = tabvd.load_network(arch_file, task)
    x, y, c = inputs(task)
    with torch.no_grad():
        out = model((x, y), context_size=c)
        masked = model((x, y), context_size=c, cat_mask=torch.tensor([[False, True, False, False]]))
        ready = model((x.nan_to_num(), y), context_size=c, standardized=True)
    width = model.num_outputs
    assert out.shape == masked.shape == ready.shape == (2, 30 - c, width)
    assert out.dtype == torch.float32 and torch.isfinite(out).all()
    assert not torch.equal(out, masked)  # the categorical mask reaches the network
    if task == "regression":  # quantiles: sorted, inside the context range
        assert (out.diff(dim=-1) >= 0).all()
        assert (out >= y.min(-1).values[:, None, None] - 1e-6).all()
        assert (out <= y.max(-1).values[:, None, None] + 1e-6).all()


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_outputs_depend_on_the_features_and_the_labels(arch_file, task):
    """The test network is not degenerate: other features or other labels give other outputs, and the outputs
    differ between query rows. Tests that compare predictions would pass on a constant network otherwise."""
    model = tabvd.load_network(arch_file, task)
    x, y, c = inputs(task)
    other_x, other_y = x.clone(), y.clone()
    other_x[:, c:] = other_x[:, c:].flip(-1) + 1.0
    other_y[:, 0] = other_y[:, 0] + 1.0
    with torch.no_grad():
        out = model((x.clone(), y), context_size=c)
        assert (out - model((other_x, y), context_size=c)).abs().max() > 1e-3
        assert (out - model((x.clone(), other_y), context_size=c)).abs().max() > 1e-3
    assert (out[:, 0] - out[:, 1]).abs().max() > 1e-3


def test_two_tables_in_a_batch_are_independent(arch_file):
    model = tabvd.load_network(arch_file, "classification")
    x, y, c = inputs("classification")
    with torch.no_grad():
        both = model((x.clone(), y), context_size=c)
        second = model((x[1:].clone(), y[1:]), context_size=c)
    assert torch.allclose(both[1:], second, rtol=1e-5, atol=1e-6)


def test_input_checks(arch_file):
    model = tabvd.load_network(arch_file, "classification")
    x, y, c = inputs("classification")
    with pytest.raises(ValueError, match="context_size must lie"):
        model((x, y), context_size=0)
    with pytest.raises(ValueError, match="context_size must lie"):
        model((x, y), context_size=31)
    with pytest.raises(ValueError, match="at most 8 classes"):
        model((x, y + 8), context_size=c)
    with pytest.raises(ValueError, match="negative, fractional or non-finite"):
        model((x, y + 0.5), context_size=c)
    reg = tabvd.load_network(arch_file, "regression")
    with pytest.raises(ValueError, match="non-finite regression targets"):
        reg((x, y * float("inf")), context_size=c)


def test_bins_and_quantiles(architecture):
    module = ARCHITECTURES[architecture]
    y = torch.tensor([[0.0, 1.0, 1.0, 2.0, 5.0]])
    bins = module.target_bins(y, y, 4)
    assert bins.shape == (1, 5) and bins.min() >= 0 and bins.max() < 4
    probs = torch.full((1, 3, 4), 0.25)
    q = module.bin_quantiles(probs, y, 4, module.quantile_levels(9))
    assert q.shape == (1, 3, 9) and (q.diff(dim=-1) >= 0).all()
    assert q.min() >= 0.0 and q.max() <= 5.0
    assert torch.allclose(module.quantile_levels(999)[[0, -1]], torch.tensor([0.001, 0.999]))
    assert module.quantile_mean(torch.tensor([[3.0, 1.0, 2.0]])).item() == pytest.approx(2.0)


@pytest.mark.parametrize("task", TASKS)
def test_training_logits(arch_file, architecture, task):
    """output="logits": the class logits for classification; for regression the logits of the bin distribution,
    log(clamp(p, 1e-5) + 3e-5), whose p gives the quantiles of the prediction path."""
    module = ARCHITECTURES[architecture]
    model = tabvd.load_network(arch_file, task)
    x, y, c = inputs(task)
    with torch.no_grad():
        out = model((x.clone(), y), context_size=c)
        logits = model((x.clone(), y), context_size=c, output="logits")
    assert logits.dtype == torch.float32 and torch.isfinite(logits).all()
    if task == "classification":
        assert torch.equal(logits, out)
        return
    assert logits.shape == (2, 30 - c, model.num_bins) == (2, 10, 100)
    probs = logits.double().exp() - module.PROB_OFFSET  # clamp(p, 1e-5), no softmax
    assert (probs >= module.PROB_FLOOR - 1e-9).all()
    assert torch.allclose(probs.sum(-1), torch.ones(2, 10, dtype=torch.float64),
                          atol=model.num_bins * module.PROB_FLOOR)
    again = module.bin_quantiles(probs.float(), y, model.num_bins, module.quantile_levels(model.num_outputs))
    span = float((y.max(-1).values - y.min(-1).values).max())
    assert (again - out).abs().max() < 0.01 * span


@pytest.mark.parametrize("output", ["probs", "quantiles", "", 1])
def test_unknown_output_is_refused(arch_file, output):
    model = tabvd.load_network(arch_file, "regression")
    x, y, c = inputs("regression")
    with pytest.raises(ValueError, match="output must be None or 'logits'"):
        model((x, y), context_size=c, output=output)


def test_bin_targets(architecture):
    target_bins = ARCHITECTURES[architecture].target_bins
    reg = tiny_model("regression", architecture)
    g = torch.Generator().manual_seed(1)
    y_context = torch.randn(3, 40, generator=g)
    y_context[1, :20] = 0.5  # ties
    y = 3.0 * torch.randn(3, 25, generator=g)  # values outside the context range too
    bins = reg.bin_targets(y_context, y)
    assert bins.dtype == torch.int64 and bins.shape == (3, 25)
    assert torch.equal(bins, target_bins(y_context, y, 100))
    assert bins.min() >= 0 and bins.max() < 100
    assert torch.equal(reg.bin_targets(y_context, y_context), target_bins(y_context, y_context, 100))


def training_loss(model, x, y_context, y_query, c):
    """The training loss of the model interface: cross-entropy of output="logits" against the class ids
    (classification) or the bin targets (regression)."""
    logits = model((x, y_context), context_size=c, output="logits")
    target = y_query.long() if model.task == "classification" else model.bin_targets(y_context, y_query)
    return logits, F.cross_entropy(logits.flatten(0, 1), target.flatten())


@pytest.mark.parametrize("task", TASKS)
def test_gradient_checkpointing_gives_the_same_outputs_and_gradients(architecture, task, monkeypatch):
    calls = []
    module = ARCHITECTURES[architecture]
    original = module.checkpoint

    def counting(*args, **kwargs):
        calls.append(kwargs.get("use_reentrant"))
        return original(*args, **kwargs)

    monkeypatch.setattr(module, "checkpoint", counting)
    network = {"num_embedding_layers": 2, "num_icl_layers": 3}
    plain, ckpt = tiny_model(task, architecture, **network), tiny_model(task, architecture, **network)
    ckpt.gradient_checkpointing = True
    assert ckpt.net.gradient_checkpointing is True and plain.gradient_checkpointing is False
    g = torch.Generator().manual_seed(2)
    x = torch.randn(2, 36, 5, generator=g)
    x[0, 3, 1] = float("nan")
    c = 24
    if task == "classification":
        y = torch.randint(0, 4, (2, 36), generator=g).float()
    else:
        y = torch.randn(2, 36, generator=g)
    y_context, y_query = y[:, :c], y[:, c:]

    out_plain, loss_plain = training_loss(plain, x.clone(), y_context, y_query, c)
    loss_plain.backward()
    assert calls == []
    out_ckpt, loss_ckpt = training_loss(ckpt, x.clone(), y_context, y_query, c)
    assert calls == [False] * (2 + 3)  # every column / row block pair and every ICL layer, non-reentrant
    loss_ckpt.backward()
    assert torch.equal(out_ckpt, out_plain)  # the same statements on the CPU
    assert torch.allclose(loss_ckpt, loss_plain, rtol=1e-6, atol=1e-7)
    grads_plain = dict(plain.named_parameters())
    for name, p in ckpt.named_parameters():
        other = grads_plain[name].grad
        assert (p.grad is None) == (other is None), name
        if p.grad is not None:
            assert torch.allclose(p.grad, other, rtol=1e-5, atol=1e-7), name
    assert sum(p.grad is not None for p in ckpt.parameters()) > 10

    calls.clear()
    with torch.no_grad():  # predictions take the plain path with the flag set
        assert torch.equal(ckpt((x.clone(), y_context), context_size=c), plain((x.clone(), y_context), context_size=c))
    assert calls == []


# --- the neighbour statistics of v1.0 ---


def neighbour_table(rows: int = 40, queries: int = 12, seed: int = 0):
    """(x (2, rows + queries, 5), categorical mask (2, 5)): NaN cells, a column of ties, a categorical column with a
    category seen once and one never seen in the context, and a column that is all NaN in the context."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(2, rows + queries, 5, generator=g)
    x[..., 1] = x[..., 1].round()
    x[..., 2] = torch.randint(0, 3, x.shape[:2], generator=g).float()
    x[torch.rand(x.shape, generator=g) < 0.1] = float("nan")
    x[:, 5, 2] = x[:, rows, 2] = 7.0
    x[:, rows + 1, 2] = 8.0
    x[:, :rows, 3] = float("nan")
    x[:, rows:, 0] = torch.randn(2, queries, generator=g)
    return x, torch.tensor([[False, False, True, False, False], [False, True, True, False, False]])


def expected_statistics(x, labels, mask):
    """neighbour_windows by its definition, one cell at a time, in float64."""
    b, rows, cols = x.shape
    c, k = labels.shape[1:]
    x, labels = x.double(), labels.double()
    lifts = [torch.zeros(b, rows, cols, k, dtype=torch.float64) for _ in range(2)]
    counts = [torch.zeros(b, rows, cols, dtype=torch.float64) for _ in range(2)]
    for t in range(b):
        prior = labels[t].mean(0)
        for j in range(cols):
            column = x[t, :c, j]
            ordered = column[~column.isnan()].sort().values
            n = len(ordered)
            for r in range(rows):
                value = x[t, r, j]
                if n == 0 or value.isnan():
                    continue
                below, upto = int((ordered < value).sum()), int((ordered <= value).sum())
                for w, half in enumerate((max(4.0, n ** 0.5), 4.0)):
                    if mask[t, j]:
                        member = column == value
                    else:
                        lo = min(below, max(0, math.floor((below + upto) / 2 - half)))
                        hi = max(upto, min(n, math.ceil((below + upto) / 2 + half)))
                        member = (column >= ordered[min(lo, n - 1)]) & (column <= ordered[max(hi - 1, 0)])
                    if r < c:
                        member[r] = False
                    if member.any():
                        lifts[w][t, r, j] = labels[t][member].mean(0) - prior
                        counts[w][t, r, j] = member.sum()
    return lifts, counts


@pytest.mark.parametrize("matmul_rows", [1024, 10], ids=["matmul", "cumsum"])
@pytest.mark.parametrize("task", TASKS)
def test_neighbour_windows_follow_their_definition(task, matmul_rows, monkeypatch):
    monkeypatch.setattr(tabvd_v1_0, "NEIGHBOUR_MATMUL_ROWS", matmul_rows)
    x, mask = neighbour_table()
    g = torch.Generator().manual_seed(1)
    if task == "classification":
        labels = F.one_hot(torch.randint(0, 4, (2, 40), generator=g), 4)
    else:
        labels = torch.randn(2, 40, 1, generator=g)
    lifts, counts = tabvd_v1_0.neighbour_windows(x, labels, mask)
    for got, expected in zip([*lifts, *counts], [*(e for part in expected_statistics(x, labels, mask) for e in part)],
                             strict=True):
        assert got.dtype == torch.float32 and got.shape == expected.shape
        assert torch.allclose(got.double(), expected, atol=1e-5)
    assert (counts[0] > 4).any() and not torch.equal(counts[0], counts[1])
    assert all((lift[:, :, 3] == 0).all() for lift in lifts)  # no observed context cell in the column
    assert all((lift[:, 41, 2] == 0).all() for lift in lifts)  # a category the context does not have
    assert all((lift[x.isnan()] == 0).all() for lift in lifts)


def test_neighbour_statistics_leave_out_the_own_label_and_the_query_rows():
    x, mask = neighbour_table()
    labels = torch.randn(2, 40, 1, generator=torch.Generator().manual_seed(1))
    lifts, counts = tabvd_v1_0.neighbour_windows(x, labels, mask)
    other = labels.clone()
    other[:, 7] += 3.0
    shifted, same_counts = tabvd_v1_0.neighbour_windows(x, other, mask)
    prior, other_prior = labels.mean(1)[:, None], other.mean(1)[:, None]
    for lift, shift, count, same in zip(lifts, shifted, counts, same_counts, strict=True):
        assert torch.equal(count, same)
        seen = count[:, 7] > 0  # the row's own statistic moves with the context mean only
        assert seen.any()
        assert torch.allclose((lift[:, 7] + prior)[seen], (shift[:, 7] + other_prior)[seen], atol=1e-5)
        assert not torch.allclose(lift[:, 40:] + prior[:, None], shift[:, 40:] + other_prior[:, None], atol=1e-2)
    queries = x.clone()
    queries[:, 40:] = queries[:, 40:].flip(1) + 1.0
    for lift, again in zip(lifts, tabvd_v1_0.neighbour_windows(queries, labels, mask)[0], strict=True):
        assert torch.equal(lift[:, :40], again[:, :40])  # nothing of the query rows reaches the context rows
    alone = torch.cat([x[:, :40], x[:, 45:46]], 1)
    for lift, again in zip(lifts, tabvd_v1_0.neighbour_windows(alone, labels, mask)[0], strict=True):
        assert torch.equal(lift[:, 45], again[:, 40])  # nor another query row


@pytest.mark.parametrize("task", TASKS)
def test_the_neighbour_channel_reaches_the_output(task):
    """With the two neighbour layers at zero v1.0 is v0.3b on the same weights; with them, a context label reaches
    the cells of the query rows before any attention, and the predictions change."""
    sizes = TINY_NETWORKS["tabvd_v1_0"]
    model, old = tiny_model(task, "tabvd_v1_0"), tiny_model(task, "tabvd_v0_3b", **sizes)
    layers = {"net.row_embedding.nl_lin.weight", "net.row_embedding.nl_lin2.weight"}
    state = model.state_dict()
    assert set(state) - set(old.state_dict()) == layers
    old.load_state_dict({k: v for k, v in state.items() if k not in layers}, strict=True)
    x, y, c = inputs(task)
    mask = torch.zeros(2, 4, dtype=torch.bool)
    with torch.no_grad():
        labels = y.long() if task == "classification" else y
        other = labels.clone()
        other[:, 0] = other[:, 0] + 1
        channel = model.net.row_embedding.neighbour_channel
        assert (channel(x, labels, mask) - channel(x, other, mask))[:, c:].abs().max() > 1e-3
        full = model((x.clone(), y), context_size=c)
        reference = old((x.clone(), y), context_size=c)
        assert (full - reference).abs().max() > 1e-3
        for name in ("nl_lin", "nl_lin2"):  # each window has a part in the output
            weight = getattr(model.net.row_embedding, name).weight
            kept = weight.clone()
            weight.zero_()
            assert (model((x.clone(), y), context_size=c) - full).abs().max() > 1e-4, name
            weight.copy_(kept)
        model.net.row_embedding.nl_lin.weight.zero_()
        model.net.row_embedding.nl_lin2.weight.zero_()
        assert torch.equal(model((x.clone(), y), context_size=c), reference)


@pytest.mark.parametrize("task", TASKS)
def test_gradients_reach_the_neighbour_layers(task):
    model = tiny_model(task, "tabvd_v1_0")
    x, y, c = inputs(task)
    labels = y.long() if task == "classification" else y
    row = model.net.row_embedding
    row.neighbour_channel(x, labels, torch.zeros(2, 4, dtype=torch.bool)).square().sum().backward()
    label_layer = row.y_emb if task == "classification" else row.y_lin
    for layer in (row.nl_lin, row.nl_lin2, label_layer):
        assert layer.weight.grad is not None and layer.weight.grad.abs().max() > 0


# --- the inference path of tabvd_v1_0 ---

def inference_table(task: str, rows: int = 60, queries: int = 17, cols: int = 5, seed: int = 0):
    """One table with NaN cells and a categorical column: (x [rows + queries, cols], y_context [rows], mask)."""
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(rows + queries, cols, generator=generator)
    x[:, 1] = torch.randint(0, 4, (rows + queries,), generator=generator).float()
    x[torch.rand(x.shape, generator=generator) < 0.1] = float("nan")
    mask = torch.zeros(1, cols, dtype=torch.bool)
    mask[0, 1] = True
    y = torch.randint(0, 3, (rows,), generator=generator).float() if task == "classification" else \
        torch.randn(rows, generator=generator)
    return x, y, mask


@pytest.mark.parametrize("standardized", [False, True])
@pytest.mark.parametrize("categorical", [False, True])
@pytest.mark.parametrize("task", TASKS)
def test_the_inference_path_matches_the_forward(task, categorical, standardized):
    """encode (context and query rows in one pass) and query (rows against the cache, in pieces) give the forward's
    output up to rounding."""
    model = tiny_model(task, "tabvd_v1_0").eval()
    x, y, mask = inference_table(task)
    mask = mask if categorical else None
    c = len(y)
    with torch.no_grad():
        reference = model((x[None], y[None]), context_size=c, cat_mask=mask, standardized=standardized)[0]
    settings = dict(cat_mask=mask, standardized=standardized)
    nothing, joint = model.encode(x[:c], y, x[c:], keep=False, **settings)
    cache, empty = model.encode(x[:c], y, **settings)
    pieces = torch.cat([model.query(cache, x[c : c + 1]), model.query(cache, x[c + 1 : c + 9]),
                        model.query(cache, x[:0]), model.query(cache, x[c + 9 :])])
    assert nothing is None and empty.shape == (0, reference.shape[1]) and joint.dtype == torch.float32
    assert float(reference.std()) > 0.01  # the outputs differ between rows, so the comparison says something
    for out in (joint, pieces):
        assert out.shape == reference.shape and not out.requires_grad
        assert torch.allclose(out, reference, atol=2e-4, rtol=1e-4)
    assert (cache.stats is None) == standardized and cache.rows == c and cache.nbytes() > 0
    assert not any(t.requires_grad for t in cache.tensors())


def test_a_cache_keeps_its_context():
    """A cached prediction does not depend on the rows it is asked with, and a cache of the other task is refused."""
    model = tiny_model("classification", "tabvd_v1_0").eval()
    x, y, mask = inference_table("classification")
    c = len(y)
    cache, _ = model.encode(x[:c], y, cat_mask=mask)
    alone = torch.cat([model.query(cache, x[i : i + 1]) for i in range(c, c + 4)])
    assert torch.allclose(alone, model.query(cache, x[c:])[:4], atol=1e-5)
    with pytest.raises(ValueError, match="cache is of a classification model"):
        tiny_model("regression", "tabvd_v1_0").eval().query(cache, x[c:])
    with pytest.raises(ValueError, match="at least one row and one feature"):
        model.encode(x[:0], y[:0])


@pytest.mark.parametrize("task", TASKS)
def test_tables_of_one_shape_run_as_one_pass(task):
    """encode and query on a batch of tables give what they give table by table."""
    model = tiny_model(task, "tabvd_v1_0").eval()
    tables = [inference_table(task, seed=seed) for seed in (0, 1, 2)]
    x, y, mask = (torch.stack([t[i] for t in tables]) for i in range(3))
    c = y.shape[1]
    cache, joint = model.encode(x[:, :c], y, x[:, c:], cat_mask=mask[:, 0])
    assert cache.tables == 3 and joint.shape[:2] == (3, x.shape[1] - c)
    later = model.query(cache, x[:, c:])
    for i, (xi, yi, mi) in enumerate(tables):
        alone = model.encode(xi[:c], yi, xi[c:], cat_mask=mi, keep=False)[1]
        assert torch.allclose(joint[i], alone, atol=2e-4, rtol=1e-4)
        assert torch.allclose(later[i], alone, atol=2e-4, rtol=1e-4)
    assert not torch.allclose(joint[0], joint[1], atol=1e-2)
    with pytest.raises(ValueError, match="the cache holds 3 tables"):
        model.query(cache, x[0, c:])


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_a_cache_holds_no_more_memory_than_its_tensors(task):
    """nbytes is what the cache keeps alive: no tensor of it is a part of a larger one (a value that was a view of a
    key-and-value tensor held the unused key with it, half as much again per ICL layer)."""
    model = tiny_model(task, "tabvd_v1_0").eval()
    x, y, mask = inference_table(task)
    c = len(y)
    cache = model.encode(x[:c], y, x[c:], cat_mask=mask)[0]
    storages = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for t in cache.tensors()}
    assert sum(storages.values()) == cache.nbytes()


def test_the_read_out_takes_the_classes_in_use():
    """The one-hot values stop at the largest label in use, padded; the classes beyond it get the floor logit."""
    model = tiny_model("classification", "tabvd_v1_0").eval()
    x, y, mask = inference_table("classification")
    c = len(y)
    cache, out = model.encode(x[:c], y, x[c:], cat_mask=mask)
    assert cache.readout_values.shape == (1, c, tabvd_v1_0.READOUT_WIDTH)
    assert out.shape[1] == model.num_outputs and bool((out[:, 3:] == out[0, 3]).all())
    assert float(out[:, :3].std()) > 0.01


def test_the_inference_path_splits_large_attention_batches(monkeypatch):
    model = tiny_model("regression", "tabvd_v1_0").eval()
    x, y, mask = inference_table("regression")
    c = len(y)
    whole = model.encode(x[:c], y, x[c:], cat_mask=mask, keep=False)[1]
    monkeypatch.setattr(tabvd_v1_0, "SDPA_BATCH_LIMIT", 7)  # fewer than the rows and than the columns
    monkeypatch.setattr(tabvd_v1_0, "READOUT_BYTES", 40_000)  # a few query rows per read-out call
    assert torch.allclose(model.encode(x[:c], y, x[c:], cat_mask=mask, keep=False)[1], whole, atol=1e-5)


def test_rotary_weights_fold_the_rotation_into_the_projection():
    torch.manual_seed(0)
    heads, head_dim, width, positions, rows = 3, 8, 10, 6, 5
    rope = tabvd_v1_0.RotaryEmbedding(head_dim)
    weight, bias = torch.randn(heads * head_dim, width), torch.randn(heads * head_dim)
    x = torch.randn(positions, rows, width)
    w, b = tabvd_v1_0.rotary_weights(rope, weight, bias, positions, heads)
    folded = torch.baddbmm(b, x, w).view(positions, rows, heads, head_dim)
    projected = F.linear(x, weight, bias).view(positions, rows, heads, head_dim)
    expected = rope(projected.transpose(0, 1))  # [rows, positions, heads, head_dim]: the position along dim -3
    assert torch.allclose(folded.transpose(0, 1), expected, atol=1e-5)
    assert not torch.allclose(expected, projected.transpose(0, 1), atol=1e-2)  # the rotation does something


@pytest.mark.parametrize("affine", [True, False])
def test_the_norm_helpers_are_the_modules_norm(affine):
    torch.manual_seed(0)
    norm = torch.nn.RMSNorm(12, eps=None if affine else 1e-6, elementwise_affine=affine)
    if affine:
        torch.nn.init.normal_(norm.weight)
    x = torch.randn(4, 3, 12)
    for helper in (tabvd_v1_0.rms, tabvd_v1_0.rms32):
        assert torch.allclose(helper(x, norm), norm(x), atol=1e-6)
    low = tabvd_v1_0.rms(x.bfloat16(), norm)
    assert low.dtype == torch.bfloat16 and tabvd_v1_0.rms32(x.bfloat16(), norm).dtype == torch.float32
    assert torch.allclose(low.float(), norm(x), atol=0.05, rtol=0.02)
    if not affine:  # the norm over the channels of a head: any view in, a contiguous tensor or `out` back
        heads, scale = x.view(4, 3, 2, 6), torch.tensor([[2.0], [-3.0]])
        per_head = torch.nn.RMSNorm(6, eps=1e-6, elementwise_affine=False)
        assert torch.allclose(tabvd_v1_0.head_norm(heads, per_head), per_head(heads), atol=1e-6)
        moved = tabvd_v1_0.head_norm(heads.permute(1, 2, 0, 3), per_head, scale.view(2, 1, 1))
        assert moved.is_contiguous() and torch.allclose(moved, (per_head(heads) * scale).permute(1, 2, 0, 3), atol=1e-6)
        low = heads.bfloat16()
        assert tabvd_v1_0.head_norm(low, per_head, out=low) is low
        assert torch.allclose(low.float(), per_head(heads), atol=0.05, rtol=0.02)


@pytest.mark.parametrize("kind", ["column", "row"])
def test_a_fused_tail_is_the_blocks_tail(kind):
    """The adds inside the matrix products give what the block computes after its attention, written into a new
    tensor, into another buffer or into the tokens themselves."""
    torch.manual_seed(0)
    emb = tiny_model("classification", "tabvd_v1_0").eval().net.row_embedding
    blk = emb.col_blocks[0].output_block if kind == "column" else emb.row_blocks[0]
    heads, width = blk.attn.num_heads, blk.attn.head_dim
    x, attended = torch.randn(3, 7, heads * width), torch.randn(3, 7, heads, width)
    with torch.no_grad():
        expected = tabvd_v1_0.block_tail(blk, attended.flatten(2), x)
        weights = tabvd_v1_0.tail_weights([blk], torch.float32)[0]
        permuted = attended.permute(2, 3, 0, 1).contiguous().permute(2, 3, 0, 1)  # a view, as the attention gives it
        assert torch.allclose(tabvd_v1_0.fused_tail(blk, permuted, x, weights), expected, atol=1e-5)
        other = torch.empty_like(x)
        assert tabvd_v1_0.fused_tail(blk, permuted, x, weights, out=other).data_ptr() == other.data_ptr()
        assert torch.allclose(other, expected, atol=1e-5)
        tokens = x.clone()
        assert tabvd_v1_0.fused_tail(blk, permuted, tokens, weights, out=tokens).data_ptr() == tokens.data_ptr()
        assert torch.allclose(tokens, expected, atol=1e-5) and not torch.equal(tokens, x)
        low_weights = tabvd_v1_0.tail_weights([blk], torch.bfloat16)[0]
        low = tabvd_v1_0.fused_tail(blk, permuted.bfloat16(), x.bfloat16(), low_weights)
    assert low.dtype == torch.bfloat16 and torch.allclose(low.float(), expected, atol=0.1, rtol=0.05)
    assert not any(w.requires_grad for w in weights)


def test_the_read_out_of_wide_one_hots_is_one_distribution():
    """One-hots wider than READOUT_WIDTH (the bins of regression; on CUDA in half precision they are read slice
    by slice) give the distributions of one attention call over the whole width."""
    torch.manual_seed(0)
    head = tiny_model("regression", "tabvd_v1_0").eval().net.icl_block.head
    n, m, wide = 40, 9, 2 * tabvd_v1_0.READOUT_WIDTH
    queries, keys = torch.randn(1, head.num_heads, m, head.head_dim), torch.randn(1, head.num_heads, n, head.head_dim)
    values = tabvd_v1_0.onehot_values(torch.randint(0, 100, (1, n)), 100, torch.float32)
    assert values.shape == (1, n, wide)
    probs = tabvd_v1_0.read_out(head, queries, keys, values)
    whole = F.scaled_dot_product_attention(queries, keys, values[:, None].expand(1, head.num_heads, n, wide)).mean(1)
    assert probs.shape == (1, m, wide) and torch.allclose(probs, whole, atol=1e-6)
    assert torch.allclose(probs.sum(-1), torch.ones(1, m), atol=1e-5)
