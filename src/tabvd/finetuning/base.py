"""What the two fine-tuning wrappers (tabvd.finetuning.FinetunedTabVDClassifier, FinetunedTabVDRegressor) share: the
settings, the validation rows, the training loop, the best weights, the files, and the delegation of predictions.
A subclass gives what depends on the task: the targets, the split of rows, one training table, the loss, the metric.

One epoch permutes the training rows and cuts them into ceil(n / max_rows_per_step) chunks of balanced size. Each
chunk is one table and one optimizer step: part of its rows (query_fraction) become query rows, the others the
labeled context, and the loss of the query rows is the one the models were pretrained with. The network is only used
through the model interface of tabvd.checkpoint, so every architecture of the package is fine-tuned by this code.

A step sees the table in the view of the predictions of the final estimator:

    recipe None     one forward pass on the raw features of the chunk, standardized by the model (the view of
                    pretraining)
    with a recipe   the recipe's members (tabvd.recipe.Members): the M members of the final estimator
                    (num_estimators, 8 by default) are fitted on the chunk's context rows and targets with the
                    estimators' seed, so each member preprocesses as it does at prediction; the query rows go
                    through the same members; m = min(num_estimators_finetune, M) of the members, drawn without
                    replacement from the epoch's generator, each run one forward pass (standardized by the recipe or,
                    for the clean member of recipe "tabvd", by the model) and one backward pass of loss / m, and the
                    step's loss is the mean of the members' losses. The recipe runs without gradients and outside
                    autocast; only the network's forward pass is in the autocast region. Classification: member k's
                    context labels are its own class codes (a cyclic shift of the chunk's class ids; the ids themselves
                    for the clean member), and its query targets are the true classes in that coding. Regression: every
                    member's context and query targets are the chunk's own standardized targets, negated for a member
                    that sees flipped targets, as Members.set_targets gives them to the estimators' members (the
                    recipe's own target step is not used)

Cost of a recipe: every step fits the preprocessing of all M members on its context and transforms its query rows,
then runs num_estimators_finetune forward and backward passes, each on a table as wide as the member's.
Validation scores an estimator of num_estimators_validation members.

A chunk without a signal (a context of one class or one target value, or no row left to query) has no gradient beyond
rounding noise, which AdamW would scale up to full steps: its step is skipped, as is a step whose gradient norm is
not finite. The learning-rate schedule counts skipped steps too, so it ends with the last planned step.
"""

from __future__ import annotations

import logging
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from tabvd.checkpoint import load_config, load_network, save_network
from tabvd.estimator import AUTO, TabVDEstimator, check_cat_idx, check_context_size, default_device
from tabvd.hub import resolve_weights
from tabvd.inputs import InputEncoder
from tabvd.recipe import DEFAULT_RECIPE, Members, make_members, member_inputs, parse_options, parse_recipe
from tabvd.seeding import keyed_rng

logger = logging.getLogger("tabvd.finetuning")

SCHEDULES = ("warmup_cosine", "warmup_constant", None)
WARMUP_FRACTION = 0.1  # of the planned steps
MAX_VALIDATION_ROWS = 10_000  # of the rows split off by validation_fraction


def lr_factor(step: int, total: int, schedule: str | None) -> float:
    """The factor on the learning rate of step 0 .. total - 1: a linear warm-up over the first WARMUP_FRACTION of
    the steps (at least one; its last step has the full rate), then a cosine to 0 or a constant."""
    if schedule is None:
        return 1.0
    warmup = max(1, round(WARMUP_FRACTION * total))
    if step < warmup:
        return (step + 1) / warmup
    if schedule == "warmup_constant":
        return 1.0
    return 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / (total - warmup)))


class FinetunedTabVDBase:
    """The shared part of the fine-tuning wrappers. Settings (constructor arguments and attributes, checked and
    read by fit):

    weights                    the model to start from: a name of tabvd.MODELS, the path of a weights file, or None
                               for the default model (tabvd.resolve_weights)
    device                     None: CUDA when available, else the CPU
    epochs                     the most passes over the training rows
    time_limit                 seconds of training, validations included, checked between steps (None: no limit).
                               The running epoch then ends early, with its validation; the estimator_ is fitted after
    learning_rate              of torch.optim.AdamW, over every trainable parameter
    weight_decay               of AdamW
    validation_fraction        the share of the rows of fit split off for validation when fit gets no X_val, at most
                               10,000 rows (None or 0: no validation, no early stopping)
    max_rows_per_step          the most rows (context and query) of one training table
    query_fraction             the share of a training table's rows that are query rows
    early_stopping             stop after `patience` validations without improvement, and restore the best weights at
                               the end (the pretrained ones when nothing improved on them). False: every epoch runs
                               and the last weights are kept
    patience, min_delta        an improvement lowers the best metric by more than min_delta
    validate_every             epochs between validations (one always follows the last epoch)
    grad_clip                  the largest gradient norm (None: no clipping)
    lr_schedule                "warmup_cosine" (linear warm-up over the first 10% of the planned steps, then a cosine
                               to 0), "warmup_constant" or None (constant)
    gradient_checkpointing     recompute activations in the backward pass: less memory, more time, same result
    amp                        bfloat16 autocast on CUDA; "auto": when the weights file's precision is "bf16". The
                               CPU always runs float32
    recipe, num_estimators, max_context
                               of the final estimator (tabvd.estimator.TabVDEstimator); the recipe is also the view
                               of the training steps (module docstring)
    recipe_options             of the recipe, in the training steps and in every estimator (None: the defaults)
    num_estimators_validation  the recipe's members of a validation
    num_estimators_finetune    the recipe's members of one training step, drawn from the final estimator's M (values
                               above M: all M). Not used without a recipe
    seed                       of every draw: the splits, the epochs and the estimators
    callback                   called with a dict (epoch, step, train_loss, metric, best_metric, learning_rate,
                               seconds) after the validation before training (epoch 0) and after every epoch; a value
                               that does not exist (no step taken, no validation) is None

    Fitted: estimator_ (the estimator around the fine-tuned network, fitted on every row of X, y), model_ (that
    network), history_ (the callback's dicts), best_metric_ and best_epoch_ (epoch 0: the pretrained weights; None
    without validation) and n_skipped_steps_ (module docstring)."""

    task: str
    estimator_class: type[TabVDEstimator]
    split_key = "tabvd-finetune"  # the first key of every draw (tabvd.seeding.keyed_rng)

    def __init__(self, weights: str | os.PathLike | None = None, *, device=None, epochs: int = 30,
                 time_limit: float | None = None, learning_rate: float = 1e-5, weight_decay: float = 0.01,
                 validation_fraction: float | None = 0.1, max_rows_per_step: int = 10_000,
                 query_fraction: float = 0.2, early_stopping: bool = True, patience: int = 8, min_delta: float = 1e-4,
                 validate_every: int = 1, grad_clip: float | None = 1.0, lr_schedule: str | None = "warmup_cosine",
                 gradient_checkpointing: bool = True, amp: bool | str = AUTO, recipe: str | None = DEFAULT_RECIPE,
                 num_estimators: int | None = None, num_estimators_validation: int | None = 2,
                 num_estimators_finetune: int = 2, max_context: int | None = None, seed: int = 0, callback=None,
                 recipe_options: dict | None = None):
        self.weights, self.device = weights, device
        self.epochs, self.time_limit = epochs, time_limit
        self.learning_rate, self.weight_decay = learning_rate, weight_decay
        self.validation_fraction = validation_fraction
        self.max_rows_per_step, self.query_fraction = max_rows_per_step, query_fraction
        self.early_stopping, self.patience, self.min_delta = early_stopping, patience, min_delta
        self.validate_every = validate_every
        self.grad_clip, self.lr_schedule = grad_clip, lr_schedule
        self.gradient_checkpointing, self.amp = gradient_checkpointing, amp
        self.recipe, self.num_estimators, self.recipe_options = recipe, num_estimators, recipe_options
        self.num_estimators_validation, self.max_context = num_estimators_validation, max_context
        self.num_estimators_finetune = num_estimators_finetune
        self.seed, self.callback = seed, callback

    # --- what a task gives ---

    def _encode(self, y) -> np.ndarray:
        """The targets of fit, checked, as class ids or float64 targets; sets the fitted attributes of the labels."""
        raise NotImplementedError

    def _encode_validation(self, y) -> np.ndarray:
        """The targets of X_val in the encoding of _encode."""
        raise NotImplementedError

    def _check_trainable(self, y: np.ndarray) -> None:
        """ValueError when no split of the training targets y gives a training step."""
        raise NotImplementedError

    def _split(self, y: np.ndarray, held_out: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """(kept, held-out) sorted row indices: held_out rows drawn at random, or fewer where the task needs them
        kept."""
        raise NotImplementedError

    def _step_targets(self, y_context: np.ndarray, y_query: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        """The targets of one training table as the network takes them, or None for a table without a signal."""
        raise NotImplementedError

    def _member_targets(self, members: Members, k: int, y_context: Tensor,
                        y_query: Tensor) -> tuple[Tensor, Tensor]:
        """The targets (1, c), (1, Q) of member k of the recipe, from the step's targets y_context, y_query (those of
        _step_targets, as tensors)."""
        raise NotImplementedError

    def _loss(self, model, logits: Tensor, y_context: Tensor, y_query: Tensor) -> Tensor:
        """The mean loss of the query rows: logits (1, Q, K), y_context (1, c), y_query (1, Q)."""
        raise NotImplementedError

    def _metric(self, estimator: TabVDEstimator, X: np.ndarray, y: np.ndarray, y_train: np.ndarray) -> float:
        """The validation metric (lower is better) of an estimator fitted on the training rows."""
        raise NotImplementedError

    # --- inputs ---

    def _check_settings(self) -> None:
        def check(name: str, ok, allowed: str, *, integer: bool = False, none: bool = False) -> None:
            value = getattr(self, name)
            if value is None and none:
                return
            types = (int, np.integer) if integer else (int, float, np.integer, np.floating)
            if isinstance(value, bool) or not isinstance(value, types) or not math.isfinite(value) or not ok(value):
                raise ValueError(f"{name} must be {'None or ' if none else ''}{allowed}, got {value!r}")

        for name in ("epochs", "patience", "validate_every", "num_estimators_finetune"):
            check(name, lambda v: v >= 1, "an integer >= 1", integer=True)
        check("max_rows_per_step", lambda v: v >= 2, "an integer >= 2", integer=True)
        check("max_context", lambda v: v >= 1, "an integer >= 1", integer=True, none=True)
        check("seed", lambda v: True, "an integer", integer=True)
        check("learning_rate", lambda v: v > 0, "a number > 0")
        for name in ("weight_decay", "min_delta"):
            check(name, lambda v: v >= 0, "a number >= 0")
        for name in ("time_limit", "grad_clip"):
            check(name, lambda v: v > 0, "a number > 0", none=True)
        check("query_fraction", lambda v: 0 < v < 1, "a number in (0, 1)")
        check("validation_fraction", lambda v: 0 <= v < 1, "a number in [0, 1)", none=True)
        if self.lr_schedule not in SCHEDULES:
            raise ValueError(f"lr_schedule must be one of {SCHEDULES}, got {self.lr_schedule!r}")
        if not isinstance(self.amp, bool) and self.amp != AUTO:
            raise ValueError(f'amp must be True, False or "auto", got {self.amp!r}')
        if self.callback is not None and not callable(self.callback):
            raise ValueError(f"callback must be None or callable, got {self.callback!r}")
        recipe, _ = parse_recipe(self.recipe, self.num_estimators)
        parse_options(recipe, self.recipe_options)
        if recipe is not None:
            try:
                parse_recipe(recipe, self.num_estimators_validation)
            except ValueError as err:
                raise ValueError(f"num_estimators_validation: {err}") from err

    @staticmethod
    def _features(X, name: str, columns: int | None = None) -> np.ndarray:
        """X as a new float32 array (rows, columns); infinite cells become NaN (the network's missing value)."""
        X = np.array(X, dtype=np.float32)
        if X.ndim != 2 or X.shape[0] < 1 or X.shape[1] < 1 or columns not in (None, X.shape[1]):
            raise ValueError(f"{name} must be (rows, {columns or 'features'}) with at least one row and one feature, "
                             f"got shape {X.shape}")
        X[np.isinf(X)] = np.nan
        return X

    # --- training ---

    def _estimator(self, model, num_estimators: int | None, amp: bool) -> TabVDEstimator:
        """An unfitted estimator around `model` (the same network, not a copy)."""
        if parse_recipe(self.recipe, None)[0] is None:
            num_estimators = None
        return self.estimator_class(model, device=self._device, max_context=self.max_context, query_chunk=AUTO,
                                    query_pad=256, seed=self.seed, amp=amp, recipe=self.recipe,
                                    num_estimators=num_estimators, recipe_options=self.recipe_options)

    def fit(self, X, y, cat_idx=None, X_val=None, y_val=None, output_dir: str | os.PathLike | None = None):
        """Fine-tune on the rows X (n, C), y (n,), then fit estimator_ on all of them. X, y and cat_idx are those of
        the estimators' fit: numbers with NaN = missing, or a table with text, category and date columns
        (tabvd.inputs; X_val is encoded as X is); labels of one sortable type or finite targets; the categorical
        columns. X_val, y_val: validation rows, used for nothing else; without them
        validation_fraction of the rows is split off during training. output_dir: best.safetensors is written there
        whenever the best metric improves (first with the pretrained weights) and last.safetensors after every
        epoch. Returns self."""
        self._check_settings()
        self._device = default_device(self.device)
        for name in ("estimator_", "model_", "history_", "best_metric_", "best_epoch_", "n_skipped_steps_"):
            self.__dict__.pop(name, None)  # a fit that fails leaves an unfitted object

        path = resolve_weights(self.weights)
        config = load_config(path)
        table, table_cat_idx = X, cat_idx  # as passed: estimator_ is fitted on them and encodes its queries itself
        inputs = InputEncoder().fit(X, cat_idx)
        X = self._features(inputs.transform(X), "X")
        cat_idx = check_cat_idx(inputs.cat_idx_, X.shape[1])
        # the context of estimator_, fitted on all rows after the training: refused now, not after the last epoch
        check_context_size(len(X) if self.max_context is None else min(len(X), self.max_context), X.shape[1])
        if (X_val is None) != (y_val is None):
            raise ValueError("pass X_val and y_val together")
        model = load_network(path, self.task, device=self._device)
        self._max_classes = model.num_outputs
        targets = self._encode(y)
        if len(targets) != len(X):
            raise ValueError(f"y must hold one target per row of X, got {len(targets)} for {len(X)} rows")
        if X_val is not None:
            try:
                X_val = inputs.transform(X_val)
            except ValueError as err:
                raise ValueError(f"X_val: {err}") from err
            X_val, y_val = self._features(X_val, "X_val", X.shape[1]), self._encode_validation(y_val)
            if len(y_val) != len(X_val):
                raise ValueError(f"y_val must hold one target per row of X_val, got {len(y_val)} for {len(X_val)} "
                                 "rows")
            X_train, y_train = X, targets
        elif self.validation_fraction:
            held_out = min(max(1, round(self.validation_fraction * len(X))), MAX_VALIDATION_ROWS, len(X) - 1)
            train, val = self._split(targets, held_out, keyed_rng(self.split_key, self.seed, "validation"))
            if not len(val):
                raise ValueError(f"no row of the {len(X)} can be split off for validation: pass X_val and y_val, or "
                                 "validation_fraction=None")
            X_train, y_train, X_val, y_val = X[train], targets[train], X[val], targets[val]
            try:
                self._check_trainable(y_train)
            except ValueError as err:
                self._check_trainable(targets)  # a table that is not trainable as a whole: that error
                raise ValueError(f"{err}, after {len(val)} of the {len(X)} rows were split off for validation: "
                                 "validation_fraction=None, or explicit X_val and y_val, avoids the split") from err
        else:
            X_train, y_train = X, targets
        self._check_trainable(y_train)
        if output_dir is not None:
            Path(output_dir).mkdir(parents=True, exist_ok=True)

        self._base_name, self._precision = config["name"], config["precision"]
        amp = config["precision"] == "bf16" if self.amp == AUTO else self.amp
        validate = None
        if X_val is not None:
            # the fitted context does not depend on the weights: one fit serves every validation
            estimator = self._estimator(model, self.num_estimators_validation, amp).fit(X_train, y_train, cat_idx)

            def validate() -> float:
                return self._metric(estimator, X_val, y_val, y_train)

        self._train(model, X_train, y_train, cat_idx, amp, validate, output_dir)
        self.model_ = model
        self.estimator_ = self._estimator(model, self.num_estimators, amp).fit(table, y, table_cat_idx)
        return self

    def _train(self, model, X: np.ndarray, y: np.ndarray, cat_idx: list[int] | None, amp: bool, validate,
               output_dir) -> None:
        """The training loop: `model` is trained in place and ends with the weights to keep. validate() -> the
        metric of the current weights (None: no validation)."""
        start = time.monotonic()
        chunks = math.ceil(len(X) / self.max_rows_per_step)
        total = self.epochs * chunks
        cat_mask = None
        if cat_idx is not None:
            cat_mask = torch.zeros(1, X.shape[1], dtype=torch.bool, device=self._device)
            cat_mask[0, cat_idx] = True
        parameters = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(parameters, lr=self.learning_rate, weight_decay=self.weight_decay)
        model.gradient_checkpointing = self.gradient_checkpointing

        self.history_, self.best_metric_, self.best_epoch_, self.n_skipped_steps_ = [], None, None, 0
        best_state, stale, step, lr = None, 0, 0, None

        def out_of_time() -> bool:
            return self.time_limit is not None and time.monotonic() - start >= self.time_limit

        def end_epoch(epoch: int, losses: list[float], validated: bool) -> None:
            """Validate, keep the best weights, write the files, record and report the epoch."""
            nonlocal best_state, stale
            metric = validate() if validated else None
            if validated:
                # the first validation is the reference whatever it gives; later a metric that is not finite is never
                # an improvement, and any finite one improves on a reference that is not
                if best_state is None or (math.isfinite(metric)
                                          and not self.best_metric_ - metric <= self.min_delta):
                    self.best_metric_, self.best_epoch_, stale = metric, epoch, 0
                    best_state = None  # freed first: never two copies in memory
                    best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
                    if output_dir is not None:
                        self._save(model, Path(output_dir) / "best.safetensors", overwrite=True)
                else:
                    stale += 1
            if output_dir is not None and epoch > 0:
                self._save(model, Path(output_dir) / "last.safetensors", overwrite=True)
            record = {"epoch": epoch, "step": step, "train_loss": float(np.mean(losses)) if losses else None,
                      "metric": metric, "best_metric": self.best_metric_, "learning_rate": lr,
                      "seconds": time.monotonic() - start}
            self.history_.append(record)
            if validated:
                loss = "none" if not losses else f"{record['train_loss']:.5f}"
                logger.info("epoch %d/%d, step %d/%d: train loss %s, validation metric %.5f (best %.5f, epoch %d), "
                            "%.1f s", epoch, self.epochs, step, total, loss, metric, self.best_metric_,
                            self.best_epoch_, record["seconds"])
            if self.callback is not None:
                self.callback(dict(record))

        if validate is not None:
            end_epoch(0, [], True)
        stop = out_of_time()
        for epoch in range(1, self.epochs + 1):
            if stop:
                break
            rng = keyed_rng(self.split_key, self.seed, "epoch", epoch)
            losses = []
            for rows in np.array_split(rng.permutation(len(X)), chunks):
                if out_of_time():
                    break
                lr = self.learning_rate * lr_factor(step, total, self.lr_schedule)
                for group in optimizer.param_groups:
                    group["lr"] = lr
                loss = self._step(model, optimizer, parameters, X[rows], y[rows], cat_idx, cat_mask, amp, rng)
                step += 1
                if loss is None:
                    self.n_skipped_steps_ += 1
                else:
                    losses.append(loss)
            stop = epoch == self.epochs or out_of_time()
            validated = validate is not None and (stop or epoch % self.validate_every == 0)
            end_epoch(epoch, losses, validated)
            stop = stop or (self.early_stopping and stale >= self.patience)
            # the time may also run out in end_epoch; weights not validated yet get one more epoch, without steps
            stop = stop or (out_of_time() and (validated or validate is None))
        optimizer.zero_grad(set_to_none=True)
        model.gradient_checkpointing = False
        if self.early_stopping and best_state is not None:
            model.load_state_dict(best_state)
        if self.n_skipped_steps_:
            logger.warning("%d of %d steps were skipped (a chunk of rows without a signal, or a gradient norm that is "
                           "not finite)", self.n_skipped_steps_, step)

    def _step(self, model, optimizer, parameters: list[Tensor], X: np.ndarray, y: np.ndarray,
              cat_idx: list[int] | None, cat_mask, amp: bool, rng: np.random.Generator) -> float | None:
        """One optimizer step on the table X, y -> its loss (with a recipe: the mean over the drawn members), or None
        when the step is skipped. cat_mask (1, C): the categorical columns of the raw view; cat_idx: the same columns
        for the recipe's members."""
        queries = min(max(1, round(self.query_fraction * len(X))), len(X) - 1)
        context, query = self._split(y, queries, rng)
        targets = self._step_targets(y[context], y[query]) if len(query) else None
        if targets is None:
            return None
        y_context, y_query = (torch.from_numpy(t).to(self._device)[None] for t in targets)
        use_amp = amp and self._device.type == "cuda"
        optimizer.zero_grad(set_to_none=True)
        recipe, num_members = parse_recipe(self.recipe, self.num_estimators)
        if recipe is None:
            x = torch.from_numpy(X[np.concatenate([context, query])]).to(self._device)[None]
            with torch.autocast(self._device.type, dtype=torch.bfloat16, enabled=use_amp):
                logits = model((x, y_context), context_size=len(context), cat_mask=cat_mask, output="logits")
            loss = self._loss(model, logits.float(), y_context, y_query)
            loss.backward()
            losses = [float(loss.detach())]
        else:
            with torch.no_grad():  # the recipe: no gradient, outside autocast (as in the estimators)
                members = make_members(recipe, num_members, self.seed, self._device, self.task,
                                       **(self.recipe_options or {})).fit(X[context], targets[0], cat_idx)
                x_query = members.transform(X[query])
            drawn = np.sort(rng.choice(num_members, min(self.num_estimators_finetune, num_members), replace=False))
            losses = []
            for k in drawn.tolist():
                x, mask = member_inputs(members.x_context[k], x_query[k], members.masks[k])
                y_context_k, y_query_k = self._member_targets(members, k, y_context, y_query)
                with torch.autocast(self._device.type, dtype=torch.bfloat16, enabled=use_amp):
                    logits = model((x, y_context_k), context_size=len(context), cat_mask=mask,
                                   standardized=members.standardized[k], output="logits")
                loss = self._loss(model, logits.float(), y_context_k, y_query_k)
                (loss / len(drawn)).backward()  # one member's graph alive at a time
                losses.append(float(loss.detach()))
                del logits, loss
        norm = torch.nn.utils.clip_grad_norm_(parameters, math.inf if self.grad_clip is None else self.grad_clip)
        if not bool(torch.isfinite(norm)):
            return None
        optimizer.step()
        return float(np.mean(losses))

    # --- the fitted object ---

    def _fitted(self) -> TabVDEstimator:
        if not hasattr(self, "estimator_"):
            raise RuntimeError(f"this {type(self).__name__} is not fitted yet: call fit(X, y) first")
        return self.estimator_

    def predict(self, X) -> np.ndarray:
        """The predictions of estimator_: labels, or the mean of the predicted distribution."""
        return self._fitted().predict(X)

    def _save(self, model, path: str | os.PathLike, name: str | None = None, overwrite: bool = False) -> dict:
        return save_network(path, model, name=name or f"{self._base_name}-finetuned", tasks=[self.task],
                            precision=self._precision, overwrite=overwrite)

    def save(self, path: str | os.PathLike, name: str | None = None) -> dict:
        """Write the fine-tuned network as a weights file (tabvd.save_network; an existing path is refused), read by
        the estimators' from_pretrained. `name`: the model name in its header (None: that of the base model plus
        "-finetuned"). The file serves the fine-tuned task only: the network shared by the tasks has changed. It
        holds the weights, not the rows of fit. Returns the config written."""
        self._fitted()
        return self._save(self.model_, path, name)

    def to(self, device) -> FinetunedTabVDBase:
        """Move the fitted estimator (its network and context) to `device`; before fit, set where fit runs. Returns
        self."""
        self.device = torch.device(device)
        if hasattr(self, "estimator_"):
            self.estimator_.to(self.device)
        return self
