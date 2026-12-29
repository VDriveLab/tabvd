"""The oracle of tests/test_sdm_parity.py: the members of the recipes made by
structured-data-models (sdm) itself, through its RecipeExecution. This is how the package ran its recipes before
tabvd.preprocessing. Importing it needs sdm and pandas; no other test module imports it."""

from __future__ import annotations

import numpy as np
import pandas as pd
import sdm
import sdm.models.kumo.tabular.recipe as sdm_recipe
import sdm.processing as sp
import torch
from sdm import Stype, TableTensor
from sdm.processing.execution import RecipeExecution
from torch import Tensor

TARGET = "__target__"
SDM_ORDER = ("identity", "power", "robust", "rank")  # the option order of sdm's default recipe
PERTURBED = ("power", "robust", "rank", "identity")  # that of the perturbed members of recipe "tabvd"


def reordered_recipe(options=PERTURBED, target_step: bool = True):
    """sdm's default recipe with its transform options in the order `options`. target_step=False: regression targets
    pass unchanged, without a draw, as for the perturbed members of recipe "tabvd"."""
    def numerical_steps():
        made = {"identity": sp.Identity(), "power": sp.PowerTransform(),
                "robust": [sp.RobustScale(), sp.Clip(-3.0, 3.0, method="saturate")],
                "rank": sp.RankGaussian(max_knots=8192)}
        return sp.Sequential(sp.Cast(torch.float64), sp.DropConstantColumns(), sp.Standardize(eps=1e-6),
                             sp.Clip(-100.0, 100.0), sp.Choice(*(made[o] for o in options), method="round_robin"),
                             sp.ClipSigma(threshold=4.0, method="log"))

    target = dict(categorical=[sp.AlignCategories(sort_by="value"), sp.ShuffleCategories(method="shift")])
    if target_step:
        target["numerical"] = [sp.Standardize(), sp.FlipSign()]
    return sp.Recipe(
        features=[sp.StypeDispatch(numerical=[numerical_steps(), sp.FlipSign()],
                                   categorical=[sp.AlignCategories(sort_by="value"),
                                                sp.AddCategoryCounts(min_cardinality=50), sp.ToNumerical(),
                                                numerical_steps()]),
                  sp.ShuffleColumns(method="latin"), sp.SelectColumns(500, method="first"), sp.Cast(torch.float32)],
        target=[sp.StypeDispatch(**target)],
        output=sp.TaskDispatch(classification=[sp.AverageEstimators(), sp.Softmax()],
                               regression=[sp.SortQuantiles(), sp.AverageEstimators(trim_fraction=0.2)]))


def table(X: np.ndarray, cat_idx: list[int], task: str, y: np.ndarray | None = None):
    """The sdm table of X (columns f0, f1, ...; cat_idx categorical, the others numerical) and the target y."""
    df = pd.DataFrame({f"f{j}": X[:, j] for j in range(X.shape[1])})
    stypes = {f"f{j}": "numerical" for j in range(X.shape[1])}
    for j in cat_idx:
        df[f"f{j}"] = pd.Categorical(df[f"f{j}"])  # the codes are the categories; NaN stays missing
        stypes[f"f{j}"] = "categorical"
    if y is not None:
        df[TARGET] = y
        stypes[TARGET] = "numerical" if task == "regression" else "categorical"
    return TableTensor.from_pandas(df, stypes=sdm.infer_stypes(df, overrides=stypes), device="cpu")


class OracleMembers:
    """The interface of tabvd.preprocessing.ProcessedMembers, computed by sdm on the CPU as sdm's KumoTabular.fit runs
    it. With Kumo's option order the recipe is sdm's own default_recipe."""

    def __init__(self, num_members: int, seed: int, task: str, *, options=SDM_ORDER, target_step: bool = True):
        self.num_members, self.seed, self.task = num_members, seed, task
        self.options, self.target_step = tuple(options), target_step

    def recipe(self):
        if self.options == SDM_ORDER and self.target_step:
            return sdm_recipe.default_recipe()
        return reordered_recipe(self.options, self.target_step)

    def fit(self, X, y, cat_idx=None, rows: np.ndarray | None = None) -> OracleMembers:
        self.cat_idx = [] if cat_idx is None else [int(j) for j in cat_idx]
        self.rows = rows
        self.x_context, self.masks, self.y_context, self.classes = [], [], [], []
        y = np.asarray(y, dtype=np.int64 if self.task == "classification" else np.float64)
        full = table(np.asarray(X, dtype=np.float32), self.cat_idx, self.task, y)
        x, target, members = full.drop_columns(TARGET), full[TARGET], self.num_members
        if rows is not None:  # one context per member along a leading axis, num_members None
            index = torch.as_tensor(np.asarray(rows), dtype=torch.int64)
            x, target = x[index.flatten()].unflatten(0, index.shape), target[index.flatten()].unflatten(0, index.shape)
            members = None
        self.run = RecipeExecution(self.recipe())
        with torch.no_grad():
            contexts = self.run.fit_transform(x, target, None, num_members=members,
                                              generator=torch.Generator().manual_seed(self.seed))
        for ctx in contexts:
            names = ctx.x.columns[Stype.numerical]
            self.x_context.append(ctx.x.numerical.float())
            self.masks.append(torch.tensor([ctx.input_stypes.get(n) == Stype.categorical for n in names],
                                           dtype=torch.bool))
            if self.task == "classification":
                self.y_context.append(ctx.y.categorical.code.squeeze(-1).long())
                self.classes.append(tuple(str(v) for v in ctx.y.categorical.categories[0].tolist()))
            elif self.target_step:
                self.y_context.append(ctx.y.numerical.squeeze(-1))
        self.width = max(len(mask) for mask in self.masks)  # after the cut to 500 columns, about which sdm warns itself
        return self

    def transform(self, X) -> list[Tensor]:
        query = table(np.asarray(X, dtype=np.float32), self.cat_idx, self.task)
        if self.rows is not None:
            query = query.expand(self.num_members, *query.size())
        with torch.no_grad():
            return [m.x.numerical.float() for m in self.run.transform(query, None)]

    def class_output(self, logits: list[Tensor]) -> Tensor:
        pred = self._output(self.classes, logits)
        order = np.argsort([int(c) for c in pred.columns[Stype.numerical]])
        return pred.numerical.float().reshape(-1, len(order))[:, order]

    def quantile_output(self, quantiles: list[Tensor]) -> Tensor:
        names = tuple(f"q{i:03d}" for i in range(1, quantiles[0].shape[-1] + 1))
        return self._output([names] * len(quantiles), quantiles).numerical.reshape(-1, len(names))

    def _output(self, columns, values: list[Tensor]):
        with torch.no_grad():
            return self.run.transform_output([TableTensor(columns={Stype.numerical: names}, numerical=out.float())
                                              for names, out in zip(columns, values, strict=True)])


def flip_signs(self, tables):
    """FlipSign._transform_ensemble of sdm with its x.unflatten(-1, (W, -1)), undefined for W = 0, as x.unsqueeze(-1):
    sdm raises in fit when some members, not all, have no numerical column."""
    groups, locations = [], [(-1, -1)] * len(tables)
    for group_id in range(tables.num_groups):
        members = [k for k, (g, _) in enumerate(tables._locations) if g == group_id]
        group = tables.expanded_group(group_id)
        sign = torch.stack([self._signs[k] for k in members], dim=0)
        groups.append(group.replace_blocks(numerical=(group.numerical.unsqueeze(-1) * sign.unsqueeze(-1)).squeeze(-1)))
        for position, k in enumerate(members):
            locations[k] = (group_id, position)
    return sdm.EnsembleTable(groups, locations)


def recipe_members(recipe: str, num_estimators: int, seed: int, task: str) -> OracleMembers:
    """The processed members of a recipe of num_estimators members: all of them for "sdm"; for "tabvd" those behind the
    clean member 0, with their own option order and without the target step."""
    if recipe == "sdm":
        return OracleMembers(num_estimators, seed, task)
    assert recipe == "tabvd"
    return OracleMembers(num_estimators - 1, seed, task, options=PERTURBED, target_step=False)
