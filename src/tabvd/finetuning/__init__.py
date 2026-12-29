"""Fine-tuning a released TabVD model on one table, with the fit / predict interface of the estimators.

    from tabvd.finetuning import FinetunedTabVDClassifier, FinetunedTabVDRegressor

    clf = FinetunedTabVDClassifier("tabvd-small-v1.0", epochs=30, learning_rate=1e-5)
    clf.fit(X_train, y_train, cat_idx=[2, 5])
    proba = clf.predict_proba(X_test)
    clf.save("my-table.safetensors")  # read by tabvd.TabVDClassifier.from_pretrained

The interface follows the fine-tuning wrappers of TabPFN (FinetunedTabPFNClassifier, FinetunedTabPFNRegressor); the
code is TabVD's own. Training repeats the pretraining task on the rows of one table: every step cuts a chunk of
rows into context and query rows and lowers the pretraining loss of the query rows (tabvd.finetuning.base).

The steps train in the view the predictions use. recipe None: one forward pass on the raw features, standardized by
the model. With a recipe ("sdm" or "tabvd"; by default tabvd.recipe.DEFAULT_RECIPE): the members of the final
estimator's recipe are fitted on the step's context rows, with the estimators' seed, and num_estimators_finetune of
them (2 by default) each run a forward and a backward pass on the table as that member preprocesses it; the step's
loss is the mean over those members. A validation scores an estimator of num_estimators_validation members (2 by
default) on the validation rows.

Cost of a recipe: every step fits the preprocessing of all the final estimator's members on its context, and
runs num_estimators_finetune forward and backward passes instead of one.

Not included: multi-GPU training; integrations of experiment trackers (the `callback` setting receives the numbers
of every epoch).

Importing tabvd does not import this package.
"""

from tabvd.finetuning.base import FinetunedTabVDBase
from tabvd.finetuning.classifier import FinetunedTabVDClassifier
from tabvd.finetuning.regressor import FinetunedTabVDRegressor

__all__ = ["FinetunedTabVDBase", "FinetunedTabVDClassifier", "FinetunedTabVDRegressor"]
