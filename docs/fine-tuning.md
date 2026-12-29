# Fine-tuning

`tabvd.finetuning` trains the weights of the released model further on one table. The estimators have the same `fit`
and `predict` methods as `TabVDClassifier` and `TabVDRegressor` (data of the [Quick start](../README.md#quick-start)):

```python
from tabvd.finetuning import FinetunedTabVDClassifier   # and FinetunedTabVDRegressor

ft = FinetunedTabVDClassifier("tabvd-small-v1.0", epochs=30, learning_rate=1e-5)
ft.fit(X_train, y_class[:200])              # optional: cat_idx, X_val and y_val, output_dir
proba = ft.predict_proba(X_test)
ft.save("my-table.safetensors")             # a weights file of the fine-tuned network

clf = tabvd.TabVDClassifier.from_pretrained("my-table.safetensors").fit(X_train, y_class[:200])
```

- Every training step takes up to `max_rows_per_step` (10,000) rows as one table, splits them into context and
  query rows and lowers the loss of the query rows. All weights are trained, with AdamW.
- The steps see the table as predictions do. With a recipe (the default is that of `from_pretrained`), the members of
  the final estimator (`num_estimators`, 8) are fitted on each step's context, and `num_estimators_finetune` (2) of
  them, drawn at random, each run a forward and a backward pass on their own view of the table; the loss is their
  mean. A step thus costs the members' preprocessing plus 2 passes. With `recipe=None` a step is one pass on the raw
  features.
  Validation uses `num_estimators_validation` (2) members.
- Unless `X_val` and `y_val` are given, 10% of the rows are held out for validation (`validation_fraction`).
  Training stops after 8 validations without improvement (`patience`) and keeps the best weights, the pretrained
  ones included: a run that never improves on the validation rows returns the released model.
- After training, all rows passed as `X, y` are the context, and predictions use
  [the inference recipe](inference-recipes.md).
- `save` writes a file for the fine-tuned task only. It holds the weights, not the table: `fit` the loaded estimator
  on the context rows again. Fine-tuned weights stay under the license of the released weights.
- The limits of the model stay: regression inside the range of the context targets, and for fine-tuning at most 32
  classes (the split into sub-problems for more classes is for predictions only). There
  is no multi-GPU training and no experiment-tracker integration; `callback` receives the loss and the metric.
- Use a GPU for anything but a small table. `examples/finetune_classifier.py` and `examples/finetune_regressor.py`
  (they need scikit-learn) compare a model before and after fine-tuning.
