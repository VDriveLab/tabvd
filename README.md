# TabVD

TabVD is an in-context tabular foundation model from VDrive Lab. It predicts the rows of a table from labeled example
rows of the same table, without training on your data: `fit` stores the examples, `predict` runs the network. This
package holds the inference code of TabVD-Small-v1.0.

| Model | Parameters | Tasks | Weights |
|---|---|---|---|
| `tabvd-small-v1.0` | 36.7 M | classification, regression | [`vdrivelab/tabvd-small-v1.0`](https://huggingface.co/vdrivelab/tabvd-small-v1.0) on Hugging Face, non-commercial license |

- **scikit-learn style estimators.** `TabVDClassifier` and `TabVDRegressor` with `fit`, `predict` and `predict_proba`.
- **Tables as they are.** Missing values, text categories and dates are handled by the package; no scaling is needed.
  The current version of `tabvd` refuses columns of free text (long, mostly distinct values); support for free text
  will follow soon.
- **A predicted distribution for regression.** 999 quantiles for every row, with functions to plot them.
- **Any number of classes.** Above the 32 classes of a network pass, the classifier splits the task into sub-problems.
- **A context cache.** `fit` can encode the training rows once, so that later predictions cost their own rows only.
- **Fine-tuning** of the released weights on a table of your own.

Benchmark results are on the [model card](https://huggingface.co/vdrivelab/tabvd-small-v1.0).

## Install

```bash
pip install "tabvd @ git+https://github.com/VDriveLab/tabvd.git"
```

Requirements: Python 3.11 or newer and PyTorch 2.7 or newer; pip installs the other dependencies (numpy,
safetensors, huggingface_hub). A CUDA GPU is recommended; the CPU works for small tables (a few thousand rows). The
plots of [the predicted distribution](docs/usage.md#predicted-distribution) need matplotlib, the optional extra `plot`:

```bash
pip install "tabvd[plot] @ git+https://github.com/VDriveLab/tabvd.git"
```

## Quick start

```python
import numpy as np
import tabvd

rng = np.random.default_rng(0)
X = rng.normal(size=(300, 5)).astype(np.float32)
y_class = np.where(X[:, 0] + X[:, 1] > 0, "yes", "no")
y_value = 2.0 * X[:, 0] - X[:, 2] + rng.normal(scale=0.1, size=300)
X_train, X_test = X[:200], X[200:]

clf = tabvd.TabVDClassifier.from_pretrained("tabvd-small-v1.0")   # downloads the weights once (about 147 MB)
clf.fit(X_train, y_class[:200])
proba = clf.predict_proba(X_test)           # (rows, classes) float32, columns in the order of clf.classes_
labels = clf.predict(X_test)                # the most probable class of each row

reg = tabvd.TabVDRegressor.from_pretrained("tabvd-small-v1.0")
reg.fit(X_train, y_value[:200])
mean = reg.predict(X_test)                  # (rows,) float64, on the scale of y
quantiles = reg.predict_quantiles(X_test)   # (rows, 999) float32, on the standardized scale of y
quantiles_y = quantiles * reg.y_scale_ + reg.y_mean_   # the same quantiles on the scale of y
```

`from_pretrained` takes the name of the model or the path of a weights file, and downloads the weights on the first
call. By default a prediction is an ensemble of 8 members, each on its own view of the table
([the inference recipe](docs/inference-recipes.md)); `recipe=None` is a single forward pass, about 8 times faster on
all but small tables. When the GPU memory is short for a table, `fit` takes a random subsample of the rows as the
context and says so in a warning ([Memory](docs/limits.md#memory)).

## Documentation

| Guide | Contents |
|---|---|
| [Using the estimators](docs/usage.md) | inputs and outputs, settings, text, categories and dates, plots of the predicted distribution, the context cache |
| [Inference recipes](docs/inference-recipes.md) | the members of the ensemble, their options, the context cap, run time |
| [Fine-tuning](docs/fine-tuning.md) | training the released weights further on one table |
| [TabVD-Small-v1.0](docs/model.md) | the architecture, the weights file and how it is loaded |
| [Limits](docs/limits.md) | table sizes, memory, more than 32 classes, other limits |
| [Development](docs/development.md) | running the tests and the linter |
| [Examples](examples/) | fine-tuning scripts and a notebook on the predicted distribution |

## Citation

A technical report is in preparation. Until it is available, please cite this repository:

```bibtex
@misc{tran2026tabvd,
  title        = {{TabVD}: A Tabular Foundation Model},
  author       = {Tran, Kien and Le, Linh and Vo, Phong and Pham, An and Nguyen, Loi and Nguyen, An and Nguyen, Duc},
  year         = {2026},
  howpublished = {\url{https://github.com/VDriveLab/tabvd}},
  note         = {VDrive Lab}
}
```

Authors: Kien Tran, Linh Le, Phong Vo, An Pham, Loi Nguyen, An Nguyen, Duc Nguyen. For questions and bug reports, open
an issue at https://github.com/VDriveLab/tabvd/issues.

## License

The code is licensed under the [Apache License 2.0](LICENSE); third-party notices are in [NOTICE](NOTICE).

The model weights are not part of this package. The weights of TabVD-Small-v1.0, and any weights fine-tuned from
them, are for non-commercial use only, under the
[TabVD Non-Commercial Model Weights License](https://huggingface.co/vdrivelab/tabvd-small-v1.0/blob/main/LICENSE). A later
model may be released under other terms.
