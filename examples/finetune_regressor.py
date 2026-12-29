"""Fine-tune a TabVD regressor on one table and compare it with the pretrained model.

    python examples/finetune_regressor.py /path/to/tabvd-small-v1.0.safetensors --epochs 30

The weights are the first argument, else the environment variable TABVD_WEIGHTS, else the default released model.
Fine-tuning is meant for a GPU; on a CPU pass a small --epochs.

The dataset, the split and the metrics come from scikit-learn, which tabvd itself does not need (pip install
scikit-learn). The dataset is bundled with it: diabetes, 442 rows, 10 features.
"""

import argparse
import logging

from sklearn.datasets import load_diabetes
from sklearn.metrics import r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split

from tabvd import TabVDRegressor
from tabvd.finetuning import FinetunedTabVDRegressor


def report(name: str, y_test, prediction) -> None:
    print(f"{name}: test RMSE {root_mean_squared_error(y_test, prediction):.4f}, "
          f"R2 {r2_score(y_test, prediction):.5f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune a TabVD regressor on the diabetes dataset.")
    parser.add_argument("weights", nargs="?", help="a weights file or a name of tabvd.MODELS")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--device", help="default: cuda when available, else cpu")
    parser.add_argument("--save", help="write the fine-tuned weights to this path")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")  # one line per validation

    X, y = load_diabetes(return_X_y=True)
    X[:, 1] = X[:, 1] > 0  # the sex of a patient, a categorical column: category codes 0 and 1
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0)

    pretrained = TabVDRegressor.from_pretrained(args.weights, device=args.device).fit(X_train, y_train, cat_idx=[1])
    before = pretrained.predict(X_test)
    del pretrained

    finetuned = FinetunedTabVDRegressor(args.weights, device=args.device, epochs=args.epochs,
                                        learning_rate=args.learning_rate)
    finetuned.fit(X_train, y_train, cat_idx=[1])
    after = finetuned.predict(X_test)

    print(f"best epoch: {finetuned.best_epoch_} (0: the pretrained weights)")
    report("before fine-tuning", y_test, before)
    report("after fine-tuning ", y_test, after)
    if args.save:
        finetuned.save(args.save)


if __name__ == "__main__":
    main()
