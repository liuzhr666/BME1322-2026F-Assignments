"""Test-set diagnostics of the naive independence assumption (no model choices depend on these).

Reports how small the raw NB probability products get, and how confident each
model is when it is wrong.

Run from the repository root:
    python assignment2/diagnostics.py --data-dir ../assignment2-data/mnist
"""

import argparse
import json
from pathlib import Path

import numpy as np

from bayes_net import BayesNetClassifier
from main import verify_data
from mnist_loader import load_mnist
from naive_bayes import NaiveBayesClassifier


HERE = Path(__file__).resolve().parent


def confidence_on_errors(model, X, y):
    probabilities = model.predict_proba(X)
    wrong = probabilities.argmax(axis=1) != y
    confidence = probabilities.max(axis=1)[wrong]
    return {
        "errors": int(wrong.sum()),
        "errors_above_0.99": float((confidence > 0.99).mean()),
        "median_confidence_on_errors": float(np.median(confidence)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=HERE.parent.parent / "assignment2-data" / "mnist")
    parser.add_argument("--output-dir", type=Path, default=HERE)
    args = parser.parse_args()

    verify_data(args.data_dir)
    X_train, y_train, X_test, y_test = load_mnist(args.data_dir)
    X_train, X_test = X_train.reshape(-1, 784), X_test.reshape(-1, 784)
    naive_bayes = NaiveBayesClassifier().fit(X_train, y_train)
    bayes_net = BayesNetClassifier().fit(X_train, y_train)

    # log10 of P(Y=c) * prod_j P(b_j | Y=c), i.e. the product the classifier would form without logs.
    log10_joint = naive_bayes._joint_log_likelihood(X_test) / np.log(10)
    result = {
        "nb_log10_joint_probability": {
            "median_best_class": float(np.median(log10_joint.max(axis=1))),
            "minimum_any_class": float(log10_joint.min()),
            "double_precision_min_normal": float(np.log10(np.finfo(np.float64).tiny)),
        },
        "confidence_on_errors": {
            "naive_bayes": confidence_on_errors(naive_bayes, X_test, y_test),
            "bayes_net": confidence_on_errors(bayes_net, X_test, y_test),
        },
    }

    scale = result["nb_log10_joint_probability"]
    lines = [
        "# Diagnostics (official test set)",
        "",
        "These numbers explain model behaviour; no threshold, alpha, or edge was chosen from them.",
        "",
        f"NB joint probability without logs: median for the best class 10^{scale['median_best_class']:.1f}; "
        f"minimum over all classes 10^{scale['minimum_any_class']:.1f}; "
        f"smallest normal double 10^{scale['double_precision_min_normal']:.1f}.",
        "",
        "| Model | Errors | Errors with confidence > 0.99 | Median confidence on errors |",
        "| --- | ---: | ---: | ---: |",
    ]
    for name, row in result["confidence_on_errors"].items():
        lines.append(
            f"| {name} | {row['errors']} | {row['errors_above_0.99']:.1%} | {row['median_confidence_on_errors']:.4f} |"
        )

    results_dir = args.output_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "diagnostics.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (results_dir / "diagnostics.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
