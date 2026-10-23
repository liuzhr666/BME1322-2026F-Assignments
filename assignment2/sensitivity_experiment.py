"""Validation-set sensitivity to the smoothing alpha, the NB binarization threshold, and the split.

Alpha and threshold use the same 50,000 / 10,000 stratified split as structure_experiment.py;
the split check repeats the structure comparison on further splits with seeds fixed in advance.
The test set is never loaded into a model. The public classifiers keep alpha=1.0 and pixel > 128.

Run from the repository root:
    python assignment2/sensitivity_experiment.py --data-dir ../assignment2-data/mnist
"""

import argparse
import json
from pathlib import Path

import numpy as np

from bayes_net import BayesNetClassifier
from main import evaluate, verify_data
from mnist_loader import load_mnist
from naive_bayes import NaiveBayesClassifier
from structure_experiment import SPLIT_SEED, HorizontalBayesNet, MixedBayesNet, stratified_split


HERE = Path(__file__).resolve().parent
ALPHAS = (0.001, 0.01, 0.1, 0.5, 1.0, 5.0, 20.0, 100.0, 1000.0)
THRESHOLDS = (0, 32, 64, 96, 128, 160, 192)
SPLIT_SEEDS = (SPLIT_SEED, 1, 2, 3, 4, 5)


def macro_f1(model, X_fit, y_fit, X_val, y_val):
    return evaluate(y_val, model.fit(X_fit, y_fit).predict(X_val))["macro_f1"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=HERE.parent.parent / "assignment2-data" / "mnist")
    parser.add_argument("--output-dir", type=Path, default=HERE)
    args = parser.parse_args()

    verify_data(args.data_dir)
    X_train, y_train, _, _ = load_mnist(args.data_dir)
    X_train = X_train.reshape(len(X_train), -1)
    fit_indices, validation_indices = stratified_split(y_train)
    split = (X_train[fit_indices], y_train[fit_indices], X_train[validation_indices], y_train[validation_indices])

    alpha_rows = [
        {
            "alpha": alpha,
            "naive_bayes": macro_f1(NaiveBayesClassifier(alpha), *split),
            "bayes_net": macro_f1(BayesNetClassifier(alpha), *split),
        }
        for alpha in ALPHAS
    ]
    # Binarize at t, then map to 0/255 so the unchanged model's "> 128" reproduces that binary image.
    X_fit, y_fit, X_val, y_val = split
    threshold_rows = [
        {
            "threshold": t,
            "naive_bayes": macro_f1(
                NaiveBayesClassifier(), (X_fit > t) * 255, y_fit, (X_val > t) * 255, y_val
            ),
        }
        for t in THRESHOLDS
    ]
    split_rows = []
    for seed in SPLIT_SEEDS:
        fit, validation = stratified_split(y_train, seed=seed)
        seed_split = (X_train[fit], y_train[fit], X_train[validation], y_train[validation])
        horizontal = macro_f1(HorizontalBayesNet(), *seed_split)
        mixed = macro_f1(MixedBayesNet(), *seed_split)
        split_rows.append({"seed": seed, "horizontal": horizontal, "mixed": mixed, "difference": mixed - horizontal})
    result = {
        "split": {"fit_size": len(fit_indices), "validation_size": len(validation_indices)},
        "metric": "validation macro F1",
        "alpha": alpha_rows,
        "naive_bayes_threshold": threshold_rows,
        "structure_by_split": split_rows,
    }

    lines = [
        "# Validation sensitivity (macro F1)",
        "",
        f"Fit on {len(fit_indices):,} training images; evaluated on {len(validation_indices):,} validation images.",
        "",
        "| alpha | Naive Bayes | Bayesian network |",
        "| ---: | ---: | ---: |",
    ]
    lines += [f"| {row['alpha']:g} | {row['naive_bayes']:.2%} | {row['bayes_net']:.2%} |" for row in alpha_rows]
    lines += ["", "| NB threshold (pixel > t) | Naive Bayes |", "| ---: | ---: |"]
    lines += [f"| {row['threshold']} | {row['naive_bayes']:.2%} |" for row in threshold_rows]
    lines += ["", "| Split seed | Horizontal BN | Mixed BN | Mixed − horizontal |", "| ---: | ---: | ---: | ---: |"]
    lines += [
        f"| {row['seed']} | {row['horizontal']:.2%} | {row['mixed']:.2%} | {row['difference'] * 100:+.2f} pp |"
        for row in split_rows
    ]

    results_dir = args.output_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "sensitivity.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (results_dir / "sensitivity.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
