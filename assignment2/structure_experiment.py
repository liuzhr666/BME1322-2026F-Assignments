"""Compare two fixed, equally sized Bayesian network structures on MNIST.

Run from the repository root:
    python assignment2/structure_experiment.py --data-dir ../assignment2-data/mnist
"""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
import numpy as np

from bayes_net import BayesNetClassifier, HORIZONTAL_PARENTS, MIXED_PARENTS
from main import IndependentRegionalClassifier, evaluate, paired_outcomes, save_figure, verify_data
from mnist_loader import load_mnist


HERE = Path(__file__).resolve().parent
SPLIT_SEED = 20261013
VALIDATION_SIZE = 10000
ALPHA = 1.0


class HorizontalBayesNet(BayesNetClassifier):
    feature_parents = HORIZONTAL_PARENTS


class MixedBayesNet(BayesNetClassifier):
    feature_parents = MIXED_PARENTS


def stratified_split(y, validation_size=VALIDATION_SIZE, seed=SPLIT_SEED):
    """Allocate an exact validation size proportionally across the ten digits."""
    y = np.asarray(y)
    if not 0 < validation_size < len(y):
        raise ValueError("validation_size must be between zero and the sample count.")
    counts = np.bincount(y, minlength=10)
    quotas = counts * (validation_size / len(y))
    allocated = np.floor(quotas).astype(int)
    remainder = validation_size - allocated.sum()
    order = np.argsort(-(quotas - allocated), kind="stable")
    allocated[order[:remainder]] += 1
    rng = np.random.default_rng(seed)
    train, validation = [], []
    for digit, size in enumerate(allocated):
        indices = rng.permutation(np.flatnonzero(y == digit))
        validation.extend(indices[:size])
        train.extend(indices[size:])
    return np.sort(train).astype(np.int64), np.sort(validation).astype(np.int64)


def context_summary(model):
    counts = np.concatenate([row.ravel() for row in model.parent_counts_])
    return {
        "total": int(len(counts)),
        "unobserved": int((counts == 0).sum()),
        "fewer_than_10": int((counts < 10).sum()),
    }


def plot_structures(directory):
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 7.2))
    for ax, parents, title in zip(
        axes, (HORIZONTAL_PARENTS, MIXED_PARENTS),
        ("Horizontal | 8 horizontal edges", "Mixed | 4 horizontal + 4 vertical edges"),
    ):
        positions = [(i % 3, -(i // 3)) for i in range(12)]
        for child, parent in enumerate(parents):
            if parent is not None:
                vertical = child // 3 != parent // 3
                ax.add_patch(FancyArrowPatch(
                    positions[parent], positions[child], arrowstyle="-|>",
                    mutation_scale=18, shrinkA=20, shrinkB=20, linewidth=2.4,
                    color="#15806b" if vertical else "#c56a28",
                ))
        for i, (x, y) in enumerate(positions):
            ax.text(x, y, f"F{i + 1}", ha="center", va="center", fontsize=12,
                    bbox={"boxstyle": "round,pad=0.55", "fc": "#eef6f5", "ec": "#245a81"})
        ax.set(xlim=(-0.55, 2.55), ylim=(-3.45, 0.65), aspect="equal")
        ax.set_title(title, fontsize=12, pad=10)
        ax.axis("off")
    fig.suptitle("Controlled comparison of feature dependencies", fontsize=15)
    fig.text(0.5, 0.055, "Both graphs: Y -> every Fi; 12 features, 5 states each, 1,769 free parameters.\n"
             "Feature nodes follow the same 4 x 3 image grid. Class edges are shared and omitted here.",
             ha="center", fontsize=10)
    fig.tight_layout(rect=(0, 0.1, 1, 0.94))
    save_figure(fig, directory, "structure_comparison")


def write_summary(result, path):
    lines = [
        "# 手工网络结构对比", "",
        f"官方训练集按类别分层划分为 50,000 张拟合集和 10,000 张验证集，随机种子为 {SPLIT_SEED}。",
        "两个候选结构均含 8 条特征边、4 个仅以类别为父节点的特征和 1,769 个自由参数。",
        "验证集 Macro F1 为选择指标；若相同，保留水平结构。", "",
        f"验证集选择：`{result['selected_graph']}`。", "",
    ]
    for split, title in (("validation", "验证集：50,000 张拟合"), ("test", "测试集：60,000 张重新拟合")):
        lines.extend([
            f"## {title}", "",
            "| 模型 | Accuracy | Macro Precision | Macro Recall | Macro F1 |",
            "| --- | ---: | ---: | ---: | ---: |",
        ])
        for name, metrics in result[split]["models"].items():
            values = " | ".join(f"{100 * metrics[key]:.3f}%" for key in
                                ("accuracy", "macro_precision", "macro_recall", "macro_f1"))
            lines.append(f"| {name} | {values} |")
        paired = result[split]["paired_mixed_vs_horizontal"]
        lines.extend([
            "", "水平结构为基线，横纵混合结构为候选。", "",
            "| 水平 / 横纵混合 | 正确 | 错误 |", "| --- | ---: | ---: |",
            f"| 正确 | {paired['both_correct']} | {paired['regressed']} |",
            f"| 错误 | {paired['corrected']} | {paired['both_wrong']} |", "",
            "| 数字 | 水平结构 Recall | 横纵混合 Recall | 差值（百分点） |",
            "| --- | ---: | ---: | ---: |",
        ])
        for horizontal, mixed in zip(result[split]["models"]["horizontal"]["per_class"],
                                     result[split]["models"]["mixed"]["per_class"]):
            lines.append(f"| {horizontal['digit']} | {100 * horizontal['recall']:.3f}% | "
                         f"{100 * mixed['recall']:.3f}% | "
                         f"{100 * (mixed['recall'] - horizontal['recall']):+.3f} |")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=HERE.parent.parent / "assignment2-data" / "mnist")
    parser.add_argument("--output-dir", type=Path, default=HERE)
    args = parser.parse_args()
    results_dir = args.output_dir / "results"
    figures = args.output_dir / "figures"
    results_dir.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    hashes = verify_data(args.data_dir)
    train_images, y_train, test_images, y_test = load_mnist(args.data_dir)
    X_train = train_images.reshape(-1, 784)
    X_test = test_images.reshape(-1, 784)
    fit_indices, validation_indices = stratified_split(y_train)
    definitions = (
        ("independent_regions", IndependentRegionalClassifier),
        ("horizontal", HorizontalBayesNet),
        ("mixed", MixedBayesNet),
    )
    result = {
        "protocol": {
            "seed": SPLIT_SEED, "alpha": ALPHA, "fit_size": len(fit_indices),
            "validation_size": len(validation_indices), "refit_size": len(y_train),
            "test_size": len(y_test), "selection_metric": "validation macro_f1",
            "tie_break": "horizontal", "feature_design": "fixed 12 regional densities",
            "graphs": {"horizontal": list(HORIZONTAL_PARENTS), "mixed": list(MIXED_PARENTS)},
            "fit_class_counts": np.bincount(y_train[fit_indices], minlength=10).tolist(),
            "validation_class_counts": np.bincount(y_train[validation_indices], minlength=10).tolist(),
            "validation_indices_sha256": hashlib.sha256(validation_indices.astype("<i8").tobytes()).hexdigest(),
            "dataset_sha256": hashes,
        },
    }
    arrays = {"fit_indices": fit_indices, "validation_indices": validation_indices,
              "validation_y_true": y_train[validation_indices], "test_y_true": y_test}
    validation_metrics = {}
    for name, model_class in definitions:
        model = model_class(ALPHA).fit(X_train[fit_indices], y_train[fit_indices])
        predicted = model.predict(X_train[validation_indices])
        validation_metrics[name] = evaluate(y_train[validation_indices], predicted)
        validation_metrics[name]["cpt_contexts"] = context_summary(model)
        arrays[f"validation_{name}"] = predicted
    result["validation"] = {
        "models": validation_metrics,
        "paired_mixed_vs_horizontal": paired_outcomes(
            arrays["validation_y_true"], arrays["validation_horizontal"], arrays["validation_mixed"]),
    }
    result["selected_graph"] = (
        "mixed" if validation_metrics["mixed"]["macro_f1"] > validation_metrics["horizontal"]["macro_f1"]
        else "horizontal"
    )
    print(f"Validation selection: {result['selected_graph']}", flush=True)
    # Structure selection is complete before the official test predictions are evaluated.
    test_metrics = {}
    for name, model_class in definitions:
        model = model_class(ALPHA).fit(X_train, y_train)
        predicted = model.predict(X_test)
        test_metrics[name] = evaluate(y_test, predicted)
        test_metrics[name]["cpt_contexts"] = context_summary(model)
        arrays[f"test_{name}"] = predicted
        print(f"{name}: validation F1={validation_metrics[name]['macro_f1']:.5f}, "
              f"test accuracy={test_metrics[name]['accuracy']:.5f}, test F1={test_metrics[name]['macro_f1']:.5f}",
              flush=True)
    result["test"] = {
        "models": test_metrics,
        "paired_mixed_vs_horizontal": paired_outcomes(y_test, arrays["test_horizontal"], arrays["test_mixed"]),
    }
    (results_dir / "structure_metrics.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    np.savez_compressed(results_dir / "structure_predictions.npz", **arrays)
    write_summary(result, results_dir / "structure_metrics.md")
    plot_structures(figures)
    print(f"Saved structure comparison under {args.output_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
