"""Reproduce training, test-set metrics, the feature ablation, and figures.

Example (from the repository root):
    python assignment2/main.py --data-dir ../assignment2-data/mnist
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.path import Path as FigurePath
import numpy as np

from bayes_net import (
    BayesNetClassifier, COL_EDGES, DENSITY_THRESHOLDS, FEATURE_NAMES,
    FEATURE_PARENTS, ROW_EDGES, extract_features,
)
from mnist_loader import load_mnist
from naive_bayes import NaiveBayesClassifier


HERE = Path(__file__).resolve().parent
COLORS = {"nb": "#245a81", "bn": "#15806b", "edge": "#c56a28"}


class IndependentRegionalClassifier(BayesNetClassifier):
    """Controlled ablation: same 12 discrete features, with all feature edges removed."""

    feature_parents = (None,) * 12


def evaluate(y_true, y_pred):
    """Compute a true-row/predicted-column confusion matrix and macro metrics."""
    confusion = np.bincount(10 * y_true + y_pred, minlength=100).reshape(10, 10)
    true_positive = np.diag(confusion).astype(float)
    support = confusion.sum(axis=1)
    predicted = confusion.sum(axis=0)
    precision = np.divide(true_positive, predicted, out=np.zeros(10), where=predicted != 0)
    recall = np.divide(true_positive, support, out=np.zeros(10), where=support != 0)
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros(10),
        where=(precision + recall) != 0,
    )
    return {
        "accuracy": float(true_positive.sum() / len(y_true)),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "confusion_matrix": confusion.tolist(),
        "per_class": [
            {
                "digit": digit,
                "precision": float(precision[digit]),
                "recall": float(recall[digit]),
                "f1": float(f1[digit]),
                "support": int(support[digit]),
            }
            for digit in range(10)
        ],
    }


def confusion_details(y_true, y_pred, confusion):
    directed = sorted(
        [(int(confusion[a, b]), a, b) for a in range(10) for b in range(10) if a != b],
        key=lambda item: (-item[0], item[1], item[2]),
    )
    pairs = sorted(
        [(int(confusion[a, b] + confusion[b, a]), a, b) for a in range(10) for b in range(a + 1, 10)],
        key=lambda item: (-item[0], item[1], item[2]),
    )
    samples = []
    for count, actual, predicted in directed[:6]:
        if count:
            index = int(np.flatnonzero((y_true == actual) & (y_pred == predicted))[0])
            samples.append({"test_index": index, "true": actual, "predicted": predicted})
    return {
        "top_directed_confusions": [
            {"true": a, "predicted": b, "count": count} for count, a, b in directed[:10]
        ],
        "top_confused_pairs": [
            {"digits": [a, b], "count": count} for count, a, b in pairs[:10]
        ],
        "error_examples": samples,
    }


def paired_outcomes(y_true, baseline, candidate):
    """Compare correctness on the same images, rather than only net accuracy."""
    baseline_correct = baseline == y_true
    candidate_correct = candidate == y_true
    corrected = int((~baseline_correct & candidate_correct).sum())
    regressed = int((baseline_correct & ~candidate_correct).sum())
    return {
        "both_correct": int((baseline_correct & candidate_correct).sum()),
        "corrected": corrected,
        "regressed": regressed,
        "both_wrong": int((~baseline_correct & ~candidate_correct).sum()),
        "net_correct_change": corrected - regressed,
    }


def verify_data(data_dir):
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    hashes = {}
    for name, expected in manifest["sha256"].items():
        actual = hashlib.sha256((data_dir / name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch: {name}")
        hashes[name] = actual
    return hashes


def save_figure(fig, directory, name):
    fig.savefig(directory / f"{name}.png", dpi=180, bbox_inches="tight", facecolor="white")
    fig.savefig(directory / f"{name}.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_confusion(confusion, title, directory, name):
    fig, ax = plt.subplots(figsize=(8.2, 7.1))
    display = ax.imshow(confusion, cmap="Blues", vmin=0)
    for row in range(10):
        for col in range(10):
            ax.text(
                col, row, str(confusion[row, col]), ha="center", va="center", fontsize=9,
                color="white" if confusion[row, col] > confusion.max() * 0.55 else "#203040",
            )
    ax.set(xticks=range(10), yticks=range(10), xlabel="Predicted digit", ylabel="True digit", title=title)
    fig.colorbar(display, ax=ax, fraction=0.046, pad=0.04, label="Number of test images")
    fig.tight_layout()
    save_figure(fig, directory, name)


def plot_errors(images, samples, title, directory, name):
    fig, axes = plt.subplots(2, 3, figsize=(8.4, 5.8))
    for ax, sample in zip(axes.flat, samples):
        ax.imshow(images[sample["test_index"]], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        ax.set_title(
            f"True {sample['true']}  /  Predicted {sample['predicted']}\nTest index {sample['test_index']}",
            fontsize=10,
        )
        ax.axis("off")
    for ax in list(axes.flat)[len(samples) :]:
        ax.axis("off")
    fig.suptitle(title, fontsize=14)
    fig.tight_layout()
    save_figure(fig, directory, name)


def plot_feature_extraction(train_images, y_train, directory):
    """Illustrate the fixed first training image, without selecting by test results."""
    image = train_images[0]
    states = extract_features(image.reshape(1, 784))[0]
    densities = np.array([
        image[ROW_EDGES[row]:ROW_EDGES[row + 1], COL_EDGES[col]:COL_EDGES[col + 1]].mean() / 255
        for row in range(4) for col in range(3)
    ])
    fig, (original, features) = plt.subplots(1, 2, figsize=(12, 6))
    original.imshow(image, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    original.add_patch(Rectangle((3.5, 3.5), 20, 20, fill=False, edgecolor="#f3bf59", linewidth=2))
    original.vlines(np.array(COL_EDGES[1:-1]) - 0.5, 3.5, 23.5, colors="#f3bf59", linewidth=1.5)
    original.hlines(np.array(ROW_EDGES[1:-1]) - 0.5, 3.5, 23.5, colors="#f3bf59", linewidth=1.5)
    for i in range(12):
        row, col = divmod(i, 3)
        original.text(
            (COL_EDGES[col] + COL_EDGES[col + 1] - 1) / 2,
            (ROW_EDGES[row] + ROW_EDGES[row + 1] - 1) / 2,
            f"F{i + 1}", color="white", ha="center", va="center", fontsize=9,
            bbox={"boxstyle": "round,pad=0.15", "fc": "#203040", "ec": "none", "alpha": 0.75},
        )
    original.set(
        title=f"Training image 0 | True digit {int(y_train[0])}",
        xlabel="Pixel column (zero-based)", ylabel="Pixel row (zero-based)",
        xticks=(0, 4, 11, 17, 24, 27), yticks=(0, 4, 9, 14, 19, 24, 27),
    )
    features.imshow(states.reshape(4, 3), cmap="Blues", vmin=0, vmax=4)
    for i, (density, state) in enumerate(zip(densities, states)):
        row, col = divmod(i, 3)
        features.text(
            col, row, f"F{i + 1}\nd={density:.3f}\nstate={state}", ha="center", va="center",
            fontsize=10, color="white" if state >= 3 else "#203040",
        )
    features.set(
        title="Regional mean / 255 -> discrete state",
        xticks=range(3), xticklabels=("Left", "Center", "Right"),
        yticks=range(4), yticklabels=("Row 1", "Row 2", "Row 3", "Row 4"),
    )
    features.set_xticks(np.arange(-0.5, 3, 1), minor=True)
    features.set_yticks(np.arange(-0.5, 4, 1), minor=True)
    features.grid(which="minor", color="white", linewidth=2)
    features.tick_params(which="minor", bottom=False, left=False)
    fig.suptitle("From raw pixels to 12 discrete regional features", fontsize=15)
    fig.text(
        0.5, 0.035,
        f"Feature vector (F1-F12): {states.tolist()}\n"
        "Bins: [0, .05), [.05, .15), [.15, .30), [.30, .50), [.50, 1]",
        ha="center", fontsize=10,
    )
    fig.tight_layout(rect=(0, 0.12, 1, 0.94))
    save_figure(fig, directory, "feature_extraction")
    return {
        "split": "train", "index": 0, "label": int(y_train[0]),
        "densities": densities.tolist(), "states": states.tolist(),
        "density_thresholds": list(DENSITY_THRESHOLDS),
    }


def plot_network(directory):
    fig, ax = plt.subplots(figsize=(12, 9))
    roots = [i for i, parent in enumerate(FEATURE_PARENTS) if parent is None]
    children = {parent: child for child, parent in enumerate(FEATURE_PARENTS) if parent is not None}
    positions = {}
    for column, root in enumerate(roots):
        node, level = root, 0
        while node is not None:
            positions[node] = ((column - 1.5) * 2.5, 2.4 - level * 2.2)
            node = children.get(node)
            level += 1
    for x, y in positions.values():
        level = (2.4 - y) / 2.2
        route_x = x - 1.25 + level * 0.2
        path = FigurePath(
            [(0, 4.05), (route_x, 3.55 - level * 0.12), (route_x, y), (x - 0.65, y)],
            [FigurePath.MOVETO, FigurePath.LINETO, FigurePath.LINETO, FigurePath.LINETO],
        )
        ax.add_patch(FancyArrowPatch(
            path=path, arrowstyle="-|>", mutation_scale=13,
            linewidth=1.1, color=COLORS["nb"], alpha=0.5,
        ))
    for child, parent in enumerate(FEATURE_PARENTS):
        if parent is not None:
            ax.add_patch(FancyArrowPatch(
                positions[parent], positions[child], arrowstyle="-|>", mutation_scale=17,
                shrinkA=35, shrinkB=35,
                linewidth=2.5, color=COLORS["edge"],
            ))
    for i, position in positions.items():
        ax.text(
            *position, f"F{i + 1}\n{FEATURE_NAMES[i].replace('_', ' ')}", ha="center", va="center",
            fontsize=10, bbox={"boxstyle": "round,pad=0.6", "fc": "#eef6f5", "ec": COLORS["bn"], "lw": 1.5},
        )
    ax.text(
        0, 4.5, "Y\nDigit 0-9", ha="center", va="center", color="white", fontsize=14,
        bbox={"boxstyle": "round,pad=0.7", "fc": COLORS["nb"], "ec": COLORS["nb"]},
    )
    ax.set(xlim=(-5.3, 5.3), ylim=(-3.1, 5.2), aspect="equal")
    ax.set_title("Selected Bayesian network: mixed spatial dependencies", fontsize=16, pad=12)
    ax.text(0, -2.9, "Blue: Y to every feature (12 edges)   |   Orange: adjacent regions (8 edges)",
            ha="center", fontsize=10)
    ax.axis("off")
    fig.tight_layout()
    save_figure(fig, directory, "network_structure")


def write_metrics_markdown(models, comparison, feature_example, path):
    lines = [
        "# Recorded evaluation results", "",
        "All metrics use the 10,000-image official test set; macro averages include all ten digits.", "",
        "| Model | Accuracy | Macro precision | Macro recall | Macro F1 | Fit (s) | Predict (s) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, result in models.items():
        values = " | ".join(f"{100 * result[key]:.3f}%" for key in ("accuracy", "macro_precision", "macro_recall", "macro_f1"))
        lines.append(f"| {name} | {values} | {result['fit_seconds']:.4f} | {result['predict_seconds']:.4f} |")
    lines.extend([
        "", "## Paired comparison", "",
        "Baseline: independent regional features. Candidate: Bayesian network. Same 10,000 images.", "",
        "| Baseline / Bayesian network | Correct | Wrong |",
        "| --- | ---: | ---: |",
        f"| Correct | {comparison['both_correct']} | {comparison['regressed']} |",
        f"| Wrong | {comparison['corrected']} | {comparison['both_wrong']} |", "",
        f"Corrected: {comparison['corrected']}; regressed: {comparison['regressed']}; "
        f"net correct change: {comparison['net_correct_change']}.",
        "", "## Feature extraction example", "",
        f"Training image {feature_example['index']}; true digit {feature_example['label']}.",
        f"Feature vector (F1-F12): `{feature_example['states']}`.", "",
        "| Feature | Density | State |", "| --- | ---: | ---: |",
    ])
    for i, (density, state) in enumerate(zip(feature_example["densities"], feature_example["states"]), 1):
        lines.append(f"| F{i} | {density:.6f} | {state} |")
    for name, result in models.items():
        lines.extend(["", f"## {name}", "", "Rows are true labels; columns are predicted labels.", "",
                      "| True / Predicted | " + " | ".join(map(str, range(10))) + " |",
                      "| --- | " + " | ".join(["---:"] * 10) + " |"])
        for digit, row in enumerate(result["confusion_matrix"]):
            lines.append(f"| {digit} | " + " | ".join(map(str, row)) + " |")
        lines.extend(["", "| Digit | Precision | Recall | F1 | Support |", "| --- | ---: | ---: | ---: | ---: |"])
        for row in result["per_class"]:
            lines.append(f"| {row['digit']} | {100 * row['precision']:.3f}% | {100 * row['recall']:.3f}% | {100 * row['f1']:.3f}% | {row['support']} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=HERE.parent.parent / "assignment2-data" / "mnist")
    parser.add_argument("--output-dir", type=Path, default=HERE)
    args = parser.parse_args()
    figures = args.output_dir / "figures"
    results_dir = args.output_dir / "results"
    figures.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    hashes = verify_data(args.data_dir)
    train_images, y_train, test_images, y_test = load_mnist(args.data_dir)
    X_train = train_images.reshape(-1, 784)
    X_test = test_images.reshape(-1, 784)
    print(f"Verified MNIST: train={X_train.shape}, test={X_test.shape}", flush=True)
    models = {}
    predictions = {"y_true": y_test}
    definitions = [
        ("naive_bayes", NaiveBayesClassifier, "Bernoulli naive Bayes"),
        ("bayes_net", BayesNetClassifier, "Small Bayesian network"),
        ("independent_regions", IndependentRegionalClassifier, "Independent regional features (ablation)"),
    ]
    for name, model_class, title in definitions:
        model = model_class(alpha=1.0)
        start = time.perf_counter()
        model.fit(X_train, y_train)
        fit_seconds = time.perf_counter() - start
        start = time.perf_counter()
        predicted = model.predict(X_test)
        predict_seconds = time.perf_counter() - start
        result = evaluate(y_test, predicted)
        result.update({"fit_seconds": fit_seconds, "predict_seconds": predict_seconds})
        confusion = np.array(result["confusion_matrix"])
        result.update(confusion_details(y_test, predicted, confusion))
        if name == "bayes_net":
            # Context = one class and, where present, one feature-parent value.
            contexts = np.concatenate([counts.ravel() for counts in model.parent_counts_])
            result["cpt_contexts"] = {
                "total": int(len(contexts)),
                "unobserved": int((contexts == 0).sum()),
                "fewer_than_10": int((contexts < 10).sum()),
            }
        models[name] = result
        predictions[name] = predicted
        print(f"{name}: accuracy={result['accuracy']:.5f}, macro_f1={result['macro_f1']:.5f}", flush=True)
        if name != "independent_regions":
            plot_confusion(confusion, title, figures, f"confusion_{name}")
            plot_errors(test_images, result["error_examples"], title + ": error examples", figures, f"errors_{name}")
            np.savetxt(results_dir / f"confusion_{name}.csv", confusion, fmt="%d", delimiter=",")
    plot_network(figures)
    feature_example = plot_feature_extraction(train_images, y_train, figures)
    comparison = {
        "baseline": "independent_regions", "candidate": "bayes_net",
        **paired_outcomes(y_test, predictions["independent_regions"], predictions["bayes_net"]),
    }
    output = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "matplotlib": matplotlib.__version__, "platform": platform.platform()},
        "dataset": {"training_size": len(y_train), "test_size": len(y_test), "sha256": hashes},
        "protocol": {
            "alpha": 1.0, "nb_threshold": 128, "feature_design": "fixed regional densities",
            "structure_design": "manual", "selected_structure": "mixed",
            "structure_selection": "validation macro_f1; stratified 50000/10000 split; seed 20261013",
            "alpha_search": False,
        },
        "models": models,
        "paired_comparison": comparison,
        "feature_example": feature_example,
    }
    (results_dir / "metrics.json").write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    np.savez_compressed(results_dir / "predictions.npz", **predictions)
    write_metrics_markdown(models, comparison, feature_example, results_dir / "metrics.md")
    print(f"Saved results and figures under {args.output_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
