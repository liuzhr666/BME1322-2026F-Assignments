"""Training-set checks for the fixed feature and edge design (no test images).

These statistics are post-hoc diagnostics. They do not choose thresholds or edges.

Run from the repository root:
    python assignment2/design_evidence.py --data-dir ../assignment2-data/mnist
"""

import argparse
import json
from pathlib import Path

import numpy as np

from bayes_net import (
    COL_EDGES, HORIZONTAL_PARENTS, MIXED_PARENTS, N_STATES, ROW_EDGES, extract_features,
)
from main import verify_data
from mnist_loader import load_mnist


HERE = Path(__file__).resolve().parent


def regional_densities(X):
    images = X.reshape(-1, 28, 28).astype(np.float64)
    densities = np.empty((len(images), 12))
    for row in range(4):
        for col in range(3):
            region = images[:, ROW_EDGES[row] : ROW_EDGES[row + 1], COL_EDGES[col] : COL_EDGES[col + 1]]
            densities[:, 3 * row + col] = region.mean(axis=(1, 2)) / 255.0
    return densities


def conditional_mutual_information(features, y, a, b):
    """I(F_a; F_b | Y) in nats, from plug-in frequencies."""
    total = 0.0
    for digit in range(10):
        mask = y == digit
        joint = np.bincount(
            features[mask, a] * N_STATES + features[mask, b], minlength=N_STATES**2
        ).reshape(N_STATES, N_STATES) / mask.sum()
        product = joint.sum(axis=1, keepdims=True) @ joint.sum(axis=0, keepdims=True)
        nonzero = joint > 0
        total += mask.mean() * float((joint[nonzero] * np.log(joint[nonzero] / product[nonzero])).sum())
    return total


def edges(parents):
    return {(parent, child) for child, parent in enumerate(parents) if parent is not None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=HERE.parent.parent / "assignment2-data" / "mnist")
    parser.add_argument("--output-dir", type=Path, default=HERE)
    args = parser.parse_args()

    verify_data(args.data_dir)
    X_train, y_train, _, _ = load_mnist(args.data_dir)
    X_train = X_train.reshape(len(X_train), -1)
    features = extract_features(X_train)
    densities = regional_densities(X_train)
    images = X_train.reshape(-1, 28, 28).astype(np.float64)
    central_share = images[:, 4:24, 4:24].sum(axis=(1, 2)) / images.sum(axis=(1, 2))

    mixed, horizontal = edges(MIXED_PARENTS), edges(HORIZONTAL_PARENTS)
    pairs = []
    for row in range(4):
        for col in range(3):
            index = 3 * row + col
            if col < 2:
                pairs.append(("horizontal", index, index + 1))
            if row < 3:
                pairs.append(("vertical", index, index + 3))
    adjacency = sorted(
        (
            {
                "pair": f"F{a + 1}-F{b + 1}",
                "direction": direction,
                "cmi_nats": conditional_mutual_information(features, y_train, a, b),
                "in_mixed": (a, b) in mixed,
                "in_horizontal": (a, b) in horizontal,
            }
            for direction, a, b in pairs
        ),
        key=lambda item: -item["cmi_nats"],
    )

    result = {
        "scope": "official training set only (60,000 images); post-hoc diagnostics",
        "density_quantiles": {
            str(q): float(v) for q, v in zip((0.1, 0.25, 0.5, 0.75, 0.9), np.quantile(densities, (0.1, 0.25, 0.5, 0.75, 0.9)))
        },
        "density_exactly_zero_share": float((densities == 0).mean()),
        "state_share_all_features": (np.bincount(features.ravel(), minlength=N_STATES) / features.size).tolist(),
        "central_ink_share": {"mean": float(central_share.mean()), "min": float(central_share.min())},
        "adjacent_pairs_by_cmi": adjacency,
        "cmi_sum": {
            "mixed": sum(item["cmi_nats"] for item in adjacency if item["in_mixed"]),
            "horizontal": sum(item["cmi_nats"] for item in adjacency if item["in_horizontal"]),
        },
    }

    lines = [
        "# Design evidence (training set only)",
        "",
        "Post-hoc diagnostics on the 60,000 official training images; they did not select thresholds or edges.",
        "",
        f"Central 20 x 20 ink share: mean {result['central_ink_share']['mean']:.2%}, minimum {result['central_ink_share']['min']:.2%}.",
        "",
        "| Density quantile | 10% | 25% | 50% | 75% | 90% |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
        "| Value | " + " | ".join(f"{v:.3f}" for v in result["density_quantiles"].values()) + " |",
        "",
        "| State | 0 | 1 | 2 | 3 | 4 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
        "| Share | " + " | ".join(f"{v:.1%}" for v in result["state_share_all_features"]) + " |",
        "",
        "| Adjacent pair | Direction | I(Fa; Fb given Y), nats | Mixed | Horizontal |",
        "| --- | --- | ---: | :---: | :---: |",
    ]
    for item in adjacency:
        lines.append(
            f"| {item['pair']} | {item['direction']} | {item['cmi_nats']:.4f} | "
            f"{'yes' if item['in_mixed'] else ''} | {'yes' if item['in_horizontal'] else ''} |"
        )
    lines += [
        "",
        f"Sum over the 8 feature edges: mixed {result['cmi_sum']['mixed']:.4f}, horizontal {result['cmi_sum']['horizontal']:.4f}.",
    ]

    results_dir = args.output_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "design_evidence.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (results_dir / "design_evidence.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
