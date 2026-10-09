"""Regenerate report figures from saved JSON; optional matplotlib, never used by AI.

Install requirements-figures.txt only to regenerate figures. Playing, testing,
benchmarking and auditing the game need only the Python standard library.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelcolor": "#263345", "text.color": "#263345",
                         "svg.hashsalt": "gomoku-assignment1"})
    output = ROOT / "figures"
    output.mkdir(exist_ok=True)

    def save(fig, name):
        fig.savefig(output / f"{name}.svg", bbox_inches="tight", metadata={"Date": None})
        fig.savefig(output / f"{name}.png", bbox_inches="tight", dpi=180)
        plt.close(fig)

    perf = json.loads((ROOT / "results" / "quality_performance.json").read_text(encoding="utf-8"))
    variants = (("previous", "Previous version", "#9AA7B5"),
                ("current", "Final version", "#168078"),
                ("without_line_cache", "Final, no line cache", "#D89538"),
                ("without_incremental_ordering", "Final, no incremental order", "#5D83BC"))
    fig, ax = plt.subplots(figsize=(10.3, 5.2))
    for offset, (key, label, color) in enumerate(variants):
        values = [next(r["mean_case_median_s"] * 1000 for r in perf["summary"]
                       if r["N"] == n and r["variant"] == key) for n in (5, 9, 15)]
        bars = ax.barh([i + (offset - 1.5) * 0.19 for i in range(3)], values,
                       height=0.17, color=color, label=label)
        ax.bar_label(bars, labels=[f"{v:.1f}" for v in values], padding=4, fontsize=9)
    ax.set_yticks(range(3), ["5 × 5, K=5, depth 4", "9 × 9, K=5, depth 3", "15 × 15, K=5, depth 3"])
    ax.invert_yaxis()
    ax.set_xlim(0, max(r["mean_case_median_s"] for r in perf["summary"]) * 1150)
    ax.set_xlabel("Time (ms) — mean of six case medians, five runs per case")
    ax.set_title("Fixed-depth search cost", loc="left", fontsize=16, fontweight="bold", pad=17)
    ax.grid(axis="x", alpha=0.18)
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.32), ncol=2, frameon=False)
    fig.text(0.02, -0.015, "The three current variants match in score, move and node count; the previous version uses different candidate limits.\n"
             "All variants complete the same depth with threat extensions and fork filtering disabled.",
             fontsize=9, color="#5E6B79")
    fig.tight_layout()
    save(fig, "search_cost")

    intervals = json.loads((ROOT / "results" / "quality_intervals.json").read_text(encoding="utf-8"))["summary"]
    matches = json.loads((ROOT / "results" / "quality.json").read_text(encoding="utf-8"))["summary"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), sharex=True, sharey=True)
    cases = [(9, 0.1), (9, 0.3), (15, 0.1), (15, 0.3)]
    for ax, opponent, title, color in zip(axes, ("previous", "defensive"),
                                         ("Against previous version", "Against defensive baseline"),
                                         ("#168078", "#5D83BC")):
        for index, (n, budget) in enumerate(cases):
            kind = f"current_vs_{opponent}_{budget:g}s"
            row = next(r for r in intervals if r["kind"] == kind and r["N"] == n)
            counts = next(r for r in matches if r["kind"] == kind and r["N"] == n and r["a_color"] == "all")
            mean = 100 * row["score_rate"]
            low, high = [100 * v for v in row["paired_bootstrap_95"]]
            ax.errorbar(mean, index, xerr=[[mean - low], [high - mean]], fmt="o",
                        color=color, capsize=4, markersize=7, linewidth=2)
            ax.text(103, index, f"{counts['wins']}/{counts['draws']}/{counts['losses']}",
                    va="center", fontsize=9)
        ax.axvline(50, color="#A7B0B8", linestyle="--", linewidth=1)
        ax.set_xlim(-3, 126)
        ax.set_xticks((0, 25, 50, 75, 100))
        ax.set_title(title, loc="left", fontsize=13, pad=14)
        ax.text(103, -0.62, "W/D/L", fontsize=9)
        ax.set_xlabel("Final version's score (%)")
        ax.grid(axis="x", alpha=0.15)
    axes[0].set_yticks(range(4), ["9 × 9, K=4 · 0.1 s", "9 × 9, K=4 · 0.3 s",
                                "15 × 15, K=5 · 0.1 s", "15 × 15, K=5 · 0.3 s"])
    axes[0].invert_yaxis()
    fig.suptitle("Held-out openings with both color assignments", fontsize=16, fontweight="bold", y=1.02)
    fig.text(0.02, -0.025, "20 games = 10 opening pairs per row. Draws count as half a point.\n"
             "95% percentile bootstrap intervals resample opening pairs (5,000 draws); small-sample descriptive evidence.",
             fontsize=9, color="#5E6B79")
    fig.tight_layout()
    save(fig, "paired_matches")
    print(f"Saved two figures as PNG and SVG in {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
