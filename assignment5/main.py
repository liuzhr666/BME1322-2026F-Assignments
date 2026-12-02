"""Reproduce training, predictions, plots and reports from the published data."""
import argparse
from pathlib import Path
from data import DATA, ROOT
from ablations import experiments


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=("all","train","infer","report"), default="all")
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--reuse", action="store_true", help="reuse completed runs with the same configuration")
    a = p.parse_args()
    if a.stage in ("all","train"):
        from train import fit
        for name, cfg, seed, fraction, mask in experiments():
            fit(ROOT/"runs"/name, cfg, seed, fraction, mask, a.data, reuse=a.reuse)
    if a.stage in ("all","infer"):
        from infer import export
        for name, *_ in experiments():
            export(ROOT/"runs"/name/"best.pt", a.data, "test", ROOT/"preds"/(name+".csv"))
    if a.stage in ("all","report"):
        from reporting import generate
        generate(a.data)


if __name__ == "__main__":
    main()
