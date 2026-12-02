"""Reproduce section 2.5 on CPU, keeping the main experiment's checkpoints separate."""
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
from importlib.metadata import version

import numpy as np

from data import DATA as DATA_FILE, ROOT

DATA = DATA_FILE.parent
NAMES = [f"{model}_s{seed}" for model in ("mlp", "cnn", "vit") for seed in range(3)]
PINS = {"torch": "2.9.1", "torchvision": "0.24.1", "numpy": "2.5.4",
        "scikit-learn": "1.9.1", "pillow": "13.0.0"}


def environment():
    versions = {k: version(k) for k in PINS}
    if sys.version_info[:2] != (3, 12) or any(versions[k].split("+")[0] != v for k, v in PINS.items()):
        raise RuntimeError("Use Python 3.12 and the package versions in assignment5-data/README.md")
    return {"python": platform.python_version(), "packages": versions,
            "cpu_threads": min(6, os.cpu_count() or 1), "workers": 4, "epochs": 40}


def train_one(name, folder, data):
    model, seed = name.split("_s")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS=str(min(6, os.cpu_count() or 1)),
               MKL_NUM_THREADS=str(min(6, os.cpu_count() or 1)), OPENBLAS_NUM_THREADS="1")
    def call(script, *args):
        subprocess.run([sys.executable, str(ROOT/script), *map(str, args)], cwd=ROOT, env=env, check=True)
    run = folder/"runs"/name
    call("train.py", "--model", model, "--seed", seed, "--data", data/"dermamnist_28.npz", "--out", run)
    call("infer.py", "--ckpt", run/"best.pt", "--data", data/"dermamnist_28.npz", "--out", folder/"preds"/(name+".csv"))


def summarize(folder, data, env):
    ref = json.loads((data/"baseline_scores.json").read_text())
    with np.load(data/"dermamnist_28.npz") as arrays:
        y = arrays["test_labels"].reshape(-1)
    rows = {}
    for name in NAMES:
        model, seed = name.split("_s")
        run = folder/"runs"/name
        meta = json.loads((run/"training.json").read_text())
        spec = meta["spec"]
        assert meta["gpu_peak_bytes"] is None and meta["torch"] == env["packages"]["torch"]
        assert spec["seed"] == int(seed) and spec["config"]["name"] == model
        assert spec["fraction"] == 1 and spec["mask"] == "full" and spec["epochs"] == 40
        with (run/"log.csv").open(newline="") as f:
            logs = list(csv.DictReader(f))
        assert [int(r["epoch"]) for r in logs] == list(range(1,41))
        best = max(logs, key=lambda r: float(r["val_macro_f1"]))
        assert abs(float(best["val_macro_f1"])-meta["best_val_macro_f1"]) < 1e-12
        file = folder/"preds"/(name+".csv")
        with file.open(newline="") as f:
            preds = list(csv.DictReader(f))
        p = np.array([[float(row["prob_"+c]) for c in ("akiec","bcc","bkl","df","mel","nv","vasc")] for row in preds])
        pred = p.argmax(axis=1)
        assert np.array_equal([int(row["index"]) for row in preds], np.arange(len(y)))
        assert np.array_equal(pred, [int(row["pred"]) for row in preds]) and np.allclose(p.sum(1), 1, rtol=0, atol=1e-5)
        cm = np.bincount(7*y.astype(int)+pred, minlength=49).reshape(7,7)
        acc = float(cm.trace()/len(y))
        f1 = float(np.mean(2*cm.diagonal()/(cm.sum(0)+cm.sum(1))))
        metrics = json.loads((folder/"preds"/name/"metrics.json").read_text())
        assert np.array_equal(cm,metrics["confusion"]) and abs(f1-metrics["macro_f1"])<1e-12 and abs(acc-metrics["acc"])<1e-12
        target = ref[model]["seeds"][seed]
        rows[name] = {"best_epoch":int(best["epoch"]), "acc":acc, "macro_f1":f1, "delta_acc":acc-target["acc"],
                      "delta_macro_f1":f1-target["macro_f1"], "csv_sha256":hashlib.sha256(file.read_bytes()).hexdigest()}
    return {"environment":env, "samples":len(y), "scores":rows}


if __name__ == "__main__":
    env = environment()
    folder = ROOT/"runs"/"reference_cpu"
    for name in NAMES:
        train_one(name, folder, DATA)
    (ROOT/"reference_cpu.json").write_text(json.dumps(summarize(folder, DATA, env), indent=2)+"\n", encoding="utf-8")
