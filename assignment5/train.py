"""Fit one configuration; checkpoint selection uses validation labels only."""
import argparse
import csv
import json
import math
import os
import platform
import random
import time
from pathlib import Path

import numpy as np
import psutil
import torch
from torch import nn
from sklearn.metrics import f1_score

from data import ROOT, DATA, CLASSES, MEAN, STD, tensors, train_loader, next_seed
from models import build, config


def seed_all(seed):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(min(6, os.cpu_count() or 1))


@torch.no_grad()
def validation(model, x, y, device):
    model.eval()
    pred = torch.cat([model(b.to(device)).argmax(1).cpu() for b in x.split(256)]).numpy()
    return float((pred == y.numpy()).mean()), f1_score(y, pred, average="macro", labels=range(7), zero_division=0)


def fit(folder, cfg, seed=0, fraction=1., mask="full", data=DATA, epochs=40, reuse=False):
    folder = Path(folder)
    spec = dict(config=cfg, seed=seed, fraction=fraction, mask=mask, epochs=epochs)
    marker = folder/"training.json"
    if reuse and marker.exists() and (folder/"best.pt").exists():
        if json.loads(marker.read_text())["spec"] == spec:
            return
    seed_all(seed)
    folder.mkdir(parents=True, exist_ok=True)
    marker.unlink(missing_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr = train_loader(data, fraction, mask)
    vx, vy = tensors(data, "val", mask=mask)
    model = build(cfg).to(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.05)
    steps = len(tr)
    def factor(step):
        if step < 3*steps:
            return (step+1)/(3*steps)
        return .5*(1+math.cos(math.pi*(step-3*steps)/max(1, (epochs-3)*steps)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, factor)
    cuda = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=.1)
    best, peak = -1., 0
    proc = psutil.Process()
    start = time.perf_counter()
    with (folder/"log.csv").open("w", newline="") as file:
        log = csv.writer(file)
        log.writerow(["epoch","train_loss","val_acc","val_macro_f1","lr","seconds"])
        for epoch in range(1, epochs+1):
            tick = time.perf_counter()
            model.train()
            loss_sum = 0.
            for step, (x,y) in enumerate(tr):
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device.type, enabled=cuda):
                    loss = loss_fn(model(x.to(device)), y.to(device))
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sched.step()
                value = loss.detach().item()
                if not math.isfinite(value):
                    raise FloatingPointError(f"{folder.name} epoch={epoch} batch={step}")
                if epoch == 1 and step == 0:
                    print(f"{folder.name}: first update loss={value:.6f}", flush=True)
                loss_sum += value
                if step in (0, steps-1):
                    rss = sum(p.memory_info().rss for p in [proc, *proc.children(recursive=True)] if p.is_running())
                    peak = max(peak, rss)
            next_seed()  # The reference validation DataLoader consumes a base seed.
            acc, f1 = validation(model, vx, vy, device)
            if f1 > best:
                best = float(f1)
                torch.save(dict(state_dict=model.state_dict(), config=cfg, classes=CLASSES,
                                mean=MEAN, std=STD, seed=seed, mask=mask, best_epoch=epoch,
                                best_val_macro_f1=best), folder/"best.tmp")
                (folder/"best.tmp").replace(folder/"best.pt")
            log.writerow([epoch,loss_sum/steps,acc,float(f1),opt.param_groups[0]["lr"],time.perf_counter()-tick])
            file.flush()
    elapsed = time.perf_counter()-start
    meta = dict(spec=spec, params=sum(p.numel() for p in model.parameters()), seconds=elapsed,
                gpu_peak_bytes=torch.cuda.max_memory_allocated() if cuda else None,
                sampled_peak_rss_bytes=peak, device=torch.cuda.get_device_name() if cuda else platform.processor(),
                torch=str(torch.__version__), best_val_macro_f1=best)
    marker.write_text(json.dumps(meta,indent=2))
    print(f"{folder.name}: finished {epochs} epochs in {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--model", choices=["mlp","cnn","vit"],required=True)
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--data",type=Path,default=DATA)
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    fit(a.out or ROOT/"runs"/f"{a.model}_s{a.seed}",config(a.model),a.seed,data=a.data)
