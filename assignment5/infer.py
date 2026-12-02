"""Checkpoint-only inference; scalar temperature is fitted on validation logits."""
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score

from data import DATA, tensors
from models import build


def restore(ckpt):
    c = torch.load(ckpt, map_location="cpu", weights_only=True)
    m = build(c["config"])
    m.load_state_dict(c["state_dict"])
    return m.eval().double(), c


@torch.no_grad()
def logits(m, x, batch):
    return torch.cat([m(b.double()) for b in x.split(batch)]).numpy()


def bins(p,y):
    conf = p.max(1)
    correct = p.argmax(1)==y
    which = np.searchsorted(np.linspace(0,1,16)[1:-1], conf, side="left")
    return [[int((which==b).sum()),float(conf[which==b].mean()),float(correct[which==b].mean())]
            for b in range(15) if (which==b).any()]


def ece(p,y):
    return float(sum(n*abs(acc-conf) for n,conf,acc in bins(p,y))/len(y))


def risk(p,y):
    order = np.argsort(-p.max(1),kind="stable")
    counts = np.arange(1,len(y)+1)
    return counts/len(y), np.cumsum(p.argmax(1)[order]!=y[order])/counts


def measure(p,y):
    cm = confusion_matrix(y,p.argmax(1),labels=range(7))
    recall = cm.diagonal()/cm.sum(1)
    mel, flagged = y==4, p[:,4]>=.5
    cov,r = risk(p,y)
    return dict(acc=float(np.trace(cm)/len(y)), bacc=float(recall.mean()),
                macro_f1=float(f1_score(y,p.argmax(1),labels=range(7),average="macro",zero_division=0)),
                per_class_recall=recall.tolist(),confusion=cm.tolist(),
                auc_ovr=float(roc_auc_score(y,p,multi_class="ovr",average="macro")),
                auc_mel=float(roc_auc_score(mel,p[:,4])), ece=ece(p,y),
                mel_sensitivity=float(flagged[mel].mean()),mel_specificity=float((~flagged[~mel]).mean()),
                confidence_bias=float(p.max(1).mean()-(p.argmax(1)==y).mean()),
                coverage_risk_lt_10=float(cov[r < .10].max(initial=0)),
                risk_at_80=float(r[int(np.ceil(.8*len(y)))-1]), reliability=bins(p,y))


def csv_bytes(p, classes):
    import io
    s = io.StringIO(newline="")
    w = csv.writer(s,lineterminator="\n")
    w.writerow(["index",*["prob_"+c for c in classes],"pred","confidence"])
    for i,row in enumerate(p):
        k = int(row.argmax())
        w.writerow([i,*[format(v,".12g") for v in row],k,format(row[k],".12g")])
    return s.getvalue().encode("ascii")


def export(ckpt, data, split, out, batch=128):
    torch.set_num_threads(4)
    model,c = restore(ckpt)
    kwargs = dict(mean=c["mean"],std=c["std"],mask=c["mask"])
    x,y = tensors(data,split,**kwargs)
    vx,vy = tensors(data,"val",**kwargs)
    v = logits(model,vx,batch)
    def nll(logt):
        scores = v/np.exp(logt)
        return float((logsumexp(scores,axis=1)-scores[np.arange(len(v)),vy.numpy()]).mean())
    fit = minimize_scalar(nll,bounds=(-4,4),method="bounded")
    if not fit.success:
        raise RuntimeError("temperature optimization failed")
    t = float(np.exp(fit.x))
    tick = time.perf_counter()
    z = logits(model,x,batch)
    p = softmax(z,axis=1)
    seconds = time.perf_counter()-tick
    if not np.isfinite(p).all() or np.max(abs(p.sum(1)-1))>=1e-5:
        raise ValueError("invalid probability matrix")
    m = measure(p,y.numpy())
    m.update(temperature=t, ece_scaled=ece(softmax(z/t,axis=1),y.numpy()),
             reliability_scaled=bins(softmax(z/t,axis=1),y.numpy()), split=split,
             inference_device="CPU float64",images_per_second=len(y)/seconds,
             val_nll_raw=nll(0), val_nll_scaled=nll(fit.x))
    payload = csv_bytes(p,c["classes"])
    if ckpt.parent.name in ("cnn_s0","vit_s0","mlp_s0"):
        p2 = softmax(logits(model,x,batch),axis=1)
        diff = float(np.max(abs(softmax(logits(model,x,67),axis=1)-p)))
        if csv_bytes(p2,c["classes"])!=payload or diff>=1e-6:
            raise ValueError("inference contract failed")
        m.update(repeat_md5=hashlib.md5(payload).hexdigest(),batch_max_abs_diff=diff)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(payload)
    # Keep a separate metrics.json per model; avoid collisions between CSV exports.
    dst=out.parent/out.stem/"metrics.json"
    dst.parent.mkdir(exist_ok=True)
    dst.write_text(json.dumps(m,indent=2))
    return m


if __name__ == "__main__":
    a=argparse.ArgumentParser()
    a.add_argument("--ckpt",type=Path,required=True)
    a.add_argument("--data",type=Path,default=DATA)
    a.add_argument("--split",choices=["train","val","test"],default="test")
    a.add_argument("--out",type=Path,required=True)
    a.add_argument("--batch-size",type=int,default=128)
    args=a.parse_args()
    export(args.ckpt,args.data,args.split,args.out,args.batch_size)
