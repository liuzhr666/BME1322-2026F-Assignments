"""Attribution on matched test images: last post-ReLU CNN features and CLS rollout."""
import hashlib

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data import CLASSES, ROOT, tensors, split_arrays
from infer import restore

MODEL_LABELS = {"mlp": "MLP", "cnn": "CNN", "vit": "ViT", "no-position": "no-position"}


def gradcam(model, x, label):
    cache = {}
    def capture(_, __, activation):
        cache["feature"] = activation
        def backward(grad):
            cache["gradient"] = grad.detach()
        activation.register_hook(backward)
    hook = model.features.register_forward_hook(capture)
    try:
        model.zero_grad(set_to_none=True)
        model(x)[0,label].backward()
        a = cache["feature"].detach()
        g = cache["gradient"]
        raw = (a*g.mean((2,3), keepdim=True)).sum(1)[0]
        cam = raw.relu()
        # GAP-linear readout gives an independent analytical gradient and map.
        expected = (a[0]*model.head.weight[label,:,None,None].detach()).sum(0)/49
        err = float((raw-expected).abs().max())
        rect = float((cam-expected.clamp_min(0)).abs().max())
        if err>1e-8 or rect>1e-8:
            raise ValueError("GAP/linear analytical Grad-CAM mismatch")
        return cam, max(err,rect)
    finally:
        hook.remove()


@torch.no_grad()
def rollout(model,x):
    scores, matrices = model(x, return_attention=True)
    if not torch.allclose(scores,model(x),atol=1e-8,rtol=1e-8):
        raise ValueError("attention output changed logits")
    eye=torch.eye(50,dtype=x.dtype)
    joint=eye
    for layer in matrices:
        joint=((layer[0]+eye)/2)@joint
    if not torch.allclose(joint.sum(1),torch.ones(50,dtype=x.dtype)):
        raise ValueError("attention mass not conserved")
    return joint[0,1:].reshape(7,7)


def view(grid):
    high=F.interpolate(grid[None,None],size=(28,28),mode="bilinear",align_corners=False)[0,0].numpy()
    span=np.ptp(high)
    return (high-high.min())/span if span>1e-15 else np.zeros_like(high)


def matched(preds,y):
    correct=np.array([p.argmax(1)==y for p in preds])
    conf=np.array([p.max(1) for p in preds])
    common=np.flatnonzero(correct.all(0))
    wrong=np.flatnonzero((~correct).all(0))
    if len(common)<4 or len(wrong)<2:
        raise ValueError("insufficient paired examples")
    hi=common[np.argsort(-conf[:,common].min(0),kind="stable")[:2]]
    rem=np.setdiff1d(common,hi)
    lo=rem[np.argsort(conf[:,rem].max(0),kind="stable")[:2]]
    err=wrong[np.argsort(-conf[:,wrong].min(0),kind="stable")[:2]]
    return list(zip(["correct-high"]*2+["correct-low"]*2+["wrong"]*2,np.r_[hi,lo,err].tolist()))


def figures(data, probs, destination):
    x,y=tensors(data,"test")
    images,_=split_arrays(data,"test")
    nets={n:restore(ROOT/"runs"/d/"best.pt")[0] for n,d in
          [("cnn","cnn_s0"),("vit","vit_s0"),("no-position","vit_nopos")]}
    # Bind visual observations to the images and displayed heatmaps, not CSV rounding.
    signatures={name:hashlib.sha256() for name in nets}
    records=[]
    for kind,idx in matched([probs["cnn_s0"],probs["vit_s0"]],y.numpy()):
        maps={}
        for name,model in nets.items():
            p=probs[{"cnn":"cnn_s0","vit":"vit_s0","no-position":"vit_nopos"}[name]][idx]
            cls=int(p.argmax())
            im=x[idx:idx+1].double()
            if name=="cnn":
                grid,err=gradcam(model,im,cls)
            else:
                grid,err=rollout(model,im),None
            maps[name]=grid.numpy()
            hot=view(grid)
            i,j=np.unravel_index(int(grid.argmax()),(7,7))
            signatures[name].update(f"{name}/{kind}/{idx}/{int(y[idx])}/{cls}/{i}/{j}".encode())
            signatures[name].update(images[idx].tobytes())
            signatures[name].update(np.rint(255*hot).astype(np.uint8).tobytes())
            fig,axes=plt.subplots(1,3,figsize=(7.2,2.5),layout="constrained")
            axes[0].imshow(images[idx]);axes[0].set_title("Image")
            hm=axes[1].imshow(hot,cmap="inferno",vmin=0,vmax=1)
            axes[1].set_title("Attribution");fig.colorbar(hm,ax=axes[1],shrink=.72)
            axes[2].imshow(images[idx]);axes[2].imshow(hot,cmap="inferno",alpha=.4,vmin=0,vmax=1)
            axes[2].set_title("Overlay (0.4)")
            for ax in axes: ax.axis("off")
            fig.suptitle(f"{MODEL_LABELS[name]} #{idx}  truth={CLASSES[int(y[idx])]}  pred={CLASSES[cls]} ({p[cls]:.3f})")
            fn=f"{name}_{idx}.png"
            fig.savefig(destination/fn,dpi=135);plt.close(fig)
            records.append(dict(model=name,kind=kind,index=idx,truth=CLASSES[int(y[idx])],
                                pred=CLASSES[cls],confidence=float(p[cls]),peak=[int(i+1),int(j+1)],
                                span=float(grid.max()-grid.min()),cam_error=err,file=fn))
        def corr(a,b):
            u,v=maps[a].ravel(),maps[b].ravel()
            return float(np.corrcoef(u,v)[0,1]) if np.std(u)>0 and np.std(v)>0 else None
        for rec in records[-3:]:
            rec["cnn_vit_corr"]=corr("cnn","vit")
            rec["position_corr"]=corr("vit","no-position")
    # Test a normalized zero tensor, before min-max scaling can amplify tiny variations.
    blank=torch.zeros_like(x[:1],dtype=torch.float64)
    k=int(nets["cnn"](blank).argmax())
    z,_=gradcam(nets["cnn"],blank,k)
    # Diagnostic copy: keep weights, BN statistics, input and target class fixed.
    from copy import deepcopy
    edge=deepcopy(nets["cnn"])
    for layer in edge.modules():
        if isinstance(layer,torch.nn.Conv2d):
            layer.padding_mode="replicate"
    edge_z,_=gradcam(edge,blank,k)
    return records,dict(overlay_sha256={name:s.hexdigest() for name,s in signatures.items()},
                        blank_class=CLASSES[k],blank_range=[z.min().item(),z.max().item()],
                        blank_replicate_span=(edge_z.max()-edge_z.min()).item(),
                        blank_std=z.std().item(),max_cam_error=max(r["cam_error"] for r in records if r["model"]=="cnn"))
