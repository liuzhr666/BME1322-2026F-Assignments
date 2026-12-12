"""Build the figures and Markdown directly from completed runs and prediction files."""
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.special import softmax
from sklearn.metrics import f1_score, roc_auc_score

from ablations import experiments
from data import ROOT, CLASSES, MEAN, STD, mask_input, split_arrays, tensors
from explain import MODEL_LABELS, figures as explain_figures
from infer import bins, ece, logits, measure, restore, risk

NAMES = ("mlp","cnn","vit")

# Signatures of the six reviewed overlays per model, computed in explain.figures.
REVIEWED = {
    "cnn": "329992d2a9fd91757256afa3ea7493b817cf7b3cd658dd2f2eb64b7da005d3cf",
    "vit": "90cec65a4839739f9f2506b5439da7ec20e20a78a57e03c7cdec43ab28ba5196",
    "no-position": "340679c1c77b7882f920ab021f9263b047950e91c1b4cb534ccac49895e697ae",
}


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def table(headers, rows):
    fmt=lambda row: "| " + " | ".join(map(str,row)) + " |"
    return "\n".join([fmt(headers),fmt(["---"]*len(headers)),*(fmt(r) for r in rows)])


def save(fig, dest):
    fig.savefig(dest,dpi=140,bbox_inches="tight")
    plt.close(fig)


def pm(arr,digits=4):
    return f"{np.mean(arr):.{digits}f} ± {np.std(arr):.{digits}f}"


def checked_predictions(name, cfg, seed, fraction, mask, meta, log, metrics, x, y):
    """Check provenance before writing any figures or either report."""
    model, ckpt = restore(ROOT/"runs"/name/"best.pt")
    spec = dict(config=cfg, seed=seed, fraction=fraction, mask=mask, epochs=40)
    best = int(np.argmax(log["val_macro_f1"]))
    if (meta["spec"] != spec or ckpt["config"] != cfg or ckpt["seed"] != seed
            or meta["params"] != sum(p.numel() for p in model.parameters())
            or ckpt["mask"] != mask or ckpt["classes"] != CLASSES
            or tuple(ckpt["mean"]) != MEAN or tuple(ckpt["std"]) != STD
            or log.dtype.names != ("epoch","train_loss","val_acc","val_macro_f1","lr","seconds")
            or not all(np.isfinite(log[k]).all() for k in log.dtype.names)
            or not np.array_equal(log["epoch"], np.arange(1,41))
            or ckpt["best_epoch"] != best+1
            or ckpt["best_val_macro_f1"] != log["val_macro_f1"][best]
            or meta["best_val_macro_f1"] != ckpt["best_val_macro_f1"]):
        raise ValueError(f"{name}: checkpoint, configuration and training log do not match")
    with (ROOT/"preds"/(name+".csv")).open(newline="") as f:
        header = next(csv.reader(f))
        rows = np.loadtxt(f,delimiter=",",ndmin=2)
    if (header != ["index",*["prob_"+c for c in CLASSES],"pred","confidence"]
            or rows.shape != (len(y),len(header))
            or not np.array_equal(rows[:,0],np.arange(len(y)))):
        raise ValueError(f"{name}: invalid test CSV columns or sample order")
    p = rows[:,1:-2]
    inputs = x if mask == "full" else mask_input(x.clone(),mask)
    expected = softmax(logits(model,inputs,128),axis=1)
    if (not np.allclose(p,expected,rtol=0,atol=1e-8) or (p < 0).any()
            or not np.allclose(p.sum(1),1,rtol=0,atol=1e-5)
            or not np.array_equal(p.argmax(1),expected.argmax(1))
            or not np.array_equal(rows[:,-2],p.argmax(1))
            or not np.array_equal(rows[:,-1],p.max(1))):
        raise ValueError(f"{name}: checkpoint and test CSV disagree. Run main.py --stage infer")
    if not np.isfinite(metrics["temperature"]) or metrics["temperature"] <= 0:
        raise ValueError(f"{name}: invalid calibration temperature")
    actual = measure(p,y)
    scaled = rescale(p,metrics["temperature"])
    actual["ece_scaled"] = ece(scaled,y)
    actual["reliability_scaled"] = bins(scaled,y)
    if metrics["split"] != "test" or any(
            k not in metrics or np.shape(value) != np.shape(metrics[k]) or
            not np.allclose(value,metrics[k],rtol=0,atol=1e-9) for k,value in actual.items()):
        raise ValueError(f"{name}: test CSV and metrics disagree. Run main.py --stage infer")
    return p


def rescale(p, temperature):
    # log(p) differs from the original logits by a row-wise additive constant.
    with np.errstate(divide="ignore"):
        return softmax(np.log(p)/temperature,axis=1)


def peak_memory(records):
    parts=[]
    for label,peaks in [("GPU 显存",[r["gpu_peak_bytes"] for r in records if r["gpu_peak_bytes"] is not None]),
                        ("CPU 采样 RSS",[r["sampled_peak_rss_bytes"] for r in records if r["gpu_peak_bytes"] is None])]:
        if peaks:
            parts.append(f"{label} {max(peaks)/2**20:.1f}")
    return "、".join(parts)


def generate(data):
    torch.set_num_threads(4)
    dest=ROOT/"figures"
    dest.mkdir(exist_ok=True)
    names=[n for n,*_ in experiments()]
    m={n:read(ROOT/"preds"/n/"metrics.json") for n in names}
    meta={n:read(ROOT/"runs"/n/"training.json") for n in names}
    probs={}
    logs={}
    x,test_y=tensors(data,"test")
    y=test_y.numpy()
    for n,cfg,seed,fraction,mask in experiments():
        logs[n]=np.genfromtxt(ROOT/"runs"/n/"log.csv",delimiter=",",names=True,ndmin=1)
        probs[n]=checked_predictions(n,cfg,seed,fraction,mask,meta[n],logs[n],m[n],x,y)
    baseline=read(data.parent/"baseline_scores.json")
    samples,train_y=split_arrays(data,"train")
    _,val_y=split_arrays(data,"val")
    counts=np.stack([np.bincount(labels,minlength=7) for labels in [train_y,val_y,y]])
    majority=np.zeros((len(y),7));majority[:,5]=1
    null=measure(majority,y)
    fig,axes=plt.subplots(7,3,figsize=(4.6,8.4),layout="constrained")
    for k in range(7):
        for ax,i in zip(axes[k],np.where(train_y==k)[0][:3]):
            ax.imshow(samples[i]);ax.set_title(f"{CLASSES[k]} #{i}",fontsize=8);ax.axis("off")
    save(fig,dest/"classes.png")
    fig,axes=plt.subplots(2,3,figsize=(11,5),sharey="row",layout="constrained")
    fig2,axcm=plt.subplots(1,3,figsize=(12,4),layout="constrained")
    fig3,(axcal,axrisk)=plt.subplots(1,2,figsize=(9,4),layout="constrained")
    axcal.plot([0,1],[0,1],":",color="grey")
    fig4,axdata=plt.subplots(figsize=(5,3.5),layout="constrained")
    curves={}
    for j,model in enumerate(NAMES):
        label=MODEL_LABELS[model]
        for seed in range(3):
            n=f"{model}_s{seed}"
            l=logs[n]
            axes[0,j].plot(l["epoch"],l["train_loss"],label=str(seed))
            axes[1,j].plot(l["epoch"],l["val_macro_f1"])
        axes[0,j].set_title(label);axes[0,j].legend(title="Seed",fontsize=7)
        axes[1,j].set_xlabel("Epoch")
        if j==0:
            axes[0,j].set_ylabel("Train loss")
            axes[1,j].set_ylabel("Validation macro-F1")
        n=model+"_s0"
        cm=np.array(m[n]["confusion"])
        im=axcm[j].imshow(cm/cm.sum(1,keepdims=True),vmin=0,vmax=1,cmap="Blues")
        for a,b in np.ndindex(7,7):
            axcm[j].text(b,a,str(cm[a,b]),ha="center",va="center",fontsize=6,
                         color="white" if cm[a,b]/cm[a].sum()>.5 else "black")
        axcm[j].set(xticks=range(7),xticklabels=CLASSES,yticks=range(7),yticklabels=CLASSES,
                    xlabel="Prediction",ylabel="Truth",title=label+" (seed 0)")
        for key,style in [("reliability","-o"),("reliability_scaled","--x")]:
            rows=np.array(m[n][key])
            axcal.plot(rows[:,1],rows[:,2],style,color=f"C{j}",label=label+(" (scaled)" if "scaled" in key else " (raw)"),ms=3)
        cover,r=risk(probs[n],y)
        axrisk.plot(cover,r,label=label)
        vals=[m[f"{model}_p{i}"]["macro_f1"] for i in (10,25,50)]+[m[n]["macro_f1"]]
        curves[model]=vals
        axdata.plot([10,25,50,100],vals,"-o",label=label)
    axcal.set(xlabel="Mean confidence",ylabel="Accuracy",xlim=(0,1),ylim=(0,1),title="Reliability (seed 0)")
    axrisk.set(xlabel="Coverage",ylabel="Error rate",title="Selective prediction (seed 0)")
    axrisk.axhline(.1,ls=":",color="grey");axcal.legend(fontsize=7);axrisk.legend()
    axdata.set(xlabel="Training data (%)",ylabel="Test macro-F1",xticks=[10,25,50,100]);axdata.legend()
    for fig,file in [(fig,"training.png"),(fig2,"confusion.png"),(fig3,"calibration.png"),(fig4,"data_curve.png")]:
        save(fig,dest/file)
    at,checks=explain_figures(data,probs,dest)
    def values(model,key):
        return np.asarray([m[f"{model}_s{s}"][key] for s in range(3)])
    def summary(model,k):
        return pm(values(model,k))
    def mean(model,key):
        return values(model,key).mean(axis=0)
    def ranking(key):
        return "、".join(MODEL_LABELS[n] for n in sorted(NAMES,key=lambda n:mean(n,key),reverse=True))
    bias=[mean(n,"confidence_bias") for n in NAMES]
    calibration=("三个模型整体都自信不足" if max(bias)<0 else "三个模型整体都过度自信" if min(bias)>0
                 else "各模型的偏差方向不同，正值表示过度自信，负值表示自信不足")
    def nums(xs):
        return "、".join(f"{v:.4f}" for v in xs)
    def link(file, description):
        return f"![{description}](figures/{file})"
    def write(file,items):
        (ROOT/file).write_bytes(("\n\n".join(items)+"\n").encode("utf-8"))
    gpu_main=all(meta[f"{n}_s{s}"]["gpu_peak_bytes"] is not None for n in NAMES for s in range(3))
    out=["# 皮肤镜图像七分类中的结构、校准与归因",
         "## 数据、模型与训练",
         "我沿用 DermaMNIST 官方划分。训练时随机裁剪原图面积的 70%–100% 并缩放到 28×28，再做随机水平翻转、垂直翻转和 ColorJitter（0.1、0.1、0.1、0.02）。三个划分都用发布包给出的训练集 RGB 均值和标准差归一化，验证和测试不做随机增强。",
         "MLP 把图像展平，接两层 256 单元的全连接、BN 和 ReLU。CNN 的三段卷积各含两个 3×3 卷积、BN 和 ReLU，通道数依次为 48、96、192。前两段各做一次 2×2 最大池化，末段对 7×7 特征图做全局平均池化。ViT 将图像分成 49 个 4×4 的 patch，嵌入维度 128，加入可学习的位置编码。四层编码器各用四个注意力头和 256 维前馈层，取 CLS 经 LayerNorm 和线性层分类。",
         "三个模型都从随机权重训练 40 轮，批大小 128。AdamW 的峰值学习率为 0.001，权重衰减 0.05，交叉熵采用 0.1 的标签平滑。学习率逐步更新，前三轮线性预热，之后余弦衰减。我固定 Python、NumPy 和 PyTorch 种子，使用四个数据加载进程，启用确定性 cuDNN，GPU 训练开启自动混合精度。每轮结束后在验证集计算 macro-F1，保存首次达到最高值的检查点。",
         f'训练设备为 {meta["cnn_s0"]["device"]}。三种子结果均按种子 0、1、2 计算均值和总体标准差。时间按每次训练分别统计，内存列取三次运行中的最大峰值。',
         table(["模型","参数量","每轮耗时（秒）","总耗时（秒）","内存峰值（MiB）"],[
             [MODEL_LABELS[model],f'{meta[model+"_s0"]["params"]:,}',pm([logs[f'{model}_s{s}']['seconds'].mean() for s in range(3)],2),
              pm([meta[f'{model}_s{s}']['seconds'] for s in range(3)],1),
              peak_memory([meta[f'{model}_s{s}'] for s in range(3)])] for model in NAMES]),
         "### 复现方法",
         "将发布包中的 `assignment5-data` 放在仓库根目录或仓库旁，在 `assignment5` 目录运行命令。",
         "- 按 `requirements.txt` 配置环境，运行 `python main.py --stage all` 完成主实验和消融，生成预测、图表与两份正文。已有检查点时，先用 `python main.py --stage infer` 重建预测，再用 `python main.py --stage report` 更新报告。\n- 讲义 §2.5 的 CPU 核对使用独立的 Linux x86_64 / Python 3.12 环境。依次运行 `python -m pip install -r requirements-reference.txt` 和 `python check_reference.py` 生成 [九组结果](reference_cpu.json)。主实验读取这份记录。另两组同机对照按 [GPU 对照方法](reference_gpu/README.md) 复现。",
         "## 数据分布",
         table(["划分",*CLASSES],[[s,*row] for s,row in zip(["训练","验证","测试"],counts)]),
         link("classes.png","训练集七类皮肤镜图像，每类三张"),"每行展示该类在训练集里最先出现的三张图。28×28 的输入保留了轮廓与大块色差，细小的网状纹理已经很难分辨。",
         "## 与发布包逐种子核对",
         "每格依次列出 accuracy 和 macro-F1，差值为实测值减发布值。两项绝对差都不超过 0.015 才算通过。"]
    ref_file=ROOT/"reference_cpu.json"
    if ref_file.exists():
        cpu=read(ref_file)
        e=cpu["environment"]; pkg=e["packages"]
        out.extend(["### 发布包版本下的 CPU 复现",
                    f'我用自己的训练和推理代码跑齐九组，按验证集选检查点。CPU 环境为 Python {e["python"]}、PyTorch {pkg["torch"]}、torchvision {pkg["torchvision"]}、NumPy {pkg["numpy"]}、scikit-learn {pkg["scikit-learn"]} 和 Pillow {pkg["pillow"]}。每次训练使用 {e["cpu_threads"]} 个计算线程和 {e["workers"]} 个数据加载进程。'])
        outside=[]
        for model in NAMES:
            rr=[]
            for s in range(3):
                n=f"{model}_s{s}"; v=cpu["scores"][n]; ref=baseline[model]["seeds"][str(s)]
                a=np.array([v["acc"],v["macro_f1"]]); b=np.array([ref["acc"],ref["macro_f1"]])
                assert np.allclose(a-b,[v["delta_acc"],v["delta_macro_f1"]],rtol=0,atol=1e-12)
                ok=np.max(abs(a-b))<=.015
                if not ok:outside.append(n)
                rr.append([s,nums(a),nums(b),nums(a-b),"通过" if ok else "超差"])
            out.extend([f"**{MODEL_LABELS[model]}**",table(["种子","CPU 实测","发布值","差值","判定"],rr)])
        out.append(f"CPU 复现有 {9-len(outside)}/9 组同时满足两项容差。"+("超差组："+"、".join(outside)+"。" if outside else ""))
    main_label="GPU 主实验" if gpu_main else "主实验"
    out.extend(["### "+main_label, f'我用 PyTorch {meta["cnn_s0"]["torch"]} 训练主实验模型。下文的结构比较、校准与归因均使用这组检查点。'])
    failures=[]
    for model in NAMES:
        rr=[]
        for s in range(3):
            n=f"{model}_s{s}";r=baseline[model]["seeds"][str(s)]
            a=np.array([m[n]["acc"],m[n]["macro_f1"]]);b=np.array([r["acc"],r["macro_f1"]])
            ok=np.max(abs(a-b))<=.015
            if not ok:failures.append(n)
            rr.append([s,nums(a),nums(b),nums(a-b),"通过" if ok else "超差"])
        out.extend([f"**{MODEL_LABELS[model]}**",table(["种子","实测","参考","差值","判定"],rr)])
    if failures:
        out.append("超出容差的组合为 "+"、".join(f"`{n}`" for n in failures)+"。我保留验证集选出的检查点及其测试结果。")
    reproduction=(f"按讲义 §2.5 逐种子核对，CPU 对照有 {9-len(outside)}/9 组达标，" if ref_file.exists() else "")
    reproduction+=f"{main_label}有 {9-len(failures)}/9 组达标。"
    control_names=("mlp_s2","vit_s0")
    if failures==list(control_names) and meta["cnn_s0"]["device"]=="NVIDIA GeForce RTX 3090":
        folder=ROOT/"reference_gpu"
        original=[read(folder/(n+"_original.json")) for n in control_names]
        noamp=[read(folder/(n+"_noamp.json")) for n in control_names]
        if all(r["confusion"]==m[n]["confusion"] for n,r in zip(control_names,original)):
            reproduction+="同机运行课程原版脚本，两组超差种子的测试混淆矩阵都与我的结果一致。"
            out.extend(["为排查这两组超差，我在同一台 RTX 3090 上直接运行发布包的 baselines.py，再用副本只将训练函数中的 AMP 开关置为 False。两次都用 4 个数据加载进程训练 40 轮，按验证集选检查点。下表为测试集 macro-F1。",
                        table(["模型 / 种子","讲义发布值","我的 GPU 主实验","参考脚本（AMP）","参考脚本（关 AMP）"],
                              [[n,f'{baseline[n[:-3]]["seeds"][n[-1]]["macro_f1"]:.4f}',f'{m[n]["macro_f1"]:.4f}',f'{r["macro_f1"]:.4f}',f'{v["macro_f1"]:.4f}'] for n,r,v in zip(control_names,original,noamp)]),
                        "关闭 AMP 后，MLP 回到容差内，ViT 与发布值的差距扩大。单独改变训练精度解释不了两组偏差。发布包没有逐轮日志和检查点，我保留了按讲义开启 AMP 的结果。"])
    cnn_mlp=values("cnn","macro_f1")-values("mlp","macro_f1")
    cnn_vit=values("cnn","macro_f1")-values("vit","macro_f1")
    out[1:1]=[f'在同一训练协议下，CNN 相对 MLP 的 macro-F1 平均差为 {cnn_mlp.mean():+.4f}，相对 ViT 为 {cnn_vit.mean():+.4f}。'
              +("CNN 和 ViT 的排名随种子改变。" if min(cnn_vit)<0<max(cnn_vit) else "")
              +f'单看黑色素瘤（mel），七分类召回率为 CNN {mean("cnn","per_class_recall")[4]:.1%}、ViT {mean("vit","per_class_recall")[4]:.1%}。',
              reproduction,
              "四道讨论题和三条实验记录见[讨论与实验记录](analysis.md)，其中比较了固定复核量下两种送审顺序的漏判数。"]
    keys=["acc","bacc","macro_f1","auc_ovr","auc_mel","ece"]
    best_epochs=[int(np.argmax(logs[f"{n}_s{s}"]["val_macro_f1"]))+1 for n in NAMES for s in range(3)]
    cnn_curve=logs["cnn_s0"]["val_macro_f1"]
    calibration_rows=[
        ("温度 T","temperature"),("ECE（校准前）","ece"),("ECE（校准后）","ece_scaled"),
        ("校准前平均置信度 − 准确率","confidence_bias"),
        ("错误率低于 10% 的最大覆盖率","coverage_risk_lt_10"),
        ("80% 覆盖时错误率","risk_at_80"),("推理吞吐量（图像/秒）","images_per_second")]
    out.extend(["## 七分类与黑色素瘤检出",
                "多数类基线对每张图都以概率 1 预测 nv。其余结果为三种子的均值 ± 总体标准差。",
                table(["模型","准确率","平衡准确率","macro-F1","OvR AUC","mel AUC","ECE"],[[MODEL_LABELS[model],*[summary(model,k) for k in keys]] for model in NAMES]+[["多数类",*[f"{null[k]:.4f}" for k in keys]]]),
                table(["逐类召回","测试图数","MLP","CNN","ViT"],[[label,counts[2,j],*[pm(values(n,"per_class_recall")[:,j]) for n in NAMES]] for j,label in enumerate(CLASSES)]),
                "我用混淆矩阵对角线除以对应行的总数计算逐类召回，再核对七类召回的平均值等于 balanced accuracy。发布包 `baselines.py` 的 `per_class_recall` 实际调用的是逐类 F1。",
                table(["模型","mel 二分类敏感度（0.5）","特异度（0.5）","七分类 mel 召回"],[
                    [MODEL_LABELS[model],summary(model,"mel_sensitivity"),summary(model,"mel_specificity"),pm(values(model,"per_class_recall")[:,4])] for model in NAMES]),
                "七分类取概率最大的一类，二分类只看 mel 概率是否达到 0.5。mel 可以排第一而概率低于 0.5，因此两种任务的检出率不同。"
                +("本次 CNN 的平均 macro-F1 更高，ViT 的 mel AUC、二分类敏感度和七分类 mel 召回更高。按七类平均表现选模型，未必能选出更适合检出 mel 的模型。"
                  if cnn_vit.mean()>0 and all(mean("vit",k)>mean("cnn",k) for k in ["auc_mel","mel_sensitivity"])
                  and mean("vit","per_class_recall")[4]>mean("cnn","per_class_recall")[4] else
                  "macro-F1 平均了七类的表现，评估 mel 检出还要看该类的排序和阈值。"),
                link("training.png","三种模型在种子 0、1、2 下的训练损失和验证集 macro-F1"),
                f'九次主实验的验证集 macro-F1 都在第 {min(best_epochs)} 至 {max(best_epochs)} 轮之间首次达到峰值。以种子 0 的 CNN 为例，第 {cnn_curve.argmax()+1} 轮的验证集 macro-F1 为 {cnn_curve.max():.4f}，最后一轮为 {cnn_curve[-1]:.4f}。',
                link("confusion.png","种子 0 的三张七分类混淆矩阵"),"混淆矩阵的行是真值，列是预测。数字是样本数，颜色按行归一化。",
                "## 校准、弃权与推理复现",
                table(["指标","MLP","CNN","ViT"],[
                    [title,*[pm(values(model,k),0 if k=="images_per_second" else 4) for model in NAMES]]
                    for title,k in calibration_rows]),
                f'{calibration}。我在验证集上最小化负对数似然，分别拟合每次训练的温度，再用测试集的 15 个等宽箱计算 ECE。'
                +("三个模型拟合出的温度都小于 1。缩放后，最高类别的概率上升，三个模型的平均 ECE 都下降了。"
                  if all(np.max(values(n,"temperature"))<1 and mean(n,"ece_scaled")<mean(n,"ece") for n in NAMES) else ""),
                f'按原始置信度从高到低保留预测，测试错误率低于 10% 时的平均最大覆盖率依次为 '
                +"、".join(f'{MODEL_LABELS[n]} {mean(n,"coverage_risk_lt_10"):.1%}' for n in sorted(NAMES,key=lambda n:-mean(n,"coverage_risk_lt_10")))+"。"
                +f'这一排名与 accuracy {"一致" if ranking("coverage_risk_lt_10")==ranking("acc") else "不同"}，与 macro-F1 {"一致" if ranking("coverage_risk_lt_10")==ranking("macro_f1") else "不同"}。高置信样本的错误率受其中的类别构成影响，macro-F1 则给七类相同的权重。下图展示种子 0 的曲线。',
                link("calibration.png","种子 0 的校准前后可靠性图与风险–覆盖率曲线"),
                "我用 CPU 双精度前向计算测试集吞吐量，计时包括 softmax。每个种子 0 的检查点在同一环境连续推理两次，比较 CSV 字节，再把批大小从 128 改为 67，逐项核对七类概率。",
                table(["模型（种子 0）","重复推理 CSV MD5","批大小 128/67 的最大概率差"],[
                    [MODEL_LABELS[model],m[model+"_s0"]["repeat_md5"],f"{m[model+'_s0']['batch_max_abs_diff']:.2e}"] for model in NAMES]),
                "## 配对归因",
                "我在种子 0 的共同正确样本中，按两模型较低的置信度从高到低取两张，再从余下样本中按较高的置信度从低到高取两张。对共同误判的样本，按较低的置信度从高到低取两张。每张原图都同时给出 CNN 和 ViT 的归因。",
                "三联图从左到右为原图、归因图和透明度 0.4 的叠加图。CNN 对预测类别的 logit 求 Grad-CAM。ViT 在每层将四头平均注意力与单位阵各取一半，按后层到前层的顺序相乘，取 CLS 指向 49 个 patch 的权重。两种图都先从 7×7 双线性放大到 28×28，再逐图做 min–max 归一化。颜色只表示图内的相对强弱，峰值坐标取自放大前的网格。"])
    # Only reuse descriptions of the inspected images and maps.
    observed = {
        "cnn": {
            797: "亮区覆盖中央红斑，也延伸到周围较浅的皮肤。",
            1557: "纵向亮带穿过中央褐斑，向上延伸到颜色较浅处。",
            900: "淡色斑在中央，最亮处在左下角，右上角也有响应。虽然分类正确，热图很难支持模型主要依靠中央斑块判断的解释。",
            132: "横向亮带沿弯曲暗痕的下缘向右延伸，只有一部分与暗痕重合。",
            1780: "亮区覆盖褐斑的左部和下缘，模型仍把 bkl 判成 nv。",
            1711: "深色斑块中央响应较弱，峰值所在的亮带偏向右侧浅色皮肤，放大后左上角也很亮。"},
        "vit": {
            797: "亮区集中在红斑内部，范围小于同图的 CNN 亮区。",
            1557: "最亮的一小块落在中央褐斑内部，没有覆盖整块褐斑。",
            900: "亮点落在淡色斑中央。两个模型都判对，峰值位置相距很远。",
            132: "中央亮点靠近弯曲暗痕内侧，没有描出整条弧线。",
            1780: "横向亮区落在褐斑中下部，左上角也有响应。两种方法都在斑块附近给出高响应，分类结果也都错了。",
            1711: "亮区与深色斑块的中右部重合。它比 CNN 的亮区更靠近斑块，预测仍是 nv。"},
        "no-position": {
            797: "最亮处仍在红斑内，沿纵向略向下移。",
            1557: "主亮区仍在褐斑中下部，左上角也出现了较强的响应。",
            900: "亮点仍在淡斑中央，预测从正确的 nv 变成了 bkl。",
            132: "弯曲暗痕附近还有亮区，最亮格移到了右下角，预测也变为 bkl。",
            1780: "亮点从褐斑中部移到斑块上方，两次都误判为 nv。",
            1711: "主亮区仍覆盖部分深色斑块，上边缘也有亮点。"},
    }
    signatures=checks["overlay_sha256"]
    same_pair=all(signatures[n]==REVIEWED[n] for n in ("cnn","vit"))
    same_nopos=same_pair and signatures["no-position"]==REVIEWED["no-position"]
    groups={"correct-high":"高置信判对","correct-low":"低置信判对","wrong":"共同误判"}
    previous=None
    for r in at:
        if r["model"]=="no-position":continue
        i,j=r["peak"]
        if previous!=r["kind"]:
            out.append("### "+groups[r["kind"]])
            previous=r["kind"]
        loc="外圈" if i in (1,7) or j in (1,7) else "内区"
        note=observed[r["model"]][r["index"]] if same_pair else ""
        title=f'测试图 {r["index"]} · {MODEL_LABELS[r["model"]]}'
        out.extend([link(r["file"],title+" 归因三联图"),f'{title}。真值 {r["truth"]}，预测 {r["pred"]}（{r["confidence"]:.3f}）。峰值在第 {i} 行、第 {j} 列（{loc}）。'+note])
    out.extend(["### Grad-CAM 自检",
                r"我在 CNN 最后一个 ReLU 的输出上记录特征与梯度。全局平均池化把每个通道的 49 个位置等权平均，分类头对类别 $c$、通道 $k$ 的权重为 $w_{ck}$，因此该通道每个位置的梯度和它们的均值都等于 $w_{ck}/49$。",
                r"我直接用分类头权重和特征图计算 $S_{ij}=\sum_k w_{ck}A^k_{ij}/49$，逐格核对它与梯度钩子算出的加权和是否相同，再核对最终热图是否满足 $L^c_{ij}=\max(0,S_{ij})$。",
                f'六张图在 ReLU 前后的最大绝对误差为 {checks["max_cam_error"]:.2e}。输入归一化后的全零张量时，CNN 预测为 {checks["blank_class"]}。缩放前热图的最小值和最大值分别为 {nums(checks["blank_range"])}，标准差为 {checks["blank_std"]:.3g}。',
                f'空白图为什么还有结构？我在模型副本中只把卷积的零填充改为复制边缘值，保持输入、目标类别、权重和 BN 统计量不变。热图极差从 {np.ptp(checks["blank_range"]):.4f} 变为 {checks["blank_replicate_span"]:.2e}。这个对照说明卷积填充会影响空白图的边缘响应。',
                "## 消融与讨论",
                "所有消融都用种子 0。数据量实验从同一随机排列取嵌套子集，全量点复用主实验。下图和表中给出测试集 macro-F1。",
                link("data_curve.png","种子 0 的测试集 macro-F1 随训练数据比例的变化"),table(["模型","10%","25%","50%","100%"],[[MODEL_LABELS[model],*[f"{v:.4f}" for v in curves[model]]] for model in NAMES]),
                "加宽 MLP 时只把隐藏层宽度从 256 增至 512。ViT 的位置编码置零并冻结。CNN 的边框宽 4 像素，中心为 20×20 像素。掩码在增强和归一化后施加，置零相当于填入训练集通道均值。训练、验证和测试使用相同的掩码。",
                table(["种子 0 对照","accuracy","macro-F1"],[[n,f"{m[n]['acc']:.4f}",f"{m[n]['macro_f1']:.4f}"] for n in ["mlp_s0","mlp_wide","vit_s0","vit_nopos","cnn_s0","cnn_border","cnn_center"]]),
                "### 去掉位置编码后，亮区还在吗？",
                "我用上面相同的六张图和相同的逐图归一化方法，比较有、无位置编码的 ViT。"])
    for r in at:
        if r["model"]!="no-position":continue
        idx=r["index"]
        note=observed["no-position"][idx] if same_nopos else ""
        out.extend([link(r["file"],f"测试图 {idx} 的无位置编码 rollout"),
                    f'测试图 {idx}。真值 {r["truth"]}，预测 {r["pred"]}（{r["confidence"]:.3f}）。'+note])
    out.extend(["有无位置编码的逐格相关、打乱 patch 后的预测变化和两种送审策略的比较见[讨论与实验记录](analysis.md)。",
                "## 数据质量与反思",
                f'训练集中 nv 有 {counts[0,5]} 张、df 只有 {counts[0,3]} 张，多数类能主导 accuracy，我更看重 macro-F1 和逐类召回。发布包缺少患者 ID，同一患者的图像若跨划分，测试成绩可能偏高。边框里可能同时有病灶边缘、标尺和墨迹，所以仅用边框仍能分类，无法单独证明模型利用了采集伪影。',
                "我最容易算错的是逐类召回的分母。以测试集的 df 为例，一张图就会改变单种子召回率约 "
                + f'{100/counts[2,3]:.2f} 个百分点。我用混淆矩阵逐类核对分母后，下一步想检验按训练频数加权能否提高小类召回。',
                "## 资料",
                "课程 Assignment 5 任务书、发布包的 README、baselines.py 和 baseline_scores.json；[HAM10000](https://doi.org/10.1038/sdata.2018.161)；[MedMNIST v2](https://doi.org/10.1038/s41597-022-01721-8)；[Grad-CAM](https://doi.org/10.1109/ICCV.2017.74)；[Attention rollout](https://aclanthology.org/2020.acl-main.385/)。",
                "## AI 使用声明",
                "我使用 OpenAI Codex 辅助编写训练、检查点推理、归因、制图和复核策略比较代码，整理并修订报告，使用 Antigravity 交叉检验。原报告脚本把 CPU 训练未记录的显存写成了 0.0 MiB。我核对训练记录里的两个内存字段，改为 GPU 报告显存峰值、CPU 报告采样到的进程 RSS 峰值。我还用混淆矩阵复算召回率，比较重复推理与不同批大小的预测，并用分类头的解析梯度核对 Grad-CAM。"])
    analyses=discussion(data,m,meta,curves,at,counts,null,values,summary,same_pair,probs,y)
    write("report.md",out)
    write("analysis.md",analyses)
    (dest/"attribution_checks.json").write_bytes((json.dumps(dict(checks=checks,examples=at),indent=2)+"\n").encode("utf-8"))


def patch_permutation_check(data, y):
    x_test, _ = tensors(data, "test")
    perm = np.random.default_rng(0).permutation(49)
    n = x_test.shape[0]
    patches = x_test.unfold(2, 4, 4).unfold(3, 4, 4)
    patches = patches.reshape(n, 3, 49, 4, 4)[:, :, perm, :, :].reshape(n, 3, 7, 7, 4, 4)
    x_perm = patches.permute(0, 1, 2, 4, 3, 5).reshape(n, 3, 28, 28).contiguous()
    out = {}
    for name in ("vit_nopos", "vit_s0", "cnn_s0"):
        net, _ = restore(ROOT/"runs"/name/"best.pt")
        # Use the same batch size and unrounded logits for both halves of the pair.
        p0 = softmax(logits(net, x_test, 256), axis=1)
        p1 = softmax(logits(net, x_perm, 256), axis=1)
        out[name] = dict(
            orig_f1=float(f1_score(y, p0.argmax(1), labels=range(7), average="macro", zero_division=0)),
            perm_f1=float(f1_score(y, p1.argmax(1), labels=range(7), average="macro", zero_division=0)),
            flip_rate=float((p0.argmax(1) != p1.argmax(1)).mean()),
            max_diff=float(np.max(np.abs(p0 - p1))),
        )
    return out


def review_outcomes(p, y, mel, review, k):
    # Both policies keep the original seven-class decisions outside the review set.
    pred = p.argmax(1)
    target = y == mel
    correct = pred == y
    tp = np.count_nonzero(~review & target & correct)
    missed = np.count_nonzero(~review & target & ~correct)
    sent = np.count_nonzero(review & target)
    other = np.count_nonzero(review & ~target)
    assert tp + missed + sent == target.sum() and sent + other == k
    return tp, missed, sent, other, np.count_nonzero(~review & ~correct)


def mel_comparison(data, m, probs, y, mel):
    x_val, y_val = tensors(data,"val")
    positive_val = y_val.numpy() == mel
    positive = y == mel
    required = int(np.ceil(.9*positive_val.sum()))
    kept = int(np.ceil(.8*len(y)))
    budget = len(y)-kept
    temp_rows, review_rows, threshold_rows, differences = [], [], [], []
    outcomes, referral_rates = {}, {}
    for model in NAMES:
        label = MODEL_LABELS[model]
        scaled, low_conf, high_mel, thresholds = [], [], [], []
        for seed in range(3):
            name = f"{model}_s{seed}"
            p = probs[name]
            p_sc = rescale(p,m[name]["temperature"])
            assert np.array_equal(p_sc.argmax(1),p.argmax(1))
            scaled.append(((p_sc[positive,mel]>=.5).mean(),(p_sc[~positive,mel]<.5).mean(),
                           roc_auc_score(positive,p_sc[:,mel])))

            # Fix capacity before comparing rankings. Neither uses the test labels.
            order = np.argsort(-p.max(1),kind="stable")
            review = np.zeros(len(y),dtype=bool)
            review[order[kept:]] = True
            low_conf.append(review_outcomes(p,y,mel,review,budget))
            review.fill(False)
            review[np.argsort(-p[:,mel],kind="stable")[:budget]] = True
            high_mel.append(review_outcomes(p,y,mel,review,budget))

            # Separate binary rule with a target sensitivity, not a capacity cap.
            net,_ = restore(ROOT/"runs"/name/"best.pt")
            val = softmax(logits(net,x_val,256),axis=1)[:,mel]
            threshold = np.sort(val[positive_val])[-required]
            assert (val[positive_val]>=threshold).sum() >= required > (val[positive_val]>threshold).sum()
            refer = p[:,mel]>=threshold
            missed = (~refer & positive).sum()
            other = (refer & ~positive).sum()
            assert refer.sum() == positive.sum()-missed+other
            thresholds.append((threshold,refer.sum(),100*refer.mean(),missed,other,
                               100*refer[positive].mean(),100*(~refer[~positive]).mean()))

        raw = [[m[f"{model}_s{s}"][key] for s in range(3)]
               for key in ("mel_sensitivity","mel_specificity","auc_mel")]
        for method,cols in [("原始",raw),("温度缩放",np.asarray(scaled).T)]:
            temp_rows.append([label,method,*[pm(col) for col in cols]])
        low_conf, high_mel = np.asarray(low_conf), np.asarray(high_mel)
        outcomes[model] = low_conf, high_mel
        for rule,rows in [("低置信度",low_conf),("高 mel 概率",high_mel)]:
            review_rows.append([label,rule,*[pm(col,1) for col in rows[:,:4].T],
                                pm(100*rows[:,4]/kept,1)])
        delta = high_mel-low_conf
        referral_rates[model] = np.mean(thresholds,axis=0)[2]
        differences.append([label,"、".join(f"{n:+.0f}" for n in delta[:,1]),
                            pm(delta[:,1],1),pm(100*delta[:,4]/kept,1)])
        threshold_rows.append([label,*[pm(col,4 if j==0 else 1)
                                      for j,col in enumerate(np.asarray(thresholds).T)]])

    return kept,required,temp_rows,review_rows,differences,threshold_rows,outcomes,referral_rates


def discussion(data,m,meta,curves,at,counts,null,values,summary,same_pair,probs,y):
    f=lambda n:m[n]["macro_f1"]
    switches=[]
    for a,b in [("cnn","vit"),("mlp","cnn"),("mlp","vit")]:
        for i,(l,r) in enumerate(zip([10,25,50],[25,50,100])):
            if (curves[a][i]-curves[b][i])*(curves[a][i+1]-curves[b][i+1]) < 0:
                switches.append(f"{MODEL_LABELS[a]}/{MODEL_LABELS[b]} 在 {l}%–{r}% 间换序")
    paired=[r for r in at if r["model"]=="cnn"]
    mel_index=CLASSES.index("mel")
    cm=np.asarray(m["cnn_s0"]["confusion"])
    mel=cm[mel_index]
    errlabels=sorted([i for i in range(len(CLASSES)) if i!=mel_index],key=lambda i:-mel[i])
    (kept,required,temp_rows,review_rows,differences,threshold_rows,
     outcomes,rates)=mel_comparison(data,m,probs,y,mel_index)
    deltas={n:high-low for n,(low,high) in outcomes.items()}
    budget=len(y)-kept
    review_finding=(
        "CNN 三次都少漏了 mel，ViT 的变化方向随种子而变。两个模型在未送审图像上的七分类错误率都上升了。"
        if (deltas["cnn"][:,1]<0).all() and min(deltas["vit"][:,1])<0<max(deltas["vit"][:,1])
        and all((deltas[k][:,4]>0).all() for k in ("cnn","vit"))
        else "我同时看未送审的漏判数和七分类错误率，以判断改变送审顺序的代价。")
    cnn_low,cnn_high=outcomes["cnn"]
    a,b=cnn_low[0],cnn_high[0]
    example=(f'以种子 0 的 CNN 为例，改按 mel 概率排序后，送审的 mel 从 {a[2]} 张变为 {b[2]} 张。'
             f'未送审的 mel 中，自动判对的从 {a[0]} 张变为 {b[0]} 张，漏判的从 {a[1]} 张变为 {b[1]} 张。'
             f'两种规则各留下 {kept} 张图自动分类，七分类错误分别有 {a[4]} 张和 {b[4]} 张。')
    if b[2]>a[2] and a[0]>b[0] and a[1]>b[1]:
        example+=f'送审的 mel 多了 {b[2]-a[2]} 张，但其中也有原本能判对的图像，漏判只少了 {a[1]-b[1]} 张。'
    threshold_finding=(f'CNN 和 ViT 平均分别转诊 {rates["cnn"]:.1f}% 和 {rates["vit"]:.1f}% 的图像。'
                       "与固定名额的实验相比，这里同时改变了处理量和未转诊图像的判定方式，漏判数的变化不能只归因于排序。")
    perm=patch_permutation_check(data,y)
    train_n=int(counts[0].sum())
    data_steps=[(int(train_n*frac)//128)*40 for frac in (.10,.25,.50,1.)]
    cc=lambda r,k:"常数图" if r[k] is None else f'{r[k]:.3f}'
    paired_gap=values("cnn","macro_f1")-values("vit","macro_f1")
    gap=values("cnn","macro_f1")-values("mlp","macro_f1")
    crowded="，".join(switches) if switches else "三个模型在四个数据量上没有换序"
    visuals=("我对照原图可辨认的色斑，逐张看了 6 对叠加图。12 张中有 8 张的主亮区清楚覆盖色斑，CNN 占 3 张（797、1557、1780），ViT 占 5 张（同三例加 900、1711）。图 132 的两张难判，亮点只贴着弯曲暗痕。其余两张是 CNN 的图 900 和 1711，主亮区分别偏向左下角和右侧浅色皮肤。"
             if same_pair else f'这 {len(paired)} 对图中，有 {sum(a["peak"]==b["peak"] for a,b in zip(paired,[r for r in at if r["model"]=="vit"]))} 对的最亮格在同一位置。')
    analyses=["# 讨论与实验记录",
        "三种子结果用均值 ± 总体标准差表示。加宽、数据量、掩码和位置编码对照都只用种子 0，完整结果见[实验报告](report.md)。",
        "## 结构值多少？",
        f'按相同种子相减，CNN 比 MLP 的 macro-F1 高 {pm(gap)}。两者各自的种子标准差只有 {np.std(values("cnn","macro_f1")):.4f} 和 {np.std(values("mlp","macro_f1")):.4f}。把 MLP 参数量从 {meta["mlp_s0"]["params"]:,} 增至 {meta["mlp_wide"]["params"]:,}，种子 0 的 macro-F1 从 {f("mlp_s0"):.4f} 变为 {f("mlp_wide"):.4f}，与同种子 CNN 仍相差 {f("cnn_s0")-f("mlp_wide"):.4f}。仅靠加宽没能追平差距。',
        "CNN 减去 ViT 的 macro-F1 差值按种子 0、1、2 依次为 "+"、".join(f"{v:+.4f}" for v in paired_gap)
        +f'，配对均值与标准差为 {pm(paired_gap)}。'+("差值会变号，我对卷积优于全连接更有把握，对 CNN 和 ViT 的先后排序更谨慎。" if min(paired_gap)<0<max(paired_gap) else "这个比较只涵盖三个种子。"),
        f'{crowded}。这些区间来自单种子的四个采样点，交叉位置仍有不确定性。MLP 增幅最大的区间是 {("10%–25%","25%–50%","50%–100%")[np.argmax(np.diff(curves["mlp"]))]}。数据从一半增至全量时，'
        +"、".join(f'{MODEL_LABELS[n]} {curves[n][3]-curves[n][2]:+.4f}' for n in NAMES)+"，三条曲线的末段增幅并不相同。",
        f'固定 40 轮时，四个数据量分别对应 {data_steps[0]}、{data_steps[1]}、{data_steps[2]}、{data_steps[3]} 次参数更新。小样本模型也少走了很多步。我会把四组都训到 {data_steps[3]} 步并对齐学习率日程，看差距能缩小多少。若按算力比较，我会在同一设备上给各模型相同的训练时间，按相同时间间隔验证。',
        f'在 10% 数据上，ViT 的 macro-F1 为 {curves["vit"][0]:.4f}，全量时为 {curves["vit"][3]:.4f}。我推测预训练学到的局部纹理和 patch 间关系可能有助于小样本训练，收益取决于预训练图像和皮肤镜图像的差异。本次只测了随机初始化。',
        "## 热图能说明什么？",visuals,
        *(["图 900 中两个模型都判对了，热点一个在角落、一个在中央。图 1780 中两个热点都靠近褐斑，两个模型也都把 bkl 错判成 nv。热区覆盖色斑与类别判对是两件事。六张原图按两模型的预测结果和置信度挑选，不能用这 8 张重合图估计总体定位准确率。"] if same_pair else []),
        "Grad-CAM 针对预测类别的得分，rollout 只追踪 CLS 和图像块之间的注意力传递，没有用到分类头权重。rollout 的亮点不能告诉我该区域让某个类别的得分升了还是降了。下表将两张原始 7×7 网格展平后计算 Pearson 相关，比较响应在空间上的分布。",
        table(["测试图","CNN 与 ViT","ViT 有、无位置编码"],[[r["index"],cc(r,"cnn_vit_corr"),cc(r,"position_corr")] for r in paired]),
        "ViT 的一个 patch 占 4×4 像素。CNN 相邻响应中心也相隔 4 像素，但感受野更大。双线性插值让边缘看起来平滑，定位仍受 7×7 网格限制。若能取得独立病灶掩码，我会预先规定选响应最高的 5 格，比较它们与标注的重叠率和等面积随机选格的重叠率。",
        f'只保留中心时，CNN 的 macro-F1 为 {f("cnn_center"):.4f}，完整输入为 {f("cnn_s0"):.4f}。只保留边框时，准确率仍有 {m["cnn_border"]["acc"]:.4f}，macro-F1 为 {f("cnn_border"):.4f}，都高于多数类基线（{null["acc"]:.4f}、{null["macro_f1"]:.4f}）。中心区域本身有较强判别力，边框也携带信息。边框里可能还有病灶的一部分，三个模型又是分别训练的，无法由此认定完整模型依赖背景伪影。',
        f'把位置编码置零并冻结后，ViT 的 macro-F1 从 {f("vit_s0"):.4f} 变为 {f("vit_nopos"):.4f}。没有绝对位置时，注意力仍能随 patch 内容改变。我用同一个随机排列重排全部测试图像的 49 个 patch，保持每块内部像素不变，比较三个检查点。',
        table(["种子 0 检查点","原图 macro-F1","重排后 macro-F1","预测翻转率","最大概率差"],
              [[f"`{n}`",f'{perm[n]["orig_f1"]:.4f}',f'{perm[n]["perm_f1"]:.4f}',
                f'{perm[n]["flip_rate"]*100:.2f}%',f'{perm[n]["max_diff"]:.2e}'] for n in ("vit_nopos","vit_s0","cnn_s0")]),
        f'这组重排下，无位置编码的 ViT 预测基本不变，符合 CLS 对 patch 排列不敏感的预期。CNN 的 macro-F1 下降 {perm["cnn_s0"]["orig_f1"]-perm["cnn_s0"]["perm_f1"]:.4f}，带位置编码的 ViT 下降 {perm["vit_s0"]["orig_f1"]-perm["vit_s0"]["perm_f1"]:.4f}。重排同时打乱了局部连续性和整体布局，单次结果无法分开这两种影响。',
        "## 能进社区医院做初筛吗？",
        f'我不会据此把模型用于独立初筛。种子 0 的 CNN 在 {counts[2,4]} 张黑色素瘤（mel）中判对 {mel[4]} 张，漏掉 {counts[2,4]-mel[4]} 张。最常见的去向是 {CLASSES[errlabels[0]]}（{mel[errlabels[0]]} 张）和 {CLASSES[errlabels[1]]}（{mel[errlabels[1]]} 张）。只保留置信度最高的 80% 时，CNN 的整体错误率是 {summary("cnn","risk_at_80")}。这个数字没有告诉我还漏掉多少张 mel。',
        "### 校准对检出有什么影响？",
        f'CNN 的 ECE 从 {summary("cnn","ece")} 降到 {summary("cnn","ece_scaled")}。温度缩放保留每张图内七个类别的得分顺序，所以七分类的误判数不变。二分类以 mel 概率达到 0.5 判阳性，部分图像会跨过这条线。缩放后，三个模型在这个阈值下的平均敏感度都上升了，特异度都下降了。',
        table(["模型","概率","敏感度","特异度","mel AUC"],temp_rows),
        "### 只有 20% 的图像能交给人复核，怎么选？",
        f'我固定每批 {len(y)} 张中送审 {budget} 张。一种办法优先送审七分类置信度最低的图像，另一种优先送审 mel 概率最高的图像。两者都用校准前的概率，余下 {kept} 张沿用原来的七分类预测。这里的漏判指未送审且被判为其他类别的 mel。送审后的诊断结果未知。',
        f'每个种子下，自动判对、自动漏判和送审的 mel 共 {counts[2,mel_index]} 张，送审的 mel 和非 mel 共 {budget} 张。自动错误率是未送审图像中七分类判错的比例。表内计数按三个种子汇总后四舍五入。',
        table(["模型","优先送审","自动判对 mel","自动漏判 mel","送审 mel","送审非 mel","自动错误率（%）"],review_rows),
        "我在每个种子内用高 mel 概率规则减去低置信度规则。漏判差为负，表示未送审图像中的漏判更少。",
        table(["模型","漏判差（种子 0、1、2，张）","漏判差（张）","七分类错误率差（百分点）"],differences),
        review_finding,example,
        "### 若先规定验证集敏感度至少为 90%，需要转诊多少？",
        f'这次我直接按 mel 概率决定是否转诊。每个种子只用验证集定阈值，将 {counts[1,mel_index]} 张 mel 的概率从高到低排列，取第 {required} 个值。这是达到目标的最高阈值。应用到测试集时，达到阈值就转诊，低于阈值就判为阴性。实际转诊量由预测决定。',
        table(["模型","验证阈值","转诊（张）","占比（%）","漏判 mel","转诊非 mel","敏感度（%）","特异度（%）"],threshold_rows),
        threshold_finding,
        f'我最看重的是人力上限内还会漏掉多少张 mel。即使优先复核 mel 概率最高的 {budget} 张，CNN 在未送审图像中平均仍漏掉 {cnn_high[:,1].mean():.1f} 张 mel。要评估实际初筛效果，还需要在独立院区按患者分组，记录复核后的最终诊断。',
        "## 只再跑一次，会改哪里？",
        f'我最担心按错误的逐类指标调整训练。种子 0 的 CNN 在 {cm[3].sum()} 张真实的 df 中判对了 {cm[3,3]} 张，共有 {cm[:,3].sum()} 张图被预测为 df。召回率是 {cm[3,3]}/{cm[3].sum()}，即 {m["cnn_s0"]["per_class_recall"][3]:.4f}。对同一批预测，按发布脚本中 `per_class_recall` 实际使用的逐类 F1 计算，得到的是 {2*cm[3,3]/(cm[3].sum()+cm[:,3].sum()):.4f}。直接读这个字段会高估这次的 df 召回率。',
        f'CNN 对 df 的平均召回率为 {pm(values("cnn","per_class_recall")[:,3])}。我会固定 CNN、种子 0 和训练顺序，把各类的交叉熵权重改为训练频数的平方根倒数。我预计小类召回会上升，代价可能是多数类精度下降或校准变差。若验证集小类召回没有提高，我会核对样本顺序，并用同一批 logits 手算加权损失。两项都吻合，就保留这次不支持假设的结果。',
        "## 三条实验记录",
        table(["假设","检验方法","种子 0 的 macro-F1 变化"],[
            ["MLP 的差距部分来自容量不足","只把隐藏宽度从 256 加到 512",f'{f("mlp_wide")-f("mlp_s0"):+.4f}'],
            ["显式位置编码有助于分类","置零并冻结位置编码，配对比较 rollout 和重排预测",f'{f("vit_nopos")-f("vit_s0"):+.4f}'],
            ["边框也携带判别信息","只保留四周 4 像素重训 CNN，与完整输入比较",f'{f("cnn_border")-f("cnn_s0"):+.4f}']])]
    return analyses
