"""Build the figures and Markdown directly from completed runs and prediction files."""
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.special import softmax
from sklearn.metrics import f1_score, roc_auc_score

from ablations import experiments
from data import ROOT, CLASSES, split_arrays, tensors
from explain import MODEL_LABELS, figures as explain_figures
from infer import ece, logits, measure, restore, risk

NAMES = ("mlp","cnn","vit")


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def table(headers, rows):
    fmt=lambda row: "| " + " | ".join(map(str,row)) + " |"
    return "\n".join([fmt(headers),fmt(["---"]*len(headers)),*(fmt(r) for r in rows)])


def save(fig, dest):
    fig.savefig(dest,dpi=140,bbox_inches="tight")
    plt.close(fig)


def peak_memory(records):
    parts=[]
    for label,peaks in [("GPU 显存",[r["gpu_peak_bytes"] for r in records if r["gpu_peak_bytes"] is not None]),
                        ("CPU 采样 RSS",[r["sampled_peak_rss_bytes"] for r in records if r["gpu_peak_bytes"] is None])]:
        if peaks:
            parts.append(f"{label} {max(peaks)/2**20:.1f}")
    return "；".join(parts)


def generate(data):
    torch.set_num_threads(4)
    dest=ROOT/"figures"
    dest.mkdir(exist_ok=True)
    names=[n for n,*_ in experiments()]
    m={n:read(ROOT/"preds"/n/"metrics.json") for n in names}
    meta={n:read(ROOT/"runs"/n/"training.json") for n in names}
    probs={}
    logs={}
    for n in names:
        with (ROOT/"preds"/(n+".csv")).open() as f:
            probs[n]=np.asarray([[float(row["prob_"+c]) for c in CLASSES] for row in csv.DictReader(f)])
        logs[n]=np.genfromtxt(ROOT/"runs"/n/"log.csv",delimiter=",",names=True,ndmin=1)
    baseline=read(data.parent/"baseline_scores.json")
    samples,train_y=split_arrays(data,"train")
    _,val_y=split_arrays(data,"val")
    _,y=split_arrays(data,"test")
    counts=np.stack([np.bincount(labels,minlength=7) for labels in [train_y,val_y,y]])
    majority=np.zeros((len(y),7));majority[:,5]=1
    null=measure(majority,y)
    for n in names:
        if abs(measure(probs[n],y)["macro_f1"]-m[n]["macro_f1"])>1e-12:
            raise ValueError(f"CSV/metrics mismatch: {n}")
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
    def pm(arr,digits=4):
        return f"{np.mean(arr):.{digits}f} ± {np.std(arr):.{digits}f}"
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
    def link(file):
        return f"![{file}](figures/{file})"
    def write(file,items):
        (ROOT/file).write_bytes(("\n\n".join(items)+"\n").encode("utf-8"))
    out=["# 从卷积到注意力：皮肤镜图像七分类",
         "## 数据、模型与训练",
         "我使用 DermaMNIST 官方划分，在训练集上做随机缩放裁剪、水平和垂直翻转及 ColorJitter；验证和测试只按训练集给定的 RGB 均值与标准差归一化。三种模型均从随机权重开始，使用 AdamW（学习率 0.001，权重衰减 0.05），批大小 128，训练 40 轮；前三轮按步预热，此后余弦衰减，标签平滑为 0.1。我固定 Python、NumPy、PyTorch 种子和四个数据加载进程，开启确定性 cuDNN，在 GPU 上使用自动混合精度。每轮结束后只在验证集计算 macro-F1，取首次达到最高值的检查点。",
         "MLP 将输入展平，接两层 256 单元的全连接、BN 和 ReLU。CNN 用 48、96、192 个通道的三段卷积，每段两个 3×3 卷积，前两段下采样，最后对 7×7 特征图做全局平均池化。ViT 用 4×4 patch、128 维嵌入、4 层 4 头注意力、两倍宽的前馈层，以 CLS 做分类。三组使用同一学习率。吞吐以独立推理进程中的 CPU 双精度前向计时。",
         "将发布包中的 `assignment5-data` 放在仓库根目录或仓库旁。以下命令均在 `assignment5` 目录运行：",
         "- **主实验和消融**：按 `requirements.txt` 配置环境，运行 `python main.py --stage all`，生成预测、图表和报告。已有完整检查点时，`python main.py --stage infer` 重建预测，`python main.py --stage report` 重建图表和正文。\n- **讲义 §2.5 的 CPU 复现**：在独立的 Linux x86_64 / Python 3.12 环境运行 `python -m pip install -r requirements-reference.txt`，再运行 `python check_reference.py`，重跑三个模型的三个种子，生成 `reference_cpu.json`。`--stage all` 读取这份结果，不会重跑 CPU 对照。",
         table(["模型","参数量","每轮秒数（三种子均值）","总秒数（三种子均值）","训练内存峰值（三种子最大，MiB）"],[
             [MODEL_LABELS[model],meta[model+"_s0"]["params"],f"{np.mean([logs[f'{model}_s{s}']['seconds'].mean() for s in range(3)]):.2f}",
              f"{np.mean([meta[f'{model}_s{s}']['seconds'] for s in range(3)]):.1f}",
              peak_memory([meta[f'{model}_s{s}'] for s in range(3)])] for model in NAMES]),
         "训练设备："+str(meta["cnn_s0"]["device"])+"。", "## 数据分布",
         table(["划分",*CLASSES],[[s,*row] for s,row in zip(["训练","验证","测试"],counts)]),
         link("classes.png"),"每行是一个类别的前三张训练图。28×28 的图像保留了轮廓与大块色差，细小的网状纹理很难分辨。归因图只有 7×7 个位置，放大显示不会增加定位精度。",
         "## 与发布包逐种子核对",
         "下表每个单元格依次给出 accuracy / macro-F1；差值取我的结果减发布包参考值。两项绝对差都不超过 0.015 才算通过。"]
    ref_file=ROOT/"reference_cpu.json"
    if ref_file.exists():
        cpu=read(ref_file)
        e=cpu["environment"]; pkg=e["packages"]
        out.extend(["### 发布包版本下的 CPU 复现",
                    f'我用自己的训练和推理代码在 CPU 上跑齐九组，用于讲义 §2.5 的核对。Python {e["python"]}，PyTorch {pkg["torch"]}，torchvision {pkg["torchvision"]}，NumPy {pkg["numpy"]}，scikit-learn {pkg["scikit-learn"]}，Pillow {pkg["pillow"]}。每次训练用 {e["cpu_threads"]} 个计算线程和 {e["workers"]} 个数据加载进程，按验证集选检查点。[逐种子结果](reference_cpu.json)单独保存。'])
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
    gpu_main=all(meta[f"{n}_s{s}"]["gpu_peak_bytes"] is not None for n in NAMES for s in range(3))
    out.extend(["### "+("GPU 主实验" if gpu_main else "主实验"), "后续模型比较、消融和热图均沿用主实验检查点。"])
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
    out.append(f"主实验有 {9-len(failures)}/9 组同时满足两项容差。"+("超差组："+"、".join(failures)+"。表中保留按验证集选取的检查点在测试集上的原始结果。" if failures else ""))
    if gpu_main and failures and ref_file.exists():
        out.append(f'主实验使用 PyTorch {meta["cnn_s0"]["torch"]} 和 GPU 自动混合精度，CPU 对照使用发布包指定的软件版本。')
    main_label="GPU 主实验" if gpu_main else "主实验"
    reproduction=(f"用自己的训练代码对照讲义 §2.5，CPU 上有 {9-len(outside)}/9 组同时满足 accuracy 和 macro-F1 的容差；" if ref_file.exists() else "")
    reproduction+=f"{main_label}有 {9-len(failures)}/9 组通过。"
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
                        "开启 AMP 时，两组参考脚本的测试混淆矩阵都与我的实现完全相同。关闭 AMP 后，MLP 回到容差内，ViT 与发布值的差距反而变大。精度设置确实会改变这两个种子的训练结果，但无法单独解释两项偏差。发布包没有提供生成参考值时的逐轮日志或检查点。下文仍用按讲义开启 AMP 的主实验。[参考脚本对照结果与复现方法](reference_gpu/README.md)。"])
    coverage="、".join(f'{MODEL_LABELS[n]} {mean(n,"coverage_risk_lt_10"):.1%}' for n in ("vit","cnn","mlp"))
    out[1:1]=[reproduction,
              f'按三个种子的均值，CNN 的七分类 macro-F1 为 {mean("cnn","macro_f1"):.4f}，ViT 为 {mean("vit","macro_f1"):.4f}。如果只保留最有把握的预测，要求测试错误率低于 10%，各模型能保留的最大比例平均为：{coverage}。']
    keys=["acc","bacc","macro_f1","auc_ovr","auc_mel","ece"]
    out.extend(["## 七分类与黑色素瘤检出",
                "下表为三个种子的均值 ± 总体标准差（ddof=0）；多数类对照始终以概率 1 预测 nv。",
                table(["模型",*keys],[[MODEL_LABELS[model],*[summary(model,k) for k in keys]] for model in NAMES]+[["多数类",*[f"{null[k]:.4f}" for k in keys]]]),
                table(["逐类召回",*CLASSES],[[MODEL_LABELS[model],*[pm(values(model,"per_class_recall")[:,j]) for j in range(7)]] for model in NAMES]),
                "逐类召回按该类判对数除以该类真实样本数计算。发布包 baselines.py 的同名输出调用的是逐类 F1；我用混淆矩阵的行和核对了分母。",
                table(["模型","mel 二分类敏感度（0.5）","特异度（0.5）","七分类 mel 召回"],[
                    [MODEL_LABELS[model],summary(model,"mel_sensitivity"),summary(model,"mel_specificity"),pm(values(model,"per_class_recall")[:,4])] for model in NAMES]),
                f'七分类取概率最大的类别，二分类以 mel 概率达到 0.5 判阳性。按三种子均值，CNN 和 ViT 的七分类 macro-F1 分别为 {mean("cnn","macro_f1"):.4f} 和 {mean("vit","macro_f1"):.4f}；按同一顺序，mel AUC 为 {mean("cnn","auc_mel"):.4f} 和 {mean("vit","auc_mel"):.4f}，阈值 0.5 时的敏感度为 {mean("cnn","mel_sensitivity"):.4f} 和 {mean("vit","mel_sensitivity"):.4f}，七分类 mel 召回为 {mean("cnn","per_class_recall")[4]:.4f} 和 {mean("vit","per_class_recall")[4]:.4f}。七类平均得分更高，不保证黑色素瘤检出更好。',
                link("training.png"),link("confusion.png"),"混淆矩阵行是真值、列是预测；数字是样本数，颜色按行归一化。",
                "## 校准、弃权与推理复现",
                table(["模型","温度 T","ECE（校准后）","平均置信度 − 准确率","风险低于 10% 的最大覆盖率","80% 覆盖时错误率","图像/秒"],[
                    [MODEL_LABELS[model],*[summary(model,k) for k in ["temperature","ece_scaled","confidence_bias","coverage_risk_lt_10","risk_at_80"]],pm(values(model,"images_per_second"),0)] for model in NAMES]),
                f'{calibration}：三种子平均置信度与准确率之差在 {min(bias):+.4f} 至 {max(bias):+.4f} 之间，各分箱的偏差方向可以不同。温度只用验证集负对数似然拟合，小于 1 时会提高最大类别概率；ECE 在测试集的 15 个等宽箱上计算。标签平滑可能压低置信度，本实验没有关闭平滑的对照。',
                f'按原始置信度从高到低保留样本，测试错误率低于 10% 时，三种子平均最大覆盖率从高到低为 {ranking("coverage_risk_lt_10")}。这个次序与 accuracy {"一致" if ranking("coverage_risk_lt_10")==ranking("acc") else "不同"}，与 macro-F1 {"一致" if ranking("coverage_risk_lt_10")==ranking("macro_f1") else "不同"}，与宏平均 OvR AUC {"一致" if ranking("coverage_risk_lt_10")==ranking("auc_ovr") else "不同"}。覆盖率取决于高置信样本中有多少预测出错，macro-F1 则给七个类别相同权重。图中为种子 0；表中风险点是对测试集的描述，部署阈值还需独立验证。',link("calibration.png"),
                table(["模型（种子 0）","重复推理 CSV MD5","批大小 128/67 的最大概率差"],[
                    [MODEL_LABELS[model],m[model+"_s0"]["repeat_md5"],f"{m[model+'_s0']['batch_max_abs_diff']:.2e}"] for model in NAMES]),
                "## 配对归因",
                "选图规则固定：从两模型都判对的样本中，按二者较小置信度取最高两张，再按较大置信度取最低两张；从都判错的样本中取较小置信度最高两张。每张图从左到右为原图、归因图、透明度 0.4 的叠加图。CNN 对预测类别的 logit 求 Grad-CAM；ViT 对每层平均注意力加入等权单位阵，再从后层向前层相乘。两者均双线性放大后逐图 min–max，只比较相对位置，不跨图比较绝对强度。"])
    # Observations from the rendered overlays; do not transfer them to a different run.
    observed = {
        "cnn": ("80085562c74252dfa2ca3e0ee1367465", {
            797: "亮区覆盖中央红斑，也延伸到周围较浅的皮肤，范围比红斑宽。",
            1557: "纵向亮带穿过中央褐斑，向上延伸到颜色较浅处。",
            900: "原图的淡色斑在中央，最亮处在左下角；虽然判对，这张图不支持模型主要依靠斑块作判断。",
            132: "横向亮带沿着弯曲暗痕的下缘向右延伸，只有一部分与暗痕重合。",
            1780: "大片亮区覆盖了褐色斑块的左部和下缘；模型看到了斑块所在区域，仍把 bkl 判成 nv。",
            1711: "深色斑块中央的响应弱，亮带偏向右侧较浅的皮肤，左上角也有响应。"}),
        "vit": ("e54ffff9087d960fd1bf90faa5b5ca8c", {
            797: "亮区集中在红斑内部，比同图 CNN 的亮区更局限。",
            1557: "最亮的一小块落在中央褐斑内部，没有覆盖整块褐斑。",
            900: "亮点落在淡色斑中央，与 CNN 的左下角亮点分开；两个模型都判对，但置信度都低。",
            132: "中央亮点靠近弯曲暗痕内侧，没有描出整条弧线。",
            1780: "横向亮区落在褐斑中下部，左上角也有响应。两种方法都在斑块附近给出高响应，也都判错了类别。",
            1711: "亮区与深色斑块的中右部重合。相比 CNN，它更靠近斑块，预测仍是同一个错误类别。"}),
    }
    same_pair=all(m[name+"_s0"]["repeat_md5"]==entry[0] for name,entry in observed.items())
    same_nopos=same_pair and hashlib.md5((ROOT/"preds"/"vit_nopos.csv").read_bytes()).hexdigest()=="5d16ced33d7880ecfcb8135d3df6ba5d"
    for r in at:
        if r["model"]=="no-position":continue
        i,j=r["peak"]
        loc=("外圈" if i in (1,7) or j in (1,7) else "内区")
        note=observed[r["model"]][1].get(r["index"],"") if same_pair else ""
        out.extend([link(r["file"]),f'测试 #{r["index"]}，{MODEL_LABELS[r["model"]]}，{r["kind"]}：真值 {r["truth"]}，预测 {r["pred"]}（{r["confidence"]:.3f}）。7×7 网格的最高响应在第 {i} 行、第 {j} 列，属于{loc}。'+note])
    out.extend([f'Grad-CAM 自检：六例的 ReLU 前加权和及 ReLU 后热图与 GAP 线性头解析结果最大差 {checks["max_cam_error"]:.2e}。归一化全零输入被判为 {checks["blank_class"]}。在逐图缩放前，热图最小值和最大值分别为 {nums(checks["blank_range"])}，标准差为 {checks["blank_std"]:.3g}。我在模型副本上保留同一输入、目标类别、权重和 BN 统计量，只把各卷积层的零填充改为复制边缘值。热图极差由 {np.ptp(checks["blank_range"]):.4f} 变为 {checks["blank_replicate_span"]:.2e}。这个对照检验的是空白输入的边缘响应；真实图像上的亮区仍须结合原图和遮挡实验解读。',
                "## 消融与讨论",link("data_curve.png"),table(["模型","10%","25%","50%","100%"],[[MODEL_LABELS[model],*[f"{v:.4f}" for v in curves[model]]] for model in NAMES]),
                table(["种子 0 对照","accuracy","macro-F1"],[[n,f"{m[n]['acc']:.4f}",f"{m[n]['macro_f1']:.4f}"] for n in ["mlp_s0","mlp_wide","vit_s0","vit_nopos","cnn_s0","cnn_border","cnn_center"]]),
                "冻结零位置编码后的 rollout（与有位置编码图使用同一组输入）：",*[link(r["file"]) for r in at if r["model"]=="no-position"],
                *(["去掉位置编码后，#797 和 #1557 的主亮区仍与中央色斑重合；#900 的亮点也留在淡斑中央，预测从正确的 nv 变成 bkl。#132 的最亮格移到右下角，#1780 的亮点从褐斑中下部移到上方；#1711 的亮区仍覆盖部分深色斑块。这六组配对中，亮区可以移动，也可以在预测改变时留在原处。"] if same_nopos else []),
                "数据量取固定排列的前 10%、25%、50%，全量点复用主实验种子 0。遮挡在增强、归一化之后作用于训练、验证和测试；置零等同于填入训练集通道均值。详细讨论见 [analysis.md](analysis.md)。",
                "## 数据质量和复现记录",
                f'训练集中 nv 有 {counts[0,5]} 张、df 只有 {counts[0,3]} 张，所以我同时报告按类别等权的 macro-F1、balanced accuracy 和逐类召回。发布包没有患者 ID，无法排除同一患者跨划分，测试指标可能偏乐观。标尺、墨迹和色偏可能携带采集信息，遮挡探针仍不能把这类伪影与病灶边缘区分开。',
                "我认为最容易出错的是逐类召回的分母：把逐类 F1 当成召回，表里仍会出现一列看似合理的数。我从预测 CSV 按真值重建混淆矩阵，用对角线除以各行总数，并核对七类召回的均值等于 balanced accuracy。若只补做一次训练，我会固定 CNN 和种子 0，把各类损失按训练频数的平方根倒数加权，比较验证集的少数类召回和校准。",
                "## 资料",
                "课程 Assignment 5 任务书、发布包的 README、baselines.py 和 baseline_scores.json；[HAM10000](https://doi.org/10.1038/sdata.2018.161)；[MedMNIST v2](https://doi.org/10.1038/s41597-022-01721-8)；[Grad-CAM](https://doi.org/10.1109/ICCV.2017.74)；[Attention rollout](https://aclanthology.org/2020.acl-main.385/)。",
                "## AI 使用声明",
                "我使用 OpenAI Codex 辅助编写训练、检查点推理、归因和制图代码，整理并修订报告，使用 Antigravity 做交叉检验。原报告脚本把 CPU 训练没有记录的显存写成 0.0 MiB。我对照训练日志中的两个内存字段，改为 GPU 报告显存峰值、CPU 报告采样到的进程 RSS 峰值。我还从混淆矩阵重算召回，比较重复推理的 CSV 和不同批大小的概率，并用 GAP 分类头的解析梯度核对 Grad-CAM。"])
    write("report.md",out)
    discussion(data,m,meta,curves,at,counts,null,write,values,summary,table,same_pair,probs,y)
    (dest/"attribution_checks.json").write_bytes((json.dumps(dict(checks=checks,examples=at),indent=2)+"\n").encode("utf-8"))


def patch_permutation_check(data, probs, y):
    x_test, _ = tensors(data, "test")
    perm = np.random.default_rng(0).permutation(49)
    n = x_test.shape[0]
    patches = x_test.unfold(2, 4, 4).unfold(3, 4, 4)
    patches = patches.reshape(n, 3, 49, 4, 4)[:, :, perm, :, :].reshape(n, 3, 7, 7, 4, 4)
    x_perm = patches.permute(0, 1, 2, 4, 3, 5).reshape(n, 3, 28, 28).contiguous()
    out = {}
    for name in ("vit_nopos", "vit_s0", "cnn_s0"):
        net, _ = restore(ROOT/"runs"/name/"best.pt")
        p0 = softmax(logits(net, x_test, 256), axis=1) if name == "vit_nopos" else probs[name]
        if name == "vit_nopos":
            assert np.max(np.abs(p0 - probs[name])) < 1e-11
        p1 = softmax(logits(net, x_perm, 256), axis=1)
        out[name] = dict(
            orig_f1=float(f1_score(y, p0.argmax(1), labels=range(7), average="macro", zero_division=0)),
            perm_f1=float(f1_score(y, p1.argmax(1), labels=range(7), average="macro", zero_division=0)),
            flip_rate=float((p0.argmax(1) != p1.argmax(1)).mean()),
            max_diff=float(np.max(np.abs(p0 - p1))),
        )
    return out


def mel_temp_and_triage(data, m, probs, y, mel_index):
    x_val, y_val = tensors(data, "val")
    yv = y_val.numpy()
    is_mel_v, is_mel_t = yv == mel_index, y == mel_index
    k_keep = int(np.ceil(.9 * np.count_nonzero(is_mel_v)))
    temp_stats, triage = {}, {}
    for model in NAMES:
        t_rows, g_rows = [], []
        for seed in range(3):
            name = f"{model}_s{seed}"
            p = probs[name]
            t = m[name]["temperature"]
            p_sc = softmax(np.log(np.clip(p, 1e-300, 1.0)) / t, axis=1)
            assert abs(ece(p_sc, y) - m[name]["ece_scaled"]) < 1e-9
            assert np.array_equal(p_sc.argmax(1), p.argmax(1))
            flagged = p_sc[:, mel_index] >= .5
            t_rows.append((float(flagged[is_mel_t].mean()),
                           float((~flagged[~is_mel_t]).mean()),
                           float(roc_auc_score(is_mel_t, p_sc[:, mel_index]))))
            net, _ = restore(ROOT/"runs"/name/"best.pt")
            pv = softmax(logits(net, x_val, 256), axis=1)[:, mel_index]
            mel_v = np.sort(pv[is_mel_v])
            thr = float(mel_v[len(mel_v) - k_keep])
            assert float((pv[is_mel_v] >= thr).mean()) >= .9
            refer = p[:, mel_index] >= thr
            missed = int(np.count_nonzero(is_mel_t & (~refer)))
            referred_mel = int(np.count_nonzero(is_mel_t & refer))
            referred_non = int(np.count_nonzero((~is_mel_t) & refer))
            assert missed + referred_mel == int(np.count_nonzero(is_mel_t))
            assert referred_mel + referred_non == int(np.count_nonzero(refer))
            g_rows.append((thr, float(refer.sum()), float(refer.mean()), float(missed), float(referred_non),
                           float(referred_mel / np.count_nonzero(is_mel_t)),
                           float((~refer[~is_mel_t]).mean())))
        tm, gm = np.mean(t_rows, axis=0), np.mean(g_rows, axis=0)
        thr_std = float(np.std([row[0] for row in g_rows]))
        temp_stats[model] = dict(sens=float(tm[0]), spec=float(tm[1]), auc_mel=float(tm[2]))
        triage[model] = dict(thr=float(gm[0]), thr_std=thr_std, refer=float(gm[1]), refer_rate=float(gm[2]),
                             missed=float(gm[3]), non_mel=float(gm[4]), sens=float(gm[5]), spec=float(gm[6]))
    return temp_stats, triage


def discussion(data,m,meta,curves,at,counts,null,write,values,summary,table,same_pair,probs,y):
    f=lambda n:m[n]["macro_f1"]
    mean=lambda model,key:float(values(model,key).mean())
    switches=[]
    for a,b in [("cnn","vit"),("mlp","cnn"),("mlp","vit")]:
        for i,(l,r) in enumerate(zip([10,25,50],[25,50,100])):
            if (curves[a][i]-curves[b][i])*(curves[a][i+1]-curves[b][i+1]) < 0:
                switches.append(f"{MODEL_LABELS[a]}/{MODEL_LABELS[b]} 在 {l}%–{r}% 间换序")
    paired=[r for r in at if r["model"]=="cnn"]
    mel_index=CLASSES.index("mel")
    mel=np.asarray(m["cnn_s0"]["confusion"])[mel_index]
    errlabels=sorted([i for i in range(len(CLASSES)) if i!=mel_index],key=lambda i:-mel[i])
    kept=int(np.ceil(.8*len(y)))
    is_mel=y==mel_index
    referral_rows,referral_missed=[],{}
    for model in NAMES:
        correct_kept,missed,referred,referred_non_mel=[],[],[],[]
        for seed in range(3):
            p=probs[f"{model}_s{seed}"]
            order=np.argsort(-p.max(1),kind="stable")
            accept,defer=order[:kept],order[kept:]
            pred_accept=p[accept].argmax(1)
            ck=np.count_nonzero(is_mel[accept] & (pred_accept==mel_index))
            ms=np.count_nonzero(is_mel[accept] & (pred_accept!=mel_index))
            rf=np.count_nonzero(is_mel[defer])
            rn=np.count_nonzero(~is_mel[defer])
            assert ck+ms+rf==int(counts[2,mel_index]) and rf+rn==len(y)-kept
            correct_kept.append(ck); missed.append(ms); referred.append(rf); referred_non_mel.append(rn)
        referral_missed[model]=float(np.mean(missed))
        referral_rows.append([MODEL_LABELS[model],f"{np.mean(correct_kept):.1f}",f"{np.mean(missed):.1f}",
                              f"{np.mean(referred):.1f}",f"{np.mean(referred_non_mel):.1f}"])
    perm=patch_permutation_check(data,probs,y)
    temp_stats,triage=mel_temp_and_triage(data,m,probs,y,mel_index)
    train_n=int(counts[0].sum())
    data_steps=[(int(train_n*frac)//128)*40 for frac in (.10,.25,.50,1.)]
    cc=lambda r,k:"常数图" if r[k] is None else f'{r[k]:.3f}'
    same_missed=f'{referral_missed["cnn"]:.1f}'==f'{referral_missed["vit"]:.1f}'
    conf_missed_txt=(f'平均均漏掉 {referral_missed["cnn"]:.1f} 张 mel' if same_missed
                     else f'平均分别漏掉 {referral_missed["cnn"]:.1f} 和 {referral_missed["vit"]:.1f} 张 mel')
    paired_gap=values("cnn","macro_f1")-values("vit","macro_f1")
    analyses=["# 讨论与实验记录","## 结构值多少？",
        f'三个种子的 CNN−MLP macro-F1 均值差为 {mean("cnn","macro_f1")-mean("mlp","macro_f1"):+.4f}，CNN 与 MLP 各自的种子标准差为 {np.std(values("cnn","macro_f1")):.4f}、{np.std(values("mlp","macro_f1")):.4f}。加宽后参数从 {meta["mlp_s0"]["params"]} 增至 {meta["mlp_wide"]["params"]}，种子 0 的 macro-F1 由 {f("mlp_s0"):.4f} 变为 {f("mlp_wide"):.4f}；同种子下 CNN 减去加宽 MLP 的差值为 {f("cnn_s0")-f("mlp_wide"):+.4f}。单种子宽度对照不提供总体显著性检验。',
        "按相同种子逐对相减，CNN 相对 ViT 的 macro-F1 差值依次为"+"、".join(f"{v:+.4f}" for v in paired_gap)+f'（种子 0、1、2），均值为 {paired_gap.mean():+.4f}。'+("两者的先后随种子改变，不能把均值的差距当作每次训练都有的优势。" if min(paired_gap)<0<max(paired_gap) else "这个对照只涵盖三个种子。"),
        ("；".join(switches) if switches else "三个模型在四个采样比例上的相对次序没有反转")+"。这是四个离散点之间的次序比较；单种子不能定位稳定的交叉点。三个模型从 10% 到全量的净增益依次为 "+ "、".join(f"{MODEL_LABELS[n]} {curves[n][-1]-curves[n][0]:+.4f}" for n in NAMES)+"。",
        f'种子 0 的 CNN 从 10% 到 25% 增加 {curves["cnn"][1]-curves["cnn"][0]:.4f}，从 50% 到全量只增加 {curves["cnn"][3]-curves["cnn"][2]:.4f}。ViT 在 10% 时从 {curves["vit"][0]:.4f} 起步，在 25%、50% 和全量分别达到 '+"、".join(f"{v:.4f}" for v in curves["vit"][1:])+f'。MLP 的最大增幅出现在 {("10%–25%","25%–50%","50%–100%")[np.argmax(np.diff(curves["mlp"]))]}，全量时为 {curves["mlp"][-1]:.4f}，与同种子 CNN 仍相差 {curves["cnn"][-1]-curves["mlp"][-1]:.4f}。固定 40 轮和批大小 128 时，10%、25%、50% 和全量的总更新步数依次为 {data_steps[0]}、{data_steps[1]}、{data_steps[2]} 和 {data_steps[3]} 步，小样本处的差距同时混合了数据量减少和优化步数不足。若要区分这两个因素，我会将四个子集都固定到 {data_steps[3]} 步并沿用相同的余弦学习率日程，再比较同种子结果。',
        "如果允许预训练，我预计小数据下的 ViT 会受益：它可以沿用预训练学到的局部纹理和 patch 间关系，减少用少量标注从头学习这些特征的负担。增益取决于预训练图像与皮肤镜图像的差异；本次只测了随机初始化。若按算力预算比较，我会固定同一设备上的训练时间，在相同时间间隔用验证集选检查点。",
        "## 热图能说明什么？",table(["样本","两模型 7×7 热图相关","有/无位置编码 rollout 相关"],[[r["index"],cc(r,"cnn_vit_corr"),cc(r,"position_corr")] for r in paired]),
        *(["以原图可辨认的色斑为参照，12 张叠加图中有 8 张的主亮区清楚覆盖色斑：CNN 有 3 张（#797、#1557、#1780），ViT 有 5 张（同三例，加 #900、#1711）。#132 的两张单列为难判：CNN 亮带与弯曲暗痕部分重合，ViT 亮点靠近暗痕内侧。另 2 张的主亮区偏离色斑：CNN 的 #900 偏向左下角，#1711 偏向右侧浅色皮肤。#900 两模型都判对，#1780 都把 bkl 判成 nv，可见热区与色斑重合和判对类别是两个问题。"] if same_pair else []),
        "原图只有 28×28 像素，两种归因方法各给出 7×7 个响应位置。ViT 每个 patch 为 4×4 像素；CNN 相邻响应中心也相隔 4 像素，但每个响应的感受野更大。放大后的平滑边界来自插值，无法据此逐像素勾出病灶。",
        f'种子 0 的 CNN 仅留中心重训后，macro-F1 为 {f("cnn_center"):.4f}、accuracy 为 {m["cnn_center"]["acc"]:.4f}（完整输入 {f("cnn_s0"):.4f}、{m["cnn_s0"]["acc"]:.4f}）；仅留边框的 macro-F1 仍有 {f("cnn_border"):.4f}、accuracy 为 {m["cnn_border"]["acc"]:.4f}（多数类 {null["macro_f1"]:.4f}、{null["acc"]:.4f}）。中心区域本身有较强判别力，边框也携带信息，因此不能把偏向外圈的亮点一概忽略。边框可能包含外周病灶、肤色或采集伪影，重训对照无法判断原模型在某张图上用了哪种线索。若能取得独立病灶掩码，我会事先规定高响应区域与医生勾画区域的重叠指标，再与等面积随机区域比较。',
        f'去掉位置编码，macro-F1 由 {f("vit_s0"):.4f} 变为 {f("vit_nopos"):.4f}。没有位置编码的 CLS 对 patch 排列不敏感，但仍可按 patch 内容产生不均匀权重；不能把“不知道绝对位置”解释为“注意力必然是白噪声”。我用同一组随机 4×4 patch 重排测试了三个种子 0 检查点：',
        table(["种子 0 检查点","原图 macro-F1","重排后 macro-F1","预测翻转率","最大概率差"],
              [[f"`{n}`",f'{perm[n]["orig_f1"]:.4f}',f'{perm[n]["perm_f1"]:.4f}',
                f'{perm[n]["flip_rate"]*100:.2f}%',f'{perm[n]["max_diff"]:.2e}'] for n in ("vit_nopos","vit_s0","cnn_s0")]),
        f'无位置编码的 ViT 在这组重排后输出基本不变（最大概率差 {perm["vit_nopos"]["max_diff"]:.2e}，预测翻转率 {perm["vit_nopos"]["flip_rate"]*100:.2f}%），符合无位置编码时的置换不变预期。在这组 4×4 patch 重排下，CNN 的 macro-F1 下降 {perm["cnn_s0"]["orig_f1"]-perm["cnn_s0"]["perm_f1"]:.4f}，带位置编码的 ViT 下降 {perm["vit_s0"]["orig_f1"]-perm["vit_s0"]["perm_f1"]:.4f}（重排后仍高于原图 MLP 的 {f("mlp_s0"):.4f}）。结果显示两者对这次空间扰动的敏感度不同；要判断是否稳定依赖局部连续性或全局布局，还需测试多组重排并在多种子上核对。',
        "## 能进社区医院做初筛吗？",
        f'以种子 0 的 CNN 为例，{counts[2,4]} 张 mel 中有 {mel[4]} 张在七分类中判对，误判最多的类别是 {CLASSES[errlabels[0]]}（{mel[errlabels[0]]} 张）和 {CLASSES[errlabels[1]]}（{mel[errlabels[1]]} 张）。固定二分类阈值 0.5 后，三种子敏感度为 {summary("cnn","mel_sensitivity")}。80% 覆盖时的整体错误率为 {summary("cnn","risk_at_80")}；ECE 从 {summary("cnn","ece")} 变为 {summary("cnn","ece_scaled")}。温度缩放（T < 1）不改变七分类 argmax；在本测试集上，固定 0.5 阈值下敏感度上升、特异度下降（CNN 敏感度 {mean("cnn","mel_sensitivity"):.4f} 变为 {temp_stats["cnn"]["sens"]:.4f}、特异度 {mean("cnn","mel_specificity"):.4f} 变为 {temp_stats["cnn"]["spec"]:.4f}；ViT 敏感度 {mean("vit","mel_sensitivity"):.4f} 变为 {temp_stats["vit"]["sens"]:.4f}、特异度 {mean("vit","mel_specificity"):.4f} 变为 {temp_stats["vit"]["spec"]:.4f}），而 mel AUC 变化很小（CNN {mean("cnn","auc_mel"):.4f} 变为 {temp_stats["cnn"]["auc_mel"]:.4f}，ViT {mean("vit","auc_mel"):.4f} 变为 {temp_stats["vit"]["auc_mel"]:.4f}），固定阈值 0.5 下仍漏检近六成 mel。当前没有患者分组或外院前瞻验证，我不会根据这组结果作初筛部署判断。',
        f'若把弃权样本转诊，我按未校准的七分类置信度从高到低保留 {kept}/{len(y)} 张（80% 覆盖），其余 {len(y)-kept} 张转诊。测试集共有 {counts[2,mel_index]} 张 mel；下表将它们拆为保留且判对、保留但漏判和转诊三部分，并列出转诊样本中的非 mel 张数，均取三个种子的平均。',
        table(["模型","保留且判对的 mel（张）","保留但漏判的 mel（张）","转诊的 mel（张）","转诊的非 mel（张）"],referral_rows),
        f'若改为直接按 mel 概率分流，我在每个种子的验证集（{counts[1,mel_index]} 张 mel）上各自选取达到 90% 敏感度的最高 `p_mel` 阈值，并分别应用到对应种子的测试集预测。下表报告各种子验证阈值的均值 ± 标准差（ddof=0），其余列为三种子平均：',
        table(["模型","各种子验证阈值均值 ± 标准差","转诊总数（占比）","保留但漏判的 mel（张）","转诊的非 mel（张）","测试集 mel 敏感度 / 特异度"],
              [[MODEL_LABELS[model],f'{triage[model]["thr"]:.4f} ± {triage[model]["thr_std"]:.4f}',
                f'{triage[model]["refer"]:.1f}（{triage[model]["refer_rate"]*100:.1f}%）',
                f'{triage[model]["missed"]:.1f}',f'{triage[model]["non_mel"]:.1f}',
                f'{triage[model]["sens"]*100:.1f}% / {triage[model]["spec"]*100:.1f}%'] for model in NAMES]),
        f'按七分类置信度转诊 20% 时，CNN 和 ViT 在保留样本里{conf_missed_txt}；改用验证集标定的 `p_mel` 阈值可把漏检压到 {triage["cnn"]["missed"]:.1f} 和 {triage["vit"]["missed"]:.1f} 张，但转诊比例升至 {triage["cnn"]["refer_rate"]*100:.1f}% 和 {triage["vit"]["refer_rate"]*100:.1f}%，其中多数为非 mel。无论采用哪种分流规则，最影响决定的都是保留样本中的 mel 漏检与可承受转诊量之间的权衡。我会先定可承受的转诊量，再在独立院区按患者统计保留漏检、转诊中的非 mel 和患者总数。',
        "## 只再跑一次，会改哪里？",
        "我最担心的是把少数类指标算错后，按错的指标改训练。发布脚本里标作逐类召回的数实际是逐类 F1，两者在少数类上尤其容易混淆。我按真实类别清点判对数与样本总数，再用 balanced accuracy 核对召回均值。这样可以把指标实现错误与模型确实漏判小类区分开。",
        f'我会把这次机会用于检验少数类召回：CNN 的 df 三种子平均召回为 {values("cnn","per_class_recall")[:,3].mean():.4f}，测试集中该类只有 {counts[2,3]} 例，一个样本就能使单种子召回改变 {1/counts[2,3]:.4f}。固定种子 0、网络与训练顺序，只改成交叉熵的训练集逆平方根频数权重。预期小类召回上升，但多数类精度或校准可能变差。若验证集小类召回没有上升，我会先检查样本顺序，再用同一批 logits 手算加权损失，与训练代码比较。两处都吻合时，我会记录这次训练不支持原假设，保留多种子复验的余地。',
        "## 三条实验记录",
        f'1. 容量：加宽 MLP 后 macro-F1 改变 {f("mlp_wide")-f("mlp_s0"):+.4f}。假设容量构成部分瓶颈，检验采用同一种子和协议，仅改变隐藏宽度。',
        f'2. 位置：冻结零位置嵌入后 macro-F1 改变 {f("vit_nopos")-f("vit_s0"):+.4f}。除分类指标外，成对查看同一测试样本的 rollout，并用一组 4×4 patch 重排核对置换敏感度，区分预测变化与热区重排。',
        f'3. 背景：仅留边框相对完整输入的 macro-F1 改变 {f("cnn_border")-f("cnn_s0"):+.4f}。在训练与测试上施加同样遮挡并重新训练，使对照回答“边框单独有多少判别信息”。']
    write("analysis.md",analyses)
