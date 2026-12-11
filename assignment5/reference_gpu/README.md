# 两个超差种子的 GPU 对照

我在 RTX 3090 上使用 Python 3.10.21、PyTorch 2.5.1+cu118、torchvision 0.20.1+cu118，与 GPU 主实验共用数据和软件环境。每份 JSON 都是参考脚本的原始输出；`original` 表示直接运行发布脚本，`noamp` 表示仅关闭训练时的自动混合精度及其梯度缩放。脚本的 `per_class_recall` 字段实际是逐类 F1；这里比较的是 `macro_f1`、`acc` 与 `confusion`。

复现时在 Linux 上进入发布包的 `assignment5-data` 目录，激活 GPU 主实验环境，运行：

```sh
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1
out=$(mktemp -d)
python - "$out" <<'PY'
from pathlib import Path
import sys
src = Path("baselines.py").read_bytes()
flag = b'amp = device.type == "cuda"'
assert src.count(flag) == 1
(Path(sys.argv[1]) / "noamp.py").write_bytes(src.replace(flag, b"amp = False"))
PY
for mode in original noamp; do
  script=baselines.py
  if [ "$mode" = noamp ]; then script="$out/noamp.py"; fi
  python "$script" --model mlp --seed 2 --out "$out/mlp_s2_$mode.json"
  python "$script" --model vit --seed 0 --out "$out/vit_s0_$mode.json"
done
echo "$out"
```

参考脚本 SHA-256：`cb22aa14495f8f75b6b6478eba4cbce996822828d5d9a06f35a4e6662c102d53`。
