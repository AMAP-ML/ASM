# ASM · Angle-Scheduled Muon

[ICLR 2027 · Hugging Face](https://huggingface.co/papers/2612.34357) · [论文 PDF](https://arxiv.org/pdf/2612.34357) · [30 秒英文视频](media/asm-overview.mp4) · [在 CPU 上跑两步](#在-cpu-上跑两步) · [实验复现](STUDY.md) · [English](README.md)

**ASM 沿用 Muon 的更新方向，让你直接设定每个矩阵的相对步长。** 相对步长就是更新范数除以权重范数，更新量取自权重衰减之前。

我们用 Muon 在 FineWeb 上训练了一个 127M GPT。第 500 步到第 12,800 步，学习率一直是 0.02。比较这两步，144 个矩阵的相对步长都变小了，降幅在 **47.0% 到 70.9%** 之间。降幅最大的是 block 20 的注意力 V 矩阵。它的更新范数增加了 7.8%，权重范数则变成了第 500 步时的 3.70 倍。

[**复算 144 个矩阵的降幅**](examples/muon-127m/README.zh-CN.md) · [查看 CSV](examples/muon-127m/muon_127m.csv) · [用 ASM 更新一个线性层](#在-pytorch-中使用-asm)

[![每条曲线以该矩阵第 500 步的相对步长为基准。block 24 的 MLP 输入矩阵下降 47.0%，block 20 的注意力 V 矩阵下降 70.9%。](media/muon-127m-zh.png)](examples/muon-127m/README.zh-CN.md)

用 Python 3.10 或更高版本就能[复算](examples/muon-127m/check.py)。把所有矩阵合起来算，全局相对步长下降了 **59.2%**。逐个矩阵算降幅，再取中位数，得到 **58.93%**。

```bash
git clone https://github.com/AMAP-ML/ASM.git
cd ASM
python3 examples/muon-127m/check.py
```

## 在 PyTorch 中使用 ASM

下面用 GPT 127M 的调度更新一次线性层。训练 Transformer 时，把隐藏层权重矩阵交给 ASM，词嵌入、输出头、偏置和归一化参数仍由 AdamW 更新。可参考[参数分组代码](train.py)和[五套训练配置](TRAINING.md)。

```python
import torch
from asm import ASM, RECIPES

layer = torch.nn.Linear(8, 4, bias=False)
optimizer = ASM([layer.weight], RECIPES["127m"])
loss = layer(torch.randn(2, 8)).square().mean()
loss.backward()
optimizer.step()
```

## 达到同一验证损失需要多少时间和 token？

[![在 170M 语言模型上，验证损失降至 3.0258 时，ASM 用了 539.9 分钟，Muon 用了 747.4 分钟。点击观看 30 秒视频。](media/time-to-loss-zh.gif)](media/asm-overview.mp4)

在 FineWeb 的 **170M 语言模型**实验中，ASM 用 70.78 亿个训练 token 达到了 Muon 验证曲线终点的损失值（约 3.0258）。Muon 用了 99.98 亿个。**ASM 少用了 29.2% 的训练 token，达标用时缩短了 27.8%**（539.9 分钟对 747.4 分钟）。

两种优化器用同一个随机种子各跑了一次。我们在训练结束后从 Muon 的曲线上选了三个目标。在第一个目标（3.1167）上，Muon 略快。跑满 100 亿个训练 token，ASM 用了 764.5 分钟，Muon 用了 747.8 分钟。

<details>
<summary>换一个损失目标，结果会怎样？</summary>

| 目标损失 | Muon（亿个 token / 分钟） | ASM（亿个 token / 分钟） | 节省 token | 节省时间 |
| ---: | ---: | ---: | ---: | ---: |
| 3.1167 | 50.14 / 374.7 | 51.12 / 389.4 | −2.0% | −3.9% |
| 3.0457 | 79.63 / 594.6 | 65.86 / 502.3 | +17.3% | +15.5% |
| 3.0258 | 99.98 / 747.4 | 70.78 / 539.9 | **+29.2%** | **+27.8%** |

动图根据[论文图 3c](https://arxiv.org/pdf/2612.34357#page=7) 绘制。耗时来自[表 4](https://arxiv.org/pdf/2612.34357#page=9)，包含评估时间。我们根据训练日志中的步数换算 token 数，每步处理 96 × 2,048 = 196,608 个训练 token。

我们用未舍入的目标值查找首次达到或低于该值的验证记录，不做插值。表中目标保留四位小数。最后一档，ASM 在第 36,000 步首次达标，Muon 在第 50,850 步首次达标。评估细节见[附录 A.7](https://arxiv.org/pdf/2612.34357#page=17)。

</details>

- **FineWeb 上的 GPT 300M** 在相同 token 预算下，验证 NLL 从 3.0086 降至 **2.8725**，单步耗时中位数增加 0.88%，峰值显存均为 22.94 GiB。
- **ImageNet-100 上的 LeJEPA 风格自监督预训练** 采用[三个随机种子做独立对照](STUDY.md)。与调参后的 PyTorch 官方 Muon（`original`）相比，CUDA Graph ASM 的线性 Top-1 平均高 **0.17 个百分点**，单步耗时增加 **0.94%**。

## 在 CPU 上跑两步

**复算 ImageNet-100 对照结果。** 已有仓库时，在根目录执行最后一行即可。脚本读取仓库中的 CSV，分别与官方 Muon 的两种缩放方式做配对比较。无需安装 PyTorch 或下载数据集。

```bash
git clone https://github.com/AMAP-ML/ASM.git
cd ASM
python3 study/report.py
```

**再用合成数据训练两步。** 在同一目录下用 Python 3.12 运行以下命令。每次运行请指定新的输出目录。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python train.py 127m --smoke --output runs/demo
```

训练后可在 `runs/demo/model.pt` 找到权重。完整训练可选[五套配置](TRAINING.md)。[CUDA Graph 实现](serial_replay.py) 使用[独立的 PyTorch 2.10 环境](STUDY.md)。

## ASM 如何控制相对步长？

当权重范数为 10 时，更新量 0.10 占权重的 1%。权重范数翻倍到 20 后，同样的更新只占 0.5%。如果目标仍是 1%，ASM 会把更新量调到 0.20。

[![GPT 127M 的目标相对步长在第 2,000 步达到 1.6%，在第 8,000 步降至 0.4%。点击观看中文原理动画。](media/schedule.gif)](media/asm-zh.mp4)

[优化器](asm.py)按 `‖ΔW‖F / ‖W‖F = θ(t)` 确定更新量，之后再做权重衰减或恢复原范数。这里用的是 Frobenius 范数。权重或方向为零时，ASM 的更新项为零。

<details>
<summary>用 PyTorch 验证 1% 的例子</summary>

在上面的环境中运行以下代码。三列分别是权重范数、更新范数和相对步长。

```python
import torch
from asm import angular_delta, orthogonalize

w = torch.diag(torch.tensor([6.0, 8.0]))
y = orthogonalize(torch.eye(2))
for weight in (w, 2 * w):
    delta = angular_delta(weight, y, theta=0.01)
    print(f"{weight.norm():.0f}  {delta.norm():.2f}  {delta.norm() / weight.norm():.1%}")
```

```text
10  0.10  1.0%
20  0.20  1.0%
```

</details>

## 论文结果

| 数据集 | 模型 | 指标 | Muon | ASM | 变化 |
| --- | --- | --- | ---: | ---: | ---: |
| FineWeb | GPT 127M | NLL ↓ | 3.2017 | **3.1728** | −0.0289 |
| FineWeb | GPT 300M | NLL ↓ | 3.0086 | **2.8725** | −0.1361 |
| FineWeb | Llama-style 170M | NLL ↓ | 3.0622 | **2.9988** | −0.0634 |
| CIFAR-100 | ResNet-50 | Top-1 ↑ | 77.72% | **81.26%** | +3.54 个百分点 |
| CIFAR-100 | ViT-S | Top-1 ↑ | 71.30% | **73.03%** | +1.73 个百分点 |

[论文表 1、表 2 和表 5](https://arxiv.org/pdf/2612.34357#page=6) 使用论文配套的 Muon 基线（`train.py --method muon`）。GPT 和 CIFAR-100 的结果取三个随机种子的均值。170M 的最终 NLL 和上方计时曲线使用了不同的留出集。170M 使用不同的分词器和训练调度，请逐行比较。当前发布的代码尚未完成论文实验的全量复现。

## LeJEPA 风格预训练与 PyTorch 官方 Muon 对照

我们在 ImageNet-100 上用双视图目标训练 ViT-S/16 共 200 轮，冻结主干后评估线性分类和 kNN。官方 Muon 的两种缩放方式和逐矩阵 ASM 各试了 6 档参数，在训练集内留出的样本上选参。CUDA Graph ASM 直接沿用选出的 1.5 倍峰值和前期减半调度。每次训练用一张 H20。

| 优化器 | 线性 Top-1 | kNN-20 | 训练整步耗时 | 峰值已分配显存 |
| --- | ---: | ---: | ---: | ---: |
| **CUDA Graph ASM** | **68.51 ± 0.29%** | **61.24%** | **147.57 ms** | 20.842 GiB |
| `torch.optim.Muon` · `original` | 68.33 ± 0.22% | 60.91% | 146.20 ms | 20.733 GiB |
| `torch.optim.Muon` · `match_rms_adamw` | 67.89 ± 0.31% | 60.81% | 145.96 ms | 20.733 GiB |
| 逐矩阵 ASM | 68.51 ± 0.29% | 61.24% | 160.08 ms | 20.739 GiB |

对比 `original`，种子 53、54、55 的线性准确率分别相差 **+0.38、−0.06、+0.20 个百分点**。差值按种子配对求平均后再四舍五入，± 表示样本标准差。对比 `match_rms_adamw`，平均高 0.62 个百分点，单步耗时增加 1.10%。种子和硬件差异都可能影响这些小幅差距。

**CUDA Graph 省下了多少时间？** 按原顺序回放 48 个矩阵的更新，整步耗时比逐矩阵 ASM 减少 **7.82%**。[600 轮损失和 30 次评估](study/serial-vs-replay.csv)在日志精度内全部一致。按形状分组还能把每步耗时降到 142.12 ms，平均线性准确率降至 68.04%。

当前回放版面向单卡、固定形状的连续 FP32 矩阵，每一步都需要稠密梯度。可查看 [H20 微基准](benchmark_replay.py)、[实验步骤与各个种子的结果](STUDY.md)或 [32 秒中文对照视频](media/study-zh.mp4)。

## 论文与引用

[*Angle-Scheduled Muon: Replacing Implicit Step Decay with an Explicit Schedule*](https://huggingface.co/papers/2612.34357)

Chengxiang Huang, Haopeng Zhang, Rui Dai, Kaikui Liu, Xiangxiang Chu, Piotr Koniusz

```bibtex
@inproceedings{huang2027asm,
  title = {Angle-Scheduled Muon: Replacing Implicit Step Decay with an Explicit Schedule},
  author = {Huang, Chengxiang and Zhang, Haopeng and Dai, Rui and Liu, Kaikui and Chu, Xiangxiang and Koniusz, Piotr},
  booktitle = {International Conference on Learning Representations},
  year = {2027},
  url = {https://arxiv.org/abs/2612.34357}
}
```

如果在其他模型上试用了 ASM，欢迎[分享实验结果](https://github.com/AMAP-ML/ASM/issues)，附上对照方法、训练预算和达到相同目标损失所需的时间。

[许可证](LICENSE) · [第三方声明](THIRD_PARTY_NOTICES.md) · [贡献指南](CONTRIBUTING.md) · [行为准则](CODE_OF_CONDUCT.md) · [分享海报](STORY.md)
