# ASM · Angle-Scheduled Muon

**平均线性准确率更高，每步耗时增幅不到 1%。** 在 ImageNet-100 上，CUDA Graph ASM 相比调参后的 PyTorch 官方 Muon（`original`），线性 Top-1 平均高 **0.17 个百分点**，每步多用 **1.37 ms（+0.94%）**。每次训练用一张 H20，结果取三个配对种子的均值。

[English](README.md) · [32 秒看对照](media/study-zh.mp4) · [原理动画](media/asm-zh.mp4) · [CUDA Graph 实现](serial_replay.py) · [实验复现](STUDY.md) · [宣传文案和海报](STORY.md)

[![点击观看 ASM 与官方 Muon 的 ImageNet-100 对照视频](media/asm.png)](media/study-zh.mp4)

## CUDA Graph ASM 和官方 Muon 同跑 200 轮

我们用 ViT-S/16 做双视图 LeJEPA 风格自监督预训练，冻结主干后评估线性分类和加权 kNN。官方 Muon 的两种缩放方式和逐矩阵 ASM 各试了 6 档参数，在训练集内留出的样本上选参。回放版沿用逐矩阵 ASM 选出的 1.5 倍峰值参数和前期减半调度，没有额外调参。

| 优化器 | 线性 Top-1 | kNN-20 | 训练整步耗时 | 峰值已分配显存 |
| --- | ---: | ---: | ---: | ---: |
| **CUDA Graph ASM** | **68.51 ± 0.29%** | **61.24%** | **147.57 ms** | 20.842 GiB |
| `torch.optim.Muon` · `original` | 68.33 ± 0.22% | 60.91% | 146.20 ms | 20.733 GiB |
| `torch.optim.Muon` · `match_rms_adamw` | 67.89 ± 0.31% | 60.81% | 145.96 ms | 20.733 GiB |
| 逐矩阵 ASM | 68.51 ± 0.29% | 61.24% | 160.08 ms | 20.739 GiB |

对比 `original`，种子 53、54、55 的线性准确率分别相差 **+0.38、−0.06、+0.20 个百分点**。表中列出均值和样本标准差，差值按种子配对求平均后再四舍五入。对比 `match_rms_adamw`，线性准确率平均高 **0.62 个百分点**，每步耗时增加 **1.10%**。各组分开运行，种子和机器差异都可能影响这组小幅差距。

**回放为什么能省时间？** CUDA Graph 一次捕获 48 个矩阵的更新运算，之后每步传入新梯度和目标角度，按原序回放。相比逐矩阵 ASM，整步耗时减少 **7.82%**，[600 轮损失和 30 次评估](study/serial-vs-replay.csv)在日志精度内全部一致。按形状分组还能把每步耗时降到 142.12 ms，但平均线性准确率降到了 68.04%。

在仓库根目录运行 `python study/report.py` 即可从 CSV 复算结果，只需 Python 标准库。要跑 [H20 微基准](benchmark_replay.py)和完整训练，请按[实验指南](STUDY.md)准备 PyTorch 2.10 环境，训练时选择 `--variant replay --index 0`。当前回放版面向单卡、固定形状的连续 FP32 矩阵，每一步都需要稠密梯度。

## ASM 调度的是什么？

ASM 沿用 Muon 类更新方向，把每个矩阵的更新范数与权重范数之比写进训练计划。权重范数从 10 翻倍到 20 时，同样更新 0.10，相对步长就从 1% 降到了 0.5%。如果目标是 1%，ASM 会在恢复权重范数前，分别给这两个矩阵分配 0.10 和 0.20 的更新量。

[![GPT 127M 的相对步长曲线。点击观看原理动画。](media/schedule.gif)](media/asm-zh.mp4)

*这条曲线来自[论文的 GPT 127M 配置](asm.py)。相对步长在第 2,000 步达到 1.6%，到第 8,000 步降至 0.4%。ImageNet-100 实验使用独立的前期减半调度。*

## 论文结果

在 FineWeb 上，GPT 300M 读完相同数量的 token 后，Muon 的验证集负对数似然（NLL）为 3.0086，ASM 为 **2.8725**。在 CIFAR-100 上，换用 ASM 后，ResNet-50 的测试准确率从 77.72% 提高到 **81.26%**。

| 数据集 | 模型 | 指标 | Muon | ASM | 变化 |
| --- | --- | --- | ---: | ---: | ---: |
| FineWeb | GPT 127M | NLL ↓ | 3.2017 | **3.1728** | −0.0289 |
| FineWeb | GPT 300M | NLL ↓ | 3.0086 | **2.8725** | −0.1361 |
| FineWeb | Llama-style 170M | NLL ↓ | 3.0622 | **2.9988** | −0.0634 |
| CIFAR-100 | ResNet-50 | Top-1 ↑ | 77.72% | **81.26%** | +3.54 个百分点 |
| CIFAR-100 | ViT-S | Top-1 ↑ | 71.30% | **73.03%** | +1.73 个百分点 |

数据取自论文表 1 和表 2，GPT 和视觉模型报告三个随机种子的均值。170M 用了不同的分词器和训练配置，建议逐行比较。本仓库的参考实现尚未完成全量复现。

**能省多少时间？** 看你打算在哪儿停。以 170M 为例，训练结束后，我们把 Muon 最终的验证损失作为目标。Muon 在第 747.4 分钟达到这个值，ASM 在第 539.9 分钟就达到了，耗时少了 27.8%。如果跑满全部步数，ASM 反而稍慢，用了 764.5 分钟，Muon 用了 747.8 分钟。

## 在 CPU 上跑两步

在仓库根目录下使用 Python 3.12。下面的命令用合成数据训练一个小模型，跑两步后把权重写到 `runs/demo/model.pt`。再次运行时请换一个新的输出目录。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python train.py 127m --smoke --output runs/demo
```

想验证相对步长为 1% 的例子，可以在同一个环境里运行下面这段代码。输出的三列依次是权重范数、更新范数和相对步长。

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

[优化器](asm.py)按 `‖ΔW‖F / ‖W‖F = θ(t)` 确定更新量，之后再做权重衰减或恢复原范数。这里用的是 Frobenius 范数。权重或方向为零时，ASM 的更新项为零。词嵌入、输出头和归一化参数仍由 AdamW 更新。

[训练指南](TRAINING.md)列出了五套配置、数据准备和评估方法。`train.py --method muon` 是论文配套基线。PyTorch 官方 Muon 对照请用独立环境运行 [study.py](STUDY.md)。

## 论文与代码

*Angle-Scheduled Muon: Replacing Implicit Step Decay with an Explicit Schedule*  
Chengxiang Huang, Haopeng Zhang, Rui Dai, Kaikui Liu, Xiangxiang Chu, Piotr Koniusz

[许可证](LICENSE) · [第三方声明](THIRD_PARTY_NOTICES.md) · [贡献指南](CONTRIBUTING.md) · [行为准则](CODE_OF_CONDUCT.md)
