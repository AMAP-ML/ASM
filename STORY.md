# CUDA Graph ASM 与官方 Muon 的 200 轮对照

[中文实验视频 · 32 秒](media/study-zh.mp4) · [原理动画](media/asm-zh.mp4) · [中文海报](media/card-zh.png) · [实验记录](STUDY.md)

## 中文短文案

**比调参后的官方 Muon 每步多用不到 1%，能换来什么？**

在 ImageNet-100 上，CUDA Graph ASM 的平均线性 Top-1 达到 **68.51%**，比 PyTorch Muon（`original`）高 **0.17 个百分点**。每步从 146.20 ms 到 147.57 ms，只多 **1.37 ms（+0.94%）**。单卡 H20，ViT-S/16，200 轮，三个种子里两次领先。

## 中文长文案

**从每步多用 9.5% 到不到 1%，我们保住了 ASM 的准确率。**

权重矩阵的范数翻倍，同样大小的更新相对就小了一半。Angle-Scheduled Muon（ASM）让训练者直接指定这个比例随时间怎么变。我们想知道，这个选择要花多少时间，又能带来多少收益。

在 ImageNet-100 双视图自监督预训练中，逐矩阵 ASM 的平均线性准确率达到 68.51%，每步却要 160.08 ms。调参后的官方 PyTorch Muon 用 `original` 缩放，准确率是 68.33%，每步 146.20 ms。

我们先把同形状的矩阵一起计算，速度上来了，每步只要 142.12 ms。可三个种子的准确率都降了，均值回落到 68.04%。

于是我们保留 48 个矩阵的运算顺序，用 CUDA Graph 录下更新过程，每一步只需传入新梯度和目标角度，再回放这组运算。**每步降到 147.57 ms。** 三个种子累计 600 轮损失和 30 次评估，记录值与逐矩阵 ASM 逐项吻合。

和官方 Muon 的 `original` 缩放相比，回放版每步多用 **0.94%**，平均线性准确率高 **0.17 个百分点**，kNN-20 高 **0.33 个百分点**。换成官方另一种缩放 `match_rms_adamw`，每步多用 **1.10%**，平均线性准确率高 **0.62 个百分点**。

每组都在单张 H20 上用 ViT-S/16 训练 200 轮。逐矩阵 ASM 和两种 Muon 各试 6 档参数，回放版直接沿用 ASM 的选参结果。对 `original` 的三次线性准确率差值是 +0.38、−0.06、+0.20 个百分点。想核对结果，在仓库根目录运行 `python study/report.py` 就能看到每个种子的差值。

---

# CUDA Graph ASM vs PyTorch Muon in 200 epochs

[32-second comparison](media/study-en.mp4) · [How ASM works](media/asm-en.mp4) · [Share card](media/card-en.png) · [Methods and results](STUDY.md)

## Short post

**Higher mean linear top-1 for less than 1% more time per step.** On ImageNet-100, CUDA Graph ASM reached 68.51% linear top-1, up 0.17 percentage points over tuned PyTorch Muon (`original`). Each step took 1.37 ms longer (+0.94%). ViT-S/16, one H20 per run, 200 epochs, two wins across three seeds.

## Feature post

**How we brought ASM’s step-time overhead down from 9.5% to under 1% while keeping its accuracy.**

Double a matrix’s norm and the same update moves it half as far in relative terms. Angle-Scheduled Muon (ASM) lets you schedule that ratio directly. How much does that control cost?

We trained ViT-S/16 with two augmented views per image on ImageNet-100. Serial ASM reached 68.51% mean linear top-1 and took 160.08 ms per step. Tuned PyTorch Muon with `original` scaling reached 68.33% in 146.20 ms per step.

Batching matrices by shape got us down to 142.12 ms. Accuracy fell on every seed, averaging 68.04%.

We tried keeping the order of all 48 matrix updates intact. CUDA Graph captures the operations once. Each step supplies fresh gradients and a target angle, then replays the updates. **Step time fell to 147.57 ms.** Across three seeds, all 600 epoch losses and all 30 evaluations matched serial ASM at logged precision.

Compared with Muon’s `original` scaling, ASM took **0.94% longer per step** and gained **0.17 percentage points** on the linear probe and **0.33 points** on kNN-20. Against `match_rms_adamw`, the step-time increase was **1.10%** and the linear gain was **0.62 points**.

Each 200-epoch run used one H20. We tried six settings each for serial ASM and both Muon variants. Replay inherited the selected ASM schedule. The paired linear gaps against `original` were +0.38, −0.06 and +0.20 points. Run `python study/report.py` to check the numbers from the CSV files.
