# 复算 Muon 在 144 个矩阵上的相对步长降幅

[English](README.md) · [ASM 首页](../../README.zh-CN.md) · [下载 CSV](muon_127m.csv) · [查看 Python 脚本](check.py)

我们用 Muon 在 FineWeb 上训练 127M GPT，从第 500 步到第 12,800 步，学习率固定为 0.02。比较这两步，144 个矩阵里，block 24 的 MLP 输入矩阵降幅最小，为 **47.0%**。block 20 的注意力 V 矩阵降幅最大，为 **70.9%**。

## 自己算一遍

[CSV](muon_127m.csv) 里每行是一个矩阵，分别记录了第 500 步和第 12,800 步的更新范数与权重范数。[复算脚本](check.py)只用 Python 标准库，Python 3.10 或更高版本即可运行。

```bash
git clone https://github.com/AMAP-ML/ASM.git
cd ASM
python3 examples/muon-127m/check.py
```

也可以单独下载这两个文件，放进同一个目录，在该目录下运行 `python3 check.py`。

```text
Muon / 127M GPT / seed 1423 / LR 0.02 / steps 500 to 12,800
Global relative step   0.892% -> 0.364%   drop 59.2%
Median of 144 drops    58.93%
Block 24 MLP input      0.818% -> 0.434%   drop 47.0%
  Weight norm 1.92x   update norm +1.8%
Block 20 attention V    0.765% -> 0.222%   drop 70.9%
  Weight norm 3.70x   update norm +7.8%
```

![Muon 在 144 个矩阵上的相对步长变化，每个矩阵都以自身第 500 步的值为基准](../../media/muon-127m-zh.png)

图中每隔 50 步采样一次，CSV 只保留首尾两步。[论文图 4](https://arxiv.org/pdf/2612.34357#page=7) 标出了降幅最小和最大的两个矩阵，表中也只给这两行标了名称。`matrix_id` 是从 0 开始的日志编号，与模型层号不同。

## 更新范数增大了，相对步长为什么会变小？

以 block 20 的 V 矩阵为例，更新范数比第 500 步大了 7.8%，权重范数变成了原来的 3.70 倍。两个倍数相除，1.078 ÷ 3.70 ≈ 0.291。也就是说，相对步长只剩第 500 步时的 29.1%，降幅约为 70.9%。

## 59.2% 和 58.93% 分别怎么算？

- **全局降幅 59.2%。** 在同一步，把 144 个矩阵的更新范数平方后相加，再开方。对权重范数也做同样的计算。两者相除得到全局相对步长，再比较首尾两步。这是[论文图 1](https://arxiv.org/pdf/2612.34357#page=2) 的口径。
- **各矩阵降幅的中位数 58.93%。** 每个矩阵单独计算。先用更新范数除以权重范数，再用 `1 - ratio_12800 / ratio_500` 算出降幅，最后取 144 个降幅的中位数。

本次使用[127M 训练配置](../../TRAINING.md)，权重衰减系数为 0.01，随机种子为 1423。两种范数都用 Frobenius 范数，更新量不含[解耦权重衰减](../../asm.py#L117-L124)。第 500 步是论文选取的比较起点，此时预热已经结束。脚本只复算这一次训练记录里的数字，不会重新训练或监测其他模型。
