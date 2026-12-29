# How much did Muon's relative step shrink?

[中文](README.zh-CN.md) · [ASM](../../README.md) · [144 matrices (CSV)](muon_127m.csv) · [Python script](check.py)

In one 127M GPT run on FineWeb, we held Muon's learning rate at 0.02 from step 500 to 12,800. The relative step fell **47.0%** in the MLP input matrix in block 24 and **70.9%** in the attention V matrix in block 20. These were the smallest and largest drops among the 144 matrices we tracked.

## Check the numbers

The [CSV](muon_127m.csv) contains the update and weight norms at **steps 500 and 12,800**. The [script](check.py) recomputes the drops from those two steps using only the Python standard library. Run it with Python 3.10 or later.

```bash
git clone https://github.com/AMAP-ML/ASM.git
cd ASM
python3 examples/muon-127m/check.py
```

If you already have the two files in the same directory, run `python3 check.py` there.

```text
Muon / 127M GPT / seed 1423 / LR 0.02 / steps 500 to 12,800
Global relative step   0.892% -> 0.364%   drop 59.2%
Median of 144 drops    58.93%
Block 24 MLP input      0.818% -> 0.434%   drop 47.0%
  Weight norm 1.92x   update norm +1.8%
Block 20 attention V    0.765% -> 0.222%   drop 70.9%
  Weight norm 3.70x   update norm +7.8%
```

![Muon relative steps for 144 matrices, each normalized to its value at step 500](../../media/muon-127m.png)

The chart uses samples every 50 steps. The CSV contains just the two endpoints. The two named rows match the highlighted matrices in [Figure 4](https://arxiv.org/pdf/2612.34357#page=7). The other rows use zero-based log IDs. Those IDs do not identify transformer blocks.

## Why did a larger update give a smaller relative step?

For the V matrix in block 20, the update norm grew by 7.8%. The weight norm grew to 3.70 times its value at step 500. Dividing the two growth factors gives about 1.078 / 3.70 ≈ 0.291. The update was only 29.1% as large relative to the weights as it had been at step 500.

## Why 59.2% and 58.93%?

- **Global drop, 59.2%.** At each step, take the root sum of squares of the 144 update norms. Do the same for the weights. Divide the two totals, then measure the drop in that ratio between the two steps. This is the statistic in [Figure 1](https://arxiv.org/pdf/2612.34357#page=2).
- **Median drop, 58.93%.** For each matrix, divide its update norm by its weight norm at each step. Compute `1 - ratio_12800 / ratio_500`, then take the median of the 144 drops.

The [127M recipe](../../TRAINING.md) uses weight decay 0.01. Both norms are Frobenius norms. The update excludes [decoupled weight decay](../../asm.py#L117-L124). Step 500 is the reference point used in the paper, after warmup. The script checks the arithmetic for one run (seed 1423). It does not retrain the model or measure a new run.
