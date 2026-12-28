# ASM · Angle-Scheduled Muon

**Higher mean linear top-1 for less than 1% more time per training step.** On ImageNet-100, CUDA Graph ASM gained **0.17 percentage points** over tuned PyTorch Muon (`original`) and took **1.37 ms more per step (+0.94%)**. The result averages three paired seeds on a single H20 per run.

[中文](README.zh-CN.md) · [32s comparison](media/study-en.mp4) · [How ASM works](media/asm-en.mp4) · [CUDA Graph code](serial_replay.py) · [Experiment guide](STUDY.md) · [Share cards and copy](STORY.md)

[![Angle-Scheduled Muon. Watch the ImageNet-100 comparison.](media/asm.png)](media/study-en.mp4)

## CUDA Graph ASM vs PyTorch Muon

We trained ViT-S/16 for 200 epochs with two augmented views and a LeJEPA-style objective. A linear classifier and a weighted 20-neighbor classifier evaluated the frozen features. Each PyTorch Muon scaling rule and serial ASM had six tuning runs on a training holdout. Replay used the selected 1.5× ASM schedule without further tuning.

| Optimizer | Linear top-1 | kNN-20 | Training step | Peak allocated |
| --- | ---: | ---: | ---: | ---: |
| **CUDA Graph ASM** | **68.51 ± 0.29%** | **61.24%** | **147.57 ms** | 20.842 GiB |
| `torch.optim.Muon` · `original` | 68.33 ± 0.22% | 60.91% | 146.20 ms | 20.733 GiB |
| `torch.optim.Muon` · `match_rms_adamw` | 67.89 ± 0.31% | 60.81% | 145.96 ms | 20.733 GiB |
| Serial ASM | 68.51 ± 0.29% | 61.24% | 160.08 ms | 20.739 GiB |

Against `original`, the three linear top-1 gaps were **+0.38, −0.06 and +0.20 points**. We average paired differences before rounding and report sample standard deviations. Against `match_rms_adamw`, the gain was **0.62 points** and a step took **1.10% longer**. These jobs ran separately. The small margins may change with the seed or hardware.

**What did replay change?** CUDA Graph captures the 48 matrix updates in their original order. Each step supplies new gradients and a new target angle. This cut step time by **7.82%** relative to serial ASM. All [600 epoch losses and 30 evaluations](study/serial-vs-replay.csv) matched at logged precision. Grouping matrices by shape was faster still at 142.12 ms, with lower mean linear top-1 of 68.04%.

Run `python study/report.py` to calculate the table from CSV files with the Python standard library. For the [H20 microbenchmark](benchmark_replay.py) and full runs, follow the [PyTorch 2.10 setup](STUDY.md) and select `--variant replay --index 0`. Replay requires one GPU, fixed contiguous FP32 matrices and dense gradients on every step.

## What does ASM schedule?

ASM uses a Muon-style direction and schedules each matrix’s update norm relative to its weight norm. A fixed update of 0.10 amounts to 1% of a matrix with norm 10 and just 0.5% of one with norm 20. At a target of 1%, ASM gives the two matrices updates of 0.10 and 0.20 before norm restoration.

[![The 127M relative step reaches 1.6% at step 2,000, falls to 0.4% at 8,000 and ends at zero. Click for the video.](media/schedule.gif)](media/asm-en.mp4)

*The target relative step θ(t) for GPT 127M, computed from the [paper preset](asm.py). The ImageNet-100 study uses a separate half-start schedule.*

## Paper results

With the same number of FineWeb tokens, GPT 300M reached a validation NLL of **2.8725** with ASM and 3.0086 with Muon. On CIFAR-100, ResNet-50 gained **3.54 percentage points** in test accuracy.

| Dataset | Model | Metric | Muon | ASM | Change |
| --- | --- | --- | ---: | ---: | ---: |
| FineWeb | GPT 127M | NLL ↓ | 3.2017 | **3.1728** | −0.0289 |
| FineWeb | GPT 300M | NLL ↓ | 3.0086 | **2.8725** | −0.1361 |
| FineWeb | Llama-style 170M | NLL ↓ | 3.0622 | **2.9988** | −0.0634 |
| CIFAR-100 | ResNet-50 | Top-1 ↑ | 77.72% | **81.26%** | +3.54 pp |
| CIFAR-100 | ViT-S | Top-1 ↑ | 71.30% | **73.03%** | +1.73 pp |

The paper reports these results in Tables 1 and 2. GPT and vision numbers are means over three seeds. Compare within rows, since the 170M model uses a different tokenizer and schedule. We have yet to reproduce the full runs with this release.

**Training cost.** At 300M, median time per update rose by 0.88% and peak memory stayed at 22.94 GiB (Table 5). In the 170M run, ASM reached Muon’s final validation loss in 539.9 minutes versus 747.4 minutes. That 27.8% saving applies to this target, selected after training. Over the full run, ASM took 764.5 minutes and Muon took 747.8.

## Try it on CPU

Run from the repository root with Python 3.12. This runs two training steps on a tiny transformer with synthetic inputs and writes `runs/demo/model.pt`. Choose a fresh output directory each time.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python train.py 127m --smoke --output runs/demo
```

To check the 1% example directly, run this in the same environment. The three columns give the weight norm, update norm and relative step.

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

[Algorithm 1](asm.py) sets `‖ΔW‖F / ‖W‖F = θ(t)` using Frobenius norms, before weight decay or norm restoration. A zero weight or direction gives a zero angular update. The [trainer](train.py) routes embeddings, output heads and normalization parameters to AdamW.

For full runs, see the [five presets, data preparation and evaluation instructions](TRAINING.md). `train.py --method muon` uses the paper baseline. The [separate study](STUDY.md) runs `torch.optim.Muon`.

## Paper and code

*Angle-Scheduled Muon: Replacing Implicit Step Decay with an Explicit Schedule*  
Chengxiang Huang, Haopeng Zhang, Rui Dai, Kaikui Liu, Xiangxiang Chu, Piotr Koniusz

[License](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md) · [Contributing](CONTRIBUTING.md) · [Code of conduct](CODE_OF_CONDUCT.md)
