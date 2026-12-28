# CUDA Graph ASM and PyTorch Muon on ImageNet-100

[English](README.md) · [中文](README.zh-CN.md) · [32s comparison](media/study-en.mp4) · [中文版视频](media/study-zh.mp4)

**CUDA Graph ASM averaged 68.51% linear top-1 and 147.57 ms per training step.** Relative to tuned `torch.optim.Muon` with `original` scaling, that is +0.17 percentage points for +0.94% step time. Relative to `match_rms_adamw`, the figures are +0.62 points and +1.10%. The first comparison favored ASM on two of three seeds. Small timing and accuracy gaps in this setup may not carry over to other runs.

We used a simplified two-view LeJEPA-style objective. The five paper recipes in [TRAINING.md](TRAINING.md) are separate experiments. Run `python study/report.py` from the repository root to recompute the comparisons using only the Python standard library.

## Run without data

Use Python 3.12 and a separate environment. The paper presets use PyTorch 2.8. The controls here call the installed PyTorch 2.10 implementation.

```bash
python -m venv .venv-study
source .venv-study/bin/activate
python -m pip install -r study/requirements.txt
python -m unittest -v test_fast_asm test_replay
python study.py --smoke --variant replay --index 0
python study.py --smoke --variant serial --index 5
python study.py --smoke --variant grouped --index 0
python study.py --smoke --variant original --index 1
```

The smoke example trains a tiny model for two CPU epochs using synthetic images. Its scores only check that the loop executes. The CPU path prints `graph_enabled False` for replay. Only a CUDA device exercises capture.

## What replay preserves

[SerialReplay](serial_replay.py) records the serial operations once, from the momentum update through norm restoration. It copies fresh gradients into fixed storage and refreshes the scalar angle outside the graph. The forward pass, backward pass and auxiliary AdamW remain outside capture. Scratch weights isolate warmup from training state.

Use one fixed group of contiguous FP32 block matrices on one GPU. Every step requires a dense gradient for every matrix. Construct the optimizer after moving the model to its device. Changing storage, moving the model, using closures and restoring optimizer checkpoints are unsupported. A full replay run must print `graph_enabled True`.

On one H20 with PyTorch 2.10.0, run `python benchmark_replay.py` for the [synthetic microbenchmark](study/replay-benchmark.json). It exits with an error if the numerical or speed check fails.

- A synthetic backward pass supplies gradients for 48 matrices. We checked weights and momentum at nine schedule positions and again after ten warmup and 300 timed updates. Both maximum absolute differences were zero.
- Six blocks of 50 synchronized updates, with rotating order, gave median times of 29.96 ms for serial ASM, 9.98 ms for replay and 3.97 ms for grouped ASM. These numbers cover only the matrix optimizer. The full training loop is timed separately below.
- In the full runs, [600 paired epoch records](study/serial-vs-replay.csv) matched on the total loss and both loss terms. All 30 evaluations matched on linear top-1, kNN-20, effective rank and feature variance at logged precision. We did not save and compare every training weight at every step.

## Equal search budgets

Each row used six independent 200-epoch runs with seed 52. We held out 50 images per class from the training set, trained on 121,689 images, and selected the highest final linear top-1. Ties favor higher kNN, then the lower index. Only after selection did we train from scratch on all 126,689 images for each evaluation seed. We used the 5,000-image validation split to report performance.

| Method | Candidates in index order, starting at zero | Selected | Holdout |
| --- | --- | ---: | ---: |
| Muon original | .004, .008, .016, .024, .032, .048 | .008 | 70.64% |
| Muon match_rms_adamw | .0005, .001, .002, .004, .006, .008 | .006 | 70.22% |
| ASM serial | .5, .75, .875, 1, 1.25, 1.5 | 1.5 | 71.14% |

| Seed | Replay and serial ASM 1.5× | Muon original | Muon match_rms_adamw | ASM minus original |
| --- | ---: | ---: | ---: | ---: |
| 53 | 68.84% | 68.46% | 67.60% | +0.38 pp |
| 54 | 68.40% | 68.46% | 68.22% | −0.06 pp |
| 55 | 68.28% | 68.08% | 67.84% | +0.20 pp |

[18 search runs](study/tuning.csv) · [12 evaluation runs](study/runs.csv), including a 1× reference. Values in lr_or_peak_multiplier are base learning rates for Muon and peak multipliers for ASM. Replay inherited the serial winner without a new search. Its 140-epoch checkpoint trails Muon’s 200-epoch endpoint.

## Follow-up experiments

Replay, grouping and the two orthogonalization controls all used the 1.5× peak multiplier. We also evaluated a separate 1.75× grouped candidate. The serial and PyTorch reference rows come from the earlier runs above. We matched the software version, H20 GPU type, seeds, augmentation, data order and evaluation protocol. The runs were scheduled separately, so absolute timing differences may include machine effects.

| Update | Linear top-1 at 200 | kNN-20 | Matrix ms | Step ms | Peak GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| **CUDA Graph ASM** | **68.51 ± 0.29%** | 61.24% | 9.22 | **147.57** | 20.842 |
| PyTorch Muon original | 68.33 ± 0.22% | 60.91% | 6.84 | 146.20 | 20.733 |
| PyTorch Muon match_rms_adamw | 67.89 ± 0.31% | 60.81% | 6.66 | 145.96 | 20.733 |
| ASM serial | 68.51 ± 0.29% | 61.24% | 20.04 | 160.08 | 20.739 |
| ASM grouped 1.5× | 68.04 ± 0.17% | 61.11% | 3.90 | 142.12 | 20.733 |
| ASM grouped 1.75× | 67.69 ± 0.53% | 60.49% | 3.91 | 142.11 | 20.733 |
| ASM with PyTorch orthogonalization | 67.53 ± 0.43% | 61.55% | 13.31 | 153.49 | 20.739 |
| ASM with PyTorch orthogonalization and momentum | 67.61 ± 0.52% | 60.92% | 13.31 | 153.71 | 20.739 |

Replay reduced mean training step time by **7.82%** compared with serial ASM. The training loops across 200 epochs took 121.54 minutes on average with replay and 131.84 minutes with serial ASM. Replay used an additional 105 MiB of peak training allocation versus serial ASM and 111 MiB versus Muon.

Grouping at 1.5× saved 11.2% of training step time versus serial ASM. It also finished lower on each paired seed (−0.64, −0.54, −0.22 percentage points). The direct PyTorch orthogonalizer lost 0.98 points on the linear probe while adding 0.31 points on kNN. These controls use the serial winner's peak. They cannot establish that scheduling alone beats Muon, or that another setting would produce the same ranking.

We also ran a separate grouped sweep, with additional search budget. The peak multipliers 1.5, 1.75, 2, 2.5 and 3 yielded 70.62%, 71.12%, 69.12%, 68.08% and 66.52% on the training holdout. 1.75× won on seed 52. On seeds 53, 54 and 55 it scored 67.62%, 67.20% and 68.26%. The 1.5× grouped results were 68.20%, 67.86% and 68.06%. The holdout win did not transfer to the three-seed mean.

[Extended search](study/extended.csv) · [Follow-up evaluations](study/controls.csv). Index 0 selects 1.5× for replay, grouped, ns and native. Use `--variant grouped --index 1` for 1.75×.

## What differs between updates?

- **original and match_rms_adamw** call `torch.optim.Muon` with the named scaling rule, momentum 0.95, Nesterov enabled and weight decay 0.1.
- **serial** uses the reference five-stage Newton–Schulz direction with ASM momentum. The base peak parameter is 0.01155 times the multiplier. We apply half the scheduled relative step for the first 20% of training and return smoothly to the full schedule with a cosine ramp through 50%. The actual maximum can differ from the peak parameter. Each matrix returns to its previous norm after the angular update.
- **replay** runs the same half-start matrix updates as serial ASM in a CUDA graph. Capture and warmup happen once, before the first epoch.
- **grouped** batches matrices by shape, device and dtype. Norms still reduce over the final two dimensions of each matrix. Matrix products and reductions can round differently on GPUs. In one same-input check, all 48 directions matched. Batched weight norms differed on eight matrices, and changing only scaling and projection changed 20 results. This localizes a numerical difference without proving its effect on final accuracy.
- **ns** replaces only the serial orthogonalizer with PyTorch's private `torch.optim._muon._zeropower_via_newtonschulz`. **native** also matches Muon's momentum update. The two controls retain the ASM schedule and projection. The [test](test_fast_asm.py) captures the actual calls and checks the arguments against PyTorch Muon. These experimental modes depend on PyTorch 2.10.x internals.

## Full runs with local data

Use only a locally authorized copy of [clane9/imagenet-100](https://huggingface.co/datasets/clane9/imagenet-100) under its research and education terms. Revision `0519dc2f402a3a18c6e57f7913db059215eee25b` has 17 training shards and one validation shard. Point DATA_ROOT at the snapshot directory containing data/*.parquet. The reader verifies [checksums](study/checksums.json) locally. It never downloads samples. Provision a BF16-capable GPU with room for the resident data, training and evaluation.

```bash
# Index 5 is the sixth serial candidate. Seed 52 always uses the training holdout.
python study.py --data "$DATA_ROOT" --variant serial --index 5 --seed 52
for seed in 53 54 55
do
  python study.py --data "$DATA_ROOT" --variant replay --index 0 --seed "$seed"
  python study.py --data "$DATA_ROOT" --variant serial --index 5 --seed "$seed"
  python study.py --data "$DATA_ROOT" --variant original --index 1 --seed "$seed"
  python study.py --data "$DATA_ROOT" --variant match_rms_adamw --index 4 --seed "$seed"
done
```

The local runner replaces the experiment's input staging and exposes a command line. Eight configurations including replay and both grouped variants matched their training entry points in a two-epoch synthetic CPU regression test, excluding timing and variant names. A full independent rerun of this packaged entry point is still needed.

## Measurement protocol

We used PyTorch 2.10.0, a single NVIDIA H20 per run, ViT-S/16 at 128 × 128, BF16 autocast and a batch of 512. The two-view objective uses 0.98 invariance and 0.02 characteristic-function regularization. The optimizer controls 48 block matrices (21,233,664 parameters). AdamW handles the patch convolution, position and class parameters, normalization, biases and projection head at a base rate of 0.001. Every 20 epochs a frozen backbone feeds a fresh 30-epoch linear probe with seed 187 and a weighted 20-neighbor classifier.

- **Accuracy** is validation top-1 at the specified epoch, with no best-checkpoint selection. Linear means use sample standard deviations. Differences use matching seeds before rounding. For example, (+0.38 − 0.06 + 0.20) / 3 rounds to +0.17 percentage points.
- **Step time** divides synchronized loop time over epochs 6–200 by 48,165 steps for full runs. It includes augmentation, forward, backward and both optimizers. Initial loading, graph setup, epoch reshuffling and evaluation are excluded. Relative overhead is 100 × (mean replay time / mean baseline time − 1), using unrounded times.
- **Matrix time** uses CUDA events around the matrix optimizer every tenth epoch, a total of 4,940 sampled steps per full run.
- **Peak memory** is the maximum PyTorch allocation during training, including resident images and excluding graph setup and evaluation. The allocator's reserved memory is reported separately in the CSV files.
