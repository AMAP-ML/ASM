# Training and evaluation

[English overview](README.md) · [中文介绍](README.zh-CN.md) · [Optimizer](asm.py) · [Training code](train.py)

For CUDA Graph ASM and the two official PyTorch Muon baselines on ImageNet-100, use the [separate PyTorch 2.10 study environment](STUDY.md). The five paper recipes below use PyTorch 2.8.

## Run a small example

Use Python 3.12 in a clean environment. The example uses generated inputs, performs two real optimizer updates on CPU, evaluates validation loss and writes a model checkpoint. It needs no dataset, pretrained model or access token.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python train.py 127m --smoke --output runs/demo
python train.py vit-s --smoke --output runs/demo-vit
```

Use a fresh output directory for each run. Smoke tests shrink the transformers and use the full CIFAR ResNet-50. Synthetic metrics only check execution.

## Paper settings

The presets follow Appendix A and Table 6. Each uses exponent a = 0.46. The peak column gives the target at the transition step. All counts below refer to optimizer updates and global batches.

| Preset | Steps | Batch | Main LR | Warmup | Transition | Peak | b | Matrix norm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 127m | 16,000 | 512 | 0.02 | 160 | 2,000 | 0.016 | 1.0 | Decay 0.01 |
| 300m | 16,000 | 512 | 0.02 | 160 | 2,000 | 0.016 | 1.2 | Decay 0.01 |
| 170m | 50,863 | 96 | 0.00095 | 2,543 | 9,537 | 0.0077 | 0.7 | Preserve |
| resnet50 | 17,400 | 512 | 0.001 | 870 | 3,262 | 0.0154 | 0.9 | Preserve |
| vit-s | 17,400 | 512 | 0.001 | 870 | 3,262 | 0.01155 | 0.7 | Preserve |

The update index starts at 1. Following the training schedule implementation, the LR scheduler reads index `t - 1` and Eq. 8 reads `factor(t) / factor(transition)`. The first two recipes use warmup, a plateau through index 12,800 and a linear tail to zero. The other recipes use cosine decay to 10%. The target applies before weight decay or projection. A zero weight or direction gives a zero angular update.

All runs use Nesterov momentum 0.95 and five Newton–Schulz iterations. Convolution filters are flattened along the input dimensions. AdamW handles embeddings, heads, normalization and bias terms with betas (0.9, 0.95). GPT uses six controlled matrices per block. See [parameter routing](train.py) for the remaining groups.

## Train with data

Use BF16-capable CUDA devices for full runs. The [Linux x86-64 constraints](constraints/linux-py312.txt) pin a Python 3.12 environment. All ranks must see the same data and output directory. These examples use four processes. Use `--method muon` in a separate run for the comparison. Repeat with different seeds to estimate variability.

```bash
python -m pip install -r requirements.txt -c constraints/linux-py312.txt
```

### FineWeb with GPT-2 tokens

Obtain the 100 files listed in [fineweb.json](fineweb.json) from the [pinned FineWeb GPT-2 release](https://huggingface.co/datasets/kjj0/fineweb100B-gpt2/tree/50d1422b27e1a928440c26a8829f3f827f44ac56). Place the files directly under `data/gpt`. This uses training shards 000001 through 000099 and validation shard 000000. The preparation command checks sizes and SHA-256 digests. No tokenizer is needed for these shards.

```bash
python prepare.py gpt data/gpt
torchrun --standalone --nproc-per-node=4 train.py 127m --data data/gpt --output runs/127-asm
torchrun --standalone --nproc-per-node=4 train.py 127m --method muon --data data/gpt --output runs/127-muon
torchrun --standalone --nproc-per-node=4 train.py 300m --data data/gpt --output runs/300-asm
```

Both models use context length 1,024 and evaluate 10,485,760 held-out tokens every 50 steps and at completion. The default micro-batch is 16. For lower memory use, reduce `--micro-batch` so that its product with world size still divides 512. The trainer adjusts gradient accumulation.

### CIFAR-100

The preparation command downloads [CIFAR-100](https://www.cs.toronto.edu/~kriz/cifar.html) through torchvision. Training reads local files. A fixed permutation separates 45,000 training and 5,000 validation examples. The code checks the permutation digest. The training transform combines random cropping, horizontal flips, RandAugment and mixup.

```bash
python prepare.py cifar100 data/cifar
torchrun --standalone --nproc-per-node=4 train.py resnet50 --data data/cifar --output runs/resnet
torchrun --standalone --nproc-per-node=4 train.py vit-s --data data/cifar --output runs/vit
```

Each epoch contains 87 updates. Every ten epochs the trainer selects by validation top-1 accuracy, breaking ties by lower cross-entropy. It reloads the selected checkpoint and evaluates the 10,000 test images once.

### FineWeb with Llama 3.1 tokens

This preset reconstructs the 169,295,616-parameter model and cosine schedule. Use an authorized [Llama 3.1 tokenizer](https://huggingface.co/meta-llama/Llama-3.1-8B) to encode [FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb) documents without special tokens. Supply one JSON array of integer token IDs per line in a fixed order. Set `EOS_ID` to that tokenizer's end-of-sequence ID. The packer appends one EOS per nonempty document and reserves the final 1% of tokens, at least two million, for validation. Use an empty destination with enough space for two copies of the packed tokens.

```bash
python prepare.py llama data/llama --input data/documents.jsonl --eos "$EOS_ID"
torchrun --standalone --nproc-per-node=4 train.py 170m --data data/llama --output runs/170-asm
```

Alternatively, supply disjoint `train.bin` and `val.bin` files of contiguous little-endian uint32 IDs in [0, 128256). The default micro-batch is 2. The context length is 2,048. Training cycles through the data if necessary. Validation reads up to 200 distributed micro-batches every 500 updates and at the end. Use identical validation data, world size and micro-batch for comparisons.

## Outputs and reproduction limits

Rank zero prints aggregate metrics as JSON and saves `model.pt` with model weights, run identity and validation metrics. Language runs save the final weights. Vision runs save the best validation checkpoint. These are evaluation checkpoints and omit optimizer state.

This release implements the five main ASM recipes and a Muon comparison. It omits ablation sweeps, other optimizers and timing infrastructure. The code uses eager PyTorch operations, replicated optimizer state, and synchronized shard boundaries. Exact trajectories and throughput can differ from fused kernels. The 300M schedule and first-step vision control follow the paper where earlier training variants differ. The 170M corpus order, auxiliary settings and validation sampling are reference choices. Full-scale metrics have yet to be reproduced with this release.
