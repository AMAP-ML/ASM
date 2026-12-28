# Third-party notices

The training packages used to prepare this reference include the Microsoft MIT notice. The [complete notice](licenses/MIT.txt) is retained. The adapted portions remain subject to that notice.

| Component | Use and changes |
| --- | --- |
| GPT model and data layout | Training subset of the benchmark GPT model, with generation and model-parallel helpers removed. The reader implements the 256-word header layout and coordinates shard changes across ranks. |
| Newton–Schulz direction | The five coefficient triples and matrix iteration follow the benchmark's PyTorch reference. The port uses direct tensor operations with FP32 on CPU and BF16 on CUDA. |
| Vision benchmark | The CIFAR-100 model definitions, split and augmentation follow the vision package. The training loop implements the paper's first-step control and validation selection. |
| Llama-style benchmark | The tied transformer model retains the benchmark architecture. The training wrapper and packing interface implement the 170M reference recipe. |

## External software and resources

[PyTorch](https://github.com/pytorch/pytorch), [torchvision](https://github.com/pytorch/vision), [NumPy](https://github.com/numpy/numpy) and [Pillow](https://github.com/python-pillow/Pillow) are installed separately using [requirements.txt](requirements.txt). PyTorch, torchvision and NumPy include BSD-style notices. Pillow uses MIT-CMU. Binary distributions can include additional components with their own terms, including GPU runtimes. Consult the notices for the specific builds you install.

The [FineWeb shard manifest](fineweb.json) contains filenames, sizes and checksums. This distribution includes no dataset records, pretrained weights, tokenizer files or runtime binaries. The [data preparation instructions](TRAINING.md) link to the respective providers.

## Optional vision study

[study.py](study.py) uses a local copy of [ImageNet-100](https://huggingface.co/datasets/clane9/imagenet-100). Obtain your own authorization and follow the provider's terms for non-commercial research or education. This repository only includes file checksums and aggregate measurements. The code license grants no rights to images.

The grouped Newton–Schulz implementation in [fast_asm.py](fast_asm.py) adapts the same MIT-licensed iteration as [asm.py](asm.py). Two experimental controls call a private function in the separately installed PyTorch 2.10 package. No PyTorch implementation files are bundled. [Apache Arrow](https://arrow.apache.org/) is a separate dependency for reading local Parquet shards.
