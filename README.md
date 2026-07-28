# Reducing Per-Sample Harm in Stochastic Optimization

Official PyTorch implementation of the paper **"Reducing Per-Sample Harm in Stochastic Optimization"**, published at **ICML 2026**.

[**ICML 2026 Poster**](https://icml.cc/virtual/2026/poster/62866) | [**arXiv**](https://arxiv.org/abs/2607.16261)

---

## Overview

This repository provides the code of the experiments conducted in our paper. We introduce a scalable algorithm with low memory and time overheads designed to preserve the improvement of as many samples in the current batch as possible. It achieves this by explicitly reducing the interference caused both by other samples within the mini-batch and by the historical optimization state (such as the momentum of SGD or moments of AdamW).

## Requirements

Install the dependencies utilizing:

```bash
pip install -r requirements.txt
```

## Structure

- `main.py` / `engine.py`: The core training execution entrypoints.
- `models/`: Implementations or wrappers for the examined architectures (ConvNeXt, ResNet, ViT).
- `harm_reduction_core.py`: Contains the core algorithmic logic and the Primal-Dual (Chambolle-Pock) solver for our proposed proxy optimization objective.
- `multiple_runs_config.json`: The hyperparameter setup file.
- `configs.txt`: Provides a gallery of hyperparameter examples for replicating findings on various datasets & architectures (e.g. Cifar-10/100, Tiny-ImageNet, ImageNet-100).
- `miscellaneous benchmarks/`: Scripts for evaluating and verifying the speed/memory efficiency of different internal routines, such as Gram matrix $Q$ computation and eigenvalue decomposition.

---

## Usage

Dataset download flags:
If the specified dataset is `"cifar10"`, `"cifar100"`, or `"tiny-imagenet"`, it will be automatically downloaded by the scripts, meaning the `--datastore_dir` argument can be optionally omitted.

### Single GPU Training

To initiate a run utilizing a single GPU, use:

```bash
python main.py --datastore_dir <address_to_data>
```

### Multi-GPU Training (Distributed)

For multi-gpu setup using DistributedDataParallel (DDP):

```bash
torchrun --nproc_per_node=4 main.py --datastore_dir <address_to_data>
```

### Configuration Configuration

Update the JSON payload inside `multiple_runs_config.json` to change the experimental setups (e.g., turning on/off the baseline using `"baseline": false`). Check `configs.txt` for pre-configured setups matching the findings in the paper.

---

## Citation

If you find our method, ideas, or this repository helpful to your research, please consider citing:

```bibtex
@Article{avranas2026reducingharm,
  author  = {Apostolos Avranas},
  title   = {Reducing Per-Sample Harm in Stochastic Optimization},
  journal = {International Conference on Machine Learning (ICML)},
  year    = {2026},
}
```

---

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
