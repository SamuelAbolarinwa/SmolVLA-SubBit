# SmolVLA Subbit

**A reproducible study of binary low-rank compression for SmolVLA on LIBERO.**  
Version 0.1 · 15 December 2026 · Two CPU pilots completed · Closed-loop validation pending

[Start on Kaggle](docs/OPERATIONS.md) · [Engineering notes](docs/ENGINEERING.md) · [Results](results/README.md) · [Ten-task notebook](notebooks/03_Object.ipynb)

Can we reduce the storage used by the language transformer without changing how a robot follows an instruction? This repository starts from a [LIBERO-fine-tuned SmolVLA](https://huggingface.co/lerobot/smolvla_libero), replaces selected feed-forward projections with binary factors, then measures how each intervention affects the original policy’s actions.

## Start here

Import [03_Object.ipynb](notebooks/03_Object.ipynb) into Kaggle, enable Internet, choose a GPU and select **Save Version → Save & Run All**. The notebook contains all project code and downloads pinned public assets. At completion, read the final cell and return only the small report ZIP. No other notebook is a prerequisite.

| Experiment | Target | Data | State |
|---|---|---|---|
| [01 Pilot](notebooks/01_Pilot.ipynb) | 4 down projections, 40 updates each | 8 calibration and 8 probe observations | Ran on CPU |
| [02 Compare](notebooks/02_Compare.ipynb) | 15 down projections, 100 updates each, integer controls | Same observations | Ran on CPU |
| [03 Object](notebooks/03_Object.ipynb) | Same 15 projections, 300 updates each, integer controls | 120 calibration and 80 probe observations, 10 tasks | All frames decoded and checked. Training pending |

## First measurements

| Condition | Complete file | First 10 action RMSE | All 50 action RMSE |
|---|---:|---:|---:|
| Original | 906.71 MB | 0 by definition | 0 by definition |
| Recovered, 4 projections | 887.98 MB | 0.0661 | 0.1275 |
| Recovered, 15 projections | 836.45 MB | 0.1566 | 0.2792 |

RMSE measures disagreement with the original policy in normalised action units. Lower is better. Eight recorded observations provide a diagnostic only. File sizes use decimal megabytes. The selected matrices occupy **0.7495 bits per original weight** including scale tensors, before headers. The whole 15-projection checkpoint uses about **14.87 bits per original parameter** including file overhead. Most of the model is unchanged.

## Run locally

Use Python 3.12 with a compatible PyTorch and torchvision pair. The reference CPU environment used PyTorch 2.8.0 and torchvision 0.23.0. On Kaggle retain the supplied CUDA build. Set aside several GB for downloads, a temporary environment and exports.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install --no-deps lerobot==0.4.4
python -m pip install -r requirements.txt
python -m subbit.cli --config configs/pilot.json --device cpu
python tools/ledger.py
```

This deliberately uses a slim LeRobot installation for offline policy evaluation. The test environment used huggingface-hub 0.36.2, above LeRobot 0.4.4’s declared upper bound. Installing LeRobot separately avoids pulling robot drivers and changing the PyTorch installation. This is a tested subset, not a general-purpose LeRobot environment. Use an isolated environment for simulator work.

### Rebuild the complete mixed checkpoint without retraining

The two small replacement files in results/ contain the actual trained weights for the changed matrices. The original Hugging Face checkpoint supplies the remaining tensors. Run from the repository root.

```bash
python -m subbit.cli --config configs/compare.json --overlay results/compare/recovered.safetensors
```

The output directory contains mixed.safetensors and its validation receipt. Use `subbit.export.load_mixed` with a fresh compatible SmolVLAPolicy. The custom format needs this loader. A stock LeRobot loader expects all original dense matrices. The packer reopens the file and compares every tensor with the intended contents. The export does not include the tokenizer or processor configuration.

## Code map

| Location | Responsibility |
|---|---|
| [configs](configs) | Fixed choices for target matrices, episode splits, budgets and update counts |
| [assets](subbit/assets.py) | Hub revisions, selective downloads and checkpoint SHA-256 |
| [observations](subbit/observations.py) | Metadata, AV1 camera alignment, states, prompts and normalisation |
| [policy](subbit/policy.py) | Strict checkpoint loading and fixed-noise predictions |
| [binary](subbit/binary.py) | Factor initialisation, straight-through training, bit packing and reload |
| [controls](subbit/controls.py) | Grouped integer simulation and valid-token masks |
| [experiment](subbit/experiment.py) | Activation capture, layer recovery, paired comparisons and overlays |
| [export](subbit/export.py) | Complete mixed checkpoint and loader |
| [CLI](subbit/cli.py) | Run folders, progress receipts, tracebacks and environment records |
| [tools](tools) | Notebook generation, verification and run ledger |
| [tests](tests) | Offline numerical and file integrity tests |

## Attribution and scope

Original experimental code. Inspired by [BitVLA](https://github.com/ustcwhy/BitVLA) and [Samsung LittleBit](https://github.com/SamsungLabs/LittleBit). Uses [LeRobot](https://github.com/huggingface/lerobot) and [LIBERO](https://huggingface.co/datasets/lerobot/libero). Upstream models, datasets and software retain their respective terms. Review the upstream terms before redistributing derived weights publicly. This repository is intended for offline research. No physical robot or real-time inference test has been performed.
