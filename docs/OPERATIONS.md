# Running experiments between lectures

## First run on Kaggle

1. Create a Python notebook. Use the notebook import option to upload the standalone **03_Object.ipynb** file, also present in the repository. No dataset attachment or repository URL is required. The first two notebooks reproduce experiments already run on CPU.
2. Enable **Internet** and select a **GPU**. A T4 is the intended first target. On a dual T4 instance we use one card to avoid multi-GPU synchronisation and duplicate models. This run has not been benchmarked on Kaggle.
3. Use **Save Version → Save & Run All**. Keep the notebook private while it contains research results. You can leave once Kaggle confirms the saved run has started. A saved run starts in a new environment and does not use interactive session files.
4. Open the completed version and read the final cell. The experiment has its own PASSED or FAILED status. When Python catches a setup or training error it deliberately finishes the notebook to preserve the logs. A green Kaggle status alone is insufficient.
5. Download the small file ending in **-report.zip** and share it in the project chat. Include the saved version number. Keep the trained weights and mixed checkpoint in the Kaggle output. Do not send account credentials, tokens or an entire model file.

[Notebook documentation](https://www.kaggle.com/docs/notebooks) · [Input data](https://huggingface.co/datasets/lerobot/libero) · [Original checkpoint](https://huggingface.co/lerobot/smolvla_libero)

## What a run leaves behind

| Output | Meaning |
|---|---|
| notebook.json | Notebook status including setup and export |
| run.log | Stage history, installation output and exception details |
| training / run ID / status.json | Configuration, hashes, hardware, package versions and paired measures |
| samples.json | Episode, frame, instruction and split for each observation |
| layers.json | Per-layer rank, actual tensor BPW, local approximation error and sampled training losses |
| predictions.safetensors | Normalised action chunks and unnormalised ten-step demonstrations |
| initial.safetensors, recovered.safetensors | Packed replacement matrices before and after training |
| partial.safetensors | Incomplete set if interrupted after a layer. Never use as the completed model |
| export / run ID / mixed.safetensors | Complete weight file in this project's custom format |
| export / run ID / status.json | File sizes, checksums and verification outcome |

Save successful versions even if a later experiment fails. Each run has a UTC identifier. Extract reports to different directories, then run `python tools/ledger.py results reports > ledger.csv` from the repository root. The ledger lists training and export receipts separately. For setup failures consult notebook.json. The timestamp and terminal stage distinguish a successful computation from a useful scientific result.

A forced shutdown or quota interruption can prevent the final archive from being written. A partial overlay is a diagnostic checkpoint. This release restarts the selected experiment from its seed. No cross-session recovery of Adam state is assumed.

## Failure handling

| Symptom | Action |
|---|---|
| Package installation or import fails | Keep the original version. Return run.log and the failing stage. The notebook uses a temporary virtual environment to preserve Kaggle’s PyTorch and torchvision pair. |
| No GPU detected | Select a GPU and save a fresh version. CPU runs are available from the repository CLI. |
| Download error, 429 or timeout | Check Internet and retry in a new version. Keep the pinned revisions. |
| Unexpected checkpoint hash or key count | Stop and inspect the source. Never continue on a partially loaded model. |
| Out of memory | Reproduce with 01_Pilot. The larger run stores activations on the CPU and fits one layer at a time. Do not silently change the sample or label it as the original experiment. |
| Missing frame or unexpected action shape | Preserve the report. Check timestamps, dataset revision and processor settings before retraining. |
| Good local fit and poor actions | Check individual tasks and inspect gripper transitions. Avoid treating training loss as a task score. |

## Maintaining one repository

Treat the Python files and JSON settings as the source of truth. The notebooks embed readable copies so they work independently. For future updates we can exchange only changed files, a short change note and the regenerated notebook. After applying replacements, run the tests below. Add only selected research artefacts to version control. Keep complete checkpoints and raw data outside Git.

```bash
python -m pip install pytest nbformat
python -m pytest -q
python tools/make_notebooks.py
python tools/check_notebooks.py
```

The last test deliberately simulates a failed setup and checks that the report survives. An OK line indicates that the embedded files and error handling passed. It does not exercise a Kaggle GPU.
