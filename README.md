# StegoLab

An image steganography and machine-learning steganalysis platform. It hides encrypted messages in images with least significant bit (LSB) embedding, then measures how well classifiers can detect them.

**Status:** Phase 1 of 7 (foundation and dataset) is complete. Embedding, detection and the app are not built yet.

## Setup

Requires Python 3.13. In PowerShell, from the project folder:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

## Dataset

[BOSSBase 1.01](https://dde.binghamton.edu/download/ImageDB/BOSSbase_1.01.zip) (1.67 GB): 10,000 grayscale 512 × 512 PGM images.

Save the archive as `data/download/BOSSbase_1.01.zip`, then run the command below. It extracts the images to `data/cover/`. Git ignores both folders, so the dataset is never uploaded. To keep the 4 GB of data elsewhere, set `STEGOLAB_DATA_DIR` to another folder with the same layout.

```powershell
.venv\Scripts\python -m src.dataset_preparation all
```

| Step | What it does |
|---|---|
| `extract` | Checks the archive's SHA-256 and extracts the images |
| `inventory` | Validates and describes every image, and finds near duplicates |
| `split` | Writes the train, validation and test assignment |

The results are versioned in `data/metadata/`. The SHA-256 was computed from our own download, as we found no published checksum. It shows that later copies match ours, not that ours is authentic.

### Splits

| Subset | Train | Validation | Test | Total |
|---|---|---|---|---|
| dev | 120 | 40 | 40 | 200 |
| main | 1,200 | 400 | 400 | 2,000 |
| full | 5,998 | 1,999 | 1,999 | 9,996 |

- **Cover images are split before embedding.** Stego variants will inherit their cover's split.
- **Subsets are nested.** An image has the same split in every subset.
- **Four exact copies are removed.**
- **Likely repeat shots of a scene stay together.** Images are grouped when their 32 × 32 thumbnails correlate at 0.97 or more, a threshold chosen by viewing candidate pairs. Strongly reframed shots can still be missed.

## Tests

```powershell
.venv\Scripts\python -m pytest
```

The tests use synthetic images, so they don't need the dataset.

## Structure

| Path | Contents |
|---|---|
| `src/` | Reusable code |
| `notebooks/` | Exploration and experiments |
| `data/metadata/` | Image inventory, near-duplicate pairs and splits |
| `results/figures/` | Figures produced by the notebooks |
| `tests/` | Unit tests |
