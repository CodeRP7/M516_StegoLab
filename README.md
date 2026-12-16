# StegoLab

An image steganography and machine-learning steganalysis platform. It hides encrypted messages in images with least significant bit (LSB) embedding, then measures how well classifiers can detect them.

**Status:** Phases 1 and 2 of 7 (dataset and steganography) are complete. Image-quality experiments, detection and the app are not built yet.

## Setup

Requires Python 3.13. In PowerShell, from the project folder:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

## Hide and recover a message

Both commands ask for a passphrase.

```powershell
.venv\Scripts\python -m src.encoder photo.png secret.png "Meet at 6 pm"
.venv\Scripts\python -m src.decoder secret.png
```

Covers can be 8-bit grayscale or RGB images. Stego images must be PNG, BMP, PGM or PPM, because lossy compression such as JPEG destroys the message. A 512 × 512 grayscale image holds up to 32,720 bytes of text.

### How it works

1. scrypt derives two keys from the passphrase and a fresh random salt: one for encryption and one for pixel positions.
2. AES-256-GCM encrypts the message and adds an authentication tag.
3. The result replaces the least significant bits of selected pixels.

| Data | Bytes | Location |
|---|---|---|
| Salt | 16 | First 128 samples |
| Nonce | 12 | Key-dependent samples |
| Ciphertext length | 4 | Key-dependent samples |
| Ciphertext and tag | message + 16 | Key-dependent samples |

### Limits

- **Hidden is not undetectable.** Encryption protects the content, not the fact that an image was modified. Measuring that is the purpose of the detection phases.
- **Any editing can destroy the message.** Resizing, cropping and lossy saving all do, and so do many messaging apps and social networks.
- **Only payload bits are authenticated.** Changes to pixels or bit planes that carry no data are not noticed.
- **Keep the original cover private.** Anyone with both versions can see which pixels changed.
- **Passing a message on the command line** may leave it in your shell history.
- **A wrong passphrase, a damaged image and a clean image give the same error.** This avoids confirming that a message exists.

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
- **Stego images are generated when needed.** `make_stego` embeds seeded random bits, so the same image, rate and seed always give the same result. Random bits stand in for encrypted messages, whose fresh randomness cannot be reproduced.
- **Four exact copies are removed.**
- **Likely repeat shots of a scene stay together.** Images are grouped when their 32 × 32 thumbnails correlate at 0.97 or more, a threshold chosen by viewing candidate pairs. Strongly reframed shots can still be missed.

## Tests

```powershell
.venv\Scripts\python -m pytest
```

They take about a minute, mostly because the key derivation is deliberately slow. Tests on real covers are skipped if BOSSBase is not extracted.

## Structure

| Path | Contents |
|---|---|
| `src/` | Reusable code |
| `notebooks/` | Exploration and experiments |
| `data/metadata/` | Image inventory, near-duplicate pairs and splits |
| `results/figures/` | Figures produced by the notebooks |
| `tests/` | Unit tests |
