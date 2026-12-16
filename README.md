# StegoLab

An image steganography and machine-learning steganalysis platform. It hides encrypted messages in images with least significant bit (LSB) embedding, then measures how well classifiers can detect them.

**Status:** Phases 1 to 6 of 7 are complete. The final documentation review is still to come.

## Setup

Requires Python 3.13. In PowerShell, from the project folder:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

## Web app

```powershell
.venv\Scripts\python -m streamlit run app/main.py
```

This opens the app at http://localhost:8501. It has three tabs:

- **Hide** encrypts a message, hides it in an image and offers the result as a PNG.
- **Recover** shows the message, given the right passphrase.
- **Check** looks for traces of LSB embedding in a grayscale image and states how reliable the result is. It needs the trained detector (see [Detection](#detection)).

Only this computer can open the app, and it does not save images, messages or passphrases.

## Command line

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

## Experiments

```powershell
.venv\Scripts\python -m src.experiments recovery
.venv\Scripts\python -m src.experiments quality
```

On an 8-core laptop these take about one and four minutes. They use training images only and write CSV files to `results/`, which the notebooks analyse.

### Results so far

**Image quality, 1,200 training images** ([notebook 02](notebooks/02_steganography_experiments.ipynb))

| Rate (bits per pixel) | Message bytes | Mean MSE | Mean PSNR (dB) | Median SSIM | Lowest SSIM |
|---|---|---|---|---|---|
| 0.05 | 1,590 | 0.025 | 64.15 | 0.9998 | 0.9995 |
| 0.1 | 3,228 | 0.050 | 61.14 | 0.9995 | 0.9990 |
| 0.2 | 6,505 | 0.100 | 58.13 | 0.9990 | 0.9978 |
| 0.4 | 13,059 | 0.200 | 55.12 | 0.9981 | 0.9946 |
| 0.6 | 19,612 | 0.300 | 53.36 | 0.9972 | 0.9900 |
| 1.0 | 32,720 | 0.500 | 51.14 | 0.9953 | 0.9780 |

MSE matches the theoretical value of rate ÷ 2. SSIM falls most in smooth and very dark images. These metrics describe visible quality only; they say nothing about detectability.

**Message recovery, 50 training images.** Every message was recovered from an unmodified PNG. None survived JPEG saving (even at quality 100), halving and restoring the size, cropping one row, or brightening by one level.

## Steganalysis features

```powershell
.venv\Scripts\python -m src.feature_extraction train
.venv\Scripts\python -m src.feature_extraction val
.venv\Scripts\python -m src.feature_extraction test
```

Together these take about 25 minutes. The tables go to `data/features/`, which is not versioned because they can be rebuilt. Notebook 03 needs the training table.

Each image is described by 30 features in five groups: intensity, histogram, pixel pairs, local variance and prediction residuals. Three of them are published detectors that estimate the embedding rate: RS analysis (Fridrich, Goljan and Du, 2001), sample pairs (Dumitrescu, Wu and Wang, 2003) and weighted stego (Fridrich and Goljan, 2004).

**ROC-AUC of selected single features, 1,200 training images** ([notebook 03](notebooks/03_feature_analysis.ipynb)). 0.5 is guessing.

| Feature | 0.05 bpp | 0.1 bpp | 0.4 bpp | 1.0 bpp |
|---|---|---|---|---|
| Weighted stego | 0.98 | 1.00 | 1.00 | 1.00 |
| Sample pairs | 0.94 | 0.99 | 1.00 | 1.00 |
| RS analysis | 0.93 | 0.98 | 1.00 | 0.91 |
| Pair gap relative to shifted pairs | 0.61 | 0.71 | 0.94 | 1.00 |
| Mean brightness | 0.50 | 0.50 | 0.50 | 0.50 |

These are exploratory training-set figures. The three detectors target LSB replacement only.

## Detection

```powershell
.venv\Scripts\python -m src.experiments detection_models
.venv\Scripts\python -m src.experiments detection_val
.venv\Scripts\python -m src.experiments importance
.venv\Scripts\python -m src.experiments detection_test
.venv\Scripts\python -m src.detector
```

The first takes about 10 minutes and `importance` about 5. The last command trains and saves the detector for the app. Models are tuned by cross-validation on training images, with scenes kept whole. Only `detection_test` reads test images.

**Test ROC-AUC, trained and tested at the same rate, 400 covers and 400 stego images** ([notebook 04](notebooks/04_model_evaluation.ipynb))

| Model | 0.01 bpp | 0.02 bpp | 0.05 bpp | 0.1 bpp and above |
|---|---|---|---|---|
| Random Forest | 0.824 | 0.950 | 0.997 | 1.00 |
| SVM | 0.811 | 0.937 | 0.993 | 1.00 |
| Logistic Regression | 0.776 | 0.917 | 0.991 | 1.00 |
| Best single feature | 0.779 | 0.908 | 0.987 | 1.00 |

- **The gain over one well-designed feature is small**, and it is in ranking, not in accuracy at the default threshold.
- **One Random Forest trained on all rates** finds 99% of stego images at 0.05 bpp and 33% at 0.01 bpp, with 5.2% false alarms.
- **It does not detect every form of steganography.** Accuracy falls to about 50% on LSB matching unless a model is trained on it. The app's detector flags only 12% to 18% of such images.

## Tests

```powershell
.venv\Scripts\python -m pytest
```

They take about a minute, mostly because the key derivation is deliberately slow. Tests on real covers are skipped if BOSSBase is not extracted.

## Structure

| Path | Contents |
|---|---|
| `app/` | Streamlit web app |
| `src/` | Reusable code |
| `notebooks/` | Exploration and experiments |
| `data/metadata/` | Image inventory, near-duplicate pairs and splits |
| `results/` | Experiment results (CSV) and notebook figures |
| `tests/` | Unit tests |
