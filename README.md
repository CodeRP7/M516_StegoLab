# StegoLab

An image steganography and machine-learning steganalysis platform. It hides encrypted messages in images with least significant bit (LSB) embedding, then measures how well classifiers can detect them.

**[Watch the video demo](https://youtu.be/c-YNqzgNJSE)** (5 minutes)

## Key results

Measured on a fixed 2,000-photo subset of BOSSBase 1.01: 1,200 for training, 400 for validation and 400 held out for the final test. Detection results are from those 400 unseen test covers and their stego versions.

- **Messages are recovered exactly** from untouched lossless files, but none survived JPEG saving, resizing, cropping or a one-level brightness change.
- **The change is invisible by standard measures:** mean PSNR is 51.1 dB even at full capacity.
- **It is still detectable.** Detection is almost perfect from 0.1 bits per pixel (bpp), and weak at 0.01 bpp (best AUC 0.82).
- **Random Forest is the best model, by a small margin.** Most of the power comes from one published feature, weighted stego analysis.
- **It does not detect every form of steganography.** Models trained on LSB replacement with all features drop to about 50% accuracy, which is guessing, on LSB matching.

![Test performance of the models](results/figures/04_model_performance.png)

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

- **Hide** encrypts a message, hides it in an image, maps which pixels changed and offers the result as a PNG.
- **Recover** shows the message, given the right passphrase.
- **Check** looks for traces of LSB embedding in a grayscale image and shows its last bits. It explains how much weight that image's result deserves, compared with the test images, and how reliable the detector is in general. It uses the trained detector in `models/detector.joblib`, which is included.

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

- **Hidden is not undetectable.** Encryption protects the content, not the fact that an image was modified. The results below show how easily it can be detected.
- **Any editing can destroy the message.** Resizing, cropping and lossy saving all do, and so do many messaging apps and social networks.
- **Only payload bits are authenticated.** Changes to pixels or bit planes that carry no data are not noticed.
- **Keep the original cover private.** Anyone with both versions can see which pixels changed.
- **Passing a message on the command line** may leave it in your shell history.
- **A wrong passphrase, a damaged image and a clean image give the same error.** This avoids confirming that a message exists.

## Dataset

[BOSSBase 1.01](https://dde.binghamton.edu/download/) (1.67 GB): 10,000 grayscale 512 × 512 PGM images.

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

The experiments use `main`. `dev` was used while developing the code. `full` assigns every image, so the experiments can be enlarged without moving any test image into training.

- **Cover images are split before embedding.** Stego variants inherit their cover's split.
- **Subsets are nested.** An image has the same split in every subset.
- **Stego images are generated when needed.** `make_stego` embeds seeded random bits, so the same image, rate and seed always give the same result. Random bits stand in for encrypted messages, whose fresh randomness cannot be reproduced.
- **Four exact copies are removed.**
- **Likely repeat shots of a scene stay together.** Images are grouped when their 32 × 32 thumbnails correlate at 0.97 or more, a threshold chosen by viewing candidate pairs. Strongly reframed shots can still be missed.

## Reproduce the experiments

Run these in order, after preparing the dataset. Times are for an 8-core laptop.

| Command, after `.venv\Scripts\python -m` | Time | Purpose |
|---|---|---|
| `src.experiments recovery` | 1 min | Which edits a message survives |
| `src.experiments quality` | 4 min | Image quality at each embedding rate |
| `src.feature_extraction train` | 15 min | Features of the training images |
| `src.feature_extraction val` | 5 min | Features of the validation images |
| `src.feature_extraction test` | 5 min | Features of the test images |
| `src.experiments detection_models` | 10 min | Tune and train on training images |
| `src.experiments detection_val` | 1 min | Score on validation images |
| `src.experiments importance` | 5 min | Feature importance, on validation images |
| `src.experiments detection_test` | 1 min | Score the saved models on test images |
| `src.detector` | 2 min | Train and save the app's detector |

The app's trained detector, `models/detector.joblib`, is included, so the Check tab works straight after setup. `src.detector` rebuilds it from the `train` and `val` features. It needs scikit-learn 1.8.0, as pinned in `requirements.txt`. Like any joblib or pickle file, it can run code when opened, so only open copies from a source you trust.

Results go to `results/`. The four notebooks in `notebooks/` analyse them, and their saved outputs can be read in VS Code, Jupyter or on GitHub without running anything. To rerun them:

| Notebook | Needs |
|---|---|
| `01_image_exploration` | The dataset |
| `02_steganography_experiments` | The dataset |
| `03_feature_analysis` | The dataset and the `train` features |
| `04_model_evaluation` | Nothing extra: it uses the saved results |

Notebooks 01–03 stop with a plain message if what they need is missing. To rerun one:

```powershell
.venv\Scripts\python -m nbconvert --to notebook --execute --inplace notebooks/04_model_evaluation.ipynb
```

## Tests

```powershell
.venv\Scripts\python -m pytest
```

They take under two minutes, mostly because the key derivation is deliberately slow. Tests that need BOSSBase or the trained detector are skipped if those are missing.

## Structure

| Path | Contents |
|---|---|
| `app/` | Streamlit web app |
| `src/` | Reusable code |
| `notebooks/` | Exploration and experiments |
| `data/metadata/` | Image inventory, near-duplicate pairs and splits |
| `results/` | Experiment results (CSV) and notebook figures |
| `tests/` | Automated tests |
