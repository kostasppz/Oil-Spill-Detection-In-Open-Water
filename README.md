# SpillScan

SpillScan is a Python research application for semantic segmentation of suspected oil slicks in open-water imagery. It compares three model families—a compact U-Net-style CNN, a custom DeepLabV3+ network, and a hybrid CNN–Transformer—and makes their outputs available through an interactive Streamlit interface.

The software is intended for experimental evaluation and thesis work. It is not a certified surveillance or emergency-response system. A positive result indicates a visual pattern that the model associates with oil; it does not establish that oil is present. Conversely, a negative result does not prove that an area is clean.

## Research objective

The central task is binary semantic segmentation. For an input image \(x\), the model estimates a probability map \(p(y=1\mid x)\), where class 1 denotes a possible oil-covered pixel and class 0 denotes background water or another surface. Thresholding and spatial post-processing convert this probability map into a candidate mask.

The project addresses three practical difficulties:

1. Oil slicks vary considerably in size, shape, thickness and appearance.
2. Sensor domains differ: SAR backscatter, aerial RGB imagery and low-altitude UAV photographs do not share the same visual statistics.
3. Dark water, calm-water zones, algae, cloud shadows, wakes, foam and sun glint can produce look-alike patterns.

For these reasons, performance is reported with held-out data and several complementary metrics. No claim of universal detection is made.

## Application

The Streamlit application provides:

- upload and browser-camera input for PNG, JPEG, TIFF, BMP and WebP images;
- single-model analysis, test-time augmentation, detail-preserving tiled inference
  and a consensus-checked three-model ensemble;
- probability heat maps, refined masks and annotated overlays;
- capture-quality checks for blur, contrast, glare, exposure and resolution;
- threshold control with explicit inconclusive and no-clear-signature states;
- image metadata extraction, including EXIF time, camera and GPS fields when available;
- session-scoped scan history with CSV export;
- model-comparison pages based on the stored experimental results;
- an administrator-gated Training Studio that creates validation-selected
  candidate checkpoints without overwriting the published model;
- direct links to relevant spill-reporting authorities;
- clear limitations and responsible-use guidance.

Uploaded images are processed in memory. The application does not persist them to a database.

## Model architectures

| Model | Main characteristic | Trainable parameters |
|---|---|---:|
| CNN | U-Net-style encoder–decoder with skip connections | 546,753 |
| DeepLabV3+ | ResNet-style backbone and atrous spatial pyramid pooling | 16,602,529 |
| Hybrid CNN–Transformer | CNN encoder–decoder with global attention at the bottleneck | 1,068,625 |

All published checkpoints accept three-channel inputs and operate at their native
64 × 64 resolution. Retraining is fixed to this resolution so the learned
positional representation and deployment input remain identical.

## Data sources

The training code combines three oil-spill image sources and a separate clean-water source:

| Source | Modality | Role | Pinned inventory |
|---|---|---|---:|
| Deep-SAR Oil Spill (SOS), Kaggle version 1 | Sentinel-1/PALSAR SAR tiles | oil segmentation | 6,455 train / 1,615 test pairs |
| `sanikakulk/oil-spill`, Kaggle version 1 | mixed aerial imagery | oil segmentation | 1,002 train / 110 test pairs |
| `youssefahmedd03/oil-spill`, Kaggle version 1 | UAV imagery with polygon labels | oil segmentation | 9,374 train / 181 validation / 56 test pairs |
| `puneet6060/intel-image-classification`, Kaggle version 2, sea class | RGB sea photographs | clean-water negatives | 2,274 train / 510 test images |

The UAV polygon annotations are rasterised into binary masks. Roboflow crop
augmentations can retain valid polygon vertices just beyond an image edge, so
the loader geometrically clips bounded crop overhangs to the visible canvas and
records how many polygons were clipped. Non-finite coordinates, extreme values
and polygons with no visible area still fail validation. Images and masks are
resized with different interpolation rules: bilinear interpolation for imagery
and nearest-neighbour interpolation for labels.

The loaders preserve official partitions and additionally isolate Roboflow source
lineages: when augmented exports of one photograph occur in several splits, the
test split takes priority, followed by validation and then training. In the pinned
UAV version this removes 1,508 overlapping training exports, 24 overlapping
validation exports and two duplicate test exports. The reported boat-and-slick
photograph is disclosed as one development regression case, removed from the
independent test set and represented by 60 augmented training views in the
6,000-image profile. It must therefore never be quoted as independent evidence.

Before constructing any loader, the built-in pipeline now checks the exact file
count for each pinned source, requires a one-to-one image/label manifest, verifies
image/mask dimensions, counts positive masks and parses every UAV polygon. A
missing source, missing label, irreparable coordinate, partial cache or
all-empty oil split stops the run before the optimizer is created. Uploaded ZIP
datasets receive a full decode-and-alignment audit under the archive size limit.

Synthetic negatives are supplementary controls, not a replacement for real field data. They model broad variations in water colour, illumination, ripple structure, glint, foam and sensor noise. Final conclusions should therefore be based on independent real-world test imagery.

## Training method

Two training entry points are retained:

- `train_balanced.py` is the recommended experiment. It combines source-balanced oil imagery with real and synthetic clean-water negatives. Candidate checkpoints are selected with oil-validation IoU and clean-water validation statistics.
- `train.py` is the architecture-comparison baseline. It trains one or more models on source-balanced oil datasets and writes a common `results/results.json` file.

The current pipeline includes:

- synchronized flips and 90-degree rotations for images and masks;
- mild intensity, grayscale and noise perturbations for sensor robustness;
- class-aware binary cross-entropy and focal Tversky loss for pixel imbalance;
- boundary supervision and a top-k clean-water penalty for difficult negatives;
- AdamW optimization with cosine or one-cycle learning-rate scheduling;
- automatic mixed precision on CUDA;
- pinned-memory transfers and configurable DataLoader workers;
- gradient clipping;
- early stopping;
- best-checkpoint restoration before test evaluation;
- live per-batch and per-epoch progress in the Streamlit Training Studio;
- validation-only threshold calibration that balances IoU, recall and
  clean-image false alarms;
- atomic checkpoint writing, SHA-256 verification, strict reload and smoke inference;
- a fail-closed validation/test quality gate before candidate activation;
- fixed random seeds for reproducible sampling;
- fail-closed dataset preflight validation before optimization.

The test partition is used only after checkpoint selection. It must not be used to choose an epoch, tune a threshold or select hyperparameters.

## Included experimental record

The repository contains the metrics associated with the published checkpoints. The values below are read from `results/results.json` and describe that specific experiment; they are not estimates of performance on every sea, sensor or weather condition.

| Model | Accuracy | IoU | Dice | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| CNN | 0.819 | 0.365 | 0.535 | 0.552 | 0.519 |
| DeepLabV3+ | 0.816 | 0.419 | 0.590 | 0.533 | 0.660 |
| Hybrid CNN–Transformer (lineage-disjoint v3) | 0.760 | 0.322 | 0.487 | 0.418 | 0.583 |

The hybrid checkpoint uses a validation-calibrated operating threshold of 0.30.
On the disclosed development photograph it now produces a confirmed-oil result
(peak probability 0.831, IoU 0.575 and pixel recall 0.661). The independent test
contains 163 oil images and excludes that photograph. Results are research
evidence, not a guarantee of detection in every location or operating condition.

IoU and Dice describe segmentation overlap. Precision measures how much predicted oil is correct, while recall measures how much labelled oil is recovered. Pixel accuracy is included for completeness but can appear optimistic when background pixels dominate an image.

For a stronger thesis evaluation, report confidence intervals and source-specific results, retain a geographically independent external test set, and document every training run with its seed and configuration.

## Repository structure

```text
.
├── .streamlit/config.toml       # Community Cloud and visual theme settings
├── app.py                       # Streamlit entry point
├── dataset.py                   # Download, parsing, augmentation and loaders
├── detection.py                 # TTA, ensemble, refinement and decision logic
├── models.py                    # Model definitions
├── retraining.py                # Safe archives, robust loss, calibration and candidates
├── train.py                     # Source-balanced comparison experiment
├── train_balanced.py            # Recommended oil/clean-water experiment
├── requirements.txt             # Application runtime dependencies
├── requirements-common.txt      # Shared application/training dependencies
├── requirements-training.txt    # Additional training and test dependencies
├── saved_models/                # Published local checkpoints
├── results/                     # Metrics and figures for the published run
└── tests/                       # Regression, architecture and app smoke tests
```

Generated datasets, Python caches and candidate checkpoints are excluded from version control.

## Run locally

Python 3.12 is recommended because it matches the default Python version currently offered by Streamlit Community Cloud.

### Windows PowerShell

```powershell
git clone https://github.com/kostasppz/Oil-Spill-Detection-In-Open-Water.git
cd Oil-Spill-Detection-In-Open-Water
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

### macOS or Linux

```bash
git clone https://github.com/kostasppz/Oil-Spill-Detection-In-Open-Water.git
cd Oil-Spill-Detection-In-Open-Water
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Streamlit normally opens `http://localhost:8501`. No platform-specific start script or fixed port is required.

The CNN and hybrid checkpoints are stored in the repository. DeepLabV3+ is downloaded on first use into a temporary cache and accepted only when its SHA-256 digest matches the value in `app.py`.

## Deploy on Streamlit Community Cloud

Create or update the Community Cloud application with these settings:

- repository: `kostasppz/Oil-Spill-Detection-In-Open-Water`
- branch: `main`
- entry point: `app.py`
- Python: `3.12`

No custom command or fixed port is required. Community Cloud installs `requirements.txt` automatically and reads `.streamlit/config.toml` from the repository root.

The inference application does not require Kaggle credentials. Public Kaggle
datasets are accessed only when a built-in retraining dataset is selected.
The first Deep-SAR SOS preparation downloads approximately 1.3 GB and then
reuses KaggleHub's local cache for the lifetime of the deployment container.

### Enable the Training Studio

Retraining is locked by default so visitors cannot consume all resources on a
public Community Cloud application. In **App settings → Secrets**, create a long
private administrator key:

```toml
TRAINING_ACCESS_KEY = "replace-this-with-a-long-private-value"
```

Open **Retrain Models** in the sidebar and enter that key. Never commit the real
value to the repository. For local development, set the environment variable
`SPILLSCAN_TRAINING_ACCESS_KEY` instead.

The Training Studio can use the complete balanced SAR, aerial, UAV and
clean-water corpus, the smaller Deep-SAR corpus, or a researcher-supplied ZIP.
An uploaded archive must use this structure:

```text
images/train/       masks/train/
images/val/         masks/val/
images/test/        masks/test/      # optional but strongly recommended
```

Images and masks are paired by their relative filename stem. Archives are
checked for traversal paths, symbolic links, unsupported content, excessive
file counts and excessive expanded size before extraction. Every pair is then
decoded, checked for matching dimensions and inventoried. Training is rejected
when either the training or validation split contains no labelled oil pixels.

Each run warm-starts the selected model by default, uses a bounded runtime,
calibrates its probability threshold on validation data and produces a separate
checkpoint plus a JSON run report. A candidate may be activated for the current
browser session or downloaded for independent evaluation. Community Cloud
storage is ephemeral, so download both files before the app restarts. Permanent
publication still requires an independently reviewed checkpoint committed to
the repository.

## Reproduce training

Install the extended environment:

```bash
pip install -r requirements-training.txt
```

Set Kaggle credentials in environment variables or use the standard Kaggle configuration file. Do not commit credentials to this repository.

Recommended balanced experiment:

```bash
python train_balanced.py --epochs 20 --max-train 6000 --batch-size 16
```

On a CUDA GPU, mixed precision is enabled automatically. It can be disabled with `--no-amp`. Use `--workers 0` if multiprocessing causes difficulty on a local system. Experiments at a higher spatial resolution can use `--target-size 96` or `--target-size 128`, but the change should be validated independently before replacing a published checkpoint.

Architecture-comparison baseline:

```bash
python train.py --epochs 20 --max-train 6000 --max-val 900
```

Train a single architecture:

```bash
python train.py --models "Hybrid CNN-Transformer" --epochs 20
```

Balanced training writes candidate checkpoints under `saved_models/candidates/`;
it does not overwrite the published application weights automatically. This
separation prevents an incomplete or unvalidated experiment from changing the
deployed application. The command-line and in-app workflows share the same
recall-aware loss and validation-threshold calibration utilities.

## Tests

```bash
pytest -q
python -m compileall -q app.py dataset.py detection.py models.py retraining.py train.py train_balanced.py
```

The regression suite checks model output shapes, higher-resolution hybrid input,
source-balanced sampling, empty-source rejection, strict image/label pairing,
malformed UAV annotations, secure dataset archive handling, corrupt and
misaligned uploads, candidate training, threshold calibration, detailed tiled
inference, ensemble consensus, known clean-water controls, mask consistency and
every Streamlit page.

## Interpretation and limitations

- The system has not been validated for global operational coverage.
- Performance can decrease under geographic, seasonal, atmospheric or sensor shift.
- Whole-scene confirmation still uses the model's published 64 × 64 operating
  resolution. Detailed mode adds overlapping 64 × 64 tiles for localisation,
  but does not let a locally overconfident crop confirm a spill by itself.
- SAR dark formations and several RGB phenomena can mimic oil.
- A calibrated operational threshold requires a representative, independent validation set.
- Model agreement is useful evidence but does not make correlated errors independent.
- Predictions must not be the sole basis for emergency response, enforcement, liability or insurance decisions.

The appropriate next research step is a geographically stratified external evaluation containing oil, clean water and difficult look-alikes from sensors and regions that were not used during training.

## Citation

```bibtex
@software{spillscan_2026,
  title  = {SpillScan: Multi-model oil-spill segmentation from SAR, aerial and UAV imagery},
  year   = {2026},
  note   = {Research software, version 2.1.0}
}
```
