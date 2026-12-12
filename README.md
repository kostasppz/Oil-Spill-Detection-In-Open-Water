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

To try the result, open **Detect Oil Spill → Examples** and choose the PALSAR satellite tile or a clean-water photograph. **Visual analysis** shows the oriented original and the model overlay side by side. The PNG export includes both panels, the checkpoint identity and the screening result. **Scan History** reopens the same report during the session.

### Interpreting a broad prediction

SpillScan 2.2.1 checks whether the model can locate a boundary before reporting predicted coverage. When the initial pixel mask covers at least 85% of the frame, the detector looks for a bounded region at its scene threshold. For the default compact DeepLabV3+ eight-view detector, a positive scene with an unbounded core also receives an overlapping-tile check. The displayed region must have support from both predictions. If these checks cannot locate a region, the app shows the original photograph and reports coverage as unavailable. The probability map remains available for inspection.

The release was compared with 2.2.0 on the same 2,288 held-out images, with unchanged weights and default settings. Overlays covering at least 90% of a frame fell from 228 to zero. The earlier overlay covered at least 90% of 34 images labelled clean. The updated detector withheld a boundary in 81 cases. Across all visible ROIs, pixel precision rose from 54.4% to 57.9%, recall fell from 78.6% to 61.7%, and pooled display-mask IoU fell from 0.474 to 0.426. Large genuine slicks can also yield unresolved predictions. The initial screening metrics below measure the whole-image model before this boundary check. [Paired evaluation](results/full_data/localization.json)

On the reported boat-and-wake photograph, the previous release selected the entire frame. The updated default detector selected a tile-supported region covering 41.7%. This is a validation-source demonstration. Its reference annotation is a rectangle containing background water, so it cannot establish the exact slick edge.

## Model architectures

The full-data research run uses compact variants of all three network families. Each has a 16 × 16 skip connection, an 8 × 8 context stage and a native-resolution pixel head that receives RGB values and local contrast. The CNN learns convolutional context, the DeepLabV3+ variant combines residual features with atrous convolutions at rates 1, 2 and 3, and the hybrid applies two-head self-attention across the 64 spatial tokens. All parameters were trained from scratch.

The published baseline checkpoints use the original architectures below.

| Model | Main characteristic | Trainable parameters |
|---|---|---:|
| CNN | U-Net-style encoder–decoder with skip connections | 546,753 |
| DeepLabV3+ | ResNet-style backbone and atrous spatial pyramid pooling | 16,602,529 |
| Hybrid CNN–Transformer | CNN encoder–decoder with global attention at the bottleneck | 1,068,625 |

All published checkpoints accept three-channel inputs and operate at their native
64 × 64 resolution. Inference and Training Studio use this resolution so the learned
positional representation and deployment input remain identical.

## Data sources

The training code combines three oil-spill image sources and a separate clean-water source:

| Source | Modality | Role | Pinned inventory |
|---|---|---|---:|
| Deep-SAR Oil Spill (SOS), Kaggle version 1 | Sentinel-1/PALSAR SAR tiles | oil segmentation | 6,455 train / 1,615 test pairs |
| `sanikakulk/oil-spill`, Kaggle version 1 | Sentinel-1 SAR | cyan oil class from five-class masks | 1,002 train / 110 test pairs |
| `youssefahmedd03/oil-spill`, Kaggle version 1 | UAV imagery with polygon labels | oil segmentation | 9,374 train / 181 validation / 56 test pairs |
| `puneet6060/intel-image-classification`, Kaggle version 2, sea class | RGB sea photographs | clean-water negatives | 2,274 train / 510 test images |

The Sentinel-1 benchmark labels oil in cyan. Red identifies look-alikes, brown identifies ships, green identifies land and black identifies sea. Only cyan contributes positive oil pixels in the new experiment. The historical loader treated all nonblack classes as foreground, which changes the meaning of its reported scores. See the [MKLab dataset description](https://m4d.iti.gr/oil-spill-detection-dataset/).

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
validation exports and two duplicate test exports. The historical hybrid experiment trained on augmented views of a disclosed boat-and-slick development photograph. The new training and test partitions both exclude that lineage.

Before constructing any loader, the built-in pipeline now checks the exact file
count for each pinned source, requires a one-to-one image/label manifest, verifies
image/mask dimensions, counts positive masks and parses every UAV polygon. A
missing source, missing label, irreparable coordinate, partial cache or
all-empty oil split stops the run before the optimizer is created. Uploaded ZIP
datasets receive a full decode-and-alignment audit under the archive size limit.

Synthetic negatives are supplementary controls, not a replacement for real field data. They model broad variations in water colour, illumination, ripple structure, glint, foam and sensor noise. Final conclusions should therefore be based on independent real-world test imagery.

## Training method

The full-data experiment and the historical comparison use separate entry points.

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

## Full-data experiment

The four pinned archives contain 21,577 examples before filtering. Every eligible training image was visited once per epoch for four epochs. No synthetic controls or repeated development photographs were added. All networks used the same splits, a fixed seed of 42, AdamW and a batch size of 32. The checkpoint rule considered validation overlap and high-confidence activations on clean validation photographs. A second validation pass chose the pixel threshold before test scoring.

| Split | Deep-SAR | Five-class Sentinel-1 | UAV | Sea photographs | Total |
|---|---:|---:|---:|---:|---:|
| Train | 6,305 | 752 | 7,866 | 2,074 | 16,997 |
| Validation | 150 | 250 | 141 | 200 | 741 |
| Test | 1,615 | 110 | 53 | 510 | 2,288 |

Pixel-level IoU measures mask overlap at 64 × 64 on the 1,778 held-out images from the three segmentation datasets. The 510 additional sea photographs test false alerts. The application also reports a separate scene-level experiment for the eight-view detector. Its alert cutoff is the lowest admissible value satisfying a target of at most 5% alerts on pooled negative validation scenes. Test labels for that experiment come from the original-resolution annotations, so a thin slick can count as a positive scene even when it disappears at model resolution.

| Compact model | Mask IoU | Mask Dice | Pixel recall | Scene cutoff | Scene sensitivity | False alerts on negative scenes |
|---|---:|---:|---:|---:|---:|---:|
| CNN | 0.419 | 0.590 | 0.646 | 0.74 | 182 / 1,680 (10.8%) | 26 / 608 (4.3%) |
| DeepLabV3+ | 0.541 | 0.702 | 0.805 | 0.63 | 1,101 / 1,680 (65.5%) | 22 / 608 (3.6%) |
| Hybrid CNN–Transformer | 0.593 | 0.744 | 0.808 | 0.81 | 983 / 1,680 (58.5%) | 16 / 608 (2.6%) |

The default eight-view detector is **DeepLabV3+**. Among the models meeting the validation false-alert target it recovered the largest proportion of positive validation scenes (189 / 479). On the held-out test data it recovered 68.9% of Deep-SAR scenes, 17.0% of five-class Sentinel-1 scenes and 47.2% of UAV scenes. An alert counts if it fires anywhere in a positive scene. Pixel IoU measures whether it found the correct region.

The **compact hybrid** had the strongest pooled mask overlap in this run. Its Deep-SAR, five-class Sentinel-1 and UAV IoUs were 0.621, 0.032 and 0.377 respectively. The pooled figure weights pixels across all images, with 1,615 of the 1,778 segmentation images coming from Deep-SAR.

The original CNN and hybrid scored 0.597 and 0.562 IoU when re-evaluated with the corrected labels and the same pixel-scoring procedure. The compact hybrid exceeded the original hybrid, while the compact CNN lost overlap relative to the original CNN. The historical pipeline used some official test images for validation, limiting the independence of the original-model comparison. The original DeepLabV3+ checkpoint could not be retrieved for this comparison.

### Fine-tuning the published networks

The original CNN and hybrid also received one pass over the full 16,997-image training split. Only their final pixel-classification layer was updated. Both adapted weights improved the prespecified validation selection score. Held-out mask IoU changed from **0.597 to 0.604** for the CNN and **0.562 to 0.596** for the hybrid. The adapted CNN traded recall for precision and marked at least one pixel on 18.6% of the 510 sea photographs, up from 16.9%. This pixel-level diagnostic uses a different rule than the eight-view scene alert.

To inspect these experiments, choose **Published baseline → Retrain Models → Fine-tuning the original networks**. Both original weights remain available for comparison. To repeat the recorded training on the same split, run `python adapt_published.py --cpu-bf16` after the baseline evaluation. Reports identify the starting SHA, changed parameters, validation scores and per-source results. [Adaptation reports](results/adaptation)

The split design supports within-source evaluation. Deep-SAR represents two spill regions. The UAV test contains 53 source lineages. The sea photographs are presumed negative, and the study has no independent positive set of handheld water-surface photos. The reports therefore do not establish geographic or handheld-camera generalization.

## Historical experimental record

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

Reports and checkpoint hashes for the new experiments are in [results/full_data](results/full_data), with the two re-scored reference networks in [published_baselines.json](results/published_baselines.json).

## Repository structure

```text
.
├── .streamlit/config.toml       # Community Cloud and visual theme settings
├── app.py                       # Streamlit entry point and session workflows
├── interface/                   # Workbench navigation, research pages and theme
├── image_input.py               # Camera, RGB and high-bit-depth image preparation
├── visual_report.py             # Aligned ROI overlays and lossless PNG reports
├── model_store.py               # Local checkpoints and verified remote fallback
├── dataset.py                   # Download, parsing, augmentation and loaders
├── detection.py                 # TTA, ensemble, refinement and decision logic
├── models.py                    # Model definitions
├── retraining.py                # Safe archives, robust loss, calibration and candidates
├── train.py                     # Source-balanced comparison experiment
├── train_balanced.py            # Recommended oil/clean-water experiment
├── adapt_published.py           # Refit the output layer of the original CNN and hybrid
├── calibrate_screening.py       # Validation and test of whole-scene alerts
├── evaluate_published.py        # Original checkpoints on corrected labels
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

The full-data research run bundles all three compact checkpoints. In the published baseline set, CNN and hybrid weights are local. The original DeepLabV3+ Google Drive download returned HTTP 404 during this study. If the original file is available, place it in `saved_models/DeepLabV3plus.pth`. The loader checks its SHA-256 against `model_store.py` before use.

## Deploy on Streamlit Community Cloud

Create or update the Community Cloud application with these settings:

- repository: `kostasppz/Oil-Spill-Detection-In-Open-Water`
- branch: `main`
- entry point: `app.py`
- Python: `3.12`

No custom command or fixed port is required. Community Cloud installs `requirements.txt` automatically and reads `.streamlit/config.toml` from the repository root.

After a push, open the public app and check the research edition in the sidebar. If the previous version persists or a module import fails during rollout, open the app menu in your Community Cloud workspace, select **Reboot**, and reload the public app when it returns.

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

The Training Studio can use the complete SAR, UAV and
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

To reproduce the compact experiment from the repository root, use the four pinned datasets and seed 42. The runner downloads the public archives on first use. For offline training, set `SPILLSCAN_DATA_ROOT` to an extracted mirror with subdirectories `sar`, `aerial` (the historical folder name for the five-class Sentinel-1 dataset), `uav` and `intel`.

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python train_balanced.py \
  --profile compact --all-data --epochs 4 --batch-size 32 --workers 0 \
  --synth-frac 0 --cnn-lr 0.002 --lr 0.002 --seed 42 --cpu-bf16 --force
```

The recorded run used CPU bfloat16. Omit `--cpu-bf16` on a CPU without support. CUDA runs use mixed precision by default. Per-architecture run reports include the selected epoch, operating threshold, split inventory, per-source metrics and verified checkpoint digest.

For a budgeted experiment with the original architecture:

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

To re-evaluate the original bundled CNN and hybrid, run `python evaluate_published.py`. It verifies their original checksums, recalibrates their pixel thresholds on the same validation split, and writes `results/published_baselines.json`. To reproduce the deployed full-data scene measurements, use the original pinned images and run `python calibrate_screening.py`. The output is `results/full_data/compact_screening.json`.

## Tests

```bash
pytest -q
python -m compileall -q app.py dataset.py detection.py models.py retraining.py train.py train_balanced.py
```

The regression suite checks HTTP image delivery, PNG decoding and alignment, high-bit-depth TIFF handling, the corrected Sentinel-1 palette, scene threshold calibration, and model output shapes, higher-resolution hybrid input,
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
  note   = {Research software, version 2.2.1}
}
```
