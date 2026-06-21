# Oil-Spill-Detection-In-Open-Water
A deep learning application for identifying oil spills in Synthetic Aperture Radar (SAR) satellite images using semantic segmentation. Three different model architectures are implemented, trained, and compared: a CNN (U-Net style), DeepLabV3+, and a Hybrid CNN-Transformer.
# Oil-Spill-Detection-In-Open-Water
A deep learning application for identifying oil spills in Synthetic Aperture Radar (SAR) satellite images using semantic segmentation. Three different model architectures are implemented, trained, and compared: a CNN (U-Net style), DeepLabV3+, and a Hybrid CNN-Transformer.

---

## Table of Contents

1. [Problem Statement](#problem-statement)
2. [Dataset](#dataset)
3. [Project Structure](#project-structure)
4. [Model Architectures](#model-architectures)
   - [CNN (U-Net Style)](#1-cnn-u-net-style)
   - [DeepLabV3+](#2-deeplabv3)
   - [Hybrid CNN-Transformer](#3-hybrid-cnn-transformer)
5. [Data Pipeline](#data-pipeline)
6. [Training Pipeline](#training-pipeline)
7. [Evaluation Metrics](#evaluation-metrics)
8. [Results](#results)
9. [Streamlit Application](#streamlit-application)
10. [How to Run](#how-to-run)
11. [Dependencies](#dependencies)

---

## Problem Statement

Oil spills in oceans pose severe environmental threats to marine ecosystems. Early and accurate detection is critical for rapid response. SAR satellite imagery is ideal for this task because SAR sensors work day and night, penetrate clouds, and oil slicks appear as dark patches due to dampened surface waves reducing radar backscatter.

This project frames the detection as a **binary semantic segmentation** problem: given a SAR satellite image, produce a pixel-level mask where each pixel is classified as either **oil spill (1)** or **background/sea (0)**.

---

## Dataset

- **Source:** Deep-SAR Oil Spill (SOS) dataset, hosted on Google Drive
- **Satellite:** Sentinel-1 and PALSAR SAR sensors
- **Total Images:** 8,070 (6,455 training + 1,615 validation)
- **Original Resolution:** 256 x 256 pixels, RGB PNG format
- **Training Resolution:** Resized to 64 x 64 pixels (for CPU training feasibility)
- **Masks:** Pixel-level binary annotations (oil = 1, background = 0)
- **Class Distribution:** 7,745 images contain oil spills, 325 are clean background

The dataset is automatically downloaded and extracted from Google Drive using the `gdown` library. Images and masks are organized into `train/` and `val/` subdirectories. For CPU training constraints, a random subset of 1,000 training images and 500 validation images is used (with a fixed seed of 42 for reproducibility).

---

## Project Structure

```
.
├── app.py                  # Streamlit web application (5 pages)
├── models.py               # Three model architectures
├── dataset.py              # Dataset download, loading, and preprocessing
├── train.py                # Full training pipeline (all models sequentially)
├── train_single.py         # Train one model at a time (for timeout constraints)
├── data/                   # Dataset directory (auto-downloaded)
│   ├── images/
│   │   ├── train/          # 6,455 training images
│   │   └── val/            # 1,615 validation images
│   └── masks/
│       ├── train/          # 6,455 training masks
│       └── val/            # 1,615 validation masks
├── saved_models/           # Trained model weights (.pth files)
│   ├── CNN.pth
│   ├── DeepLabV3plus.pth
│   └── Hybrid_CNN-Transformer.pth
├── results/                # Training results and visualizations
│   ├── results.json        # All metrics in JSON format
│   ├── training_curves.png
│   ├── model_comparison.png
│   └── *_sample_*.png      # Sample prediction visualizations
└── README.md
```

---

## Model Architectures

### 1. CNN (U-Net Style)

**File:** `models.py` - `SegmentationCNN` class  
**Parameters:** 546,753

The U-Net is a classic encoder-decoder architecture originally designed for biomedical image segmentation. It excels at producing precise segmentation masks by preserving spatial information through skip connections.

**Encoder (Contracting Path):**

The encoder progressively reduces spatial dimensions while increasing feature depth:

- **Block 1:** Input (3-channel RGB) passes through two 3x3 convolutional layers (3 -> 32 channels), each followed by Batch Normalization and ReLU activation. A 2x2 Max Pooling halves the spatial dimensions (64x64 -> 32x32).
- **Block 2:** Two 3x3 convolutions (32 -> 64 channels) with BatchNorm + ReLU, followed by Max Pooling (32x32 -> 16x16).
- **Block 3:** Two 3x3 convolutions (64 -> 128 channels) with BatchNorm + ReLU, followed by Max Pooling (16x16 -> 8x8).

**Decoder (Expanding Path):**

The decoder recovers spatial resolution using bilinear upsampling and skip connections:

- **Block 1:** Bilinear upsample (8x8 -> 16x16), concatenate with encoder Block 3 features (128+128=256 channels), two 3x3 convolutions (256 -> 64 channels).
- **Block 2:** Bilinear upsample (16x16 -> 32x32), concatenate with encoder Block 2 features (64+64=128 channels), two 3x3 convolutions (128 -> 32 channels).
- **Block 3:** Bilinear upsample (32x32 -> 64x64), concatenate with encoder Block 1 features (32+32=64 channels), two 3x3 convolutions (64 -> 32 channels).

**Output Head:**

A 1x1 convolution maps 32 channels to 1 channel, followed by a Sigmoid activation to produce per-pixel probabilities in [0, 1].

**Why this approach works:**
- Skip connections allow the decoder to access fine-grained spatial details from early encoder layers, which is critical for precise boundary delineation of oil spill regions.
- The symmetric encoder-decoder design is efficient and trains quickly.
- Batch Normalization stabilizes training and allows higher learning rates.

---

### 2. DeepLabV3+

**File:** `models.py` - `DeepLabV3Plus` class (with `ASPP` and `BasicBlock` helper classes)  
**Parameters:** 16,602,529

DeepLabV3+ is a state-of-the-art semantic segmentation architecture from Google Research. Its key innovation is Atrous Spatial Pyramid Pooling (ASPP), which captures multi-scale context by applying convolutions at different dilation rates without losing spatial resolution.

**Backbone (Custom ResNet-style):**

The backbone extracts hierarchical features at multiple scales:

- **Initial Block:** 7x7 convolution with stride 2 (3 -> 64 channels), BatchNorm, ReLU, and 3x3 Max Pooling with stride 2. This quickly reduces spatial dimensions (64x64 -> 16x16).
- **Stage 1:** Two BasicBlocks at 64 channels, stride 1 (16x16 maintained). Output serves as the "low-level features" for the decoder.
- **Stage 2:** Two BasicBlocks (64 -> 128 channels), stride 2 (16x16 -> 8x8).
- **Stage 3:** Two BasicBlocks (128 -> 256 channels), stride 2 (8x8 -> 4x4).
- **Stage 4:** Two BasicBlocks (256 -> 512 channels), stride 2 (4x4 -> 2x2).

Each `BasicBlock` implements a residual connection: the input is added to the output of two 3x3 convolutions. If dimensions change, a 1x1 convolution with matching stride is used to align the identity branch.

**ASPP Module (Multi-Scale Feature Extraction):**

The ASPP module operates on the Stage 4 output (512 channels, 2x2 spatial) and applies five parallel branches:

1. **1x1 Convolution:** Captures local context (512 -> 256 channels).
2. **Atrous Conv, rate=6:** 3x3 convolution with dilation 6 (512 -> 256 channels). The effective receptive field is 13x13.
3. **Atrous Conv, rate=12:** 3x3 convolution with dilation 12 (512 -> 256 channels). The effective receptive field is 25x25.
4. **Atrous Conv, rate=18:** 3x3 convolution with dilation 18 (512 -> 256 channels). The effective receptive field is 37x37.
5. **Global Average Pooling:** Adaptive average pooling to 1x1, then 1x1 convolution (512 -> 256 channels), then upsampled back to match spatial dimensions. This captures image-level context.

All five outputs (each 256 channels) are concatenated (256x5 = 1,280 channels) and projected down to 256 channels via a 1x1 convolution.

**Decoder:**

- Low-level features from Stage 1 (64 channels) are reduced to 48 channels via a 1x1 convolution.
- The ASPP output (256 channels) is bilinearly upsampled to match the low-level feature spatial size.
- Both are concatenated (256 + 48 = 304 channels) and refined with two 3x3 convolutions (304 -> 256 -> 256 channels).
- A 1x1 convolution produces the single-channel output, followed by Sigmoid.
- The result is upsampled to the original input size.

**Why this approach works:**
- ASPP captures features at multiple scales simultaneously, which is important because oil spill patches vary widely in size.
- Dilated convolutions increase the receptive field without reducing resolution or adding parameters proportionally.
- The decoder's low-level feature fusion helps produce sharper boundaries.
- The residual connections in BasicBlocks enable training of a deeper network without vanishing gradients.

---

### 3. Hybrid CNN-Transformer

**File:** `models.py` - `HybridCNNTransformer` class  
**Parameters:** 1,068,625

This architecture combines the local feature extraction strengths of CNNs with the global context modeling capability of Transformers. The idea is that CNNs efficiently capture local patterns (edges, textures) while Transformers capture long-range dependencies (relationships between distant image regions).

**CNN Encoder:**

Three encoding blocks progressively extract features:

- **Block 1:** Two 3x3 convolutions (3 -> 32 channels), each with BatchNorm + ReLU. Max Pooling (64x64 -> 32x32).
- **Block 2:** Two 3x3 convolutions (32 -> 64 channels) with BatchNorm + ReLU. Max Pooling (32x32 -> 16x16).
- **Block 3:** Two 3x3 convolutions (64 -> 128 channels) with BatchNorm + ReLU. Max Pooling (16x16 -> 8x8).

**Transformer Bottleneck:**

The bottleneck operates on the 8x8 spatial feature maps (128 channels):

1. **Flatten:** The 8x8x128 feature map is reshaped to a sequence of 64 tokens (8*8=64), each of dimension 128.
2. **Positional Encoding:** A learnable positional encoding (shape: 1 x 64 x 128) is added to the sequence. This injects spatial position information that the Transformer otherwise lacks.
3. **Transformer Encoder:** 4 layers of standard Transformer encoder blocks, each containing:
   - Multi-Head Self-Attention with 4 attention heads (d_model=128, each head processes 32 dimensions). Self-attention allows every spatial position to attend to every other position, capturing global relationships.
   - Feed-Forward Network with hidden dimension 256.
   - Layer Normalization and residual connections.
   - Dropout of 0.1 for regularization.
4. **Reshape:** The output sequence is reshaped back to 8x8x128 spatial format.

**CNN Decoder:**

Three decoding blocks mirror the encoder with skip connections:

- **Block 1:** Bilinear upsample (8x8 -> 16x16), concatenate with encoder Block 3 features (128+128=256 channels), two 3x3 convolutions (256 -> 64 channels).
- **Block 2:** Bilinear upsample (16x16 -> 32x32), concatenate with encoder Block 2 features (64+64=128 channels), two 3x3 convolutions (128 -> 32 channels).
- **Block 3:** Bilinear upsample (32x32 -> 64x64), concatenate with encoder Block 1 features (32+32=64 channels), two 3x3 convolutions (64 -> 16 channels).

**Output Head:**

A 1x1 convolution (16 -> 1 channel) followed by Sigmoid activation.

**Why this approach works:**
- The CNN encoder efficiently captures local patterns like edges and textures of oil slicks.
- The Transformer bottleneck enables each spatial location to attend to all others, capturing global context. For oil spill detection, this means the model can relate distant spill regions or distinguish large spill patterns from look-alike phenomena.
- The combination produces a model that understands both local details and global structure.
- At 1.1M parameters, it is far more efficient than DeepLabV3+ (16.6M) while achieving competitive or better performance.

---

## Data Pipeline

**File:** `dataset.py`

### Download and Extraction (`download_dataset`)

1. Checks if the dataset already exists locally (looks for `data/images/train/` and `data/images/val/` directories with PNG files).
2. If not found, downloads the dataset ZIP from Google Drive using `gdown` (file ID: `1YIC1uj8KXiKPUTgqsaYdVIZFm-RIRuFr`).
3. Extracts the outer ZIP, which contains two inner ZIPs (`images.zip` and `masks.zip`).
4. Extracts each inner ZIP into the appropriate directory structure.
5. Handles edge cases: moves nested `images/` and `masks/` directories to the correct location, removes macOS artifacts (`__MACOSX/`, `.DS_Store`), and cleans up ZIP files.

### Dataset Class (`OilSpillDataset`)

A PyTorch `Dataset` subclass that:

1. **Initialization:** Scans the image directory for all PNG files, sorted alphabetically. Each image has a corresponding mask with the same filename in the mask directory.
2. **Loading:** Opens images as RGB using PIL and converts masks to grayscale ('L' mode). This handles the mixed format in the dataset (some masks are RGB, some are grayscale).
3. **Resizing:** Bilinear interpolation for images (smooth), nearest-neighbor for masks (preserves binary labels without creating intermediate values).
4. **Normalization:** Images are scaled to [0, 1] by dividing by 255. Masks are binarized: any pixel value > 0 becomes 1.0 (oil), everything else is 0.0 (background).
5. **Tensor Conversion:** Images become tensors of shape [3, H, W] (channels-first for PyTorch). Masks become tensors of shape [1, H, W].

### Data Loaders (`get_data_loaders`)

Creates PyTorch DataLoaders with configurable subsampling:

- Loads the full training and validation datasets.
- If `max_train` is set (default: 2,000), randomly selects that many training samples (seed=42 for reproducibility).
- If `max_val` is set (default: 500), splits the validation set into validation and test subsets.
- Returns three DataLoaders (train, val, test) with configurable batch size (default: 16).

---

## Training Pipeline

**File:** `train.py`

### Training Loop (`train_model`)

For each epoch:

1. **Forward Pass:** Feed a batch of images through the model to get predicted probability maps.
2. **Loss Computation:** Binary Cross-Entropy Loss (`BCELoss`) between predicted probabilities and ground truth masks. BCE is appropriate because each pixel is an independent binary classification.
3. **Backpropagation:** Compute gradients using `loss.backward()`.
4. **Weight Update:** Adam optimizer with learning rate 0.001 updates all model parameters. Adam is chosen for its adaptive learning rates per parameter, which helps with the varying gradient magnitudes across the network.
5. **Validation:** After each training epoch, the model is evaluated on the validation set (no gradient computation) to compute all metrics.

### Optimizer Choice: Adam

Adam (Adaptive Moment Estimation) maintains per-parameter learning rates using running averages of first and second moments of gradients. This makes it well-suited for:
- Networks with BatchNorm (varying gradient scales across layers)
- Binary segmentation tasks (class imbalance between oil and background pixels)
- CPU training where fast convergence is important

### Loss Function: Binary Cross-Entropy

BCE Loss is defined as: `L = -[y * log(p) + (1-y) * log(1-p)]`

where `y` is the ground truth (0 or 1) and `p` is the predicted probability. This is the standard loss for binary classification at the pixel level. The Sigmoid activation in each model ensures predictions are in [0, 1].

---

## Evaluation Metrics

All metrics are computed on the **test set** (held out from validation data):

| Metric | Formula | What It Measures |
|--------|---------|-----------------|
| **Accuracy** | (TP + TN) / Total Pixels | Overall pixel classification correctness |
| **IoU (Intersection over Union)** | TP / (TP + FP + FN) | Overlap between predicted and true oil regions. The primary metric for segmentation quality |
| **Dice Coefficient** | 2 * TP / (2*TP + FP + FN) | Similar to IoU but gives more weight to true positives. Equivalent to F1 score at pixel level |
| **Precision** | TP / (TP + FP) | Of all pixels predicted as oil, how many actually are |
| **Recall** | TP / (TP + FN) | Of all actual oil pixels, how many were detected |
| **F1 Score** | 2 * Precision * Recall / (Precision + Recall) | Harmonic mean of precision and recall |

Where:
- **TP (True Positive):** Pixel is oil and predicted as oil
- **FP (False Positive):** Pixel is background but predicted as oil
- **FN (False Negative):** Pixel is oil but predicted as background
- **TN (True Negative):** Pixel is background and predicted as background

**IoU** is the primary comparison metric because it strictly penalizes both false positives and false negatives, making it the most informative single metric for segmentation tasks.

---

## Results

Training was performed on CPU with 1,000 training images, 500 validation images, and 200 test images, all resized to 64x64 pixels. Each model was trained for 2 epochs with batch size 32.

| Model | Parameters | Test Accuracy | Test IoU | Test Dice | Test Precision | Test Recall | Training Time |
|-------|-----------|---------------|----------|-----------|----------------|-------------|---------------|
| CNN (U-Net) | 546,753 | 0.9087 | 0.7005 | 0.8239 | 0.8888 | 0.7679 | 75.7s |
| DeepLabV3+ | 16,602,529 | 0.8847 | 0.6563 | 0.7925 | 0.7928 | 0.7922 | 69.7s |
| Hybrid CNN-Transformer | 1,068,625 | **0.9139** | **0.7291** | **0.8434** | **0.8533** | **0.8336** | 70.9s |

**Best Model:** Hybrid CNN-Transformer (highest IoU: 0.7291)

### Key Observations

1. **Hybrid CNN-Transformer achieves the best performance** across all metrics despite having far fewer parameters than DeepLabV3+ (1.1M vs 16.6M). The global self-attention mechanism helps it capture long-range spatial patterns in oil spill imagery.

2. **CNN (U-Net) provides a strong baseline** with the fewest parameters (546K). Its high precision (0.8888) means it is conservative in predictions, preferring to avoid false alarms at the cost of missing some oil pixels (lower recall).

3. **DeepLabV3+ underperforms relative to its complexity.** With 16.6M parameters, it is the largest model but achieves the lowest IoU. This is likely due to insufficient training data and epochs for such a large model to converge, and the aggressive downsampling in its backbone (64x64 input becomes 2x2 before ASPP) losing too much spatial information at this small resolution.

4. **Training time is similar across models** (~70-76 seconds for 2 epochs), suggesting the bottleneck is data loading rather than model computation at this scale.

---

## Streamlit Application

**File:** `app.py`

The web application provides five interactive pages:

### 1. Project Overview
Displays the project background, dataset description, model summaries, and instructions for using the prediction feature.

### 2. Model Architectures
Three tabbed views (one per model) showing detailed architecture descriptions, layer configurations, parameter counts, and best validation IoU scores.

### 3. Training Results
For each model, displays:
- Summary metrics (Best Val IoU, Best Epoch, Parameters, Training Time)
- Interactive loss curves (training and validation loss over epochs)
- Validation metric curves (IoU, Dice, Accuracy over epochs)
- Test set metrics (Accuracy, IoU, Dice, Precision, Recall, F1)
- Sample prediction visualizations (input image, ground truth mask, predicted mask)

### 4. Model Comparison
- Interactive grouped bar chart (Plotly) comparing all metrics across models
- Sortable comparison table with all metrics
- Overlaid training loss curves for all models
- Overlaid validation IoU curves for all models
- Summary table of architectural differences

### 5. Predict Oil Spill
- File uploader supporting PNG, JPG, TIFF, BMP formats
- Model selector (defaults to the best-performing model)
- Single-model prediction: shows original image, probability heatmap, binary mask, and overlay visualization
- "Compare all models" mode: runs all three models on the same image side-by-side
- Oil spill percentage calculation for each prediction

---

## How to Run

This is a step-by-step guide to run the app on your own computer (Windows, macOS, or Linux) from the command line.

### 1. Prerequisites

- **Python 3.12 or newer** — check with `python --version` (on macOS/Linux you may need `python3 --version`).
- **git** — to download the code.
- An **internet connection** — the DeepLabV3+ model weights are downloaded from Google Drive the first time you run the app.

### 2. Get the code

```bash
git clone <repository-url>
cd Oil-Spill-Detection-In-Open-Water
```

### 3. Create and activate a virtual environment

Keeps the project's libraries separate from the rest of your system.

**Windows (PowerShell):**
```powershell
python -m venv venv
venv\Scripts\Activate.ps1
```

**Windows (Command Prompt / cmd):**
```cmd
python -m venv venv
venv\Scripts\activate.bat
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 4. Install the required libraries

```bash
pip install --upgrade pip
pip install streamlit torch torchvision pillow numpy pandas scipy matplotlib plotly gdown kagglehub starlette tornado
```

> **Tip (Linux only):** the default PyTorch package downloads a large GPU/CUDA build. For a smaller CPU-only install, run this line **first**, then the command above:
> ```bash
> pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
> ```

### 5. Run the web application

The repository already ships with trained model weights, so you can start the app right away — no training required:

```bash
streamlit run app.py
```

Then open the URL it prints (usually **http://localhost:8501**) in your browser.

The first time you open the app, DeepLabV3+ downloads its weights (~66 MB) from Google Drive into a temporary cache; this needs internet and takes a few seconds. CNN and the Hybrid model load instantly from `saved_models/`.

> Alternatively, `python serve.py` runs the app on port **5000** (this is the configuration used in production).

### 6. (Optional) Train the models yourself

You only need this if you want to **reproduce or change** the models — the app works fine with the included weights.

**Train all three models:**
```bash
python train.py
```
This downloads the datasets, trains CNN, DeepLabV3+ and the Hybrid model, then saves the weights to `saved_models/` and the metrics/plots to `results/`. CPU training is slow, so expect it to take a while.

**Kaggle credentials:** `train.py` pulls two of its datasets from Kaggle via `kagglehub`, which needs a free Kaggle API token. Create one at *kaggle.com → your profile → Settings → "Create New API Token"*, then set the credentials before training:
- **Windows (PowerShell):** `setx KAGGLE_USERNAME "your_username"` then `setx KAGGLE_KEY "your_key"` (reopen the terminal afterwards)
- **macOS / Linux:** `export KAGGLE_USERNAME="your_username"` then `export KAGGLE_KEY="your_key"`

**Train without a Kaggle account** (uses only the Google-Drive SAR dataset), one model at a time:
```bash
python train_single.py "CNN" 2                     # model name + number of epochs
python train_single.py "DeepLabV3+" 2
python train_single.py "Hybrid CNN-Transformer" 2
```

> **Note:** the app loads DeepLabV3+ from Google Drive rather than from `saved_models/`, so retraining it locally won't change what the app uses unless you re-upload the new weights to Drive and update the link in `app.py`.

---

## Dependencies

- **PyTorch** - Deep learning framework for model definition, training, and inference
- **Streamlit** - Web application framework for the interactive UI
- **Pillow (PIL)** - Image loading and preprocessing
- **NumPy** - Numerical operations on arrays and tensors
- **Matplotlib** - Training curve plots and prediction visualizations
- **Plotly** - Interactive comparison charts in the web app
- **gdown** - Download dataset from Google Drive
- **torchvision** - Image transforms and utilities

# Oil Spill Detection Using Satellite Images

## Overview
A deep learning application for identifying oil spills in SAR (Synthetic Aperture Radar) satellite images using semantic segmentation. Three models are trained and compared: CNN (U-Net style), DeepLabV3+, and Hybrid CNN-Transformer.

## Project Structure
- `app.py` - Main Streamlit application (runs on port 5000)
- `models.py` - Three model architectures (SegmentationCNN, DeepLabV3Plus, HybridCNNTransformer), 3-channel RGB input
- `dataset.py` - Dataset download from Google Drive and PyTorch Dataset class
- `train.py` - Training pipeline with metrics and comparison
- `train_single.py` - Script for training individual models within timeout constraints
- `data/` - Dataset (images/train, images/val, masks/train, masks/val from Google Drive)
- `saved_models/` - Trained model weights (.pth files)
- `results/` - Training results (JSON, plots, sample predictions)

## Technical Details
- **Framework:** PyTorch (CPU)
- **Input size:** 64x64 RGB images
- **Datasets (combined, 3 sources):**
  - Google Drive Deep-SAR Oil Spill (SOS): 6,455 train + 1,615 val Sentinel-1 SAR
  - Kaggle `sanikakulk/oil-spill` via `kagglehub`: 1,002 train + 110 test aerial images
  - Kaggle `youssefahmedd03/oil-spill` via `kagglehub`: 9,374 train + 181 val + 56 test UAV/drone images (YOLO-segmentation polygon labels rasterized to binary masks by `UAVOilSpillDataset`)
  - Subsampled to 2,500 train / 600 val / 166 test. **Splits are kept source-clean:** train = gd_train + kg_train + uav_train, val = gd_val + uav_valid, test = kg_test + uav_test (no random mixing across official partitions).
- **Task:** Binary semantic segmentation (oil vs background); any non-zero mask pixel = oil
- **Models:** CNN (546K params), DeepLabV3+ (16.6M params), Hybrid CNN-Transformer (1.1M params)
- **Best model (clean splits, 3-dataset corpus, 10 epochs + BCE+Dice loss + Cosine LR + train-only flip/rot aug + best-checkpoint restore):** Hybrid CNN-Transformer (Test IoU 0.448, Dice 0.619, Acc 0.831, Prec 0.565, Rec 0.685). DeepLabV3+ 0.419 / 0.590 / 0.816. CNN 0.415 / 0.587 / 0.807. Training deep-copies model state at every val-IoU improvement and restores it before saving so we never persist an overfit final epoch.
- **Results format:** results/results.json uses flat schema (train_losses, val_ious at top level, no training_history wrapper)

## Running
- App: `streamlit run app.py --server.port 5000`
- Training all: `python train.py`
- Training single (Google Drive only): `python train_single.py "CNN" 2`
- Training single (combined): `python train_single.py "CNN" 2 combined`

## Recent Changes
- May 2026 (v1.2.0): Real-world ops features (all free). `extract_image_metadata()` reads EXIF GPS (DMS→decimal with rational/IFDRational/bytes-ref handling), DateTimeOriginal, camera make/model and GPSAltitude (signed via GPSAltitudeRef); Predict page shows a metadata card with Google Maps link and an embedded `st.map`. After any non-CLEAN detection a **Report this spill** panel surfaces direct hotlines for NOAA/USCG, EMSA, MCA, AMSA, CCG and ITOPF. Every analysis (single + compare-all) is recorded in a session-scoped scan history (capped 25); new **Scan History** page shows a global detections map, sortable table and one-click CSV export. `SEVERITY_RANK` lets compare-all pick the worst-case severity for the hotline panel. SEO meta description + /robots.txt + /sitemap.xml served at root via Tornado monkey-patch in `serve.py`.
- May 2026 (v1.1.0): Production-grade polish for public release — robust `preprocess_image` with EXIF orientation, 20 MB size cap, 4096 px max dim and 50 MP decompression-bomb guard; `predict()` helper with 4× test-time augmentation (h/v/both flip average) toggleable from the UI; compare-all view now uses the same yellow-contour cleanup as single view with consistent severity %; new **About & Limitations** page (methodology, datasets, responsible-use disclaimer, citation); sidebar navigation keyed for programmatic page jumps; "Research preview — not for emergency response" disclaimer in sidebar + footer; per-inference latency shown on results card.
- May 2026: Added 3rd dataset (Kaggle `youssefahmedd03/oil-spill` UAV/drone via `kagglehub`) with YOLO-polygon → mask rasterization; `get_combined_data_loaders` now merges 3 sources; all 3 models retrained on combined corpus
- May 2026: Major UI redesign as "SpillScan AI" — dark themed hero sections, severity scoring (CLEAN/LOW/MODERATE/HIGH/SEVERE), in-browser phone camera capture (`st.camera_input`), detection sensitivity slider, downloadable PNG report overlay, modernized overview & predict pages
- May 2026: Added Kaggle `sanikakulk/oil-spill` dataset via `kagglehub`; new `get_combined_data_loaders` merges both sources; all 3 models retrained on combined data
- Feb 2026: Switched to real SAR dataset from Google Drive (RGB, 256x256)
- Feb 2026: Updated models for 3-channel RGB input
- Feb 2026: Initial build with 3 models, training pipeline, and Streamlit app
