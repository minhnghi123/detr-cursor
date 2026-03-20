# DETR-VSL: Vietnamese Sign Language Recognition

> A research-grade Vietnamese Sign Language (VSL) recognition system using **DETR** (DEtection TRansformer) with three backbone comparisons: **ResNet-50**, **MobileNetV3-Large**, and **EfficientNet-B4**.

---

## 📁 Project Structure

```
detr-cursor/
├── pyproject.toml              # uv project manifest
├── .python-version             # Pin Python 3.11
├── configs/
│   ├── base.yaml               # Shared hyperparameters
│   ├── resnet50.yaml           # ResNet-50 overrides
│   ├── mobilenetv3.yaml        # MobileNetV3-Large overrides
│   └── efficientnet_b4.yaml    # EfficientNet-B4 overrides
├── Dataset/
│   ├── Videos/                 # .mp4 sign language clips
│   └── Labels/label.csv        # ID, VIDEO, LABEL mapping
├── scripts/
│   ├── preprocess_dataset.py   # Extract & cache frames
│   ├── train.py                # Training entry point
│   ├── evaluate.py             # Test-set evaluation
│   ├── predict.py              # Single-video prediction
│   ├── compare_backbones.py    # Backbone benchmark report
│   └── realtime.py             # Live webcam recognition
├── src/vsl/
│   ├── data/                   # Dataset, transforms, datamodule
│   ├── models/
│   │   ├── backbones/          # ResNet, MobileNet, EfficientNet wrappers
│   │   ├── transformer/        # Encoder, Decoder, Positional Encodings
│   │   ├── heads/              # Classification head
│   │   └── detr_vsl.py         # Main end-to-end model
│   ├── training/               # Trainer, losses, metrics, optimizer, callbacks
│   ├── evaluation/             # Evaluator, backbone comparison
│   └── inference/              # Predictor, realtime, postprocessing
└── tests/                      # Unit tests
```

---

## 🚀 Quick Start

### 1. Install `uv`

```powershell
# Windows
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"
```

### 2. Setup Environment

```bash
# From project root (detr-cursor/)
uv sync                     # Creates .venv, installs all dependencies
uv sync --extra dev         # Also install dev/test tools
```

### 3. Pre-process Dataset (Recommended)

```bash
uv run python scripts/preprocess_dataset.py
```

Extracts frames from all `~700` videos and caches them to `cache/frames/`. Subsequent training runs load from cache instead of re-decoding videos, greatly speeding up data loading.

---

## 🏋️ Training

### Train with ResNet-50 backbone

```bash
uv run python scripts/train.py --config configs/resnet50.yaml
```

### Train with MobileNetV3-Large

```bash
uv run python scripts/train.py --config configs/mobilenetv3.yaml
```

### Train with EfficientNet-B4

```bash
uv run python scripts/train.py --config configs/efficientnet_b4.yaml
```

### Override config parameters at runtime

```bash
uv run python scripts/train.py \
    --config configs/resnet50.yaml \
    training.epochs=50 \
    data.batch_size=4 \
    training.optimizer.lr=5e-5
```

### Outputs

Training artifacts are saved to `outputs/<backbone>/`:
```
outputs/resnet50/
├── checkpoints/
│   ├── epoch_0012_val_top1_acc_0.7543.pth
│   └── best.pth            ← symlink to best checkpoint
├── label_encoder.json       ← Vietnamese label ↔ index mapping
└── tensorboard/             ← TensorBoard logs
```

---

## 📊 Evaluation

```bash
uv run python scripts/evaluate.py \
    --config configs/resnet50.yaml \
    --checkpoint outputs/resnet50/checkpoints/best.pth \
    --encoder outputs/resnet50/label_encoder.json
```

**Output:**
```
── Test Results ──────────────────────────
  loss            0.8432
  top1_acc        0.7850
  top5_acc        0.9340
─────────────────────────────────────────
```

---

## 🔬 Backbone Comparison

After training all three backbones, run the comparison benchmark:

```bash
uv run python scripts/compare_backbones.py \
    --resnet-ckpt       outputs/resnet50/checkpoints/best.pth \
    --mobilenet-ckpt    outputs/mobilenetv3/checkpoints/best.pth \
    --efficientnet-ckpt outputs/efficientnet_b4/checkpoints/best.pth \
    --encoder           outputs/resnet50/label_encoder.json \
    --output-dir        outputs/comparison
```

Generates:
- `outputs/comparison/comparison_report.csv` — numerical results
- `outputs/comparison/comparison_report.png` — bar charts

**Expected comparison axes:**

| Backbone | Top-1 Acc | FPS | Params | Size |
|----------|-----------|-----|--------|------|
| ResNet-50 | ~78% | ~45 | 42M | 161MB |
| MobileNetV3-L | ~74% | ~90 | 5.4M | 21MB |
| EfficientNet-B4 | ~81% | ~30 | 17M | 65MB |

> Numbers are illustrative. Actual results depend on training duration and hardware.

---

## 🎯 Single-Video Prediction

```bash
uv run python scripts/predict.py \
    --video Dataset/Videos/D0001N.mp4 \
    --config configs/resnet50.yaml \
    --checkpoint outputs/resnet50/checkpoints/best.pth \
    --encoder outputs/resnet50/label_encoder.json
```

**Output:**
```
── Prediction ────────────────────────────
  Video      : D0001N.mp4
  Label      : địa chỉ
  Confidence : 0.9124  ✅

  Top-5:
    1. địa chỉ                               0.9124
    2. tỉnh                                  0.0412
    3. nhân viên                             0.0231
    4. tiếp tân                              0.0089
    5. hấp dẫn                               0.0044
─────────────────────────────────────────
```

---

## 📷 Real-Time Webcam Recognition

```bash
uv run python scripts/realtime.py \
    --config configs/resnet50.yaml \
    --checkpoint outputs/resnet50/checkpoints/best.pth \
    --encoder outputs/resnet50/label_encoder.json \
    --camera 0 \
    --smoothing 5
```

- Shows webcam feed with prediction overlay
- Temporal majority-vote smoothing over last 5 predictions
- Press **`q`** to quit

---

## 🧪 Running Tests

```bash
# Run all tests
uv run pytest tests/ -v

# Run with coverage report
uv run pytest tests/ --cov=src/vsl --cov-report=term-missing

# Quick smoke (specific file)
uv run pytest tests/test_model.py -v
```

---

## ⚙️ Configuration Reference

All hyperparameters live in `configs/base.yaml`. Key sections:

| Key | Default | Description |
|-----|---------|-------------|
| `data.n_frames` | `16` | Temporal frames sampled per clip |
| `data.img_size` | `224` | Spatial size (H=W) |
| `data.batch_size` | `8` | Training batch size |
| `model.backbone` | `resnet50` | Backbone name |
| `model.transformer.d_model` | `256` | Transformer hidden dim |
| `model.transformer.nhead` | `8` | Attention heads |
| `model.transformer.num_encoder_layers` | `6` | Encoder depth |
| `training.epochs` | `100` | Max training epochs |
| `training.optimizer.lr` | `1e-4` | Base learning rate |
| `training.patience` | `15` | Early stopping patience |
| `training.mixed_precision` | `true` | Enable AMP (CUDA only) |
| `inference.confidence_threshold` | `0.5` | Min confidence to accept prediction |

---

## 🏗️ Architecture Overview

```
Input Clip (B, T, C, H, W)
        │
   ┌────▼────┐
   │Backbone │  ResNet-50 / MobileNetV3-L / EfficientNet-B4
   └────┬────┘  Output: (B*T, C_bb, H', W')
        │
   ┌────▼────┐
   │ 1×1 Conv│  Channel projection: C_bb → d_model (256)
   └────┬────┘
        │
   ┌────▼─────────┐
   │  Positional  │  2D Spatial sine-cos PE + 1D Temporal PE
   │  Encoding    │
   └────┬─────────┘
        │ Flatten + reshape → (B, T×H'×W', d_model)
   ┌────▼────┐
   │Transformer│  6-layer self-attention encoder
   │ Encoder  │
   └────┬────┘
        │
   ┌────▼────┐
   │Transformer│  6-layer cross-attention decoder
   │ Decoder  │  Learnable sign query (Q=1) attends to encoder
   └────┬────┘
        │
   ┌────▼────┐
   │  Linear │  d_model → num_classes
   │  Head   │
   └────┬────┘
        │
   logits (B, num_classes)
```

---

## 📊 Dataset

- **~700 video clips** from the Vietnamese Sign Language corpus
- **~900+ unique sign classes** covering vocabulary, alphabet (a–z + diacritics), numbers, place names, and common phrases
- **Naming convention:** `{ID}B/N/T.mp4` = same sign by signer from Bắc / Nam / Trung region
- **Split strategy:** Regional variants (B/N/T) of the same sign ID are **always placed in the same split** to prevent data leakage (70% train / 15% val / 15% test at sign-ID level)

---

## 📋 Development Commands

```bash
# Lint + format check
uv run ruff check src/

# Type checking
uv run mypy src/

# TensorBoard
uv run tensorboard --logdir outputs/resnet50/tensorboard
```
