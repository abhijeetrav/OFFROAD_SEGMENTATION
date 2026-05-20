# 🏜️ Offroad Semantic Scene Segmentation

**Pixel-level understanding of desert terrain using synthetic data and deep learning**

---

## Project Structure

```
offroad_segmentation/
├── data/
│   ├── train/
│   │   ├── images/     ← Training images (.jpg / .png)
│   │   └── masks/      ← Single-channel segmentation masks (.png)
│   ├── val/
│   │   ├── images/
│   │   └── masks/
│   └── test/
│       └── images/     ← Test images (no masks)
├── src/
│   ├── config.py       ← All hyperparameters & class definitions
│   ├── dataset.py      ← PyTorch Dataset + augmentation
│   ├── model.py        ← UNet & DeepLabV3+ architectures
│   ├── losses.py       ← CrossEntropy + Dice combined loss
│   ├── metrics.py      ← mIoU, pixel accuracy, confusion matrix
│   ├── train.py        ← Training loop with LR scheduling
│   ├── evaluate.py     ← Val/test evaluation + visualisation
│   ├── infer.py        ← Single-image / folder inference
│   └── explore.py      ← Dataset statistics & sample plots
├── outputs/
│   ├── checkpoints/    ← Saved model weights
│   ├── logs/           ← training_curves.png, eval_val.txt
│   └── predictions/    ← Coloured segmentation outputs
├── report/
│   └── generate_report.js  ← Generates the Word report
└── requirements.txt
```

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Configure classes in src/config.py  ← IMPORTANT

# 3. Explore your dataset
python src/explore.py

# 4. Train
python src/train.py --model deeplabv3plus --epochs 50

# 5. Evaluate
python src/evaluate.py --split val

# 6. Run inference on a new image
python src/infer.py --input path/to/image.jpg
```

---

## Configuration

Edit `src/config.py` before training:

- `CLASSES` — map pixel value → class name (must match your mask files)
- `PALETTE` — RGB colour for each class (for visualisation)
- `NUM_CLASSES` — auto-derived from CLASSES
- `BATCH_SIZE`, `EPOCHS`, `LR` — training hyperparameters
- `MODEL_NAME` — `"deeplabv3plus"` or `"unet"`
- `ENCODER` — backbone, e.g. `"resnet50"`, `"resnet101"`, `"efficientnet-b4"`

---

## Classes (Default)

| ID | Name       | Colour     |
|----|------------|------------|
| 0  | background | Black      |
| 1  | sky        | Sky Blue   |
| 2  | ground     | Brown      |
| 3  | sand       | Tan        |
| 4  | rock       | Grey       |
| 5  | dry_grass  | Wheat      |
| 6  | tree       | Forest Green |
| 7  | shrub      | Olive      |
| 8  | vehicle    | Red        |
| 9  | obstacle   | Orange     |
| 10 | water      | Royal Blue |

---

## Key Files

| File | Purpose |
|------|---------|
| `config.py` | Central config — edit this first |
| `train.py` | Run to train the model |
| `evaluate.py` | Computes mIoU + saves prediction images |
| `infer.py` | Segment any new image |
| `explore.py` | Understand your dataset before training |

---

## Tips for Higher mIoU

1. **Class weights** — add `class_weights` to `CombinedLoss` (inverse frequency)
2. **Larger backbone** — switch `ENCODER = "resnet101"` in config
3. **More epochs** — set `EPOCHS = 100` with early stopping
4. **Larger resolution** — `IMG_SIZE = (768, 768)` if GPU allows
5. **TTA** — flip/rotate at test time and average predictions
# OFFROAD_segmentation
# OFFROAD_segmentation
