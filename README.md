# Knee Osteoarthritis Severity Grading — Multi-Architecture Ensemble with CBAM + LIME

Automated classification of knee X-rays into Kellgren-Lawrence (KL) osteoarthritis severity grades (0–4), using two independently trained architectures — a custom CNN and a pretrained ResNet50 — both incorporating CBAM attention, combined into a cross-architecture ensemble. Explainability is provided via LIME and CBAM's own attention maps.

## Results

Three configurations were evaluated on a held-out test set (with test-time augmentation):

| Configuration | Accuracy | Precision | Recall | F1 | G-Mean | QWK | MAE |
|---|---|---|---|---|---|---|---|
| Custom Hybrid (Top-3 folds) | 66.55% | 69.93% | 68.88% | 69.24% | 79.17% | 0.8420 | 0.3696 |
| ResNet50 + CBAM (5-fold ensemble) | 65.94% | 69.90% | 68.09% | 68.70% | 78.67% | 0.8340 | 0.3792 |
| **Cross-architecture ensemble (final)** | **67.03%** | **70.39%** | 68.45% | 69.17% | 78.99% | **0.8432** | **0.3641** |

**Final model: the cross-architecture ensemble** — combining the custom Hybrid model's best 3 folds with all 5 ResNet50+CBAM folds — achieves the best accuracy, precision, QWK, and MAE of any configuration tested, confirming that two structurally different architectures produce more complementary errors than ensembling folds of a single architecture alone.

**QWK of 0.84** ("almost perfect" ordinal agreement) and **MAE of 0.36** indicate that even when the model is wrong, it is typically off by less than half a KL grade — errors cluster between adjacent grades rather than spanning the full severity range.

**Known limitation:** KL grade 1 ("Doubtful") remains the hardest class to classify across all configurations, consistent with its well-documented ambiguity in clinical practice — even expert radiologists show the lowest inter-rater agreement at this specific grade boundary.

## Architectures

### 1. Custom Hybrid CNN (`hybrid_knee_oa_model.py`)
Trained entirely from scratch (no ImageNet pretraining), ~1.97M parameters:
```
Input (224x224x3)
    -> Deep stem (3x stacked 3x3 conv)
    -> 4x Hybrid Residual Block:
         Inception module (1x1/3x3/5x5/pool branches, multi-scale features)
         -> CBAM attention (channel -> spatial)
         -> Residual connection
    -> Global Average Pool -> FC(512->256) -> FC(256->5)
```

### 2. ResNet50 + CBAM (`resnet_cbam_model.py`)
ImageNet-pretrained ResNet50 backbone with CBAM inserted after each residual stage (channel progression 256→512→1024→2048), stem and layer1 frozen, remaining layers fine-tuned with differential learning rates.

Both architectures share the same CBAM design, letting `hybrid_knee_oa_model.py`'s `CBAMAttentionExtractor` work with either model interchangeably for explainability.


## Dataset

Trained on the [Knee Osteoarthritis Dataset with Severity](https://www.kaggle.com/datasets/shashwatwork/knee-osteoarthritis-dataset-with-severity) (Kaggle):

```
dataset/
├── train/  {0,1,2,3,4}/  *.png
├── val/    {0,1,2,3,4}/  *.png
└── test/   {0,1,2,3,4}/  *.png
```

Grades: `0` = Normal, `1` = Doubtful, `2` = Mild, `3` = Moderate, `4` = Severe.

## Usage

**1. Train the custom Hybrid model**
Open `knee_model.ipynb`, set the dataset path, run all cells. Produces `fold_1_hybrid.pth` … `fold_5_hybrid.pth`.

**2. Train ResNet50 + CBAM**
Open `resnet_cbam.ipynb` , set the dataset path, run all cells. Produces `fold_1_resnet50_cbam.pth` … `fold_5_resnet50_cbam.pth`.

**3. Build the final cross-architecture ensemble**
Once both sets of checkpoints exist in the same folder:
```bash
python cross_architecture_ensemble.py
```
Evaluates the custom model alone, ResNet50+CBAM alone, and the combined cross-architecture ensemble — the last of these is the final reported result.

**4. Explainability (LIME + CBAM)**

For the custom Hybrid model:
```python
from hybrid_knee_oa_model import run_explanation

run_explanation(
    image_path="path/to/xray.png",
    checkpoint="fold_1_hybrid.pth",
    num_samples=1000,
    attn_stage="stage4",
    save_path="explanation_output.png",
)
```

For ResNet50+CBAM, `run_explanation()` does not apply (it's hardcoded to build a Hybrid model internally) — use the manual pattern instead, shown in Section 7 of `train_resnet50_cbam.ipynb`: build a `ResNet50CBAM`, load its checkpoint, wrap it with `CBAMAttentionExtractor` from `hybrid_knee_oa_model.py` (which works with either architecture), and call `explain_with_lime()` / `visualize()` directly with `attn_stage="cbam4"`.

Either way, this produces a side-by-side figure: original image, LIME's model-agnostic explanation, and CBAM's own attention heatmap — letting you check whether two independent explanation methods agree on what the model is focusing on.

## Training details (both architectures)

- **Loss:** Focal Loss (γ=1.5) with label smoothing (0.1)
- **Class imbalance handling:** `WeightedRandomSampler` (inverse class-frequency)
- **Optimizer:** AdamW with warmup → cosine annealing schedule
- **Validation:** 5-fold stratified cross-validation, early stopping on macro F1
- **Inference:** ensemble + horizontal-flip test-time augmentation (TTA)

### Notable findings during development

- Combining `WeightedRandomSampler` **and** loss-level class weighting simultaneously caused unstable, non-monotonic training — resolved by using sampler-level balancing only.
- Ensembling all 5 folds of a single architecture underperformed a **selective** ensemble of only the strongest folds — same-architecture folds share too much training data for full ensemble diversity.
- **Cross-architecture ensembling (this project's key finding) outperformed same-architecture ensembling** — combining the custom Hybrid model with ResNet50+CBAM produced more diverse, complementary errors than combining folds within either model alone.
- Mixup augmentation, aggressive minority-class rebalancing, CLAHE preprocessing, and CORAL ordinal regression were each tested and did not improve on the baseline within the available training budget — documented as negative results informing the final configuration.

## Limitations / Future Work

- Both architectures converge to a similar accuracy ceiling (~65-67%) regardless of parameter count or pretraining, suggesting the current public dataset itself — not model capacity — may be the limiting factor.
- No patient-level validation split (dataset does not provide usable patient identifiers); results reflect image-level cross-validation.
- Grade-1 classification remains the primary source of error across every configuration tested.
- External validation on an independent cohort would be required before any clinical relevance could be claimed.

## References

- He et al., 2016 — Deep Residual Learning for Image Recognition (ResNet)
- Szegedy et al., 2015 — Going Deeper with Convolutions (Inception)
- Woo et al., 2018 — CBAM: Convolutional Block Attention Module
- Lin et al., 2017 — Focal Loss for Dense Object Detection
- Ribeiro, Singh, Guestrin, 2016 — "Why Should I Trust You?": Explaining the Predictions of Any Classifier (LIME)
- Kellgren & Lawrence, 1957 — Radiological Assessment of Osteo-Arthrosis

[dd your license here, e.g. MIT]
