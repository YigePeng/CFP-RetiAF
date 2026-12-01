# Prediction of Incident Atrial Fibrillation from Retinal Fundus Images Using a Multimodal Foundation Model

This repository contains the minimum publication code for training, inference, evaluation, and figure drawing for the proposed biomarkers:

- `RetiAF`: retinal fundus photograph model
- `Hybrid_RetiAF`: retinal fundus photograph plus CHADSVAS clinical score model

The code is adapted from the RETFound fine-tuning workflow used in the study. See [Releases](https://github.com/YigePeng/CFP-RetiAF/releases) for the trained checkpoints.

## Repository Structure

```text
.
  train.py                    # Fine-tune RetiAF or Hybrid_RetiAF
  infer.py                    # Generate per-image prediction scores
  figures/draw_figures.py     # Draw ROC, PR, and calibration figures
  src/
    data.py                   # Image and clinical-feature loading
    metrics.py                # Binary classification metrics
    modeling.py               # Model creation and checkpoint loading
    models_vit.py             # RETFound ViT-L/16 and fused clinical model
    plotting.py               # Shared plotting utilities
  examples/
    clinical_schema.csv
    predictions_schema.csv
  checkpoints/
    README.md
```

## Installation

The repository dependency file used by the original code specifies PyTorch `1.8.1+cu111`, torchvision `0.9.1+cu111`, and `timm==0.3.2`. The exact Python version used for every training run was not stored in this release package; use a Python version supported by your selected PyTorch build, or reproduce the original stack with a Python 3.8/3.9 environment.

```bash
conda create -n retiaf python=3.8 -y
conda activate retiaf
pip install -r requirements.txt
```

Install the CUDA-specific PyTorch wheel appropriate for your system if the generic command does not match your GPU environment.

## Data Layout

Training and labelled evaluation data should use ImageFolder-style class folders:

```text
data/
  train/
    class_0/
      image001.png
    class_1/
      image002.png
  val/
    class_0/
    class_1/
  test/
    class_0/
    class_1/
```

`class_0` means no incident AF and `class_1` means incident AF.

For `Hybrid_RetiAF`, provide a CSV with image identifiers and CHADSVAS:

```csv
image_name,CHADSVAS
image001.png,1
image002.png,3
```

Accepted identifier columns include `image_name`, `Patient`, `patient_id`, `filename`, `file_name`, and `eid`.

If a CHADSVAS column is absent, the code can calculate the score from age, sex/female indicator, heart failure, hypertension, prior stroke/TIA/thromboembolism, diabetes, and peripheral arterial disease. The model receives the resulting score as one clinical input. Missing binary values are treated as `0`, and missing age is mean-imputed within the supplied CSV.

## Training

New training runs use a 10-epoch linear warm-up from zero to `6.25e-5` and select the checkpoint with the lowest validation loss. Use `--eval-only --resume` to evaluate a saved checkpoint.

Fine-tune the image-only model from RETFound CFP weights:

```bash
python train.py \
  --data-dir /path/to/data \
  --output-dir runs/retiaf \
  --model retiaf \
  --pretrained checkpoints/RETFound_cfp_weights.pth \
  --epochs 100 \
  --batch-size 16 \
  --lr 6.25e-5 \
  --warmup-epochs 10 \
  --weight-decay 0.01 \
  --input-size 224 \
  --device cuda
```

Fine-tune the hybrid model:

```bash
python train.py \
  --data-dir /path/to/data \
  --clinical-csv /path/to/clinical.csv \
  --output-dir runs/hybrid_retiaf \
  --model hybrid_retiaf \
  --pretrained checkpoints/RETFound_cfp_weights.pth \
  --epochs 100 \
  --batch-size 16 \
  --lr 6.25e-5 \
  --warmup-epochs 10 \
  --weight-decay 0.01 \
  --input-size 224 \
  --device cuda
```

Outputs include:

- `checkpoint-best.pth`
- `training_log.csv`
- `val_predictions_latest.csv`
- `test_predictions.csv`
- `metrics_test.json`

## Inference

For labelled data, folders can remain in `class_0` and `class_1`. For unlabelled data, a single folder of images is also accepted:

```text
unlabelled_images/
  image001.png
  image002.png
```

Generate both biomarkers:

```bash
python infer.py \
  --input-dir /path/to/images_or_imagefolder_dataset \
  --clinical-csv /path/to/clinical.csv \
  --retiaf-checkpoint checkpoints/retiaf_checkpoint-best.pth \
  --hybrid-checkpoint checkpoints/hybrid_retiaf_checkpoint-best.pth \
  --output-dir results/inference \
  --batch-size 16 \
  --device cuda
```

For unlabelled data, `individual_predictions.csv` contains per-image scores for downstream linkage. AUROC, accuracy, sensitivity, specificity, and PPV are only calculated when labels are available for all images and both classes are present.

## Figure Drawing

Draw ROC, precision-recall, calibration figures, and a metrics table from a labelled prediction CSV:

```bash
python figures/draw_figures.py \
  --predictions results/inference/individual_predictions.csv \
  --output-dir results/figures \
  --label-column gt_I48 \
  --score-columns RetiAF_Score Hybrid_RetiAF_Score
```

Outputs include:

- `roc_curves.png` and `.svg`
- `precision_recall_curves.png` and `.svg`
- `calibration.png` and `.svg`
- `figure_metrics.csv`
- `figure_metrics.json`

## Image Preprocessing

Evaluation preprocessing follows the project setting:

```text
Bicubic resize to 256 -> center crop to 224 -> ImageNet normalization
```

The training transform uses ImageNet-style augmentation from `timm`.

## Checkpoints

Place pretrained and trained checkpoints under `checkpoints/` or pass absolute paths. Large checkpoint files are ignored by git by default.
