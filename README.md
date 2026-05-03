# Pokemon Image Classification Project

This project is a CNN-based image classification system for Pokémon images.  
The main goal is to compare a simple baseline CNN with progressively improved models and analyze how each modification affects performance, overfitting, and generalization.

## 1. Project Goal

The purpose of this project is to build and evaluate multiple image classification models for Pokémon recognition.

This project starts from a simple custom CNN baseline and then improves it step by step using:
- Batch Normalization
- Dropout
- Global Average Pooling
- Data Augmentation
- AdamW
- Learning Rate Scheduler
- Label Smoothing
- Transfer Learning with pretrained ResNet18

The final objective is not only to achieve better test accuracy, but also to understand which design choices actually improve model performance.

---

## 2. Dataset

This project uses the **Pokemon Classification** dataset from Kaggle.

- Dataset handle: `lantian773030/pokemonclassification`
- Task: multi-class image classification
- Number of classes: 150

The dataset is organized by class folders, where each folder name is used as the class label.

Example structure:

```text
PokemonData/
├─ Bulbasaur/
│  ├─ img1.png
│  ├─ img2.png
├─ Pikachu/
│  ├─ img1.png
│  ├─ img2.png
└─ ...
```

### Data Split
The dataset is split using stratified sampling:
- Train: 70%
- Validation: 15%
- Test: 15%

---

## 3. Project Structure

```text
project/
├─ models/
│  ├─ __init__.py
│  ├─ m0.py
│  ├─ m1.py
│  ├─ m2.py
│  ├─ m3.py
│  ├─ m4.py
│  ├─ m5.py
│  ├─ m6.py
│  ├─ m7.py
│  └─ m8.py
├─ core/
│  ├─ __init__.py
│  ├─ utils.py
│  ├─ metrics.py
│  ├─ plots.py
│  ├─ engine.py
│  └─ data.py
├─ runs/
├─ train_model.py
├─ run_all.ps1
├─ requirements.txt
└─ README.md
```

### Folder Description

- `models/`: model definitions for each experiment
- `core/`: shared code for training, evaluation, plotting, and dataset handling
- `runs/`: saved outputs for each experiment
- `train_model.py`: main script for training and evaluation
- `run_all.ps1`: PowerShell script to run all experiments
- `requirements.txt`: required Python packages

---

## 4. Model Overview

### M0 — Baseline CNN
A simple custom CNN with convolution, ReLU, max pooling, and fully connected layers.

### M1 — M0 + BatchNorm
Adds Batch Normalization after convolution layers.

### M2 — M1 + Dropout
Adds Dropout to reduce overfitting.

### M3 — M2 + Global Average Pooling
Uses GAP to reduce model complexity and improve generalization.

### M4 — M3 + Data Augmentation
Uses the same backbone as M3, but applies data augmentation during training.

### M5 — M4 + AdamW
Changes the optimizer from Adam to AdamW and applies weight decay.

### M6 — M5 + Scheduler
Adds a learning rate scheduler.

### M7 — M6 + Label Smoothing
Adds label smoothing in the loss function.

### M8 — Pretrained ResNet18
Uses transfer learning with pretrained ResNet18 as the final improved model.

---

## 5. Environment Setup

### 5.1 Create Virtual Environment

```powershell
python -m venv .venv
```

### 5.2 Activate Virtual Environment (PowerShell)

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
& ".\.venv\Scripts\Activate.ps1"
```

### 5.3 Install Dependencies

```powershell
python -m pip install -r requirements.txt
```

---

## 6. Dataset Setup

### Option 1: Use Existing Local Dataset

If the dataset already exists on your machine:

```powershell
python train_model.py --model_name M0 --data_dir "C:\path\to\PokemonData"
```

### Option 2: Automatically Download Dataset

If the dataset does not exist locally:

```powershell
python train_model.py --model_name M0 --download_data
```

### Note
Automatic download uses KaggleHub, so Kaggle authentication may be required depending on your environment.

---

## 7. Training Instructions

### Train a Single Model

#### M0
```powershell
python train_model.py --model_name M0 --data_dir "C:\path\to\PokemonData"
```

#### M1
```powershell
python train_model.py --model_name M1 --data_dir "C:\path\to\PokemonData"
```

#### M2
```powershell
python train_model.py --model_name M2 --dropout_p 0.3 --data_dir "C:\path\to\PokemonData"
```

#### M3
```powershell
python train_model.py --model_name M3 --dropout_p 0.3 --data_dir "C:\path\to\PokemonData"
```

#### M4
```powershell
python train_model.py --model_name M4 --dropout_p 0.3 --data_dir "C:\path\to\PokemonData"
```

#### M5
```powershell
python train_model.py --model_name M5 --dropout_p 0.3 --weight_decay 1e-4 --data_dir "C:\path\to\PokemonData"
```

#### M6
```powershell
python train_model.py --model_name M6 --dropout_p 0.3 --weight_decay 1e-4 --data_dir "C:\path\to\PokemonData"
```

#### M7
```powershell
python train_model.py --model_name M7 --dropout_p 0.3 --weight_decay 1e-4 --label_smoothing 0.1 --data_dir "C:\path\to\PokemonData"
```

#### M8
```powershell
python train_model.py --model_name M8 --image_size 224 --weight_decay 1e-4 --label_smoothing 0.1 --data_dir "C:\path\to\PokemonData"
```

---

## 8. Run All Experiments

To run all experiments from M0 to M8:

```powershell
.\run_all.ps1 -DataDir "C:\path\to\PokemonData"
```

Example with optional settings:

```powershell
.\run_all.ps1 `
  -DataDir "C:\path\to\PokemonData" `
  -BatchSize 32 `
  -Epochs 20 `
  -DropoutP 0.3 `
  -WeightDecay 0.0001 `
  -LabelSmoothing 0.1
```

Optional flags:
- `-SkipM8`
- `-FreezeBackbone`
- `-NoPretrained`

---

## 9. Output Files

Each experiment saves outputs under:

```text
runs/M0/
runs/M1/
runs/M2/
...
runs/M8/
```

Each run directory contains:

- `config.json` — experiment configuration
- `epoch_log.csv` — epoch-wise training log
- `best.pt` — best model weights based on validation accuracy
- `last.pt` — final epoch weights
- `results.json` — final summary results
- `classification_report.txt` — class-wise precision, recall, and F1-score
- `confusion_matrix.png` — confusion matrix image
- `loss_curve.png` — training and validation loss curve
- `accuracy_curve.png` — training and validation accuracy curve
- `test_predictions.csv` — per-image predictions on the test set

---

## 10. Evaluation

This project evaluates models using:

- training loss
- validation loss
- training accuracy
- validation accuracy
- final test accuracy
- confusion matrix
- class-wise precision / recall / F1-score
- prediction logs for error analysis

The main analysis focuses on:
- whether each modification improves generalization
- whether overfitting is reduced
- how much gain is obtained from stronger architectures and training strategies

---

## 11. Notes on M4–M7

Although `m4.py`, `m5.py`, `m6.py`, and `m7.py` are stored as separate model files, the main difference between them comes from training configuration rather than a large change in backbone structure.

- **M4**: augmentation added
- **M5**: AdamW + weight decay
- **M6**: scheduler added
- **M7**: label smoothing added

This design makes it easier to analyze the effect of each training strategy separately.

---

## 12. Inference / Demo

The current repository focuses on training and evaluation.  
A lightweight inference demo can be added later using:
- a simple Python prediction script
- Jupyter notebook
- Streamlit
- Gradio

---

## 13. Reproducibility

To improve reproducibility:
- a fixed random seed is used
- the same split strategy is used for all experiments
- experiment settings are saved in `config.json`

Minor differences may still occur depending on:
- GPU type
- CUDA version
- PyTorch version
- operating system

---

## 14. Future Improvements

Possible future work includes:
- stronger pretrained backbones such as EfficientNet or ConvNeXt
- stronger augmentation strategies
- hyperparameter tuning
- test-time augmentation
- class imbalance analysis
- lightweight inference demo

---

## 15. Author

This project was developed for a CNN-based image classification assignment in an Introduction to AI course.
