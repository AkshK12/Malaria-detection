# MalariaVision — Malaria Detection from Red Blood Cell Images

MalariaVision classifies microscope images of single red blood cells as **Parasitized** (infected with _Plasmodium_) or **Uninfected**. It fine-tunes an ImageNet-pre-trained **MobileNetV2** CNN on the NIH / Kaggle "Cell Images for Detecting Malaria" dataset (27,558 images, 2 balanced classes), explains every prediction with **Grad-CAM**, and serves the model through a **FastAPI** web app.

Two extra experiments make the evaluation more honest:

- a **classical-ML baseline** (colour + HOG features → PCA → Logistic Regression / KNN / SVM / Random Forest, 5-fold CV, grid search), and
- a **patient-level split** that checks how much a random split inflates accuracy (data leakage).

> Lab project: Aksh Kaushik (1024030660) and Chinmay (1024030664), batch 3C75, Thapar Institute of Engineering and Technology.
> The full write-up is in [`report/MalariaVision_Project_Report.pdf`](report/MalariaVision_Project_Report.pdf).

---

## Results

All numbers are on held-out test images and come from the executed notebook and `experiments/results/*.json`.

| Model | Split | Accuracy | Sensitivity (Parasitized recall) | ROC-AUC |
| --- | --- | --- | --- | --- |
| KNN (k=7), HSV + HOG → PCA | random | 57.57% | 19.35% | 0.7511 |
| Logistic Regression, HSV + HOG → PCA | random | 89.53% | 86.74% | 0.9580 |
| Random Forest, HSV + HOG → PCA | random | 80.91% | 90.81% | 0.8958 |
| SVM (RBF), HSV + HOG → PCA | random | 91.07% | 91.10% | 0.9710 |
| **MobileNetV2 (CNN)** | **patient-level** (79 unseen patients) | **97.29%** | 96.29% | 0.9962 |
| **MobileNetV2 (CNN), deployed** | random 70/15/15 | **97.24%** | 97.29% | 0.9951 |

- Confusion matrix for the deployed model on 4,134 test cells: TP 2011, FN 56, FP 58, TN 2009 (specificity 97.19%).
- The patient-level split moves accuracy by only 0.05 points, so cells from the same patient leaking between train and test does not inflate the result on this dataset.
- Inspecting the misclassified cells suggests some dataset labels are wrong (for example, "Parasitized" cells with no visible parasite).
- Dynamic quantization made the model 19.2% smaller (11.72 → 9.47 MB) but not faster on CPU (19.1 vs 19.8 ms per image), because only the Linear head is quantized.

## Pipeline

```
cell_images/ ──► EDA ──► resize 224 + ImageNet normalise (+ flips/rotation/colour jitter for training)
             ──► 70/15/15 stratified split (and a patient-level split for Experiment 3)
             ──► MobileNetV2 (ImageNet weights) + head 1280→512→256→2 (Dropout 0.5 / 0.3)
                   Phase 1: backbone frozen, head only, Adam 1e-3, 8 epochs
                   Phase 2: last 5 blocks unfrozen, Adam 5e-5 + ReduceLROnPlateau, 7 epochs
             ──► best_model.pth (best validation accuracy)
             ──► test metrics, confusion matrix, ROC-AUC, Grad-CAM, dynamic quantization
             ──► FastAPI app.py  ──►  templates/index.html (drag-and-drop UI)
```

## Figures

| Training curves | Confusion matrix |
| --- | --- |
| ![Training curves](docs/assets/training_curves.png) | ![Confusion matrix](docs/assets/confusion_matrix.png) |
| **ROC curve** | **Model comparison** |
| ![ROC curve](docs/assets/roc_curve.png) | ![Model comparison](docs/assets/model_comparison.png) |

Grad-CAM (the model focuses on the parasite inclusions):

![Grad-CAM results](docs/assets/gradcam_results.png)

---

## How to run

You need [uv](https://docs.astral.sh/uv/) and, for training, an NVIDIA GPU (CPU works but is slow).

```powershell
# 1. Install dependencies (creates .venv with CUDA PyTorch)
uv sync

# 2. Dataset: download from Kaggle and extract so that these folders exist:
#    cell_images/Parasitized   cell_images/Uninfected
#    https://www.kaggle.com/datasets/iarunava/cell-images-for-detecting-malaria

# 3. Web app (uses the trained best_model.pth that is already in the repo)
uv run uvicorn app:app --host 127.0.0.1 --port 8000
#    then open http://127.0.0.1:8000 and drop in a cell image

# 4. Notebook (re-running all cells retrains the model, ~35 min on an RTX 4070 laptop GPU)
uv run jupyter lab malaria_model.ipynb

# 5. Extra experiments
uv run python experiments/classical_ml_baseline.py   # ~5-10 min, CPU
uv run python experiments/patient_level_split.py     # ~20-30 min, GPU

# 6. Rebuild the PDFs from the latest results (start the web app first for the demo figure)
uv run python report/make_figures.py
uv run --no-project --with jinja2 --with pymupdf python report/build_reports.py
```

### API

`POST /predict` with a multipart file field `file` returns:

```json
{ "label": "Parasitized", "confidence": 0.9876, "gradcam_image": "<base64 PNG>" }
```

Non-image or empty uploads return HTTP 400. If `best_model.pth` is missing, the app still starts and `/predict` returns HTTP 503.

### Deploying to Render.com

`render.yaml` installs `requirements.txt` (CPU-only PyTorch) and runs `uvicorn app:app --host 0.0.0.0 --port $PORT`. Push the repo (including `best_model.pth`, ~12 MB) to GitHub, create a new Web Service on Render, and select the repo.

---

## Project structure

```
malaria_model.ipynb            Main notebook: EDA → preprocessing → model → training → evaluation → Grad-CAM → quantization
app.py                         FastAPI backend (GET /, POST /predict with Grad-CAM)
templates/index.html           Frontend (HTML/CSS/JS)
best_model.pth                 Trained weights
experiments/
  classical_ml_baseline.py     Experiment 2: hand-crafted features + classical ML
  patient_level_split.py       Experiment 3: patient-level split (leakage check)
  results/                     JSON results of the experiments
docs/assets/                   All figures
report/                        Scripts and templates that build the two PDFs
pyproject.toml, uv.lock        Dependencies (uv, CUDA 12.8 PyTorch)
requirements.txt, render.yaml  Deployment (CPU PyTorch)
cell_images/                   Dataset (not in git)
```

## Tech stack

PyTorch and torchvision (MobileNetV2), scikit-learn, OpenCV, pytorch-grad-cam, FastAPI and Uvicorn, Jupyter, matplotlib and seaborn, uv.

## License

Educational project only. This is **not** a medical device and must not be used for clinical diagnosis.
