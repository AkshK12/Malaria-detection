"""
Experiment 2 — Classical Machine Learning Baseline
==================================================

Question: do we actually need a deep CNN, or can "traditional" ML on
hand-crafted features solve this problem just as well?

Pipeline
--------
1. Same 70/15/15 stratified split as the notebook (same seed, same file order),
   so the numbers are directly comparable with the CNN.
2. Hand-crafted features for every image (resized to 64x64):
     - HSV colour histogram (16 bins per channel = 48 values)
       -> parasites are stained dark purple, so colour carries signal.
     - Colour statistics (mean / std / min of each RGB channel = 9 values)
       -> a dark inclusion pulls the channel minimum down.
     - HOG (Histogram of Oriented Gradients, 1764 values)
       -> describes edges/shape inside the cell.
3. StandardScaler -> PCA (keep 95% variance) -> classifier.
4. Four classifiers: Logistic Regression, K-Nearest Neighbours,
   SVM (RBF kernel), Random Forest.
5. 5-fold stratified cross-validation on the training set for each model.
6. GridSearchCV to tune the SVM (C, gamma).
7. Final evaluation on the held-out test set + figures.

Run from the project root:
    uv run python experiments/classical_ml_baseline.py
"""

import json
import os
import time
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")  # no GUI needed — we only save figures
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     cross_val_score, train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

SEED = 42
DATASET_DIR = Path("cell_images")
CLASS_NAMES = ["Parasitized", "Uninfected"]  # 0 = Parasitized, 1 = Uninfected
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
FIG_DIR = Path("docs/assets")
OUT_DIR = Path("experiments/results")
IMG_SIZE = 64

# HOG on a 64x64 image: 16x16 blocks, 8x8 cells, stride 8, 9 orientation bins
HOG = cv2.HOGDescriptor((IMG_SIZE, IMG_SIZE), (16, 16), (8, 8), (8, 8), 9)


def list_dataset():
    """Same file listing logic as the notebook (os.listdir order)."""
    paths, labels = [], []
    for label_idx, cls in enumerate(CLASS_NAMES):
        for fname in os.listdir(DATASET_DIR / cls):
            if Path(fname).suffix.lower() in IMAGE_EXTENSIONS:
                paths.append(str(DATASET_DIR / cls / fname))
                labels.append(label_idx)
    return paths, labels


def extract_features(path):
    """Turn one image into a fixed-length feature vector."""
    bgr = cv2.imread(path)
    bgr = cv2.resize(bgr, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)

    # Colour: HSV histogram, normalised so it sums to 1 per channel
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hist = []
    for ch, rng in zip(range(3), [(0, 180), (0, 256), (0, 256)]):
        h = cv2.calcHist([hsv], [ch], None, [16], rng).flatten()
        hist.append(h / (h.sum() + 1e-6))
    hist = np.concatenate(hist)

    # Colour statistics on the RGB image. Background pixels are black (0),
    # so we only use pixels inside the cell (any channel > 10).
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).reshape(-1, 3).astype(np.float32)
    inside = rgb[(rgb > 10).any(axis=1)]
    if len(inside) == 0:
        inside = rgb
    stats = np.concatenate([inside.mean(0), inside.std(0), inside.min(0)]) / 255.0

    # Shape/texture: HOG on the grayscale image
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    hog = HOG.compute(gray).flatten()

    return np.concatenate([hist, stats, hog]).astype(np.float32)


def build_features(paths, cache_file):
    """Extract features for all images (cached to disk — takes ~1-2 min)."""
    if cache_file.exists():
        return np.load(cache_file)
    t0 = time.time()
    X = np.stack([extract_features(p) for p in paths])
    np.save(cache_file, X)
    print(f"  Extracted {X.shape[1]} features from {len(paths)} images "
          f"in {time.time() - t0:.0f}s")
    return X


def evaluate(name, model, X_test, y_test):
    pred = model.predict(X_test)
    # Positive class = Parasitized (label 0)
    if hasattr(model, "predict_proba"):
        score = model.predict_proba(X_test)[:, 0]
    else:
        score = -model.decision_function(X_test)
    cm = confusion_matrix(y_test, pred)
    return {
        "model": name,
        "accuracy": accuracy_score(y_test, pred),
        "precision_parasitized": precision_score(y_test, pred, pos_label=0),
        "recall_parasitized": recall_score(y_test, pred, pos_label=0),
        "f1_weighted": f1_score(y_test, pred, average="weighted"),
        "auc": roc_auc_score((np.array(y_test) == 0).astype(int), score),
        "confusion_matrix": cm.tolist(),
    }


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("EXPERIMENT 2 — CLASSICAL ML BASELINE")
    print("=" * 70)

    paths, labels = list_dataset()
    print(f"Images: {len(paths)}")

    # Identical split to the notebook
    tr_p, tmp_p, tr_y, tmp_y = train_test_split(
        paths, labels, test_size=0.30, random_state=SEED, stratify=labels)
    va_p, te_p, va_y, te_y = train_test_split(
        tmp_p, tmp_y, test_size=0.50, random_state=SEED, stratify=tmp_y)
    # Classical models have no early stopping, so train on train+val
    # and use cross-validation instead of a separate validation set.
    trv_p, trv_y = tr_p + va_p, tr_y + va_y
    print(f"Train(+val): {len(trv_p)}   Test: {len(te_p)}")

    print("\n[1/5] Feature extraction")
    X_tr = build_features(trv_p, OUT_DIR / "features_trainval.npy")
    X_te = build_features(te_p, OUT_DIR / "features_test.npy")
    y_tr, y_te = np.array(trv_y), np.array(te_y)
    print(f"  Feature vector length: {X_tr.shape[1]} "
          f"(48 HSV hist + 9 colour stats + {X_tr.shape[1] - 57} HOG)")

    print("\n[2/5] PCA — how many components keep 95% of the variance?")
    scaler = StandardScaler().fit(X_tr)
    pca_full = PCA(random_state=SEED).fit(scaler.transform(X_tr))
    cum = np.cumsum(pca_full.explained_variance_ratio_)
    n95 = int(np.searchsorted(cum, 0.95) + 1)
    print(f"  {n95} components explain 95% of variance "
          f"(down from {X_tr.shape[1]} features)")

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(np.arange(1, len(cum) + 1), cum, color="#1f4e79", lw=2)
    ax.axhline(0.95, color="#c0392b", ls="--", lw=1)
    ax.axvline(n95, color="#c0392b", ls="--", lw=1)
    ax.set_xlim(0, min(600, len(cum)))
    ax.set_xlabel("Number of principal components")
    ax.set_ylabel("Cumulative explained variance")
    ax.set_title(f"PCA: {n95} components keep 95% variance", fontweight="bold")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "pca_variance.png", dpi=150)
    plt.close(fig)

    def make(clf):
        return Pipeline([("scale", StandardScaler()),
                         ("pca", PCA(n_components=0.95, random_state=SEED)),
                         ("clf", clf)])

    models = {
        "Logistic Regression": make(LogisticRegression(max_iter=2000, C=1.0)),
        "KNN (k=7)": make(KNeighborsClassifier(n_neighbors=7)),
        # probability=False: SVC's Platt scaling runs an extra internal 5-fold
        # CV (5x slower). AUC uses decision_function instead.
        "SVM (RBF)": make(SVC(kernel="rbf", C=10, gamma="scale",
                              random_state=SEED)),
        "Random Forest": make(RandomForestClassifier(
            n_estimators=300, n_jobs=-1, random_state=SEED)),
    }

    print("\n[3/5] 5-fold stratified cross-validation on the training set")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_results = {}
    for name, model in models.items():
        t0 = time.time()
        scores = cross_val_score(model, X_tr, y_tr, cv=skf,
                                 scoring="accuracy", n_jobs=5)
        cv_results[name] = {"mean": float(scores.mean()),
                            "std": float(scores.std()),
                            "folds": scores.round(4).tolist()}
        print(f"  {name:20s} CV acc = {scores.mean():.4f} ± {scores.std():.4f}"
              f"   ({time.time() - t0:.0f}s)")

    print("\n[4/5] GridSearchCV for the SVM (C, gamma) on a 6,000-image subset")
    rng = np.random.RandomState(SEED)
    sub = rng.choice(len(X_tr), 6000, replace=False)
    grid = GridSearchCV(
        make(SVC(kernel="rbf", random_state=SEED)),
        param_grid={"clf__C": [1, 10, 30], "clf__gamma": ["scale", 0.001, 0.0003]},
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED),
        scoring="accuracy", n_jobs=-1)
    grid.fit(X_tr[sub], y_tr[sub])
    best_C = grid.best_params_["clf__C"]
    best_gamma = grid.best_params_["clf__gamma"]
    print(f"  Best params: C={best_C}, gamma={best_gamma} "
          f"(CV acc {grid.best_score_:.4f})")
    grid_table = [{"C": p["clf__C"], "gamma": str(p["clf__gamma"]),
                   "cv_acc": float(s)}
                  for p, s in zip(grid.cv_results_["params"],
                                  grid.cv_results_["mean_test_score"])]
    models["SVM (RBF, tuned)"] = make(SVC(kernel="rbf", C=best_C, gamma=best_gamma,
                                          random_state=SEED))

    print("\n[5/5] Fit on full training set, evaluate on held-out test set")
    test_results = []
    for name, model in models.items():
        t0 = time.time()
        model.fit(X_tr, y_tr)
        r = evaluate(name, model, X_te, y_te)
        r["fit_seconds"] = round(time.time() - t0, 1)
        test_results.append(r)
        print(f"  {name:20s} acc={r['accuracy']:.4f}  "
              f"recall(Para)={r['recall_parasitized']:.4f}  AUC={r['auc']:.4f}")

    best = max(test_results, key=lambda r: r["accuracy"])

    # --- Figure: model comparison (test accuracy) ---
    names = [r["model"] for r in test_results]
    accs = [r["accuracy"] * 100 for r in test_results]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    bars = ax.barh(names, accs, color="#7f8c8d")
    bars[names.index(best["model"])].set_color("#1f4e79")
    for b, a in zip(bars, accs):
        ax.text(a + 0.3, b.get_y() + b.get_height() / 2, f"{a:.2f}%",
                va="center", fontsize=10)
    ax.set_xlim(min(accs) - 8, 100)
    ax.set_xlabel("Test accuracy (%)")
    ax.set_title("Classical ML on hand-crafted features (test set)",
                 fontweight="bold")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "classical_ml_comparison.png", dpi=150)
    plt.close(fig)

    # --- Figure: confusion matrix of the best classical model ---
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(np.array(best["confusion_matrix"]), annot=True, fmt="d",
                cmap="Blues", xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
                annot_kws={"size": 14}, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Confusion matrix — {best['model']}", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "classical_ml_confusion.png", dpi=150)
    plt.close(fig)

    out = {
        "n_features": int(X_tr.shape[1]),
        "pca_components_95": n95,
        "cv_5fold": cv_results,
        "svm_grid_search": {"best_C": best_C, "best_gamma": str(best_gamma),
                            "best_cv_acc": float(grid.best_score_),
                            "table": grid_table},
        "test": test_results,
        "best_model": best["model"],
    }
    with open(OUT_DIR / "classical_ml_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nBest classical model: {best['model']} "
          f"({best['accuracy'] * 100:.2f}% test accuracy)")
    print(f"Results -> {OUT_DIR / 'classical_ml_results.json'}")


if __name__ == "__main__":
    main()
