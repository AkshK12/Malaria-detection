"""
Experiment 3 — Patient-Level Split (data-leakage check)
=======================================================

Why this experiment?
--------------------
The notebook splits the 27,558 cell images RANDOMLY into train/val/test.
But the cells were cut out of blood-smear photos of ~200 patients. A
random split puts cells from the SAME patient (same stain colour, same
microscope lighting, same parasite strain) into both train and test.
The model can partly "recognise the slide" instead of the parasite, so
the test accuracy may be a little optimistic. This is called DATA LEAKAGE.

Here we group images by their patient/slide ID (the filename prefix,
e.g. "C39P4" in "C39P4thinF_original_IMG_..._cell_7.png") and use
StratifiedGroupKFold so that every patient lands in exactly ONE split.
Everything else — model, transforms, epochs, learning rates — is identical
to the notebook, so any change in accuracy is caused by the split alone.

Run from the project root (GPU recommended, ~20-30 min):
    uv run python experiments/patient_level_split.py
"""

import copy
import json
import os
import random
import re
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

SEED = 42
DATASET_DIR = Path("cell_images")
CLASS_NAMES = ["Parasitized", "Uninfected"]
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
FIG_DIR = Path("docs/assets")
OUT_DIR = Path("experiments/results")
BATCH_SIZE = 64
NUM_WORKERS = 4

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Identical transforms to the notebook
train_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.5),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])
eval_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


class MalariaDataset(Dataset):
    def __init__(self, paths, labels, transform):
        self.paths, self.labels, self.transform = paths, labels, transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        return self.transform(img), self.labels[i]


def patient_id(fname):
    """'C39P4thinF_original_IMG_..._cell_7.png' -> 'C39P4'."""
    return re.split(r"_?thinF", fname, flags=re.IGNORECASE)[0].upper()


def build_model():
    m = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
    for p in m.parameters():
        p.requires_grad = False
    m.classifier = nn.Sequential(
        nn.Linear(1280, 512), nn.ReLU(), nn.Dropout(0.5),
        nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.3),
        nn.Linear(256, 2))
    return m


def run_epochs(model, train_loader, val_loader, optimizer, epochs, device,
               history, scheduler=None):
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    use_amp = device.type == "cuda"
    best_acc, best_w = -1.0, copy.deepcopy(model.state_dict())
    for _ in range(epochs):
        t0 = time.time()
        model.train()
        tl, tc, tn = 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                out = model(x)
                loss = criterion(out, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            tl += loss.item() * x.size(0)
            tc += (out.argmax(1) == y).sum().item()
            tn += x.size(0)
        model.eval()
        vl, vc, vn = 0.0, 0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    out = model(x)
                    loss = criterion(out, y)
                vl += loss.item() * x.size(0)
                vc += (out.argmax(1) == y).sum().item()
                vn += x.size(0)
        history["train_loss"].append(tl / tn)
        history["train_acc"].append(tc / tn)
        history["val_loss"].append(vl / vn)
        history["val_acc"].append(vc / vn)
        if scheduler is not None:
            scheduler.step(vl / vn)
        mark = ""
        if vc / vn > best_acc:
            best_acc, best_w, mark = vc / vn, copy.deepcopy(model.state_dict()), " *"
        print(f"  Epoch {len(history['val_acc']):2d} | train acc {tc / tn:.4f} "
              f"| val acc {vc / vn:.4f} | val loss {vl / vn:.4f} "
              f"| {time.time() - t0:.0f}s{mark}", flush=True)
    model.load_state_dict(best_w)
    return model


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("EXPERIMENT 3 — PATIENT-LEVEL SPLIT")
    print("=" * 70)
    print(f"Device: {device}")

    paths, labels, groups = [], [], []
    for li, cls in enumerate(CLASS_NAMES):
        for f in sorted(os.listdir(DATASET_DIR / cls)):
            if Path(f).suffix.lower() in IMAGE_EXTENSIONS:
                paths.append(str(DATASET_DIR / cls / f))
                labels.append(li)
                groups.append(patient_id(f))
    paths, labels, groups = np.array(paths), np.array(labels), np.array(groups)
    print(f"Images: {len(paths)}   Patient/slide groups: {len(set(groups))}")

    # ~15% test: one fold of a 7-fold grouped split
    sgkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=SEED)
    rest_idx, test_idx = next(sgkf.split(paths, labels, groups))
    # ~15% of total for validation: one fold of a 6-fold split of the rest
    sgkf2 = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=SEED)
    tr_rel, va_rel = next(sgkf2.split(paths[rest_idx], labels[rest_idx],
                                      groups[rest_idx]))
    train_idx, val_idx = rest_idx[tr_rel], rest_idx[va_rel]

    split_info = {}
    for name, idx in [("train", train_idx), ("val", val_idx), ("test", test_idx)]:
        y = labels[idx]
        split_info[name] = {"images": int(len(idx)),
                            "patients": int(len(set(groups[idx]))),
                            "parasitized": int((y == 0).sum()),
                            "uninfected": int((y == 1).sum())}
        print(f"  {name:5s}: {len(idx):5d} images, "
              f"{len(set(groups[idx])):3d} patients, "
              f"Parasitized {int((y == 0).sum()):5d} / Uninfected {int((y == 1).sum()):5d}")
    overlap = set(groups[train_idx]) & set(groups[test_idx])
    print(f"  Patients shared by train and test: {len(overlap)} (must be 0)")
    assert not overlap

    def loader(idx, tf, shuffle):
        ds = MalariaDataset(paths[idx].tolist(), labels[idx].tolist(), tf)
        return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle,
                          num_workers=NUM_WORKERS, pin_memory=True,
                          persistent_workers=True)

    train_loader = loader(train_idx, train_tf, True)
    val_loader = loader(val_idx, eval_tf, False)
    test_loader = loader(test_idx, eval_tf, False)

    model = build_model().to(device)
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    print("\nPhase 1 — frozen backbone, head only (8 epochs, lr 1e-3)")
    opt1 = torch.optim.Adam([p for p in model.parameters() if p.requires_grad],
                            lr=1e-3, weight_decay=1e-4)
    model = run_epochs(model, train_loader, val_loader, opt1, 8, device, history)

    print("\nPhase 2 — unfreeze last 5 blocks (7 epochs, lr 5e-5)")
    for block in model.features[-5:]:
        for p in block.parameters():
            p.requires_grad = True
    opt2 = torch.optim.Adam([p for p in model.parameters() if p.requires_grad],
                            lr=5e-5, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt2, mode="min",
                                                       factor=0.5, patience=3)
    model = run_epochs(model, train_loader, val_loader, opt2, 7, device,
                       history, sched)
    torch.save(model.state_dict(), OUT_DIR / "patient_split_model.pth")

    print("\nTest-set evaluation (unseen patients)")
    model.eval()
    probs, trues = [], []
    with torch.no_grad():
        for x, y in test_loader:
            probs.append(torch.softmax(model(x.to(device)), 1).cpu().numpy())
            trues.append(y.numpy())
    probs, trues = np.concatenate(probs), np.concatenate(trues)
    preds = probs.argmax(1)
    cm = confusion_matrix(trues, preds)
    res = {
        "accuracy": float(accuracy_score(trues, preds)),
        "precision_parasitized": float(precision_score(trues, preds, pos_label=0)),
        "recall_parasitized": float(recall_score(trues, preds, pos_label=0)),
        "specificity": float(cm[1, 1] / cm[1].sum()),
        "f1_weighted": float(f1_score(trues, preds, average="weighted")),
        "auc": float(roc_auc_score((trues == 0).astype(int), probs[:, 0])),
        "confusion_matrix": cm.tolist(),
    }
    for k, v in res.items():
        if k != "confusion_matrix":
            print(f"  {k:22s} {v:.4f}")

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Greens", xticklabels=CLASS_NAMES,
                yticklabels=CLASS_NAMES, annot_kws={"size": 14}, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix — patient-level split", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "patient_split_confusion.png", dpi=150)
    plt.close(fig)

    with open(OUT_DIR / "patient_split_results.json", "w") as f:
        json.dump({"split": split_info, "history": history, "test": res}, f,
                  indent=2)
    print(f"\nResults -> {OUT_DIR / 'patient_split_results.json'}")


if __name__ == "__main__":
    main()
