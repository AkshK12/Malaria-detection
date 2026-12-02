"""Extra figures for the report and study guide.

Run from the project root AFTER the notebook and both experiments have run,
with the web app running on http://127.0.0.1:8000 (for the live demo figure):

    uv run python report/make_figures.py
"""

import base64
import io
import json
import os
import random
import sys
import urllib.request
import uuid
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nb_results  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "docs" / "assets"
DATA = ROOT / "cell_images"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman"],
                     "axes.spines.top": False, "axes.spines.right": False})
NAVY, GREY, RED, GREEN = "#1e3a8a", "#94a3b8", "#b91c1c", "#15803d"


def sample_cells():
    random.seed(7)
    fig, axes = plt.subplots(2, 6, figsize=(10, 3.8))
    for row, cls in enumerate(["Parasitized", "Uninfected"]):
        files = sorted(f for f in os.listdir(DATA / cls) if f.endswith(".png"))
        for ax, f in zip(axes[row], random.sample(files, 6)):
            img = Image.open(DATA / cls / f)
            ax.imshow(img)
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            ax.set_title(f"{img.size[0]}×{img.size[1]}", fontsize=8, color="#475569")
        axes[row][0].set_ylabel(cls, fontsize=11, fontweight="bold",
                                color=RED if cls == "Parasitized" else GREEN)
    fig.tight_layout()
    fig.savefig(FIG / "sample_cells.png", dpi=160)
    plt.close(fig)


def comparison(r):
    cl, ps = r["classical"], r["patient"]
    best_cl = max(cl["test"], key=lambda t: t["accuracy"])
    rows = [
        (f"Classical ML — {best_cl['model'].replace(' (RBF', ', RBF').rstrip(')')}", best_cl["accuracy"],
         best_cl["recall_parasitized"], best_cl["auc"], GREY),
        ("CNN — patient-level\nsplit (honest)", ps["test"]["accuracy"],
         ps["test"]["recall_parasitized"], ps["test"]["auc"], "#60a5fa"),
        ("CNN — random\ncell-level split", r["acc"], r["sensitivity"] or r["Parasitized_r"],
         r["auc"], NAVY),
    ]
    metrics = ["Accuracy", "Sensitivity\n(Parasitized recall)", "ROC-AUC"]
    x = np.arange(3)
    w = 0.26
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    for i, (name, a, s, u, c) in enumerate(rows):
        vals = [a * 100, s * 100, u * 100]
        bars = ax.bar(x + (i - 1) * w, vals, w, label=name.replace("\n", " "), color=c)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.3, f"{v:.1f}",
                    ha="center", fontsize=8.5)
    ax.set_xticks(x, metrics)
    lo = min(min(rr[1:4]) for rr in rows) * 100
    ax.set_ylim(max(0, lo - 8), 101)
    ax.set_ylabel("Score (%)")
    ax.legend(fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3,
              frameon=False)
    ax.set_title("Model comparison on held-out test data", fontweight="bold")
    ax.set_ylim(top=102)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "model_comparison.png", dpi=160)
    plt.close(fig)


def patient_curves(r):
    h = r["patient"]["history"]
    ep = np.arange(1, len(h["val_acc"]) + 1)
    rnd = r["epochs"]
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.plot([e["epoch"] for e in rnd], [e["val_acc"] for e in rnd], "o-",
            color=NAVY, label="Val acc — random split", ms=4)
    ax.plot(ep, h["val_acc"], "s-", color="#60a5fa",
            label="Val acc — patient-level split", ms=4)
    ax.axvline(8.5, color=GREY, ls="--", lw=1)
    ax.text(8.6, ax.get_ylim()[0] + 0.005, "fine-tuning starts", fontsize=8, color="#475569")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Validation accuracy")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(alpha=0.3)
    ax.set_title("Validation accuracy: random vs patient-level split", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "split_val_curves.png", dpi=160)
    plt.close(fig)


def misclassified():
    """Re-create the notebook's test split, run best_model.pth, and show errors."""
    import torch
    import torch.nn as nn
    from sklearn.model_selection import train_test_split
    from torchvision import models, transforms

    paths, labels = [], []
    for li, cls in enumerate(["Parasitized", "Uninfected"]):
        for f in os.listdir(DATA / cls):
            if Path(f).suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}:
                paths.append(str(DATA / cls / f)); labels.append(li)
    _, tp, _, tl = train_test_split(paths, labels, test_size=0.30, random_state=42, stratify=labels)
    _, te_p, _, te_y = train_test_split(tp, tl, test_size=0.50, random_state=42, stratify=tl)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = models.mobilenet_v2(weights=None)
    m.classifier = nn.Sequential(nn.Linear(1280, 512), nn.ReLU(), nn.Dropout(0.5),
                                 nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.3),
                                 nn.Linear(256, 2))
    m.load_state_dict(torch.load(ROOT / "best_model.pth", map_location=dev, weights_only=True))
    m.to(dev).eval()
    tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                             transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    probs = []
    with torch.no_grad():
        for i in range(0, len(te_p), 128):
            x = torch.stack([tf(Image.open(p).convert("RGB")) for p in te_p[i:i + 128]]).to(dev)
            probs.append(torch.softmax(m(x), 1).cpu().numpy())
    probs = np.concatenate(probs)
    pred = probs.argmax(1)
    wrong = np.where(pred != np.array(te_y))[0]
    fn = [i for i in wrong if te_y[i] == 0]
    fp = [i for i in wrong if te_y[i] == 1]
    print(f"  test={len(te_p)} wrong={len(wrong)} FN={len(fn)} FP={len(fp)}")
    rng = np.random.RandomState(0)
    pick_fn = rng.choice(fn, min(6, len(fn)), replace=False)
    pick_fp = rng.choice(fp, min(6, len(fp)), replace=False)
    fig, axes = plt.subplots(2, 6, figsize=(10, 4))
    for row, (picks, title, col) in enumerate([(pick_fn, "Missed infection (FN)", RED),
                                               (pick_fp, "False alarm (FP)", "#b45309")]):
        for ax, i in zip(axes[row], picks):
            ax.imshow(Image.open(te_p[i]).convert("RGB"))
            ax.set_title(f"P(para)={probs[i][0]:.2f}", fontsize=8)
            ax.axis("off")
        axes[row][0].text(-0.15, 0.5, title, transform=axes[row][0].transAxes, rotation=90,
                          va="center", ha="right", fontsize=10, fontweight="bold", color=col)
    fig.suptitle("Examples of misclassified test cells", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "misclassified.png", dpi=160)
    plt.close(fig)


def gradcam_compact():
    """Report-friendly Grad-CAM grid: 4 rows x 5 cells (image / overlay per class)."""
    import cv2
    import torch
    import torch.nn as nn
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.image import show_cam_on_image
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
    from sklearn.model_selection import train_test_split
    from torchvision import models, transforms

    paths, labels = [], []
    for li, cls in enumerate(["Parasitized", "Uninfected"]):
        for f in os.listdir(DATA / cls):
            if f.endswith(".png"):
                paths.append(str(DATA / cls / f)); labels.append(li)
    _, tp, _, tl = train_test_split(paths, labels, test_size=0.30, random_state=42, stratify=labels)
    _, te_p, _, te_y = train_test_split(tp, tl, test_size=0.50, random_state=42, stratify=tl)

    m = models.mobilenet_v2(weights=None)
    m.classifier = nn.Sequential(nn.Linear(1280, 512), nn.ReLU(), nn.Dropout(0.5),
                                 nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.3),
                                 nn.Linear(256, 2))
    m.load_state_dict(torch.load(ROOT / "best_model.pth", map_location="cpu", weights_only=True))
    m.eval()
    cam = GradCAM(model=m, target_layers=[m.features[-1][0]])
    tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                             transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    rng = np.random.RandomState(42)
    fig, axes = plt.subplots(4, 5, figsize=(9, 7.6))
    for k, cls in enumerate([0, 1]):
        idx = rng.choice([i for i, y in enumerate(te_y) if y == cls], 5, replace=False)
        for j, i in enumerate(idx):
            img = Image.open(te_p[i]).convert("RGB")
            x = tf(img).unsqueeze(0)
            with torch.no_grad():
                pr = torch.softmax(m(x), 1)[0]
            pred = int(pr.argmax())
            g = cam(input_tensor=x, targets=[ClassifierOutputTarget(pred)])[0]
            rgb = np.array(img.resize((224, 224))).astype(np.float32) / 255
            over = show_cam_on_image(rgb, g, use_rgb=True, colormap=cv2.COLORMAP_JET, image_weight=0.6)
            name = ["Parasitized", "Uninfected"][pred]
            axes[2 * k][j].imshow(img.resize((224, 224)))
            axes[2 * k][j].set_title(f"True: {['Parasitized', 'Uninfected'][cls]}", fontsize=8.5,
                                     color=RED if cls == 0 else GREEN)
            axes[2 * k + 1][j].imshow(over)
            axes[2 * k + 1][j].set_title(f"Pred: {name} ({pr[pred] * 100:.1f}%)", fontsize=8.5)
            axes[2 * k][j].axis("off"); axes[2 * k + 1][j].axis("off")
    fig.suptitle("Grad-CAM: where the model looks (rows 1–2 parasitized, rows 3–4 uninfected)",
                 fontweight="bold", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "gradcam_compact.png", dpi=160)
    plt.close(fig)


def _post_image(path):
    """multipart/form-data POST to the running FastAPI app (stdlib only)."""
    boundary = uuid.uuid4().hex
    data = Path(path).read_bytes()
    body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; "
            f"filename=\"{Path(path).name}\"\r\nContent-Type: image/png\r\n\r\n"
            ).encode() + data + f"\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(
        "http://127.0.0.1:8000/predict", data=body, method="POST",
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read())


def webapp_demo():
    random.seed(3)
    picks = []
    for cls in ["Parasitized", "Uninfected"]:
        files = sorted(f for f in os.listdir(DATA / cls) if f.endswith(".png"))
        picks += [(cls, DATA / cls / f) for f in random.sample(files, 2)]
    import time
    try:
        _post_image(picks[0][1])  # warm-up request
        results, times = [], []
        for cls, p in picks:
            t0 = time.perf_counter()
            results.append((cls, p, _post_image(p)))
            times.append(time.perf_counter() - t0)
    except Exception as e:  # app not running
        print(f"  Skipping web-app demo figure: {e}")
        return None
    print(f"  /predict round-trip: mean {np.mean(times) * 1000:.0f} ms, max {max(times) * 1000:.0f} ms")
    fig, axes = plt.subplots(2, 4, figsize=(10, 5.4))
    log = []
    for col, (cls, p, res) in enumerate(results):
        orig = Image.open(p).convert("RGB").resize((224, 224))
        cam = Image.open(io.BytesIO(base64.b64decode(res["gradcam_image"])))
        ok = res["label"] == cls
        axes[0][col].imshow(orig)
        axes[0][col].set_title(f"Uploaded ({cls})", fontsize=9)
        axes[1][col].imshow(cam)
        axes[1][col].set_title(f"→ {res['label']} {res['confidence'] * 100:.1f}%",
                               fontsize=9.5, fontweight="bold",
                               color=GREEN if ok else RED)
        for a in (axes[0][col], axes[1][col]):
            a.axis("off")
        log.append({"file": p.name, "true": cls, "pred": res["label"],
                    "confidence": res["confidence"],
                    "round_trip_ms": round(times[col] * 1000)})
    fig.suptitle("Live responses from the FastAPI /predict endpoint (with Grad-CAM)",
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "webapp_demo.png", dpi=160)
    plt.close(fig)
    (ROOT / "experiments" / "results" / "webapp_test.json").write_text(json.dumps(log, indent=2))
    print("  Web app answered:", log)
    return log


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    r = nb_results.load()
    sample_cells(); print("sample_cells.png")
    if r["classical"] and r["patient"]:
        comparison(r); print("model_comparison.png")
        patient_curves(r); print("split_val_curves.png")
    if "--no-model" not in sys.argv:
        misclassified(); print("misclassified.png")
        gradcam_compact(); print("gradcam_compact.png")
    webapp_demo()
