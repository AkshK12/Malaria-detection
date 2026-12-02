"""Collect every number the reports need from the executed notebook and the
experiment result files. Pure standard library so it runs in any Python."""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _outputs(nb):
    """Yield (cell_index, joined text output) for every code cell."""
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] != "code":
            continue
        text = ""
        for o in c.get("outputs", []):
            if "text" in o:
                text += "".join(o["text"])
            elif "data" in o and "text/plain" in o["data"]:
                text += "".join(o["data"]["text/plain"])
        yield i, text


def _num(pattern, text, cast=float, default=None):
    m = re.search(pattern, text)
    return cast(m.group(1).replace(",", "")) if m else default


def load():
    nb = json.loads((ROOT / "malaria_model.ipynb").read_text(encoding="utf-8"))
    all_text = "\n".join(t for _, t in _outputs(nb))
    r = {}

    # --- EDA ---
    r["n_para"] = _num(r"Parasitized\s*:\s*(\d+) images", all_text, int)
    r["n_uninf"] = _num(r"Uninfected\s*:\s*(\d+) images", all_text, int)
    r["n_total"] = _num(r"TOTAL\s*:\s*(\d+) images", all_text, int)
    r["unique_sizes"] = _num(r"Unique sizes found\s*:\s*(\d+)", all_text, int)
    for dim in ["Width", "Height"]:
        m = re.search(rf"{dim}\s+—\s+min:\s+(\d+), max:\s+(\d+), mean:\s+(\d+)", all_text)
        if m:
            r[f"{dim.lower()}_min"], r[f"{dim.lower()}_max"], r[f"{dim.lower()}_mean"] = map(int, m.groups())

    # --- Splits ---
    for name in ["Train", "Val", "Test"]:
        r[f"n_{name.lower()}"] = _num(rf"{name}\s*:\s*(\d+) images \(", all_text, int)

    # --- Params ---
    r["total_params"] = _num(r"Total parameters:\s*([\d,]+)", all_text, int)
    r["head_params"] = _num(r"Trainable parameters:\s*([\d,]+)", all_text, int)
    r["phase2_params"] = _num(r"Trainable parameters \(Phase 2\):\s*([\d,]+)", all_text, int)
    gpu = re.search(r"GPU:\s+(NVIDIA[^\n]+)", all_text)
    r["gpu"] = gpu.group(1).strip() if gpu else "CPU"

    # --- Training log ---
    epochs = []
    for m in re.finditer(r"Epoch\s+(\d+)/\d+ \| Train Loss: ([\d.]+) Acc: ([\d.]+) "
                         r"\| Val Loss: ([\d.]+) Acc: ([\d.]+) \| LR: ([\d.]+) \| ([\d.]+)s",
                         all_text):
        epochs.append({"epoch": int(m.group(1)), "train_loss": float(m.group(2)),
                       "train_acc": float(m.group(3)), "val_loss": float(m.group(4)),
                       "val_acc": float(m.group(5)), "lr": float(m.group(6)),
                       "seconds": float(m.group(7))})
    r["epochs"] = epochs
    r["best_val_acc"] = max((e["val_acc"] for e in epochs), default=None)
    r["best_epoch"] = next((e["epoch"] for e in epochs
                            if e["val_acc"] == r["best_val_acc"]), None)
    r["train_minutes"] = round(sum(e["seconds"] for e in epochs) / 60, 1)

    # --- Test metrics ---
    r["acc"] = _num(r"Accuracy:\s+([\d.]+)\s+\(", all_text)
    r["prec_w"] = _num(r"Precision \(weighted\):\s+([\d.]+)", all_text)
    r["rec_w"] = _num(r"Recall \(weighted\):\s+([\d.]+)", all_text)
    r["f1_w"] = _num(r"F1 Score \(weighted\):\s+([\d.]+)", all_text)
    for cls in ["Parasitized", "Uninfected"]:
        m = re.search(rf"{cls}\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\d+)", all_text)
        if m:
            r[f"{cls}_p"], r[f"{cls}_r"], r[f"{cls}_f1"] = map(float, m.groups()[:3])
            r[f"{cls}_support"] = int(m.group(4))
    r["tp"] = _num(r"True Positives\s+\(Parasitized detected correctly\):\s+(\d+)", all_text, int)
    r["tn"] = _num(r"True Negatives\s+\(Uninfected identified correctly\):\s+(\d+)", all_text, int)
    r["fp"] = _num(r"False Positives \(Uninfected labelled as Parasitized\):\s+(\d+)", all_text, int)
    r["fn"] = _num(r"False Negatives \(Parasitized missed[^)]*\):\s+(\d+)", all_text, int)
    r["sensitivity"] = _num(r"Sensitivity \(infected cells caught\):\s+([\d.]+)", all_text)
    r["specificity"] = _num(r"Specificity \(healthy cells cleared\):\s+([\d.]+)", all_text)
    r["auc"] = _num(r"AUC Score:\s+([\d.]+)", all_text)
    r["n_correct"] = _num(r"Correct predictions:\s+(\d+)", all_text, int)
    r["n_wrong"] = _num(r"Incorrect predictions:\s+(\d+)", all_text, int)

    # --- Quantization ---
    r["size_orig"] = _num(r"Original model size:\s+([\d.]+) MB", all_text)
    r["size_quant"] = _num(r"Quantized model size:\s+([\d.]+) MB", all_text)
    r["size_red"] = _num(r"Size reduction:\s+([\d.]+)%", all_text)
    r["ms_orig"] = _num(r"Original:\s+[\d.]+s\s+\(([\d.]+) ms/image\)", all_text)
    r["ms_quant"] = _num(r"Quantized:\s+[\d.]+s\s+\(([\d.]+) ms/image\)", all_text)
    r["speedup"] = _num(r"Speedup:\s+([\d.]+)x", all_text)

    # --- Experiments ---
    res = ROOT / "experiments" / "results"
    cl = res / "classical_ml_results.json"
    ps = res / "patient_split_results.json"
    r["classical"] = json.loads(cl.read_text()) if cl.exists() else None
    r["patient"] = json.loads(ps.read_text()) if ps.exists() else None
    wa = res / "webapp_test.json"
    if wa.exists():
        log = json.loads(wa.read_text())
        ms = [e["round_trip_ms"] for e in log]
        r["webapp"] = {"n": len(log), "correct": sum(e["true"] == e["pred"] for e in log),
                       "mean_ms": round(sum(ms) / len(ms)), "max_ms": max(ms)}
    else:
        r["webapp"] = None
    return r


if __name__ == "__main__":
    d = load()
    for k, v in d.items():
        if k not in ("epochs", "classical", "patient"):
            print(f"{k:16s} {v}")
    print("epochs:", len(d["epochs"]))
    print("classical:", d["classical"] is not None, " patient:", d["patient"] is not None)
