

from __future__ import annotations

import os
import json
import argparse

import numpy as np
import torch
import torch.nn as nn

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mtl import config as C
from mtl.model import MultiTaskChordNet
from mtl.chord_vocab import NUM_CLASSES, class_to_name
from mtl.train import load_arrays, song_level_split, PatchDataset, evaluate as eval_loss
from torch.utils.data import DataLoader

RESULTS_DIR = os.path.join(C.ROOT, "mtl", "results")
CLASS_NAMES = [class_to_name(c) for c in range(NUM_CLASSES)]


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def collect_predictions(model, loader, device):
    
    yc_true, yc_pred = [], []
    yk_true, yk_pred = [], []
    model.eval()
    with torch.no_grad():
        for X, yc, yk in loader:
            logits, cplx = model(X.to(device))
            pred = logits.argmax(-1).cpu().numpy()
            yc_true.append(yc.numpy().reshape(-1))
            yc_pred.append(pred.reshape(-1))
            yk_true.append(yk.numpy())
            yk_pred.append(cplx.cpu().numpy())
    return (np.concatenate(yc_true), np.concatenate(yc_pred),
            np.concatenate(yk_true), np.concatenate(yk_pred))


def plot_history(path):
    hist_path = os.path.join(RESULTS_DIR, "history.json")
    if not os.path.exists(hist_path):
        print(f"  (skipping history curves: {hist_path} not found)")
        return
    hist = json.load(open(hist_path))
    ep = [h["epoch"] for h in hist]
    has_val = "val_loss" in hist[0]

    fig, axes = plt.subplots(1, 3 if has_val else 2, figsize=(16, 4.5))
    axes[0].plot(ep, [h["train_loss"] for h in hist], "-o", ms=3, label="train")
    if has_val:
        axes[0].plot(ep, [h["val_loss"] for h in hist], "-o", ms=3, label="val")
    axes[0].set_title("Loss"); axes[0].set_xlabel("epoch"); axes[0].legend(); axes[0].grid(alpha=.3)

    axes[1].plot(ep, [h["train_acc"] for h in hist], "-o", ms=3, label="train")
    if has_val:
        axes[1].plot(ep, [h["val_acc"] for h in hist], "-o", ms=3, label="val")
    axes[1].set_title("Chord frame accuracy"); axes[1].set_xlabel("epoch")
    axes[1].set_ylim(0, 1); axes[1].legend(); axes[1].grid(alpha=.3)

    if has_val:
        axes[2].plot(ep, [h["val_cplx_mse"] for h in hist], "-o", ms=3, color="C2")
        axes[2].set_title("Complexity MSE (val)"); axes[2].set_xlabel("epoch")
        axes[2].grid(alpha=.3)
        best = min(hist, key=lambda h: h["val_loss"])
        axes[0].axvline(best["epoch"], color="k", ls="--", lw=1, alpha=.5)
        axes[1].axvline(best["epoch"], color="k", ls="--", lw=1, alpha=.5)
        fig.suptitle(f"Training history (best val epoch {best['epoch']}: "
                     f"acc {best['val_acc']:.3f}, loss {best['val_loss']:.3f})")
    fig.tight_layout()
    fig.savefig(path, dpi=130); plt.close(fig)
    print(f"  wrote {path}")


def plot_confusion(yc_true, yc_pred, path):
    from sklearn.metrics import confusion_matrix
    present = sorted(set(yc_true.tolist()) | set(yc_pred.tolist()))
    cm = confusion_matrix(yc_true, yc_pred, labels=present)
    cmn = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    names = [CLASS_NAMES[i] for i in present]

    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(cmn, cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=90, fontsize=7)
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=7)
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    ax.set_title("Row-normalised confusion matrix (validation, per frame)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="fraction of true class")
    fig.tight_layout()
    fig.savefig(path, dpi=130); plt.close(fig)
    print(f"  wrote {path}")


def plot_per_class(yc_true, yc_pred, path):
    from sklearn.metrics import precision_recall_fscore_support
    labels = list(range(NUM_CLASSES))
    p, r, f, sup = precision_recall_fscore_support(
        yc_true, yc_pred, labels=labels, zero_division=0)
    keep = [i for i in labels if sup[i] > 0]
    names = [CLASS_NAMES[i] for i in keep]
    x = np.arange(len(keep)); w = 0.27

    fig, ax = plt.subplots(figsize=(max(10, len(keep) * 0.5), 5))
    ax.bar(x - w, p[keep], w, label="precision")
    ax.bar(x,     r[keep], w, label="recall")
    ax.bar(x + w, f[keep], w, label="F1")
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=90, fontsize=8)
    ax.set_ylim(0, 1); ax.set_title("Per-class precision / recall / F1 (validation)")
    ax.legend(); ax.grid(alpha=.3, axis="y")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)
    print(f"  wrote {path}")


def plot_complexity(yk_true, yk_pred, path):
    targets = ["transition density", "chord entropy", "rate of change"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.7))
    metrics = {}
    for j, (ax, name) in enumerate(zip(axes, targets)):
        t, pr = yk_true[:, j], yk_pred[:, j]
        ax.scatter(t, pr, s=8, alpha=0.3)
        lim = [min(t.min(), pr.min()), max(t.max(), pr.max())]
        ax.plot(lim, lim, "k--", lw=1)
        mae = float(np.mean(np.abs(t - pr)))
        ss_res = float(np.sum((t - pr) ** 2))
        ss_tot = float(np.sum((t - t.mean()) ** 2)) or 1.0
        r2 = 1 - ss_res / ss_tot
        metrics[name] = {"mae": mae, "r2": r2}
        ax.set_title(f"{name}\nMAE={mae:.3f}  R²={r2:.3f}")
        ax.set_xlabel("true"); ax.set_ylabel("predicted"); ax.grid(alpha=.3)
    fig.suptitle("Harmonic-complexity regression (validation)")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)
    print(f"  wrote {path}")
    return metrics


def plot_class_distribution(yc_all, path):
    counts = np.bincount(yc_all, minlength=NUM_CLASSES)
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.bar(range(NUM_CLASSES), counts)
    ax.set_xticks(range(NUM_CLASSES)); ax.set_xticklabels(CLASS_NAMES, rotation=90, fontsize=8)
    ax.set_title("Chord-class frequency across whole dataset (per frame)")
    ax.set_ylabel("# frames"); ax.grid(alpha=.3, axis="y")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)
    print(f"  wrote {path}")



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val_frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    X, yc, yk = load_arrays()
    train_idx, val_idx = song_level_split(len(X), args.val_frac, seed=args.seed)
    if not val_idx:
        raise SystemExit("No validation split available (too few songs).")

    device = pick_device()
    model = MultiTaskChordNet().to(device)
    ckpt = torch.load(C.CKPT_PATH, map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    n_params = sum(p.numel() for p in model.parameters())

    val_ds = PatchDataset(X[val_idx], yc[val_idx], yk[val_idx], augment=False)
    train_ds = PatchDataset(X[train_idx], yc[train_idx], yk[train_idx], augment=False)
    val_loader = DataLoader(val_ds, batch_size=32)
    train_loader = DataLoader(train_ds, batch_size=32)

    
    yc_t, yc_p, yk_t, yk_p = collect_predictions(model, val_loader, device)
    yc_tr_t, yc_tr_p, _, _ = collect_predictions(model, train_loader, device)
    val_acc = float((yc_t == yc_p).mean())
    train_acc = float((yc_tr_t == yc_tr_p).mean())

    from sklearn.metrics import f1_score
    macro_f1 = float(f1_score(yc_t, yc_p, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(yc_t, yc_p, average="weighted", zero_division=0))

    
    print("Generating plots:")
    plot_history(os.path.join(RESULTS_DIR, "history_curves.png"))
    plot_confusion(yc_t, yc_p, os.path.join(RESULTS_DIR, "confusion_matrix.png"))
    plot_per_class(yc_t, yc_p, os.path.join(RESULTS_DIR, "per_class_f1.png"))
    cplx_metrics = plot_complexity(yk_t, yk_p, os.path.join(RESULTS_DIR, "complexity_regression.png"))
    plot_class_distribution(yc.reshape(-1), os.path.join(RESULTS_DIR, "class_distribution.png"))

    
    n_songs = len({m["song_id"] for m in json.load(open(os.path.join(C.OUT_DIR, "meta.json")))})
    metrics = {
        "dataset": {"patches": int(len(X)), "songs": n_songs,
                    "train_patches": len(train_idx), "val_patches": len(val_idx),
                    "frames_per_patch": int(X.shape[-1])},
        "model": {"name": "MultiTaskChordNet", "params": int(n_params),
                  "n_classes": NUM_CLASSES, "checkpoint_epoch": ckpt.get("epoch")},
        "chord": {"val_frame_accuracy": val_acc, "train_frame_accuracy": train_acc,
                  "val_macro_f1": macro_f1, "val_weighted_f1": weighted_f1},
        "complexity": cplx_metrics,
    }
    with open(os.path.join(RESULTS_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    lines = [
        "=" * 64,
        "MULTI-TASK CHORD MODEL — EVALUATION SUMMARY",
        "=" * 64,
        f"Dataset      : {len(X)} patches from {n_songs} songs "
        f"({len(train_idx)} train / {len(val_idx)} val, split by song)",
        f"Model        : MultiTaskChordNet, {n_params:,} parameters "
        f"(best epoch {ckpt.get('epoch')})",
        "",
        "CHORD CLASSIFICATION (25 majmin classes, per frame)",
        f"  train accuracy : {train_acc:.3f}",
        f"  val   accuracy : {val_acc:.3f}",
        f"  val   macro-F1 : {macro_f1:.3f}",
        f"  val  weighted-F1: {weighted_f1:.3f}",
        "",
        "HARMONIC-COMPLEXITY REGRESSION (val)",
    ]
    for name, m in cplx_metrics.items():
        lines.append(f"  {name:18s}: MAE={m['mae']:.3f}  R²={m['r2']:.3f}")
    lines += ["", "Graphs written to mtl/results/:",
              "  history_curves.png, confusion_matrix.png, per_class_f1.png,",
              "  complexity_regression.png, class_distribution.png", "=" * 64]
    summary = "\n".join(lines)
    with open(os.path.join(RESULTS_DIR, "metrics_summary.txt"), "w") as f:
        f.write(summary + "\n")
    print("\n" + summary)


if __name__ == "__main__":
    main()
