
from __future__ import annotations

import os
import json
import argparse

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from mtl import config as C
from mtl.model import MultiTaskChordNet
from mtl.chord_vocab import NUM_CLASSES, transpose_class

_SHIFT_LO, _SHIFT_HI = -5, 6


_TRANSPOSE = {
    k: np.array([transpose_class(c, k) for c in range(NUM_CLASSES)], dtype=np.int64)
    for k in range(_SHIFT_LO, _SHIFT_HI + 1)
}


def _pitch_shift(patch, labels, k):
   
    if k == 0:
        return patch, labels
    shifted = np.zeros_like(patch)
    if k > 0:                                  # shift up: low bins emptied
        shifted[:, k:, :] = patch[:, :-k, :]
    else:                                      # shift down: high bins emptied
        shifted[:, :k, :] = patch[:, -k:, :]
    return shifted, _TRANSPOSE[k][labels]


class PatchDataset(Dataset):
    def __init__(self, X, yc, yk, augment=False):
        self.X = X
        self.yc = yc
        self.yk = yk
        self.augment = augment

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        x, yc, yk = self.X[i], self.yc[i], self.yk[i]
        if self.augment:
            k = np.random.randint(_SHIFT_LO, _SHIFT_HI + 1)
            x, yc = _pitch_shift(x, yc, k)
        return (
            torch.from_numpy(np.ascontiguousarray(x)),
            torch.from_numpy(np.ascontiguousarray(yc)),
            torch.from_numpy(yk),
        )


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_arrays():
    X = np.load(os.path.join(C.OUT_DIR, "X.npy"))
    yc = np.load(os.path.join(C.OUT_DIR, "y_chord.npy"))
    yk = np.load(os.path.join(C.OUT_DIR, "y_cplx.npy"))
    return X, yc, yk


def song_level_split(n, val_frac, seed=0):
    
    meta_path = os.path.join(C.OUT_DIR, "meta.json")
    rng = np.random.default_rng(seed)
    if not os.path.exists(meta_path):
        idx = rng.permutation(n)
        n_val = int(n * val_frac)
        return idx[n_val:].tolist(), idx[:n_val].tolist()

    with open(meta_path) as f:
        meta = json.load(f)
    songs = sorted({m["song_id"] for m in meta})
    rng.shuffle(songs)
    n_val_songs = max(1, int(len(songs) * val_frac)) if len(songs) > 1 else 0
    val_songs = set(songs[:n_val_songs])

    train_idx, val_idx = [], []
    for i, m in enumerate(meta):
        (val_idx if m["song_id"] in val_songs else train_idx).append(i)
    return train_idx, val_idx


def evaluate(model, loader, device, ce, lam):
    model.eval()
    tot, correct, frames = 0.0, 0, 0
    cplx_err = 0.0
    n_batches = 0
    with torch.no_grad():
        for X, yc, yk in loader:
            X, yc, yk = X.to(device), yc.to(device), yk.to(device)
            logits, cplx = model(X)
            loss_c = ce(logits.reshape(-1, NUM_CLASSES), yc.reshape(-1))
            loss_k = nn.functional.mse_loss(cplx, yk)
            tot += (loss_c + lam * loss_k).item()
            pred = logits.argmax(-1)
            correct += (pred == yc).sum().item()
            frames += yc.numel()
            cplx_err += loss_k.item()
            n_batches += 1
    acc = correct / max(frames, 1)
    return tot / max(n_batches, 1), acc, cplx_err / max(n_batches, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lambda_cplx", type=float, default=5.0,
                    help="weight on the complexity regression loss")
    ap.add_argument("--val_frac", type=float, default=0.2)
    ap.add_argument("--patience", type=int, default=12,
                    help="early-stop after this many epochs without val improvement")
    ap.add_argument("--no-augment", action="store_true",
                    help="disable pitch-shift augmentation")
    args = ap.parse_args()

    if not os.path.exists(os.path.join(C.OUT_DIR, "X.npy")):
        raise SystemExit("No dataset found. Run: .venv/bin/python -m mtl.build_audio_dataset")

    X, yc, yk = load_arrays()
    print(f"Dataset: X{X.shape}  y_chord{yc.shape}  y_cplx{yk.shape}")

    train_idx, val_idx = song_level_split(len(X), args.val_frac)
    augment = not args.no_augment
    train_ds = PatchDataset(X[train_idx], yc[train_idx], yk[train_idx], augment=augment)
    if val_idx:
        val_ds = PatchDataset(X[val_idx], yc[val_idx], yk[val_idx], augment=False)
        print(f"Split (by song): {len(train_idx)} train / {len(val_idx)} val patches"
              f"  | augment={augment}")
    else:
        val_ds = None
        print("(too few songs for a val split -- training on all patches)")

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch) if val_ds else None

    device = pick_device()
    print(f"Device: {device}")

    model = MultiTaskChordNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    ce = nn.CrossEntropyLoss()

    best_val = float("inf")
    best_acc = 0.0
    best_epoch = 0
    epochs_since_best = 0
    history = []  

    for epoch in range(1, args.epochs + 1):
        model.train()
        run = 0.0
        n_batches = 0
        for Xb, ycb, ykb in train_loader:
            Xb, ycb, ykb = Xb.to(device), ycb.to(device), ykb.to(device)
            logits, cplx = model(Xb)
            loss_c = ce(logits.reshape(-1, NUM_CLASSES), ycb.reshape(-1))
            loss_k = nn.functional.mse_loss(cplx, ykb)
            loss = loss_c + args.lambda_cplx * loss_k

            opt.zero_grad()
            loss.backward()
            opt.step()
            run += loss.item()
            n_batches += 1

        train_loss = run / max(n_batches, 1)
        _, train_acc, _ = evaluate(model, train_loader, device, ce, args.lambda_cplx)
        rec = {"epoch": epoch, "train_loss": train_loss, "train_acc": train_acc}
        msg = f"Epoch {epoch:3d}/{args.epochs} | train loss {train_loss:.4f}"
        if val_loader:
            vloss, vacc, vcplx = evaluate(model, val_loader, device, ce, args.lambda_cplx)
            rec.update({"val_loss": vloss, "val_acc": vacc, "val_cplx_mse": vcplx})
            msg += f" | val loss {vloss:.4f} | chord acc {vacc:.3f} | cplx mse {vcplx:.4f}"
           
            if vloss < best_val:
                best_val, best_acc, best_epoch = vloss, vacc, epoch
                epochs_since_best = 0
                torch.save({"state_dict": model.state_dict(),
                            "config": {"n_classes": NUM_CLASSES},
                            "val_loss": vloss, "val_acc": vacc, "epoch": epoch},
                           C.CKPT_PATH)
                msg += "  <-- saved best"
            else:
                epochs_since_best += 1
        print(msg)
        history.append(rec)

        if val_loader and epochs_since_best >= args.patience:
            print(f"\nEarly stop: no val improvement for {args.patience} epochs.")
            break

    if not val_loader:
        torch.save({"state_dict": model.state_dict(),
                    "config": {"n_classes": NUM_CLASSES}}, C.CKPT_PATH)
        print(f"\nSaved checkpoint -> {C.CKPT_PATH}")
    else:
        print(f"\nBest model: epoch {best_epoch} | val loss {best_val:.4f} | "
              f"chord acc {best_acc:.3f}")
        print(f"Saved checkpoint -> {C.CKPT_PATH}")

    results_dir = os.path.join(C.ROOT, "mtl", "results")
    os.makedirs(results_dir, exist_ok=True)
    with open(os.path.join(results_dir, "history.json"), "w") as f:
        json.dump(history, f, indent=2)
    print(f"Saved training history -> {os.path.join(results_dir, 'history.json')}")


if __name__ == "__main__":
    main()
