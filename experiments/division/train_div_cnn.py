#!/usr/bin/env python3
"""
Phase C0/C1: 3D CNN that predicts P(divide) from a 3-frame [t-1,t,t+1] nucleus stack.
The SAME Div3DCNN + train_model are used locally (smoke test on the 6-positive local
set) and on Kaggle (real training over all train datasets, thousands of negatives).

Local smoke test:  python3 experiments/division/train_div_cnn.py
  -> loads experiments/division/crops/local_crops.npz, trains a few epochs, confirms the loop
     runs and can fit the positives (proves the code before we spend Kaggle GPU).

Input : crops (N,3,Z,Y,X) float32 (per-frame normalized), labels (N,) in {0,1}
Output: experiments/division/crops/div_cnn_local.pt
"""
import os, sys
import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # skip MPS (3D-conv flaky)


class Div3DCNN(nn.Module):
    """Small 3D CNN: 3 temporal frames as input channels -> P(divide) logit."""
    def __init__(self, ch=(16, 32, 64)):
        super().__init__()
        c0 = 3
        blocks = []
        for c in ch:
            blocks += [nn.Conv3d(c0, c, 3, padding=1), nn.BatchNorm3d(c),
                       nn.ReLU(inplace=True), nn.MaxPool3d(2)]
            c0 = c
        self.features = nn.Sequential(*blocks)
        self.head = nn.Sequential(nn.AdaptiveAvgPool3d(1), nn.Flatten(),
                                  nn.Dropout(0.3), nn.Linear(c0, 1))

    def forward(self, x):
        return self.head(self.features(x)).squeeze(1)      # (B,) logits


def augment(x):
    """x: (B,3,Z,Y,X) tensor. Random flips (Y,X), small intensity jitter, small XY shift.
    Nuclei are orientation-agnostic and detections are ~2um off-center, so this both
    expands the tiny positive set and bridges the GT-centered vs detection-centered gap."""
    if torch.rand(1).item() < 0.5:
        x = x.flip(-1)
    if torch.rand(1).item() < 0.5:
        x = x.flip(-2)
    if torch.rand(1).item() < 0.5:
        x = x.flip(-3)
    x = x * (0.85 + 0.3 * torch.rand(x.size(0), 1, 1, 1, 1, device=x.device))   # gain jitter
    sy, sx = int(torch.randint(-4, 5, (1,))), int(torch.randint(-4, 5, (1,)))    # +/-4 vox shift
    x = torch.roll(x, shifts=(sy, sx), dims=(-2, -1))
    return x


def average_precision(y, p):
    """AP (area under PR curve) without sklearn — robust for rare positives."""
    order = np.argsort(-p); y = y[order]
    tp = np.cumsum(y); fp = np.cumsum(1 - y)
    prec = tp / np.maximum(tp + fp, 1); rec = tp / max(y.sum(), 1)
    ap, prev = 0.0, 0.0
    for r, pr in zip(rec, prec):
        ap += (r - prev) * pr; prev = r
    return float(ap)


def train_model(crops, labels, epochs=40, bs=32, lr=1e-3, val_mask=None, log=print):
    X = torch.tensor(crops, dtype=torch.float32)
    Y = torch.tensor(labels, dtype=torch.float32)
    tr = ~val_mask if val_mask is not None else np.ones(len(labels), bool)
    Xtr, Ytr = X[tr], Y[tr]
    pos_w = torch.tensor([(Ytr == 0).sum() / max((Ytr == 1).sum(), 1)], device=DEV)
    log(f"train {tr.sum()} (pos {int(Ytr.sum())})  pos_weight={pos_w.item():.0f}  dev={DEV}")

    model = Div3DCNN().to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    for ep in range(epochs):
        model.train(); perm = torch.randperm(len(Xtr)); tot = 0.0
        for i in range(0, len(Xtr), bs):
            idx = perm[i:i + bs]
            xb = augment(Xtr[idx].to(DEV)); yb = Ytr[idx].to(DEV)
            opt.zero_grad(); out = model(xb); loss = lossf(out, yb)
            loss.backward(); opt.step(); tot += loss.item() * len(idx)
        if (ep + 1) % 10 == 0 or ep == epochs - 1:
            model.eval()
            with torch.no_grad():
                p = torch.sigmoid(torch.cat([model(X[i:i+64].to(DEV)).cpu()
                                             for i in range(0, len(X), 64)])).numpy()
            ap_tr = average_precision(labels[tr], p[tr])
            msg = f"ep{ep+1:3d} loss={tot/len(Xtr):.3f} AP(train)={ap_tr:.3f}"
            if val_mask is not None and val_mask.sum():
                msg += f" AP(val)={average_precision(labels[val_mask], p[val_mask]):.3f}"
            log(msg)
    return model


if __name__ == "__main__":
    d = np.load(os.path.join(HERE, "crops", "local_crops.npz"), allow_pickle=True)
    crops, labels = d["crops"], d["labels"]
    print(f"SMOKE TEST on {crops.shape} ({labels.sum()} pos) — proves the loop; "
          f"6 positives can't generalize, real training is on Kaggle.")
    model = train_model(crops, labels, epochs=40)
    torch.save(model.state_dict(), os.path.join(HERE, "crops", "div_cnn_local.pt"))
    print("saved experiments/division/crops/div_cnn_local.pt")
