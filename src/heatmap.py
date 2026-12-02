"""Patch-level "where does it look fake?" heatmap from DINOv2 patch tokens.

A linear probe is trained on the MEAN of the patch tokens. Because both the mean and
the probe are linear, the image logit is exactly the average of per-patch logits:
    logit(img) = mean_i  w . (p_i - mu) / sigma  + b
so each patch's term is its contribution to the decision, with no gradients needed
(unlike Grad-CAM).

    python src/heatmap.py
"""
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from config import FIGURES, LABELS, SUBSET, get_device, list_images
from encoders import Encoder


def patch_feats(enc, paths, bs=32):
    out = []
    for i in tqdm(range(0, len(paths), bs), desc="patch tokens"):
        x = torch.stack([enc.transform(Image.open(p).convert("RGB")) for p in paths[i:i + bs]])
        out.append(enc.patch_tokens(x).float().cpu().numpy())
    return np.concatenate(out)  # (N, P, D)


def main(n_train: int = 1000, n_show: int = 5):
    enc = Encoder("dinov2", get_device())
    tr_paths, tr_y = [], []
    for cls, label in LABELS.items():
        ps = list_images(SUBSET / "train" / cls)[:n_train]
        tr_paths += ps
        tr_y += [label] * len(ps)
    P = patch_feats(enc, tr_paths)
    scaler = StandardScaler().fit(P.mean(1))
    clf = LogisticRegression(C=0.1, max_iter=5000).fit(scaler.transform(P.mean(1)), tr_y)
    w = clf.coef_[0] / scaler.scale_

    rows = [("real", SUBSET / "test" / "real"), ("fake (StyleGAN)", SUBSET / "test" / "fake"),
            ("fake (diffusion)", SUBSET / "test_diffusion" / "fake")]
    rows = [(n, list_images(f)[:n_show]) for n, f in rows if list_images(f)]
    show = [p for _, ps in rows for p in ps]
    Pt = patch_feats(enc, show)
    contrib = (Pt - scaler.mean_) @ w                      # (N, P) per-patch logit terms
    prob = 1 / (1 + np.exp(-(contrib.mean(1) + clf.intercept_[0])))
    side = int(np.sqrt(contrib.shape[1]))
    lim = np.abs(contrib).max()

    fig, axes = plt.subplots(len(rows), n_show, figsize=(2.6 * n_show, 2.8 * len(rows)), squeeze=False)
    k = 0
    for r, (name, ps) in enumerate(rows):
        for c in range(n_show):
            ax = axes[r, c]
            ax.axis("off")
            if c >= len(ps):
                continue
            img = Image.open(ps[c]).convert("RGB").resize((224, 224))
            ax.imshow(img)
            ax.imshow(contrib[k].reshape(side, side), cmap="coolwarm", vmin=-lim, vmax=lim,
                      alpha=0.5, extent=(0, 224, 224, 0), interpolation="bilinear")
            ax.set_title(f"{name}\np(fake)={prob[k]:.2f}", fontsize=8)
            k += 1
    fig.suptitle("DINOv2 patch contributions (red = pushes toward fake)")
    fig.tight_layout()
    fig.savefig(FIGURES / "patch_heatmap.png", dpi=110)
    print("saved", FIGURES / "patch_heatmap.png")


if __name__ == "__main__":
    main()
