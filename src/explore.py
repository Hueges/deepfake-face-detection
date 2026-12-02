"""Look at the data: example grid, basic image statistics, and average frequency spectrum.

The spectrum plot is the classic way to show GAN artifacts: upsampling layers in the
generator leave periodic high-frequency patterns that natural photos do not have.

    python src/explore.py
"""
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from config import FIGURES, SUBSET, list_images

GROUPS = {  # name -> folder
    "real": SUBSET / "test" / "real",
    "fake (StyleGAN)": SUBSET / "test" / "fake",
    "fake (diffusion)": SUBSET / "test_diffusion" / "fake",
}


def example_grid(groups: dict, n: int = 8):
    groups = {k: list_images(v)[:n] for k, v in groups.items()}
    groups = {k: v for k, v in groups.items() if v}
    fig, axes = plt.subplots(len(groups), n, figsize=(2 * n, 2.2 * len(groups)), squeeze=False)
    for r, (name, paths) in enumerate(groups.items()):
        for c in range(n):
            ax = axes[r, c]
            ax.axis("off")
            if c < len(paths):
                ax.imshow(Image.open(paths[c]).convert("RGB"))
        axes[r, 0].set_title(name, loc="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIGURES / "examples.png", dpi=110)
    plt.close(fig)


def image_stats(groups: dict, n: int = 500) -> pd.DataFrame:
    rows = []
    for name, folder in groups.items():
        for p in list_images(folder)[:n]:
            img = cv2.imread(str(p))  # BGR uint8
            if img is None:
                continue
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            rows.append({
                "group": name, "h": img.shape[0], "w": img.shape[1],
                "file_kb": p.stat().st_size / 1024,
                "brightness": gray.mean(),
                "sharpness": cv2.Laplacian(gray, cv2.CV_64F).var(),  # variance of Laplacian
            })
    return pd.DataFrame(rows)


def mean_spectrum(folder, n: int = 300, size: int = 256) -> np.ndarray | None:
    paths = list_images(folder)[:n]
    if not paths:
        return None
    acc = np.zeros((size, size))
    for p in paths:
        g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        g = cv2.resize(g, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
        g -= g.mean()
        acc += np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(g))))
    return acc / len(paths)


def spectrum_figure(groups: dict):
    specs = {k: mean_spectrum(v) for k, v in groups.items()}
    specs = {k: v for k, v in specs.items() if v is not None}
    if "real" not in specs:
        return
    fig, axes = plt.subplots(2, len(specs), figsize=(4 * len(specs), 8), squeeze=False)
    for c, (name, s) in enumerate(specs.items()):
        axes[0, c].imshow(s, cmap="inferno")
        axes[0, c].set_title(f"{name}\nmean log |FFT|")
        diff = s - specs["real"]
        lim = np.abs(diff).max() or 1
        axes[1, c].imshow(diff, cmap="coolwarm", vmin=-lim, vmax=lim)
        axes[1, c].set_title(f"{name} minus real")
        for ax in axes[:, c]:
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(FIGURES / "spectrum.png", dpi=110)
    plt.close(fig)


def main():
    FIGURES.mkdir(exist_ok=True)
    example_grid(GROUPS)
    df = image_stats(GROUPS)
    print(df.groupby("group").agg(["mean", "std"]).round(1).to_string())
    print("\nResolutions:\n", df.groupby(["group", "h", "w"]).size().to_string())
    spectrum_figure(GROUPS)
    print(f"\nSaved {FIGURES / 'examples.png'} and {FIGURES / 'spectrum.png'}")


if __name__ == "__main__":
    main()
