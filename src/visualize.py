"""2-D projections (UMAP and t-SNE) of the test embeddings, one panel per encoder.

    python src/visualize.py
"""
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from config import FIGURES, MODELS
from evaluate import load

COLORS = {"real": "#2a78d6", "fake (StyleGAN)": "#e3502b", "fake (diffusion)": "#1a9a5c"}


def groups(model: str, n: int, rng):
    Xte, yte = load(model, "test")
    if Xte is None:
        return None
    out = {}
    for name, X in [("real", Xte[yte == 0]), ("fake (StyleGAN)", Xte[yte == 1]),
                    ("fake (diffusion)", load(model, "test_diffusion")[0])]:
        if X is not None and len(X):
            out[name] = X[rng.permutation(len(X))[:n]]
    return out


def project(X, method: str, seed=0):
    X = PCA(n_components=50, random_state=seed).fit_transform(X)
    if method == "umap":
        import umap
        return umap.UMAP(n_neighbors=30, min_dist=0.1, metric="cosine", random_state=seed).fit_transform(X)
    return TSNE(perplexity=30, init="pca", random_state=seed).fit_transform(X)


def main(n_per_group: int = 800):
    rng = np.random.default_rng(0)
    data = {m: g for m in MODELS if (g := groups(m, n_per_group, rng))}
    for method in ("umap", "tsne"):
        fig, axes = plt.subplots(1, len(data), figsize=(6.5 * len(data), 6), squeeze=False)
        for ax, (m, g) in zip(axes[0], data.items()):
            Z = project(np.vstack(list(g.values())), method)
            i = 0
            for name, X in g.items():
                ax.scatter(*Z[i:i + len(X)].T, s=6, alpha=0.6, c=COLORS[name], label=name)
                i += len(X)
            ax.set_title(f"{m} embeddings ({method.upper()})")
            ax.set_xticks([]), ax.set_yticks([])
            ax.legend(markerscale=3)
        fig.tight_layout()
        fig.savefig(FIGURES / f"embeddings_{method}.png", dpi=110)
        plt.close(fig)
        print("saved", FIGURES / f"embeddings_{method}.png")


if __name__ == "__main__":
    main()
