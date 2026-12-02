"""Train and evaluate on the saved embeddings.

1. Linear probe (logistic regression), supervised, real vs StyleGAN.
2. Anomaly detection: fit on REAL train faces only, flag anything far from them.
   - kNN: mean cosine distance to the k nearest real training faces
   - Mahalanobis: distance under a Gaussian fitted to real faces (Ledoit-Wolf shrinkage)
   Decision threshold = 95th percentile of real-train scores (uses no fake labels).
3. Generalization: models trained on GAN faces, tested on real test + diffusion fakes.

    python src/evaluate.py
"""
import json

import matplotlib.pyplot as plt
import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import FEATURES, FIGURES, MODELS, RESULTS


def load(model: str, split: str):
    d = FEATURES / model / split
    if not (d / "X.npy").exists():
        return None, None
    X = np.load(d / "X.npy")
    X = X / np.linalg.norm(X, axis=1, keepdims=True)  # L2-normalize: cosine geometry
    return X, np.load(d / "y.npy")


def metrics(y, score, pred) -> dict:
    return {
        "roc_auc": round(float(roc_auc_score(y, score)), 4),
        "f1": round(float(f1_score(y, pred)), 4),
        "acc": round(float(accuracy_score(y, pred)), 4),
        "fake_recall": round(float(pred[y == 1].mean()), 4),
        "real_fpr": round(float(pred[y == 0].mean()), 4),
    }


class KNNScorer:
    def __init__(self, k=5):
        self.k = k

    def fit(self, X):
        self.nn = NearestNeighbors(n_neighbors=self.k + 1, metric="cosine").fit(X)
        d, _ = self.nn.kneighbors(X)
        self.train_scores = d[:, 1:].mean(1)  # drop self-match
        return self

    def score(self, X):
        d, _ = self.nn.kneighbors(X, n_neighbors=self.k)
        return d.mean(1)


class MahalanobisScorer:
    def fit(self, X):
        self.cov = LedoitWolf().fit(X)
        self.train_scores = self.cov.mahalanobis(X)
        return self

    def score(self, X):
        return self.cov.mahalanobis(X)


def eval_sets(model: str):
    """Evaluation sets: in-distribution test, and real test + diffusion fakes."""
    Xte, yte = load(model, "test")
    sets = {"stylegan": (Xte, yte)}
    Xd, _ = load(model, "test_diffusion")
    if Xd is not None:
        real = yte == 0
        sets["diffusion"] = (np.vstack([Xte[real], Xd]),
                             np.concatenate([yte[real], np.ones(len(Xd), dtype=int)]))
    return sets


def run_model(model: str):
    Xtr, ytr = load(model, "train")
    if Xtr is None:
        return None, None
    sets = eval_sets(model)
    results, curves = {}, {}

    probe = make_pipeline(StandardScaler(), LogisticRegressionCV(
        Cs=np.logspace(-4, 1, 11), cv=5, scoring="roc_auc", max_iter=5000))
    probe.fit(Xtr, ytr)
    results["linear_probe"] = {}
    for name, (X, y) in sets.items():
        s = probe.predict_proba(X)[:, 1]
        results["linear_probe"][name] = metrics(y, s, (s >= 0.5).astype(int))
        curves[("linear_probe", name)] = roc_curve(y, s)[:2]

    real_tr = Xtr[ytr == 0]
    for aname, scorer in [("anomaly_knn", KNNScorer(k=5)), ("anomaly_mahalanobis", MahalanobisScorer())]:
        scorer.fit(real_tr)
        thr = np.percentile(scorer.train_scores, 95)
        results[aname] = {}
        for name, (X, y) in sets.items():
            s = scorer.score(X)
            results[aname][name] = metrics(y, s, (s > thr).astype(int))
            curves[(aname, name)] = roc_curve(y, s)[:2]
    return results, curves


def roc_figure(all_curves: dict):
    models = [m for m in all_curves if all_curves[m]]
    fig, axes = plt.subplots(1, len(models), figsize=(6 * len(models), 5), squeeze=False)
    for ax, m in zip(axes[0], models):
        for (method, test_set), (fpr, tpr) in all_curves[m].items():
            ax.plot(fpr, tpr, ls="-" if test_set == "stylegan" else "--",
                    label=f"{method} / {test_set}")
        ax.plot([0, 1], [0, 1], color="grey", lw=0.8)
        ax.set(title=f"{m}: ROC", xlabel="FPR (real flagged as fake)", ylabel="TPR (fakes caught)")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "roc.png", dpi=110)
    plt.close(fig)


def markdown_table(all_results: dict) -> str:
    lines = ["| Encoder | Method | Test set | ROC-AUC | F1 | Acc | Fake recall | Real FPR |",
             "|---|---|---|---|---|---|---|---|"]
    for m, res in all_results.items():
        for method, by_set in res.items():
            for test_set, r in by_set.items():
                lines.append(f"| {m} | {method} | {test_set} | {r['roc_auc']:.3f} | {r['f1']:.3f} | "
                             f"{r['acc']:.3f} | {r['fake_recall']:.3f} | {r['real_fpr']:.3f} |")
    return "\n".join(lines)


def main():
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    all_results, all_curves = {}, {}
    for m in MODELS:
        res, curves = run_model(m)
        if res is not None:
            arch = (FEATURES / m / "train" / "arch.txt").read_text()
            all_results[f"{m} ({arch})"], all_curves[m] = res, curves
    if not all_results:
        raise SystemExit("No features found; run src/extract.py first.")
    (RESULTS / "results.json").write_text(json.dumps(all_results, indent=2))
    table = markdown_table(all_results)
    (RESULTS / "results.md").write_text(table + "\n")
    roc_figure(all_curves)
    print(table)


if __name__ == "__main__":
    main()
