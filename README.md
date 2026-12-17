# Fake Face Detection with Foundation-Model Embeddings

Detecting generated faces (StyleGAN, Stable Diffusion) with **frozen DINOv2 and CLIP
embeddings**, a **linear probe**, and **one-class anomaly detection**, plus the question that
matters most in practice: *does a detector trained on GAN faces catch diffusion faces?*

![examples](figures/examples.png)

## Approach

```
image ──► frozen encoder (DINOv2 ViT-B/14 | CLIP ViT-B/16) ──► embedding (.npy): 768-d DINOv2, 512-d CLIP
                                                                  │
                     ┌────────────────────────────────────────────┼───────────────────────────┐
                     ▼                                            ▼                           ▼
       linear probe (logistic regression)        anomaly detection (fit on REAL only)    UMAP / t-SNE
       supervised: real vs StyleGAN              kNN cosine distance, Mahalanobis
```

* **Why frozen foundation models?** There are only a few thousand images per class. Training
  a single linear layer on top of features learned from 100M+ images is fast, hard to overfit,
  and is known to generalize better to unseen generators than end-to-end CNNs
  ([Ojha et al., CVPR 2023](https://arxiv.org/abs/2302.10174)).
* **Why anomaly detection?** New generators keep appearing; "real" is a stable distribution,
  "fake" is not. A model of real faces alone needs no examples of the attack.
  Its threshold is the 95th percentile of real-train scores, so it uses no fake labels at all.
* **Generalization test.** Every model is trained on real vs StyleGAN only, then tested on
  real vs **SD-Turbo diffusion faces** it has never seen. Diffusion faces are face-detected
  (OpenCV) and cropped to 256×256 JPEG like FFHQ, so framing or format alone cannot give them away.

## Data

| Split | Real | Fake | Source |
|---|---|---|---|
| train | 2,000 | 2,000 | [140k Real and Fake Faces](https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces): FFHQ (real) + StyleGAN (fake) |
| test | 1,000 | 1,000 | same, held-out Kaggle test split |
| test_diffusion | (real from test) | 300 | generated with `stabilityai/sd-turbo` (`src/generate_diffusion.py`) |

Only public research datasets and synthetic faces are used. FFHQ images are under their
original Flickr licenses (CC BY / CC BY-NC / public domain); the dataset itself is for
non-commercial research use. The datasets are not redistributed here; only a few example
thumbnails appear in the figures, for illustration.

## Results

All models are trained on real vs **StyleGAN** only. "diffusion" = 1,000 real test faces + 300
unseen SD-Turbo faces. Decision thresholds: 0.5 for the probe; 95th percentile of real-train scores
for anomaly detectors (≈5% false alarms by design).

| Encoder | Method | Test set | ROC-AUC | F1 | Fake recall | Real FPR |
|---|---|---|---|---|---|---|
| DINOv2 ViT-B/14 | linear probe | StyleGAN | **0.999** | **0.987** | 0.984 | 0.011 |
| DINOv2 ViT-B/14 | linear probe | diffusion | 0.794 | 0.176 | 0.100 | 0.011 |
| CLIP ViT-B/16 | linear probe | StyleGAN | 0.993 | 0.966 | 0.966 | 0.035 |
| CLIP ViT-B/16 | linear probe | diffusion | 0.395 | 0.006 | 0.003 | 0.035 |
| DINOv2 ViT-B/14 | anomaly kNN | StyleGAN | 0.518 | 0.027 | 0.014 | 0.040 |
| DINOv2 ViT-B/14 | anomaly kNN | diffusion | 0.566 | 0.000 | 0.000 | 0.040 |
| DINOv2 ViT-B/14 | anomaly Mahalanobis | StyleGAN | 0.515 | 0.359 | 0.273 | 0.248 |
| DINOv2 ViT-B/14 | anomaly Mahalanobis | diffusion | 0.435 | 0.064 | 0.060 | 0.248 |
| CLIP ViT-B/16 | anomaly kNN | StyleGAN | 0.429 | 0.045 | 0.024 | 0.048 |
| CLIP ViT-B/16 | anomaly kNN | diffusion | **0.782** | 0.220 | 0.143 | 0.048 |
| CLIP ViT-B/16 | anomaly Mahalanobis | StyleGAN | 0.298 | 0.085 | 0.053 | 0.194 |
| CLIP ViT-B/16 | anomaly Mahalanobis | diffusion | 0.712 | 0.359 | 0.360 | 0.194 |

Full numbers: [`results/results.md`](results/results.md), ROC curves: [`figures/roc.png`](figures/roc.png).

### What the results say

1. **In-distribution detection is solved by a linear layer.** Real vs StyleGAN reaches
   0.999 ROC-AUC (DINOv2) and 0.993 (CLIP) from frozen features and a logistic regression.
2. **It does not transfer to a new generator.** The same probes catch **10% (DINOv2) and 0.3% (CLIP)**
   of diffusion faces. CLIP's AUC of 0.40 is *below chance*: to the StyleGAN-trained probe,
   diffusion faces look *more real than real faces*. The probe learned StyleGAN artifacts, not "fakeness".
3. **StyleGAN faces are not anomalies.** A model of real faces alone scores StyleGAN at chance
   (AUC ≈ 0.5), and CLIP-Mahalanobis even scores them as *more typical* than real faces (0.30).
   StyleGAN was trained on FFHQ, the very source of the real images, and the truncation trick
   pulls samples toward the average face. Semantically, the fakes sit inside the real distribution.
4. **Diffusion faces are a semantic outlier, and CLIP sees it.** CLIP kNN anomaly detection, never trained
   on any fake, ranks diffusion faces at 0.78 AUC, so it generalizes better than the supervised
   CLIP probe (0.40). The UMAP below shows why: diffusion faces form their own cluster (a "look":
   smoother skin, studio lighting), while StyleGAN faces are fully mixed with real ones.
5. **The fake signal is a small direction, not the main structure.** UMAP does *not* separate real
   from StyleGAN, yet a linear probe does almost perfectly. The artifact lives in a low-variance
   direction that unsupervised projections ignore.

![embeddings](figures/embeddings_umap.png)

**Takeaway:** a high in-distribution score says little about robustness. Supervised detectors learn
generator-specific artifacts. One-class models catch *semantic* shifts but miss fakes drawn from the
real distribution. A practical system needs both, plus training data from many generators.

### Where does the model look? (DINOv2 patch contributions)

The probe is trained on the mean of DINOv2 patch tokens, so the image logit is *exactly* the
average of per-patch linear terms; each patch's term is its contribution (no gradients, unlike Grad-CAM).
For StyleGAN fakes the evidence sits mostly in the **background and hair edges** (red), where StyleGAN is
known to produce incoherent textures. The face itself is nearly neutral. Diffusion faces get no
red patches at all, which is the generalization failure seen locally.

![heatmap](figures/patch_heatmap.png)

### Frequency spectrum

Mean log-magnitude FFT and difference from real. StyleGAN differs from real only by noise-level amounts
in these JPEG-compressed images. Diffusion faces have clearly **less high-frequency energy**
(blue toward the borders): they are smoother. This matches the image statistics (variance of
Laplacian: real 1122, StyleGAN 1006, diffusion 446).

![spectrum](figures/spectrum.png)

### Controlling for confounders

A detector should not win on *how a file was saved*. Checked before trusting any number:
all groups are 256×256; diffusion faces are face-detected and cropped to FFHQ-like framing;
JPEG quality was matched by reading the quantization tables (Kaggle images use quality 95,
and the diffusion faces were re-generated at 95 after a first version used 90).

## Run it

```bash
conda create -n fakefaces python=3.11 && conda activate fakefaces
pip install -r requirements.txt -r requirements-diffusion.txt

# Kaggle API token in ~/.kaggle/kaggle.json, then:
kaggle datasets download -d xhlulu/140k-real-and-fake-faces -p data/
./run_all.sh          # ~30 min on an Apple M2
```

| Step | Script | Output |
|---|---|---|
| Sample balanced subset from the zip | `src/prepare_data.py` | `data/subset/` |
| Generate diffusion faces | `src/generate_diffusion.py` | `data/subset/test_diffusion/` |
| Examples, image stats, FFT spectrum | `src/explore.py` | `figures/examples.png`, `figures/spectrum.png` |
| DINOv2 + CLIP embeddings | `src/extract.py` | `features/{model}/{split}/X.npy` |
| Probe, anomaly detection, generalization | `src/evaluate.py` | `results/results.md`, `figures/roc.png` |
| UMAP / t-SNE | `src/visualize.py` | `figures/embeddings_*.png` |
| Patch heatmap | `src/heatmap.py` | `figures/patch_heatmap.png` |


