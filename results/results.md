| Encoder | Method | Test set | ROC-AUC | F1 | Acc | Fake recall | Real FPR |
|---|---|---|---|---|---|---|---|
| dinov2 (dinov2_vitb14) | linear_probe | stylegan | 0.999 | 0.987 | 0.987 | 0.984 | 0.011 |
| dinov2 (dinov2_vitb14) | linear_probe | diffusion | 0.794 | 0.176 | 0.784 | 0.100 | 0.011 |
| dinov2 (dinov2_vitb14) | anomaly_knn | stylegan | 0.518 | 0.027 | 0.487 | 0.014 | 0.040 |
| dinov2 (dinov2_vitb14) | anomaly_knn | diffusion | 0.566 | 0.000 | 0.739 | 0.000 | 0.040 |
| dinov2 (dinov2_vitb14) | anomaly_mahalanobis | stylegan | 0.515 | 0.359 | 0.512 | 0.273 | 0.248 |
| dinov2 (dinov2_vitb14) | anomaly_mahalanobis | diffusion | 0.435 | 0.064 | 0.592 | 0.060 | 0.248 |
| clip (ViT-B-16) | linear_probe | stylegan | 0.993 | 0.966 | 0.966 | 0.966 | 0.035 |
| clip (ViT-B-16) | linear_probe | diffusion | 0.395 | 0.006 | 0.743 | 0.003 | 0.035 |
| clip (ViT-B-16) | anomaly_knn | stylegan | 0.429 | 0.045 | 0.488 | 0.024 | 0.048 |
| clip (ViT-B-16) | anomaly_knn | diffusion | 0.782 | 0.220 | 0.765 | 0.143 | 0.048 |
| clip (ViT-B-16) | anomaly_mahalanobis | stylegan | 0.298 | 0.085 | 0.429 | 0.053 | 0.194 |
| clip (ViT-B-16) | anomaly_mahalanobis | diffusion | 0.712 | 0.359 | 0.703 | 0.360 | 0.194 |
