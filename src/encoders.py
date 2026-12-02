"""Frozen foundation-model image encoders: DINOv2 (torch.hub) and CLIP (open_clip)."""
import torch
import torchvision.transforms as T

IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

DEFAULT_ARCH = {
    "dinov2": "dinov2_vitb14",   # ViT-B/14, self-supervised (LVD-142M)
    "clip": "ViT-B-16",          # ViT-B/16, image-text contrastive (OpenAI WIT-400M)
}


class Encoder:
    """Wraps a frozen backbone. `embed(x)` returns one global vector per image."""

    def __init__(self, name: str, device: torch.device, arch: str | None = None):
        self.name, self.device = name, device
        self.arch = arch or DEFAULT_ARCH[name]
        if name == "dinov2":
            self.model = torch.hub.load("facebookresearch/dinov2", self.arch)
            self.transform = T.Compose([
                T.Resize(224, interpolation=T.InterpolationMode.BICUBIC),
                T.CenterCrop(224),
                T.ToTensor(),
                T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ])
        elif name == "clip":
            import open_clip
            self.model, _, self.transform = open_clip.create_model_and_transforms(
                self.arch, pretrained="openai")
        else:
            raise ValueError(name)
        self.model.eval().to(device)

    @torch.inference_mode()
    def embed(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.device)
        if self.name == "dinov2":
            return self.model(x)              # normalized CLS token
        return self.model.encode_image(x)     # CLIP image embedding (projected)

    @torch.inference_mode()
    def patch_tokens(self, x: torch.Tensor) -> torch.Tensor:
        """DINOv2 only: (B, N_patches, D) normalized patch tokens, for heatmaps."""
        assert self.name == "dinov2"
        return self.model.forward_features(x.to(self.device))["x_norm_patchtokens"]
