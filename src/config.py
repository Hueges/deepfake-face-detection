"""Shared paths and helpers."""
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SUBSET = DATA / "subset"          # data/subset/{split}/{real,fake}/*.jpg
FEATURES = ROOT / "features"      # features/{model}/{split}/{X.npy,y.npy,paths.txt}
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

LABELS = {"real": 0, "fake": 1}
# "test_diffusion" holds only diffusion-generated fakes; at evaluation time it is
# paired with the real images from "test" (generalization to an unseen generator).
SPLITS = ["train", "test", "test_diffusion"]
MODELS = ["dinov2", "clip"]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def list_images(folder: Path) -> list[Path]:
    if not folder.exists():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXTS)
