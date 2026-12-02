"""Extract embeddings for every split and save them as .npy.

    python src/extract.py                      # both models, all splits that exist
    python src/extract.py --models clip --clip-arch ViT-L-14
"""
import argparse

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from config import FEATURES, LABELS, MODELS, SPLITS, SUBSET, get_device, list_images
from encoders import Encoder


class ImageFolder(Dataset):
    def __init__(self, items, transform):
        self.items, self.transform = items, transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        return self.transform(Image.open(path).convert("RGB")), label


def split_items(split: str):
    items = []
    for cls, label in LABELS.items():
        items += [(p, label) for p in list_images(SUBSET / split / cls)]
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    ap.add_argument("--clip-arch", default=None, help="e.g. ViT-L-14 (default ViT-B-16)")
    ap.add_argument("--dino-arch", default=None, help="e.g. dinov2_vitl14 (default vitb14)")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    device = get_device()
    print("device:", device)
    for name in args.models:
        arch = args.clip_arch if name == "clip" else args.dino_arch
        enc = Encoder(name, device, arch)
        for split in SPLITS:
            items = split_items(split)
            if not items:
                continue
            loader = DataLoader(ImageFolder(items, enc.transform), batch_size=args.batch_size,
                                num_workers=args.workers)
            feats, labels = [], []
            for x, y in tqdm(loader, desc=f"{name}/{split}"):
                feats.append(enc.embed(x).float().cpu().numpy())
                labels.append(y.numpy())
            out = FEATURES / name / split
            out.mkdir(parents=True, exist_ok=True)
            np.save(out / "X.npy", np.concatenate(feats).astype(np.float32))
            np.save(out / "y.npy", np.concatenate(labels))
            (out / "paths.txt").write_text("\n".join(str(p) for p, _ in items))
            (out / "arch.txt").write_text(enc.arch)
            print(f"  saved {out}  X={np.concatenate(feats).shape}")
        del enc
        if device.type == "mps":
            torch.mps.empty_cache()


if __name__ == "__main__":
    main()
