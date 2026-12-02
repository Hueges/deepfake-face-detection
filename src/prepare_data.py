"""Sample a balanced subset from the Kaggle "140k Real and Fake Faces" dataset.

Kaggle layout (inside the zip or the extracted folder):
    real_vs_fake/real-vs-fake/{train,valid,test}/{real,fake}/*.jpg
    real  = FFHQ faces (Flickr), fake = StyleGAN faces, all 256x256 JPEG.

Reads straight from the zip, so the full 140k images never need to be extracted.

    python src/prepare_data.py --source data/140k-real-and-fake-faces.zip
"""
import argparse
import csv
import random
import shutil
import zipfile
from collections import defaultdict
from pathlib import Path

from config import IMG_EXTS, SUBSET

ANCHOR = "real-vs-fake"


def index_members(names: list[str]) -> dict[tuple[str, str], list[str]]:
    """Group file names by (split, class) using the path after 'real-vs-fake/'."""
    index = defaultdict(list)
    for name in names:
        parts = Path(name).parts
        if Path(name).suffix.lower() not in IMG_EXTS or ANCHOR not in parts:
            continue
        i = parts.index(ANCHOR)
        if len(parts) >= i + 4:
            split, cls = parts[i + 1], parts[i + 2]
            if cls in ("real", "fake"):
                index[(split, cls)].append(name)
    return index


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, type=Path, help="Kaggle zip or extracted folder")
    ap.add_argument("--n-train", type=int, default=2000, help="images per class for training")
    ap.add_argument("--n-test", type=int, default=1000, help="images per class for testing")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    is_zip = args.source.suffix == ".zip"
    if is_zip:
        zf = zipfile.ZipFile(args.source)
        names = zf.namelist()
    else:
        names = [str(p.relative_to(args.source)) for p in args.source.rglob("*") if p.is_file()]
    index = index_members(names)
    if not index:
        raise SystemExit(f"No '{ANCHOR}/<split>/<class>/' images found in {args.source}")
    for key in sorted(index):
        print(f"  found {key}: {len(index[key])}")

    rng = random.Random(args.seed)
    plan = {"train": ("train", args.n_train), "test": ("test", args.n_test)}
    rows = []
    for out_split, (src_split, n) in plan.items():
        for cls in ("real", "fake"):
            pool = sorted(index[(src_split, cls)])
            picked = rng.sample(pool, min(n, len(pool)))
            out_dir = SUBSET / out_split / cls
            out_dir.mkdir(parents=True, exist_ok=True)
            for name in picked:
                dst = out_dir / Path(name).name
                if is_zip:
                    with zf.open(name) as src, open(dst, "wb") as f:
                        shutil.copyfileobj(src, f)
                else:
                    shutil.copy(args.source / name, dst)
                rows.append({"split": out_split, "label": cls, "path": str(dst.relative_to(SUBSET)),
                             "source": name})
            print(f"  wrote {len(picked)} -> {out_dir}")

    with open(SUBSET / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(f"Done: {len(rows)} images, manifest at {SUBSET / 'manifest.csv'}")


if __name__ == "__main__":
    main()
