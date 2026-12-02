"""Generate a few hundred diffusion faces for the generalization test (GAN -> diffusion).

Uses SD-Turbo (1-step distilled Stable Diffusion, runs in ~1-2 s/image on Apple Silicon).
Each image is face-detected with OpenCV and cropped/resized to 256x256 JPEG, roughly
matching the FFHQ/StyleGAN framing, so the detector cannot win on framing or format alone.

    pip install -r requirements-diffusion.txt
    python src/generate_diffusion.py --n 300

Note: SD-Turbo weights are under the Stability AI Community License (research /
non-commercial use is fine). Generated faces are synthetic; no real person's data.
"""
import argparse
import itertools
import random

import cv2
import numpy as np
import torch
from PIL import Image

from config import SUBSET, get_device

AGES = ["young", "middle-aged", "elderly", "teenage", "thirty-year-old"]
PEOPLE = ["woman", "man"]
ORIGINS = ["East Asian", "South Asian", "Black", "white", "Hispanic", "Middle Eastern"]
DETAILS = ["smiling", "neutral expression", "with glasses", "with a beard", "with curly hair",
           "with short hair", "laughing", "serious expression"]
LIGHT = ["soft natural light", "outdoor daylight", "indoor lighting", "studio lighting"]

CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def face_crop(img: Image.Image, out_size=256, margin=1.0):
    """Square crop around the largest detected face (FFHQ-like framing), or None."""
    arr = np.array(img)
    faces = CASCADE.detectMultiScale(cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY), 1.1, 5, minSize=(80, 80))
    if len(faces) == 0:
        return None
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    cx, cy, side = x + w / 2, y + h / 2, int(max(w, h) * (1 + 2 * margin))
    side = min(side, *arr.shape[:2])
    x0 = int(np.clip(cx - side / 2, 0, arr.shape[1] - side))
    y0 = int(np.clip(cy - side / 2, 0, arr.shape[0] - side))
    return img.crop((x0, y0, x0 + side, y0 + side)).resize((out_size, out_size), Image.LANCZOS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--model", default="stabilityai/sd-turbo")
    ap.add_argument("--steps", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from diffusers import AutoPipelineForText2Image
    device = get_device()
    # fp16 weights halve the download; compute in fp32 (fp16 VAE on MPS can give black images)
    pipe = AutoPipelineForText2Image.from_pretrained(
        args.model, variant="fp16", torch_dtype=torch.float32).to(device)
    pipe.set_progress_bar_config(disable=True)

    prompts = [f"head and shoulders portrait photo of a {a} {o} {p}, {d}, face centered, looking at the camera, "
               f"{l}, photorealistic, sharp focus"
               for a, p, o, d, l in itertools.product(AGES, PEOPLE, ORIGINS, DETAILS, LIGHT)]
    rng = random.Random(args.seed)
    rng.shuffle(prompts)

    out = SUBSET / "test_diffusion" / "fake"
    out.mkdir(parents=True, exist_ok=True)
    saved, tried = len(list(out.glob("*.jpg"))), 0
    while saved < args.n and tried < 3 * args.n:
        g = torch.Generator("cpu").manual_seed(args.seed + tried)
        img = pipe(prompts[tried % len(prompts)], num_inference_steps=args.steps,
                   guidance_scale=0.0, height=512, width=512, generator=g).images[0]
        tried += 1
        crop = face_crop(img)
        if crop is None:
            continue
        crop.save(out / f"sdturbo_{saved:04d}.jpg", quality=95)  # same JPEG quality as the Kaggle images (checked quantization tables)
        saved += 1
        if saved % 25 == 0:
            print(f"  {saved}/{args.n} saved ({tried} generated)")
    print(f"Done: {saved} faces in {out}")


if __name__ == "__main__":
    main()
