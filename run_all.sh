#!/usr/bin/env bash
# Full pipeline. Expects the Kaggle zip at data/140k-real-and-fake-faces.zip
set -euo pipefail
cd "$(dirname "$0")"
python src/prepare_data.py --source data/140k-real-and-fake-faces.zip --n-train 2000 --n-test 1000
[ -d data/subset/test_diffusion/fake ] || python src/generate_diffusion.py --n 300
python src/explore.py
python src/extract.py
python src/evaluate.py
python src/visualize.py
python src/heatmap.py
