#!/usr/bin/env bash
# Reproduces every result and figure in the paper.
set -euo pipefail
cd "$(dirname "$0")"

python code/get_data.py
for d in ulb paysim; do
    python code/benchmark.py "$d"
    python code/bootstrap.py "$d"
    python code/refitting.py "$d"
done
python code/bin_sensitivity.py
python code/figures.py
