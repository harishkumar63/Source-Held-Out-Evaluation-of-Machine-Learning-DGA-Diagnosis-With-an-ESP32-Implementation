#!/usr/bin/env bash
# Reproduce every result, figure and the ESP32 firmware from the raw provenance file.
# Usage (from anywhere):  bash analysis/run_all.sh path/to/dga_provenance.csv [out_dir]
# Default out_dir is results/ at the repository root. A full run takes about
# 15 minutes on two CPU cores.
set -euo pipefail
SRC="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="$(mkdir -p "${2:-$HERE/../results}" && cd "${2:-$HERE/../results}" && pwd)"
cd "$HERE"
export PYTHONPATH="$HERE${PYTHONPATH:+:$PYTHONPATH}"   # scripts import dga_core from this folder

python build_dataset.py   "$SRC" "$OUT"                    # dataset + Table I
python run_experiments.py "$OUT/dga_clean.csv" "$OUT"      # E1-E6
python model_selection.py "$OUT/dga_clean.csv" "$OUT"      # E7  model selection
python robustness.py      "$OUT/dga_clean.csv" "$OUT"      # E8  sensor error
python protocol_effect.py "$OUT/dga_clean.csv" "$OUT"      # E9  five protocols
python export_esp32.py    "$OUT/dga_clean.csv" "$OUT"      # double-precision C + edge_model.joblib
python make_figures.py    "$OUT"                            # Figs. 1, 3, 4
python revision_experiments.py "$OUT/dga_clean.csv" "$SRC" "$OUT/revision"   # R1-R8
python final_checks.py    "$OUT/dga_clean.csv" "$OUT/revision"               # F1-F3
python make_revision_figures.py "$OUT/revision" "$OUT/figures"               # Fig. 2
python firmware_tools.py  "$OUT" "$OUT/dga_clean.csv" "$HERE/../firmware/DGA_ESP32_Test" "$SRC" "$OUT/revision"  # float32 sketch files + R9 check
