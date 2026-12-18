# Dissolved Gas Analyser: source-held-out evaluation and an ESP32 implementation

Code, results, ESP32 firmware and manuscript for

> Harish Kumar M., Jacob Raglend I. and J. Belwin Edward, "Source-Held-Out Evaluation
> of Machine-Learning DGA Diagnosis With an ESP32 Implementation," submitted to *IEEE Transactions on Dielectrics and Electrical
> Insulation*.

Machine-learning classifiers for dissolved gas analysis (DGA) of transformer oil are
usually scored on random splits of pooled records. This repository measures how much
that inflates their accuracy, compares them with the Duval Triangle and Pentagon on
transformers and data sources they have not seen, and runs a small hybrid model on an
ESP32.

## Main results

| Evaluation (same 500-tree random forest) | Accuracy |
| --- | --- |
| Random five-fold cross-validation, all records pooled | 81.8% |
| Grouped cross-validation, transformers kept apart | 64.0% |
| Whole data sources held out | 40.2% |
| Duval Triangle 1 on the same held-out records | 52.1% |

| IEC TC 10 external test (116 inspected cases) | Accuracy |
| --- | --- |
| Duval Triangle 1 | 85.3% |
| Duval Pentagon 1 | 81.0% |
| Hybrid edge model, exported to the ESP32 | 81.0% (20-seed mean 83.3%) |

- A size-matched control shows that the drop on unseen sources comes from the change
  of source, not from the smaller training set.
- Weighting every source equally adds 7.2 points on IEC TC 10 (mean of 20 seeds), but
  no learned model beats the Duval methods on unseen sources.
- On 69 transformers with abnormal gas and no diagnosed fault, the hybrid model named
  a fault in 64, so a monitor needs a fault-detection stage before any classifier.

On an ESP32-D0WD-V3 the exported model reproduces the Python model on all 116 IEC TC 10
cases (largest probability difference 1.8e-7):

| Clock | Time per diagnosis | Duval Triangle alone | Extra energy per diagnosis |
| --- | --- | --- | --- |
| 240 MHz | 207.5 µs | 1.9 µs | 19.0 µJ |
| 160 MHz | 247.1 µs | 2.7 µs | 18.4 µJ |
| 80 MHz | 368.0 µs | 5.3 µs | 17.5 µJ |

Model arrays: 60,776 bytes of flash. Stack: 936 bytes. No heap use.

## Repository layout

```
analysis/     Python pipeline: dataset, experiments, figures, model export
firmware/
  DGA_ESP32_Test/   Arduino sketch with the single-precision model and 116 test cases
  host_test/        harness to run the same C code on a PC
results/      every number in the paper (CSV/JSON) and the four figures
  revision/   control experiments added after internal review (R*, F*)
  esp32/      measurements made on the board
paper/        LaTeX source (IEEE TDEI template), figures and compiled PDF
data/         how to obtain the input file (not redistributed here)
legacy/       first prototype, trained on synthetic data; not used in the paper
```

`results/README.md` lists which file holds which result.

## Data

The input is `data/dga_provenance.csv` from the public PICL compilation
(https://github.com/yhtang714/PICL-for-Risk-Aware-Transformer-Fault-Diagnosis-from-Dissolved-Gas-Analysis,
commit ec96242). It combines the IEC TC 10 database, an IEEE DataPort dataset, three
utility case books and published cases, and records for every row the transformer, the
source and how the label was obtained. See `data/README.md`. The compilation has no
licence file, so neither it nor the cleaned dataset derived from it is included here.

## Reproduce

Tested with Python 3.13 and scikit-learn 1.9.1 on Linux; results are deterministic (seed 42).
The script needs `bash` and `gcc`, which compiles the exported C model to check it against
Python (on Windows, run it under WSL).

```
pip install -r requirements.txt
bash analysis/run_all.sh data/dga_provenance.csv
```

This rewrites `results/` and the model files in `firmware/DGA_ESP32_Test/`, in about
17 minutes on two CPU cores. It also writes `results/dga_clean.csv`,
`results/edge_model.joblib` and `results/firmware/` (the double-precision export), which
are not committed.

To diagnose one sample on a PC after a run:

```
python analysis/dga_predict.py results/edge_model.joblib  H2 CH4 C2H2 C2H4 C2H6   # ppm
```

## Firmware

1. Install "esp32 by Espressif Systems" in the Arduino IDE Boards Manager.
2. Open `firmware/DGA_ESP32_Test/DGA_ESP32_Test.ino`, select *ESP32 Dev Module* (or an
   ESP32-S3), upload, and open the Serial Monitor at 115200 baud.
3. With `#define AUTO_POWER_LOOP 0` the board checks all 116 cases against Python
   (expect `RESULT: PASS`), times the model and the Duval Triangle at 240, 160 and
   80 MHz, and reports stack and heap use.
4. With `AUTO_POWER_LOOP 1` the board, powered at its 5 V pin through a multimeter and
   without USB, repeats 15 s idle and 15 s of diagnoses at each clock for current
   measurement. The onboard LED blinks 3, 2 or 1 times before the idle phase at 240, 160
   or 80 MHz, and flashes once for 1 s before the inference phase.

ESP32 chips without a floating-point unit (ESP32-C3, ESP32-S2) will run the code, but
far more slowly.

To use the model in another program, copy `dga_infer.c`, `dga_infer.h` and
`dga_model.h` and call:

```c
dga_result_t r = dga_diagnose(h2, ch4, c2h2, c2h4, c2h6);   /* ppm */
/* r.cls: 0..5 = PD, D1, D2, T1, T2, T3, or DGA_LAB (take an oil sample)
   r.source: DGA_SRC_MODEL, or DGA_SRC_DUVAL when confidence < 0.5
   r.prob[]: calibrated class probabilities */
```

To check the same code on a PC:

```
gcc -O2 -std=c99 -I firmware/DGA_ESP32_Test -o dga_test \
    firmware/DGA_ESP32_Test/dga_infer.c firmware/host_test/test_harness.c -lm
echo "1000 100 5 50 20" | ./dga_test
```

**The model classifies the type of a fault; it does not decide whether there is one.**
Check gas levels and rates of increase first (for example against IEEE C57.104-2019).
This is research code, not a protection device.

## Paper

`paper/` holds the manuscript (without the author biographies) and builds with two
runs of `pdflatex dga_paper.tex`. It uses the IEEE TDEI template files
(`ieeecolor.cls`, `tdei.sty`, logo), which belong to IEEE.

## Legacy prototype

`legacy/` holds the first version of the project: a generator of synthetic DGA records,
a random forest trained on them, and a predictor. It is kept for the record; the paper
and the current code replace it entirely.

## Citation

See `CITATION.cff`. Please also cite the PICL compilation and the original data sources
listed in the paper.

## Licence

The code, firmware and results are released under the MIT License (see `LICENSE`).
The input data are not part of this repository and remain under their owners'
terms; the IEEE class and style files in `paper/` are covered by IEEE's terms.
