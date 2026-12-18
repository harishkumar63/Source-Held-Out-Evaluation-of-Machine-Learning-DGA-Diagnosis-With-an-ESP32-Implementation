"""build_dataset.py - build the labelled DGA dataset used in the paper.

Source: dga_provenance.csv from the PICL repository
(github.com/yhtang714/PICL-for-Risk-Aware-Transformer-Fault-Diagnosis-from-Dissolved-Gas-Analysis),
which compiles IEC TC 10, IEEE DataPort, published cases and utility case books,
with the label basis and cross-source duplicates recorded for every row.

Rules applied here (each one is reported when the script runs):
  1. keep group == single_fault, label_confirmed, fault_record  (drops the 518
     records whose labels came from a ratio rule, and records with no diagnosed fault)
  2. keep the six IEC classes PD, D1, D2, T1, T2, T3
  3. drop rows with more than 2 of the 5 gases missing; other missing gases = 0 ppm
     (assumed not detected)
  4. drop exact repeats of the same 5-gas vector with the same label
  5. group_id = case_id (one transformer / case), used for grouped cross-validation
  6. split: IEC TC 10 = external test set; everything else = development pool

Usage:  python build_dataset.py <dga_provenance.csv> <out_dir>
"""
import sys, os
import pandas as pd
from dga_core import GASES, FAULTS

def build(path, verbose=True):
    log = []
    raw = pd.read_csv(path)
    log.append(("all records", len(raw)))
    d = raw.query("group == 'single_fault' and label_confirmed and fault_record").copy()
    log.append(("confirmed single-fault records", len(d)))
    d = d[d.fault_type.isin(FAULTS)]
    nmiss = d[GASES].isna().sum(axis=1)
    d = d[nmiss <= 2].copy()
    log.append(("after dropping rows with >2 missing gases", len(d)))
    log.append(("rows with 1-2 gases missing (set to 0 ppm)", int((d[GASES].isna().sum(axis=1) > 0).sum())))
    d[GASES] = d[GASES].fillna(0.0)
    d = d[d[GASES].sum(axis=1) > 0]
    key = d[GASES].round(3).astype(str).agg("|".join, axis=1) + "|" + d.fault_type
    n0 = len(d)
    d = d[~key.duplicated(keep="first")].copy()
    log.append(("exact repeated gas vector + label removed", n0 - len(d)))
    d["group_id"] = d.case_id.fillna(d.sample_id).astype(str)
    d["split"] = (d.source == "IEC TC 10").map({True: "external_TC10", False: "dev"})
    cols = ["sample_id", "source", "group_id", "label_basis", "fault_type", "split"] + GASES
    d = d[cols].reset_index(drop=True)
    log.append(("final records", len(d)))
    if verbose:
        for k, v in log:
            print(f"{k:<48} {v}")
    return d, log

if __name__ == "__main__":
    src, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    d, log = build(src)
    d.to_csv(os.path.join(out, "dga_clean.csv"), index=False)
    pd.DataFrame(log, columns=["step", "records"]).to_csv(os.path.join(out, "dataset_log.csv"), index=False)
    t1 = pd.crosstab(d.source, d.fault_type, margins=True, margins_name="All")
    t1.columns.name = None
    t1.to_csv(os.path.join(out, "table1_dataset.csv"))   # Table I
    print(t1)
