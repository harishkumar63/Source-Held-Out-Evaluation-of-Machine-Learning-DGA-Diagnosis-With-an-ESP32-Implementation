"""protocol_effect.py - E9: how much the evaluation protocol inflates reported accuracy.

Same model (Random Forest, 500 trees), same 629 records, five protocols:
  P1 random stratified 5-fold CV on all records pooled (what many DGA papers report)
  P2 random stratified 5-fold CV on the development pool
  P3 grouped 5-fold CV on the development pool (no transformer in train and test)
  P4 leave-one-source-out inside the development pool
  P5 external test on IEC TC 10 (trained on the development pool)
each with class-balanced and with source-balanced training weights. Duval Triangle 1
is scored on the same test records of each protocol for reference.

Usage:  python protocol_effect.py <dga_clean.csv> <out_dir>
"""
import sys, warnings
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.metrics import accuracy_score
import dga_core as C
from run_experiments import metrics, SEED
from model_selection import weights, duval_vec

warnings.filterwarnings("ignore")
REPEATS = 5

def rf():
    return RandomForestClassifier(n_estimators=500, random_state=SEED, n_jobs=-1)

def run(X, y, src, G, splits, wmode):
    pred = np.empty(len(y), dtype=object); tested = np.zeros(len(y), bool)
    for tr, te in splits:
        m = rf().fit(X[tr], y[tr], sample_weight=weights(y[tr], src[tr], wmode))
        pred[te] = m.predict(X[te]); tested[te] = True
    return metrics(y[tested], pred[tested]), metrics(y[tested], duval_vec(G[tested]))

def main(path, out):
    d = pd.read_csv(path)
    d["fold"] = d.source.replace({"NE Grid": "NE Grid + Fujian", "Fujian": "NE Grid + Fujian"})
    X, y, s, g, G = C.make_features(d), d.fault_type.to_numpy(), d.fold.to_numpy(), d.group_id.to_numpy(), d[C.GASES].to_numpy(float)
    dv = (d.split == "dev").to_numpy(); idx_dev = np.where(dv)[0]
    rows = []
    for wmode in ["class", "source"]:
        for r in range(REPEATS):
            protos = {
                "P1 random CV, all sources pooled": (np.arange(len(y)), list(StratifiedKFold(5, shuffle=True, random_state=SEED + r).split(X, y))),
                "P2 random CV, dev pool": (idx_dev, list(StratifiedKFold(5, shuffle=True, random_state=SEED + r).split(X[dv], y[dv]))),
                "P3 grouped CV, dev pool": (idx_dev, list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED + r).split(X[dv], y[dv], g[dv]))),
            }
            if r == 0:
                sd = s[dv]
                protos["P4 leave-one-source-out, dev pool"] = (idx_dev, [(np.where(sd != k)[0], np.where(sd == k)[0]) for k in sorted(set(sd))])
                protos["P5 external IEC TC 10"] = (np.arange(len(y)), [(idx_dev, np.where(~dv)[0])])
            for name, (rows_idx, splits) in protos.items():
                Xi, yi, si, Gi = X[rows_idx], y[rows_idx], s[rows_idx], G[rows_idx]
                mm, md = run(Xi, yi, si, Gi, splits, wmode)
                rows.append(dict(protocol=name, weights=wmode, repeat=r, model="RandomForest", **mm))
                if wmode == "class":
                    rows.append(dict(protocol=name, weights="-", repeat=r, model="Duval Triangle 1", **md))
    df = pd.DataFrame(rows)
    df.to_csv(f"{out}/E9_protocol_effect_per_repeat.csv", index=False)
    summ = df.groupby(["protocol", "model", "weights"])[["accuracy", "macro_f1"]].agg(["mean", "std"]).round(4)
    summ.to_csv(f"{out}/E9_protocol_effect.csv")
    return summ

if __name__ == "__main__":
    print(main(sys.argv[1], sys.argv[2]))
