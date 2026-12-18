"""final_checks.py - last checks before closing the experiments.
F1 seed dependence of every IEC TC 10 result (20 seeds)
F2 near-duplicate gas vectors between development sources (leakage into leave-one-source-out)
F3 class-mix (prior) shift vs gas-pattern shift on the held-out sources
Usage: python final_checks.py <dga_clean.csv> <out_dir>
"""
import sys, json
import numpy as np, pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold
from scipy.stats import binomtest
import dga_core as C
from model_selection import weights

F = np.array(C.FAULTS, dtype=object)

def duval(G): return np.array([C.duval_triangle_1(g[1], g[3], g[2]) or "x" for g in G], dtype=object)

def hybrid(P, G, thr=0.5):
    lab = F[P.argmax(1)].copy()
    for i in np.where(P.max(1) < thr)[0]:
        z = C.duval_triangle_1(G[i, 1], G[i, 3], G[i, 2]); lab[i] = z if z in C.FAULTS else "LAB"
    return lab

def proba(m, X):
    P = np.zeros((len(X), 6)); P[:, [C.FAULTS.index(c) for c in m.classes_]] = m.predict_proba(X); return P

def main(clean, out):
    d = pd.read_csv(clean)
    d["fold"] = d.source.replace({"NE Grid": "NE Grid + Fujian", "Fujian": "NE Grid + Fujian"})
    X = C.make_features(d); y = d.fault_type.to_numpy(); s = d.fold.to_numpy(); G = d[C.GASES].to_numpy(float)
    dv = (d.split == "dev").to_numpy(); ex = ~dv
    Xd, yd, sd, Xe, ye, Ge = X[dv], y[dv], s[dv], X[ex], y[ex], G[ex]
    res = {}

    # ---- F1 seeds -----------------------------------------------------------------------------
    rows = []; dt = duval(Ge)
    for seed in range(20):
        rc = RandomForestClassifier(500, random_state=seed, n_jobs=2).fit(Xd, yd, sample_weight=weights(yd, sd, "class")).predict(Xe)
        rs = RandomForestClassifier(500, random_state=seed, n_jobs=2).fit(Xd, yd, sample_weight=weights(yd, sd, "source")).predict(Xe)
        edge = RandomForestClassifier(n_estimators=30, max_depth=8, min_samples_leaf=2, random_state=seed, n_jobs=2)
        m = CalibratedClassifierCV(edge, method="sigmoid", cv=StratifiedKFold(5, shuffle=True, random_state=seed), ensemble=False
                                   ).fit(Xd, yd, sample_weight=weights(yd, sd, "source"))
        P = proba(m, Xe); hy = hybrid(P, Ge)
        n01 = int(np.sum((hy == ye) & (dt != ye))); n10 = int(np.sum((hy != ye) & (dt == ye)))
        rows.append(dict(seed=seed, rf_class=np.mean(rc == ye), rf_source=np.mean(rs == ye), edge_alone=np.mean(F[P.argmax(1)] == ye),
                         hybrid=np.mean(hy == ye), deferred=np.mean(P.max(1) < 0.5), hybrid_minus_duval=np.mean(hy == ye) - np.mean(dt == ye),
                         mcnemar_p=binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0))
    f1 = pd.DataFrame(rows); f1.round(4).to_csv(f"{out}/F1_seed_dependence_TC10.csv", index=False)
    res["F1"] = {k: dict(mean=round(f1[k].mean(), 4), sd=round(f1[k].std(), 4), min=round(f1[k].min(), 4), max=round(f1[k].max(), 4))
                 for k in ["rf_class", "rf_source", "edge_alone", "hybrid", "deferred", "hybrid_minus_duval"]}
    res["F1"]["source_minus_class"] = dict(mean=round((f1.rf_source - f1.rf_class).mean(), 4), min=round((f1.rf_source - f1.rf_class).min(), 4))
    res["F1"]["seeds_hybrid_below_duval"] = int((f1.hybrid_minus_duval < 0).sum())
    res["F1"]["seeds_mcnemar_p_below_0.05"] = int((f1.mcnemar_p < 0.05).sum())
    res["F1"]["duval_TC10"] = round(float(np.mean(dt == ye)), 4)

    # ---- F2 near-duplicates between development sources ----------------------------------------
    A = d[dv].reset_index(drop=True); GA = A[C.GASES].to_numpy(float); src = A.source.to_numpy(); fold = A.fold.to_numpy()
    pairs = []
    for i in range(len(A)):
        r = np.abs(GA - GA[i]) / np.maximum(np.maximum(GA, GA[i]), 1.0)
        near = np.where((r.max(1) < 0.02) & (np.arange(len(A)) > i) & (fold != fold[i]))[0]
        for j in near:
            pairs.append(dict(a=A.sample_id[i], source_a=src[i], label_a=A.fault_type[i], b=A.sample_id[j], source_b=src[j], label_b=A.fault_type[j]))
    f2 = pd.DataFrame(pairs, columns=["a", "source_a", "label_a", "b", "source_b", "label_b"]); f2.to_csv(f"{out}/F2_cross_source_duplicates.csv", index=False)
    res["F2"] = dict(pairs=len(f2), same_label=int((f2.label_a == f2.label_b).sum()) if len(f2) else 0,
                     by_sources={f"{a} | {b}": int(n) for (a, b), n in f2.groupby(["source_a", "source_b"]).size().items()} if len(f2) else {})

    # ---- F3 class-mix shift: give the training set the held-out source's class mix ---------------
    rows = []
    for k in sorted(set(sd)):
        tr, te = sd != k, sd == k
        tgt = pd.Series(yd[te]).value_counts(normalize=True)
        src_p = pd.Series(yd[tr]).value_counts(normalize=True)
        w_prior = np.array([tgt.get(c, 0.0) / src_p[c] for c in yd[tr]])
        acc = {}
        for name, w in [("class-balanced", weights(yd[tr], sd[tr], "class")), ("target class mix (oracle)", w_prior)]:
            if w.sum() == 0: continue
            p = RandomForestClassifier(500, random_state=42, n_jobs=2).fit(Xd[tr][w > 0], yd[tr][w > 0], sample_weight=w[w > 0]).predict(Xd[te])
            acc[name] = float(np.mean(p == yd[te]))
        rows.append(dict(held_out=k, n=int(te.sum()), **acc, majority_of_target=float(tgt.max())))
    f3 = pd.DataFrame(rows); f3.round(4).to_csv(f"{out}/F3_class_mix_shift.csv", index=False)
    res["F3"] = f3.round(4).to_dict("records")
    json.dump(res, open(f"{out}/F_summary.json", "w"), indent=1, default=str)
    print(json.dumps(res, indent=1, default=str))

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
