"""revision_experiments.py - experiments added in response to review (R1-R9).

R1  majority-class baseline for every protocol, and a per-source leave-one-source-out table
R2  size-matched control: is the leave-one-source-out drop due to the new source or to less training data?
R3  paired comparisons on IEC TC 10 (Wilson CIs, paired-bootstrap CI of the difference, exact McNemar)
R4  label-quality sensitivity: drop records whose sub-class came from a gas ratio, and laboratory records
R5  sensitivity to the 0 ppm fill for missing gases
R6  transformers with abnormal gas but no diagnosed fault (not used in training)
R7  adding CO and CO2
R8  learning curve (grouped CV, training set subsampled)
Usage: python revision_experiments.py <dga_clean.csv> <dga_provenance.csv> <out_dir>
"""
import sys, os, json, warnings
import numpy as np, pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.metrics import accuracy_score, f1_score
from scipy.stats import binomtest
import dga_core as C
from model_selection import weights

warnings.filterwarnings("ignore")
SEED = 42
THR = 0.5
EDGE = RandomForestClassifier(n_estimators=30, max_depth=8, min_samples_leaf=2, random_state=SEED, n_jobs=2)
F = np.array(C.FAULTS, dtype=object)

def rf():
    return RandomForestClassifier(n_estimators=500, random_state=SEED, n_jobs=2)

def acc(y, p): return float(np.mean(np.asarray(y) == np.asarray(p)))
def mf1(y, p): return float(f1_score(y, p, labels=C.FAULTS, average="macro", zero_division=0))

def duval(G): return np.array([C.duval_triangle_1(g[1], g[3], g[2]) or "unresolved" for g in G], dtype=object)
def pent(G): return np.array([C.duval_pentagon_1(*g) or "unresolved" for g in G], dtype=object)

def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h

def mcnemar(y, a, b):
    ra, rb = np.asarray(a) == y, np.asarray(b) == y
    n01, n10 = int(np.sum(ra & ~rb)), int(np.sum(~ra & rb))
    p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return n01, n10, float(p)

def paired_boot(y, a, b, n=5000):
    rng = np.random.default_rng(SEED); ca, cb = (np.asarray(a) == y), (np.asarray(b) == y); d = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y)); d.append(ca[i].mean() - cb[i].mean())
    return np.percentile(d, [2.5, 97.5])

def fit_edge(X, y, s):
    """The exported edge model: 30-tree forest, source-balanced, Platt sigmoid (5-fold, ensemble=False)."""
    return CalibratedClassifierCV(clone(EDGE), method="sigmoid", cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
                                  ensemble=False).fit(X, y, sample_weight=weights(y, s, "source"))

def proba(m, X):
    P = np.zeros((len(X), 6)); P[:, [C.FAULTS.index(c) for c in m.classes_]] = m.predict_proba(X); return P

def hybrid(P, G):
    lab = F[P.argmax(1)].copy(); low = P.max(1) < THR
    for i in np.where(low)[0]:
        z = C.duval_triangle_1(G[i, 1], G[i, 3], G[i, 2]); lab[i] = z if z in C.FAULTS else "LAB"
    return lab, low

def majority(ytr): return pd.Series(ytr).value_counts().index[0]

def splits_for(proto, d, r):
    """index arrays (train, test) into d for one protocol and repeat."""
    dv = (d.split == "dev").to_numpy(); idv = np.where(dv)[0]; y, g, s = d.fault_type.to_numpy(), d.group_id.to_numpy(), d.fold.to_numpy()
    if proto == "P1":
        return [(tr, te) for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED + r).split(np.zeros(len(y)), y)]
    if proto == "P2":
        return [(idv[tr], idv[te]) for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED + r).split(idv, y[dv])]
    if proto == "P3":
        return [(idv[tr], idv[te]) for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=SEED + r).split(idv, y[dv], g[dv])]
    if proto == "P4":
        return [(idv[s[dv] != k], idv[s[dv] == k]) for k in sorted(set(s[dv]))]
    if proto == "P5":
        return [(idv, np.where(~dv)[0])]

def protocol_table(d, X, repeats=3, tag="full"):
    y, s, G = d.fault_type.to_numpy(), d.fold.to_numpy(), d[C.GASES].to_numpy(float)
    rows = []
    for proto in ["P1", "P2", "P3", "P4", "P5"]:
        for r in range(repeats if proto in ("P1", "P2", "P3") else 1):
            sp = splits_for(proto, d, r)
            te_all = np.concatenate([te for _, te in sp])
            preds = {k: np.empty(len(y), dtype=object) for k in ["RF class-bal.", "RF source-bal.", "Majority class"]}
            for tr, te in sp:
                for wm, k in [("class", "RF class-bal."), ("source", "RF source-bal.")]:
                    preds[k][te] = rf().fit(X[tr], y[tr], sample_weight=weights(y[tr], s[tr], wm)).predict(X[te])
                preds["Majority class"][te] = majority(y[tr])
            preds["Duval Triangle 1"] = duval(G)
            for k, p in preds.items():
                rows.append(dict(data=tag, protocol=proto, repeat=r, model=k, n_test=len(te_all),
                                 accuracy=acc(y[te_all], p[te_all]), macro_f1=mf1(y[te_all], p[te_all])))
    df = pd.DataFrame(rows)
    return df.groupby(["data", "protocol", "model"]).agg(n_test=("n_test", "first"), accuracy=("accuracy", "mean"),
                                                         acc_sd=("accuracy", "std"), macro_f1=("macro_f1", "mean")).reset_index()

def main(clean, prov, out):
    os.makedirs(out, exist_ok=True)
    d = pd.read_csv(clean)
    raw = pd.read_csv(prov)
    d["fold"] = d.source.replace({"NE Grid": "NE Grid + Fujian", "Fujian": "NE Grid + Fujian"})
    d = d.merge(raw[["sample_id", "CO", "CO2"] + C.GASES].rename(columns={g: g + "_raw" for g in C.GASES}), on="sample_id", how="left")
    d["imputed_zero"] = d[[g + "_raw" for g in C.GASES]].isna().any(axis=1)
    lb = d.label_basis.str.lower()
    d["ratio_label"] = lb.str.contains("ratio")
    d["lab_record"] = lb.str.contains("laboratory")
    d["strict"] = ~(d.ratio_label | d.lab_record)
    X = C.make_features(d)
    y, s, G = d.fault_type.to_numpy(), d.fold.to_numpy(), d[C.GASES].to_numpy(float)
    dv = (d.split == "dev").to_numpy(); ex = ~dv
    summary = {}
    summary["label_basis_counts"] = dict(ratio_subclass=int(d.ratio_label.sum()), ratio_subclass_TC10=int((d.ratio_label & ex).sum()),
                                         laboratory=int(d.lab_record.sum()), imputed_zero=int(d.imputed_zero.sum()),
                                         imputed_zero_TC10=int((d.imputed_zero & ex).sum()), strict_total=int(d.strict.sum()),
                                         strict_TC10=int((d.strict & ex).sum()))
    d.groupby(["source"]).agg(n=("sample_id", "size"), ratio_subclass=("ratio_label", "sum"), laboratory=("lab_record", "sum"),
                              imputed_zero=("imputed_zero", "sum"), transformers=("group_id", "nunique")).to_csv(f"{out}/R0_label_quality_by_source.csv")

    # ---- R1 protocol table with majority baseline (full data) ---------------------------------
    pt = protocol_table(d, X, tag="full"); pt.round(4).to_csv(f"{out}/R1_protocol_table.csv", index=False)

    # ---- R1b per-source leave-one-source-out ---------------------------------------------------
    rows = []; Xd, yd, sd, Gd = X[dv], y[dv], s[dv], G[dv]
    for k in sorted(set(sd)):
        tr, te = sd != k, sd == k
        p_rc = rf().fit(Xd[tr], yd[tr], sample_weight=weights(yd[tr], sd[tr], "class")).predict(Xd[te])
        p_rs = rf().fit(Xd[tr], yd[tr], sample_weight=weights(yd[tr], sd[tr], "source")).predict(Xd[te])
        em = fit_edge(Xd[tr], yd[tr], sd[tr]); ph, low = hybrid(proba(em, Xd[te]), Gd[te])
        maj = majority(yd[tr])
        for name, p in [("Majority class", np.full(te.sum(), maj, dtype=object)), ("Duval Triangle 1", duval(Gd[te])),
                        ("Duval Pentagon 1", pent(Gd[te])), ("RF class-bal.", p_rc), ("RF source-bal.", p_rs), ("Hybrid edge model", ph)]:
            rows.append(dict(held_out=k, n_test=int(te.sum()), n_train=int(tr.sum()), model=name, accuracy=acc(yd[te], p), macro_f1=mf1(yd[te], p)))
    pd.DataFrame(rows).round(4).to_csv(f"{out}/R1b_loso_per_source.csv", index=False)

    # ---- R2 size-matched control ---------------------------------------------------------------
    rng = np.random.default_rng(SEED); rows = []
    idv = np.where(dv)[0]; gd = d.group_id.to_numpy()[dv]
    for r in range(5):
        pred = {k: np.empty(len(yd), dtype=object) for k in sorted(set(sd))}
        full = np.empty(len(yd), dtype=object)
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=SEED + r).split(Xd, yd, gd):
            full[te] = rf().fit(Xd[tr], yd[tr], sample_weight=weights(yd[tr], sd[tr], "class")).predict(Xd[te])
            for k in sorted(set(sd)):
                tek = te[sd[te] == k]
                if len(tek) == 0: continue
                n_loso = int((sd != k).sum())
                sub = tr if len(tr) <= n_loso else rng.choice(tr, n_loso, replace=False)
                pred[k][tek] = rf().fit(Xd[sub], yd[sub], sample_weight=weights(yd[sub], sd[sub], "class")).predict(Xd[tek])
        for k in sorted(set(sd)):
            m = sd == k
            rows.append(dict(source=k, repeat=r, n_loso_train=int((sd != k).sum()), grouped_full=acc(yd[m], full[m]),
                             grouped_size_matched=acc(yd[m], pred[k][m])))
    r2 = pd.DataFrame(rows).groupby(["source", "n_loso_train"]).agg(grouped_full=("grouped_full", "mean"),
                                                                     grouped_size_matched=("grouped_size_matched", "mean"),
                                                                     sd_size_matched=("grouped_size_matched", "std")).reset_index()
    l1 = pd.read_csv(f"{out}/R1b_loso_per_source.csv")
    r2 = r2.merge(l1[l1.model == "RF class-bal."][["held_out", "accuracy"]].rename(columns={"held_out": "source", "accuracy": "loso"}), on="source")
    r2.round(4).to_csv(f"{out}/R2_size_matched.csv", index=False)

    # ---- R8 learning curve (grouped CV, pooled dev) ---------------------------------------------
    rows = []
    for n in [60, 100, 162, 250, 330, 410]:
        for r in range(5):
            p = np.empty(len(yd), dtype=object)
            for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=SEED + r).split(Xd, yd, gd):
                sub = tr if len(tr) <= n else np.random.default_rng(SEED + r * 100 + n).choice(tr, n, replace=False)
                p[te] = rf().fit(Xd[sub], yd[sub], sample_weight=weights(yd[sub], sd[sub], "class")).predict(Xd[te])
            rows.append(dict(n_train=n, repeat=r, accuracy=acc(yd, p), accuracy_NCEPR=acc(yd[sd == "NCEPR"], p[sd == "NCEPR"])))
    pd.DataFrame(rows).groupby("n_train").agg(["mean", "std"]).round(4).to_csv(f"{out}/R8_learning_curve.csv")

    # ---- R3 paired comparisons on IEC TC 10 ------------------------------------------------------
    Xe, ye, Ge = X[ex], y[ex], G[ex]
    em = fit_edge(Xd, yd, sd); Pe = proba(em, Xe); ph, low = hybrid(Pe, Ge)
    preds = {"Duval Triangle 1": duval(Ge), "Duval Pentagon 1": pent(Ge),
             "RF class-bal.": rf().fit(Xd, yd, sample_weight=weights(yd, sd, "class")).predict(Xe),
             "RF source-bal.": rf().fit(Xd, yd, sample_weight=weights(yd, sd, "source")).predict(Xe),
             "Edge forest alone": F[Pe.argmax(1)], "Hybrid edge model": ph}
    rows = []
    for k, p in preds.items():
        kk = int(np.sum(p == ye)); lo, hi = wilson(kk, len(ye))
        rows.append(dict(model=k, accuracy=kk / len(ye), ci_lo=lo, ci_hi=hi, macro_f1=mf1(ye, p),
                         **{f"recall_{c}": float(np.mean(p[ye == c] == c)) for c in C.FAULTS}))
    pd.DataFrame(rows).round(4).to_csv(f"{out}/R3_TC10_accuracy.csv", index=False)
    pairs = [("Hybrid edge model", "Duval Triangle 1"), ("Hybrid edge model", "Duval Pentagon 1"),
             ("Edge forest alone", "Duval Triangle 1"), ("RF source-bal.", "RF class-bal.")]
    rows = []
    for a, b in pairs:
        n01, n10, p = mcnemar(ye, preds[a], preds[b]); lo, hi = paired_boot(ye, preds[a], preds[b])
        rows.append(dict(a=a, b=b, diff=acc(ye, preds[a]) - acc(ye, preds[b]), diff_ci_lo=lo, diff_ci_hi=hi,
                         only_a_right=n01, only_b_right=n10, mcnemar_p=p))
    pd.DataFrame(rows).round(4).to_csv(f"{out}/R3_TC10_paired.csv", index=False)
    pd.DataFrame({"sample_id": d.sample_id[ex].values, "true": ye, **{k: v for k, v in preds.items()}}).to_csv(f"{out}/R3_TC10_predictions.csv", index=False)
    summary["TC10_hybrid_deferred_share"] = float(low.mean()); summary["TC10_hybrid_lab_share"] = float(np.mean(ph == "LAB"))

    # ---- R4 label-quality sensitivity ------------------------------------------------------------
    ds = d[d.strict].reset_index(drop=True); Xs = C.make_features(ds)
    pts = protocol_table(ds, Xs, tag="strict labels"); pts.round(4).to_csv(f"{out}/R4_protocol_table_strict.csv", index=False)
    rows = []
    for tag, keep_dev in [("strict labels", lambda x: x.strict), ("strict labels, no IEEE DataPort", lambda x: x.strict & (x.source != "IEEE DataPort"))]:
        dd = d[(d.split == "dev") & keep_dev(d)]; ee = d[(d.split != "dev") & d.strict]
        Xa, ya, sa = C.make_features(dd), dd.fault_type.to_numpy(), dd.fold.to_numpy()
        Xb, yb, Gb = C.make_features(ee), ee.fault_type.to_numpy(), ee[C.GASES].to_numpy(float)
        m = fit_edge(Xa, ya, sa); P = proba(m, Xb); hp, _ = hybrid(P, Gb)
        for k, p in [("Duval Triangle 1", duval(Gb)), ("Duval Pentagon 1", pent(Gb)),
                     ("RF source-bal.", rf().fit(Xa, ya, sample_weight=weights(ya, sa, "source")).predict(Xb)),
                     ("Edge forest alone", F[P.argmax(1)]), ("Hybrid edge model", hp)]:
            rows.append(dict(training=tag, n_dev=len(ya), n_TC10=len(yb), model=k, accuracy=acc(yb, p), macro_f1=mf1(yb, p)))
        n01, n10, pv = mcnemar(yb, hp, duval(Gb)); rows.append(dict(training=tag, model="McNemar hybrid vs Duval T", accuracy=pv, macro_f1=f"{n01}/{n10}"))
    pd.DataFrame(rows).round(4).to_csv(f"{out}/R4_TC10_strict.csv", index=False)

    # ---- R5 imputation sensitivity -----------------------------------------------------------------
    di = d[~d.imputed_zero].reset_index(drop=True); Xi = C.make_features(di)
    pti = protocol_table(di, Xi, repeats=3, tag="no 0-ppm fill"); pti.round(4).to_csv(f"{out}/R5_protocol_table_no_impute.csv", index=False)
    dd, ee = di[di.split == "dev"], di[di.split != "dev"]
    m = fit_edge(C.make_features(dd), dd.fault_type.to_numpy(), dd.fold.to_numpy())
    Ge2 = ee[C.GASES].to_numpy(float); hp, _ = hybrid(proba(m, C.make_features(ee)), Ge2)
    summary["no_impute_TC10"] = dict(n=len(ee), hybrid=acc(ee.fault_type, hp), duval=acc(ee.fault_type, duval(Ge2)), pentagon=acc(ee.fault_type, pent(Ge2)))

    # ---- R6 abnormal gas, no diagnosed fault ---------------------------------------------------------
    nf = raw[raw.group == "abnormal_no_fault"].reset_index(drop=True)
    Gn = nf[C.GASES].fillna(0.0).to_numpy(float); Xn = C.make_features(nf[C.GASES].fillna(0.0))
    Pn = proba(em, Xn); hn, lown = hybrid(Pn, Gn)
    from sklearn.metrics import roc_auc_score
    conf = np.r_[Pe.max(1), Pn.max(1)]; lab = np.r_[np.ones(len(Pe)), np.zeros(len(Pn))]
    summary["no_fault"] = dict(n=len(nf), transformers=int(nf.case_id.nunique()),
                               hybrid_outputs=pd.Series(hn).value_counts().to_dict(), deferred_share=float(lown.mean()),
                               duval_outputs=pd.Series(duval(Gn)).value_counts().to_dict(),
                               auc_confidence_fault_vs_nofault=float(roc_auc_score(lab, conf)),
                               median_conf_nofault=float(np.median(Pn.max(1))), median_conf_TC10=float(np.median(Pe.max(1))))

    # ---- R7 CO and CO2 -------------------------------------------------------------------------------
    have = d[["CO", "CO2"]].notna().all(axis=1).to_numpy()
    def co_feats(df):
        co, co2 = df.CO.to_numpy(float), df.CO2.to_numpy(float)
        return np.column_stack([np.log10(co + 1), np.log10(co2 + 1), np.log10((co2 + 1) / (co + 1))])
    rows = []
    dh = d[have].reset_index(drop=True); Xh = C.make_features(dh); Xh2 = np.hstack([Xh, co_feats(dh)])
    yh, sh, gh = dh.fault_type.to_numpy(), dh.fold.to_numpy(), dh.group_id.to_numpy()
    dvh = (dh.split == "dev").to_numpy()
    for fname, XX in [("19 gas features", Xh), ("+ CO, CO2", Xh2)]:
        Xa, ya, sa, ga = XX[dvh], yh[dvh], sh[dvh], gh[dvh]
        accs = []
        for r in range(3):
            p = np.empty(len(ya), dtype=object)
            for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=SEED + r).split(Xa, ya, ga):
                p[te] = rf().fit(Xa[tr], ya[tr], sample_weight=weights(ya[tr], sa[tr], "source")).predict(Xa[te])
            accs.append((acc(ya, p), mf1(ya, p)))
        pl = np.empty(len(ya), dtype=object)
        for k in sorted(set(sa)):
            tr, te = sa != k, sa == k
            if len(set(ya[tr])) < 2: continue
            pl[te] = rf().fit(Xa[tr], ya[tr], sample_weight=weights(ya[tr], sa[tr], "source")).predict(Xa[te])
        pe = rf().fit(Xa, ya, sample_weight=weights(ya, sa, "source")).predict(XX[~dvh])
        rows.append(dict(features=fname, n_dev=len(ya), n_TC10=int((~dvh).sum()), grouped_cv_acc=np.mean([a for a, _ in accs]),
                         grouped_cv_f1=np.mean([b for _, b in accs]), loso_acc=acc(ya, pl), loso_f1=mf1(ya, pl),
                         TC10_acc=acc(yh[~dvh], pe), TC10_f1=mf1(yh[~dvh], pe)))
    pd.DataFrame(rows).round(4).to_csv(f"{out}/R7_co_co2.csv", index=False)

    json.dump(summary, open(f"{out}/R_summary.json", "w"), indent=2, default=str)
    print(json.dumps(summary, indent=2, default=str))

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
