"""run_experiments.py - every experiment reported in the paper.

  E1  grouped, repeated 5-fold cross-validation on the development pool
  E2  external test on IEC TC 10 (never used for training or model choice)
  E3  leave-one-source-out generalisation
  E4  feature ablation (log gases only vs. physics-informed features)
  E5  probability calibration and abstention (coverage vs. accuracy)
  E6  robustness to sensor error, with and without noise-augmented training

Usage:  python run_experiments.py <dga_clean.csv> <out_dir>
"""
import sys, os, json, warnings
import numpy as np, pandas as pd
from sklearn.base import clone
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import f1_score, accuracy_score, balanced_accuracy_score, recall_score, confusion_matrix
from scipy.stats import binomtest
import dga_core as C

warnings.filterwarnings("ignore")
SEED = 42
N_REPEATS = 5
NOISE_LEVELS = [0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0]
NOISE_DRAWS = 30
LOD_PPM = 1.0  # readings below this are reported as 0 (sensor limit of detection)

def models():
    return {
        "LogReg": make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced")),
        "kNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7, weights="distance")),
        "SVM-RBF": make_pipeline(StandardScaler(), SVC(C=10, gamma="scale", class_weight="balanced", probability=True, random_state=SEED)),
        "RandomForest": RandomForestClassifier(n_estimators=500, class_weight="balanced_subsample", random_state=SEED, n_jobs=-1),
        "ExtraTrees": ExtraTreesClassifier(n_estimators=500, class_weight="balanced_subsample", random_state=SEED, n_jobs=-1),
        "HistGB": HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300, class_weight="balanced", random_state=SEED),
        "MLP": make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-3, max_iter=3000, random_state=SEED)),
        "EdgeRF (30 trees, depth 8)": RandomForestClassifier(n_estimators=30, max_depth=8, min_samples_leaf=2,
                                                             class_weight="balanced_subsample", random_state=SEED, n_jobs=-1),
    }

# Rule outputs outside the six classes (DT, S, no zone, unresolved ratio code) count as errors.
RULES = {"Duval Triangle 1": lambda g: C.duval_triangle_1(g[1], g[3], g[2]) or "unresolved",
         "Duval Pentagon 1": lambda g: C.duval_pentagon_1(*g) or "unresolved",
         "IEC 60599 ratios": lambda g: C.iec60599_ratio(*g) or "unresolved"}

def metrics(y, p):
    return dict(accuracy=accuracy_score(y, p), macro_f1=f1_score(y, p, labels=C.FAULTS, average="macro", zero_division=0),
                balanced_acc=recall_score(y, p, labels=C.FAULTS, average="macro", zero_division=0))

def boot_ci(y, p, fn, n=2000, seed=SEED):
    rng = np.random.default_rng(seed); y = np.asarray(y); p = np.asarray(p); v = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y)); v.append(fn(y[i], p[i]))
    return np.percentile(v, [2.5, 97.5])

def mcnemar(y, a, b):
    a_ok, b_ok = (np.asarray(a) == y), (np.asarray(b) == y)
    n01, n10 = int(np.sum(a_ok & ~b_ok)), int(np.sum(~a_ok & b_ok))
    p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 > 0 else 1.0
    return n01, n10, p

def add_sensor_error(G, sigma, rng, lod=LOD_PPM):
    Gn = G * np.exp(rng.normal(0.0, sigma, G.shape)) if sigma > 0 else G.copy()
    Gn[Gn < lod] = 0.0
    return Gn

def augment(G, y, groups, copies=10, smax=0.5, seed=SEED):
    rng = np.random.default_rng(seed)
    Gs, ys = [G], [y]
    for _ in range(copies):
        s = rng.uniform(0, smax, size=(len(G), 1))
        Gn = G * np.exp(rng.normal(0, 1, G.shape) * s); Gn[Gn < LOD_PPM] = 0.0
        Gs.append(Gn); ys.append(y)
    return np.vstack(Gs), np.concatenate(ys)

def feats(G, kind):
    X = C.make_features(pd.DataFrame(G, columns=C.GASES))
    return X[:, :5] if kind == "raw" else X

def ece(y, P, classes, bins=10):
    conf = P.max(1); pred = np.asarray(classes)[P.argmax(1)]; ok = pred == np.asarray(y)
    e = 0.0
    for lo in np.linspace(0, 1, bins + 1)[:-1]:
        m = (conf > lo) & (conf <= lo + 1 / bins)
        if m.any(): e += m.mean() * abs(ok[m].mean() - conf[m].mean())
    return e

def main(path, out):
    os.makedirs(out, exist_ok=True)
    d = pd.read_csv(path)
    dev, ext = d[d.split == "dev"].reset_index(drop=True), d[d.split == "external_TC10"].reset_index(drop=True)
    Gd, yd, gd = dev[C.GASES].to_numpy(float), dev.fault_type.to_numpy(), dev.group_id.to_numpy()
    Ge, ye = ext[C.GASES].to_numpy(float), ext.fault_type.to_numpy()
    Xd, Xe = feats(Gd, "full"), feats(Ge, "full")
    M = models(); summary = {}

    # ---- E1 grouped repeated CV ------------------------------------------------
    rows, oof = [], {}
    for r in range(N_REPEATS):
        cv = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED + r).split(Xd, yd, gd))
        for name, m in M.items():
            pred = np.empty(len(yd), dtype=object)
            P = np.zeros((len(yd), len(C.FAULTS)))
            for tr, te in cv:
                f = clone(m).fit(Xd[tr], yd[tr]); pred[te] = f.predict(Xd[te])
                P[np.ix_(te, [C.FAULTS.index(c) for c in f.classes_])] = f.predict_proba(Xd[te])
            rows.append(dict(model=name, repeat=r, **metrics(yd, pred)))
            if r == 0: oof[name] = (pred, P)
        for rn, rf in RULES.items():
            pred = np.array([rf(g) for g in Gd], dtype=object)
            rows.append(dict(model=rn, repeat=r, **metrics(yd, pred)))
    cvdf = pd.DataFrame(rows)
    cvsum = cvdf.groupby("model")[["accuracy", "macro_f1", "balanced_acc"]].agg(["mean", "std"]).round(4)
    cvsum.to_csv(f"{out}/E1_cv_dev.csv"); cvdf.to_csv(f"{out}/E1_cv_dev_per_repeat.csv", index=False)
    ml_names = [n for n in M if not n.startswith("Edge")]
    best = cvsum.loc[ml_names, ("macro_f1", "mean")].idxmax()   # model choice uses dev CV only
    summary["best_model_by_dev_cv"] = best

    # ---- E2 external test on IEC TC 10 ------------------------------------------
    rows, preds = [], {}
    for name, m in M.items():
        f = clone(m).fit(Xd, yd); preds[name] = f.predict(Xe)
    for rn, rf in RULES.items():
        preds[rn] = np.array([rf(g) for g in Ge], dtype=object)
    for name, p in preds.items():
        mt = metrics(ye, p)
        lo, hi = boot_ci(ye, p, lambda a, b: f1_score(a, b, labels=C.FAULTS, average="macro", zero_division=0))
        alo, ahi = boot_ci(ye, p, accuracy_score)
        rec = recall_score(ye, p, labels=C.FAULTS, average=None, zero_division=0)
        rows.append(dict(model=name, **mt, acc_ci_lo=alo, acc_ci_hi=ahi, f1_ci_lo=lo, f1_ci_hi=hi,
                         **{f"recall_{c}": v for c, v in zip(C.FAULTS, rec)}))
    e2 = pd.DataFrame(rows).round(4); e2.to_csv(f"{out}/E2_external_TC10.csv", index=False)
    mc = [dict(comparison=f"{best} vs {rn}", **dict(zip(["only_model_right", "only_rule_right", "p_value"],
                                                       mcnemar(ye, preds[best], preds[rn])))) for rn in RULES]
    mc.append(dict(comparison=f"EdgeRF vs {best}", **dict(zip(["only_model_right", "only_rule_right", "p_value"],
               mcnemar(ye, preds["EdgeRF (30 trees, depth 8)"], preds[best])))))
    pd.DataFrame(mc).to_csv(f"{out}/E2_mcnemar.csv", index=False)
    for name in [best, "EdgeRF (30 trees, depth 8)", "Duval Triangle 1"]:
        labs = C.FAULTS + (["other/unresolved"] if name in RULES else [])
        pp = np.array([p if p in C.FAULTS else "other/unresolved" for p in preds[name]])
        pd.DataFrame(confusion_matrix(ye, pp, labels=labs), index=C.FAULTS if name not in RULES else labs, columns=labs) \
            .loc[C.FAULTS].to_csv(f"{out}/E2_confusion_{name.split(' (')[0].replace(' ', '_')}.csv")
    pd.DataFrame({"sample_id": ext.sample_id, "true": ye, **{k: v for k, v in preds.items()}}).to_csv(f"{out}/E2_predictions_TC10.csv", index=False)

    # ---- E3 leave-one-source-out ----------------------------------------------
    fold = d.source.replace({"NE Grid": "NE Grid + Fujian", "Fujian": "NE Grid + Fujian"}).to_numpy()
    Ga, ya, Xa = d[C.GASES].to_numpy(float), d.fault_type.to_numpy(), feats(d[C.GASES].to_numpy(float), "full")
    rows = []
    for s in sorted(set(fold)):
        tr, te = fold != s, fold == s
        for name in [best, "EdgeRF (30 trees, depth 8)"]:
            p = clone(M[name]).fit(Xa[tr], ya[tr]).predict(Xa[te])
            rows.append(dict(held_out_source=s, n=int(te.sum()), model=name, **metrics(ya[te], p)))
        for rn in ["Duval Triangle 1", "Duval Pentagon 1"]:
            p = np.array([RULES[rn](g) for g in Ga[te]], dtype=object)
            rows.append(dict(held_out_source=s, n=int(te.sum()), model=rn, **metrics(ya[te], p)))
    pd.DataFrame(rows).round(4).to_csv(f"{out}/E3_leave_one_source_out.csv", index=False)

    # ---- E4 feature ablation ----------------------------------------------------
    rows = []
    for kind in ["raw", "full"]:
        Xdk, Xek = feats(Gd, kind), feats(Ge, kind)
        for name in [best, "RandomForest", "EdgeRF (30 trees, depth 8)"]:
            cvm = []
            for r in range(N_REPEATS):
                pred = np.empty(len(yd), dtype=object)
                for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=SEED + r).split(Xdk, yd, gd):
                    pred[te] = clone(M[name]).fit(Xdk[tr], yd[tr]).predict(Xdk[te])
                cvm.append(metrics(yd, pred)["macro_f1"])
            pe = clone(M[name]).fit(Xdk, yd).predict(Xek)
            rows.append(dict(features="5 log gases" if kind == "raw" else "all 19 features", model=name,
                             dev_cv_macro_f1=np.mean(cvm), TC10_macro_f1=metrics(ye, pe)["macro_f1"],
                             TC10_accuracy=metrics(ye, pe)["accuracy"]))
    pd.DataFrame(rows).drop_duplicates(["features", "model"]).round(4).to_csv(f"{out}/E4_feature_ablation.csv", index=False)

    # ---- E5 calibration + abstention -------------------------------------------
    cvsplits = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(Xd, yd, gd))
    rows, cov = [], []
    for name in [best, "EdgeRF (30 trees, depth 8)"]:
        raw = clone(M[name]).fit(Xd, yd)
        cal = CalibratedClassifierCV(clone(M[name]), method="sigmoid", cv=cvsplits).fit(Xd, yd)
        for tag, f in [("uncalibrated", raw), ("calibrated (sigmoid)", cal)]:
            P = f.predict_proba(Xe)
            rows.append(dict(model=name, version=tag, TC10_ECE=ece(ye, P, f.classes_), TC10_accuracy=accuracy_score(ye, f.classes_[P.argmax(1)])))
            if tag.startswith("calibrated"):
                conf, ok = P.max(1), f.classes_[P.argmax(1)] == ye
                for t in np.round(np.arange(0.0, 0.96, 0.05), 2):
                    k = conf >= t
                    cov.append(dict(model=name, threshold=t, coverage=k.mean(), accuracy_on_covered=ok[k].mean() if k.any() else np.nan))
    pd.DataFrame(rows).round(4).to_csv(f"{out}/E5_calibration.csv", index=False)
    pd.DataFrame(cov).round(4).to_csv(f"{out}/E5_abstention_TC10.csv", index=False)

    # ---- E6 sensor-error robustness --------------------------------------------
    Gaug, yaug = augment(Gd, yd, gd)
    fits = {f"{best} (clean training)": clone(M[best]).fit(Xd, yd),
            f"{best} (noise-augmented training)": clone(M[best]).fit(feats(Gaug, "full"), yaug),
            "EdgeRF (clean training)": clone(M["EdgeRF (30 trees, depth 8)"]).fit(Xd, yd),
            "EdgeRF (noise-augmented training)": clone(M["EdgeRF (30 trees, depth 8)"]).fit(feats(Gaug, "full"), yaug)}
    rows, rng = [], np.random.default_rng(SEED)
    for s in NOISE_LEVELS:
        for k in range(NOISE_DRAWS if s > 0 else 1):
            Gn = add_sensor_error(Ge, s, rng); Xn = feats(Gn, "full")
            for name, f in fits.items():
                rows.append(dict(sigma=s, draw=k, model=name, **metrics(ye, f.predict(Xn))))
            for rn in ["Duval Triangle 1", "Duval Pentagon 1"]:
                rows.append(dict(sigma=s, draw=k, model=rn, **metrics(ye, np.array([RULES[rn](g) for g in Gn], dtype=object))))
    e6 = pd.DataFrame(rows); e6.to_csv(f"{out}/E6_noise_per_draw.csv", index=False)
    e6.groupby(["model", "sigma"])[["accuracy", "macro_f1"]].agg(["mean", "std"]).round(4).to_csv(f"{out}/E6_noise_summary.csv")

    json.dump(summary, open(f"{out}/summary.json", "w"), indent=2)
    return summary

if __name__ == "__main__":
    print(main(sys.argv[1], sys.argv[2]))
