"""model_selection.py - E7: choose the final model for cross-fleet generalisation.

Selection criterion (decided before looking at IEC TC 10): mean macro-F1 over
leave-one-source-out folds INSIDE the development pool (IEEE DataPort, NCEPR,
NE Grid + Fujian, Published cases). Each fold trains on the other dev sources
only, so the score measures how well a model transfers to a utility it has
never seen. IEC TC 10 is scored once, for the chosen candidates, afterwards.

Candidates vary three things:
  features : 19 continuous features, or + 14 Duval Triangle/Pentagon zone indicators
  weights  : none, or source-balanced (each source carries equal total weight,
             classes balanced inside it)
  model    : LogReg, RandomForest, HistGB, EdgeRF (30 trees, depth 8)
plus a hybrid: the ML model, deferring to Duval Triangle 1 when its calibrated
confidence is below a threshold chosen on the dev folds.

Usage:  python model_selection.py <dga_clean.csv> <out_dir>
"""
import sys, os, json, warnings
import numpy as np, pandas as pd
from sklearn.base import clone
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_sample_weight
import dga_core as C
from run_experiments import metrics, boot_ci, mcnemar, SEED
from sklearn.metrics import f1_score, accuracy_score

warnings.filterwarnings("ignore")

from sklearn.base import BaseEstimator, ClassifierMixin

class ScaledLogReg(ClassifierMixin, BaseEstimator):
    """StandardScaler + LogisticRegression that accepts sample_weight directly
    (a Pipeline does not receive it through CalibratedClassifierCV)."""
    def __init__(self, C=1.0):
        self.C = C
    def fit(self, X, y, sample_weight=None):
        self.sc_ = StandardScaler().fit(X, sample_weight=sample_weight)
        self.lr_ = LogisticRegression(C=self.C, max_iter=5000).fit(self.sc_.transform(X), y, sample_weight=sample_weight)
        self.classes_ = self.lr_.classes_
        return self
    def predict_proba(self, X):
        return self.lr_.predict_proba(self.sc_.transform(X))
    def decision_function(self, X):
        return self.lr_.decision_function(self.sc_.transform(X))
    def predict(self, X):
        return self.lr_.predict(self.sc_.transform(X))

def base_models():
    return {
        "LogReg": ScaledLogReg(C=1.0),
        "RandomForest": RandomForestClassifier(n_estimators=500, random_state=SEED, n_jobs=-1),
        "HistGB": HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300, random_state=SEED),
        "EdgeRF": RandomForestClassifier(n_estimators=30, max_depth=8, min_samples_leaf=2, random_state=SEED, n_jobs=-1),
    }

def weights(y, src, mode):
    w = compute_sample_weight("balanced", y)            # class-balanced (all candidates)
    if mode == "source":
        w = np.zeros(len(y))
        for s in np.unique(src):
            m = src == s
            w[m] = compute_sample_weight("balanced", y[m]) / m.sum()
        w *= len(y) / w.sum()
    return w

def fit(model, X, y, w):
    m = clone(model)
    if hasattr(m, "steps"):
        return m.fit(X, y, **{f"{m.steps[-1][0]}__sample_weight": w})
    return m.fit(X, y, sample_weight=w)

def duval_vec(G):
    return np.array([C.duval_triangle_1(g[1], g[3], g[2]) or "unresolved" for g in G], dtype=object)

def hybrid_predict(P, classes, duv, thr):
    pred = np.asarray(classes)[P.argmax(1)].astype(object)
    low = P.max(1) < thr
    pred[low] = duv[low]
    return pred, low

def main(path, out):
    d = pd.read_csv(path)
    d["fold"] = d.source.replace({"NE Grid": "NE Grid + Fujian", "Fujian": "NE Grid + Fujian"})
    dev, ext = d[d.split == "dev"].reset_index(drop=True), d[d.split == "external_TC10"].reset_index(drop=True)
    Gd, yd, sd = dev[C.GASES].to_numpy(float), dev.fault_type.to_numpy(), dev.fold.to_numpy()
    Ge, ye = ext[C.GASES].to_numpy(float), ext.fault_type.to_numpy()
    X = {False: C.make_features(dev), True: C.make_features(dev, zones=True)}
    XE = {False: C.make_features(ext), True: C.make_features(ext, zones=True)}
    duv_d, duv_e = duval_vec(Gd), duval_vec(Ge)
    folds = sorted(set(sd))
    rows, oofP = [], {}
    for zones in [False, True]:
        for wmode in ["class", "source"]:
            for name, m in base_models().items():
                tag = f"{name} | {'+zones' if zones else 'no zones'} | {wmode}-balanced"
                P = np.zeros((len(yd), len(C.FAULTS)))
                for s in folds:
                    tr, te = sd != s, sd == s
                    w = weights(yd[tr], sd[tr], wmode)
                    # calibrated inside the training sources (5-fold) so confidences transfer
                    cal = CalibratedClassifierCV(m, method="sigmoid", cv=StratifiedKFold(5, shuffle=True, random_state=SEED))
                    cal.fit(X[zones][tr], yd[tr], sample_weight=w)
                    P[np.ix_(te, [C.FAULTS.index(c) for c in cal.classes_])] = cal.predict_proba(X[zones][te])
                oofP[tag] = P
                pred = np.array(C.FAULTS, dtype=object)[P.argmax(1)]
                per = [metrics(yd[sd == s], pred[sd == s])["macro_f1"] for s in folds]
                rows.append(dict(candidate=tag, model=name, zones=zones, weights=wmode, hybrid_threshold=None,
                                 loso_mean_macro_f1=np.mean(per), **{f"loso_{s}": v for s, v in zip(folds, per)},
                                 loso_pooled_accuracy=accuracy_score(yd, pred)))
                for thr in [0.4, 0.5, 0.6, 0.7]:
                    hp, low = hybrid_predict(P, C.FAULTS, duv_d, thr)
                    per = [metrics(yd[sd == s], hp[sd == s])["macro_f1"] for s in folds]
                    rows.append(dict(candidate=f"{tag} | hybrid<{thr}->Duval", model=name, zones=zones, weights=wmode,
                                     hybrid_threshold=thr, loso_mean_macro_f1=np.mean(per),
                                     **{f"loso_{s}": v for s, v in zip(folds, per)},
                                     loso_pooled_accuracy=accuracy_score(yd, hp), deferred_share=low.mean()))
    for rn, fn in [("Duval Triangle 1", lambda g: C.duval_triangle_1(g[1], g[3], g[2]) or "unresolved"),
                   ("Duval Pentagon 1", lambda g: C.duval_pentagon_1(*g) or "unresolved")]:
        pred = np.array([fn(g) for g in Gd], dtype=object)
        per = [metrics(yd[sd == s], pred[sd == s])["macro_f1"] for s in folds]
        rows.append(dict(candidate=rn, model=rn, loso_mean_macro_f1=np.mean(per),
                         **{f"loso_{s}": v for s, v in zip(folds, per)}, loso_pooled_accuracy=accuracy_score(yd, pred)))
    sel = pd.DataFrame(rows).sort_values("loso_mean_macro_f1", ascending=False).round(4)
    sel.to_csv(f"{out}/E7_model_selection_loso_dev.csv", index=False)

    # ---- score the top candidates on IEC TC 10, trained on the whole dev pool --------
    best_overall = sel[~sel.model.str.startswith("Duval")].iloc[0]
    best_edge = sel[sel.model == "EdgeRF"].iloc[0]
    best_pure = sel[(sel.model != "EdgeRF") & sel.hybrid_threshold.isna() & ~sel.model.str.startswith("Duval")].iloc[0]
    res, preds = [], {}
    for role, r in [("best overall (LOSO-dev)", best_overall), ("best ML-only", best_pure), ("best edge model", best_edge)]:
        zones, wmode, name = bool(r.zones), r.weights, r.model
        w = weights(yd, sd, wmode)
        cal = CalibratedClassifierCV(base_models()[name], method="sigmoid", cv=StratifiedKFold(5, shuffle=True, random_state=SEED))
        cal.fit(X[zones], yd, sample_weight=w)
        P = np.zeros((len(ye), len(C.FAULTS)))
        P[:, [C.FAULTS.index(c) for c in cal.classes_]] = cal.predict_proba(XE[zones])
        if pd.notna(r.hybrid_threshold):
            p, low = hybrid_predict(P, C.FAULTS, duv_e, float(r.hybrid_threshold))
        else:
            p, low = np.array(C.FAULTS, dtype=object)[P.argmax(1)], np.zeros(len(ye), bool)
        preds[role] = p
        lo, hi = boot_ci(ye, p, lambda a, b: f1_score(a, b, labels=C.FAULTS, average="macro", zero_division=0))
        alo, ahi = boot_ci(ye, p, accuracy_score)
        res.append(dict(role=role, candidate=r.candidate, **metrics(ye, p), acc_ci_lo=alo, acc_ci_hi=ahi,
                        f1_ci_lo=lo, f1_ci_hi=hi, deferred_to_duval=low.mean()))
    for rn in ["Duval Triangle 1"]:
        lo, hi = boot_ci(ye, duv_e, lambda a, b: f1_score(a, b, labels=C.FAULTS, average="macro", zero_division=0))
        alo, ahi = boot_ci(ye, duv_e, accuracy_score)
        res.append(dict(role="rule baseline", candidate=rn, **metrics(ye, duv_e), acc_ci_lo=alo, acc_ci_hi=ahi, f1_ci_lo=lo, f1_ci_hi=hi))
    pd.DataFrame(res).round(4).to_csv(f"{out}/E7_final_candidates_TC10.csv", index=False)
    mc = [dict(comparison=f"{k} vs Duval Triangle 1", **dict(zip(["only_model_right", "only_duval_right", "p_value"], mcnemar(ye, v, duv_e))))
          for k, v in preds.items()]
    pd.DataFrame(mc).to_csv(f"{out}/E7_mcnemar_TC10.csv", index=False)
    choice = dict(best_overall=best_overall.candidate, best_ml_only=best_pure.candidate, best_edge=best_edge.candidate)
    json.dump(choice, open(f"{out}/E7_choice.json", "w"), indent=2)
    return choice

if __name__ == "__main__":
    print(main(sys.argv[1], sys.argv[2]))
