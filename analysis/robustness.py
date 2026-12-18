"""robustness.py - E8: sensor-error robustness of the final edge model.

Final edge model (fixed by E7): EdgeRF (30 trees, depth 8), 19 features,
source-balanced weights, sigmoid-calibrated; when its confidence is < 0.5 the
device reports the Duval Triangle 1 zone instead (hybrid).

E8a  choose clean vs. noise-augmented training on the development pool only:
     leave-one-source-out folds, test inputs perturbed at sigma = 0, 0.3, 0.5.
E8b  report accuracy / macro-F1 on IEC TC 10 against sensor error sigma
     (multiplicative log-normal error per gas, readings < 1 ppm set to 0).

Usage:  python robustness.py <dga_clean.csv> <out_dir>
"""
import sys, os, json, warnings
import numpy as np, pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold
import dga_core as C
from run_experiments import add_sensor_error, augment, metrics, NOISE_LEVELS, SEED
from model_selection import base_models, weights, hybrid_predict, duval_vec

warnings.filterwarnings("ignore")
HYB_THR = 0.5
SEL_SIGMAS, SEL_DRAWS, DRAWS = [0.0, 0.3, 0.5], 5, 30

def train(G, y, src, aug):
    if aug:
        Ga, ya = augment(G, y, None)
        sa = np.tile(src, len(ya) // len(y))
    else:
        Ga, ya, sa = G, y, src
    w = weights(ya, sa, "source")
    # ensemble=False: one forest + one set of Platt parameters, exactly what export_esp32.py ships
    cal = CalibratedClassifierCV(base_models()["EdgeRF"], method="sigmoid", cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
                                 ensemble=False)
    return cal.fit(C.make_features(pd.DataFrame(Ga, columns=C.GASES)), ya, sample_weight=w)

def predict(cal, G, hybrid):
    P = np.zeros((len(G), len(C.FAULTS)))
    P[:, [C.FAULTS.index(c) for c in cal.classes_]] = cal.predict_proba(C.make_features(pd.DataFrame(G, columns=C.GASES)))
    if hybrid:
        return hybrid_predict(P, C.FAULTS, duval_vec(G), HYB_THR)[0]
    return np.array(C.FAULTS, dtype=object)[P.argmax(1)]

def main(path, out):
    d = pd.read_csv(path)
    d["fold"] = d.source.replace({"NE Grid": "NE Grid + Fujian", "Fujian": "NE Grid + Fujian"})
    dev, ext = d[d.split == "dev"].reset_index(drop=True), d[d.split == "external_TC10"].reset_index(drop=True)
    Gd, yd, sd = dev[C.GASES].to_numpy(float), dev.fault_type.to_numpy(), dev.fold.to_numpy()
    Ge, ye = ext[C.GASES].to_numpy(float), ext.fault_type.to_numpy()

    # E8a selection on dev
    rng, rows = np.random.default_rng(SEED), []
    for aug in [False, True]:
        for s in sorted(set(sd)):
            tr, te = sd != s, sd == s
            cal = train(Gd[tr], yd[tr], sd[tr], aug)
            for sig in SEL_SIGMAS:
                for k in range(SEL_DRAWS if sig > 0 else 1):
                    Gn = add_sensor_error(Gd[te], sig, rng)
                    rows.append(dict(augmented=aug, fold=s, sigma=sig, draw=k, **metrics(yd[te], predict(cal, Gn, True))))
    sel = pd.DataFrame(rows)
    selsum = sel.groupby(["augmented", "sigma"]).macro_f1.mean().unstack()
    selsum["mean_over_sigmas"] = selsum.mean(1)
    selsum.round(4).to_csv(f"{out}/E8a_augmentation_choice_dev.csv")
    use_aug = bool(selsum["mean_over_sigmas"].idxmax())

    # E8b TC10 noise curves
    fits = {False: train(Gd, yd, sd, False), True: train(Gd, yd, sd, True)}
    rows, rng = [], np.random.default_rng(SEED + 1)
    for sig in NOISE_LEVELS:
        for k in range(DRAWS if sig > 0 else 1):
            Gn = add_sensor_error(Ge, sig, rng)
            for aug, cal in fits.items():
                tag = "noise-augmented" if aug else "clean"
                rows.append(dict(sigma=sig, draw=k, model=f"Hybrid edge model ({tag} training)", **metrics(ye, predict(cal, Gn, True))))
                rows.append(dict(sigma=sig, draw=k, model=f"EdgeRF alone ({tag} training)", **metrics(ye, predict(cal, Gn, False))))
            rows.append(dict(sigma=sig, draw=k, model="Duval Triangle 1", **metrics(ye, duval_vec(Gn))))
            rows.append(dict(sigma=sig, draw=k, model="Duval Pentagon 1",
                             **metrics(ye, np.array([C.duval_pentagon_1(*g) or "unresolved" for g in Gn], dtype=object))))
    e8 = pd.DataFrame(rows); e8.to_csv(f"{out}/E8b_noise_TC10_per_draw.csv", index=False)
    summ = e8.groupby(["model", "sigma"])[["accuracy", "macro_f1"]].agg(["mean", "std"]).round(4)
    summ.to_csv(f"{out}/E8b_noise_TC10_summary.csv")
    json.dump(dict(use_noise_augmentation=use_aug), open(f"{out}/E8_choice.json", "w"))
    return use_aug

if __name__ == "__main__":
    print(main(sys.argv[1], sys.argv[2]))
