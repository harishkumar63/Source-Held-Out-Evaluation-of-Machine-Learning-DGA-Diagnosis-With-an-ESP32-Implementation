"""dga_predict.py - diagnose one DGA reading on a PC or gateway with the exported edge model.

Gives the same answer as the ESP32 firmware (firmware/dga_infer.c): calibrated
fault probabilities, an abstain decision ("send oil to lab") and the Duval
Triangle 1 zone shown alongside for the engineer.

Fault diagnosis assumes gas levels are already abnormal. Screen readings first
with IEEE C57.104-2019 status levels (Table 1 to 4, for the transformer's age
and O2/N2 ratio); fill GAS_LIMITS_PPM below from the standard before use.

Usage:  python dga_predict.py <edge_model.joblib> H2 CH4 C2H2 C2H4 C2H6
"""
import sys
import numpy as np
import pandas as pd
import joblib
import dga_core as C

# Fill from IEEE C57.104-2019 Table 1 for your transformer before field use.
# While left as None, the screen is skipped and every reading is diagnosed.
GAS_LIMITS_PPM = {"H2": None, "CH4": None, "C2H2": None, "C2H4": None, "C2H6": None}

ACTIONS = {
    "PD": "Partial discharge: confirm with lab DGA, plan inspection",
    "D1": "Low-energy discharge: confirm with lab DGA, inspect soon",
    "D2": "High-energy arcing: urgent - confirm and consider removing from service",
    "T1": "Thermal fault < 300 C: increase sampling rate, check loading and cooling",
    "T2": "Thermal fault 300-700 C: confirm with lab DGA, inspect",
    "T3": "Thermal fault > 700 C: urgent - confirm and inspect",
}

def screen(g):
    lim = [(k, GAS_LIMITS_PPM[k]) for k in C.GASES if GAS_LIMITS_PPM[k] is not None]
    if not lim:
        return None
    return any(g[C.GASES.index(k)] > v for k, v in lim)

def diagnose(bundle, h2, ch4, c2h2, c2h4, c2h6):
    g = [h2, ch4, c2h2, c2h4, c2h6]
    abnormal = screen(g)
    out = {"gases_ppm": dict(zip(C.GASES, g)), "duval_triangle_1": C.duval_triangle_1(ch4, c2h4, c2h2)}
    if abnormal is False:
        out.update(status="normal (below C57.104 limits)", fault=None)
        return out
    model, thr = bundle["model"], bundle["hybrid_threshold"]
    X = C.make_features(pd.DataFrame([g], columns=C.GASES))
    p = model.predict_proba(X)[0]
    k = int(np.argmax(p)); cls = model.classes_[k]
    out["probabilities"] = {c: round(float(v), 3) for c, v in zip(model.classes_, p)}
    out["confidence"] = round(float(p[k]), 3)
    duv = out["duval_triangle_1"]
    if p[k] >= thr:                                   # confident model diagnosis
        out.update(status="fault", fault=cls, decided_by="model", action=ACTIONS[cls])
        if duv not in (cls, None):
            out["note"] = f"Duval Triangle 1 says {duv}; a lab check would settle it"
    elif duv in C.FAULTS:                             # hybrid rule: fall back to Duval Triangle 1
        out.update(status="fault", fault=duv, decided_by="Duval Triangle 1 (model confidence "
                   f"{p[k]:.2f} < {thr:.2f})", action=ACTIONS[duv])
    else:                                             # Duval zone DT or no gas: ask the lab
        out.update(status="uncertain", fault=None, decided_by="none",
                   action="Model unsure and Duval zone is mixed (DT): send an oil sample for lab GC analysis")
    return out

if __name__ == "__main__":
    b = joblib.load(sys.argv[1])
    for k, v in diagnose(b, *map(float, sys.argv[2:7])).items():
        print(f"{k:18s} {v}")
