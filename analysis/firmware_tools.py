"""firmware_tools.py - builds the ESP32 Arduino sketch folder from the exported model.

export_esp32.py writes double-precision C. The ESP32's floating-point unit handles
single precision only, so this script:
  1. converts dga_infer.c/.h and dga_model.h to float (types, maths functions, literals),
  2. adds dga_duval_only(), used by the sketch to time the Duval Triangle alone,
  3. writes test_vectors.h: the 116 IEC TC 10 cases with the Python model's outputs,
  4. copies these next to the sketch (DGA_ESP32_Test.ino) in <sketch_dir>,
  5. with <provenance.csv> and <revision_dir>, compiles the double- and single-precision C
     on this computer and compares both with Python on the 629 records and the 69
     transformers without a diagnosed fault (R9_float32_check.json).

Usage: python firmware_tools.py <out_dir_of_export_esp32> <dga_clean.csv> <sketch_dir>
                                [<provenance.csv> <revision_dir>]
"""
import os, re, sys, json, subprocess, tempfile
import numpy as np, pandas as pd, joblib
import dga_core as C
from export_esp32 import hybrid_label

FLOAT_LIT_MODEL = re.compile(r'(?<![\w.])(-?\d+\.\d+(?:[eE][-+]?\d+)?)(?![\w.])')
FLOAT_LIT_CODE = re.compile(r'(?<![\w.])(\d+\.\d*(?:[eE][-+]?\d+)?|\d+[eE][-+]?\d+)(?![\w.])')

def to_float_code(src):
    s = re.sub(r'\bdouble\b', 'float', src)
    for fn in ("log10", "exp", "fabs", "sqrt"):
        s = re.sub(r'\b%s\(' % fn, fn + 'f(', s)
    return FLOAT_LIT_CODE.sub(lambda m: m.group(1) + 'f', s)

def to_float_model(src):
    s = src.replace('static const double', 'static const float')
    return FLOAT_LIT_MODEL.sub(lambda m: m.group(1) + 'f', s)

DUVAL_ONLY_C = """
/* Duval Triangle 1 on its own, for timing the rule method against the model. */
void dga_duval_only(float ch4, float c2h4, float c2h2, char out[3]) { duval_t1(ch4, c2h4, c2h2, out); }
"""
PROTO = "dga_result_t dga_diagnose(float h2, float ch4, float c2h2, float c2h4, float c2h6);\n"
DUVAL_ONLY_H = ("/* Duval Triangle 1 alone (CH4, C2H4, C2H2 in ppm), for timing comparisons */\n"
                "void dga_duval_only(float ch4, float c2h4, float c2h2, char out[3]);\n")

def test_vectors(clean, model_path):
    d = pd.read_csv(clean); t = d[d.split != "dev"].reset_index(drop=True)
    G = t[C.GASES].to_numpy(float)
    cal = joblib.load(model_path)["model"]
    P = cal.predict_proba(C.make_features(t[C.GASES]))[:, [list(cal.classes_).index(f) for f in C.FAULTS]]
    lab = hybrid_label(P, G, 0.5)
    idx = lambda s: C.FAULTS.index(s) if s in C.FAULTS else -1
    src = (P.max(1) < 0.5).astype(int)
    L = ["/* test_vectors.h - the 116 IEC TC 10 cases with the Python reference outputs.",
         " * Generated from dga_clean.csv and edge_model.joblib. Gases in ppm: H2, CH4, C2H2, C2H4, C2H6.",
         " * Class index: 0..5 = PD, D1, D2, T1, T2, T3; -1 = laboratory sample. */",
         "#ifndef TEST_VECTORS_H", "#define TEST_VECTORS_H", f"#define N_VECTORS {len(t)}",
         "typedef struct { float gas[5]; signed char true_cls; signed char py_cls; signed char py_src; float py_prob[6]; } test_vector_t;",
         "static const test_vector_t TEST_VECTORS[N_VECTORS] = {"]
    for i in range(len(t)):
        g = ", ".join(f"{v:.6g}f" for v in G[i]); p = ", ".join(f"{v:.7f}f" for v in P[i])
        L.append(f"  {{{{{g}}}, {idx(t.fault_type[i])}, {idx(lab[i])}, {src[i]}, {{{p}}}}},  /* {t.sample_id[i]} */")
    L += ["};", "#endif", ""]
    s = "\n".join(L)
    return re.sub(r'(?<![\w.])(\d+)f\b', r'\1.0f', s)   # 32930f is not valid C++

def main(out, clean, sketch):
    fw = os.path.join(out, "firmware"); os.makedirs(sketch, exist_ok=True)
    c = to_float_code(open(os.path.join(fw, "dga_infer.c")).read()) + DUVAL_ONLY_C
    h = to_float_code(open(os.path.join(fw, "dga_infer.h")).read())
    assert PROTO in h; h = h.replace(PROTO, PROTO + DUVAL_ONLY_H, 1)
    m = to_float_model(open(os.path.join(fw, "dga_model.h")).read())
    for name, txt in [("dga_infer.c", c), ("dga_infer.h", h), ("dga_model.h", m),
                      ("test_vectors.h", test_vectors(clean, os.path.join(out, "edge_model.joblib")))]:
        open(os.path.join(sketch, name), "w").write(txt)
    print("wrote", sketch)

def c_outputs(src_dir, files, harness, G):
    """Compile dga_infer.c with a stdin harness and return its six class probabilities for G."""
    with tempfile.TemporaryDirectory() as tmp:
        for name, txt in files.items():
            open(os.path.join(tmp, name), "w").write(txt)
        open(os.path.join(tmp, "harness.c"), "w").write(harness)
        exe = os.path.join(tmp, "harness")
        subprocess.run(["gcc", "-O2", "-std=c99", "-Wall", "-o", exe, os.path.join(tmp, "dga_infer.c"),
                        os.path.join(tmp, "harness.c"), "-lm"], check=True)
        inp = "\n".join(" ".join(f"{v:.6f}" for v in r) for r in G) + "\n"
        res = subprocess.run([exe], input=inp, capture_output=True, text=True, check=True).stdout.strip().splitlines()
    return np.array([[float(x) for x in l.split()[2:8]] for l in res]), np.array([l.split()[0] for l in res], dtype=object)

def float32_check(out, clean, sketch, prov, rev):
    fw = os.path.join(out, "firmware")
    d = pd.read_csv(clean); raw = pd.read_csv(prov)
    nf = raw[raw.group == "abnormal_no_fault"]
    G = np.vstack([d[C.GASES].to_numpy(float), nf[C.GASES].fillna(0).to_numpy(float)])
    cal = joblib.load(os.path.join(out, "edge_model.joblib"))["model"]
    P = cal.predict_proba(C.make_features(pd.DataFrame(G, columns=C.GASES)))[:, [list(cal.classes_).index(f) for f in C.FAULTS]]
    lab = hybrid_label(P, G, 0.5)
    harness64 = open(os.path.join(fw, "test_harness.c")).read()
    harness32 = harness64.replace("double h2", "float h2").replace("%lf %lf %lf %lf %lf", "%f %f %f %f %f")
    res = {}
    for tag, files, harness in [
            ("t64", {n: open(os.path.join(fw, n)).read() for n in ("dga_infer.c", "dga_infer.h", "dga_model.h")}, harness64),
            ("t32", {n: open(os.path.join(sketch, n)).read() for n in ("dga_infer.c", "dga_infer.h", "dga_model.h")}, harness32)]:
        cp, cl = c_outputs(fw, files, harness, G)
        res[tag] = dict(n=int(len(G)), max_prob_diff=float(np.abs(cp - P).max()),
                        label_agreement=float(np.mean(cl == lab)), n_disagree=int(np.sum(cl != lab)))
    os.makedirs(rev, exist_ok=True)
    json.dump(res, open(os.path.join(rev, "R9_float32_check.json"), "w"), indent=1)
    print(res)

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
    if len(sys.argv) > 5:
        float32_check(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5])
