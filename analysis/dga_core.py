"""dga_core.py - shared DGA feature engineering and rule-based interpretation methods.

Gases (ppm = uL/L): H2, CH4, C2H2, C2H4, C2H6.

Rule methods implemented:
  * Duval Triangle 1 (Duval 2002; zones as in IEC 60599 / IEEE C57.104-2019)
  * Duval Pentagon 1 (Duval & Lamarre 2014)
  * IEC 60599 three-ratio method (basic gas ratios)

Every function works on plain floats so the same logic can be ported to C
for the ESP32 (see export_esp32.py, which generates the C feature code).
"""
import math
import numpy as np

GASES = ["H2", "CH4", "C2H2", "C2H4", "C2H6"]
FAULTS = ["PD", "D1", "D2", "T1", "T2", "T3"]
RATIO_EPS = 1.0  # ppm added to numerator and denominator of log-ratios

# ---------------------------------------------------------------- Duval Triangle 1
def duval_triangle_1(ch4, c2h4, c2h2):
    """Zone of Duval Triangle 1. Inputs in ppm. Returns PD/T1/T2/T3/D1/D2/DT or None."""
    total = ch4 + c2h4 + c2h2
    if total <= 0:
        return None
    m, e, a = (100.0 * g / total for g in (ch4, c2h4, c2h2))  # %CH4, %C2H4, %C2H2
    if m >= 98:
        return "PD"
    if a >= 13 and e < 23:
        return "D1"
    if (a >= 29 and e >= 23) or (13 <= a < 29 and 23 <= e < 40):
        return "D2"
    if a < 4 and e < 20:
        return "T1"
    if a < 4 and 20 <= e < 50:
        return "T2"
    if a < 15 and e >= 50:
        return "T3"
    return "DT"

# ---------------------------------------------------------------- Duval Pentagon 1
# Axis order and 40 % summits from Duval & Lamarre (2014): H2, C2H6, CH4, C2H4, C2H2
_PENT_AXES = {"H2": (0.0, 40.0), "C2H6": (-38.0, 12.4), "CH4": (-23.5, -32.4),
              "C2H4": (23.5, -32.4), "C2H2": (38.0, 12.4)}
_PENT_ORDER = ["H2", "C2H6", "CH4", "C2H4", "C2H2"]
PENTAGON1_ZONES = {
    "PD": [(0, 33), (-1, 33), (-1, 24.5), (0, 24.5)],
    "D1": [(0, 40), (38, 12), (32, -6.1), (4, 16), (0, 1.5)],
    "D2": [(4, 16), (32, -6.1), (24.3, -30), (0, -3), (0, 1.5)],
    "T3": [(0, -3), (24.3, -30), (23.5, -32.4), (1, -32.4), (-6, -4)],
    "T2": [(-6, -4), (1, -32.4), (-22.5, -32.4)],
    "T1": [(-6, -4), (-22.5, -32.4), (-23.5, -32.4), (-35, 3.1), (0, 1.5), (0, -3)],
    "S":  [(0, 1.5), (-35, 3.1), (-38, 12.4), (0, 40), (0, 33), (-1, 33), (-1, 24.5), (0, 24.5)],
}

def pentagon_centroid(h2, ch4, c2h2, c2h4, c2h6):
    """Centroid (x, y) of the Duval Pentagon polygon. Returns (nan, nan) if no gas."""
    g = {"H2": h2, "CH4": ch4, "C2H2": c2h2, "C2H4": c2h4, "C2H6": c2h6}
    tot = sum(g.values())
    if tot <= 0:
        return float("nan"), float("nan")
    pts = []
    for k in _PENT_ORDER:
        sx, sy = _PENT_AXES[k]
        r = 100.0 * g[k] / tot / 40.0  # relative % on an axis whose summit is 40 %
        pts.append((sx * r, sy * r))
    # shoelace centroid; fall back to vertex mean for a degenerate polygon
    a = cx = cy = 0.0
    for i in range(5):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % 5]
        c = x0 * y1 - x1 * y0
        a += c
        cx += (x0 + x1) * c
        cy += (y0 + y1) * c
    a *= 0.5
    if abs(a) < 1e-9:
        return (sum(p[0] for p in pts) / 5.0, sum(p[1] for p in pts) / 5.0)
    return cx / (6 * a), cy / (6 * a)

def _in_poly(x, y, poly):
    inside = False
    n = len(poly)
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        if (y0 > y) != (y1 > y):
            xin = x0 + (y - y0) * (x1 - x0) / (y1 - y0)
            if x < xin:
                inside = not inside
    return inside

def duval_pentagon_1(h2, ch4, c2h2, c2h4, c2h6):
    """Zone of Duval Pentagon 1: PD/D1/D2/T1/T2/T3/S, or None if outside every zone."""
    x, y = pentagon_centroid(h2, ch4, c2h2, c2h4, c2h6)
    if math.isnan(x):
        return None
    for z in ["PD", "D1", "D2", "T3", "T2", "T1", "S"]:
        if _in_poly(x, y, PENTAGON1_ZONES[z]):
            return z
    return None

# ---------------------------------------------------------------- IEC 60599 ratios
def iec60599_ratio(h2, ch4, c2h2, c2h4, c2h6, eps=0.1):
    """IEC 60599 basic gas ratio method. Returns a fault code or None (unresolved).
    R1 = C2H2/C2H4, R2 = CH4/H2, R3 = C2H4/C2H6. The first matching row wins."""
    r1 = c2h2 / max(c2h4, eps)
    r2 = ch4 / max(h2, eps)
    r3 = c2h4 / max(c2h6, eps)
    if r2 < 0.1 and r3 < 0.2:
        return "PD"
    if r1 > 1 and 0.1 <= r2 <= 0.5 and r3 > 1:
        return "D1"
    if 0.6 <= r1 <= 2.5 and 0.1 <= r2 <= 1 and r3 > 2:
        return "D2"
    if r2 > 1 and r3 < 1:
        return "T1"
    if r1 < 0.1 and r2 > 1 and 1 <= r3 <= 4:
        return "T2"
    if r1 < 0.2 and r2 > 1 and r3 > 4:
        return "T3"
    return None

# ---------------------------------------------------------------- ML features
FEATURE_NAMES = (
    [f"log_{g}" for g in GASES] + ["log_total"]
    + [f"rel_{g}" for g in GASES]
    + ["tri_CH4", "tri_C2H4", "tri_C2H2"]
    + ["pent_x", "pent_y"]
    + ["lr_C2H2_C2H4", "lr_CH4_H2", "lr_C2H4_C2H6"]
)
RAW_FEATURES = [f"log_{g}" for g in GASES]

def features_one(h2, ch4, c2h2, c2h4, c2h6):
    g = [h2, ch4, c2h2, c2h4, c2h6]
    tot = sum(g)
    logs = [math.log10(v + 1.0) for v in g]
    rel = [v / tot if tot > 0 else 0.0 for v in g]
    t = ch4 + c2h4 + c2h2
    tri = [ch4 / t, c2h4 / t, c2h2 / t] if t > 0 else [0.0, 0.0, 0.0]
    px, py = pentagon_centroid(*g) if tot > 0 else (0.0, 0.0)
    e = RATIO_EPS
    lr = [math.log10((c2h2 + e) / (c2h4 + e)), math.log10((ch4 + e) / (h2 + e)),
          math.log10((c2h4 + e) / (c2h6 + e))]
    return logs + [math.log10(tot + 1.0)] + rel + tri + [px / 40.0, py / 40.0] + lr

TRI_ZONES = ["PD", "D1", "D2", "T1", "T2", "T3", "DT"]
PENT_ZONES = ["PD", "D1", "D2", "T1", "T2", "T3", "S"]
ZONE_FEATURE_NAMES = [f"tri_is_{z}" for z in TRI_ZONES] + [f"pent_is_{z}" for z in PENT_ZONES]

def zone_onehot_one(h2, ch4, c2h2, c2h4, c2h6):
    t = duval_triangle_1(ch4, c2h4, c2h2)
    p = duval_pentagon_1(h2, ch4, c2h2, c2h4, c2h6)
    return [1.0 if t == z else 0.0 for z in TRI_ZONES] + [1.0 if p == z else 0.0 for z in PENT_ZONES]

def make_features(df, zones=False):
    """DataFrame with columns H2, CH4, C2H2, C2H4, C2H6 -> feature matrix.
    zones=False: 19 continuous features; zones=True: + 14 Duval zone indicators (33)."""
    G = df[GASES].to_numpy(float)
    X = np.array([features_one(*r) for r in G], dtype=float)
    if zones:
        X = np.hstack([X, np.array([zone_onehot_one(*r) for r in G], dtype=float)])
    return X
