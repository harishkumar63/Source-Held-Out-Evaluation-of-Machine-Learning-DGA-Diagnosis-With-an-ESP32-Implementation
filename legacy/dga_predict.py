# dga_predict.py
# Combined Duval Triangle + Random Forest DGA fault classifier
# Runs on ESP32 (compressed model) or PC (full model)
# Input: raw gas concentrations from MQ sensors (ppm)
# Output: fault zone, confidence, alert level, recommended action

import sys
sys.stdout.reconfigure(encoding='utf-8')

import os
import numpy as np
import pickle

# ── Load model ────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(SCRIPT_DIR, 'dga_model_compressed.pkl')   # use dga_model_full.pkl for PC

with open(MODEL_PATH, 'rb') as f:
    data = pickle.load(f)

model    = data['model']
encoder  = data['encoder']
features = data['features']

print(f"Loaded model: {MODEL_PATH}")
print(f"Classes: {list(encoder.classes_)}\n")

# ── Duval Triangle classifier (rule-based) ────────────────
def duval_triangle(pct_CH4, pct_C2H2, pct_C2H4):
    """
    IEC 60599 Duval Triangle zone classification
    Input: percentage contributions of CH4, C2H2, C2H4
    Returns: fault zone string
    """
    if pct_C2H2 < 4 and pct_C2H4 < 20:
        return 'PD'
    elif pct_C2H2 >= 4 and pct_C2H2 < 29 and pct_C2H4 < 20:
        return 'D1'
    elif pct_C2H2 >= 29:
        return 'D2'
    elif pct_CH4 >= 98 and pct_C2H2 < 4 and pct_C2H4 < 2:
        return 'T1'
    elif pct_C2H4 >= 20 and pct_C2H4 < 50 and pct_C2H2 < 29:
        return 'T2'
    elif pct_C2H4 >= 50 and pct_C2H2 < 29:
        return 'T3'
    else:
        return 'DT'

# ── Alert level mapping ───────────────────────────────────
alert_levels = {
    'Normal': ('GREEN',  'No action required — transformer healthy'),
    'PD':     ('YELLOW', 'Partial Discharge detected — schedule inspection within 30 days'),
    'D1':     ('ORANGE', 'Low energy discharge — inspect within 7 days'),
    'D2':     ('RED',    'High energy arcing — IMMEDIATE shutdown and inspection required'),
    'T1':     ('YELLOW', 'Thermal fault <300C — monitor closely, inspect within 14 days'),
    'T2':     ('ORANGE', 'Thermal fault 300-700C — inspect within 7 days'),
    'T3':     ('RED',    'Severe thermal fault >700C — shutdown risk, inspect immediately'),
    'DT':     ('RED',    'Mixed thermal+discharge — critical condition, immediate inspection'),
}

# ── Feature engineering from raw gas readings ─────────────
def engineer_features(H2, CH4, C2H2, C2H4, C2H6, CO):
    """
    Computes all 12 features from raw gas concentrations
    Input: gas concentrations in ppm
    Returns: feature array ready for model
    """
    # Duval Triangle percentages
    total = CH4 + C2H2 + C2H4
    if total > 0:
        pct_CH4  = CH4  / total * 100
        pct_C2H2 = C2H2 / total * 100
        pct_C2H4 = C2H4 / total * 100
    else:
        pct_CH4 = pct_C2H2 = pct_C2H4 = 0

    # Rogers ratios
    ratio_CH4_H2    = CH4  / max(H2,   0.01)
    ratio_C2H2_C2H4 = C2H2 / max(C2H4, 0.01)
    ratio_C2H4_C2H6 = C2H4 / max(C2H6, 0.01)

    return np.array([[H2, CH4, C2H2, C2H4, C2H6, CO,
                      pct_CH4, pct_C2H2, pct_C2H4,
                      ratio_CH4_H2, ratio_C2H2_C2H4, ratio_C2H4_C2H6]]), \
           pct_CH4, pct_C2H2, pct_C2H4

# ── Main prediction function ──────────────────────────────
def predict_dga(H2, CH4, C2H2, C2H4, C2H6, CO, device_id='DT_001'):
    """
    Combined Duval Triangle + RF prediction
    Returns: dict with all prediction details
    """
    # Feature engineering
    X, pct_CH4, pct_C2H2, pct_C2H4 = engineer_features(
        H2, CH4, C2H2, C2H4, C2H6, CO)

    # RF prediction + confidence
    rf_pred_enc  = model.predict(X)[0]
    rf_pred      = encoder.inverse_transform([rf_pred_enc])[0]
    rf_proba     = model.predict_proba(X)[0]
    rf_confidence = rf_proba[rf_pred_enc] * 100

    # Duval Triangle prediction
    duval_pred = duval_triangle(pct_CH4, pct_C2H2, pct_C2H4)

    # Agreement check
    # Normal class handled separately — Duval Triangle doesn't classify Normal
    if rf_pred == 'Normal':
        final_pred  = 'Normal'
        agreement   = 'RF_NORMAL'
        confidence  = rf_confidence
    elif rf_pred == duval_pred:
        final_pred  = rf_pred
        agreement   = 'HIGH'      # Both methods agree
        confidence  = rf_confidence
    else:
        final_pred  = rf_pred     # Trust RF over Duval when disagreeing
        agreement   = 'LOW'       # Flag for manual review
        confidence  = rf_confidence * 0.7   # Reduce confidence on disagreement

    alert_color, action = alert_levels.get(final_pred, ('GREY', 'Unknown'))

    return {
        'device_id'    : device_id,
        'rf_pred'      : rf_pred,
        'duval_pred'   : duval_pred,
        'final_pred'   : final_pred,
        'confidence'   : round(confidence, 1),
        'agreement'    : agreement,
        'alert'        : alert_color,
        'action'       : action,
        'pct_CH4'      : round(pct_CH4,  2),
        'pct_C2H2'     : round(pct_C2H2, 2),
        'pct_C2H4'     : round(pct_C2H4, 2),
        'gases_ppm'    : {'H2': H2, 'CH4': CH4, 'C2H2': C2H2,
                          'C2H4': C2H4, 'C2H6': C2H6, 'CO': CO}
    }

def print_result(result):
    print(f"\n{'='*55}")
    print(f"  Device       : {result['device_id']}")
    print(f"  RF Pred      : {result['rf_pred']}")
    print(f"  Duval Pred   : {result['duval_pred']}")
    print(f"  Final        : {result['final_pred']} ({result['confidence']:.1f}% confidence)")
    print(f"  Agreement    : {result['agreement']}")
    print(f"  Alert        : {result['alert']}")
    print(f"  Action       : {result['action']}")
    print(f"  Duval Ratios : CH4={result['pct_CH4']}% | "
          f"C2H2={result['pct_C2H2']}% | C2H4={result['pct_C2H4']}%")
    print(f"{'='*55}")

# ── Test cases ────────────────────────────────────────────
print("=== DGA Prediction Demo ===\n")

test_cases = [
    # (H2,   CH4,  C2H2, C2H4, C2H6, CO,   expected,  description)
    (20,    30,    0.5,   5,    10,   100,  'Normal',  'Healthy transformer'),
    (1200,  80,    1.0,   10,   15,   150,  'PD',      'Partial discharge'),
    (800,   200,  80.0,   60,   30,   300,  'D1',      'Low energy discharge'),
    (2000,  400, 800.0,  300,   80,   500,  'D2',      'High energy arcing'),
    (100,   900,   2.0,  100,  600,   800,  'T1',      'Thermal fault <300C'),
    (200,  1500,  20.0,  800,  400,   400,  'T2',      'Thermal fault 300-700C'),
    (400,  2000,  100.0, 2000, 600,   300,  'T3',      'Thermal fault >700C'),
    (1000,  600, 200.0,  800,  150,   600,  'DT',      'Mixed thermal+discharge'),
]

all_correct = 0
for H2, CH4, C2H2, C2H4, C2H6, CO, expected, desc in test_cases:
    result = predict_dga(H2, CH4, C2H2, C2H4, C2H6, CO, device_id='DT_047')
    correct = result['final_pred'] == expected
    if correct:
        all_correct += 1
    status = 'CORRECT' if correct else f'WRONG (expected {expected})'
    print(f"[{status}] {desc}")
    print_result(result)

print(f"\n=== Test Accuracy: {all_correct}/{len(test_cases)} ===")