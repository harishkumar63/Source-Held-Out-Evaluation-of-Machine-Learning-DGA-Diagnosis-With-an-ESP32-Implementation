# dga_train.py
# Trains Random Forest on DGA gas concentration dataset
# Dual-method approach: Duval Triangle (rule-based) + RF (ML)
# Output: dga_model.pkl, dga_model_compressed.pkl

import sys
sys.stdout.reconfigure(encoding='utf-8')

import os
import pandas as pd
import numpy as np
import pickle
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import LabelEncoder

# ── Load dataset ──────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(SCRIPT_DIR, 'dga_dataset.csv'))
print(f"Loaded {len(df)} samples\n")

# Features and labels
feature_cols = ['H2', 'CH4', 'C2H2', 'C2H4', 'C2H6', 'CO',
                'pct_CH4', 'pct_C2H2', 'pct_C2H4',
                'ratio_CH4_H2', 'ratio_C2H2_C2H4', 'ratio_C2H4_C2H6']

X = df[feature_cols].values
y = df['label'].values

# Encode labels
le = LabelEncoder()
y_enc = le.fit_transform(y)
print(f"Classes: {list(le.classes_)}\n")

# ── Train/test split ──────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y_enc, test_size=0.2, random_state=42, stratify=y_enc)

print(f"Train: {len(X_train)} | Test: {len(X_test)}\n")

# ── Full Random Forest ────────────────────────────────────
print("Training full Random Forest...")
rf_full = RandomForestClassifier(
    n_estimators=200,
    max_depth=None,
    min_samples_split=2,
    random_state=42,
    n_jobs=-1
)
rf_full.fit(X_train, y_train)
y_pred_full = rf_full.predict(X_test)
acc_full = accuracy_score(y_test, y_pred_full)
print(f"Full RF Accuracy: {acc_full*100:.2f}%\n")

# ── Compressed RF (for ESP32 deployment) ─────────────────
print("Training compressed Random Forest (ESP32)...")
rf_comp = RandomForestClassifier(
    n_estimators=15,
    max_depth=8,
    min_samples_split=5,
    random_state=42,
    n_jobs=-1
)
rf_comp.fit(X_train, y_train)
y_pred_comp = rf_comp.predict(X_test)
acc_comp = accuracy_score(y_test, y_pred_comp)
print(f"Compressed RF Accuracy: {acc_comp*100:.2f}%\n")

# ── Classification report ─────────────────────────────────
print("=== Full Model Classification Report ===")
print(classification_report(y_test, y_pred_full,
      target_names=le.classes_))

# ── Cross-validation ──────────────────────────────────────
print("Cross-validation (5-fold) on full model...")
cv_scores = cross_val_score(rf_full, X, y_enc, cv=5, scoring='accuracy')
print(f"CV Accuracy: {cv_scores.mean()*100:.2f}% +/- {cv_scores.std()*100:.2f}%\n")

# ── Feature importance ────────────────────────────────────
print("=== Feature Importance ===")
importances = rf_full.feature_importances_
for feat, imp in sorted(zip(feature_cols, importances),
                         key=lambda x: -x[1]):
    print(f"  {feat:<25} {imp*100:.2f}%")

# ── Duval Triangle classifier (rule-based) ────────────────
def duval_triangle(pct_CH4, pct_C2H2, pct_C2H4):
    """
    IEC 60599 Duval Triangle zone boundaries
    Returns fault zone label
    """
    x = pct_C2H4
    y = pct_C2H2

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

# Apply Duval Triangle to test set
df_test = df.iloc[len(X_train):]  # approximate test slice for demo
duval_preds = df[['pct_CH4', 'pct_C2H2', 'pct_C2H4', 'label']].copy()
duval_preds['duval_pred'] = duval_preds.apply(
    lambda r: duval_triangle(r['pct_CH4'], r['pct_C2H2'], r['pct_C2H4']), axis=1)

# Duval accuracy (excludes Normal — triangle doesn't classify Normal)
duval_non_normal = duval_preds[duval_preds['label'] != 'Normal']
duval_acc = (duval_non_normal['label'] == duval_non_normal['duval_pred']).mean()
print(f"\n=== Duval Triangle Rule-Based Accuracy (non-Normal): {duval_acc*100:.2f}% ===")

# ── Combined prediction function ──────────────────────────
print("\n=== Combined Method Demo ===")
print("Sample predictions (RF + Duval Triangle):\n")

sample_indices = [0, 10, 50, 200, 500, 1000, 1500, 2000]
for idx in sample_indices:
    row = df.iloc[idx]
    features = np.array([[row[f] for f in feature_cols]])
    rf_label = le.inverse_transform(rf_full.predict(features))[0]
    duval_label = duval_triangle(row['pct_CH4'], row['pct_C2H2'], row['pct_C2H4'])
    true_label = row['label']
    agree = "AGREE" if rf_label == duval_label else "DISAGREE - flag for review"
    print(f"  True: {true_label:<8} | RF: {rf_label:<8} | Duval: {duval_label:<8} | {agree}")

# ── Save models ───────────────────────────────────────────
with open(os.path.join(SCRIPT_DIR, 'dga_model_full.pkl'), 'wb') as f:
    pickle.dump({'model': rf_full, 'encoder': le,
                 'features': feature_cols}, f)

with open(os.path.join(SCRIPT_DIR, 'dga_model_compressed.pkl'), 'wb') as f:
    pickle.dump({'model': rf_comp, 'encoder': le,
                 'features': feature_cols}, f)

print(f"\nSaved: dga_model_full.pkl, dga_model_compressed.pkl")
print(f"\nSummary:")
print(f"  Full RF accuracy     : {acc_full*100:.2f}%")
print(f"  Compressed accuracy  : {acc_comp*100:.2f}%")
print(f"  CV accuracy          : {cv_scores.mean()*100:.2f}% +/- {cv_scores.std()*100:.2f}%")
print(f"  Duval Triangle acc   : {duval_acc*100:.2f}% (non-Normal cases)")
print(f"  Classes              : {list(le.classes_)}")
print(f"  Features             : {len(feature_cols)}")

