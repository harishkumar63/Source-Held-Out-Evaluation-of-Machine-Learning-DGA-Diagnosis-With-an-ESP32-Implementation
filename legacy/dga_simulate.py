# dga_simulate.py
# Generates synthetic DGA gas concentration dataset
# Based on IEEE C57.104 standard gas concentration ranges
# 7 Duval Triangle fault zones + Normal condition
# Gases: H2, CH4, C2H2, C2H4, C2H6, CO (ppm)
# Output: dga_dataset.csv

import os
import numpy as np
import pandas as pd

np.random.seed(42)
SAMPLES_PER_CLASS = 500

# ── Fault zone definitions ────────────────────────────────
# Gas ranges in ppm per IEEE C57.104 and Duval Triangle
# Format: [min, max] for each gas [H2, CH4, C2H2, C2H4, C2H6, CO]

fault_zones = {
    'Normal': {
        'H2':   [0,   100],
        'CH4':  [0,   120],
        'C2H2': [0,     1],
        'C2H4': [0,    50],
        'C2H6': [0,    65],
        'CO':   [0,   350],
    },
    'PD': {  # Partial Discharge
        'H2':   [100, 1800],
        'CH4':  [10,   200],
        'C2H2': [0,      3],
        'C2H4': [0,     20],
        'C2H6': [0,     30],
        'CO':   [0,    200],
    },
    'D1': {  # Low energy discharge
        'H2':   [200, 2000],
        'CH4':  [50,   500],
        'C2H2': [10,   200],
        'C2H4': [20,   200],
        'C2H6': [10,   100],
        'CO':   [50,   400],
    },
    'D2': {  # High energy discharge / arcing
        'H2':   [500, 5000],
        'CH4':  [100,  800],
        'C2H2': [200, 2000],
        'C2H4': [100,  800],
        'C2H6': [20,   200],
        'CO':   [100,  600],
    },
    'T1': {  # Thermal fault < 300°C
        'H2':   [50,   500],
        'CH4':  [200, 2000],
        'C2H2': [0,      5],
        'C2H4': [50,   500],
        'C2H6': [100,  800],
        'CO':   [200, 1000],
    },
    'T2': {  # Thermal fault 300-700°C
        'H2':   [50,   400],
        'CH4':  [300, 2500],
        'C2H2': [5,     50],
        'C2H4': [200, 1500],
        'C2H6': [100,  600],
        'CO':   [100,  600],
    },
    'T3': {  # Thermal fault > 700°C
        'H2':   [100,  800],
        'CH4':  [500, 4000],
        'C2H2': [30,   300],
        'C2H4': [500, 4000],
        'C2H6': [200, 1000],
        'CO':   [50,   400],
    },
    'DT': {  # Mixed thermal + discharge
        'H2':   [300, 3000],
        'CH4':  [200, 1500],
        'C2H2': [50,   500],
        'C2H4': [200, 1500],
        'C2H6': [50,   300],
        'CO':   [100,  700],
    },
}

# ── Generate samples ──────────────────────────────────────
gases = ['H2', 'CH4', 'C2H2', 'C2H4', 'C2H6', 'CO']
records = []

for label, ranges in fault_zones.items():
    for _ in range(SAMPLES_PER_CLASS):
        row = {}
        for gas in gases:
            lo, hi = ranges[gas]
            # Log-uniform sampling — gas concentrations span orders of magnitude
            if lo == 0:
                lo = 0.01
            val = np.exp(np.random.uniform(np.log(lo), np.log(hi)))
            row[gas] = round(val, 3)

        # Duval Triangle ratios — core features
        total = row['CH4'] + row['C2H2'] + row['C2H4']
        if total > 0:
            row['pct_CH4']  = round(row['CH4']  / total * 100, 3)
            row['pct_C2H2'] = round(row['C2H2'] / total * 100, 3)
            row['pct_C2H4'] = round(row['C2H4'] / total * 100, 3)
        else:
            row['pct_CH4']  = 0
            row['pct_C2H2'] = 0
            row['pct_C2H4'] = 0

        # Additional ratio features (Rogers Ratio — supplementary)
        row['ratio_CH4_H2']   = round(row['CH4']  / max(row['H2'],  0.01), 4)
        row['ratio_C2H2_C2H4']= round(row['C2H2'] / max(row['C2H4'],0.01), 4)
        row['ratio_C2H4_C2H6']= round(row['C2H4'] / max(row['C2H6'],0.01), 4)

        row['label'] = label
        records.append(row)

df = pd.DataFrame(records)

# Shuffle
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# Save
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
df.to_csv(os.path.join(SCRIPT_DIR, 'dga_dataset.csv'), index=False)

print(f"Generated {len(df)} samples across {len(fault_zones)} classes")
print(f"\nClass distribution:")
print(df['label'].value_counts())
print(f"\nFeature columns: {[c for c in df.columns if c != 'label']}")
print(f"\nSample row:")
print(df.iloc[0])
print(f"\nSaved to dga_dataset.csv")

