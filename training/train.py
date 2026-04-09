"""
HPDC Casting – Defect Prediction Training Script
=================================================
Trains TWO models:
  • model_full.pkl   – all features (baseline)
  • model_early.pkl  – ultra-early features only (main focus)
Also saves scaler_full.pkl and scaler_early.pkl
"""

import os, sys, warnings
warnings.filterwarnings("ignore")

import numpy  as np
import pandas as pd
import joblib

from sklearn.ensemble         import RandomForestClassifier
from sklearn.model_selection  import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing    import StandardScaler
from sklearn.metrics          import (classification_report, confusion_matrix,
                                      roc_auc_score, f1_score)

# Try imbalanced-learn's SMOTE; fall back to a simple random oversample
try:
    from imblearn.over_sampling import SMOTE
    _USE_SMOTE = True
    print("[INFO] imbalanced-learn found – using SMOTE")
except ImportError:
    _USE_SMOTE = False
    print("[INFO] imbalanced-learn NOT found – using simple random oversample")
    print("       Install it with: pip install imbalanced-learn")

def _simple_oversample(X, y, target_minority):
    """Fallback: randomly duplicate minority samples until target count reached."""
    minority_idx = np.where(y == 1)[0]
    needed       = max(0, target_minority - len(minority_idx))
    if needed == 0:
        return X, y
    extra_idx = np.random.choice(minority_idx, size=needed, replace=True)
    X_new = np.vstack([X, X[extra_idx]])
    y_new = np.concatenate([y, y[extra_idx]])
    return X_new, y_new

# ──────────────────────────────────────────────
# PATHS
# ──────────────────────────────────────────────
BASE_DIR  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "shots.csv")
MODEL_DIR = os.path.join(BASE_DIR, "model")
os.makedirs(MODEL_DIR, exist_ok=True)

# ──────────────────────────────────────────────
# 1. LOAD & CLEAN DATA
# ──────────────────────────────────────────────
print("=" * 60)
print("  HPDC CASTING – DEFECT PREDICTION TRAINING")
print("=" * 60)

df = pd.read_csv(DATA_PATH)

# Drop unnamed index column if present
df.drop(columns=[c for c in df.columns if "Unnamed" in c], inplace=True)

# Clean column names  (strip spaces, replace special chars)
df.columns = (df.columns
              .str.strip()
              .str.replace(r"\s+", "_", regex=True)
              .str.replace(r"[^\w]", "_", regex=True))

print(f"\n[1] Data loaded  → {df.shape[0]} rows, {df.shape[1]} cols")
print(f"    Columns: {list(df.columns)}")

# ──────────────────────────────────────────────
# 2. TARGET – binary from No_of_pores
# ──────────────────────────────────────────────
TARGET_RAW = "No_of_pores"
df["defect"] = (df[TARGET_RAW] > 0).astype(int)

print(f"\n[2] Target distribution:")
print(df["defect"].value_counts().to_string())

# ──────────────────────────────────────────────
# 3. FEATURE ENGINEERING – prev_defect
# ──────────────────────────────────────────────
df["prev_defect"] = df["defect"].shift(1).fillna(0).astype(int)

# ──────────────────────────────────────────────
# 4. DEFINE FEATURE SETS
# ──────────────────────────────────────────────
# All numeric columns we want (drop meta columns)
DROP_COLS = {"Time", "Cycle", "casting_status_", "casting_Defect",
             TARGET_RAW, "defect"}

ALL_NUMERIC = [c for c in df.select_dtypes(include=[np.number]).columns
               if c not in DROP_COLS]

# Full model features
FULL_FEATURES = ALL_NUMERIC  # includes prev_defect

# Ultra-early features (available within first ms of shot)
EARLY_CORE    = ["Status", "Lo_V", "V_rise", "P_rise"]
EARLY_FEATURES = [c for c in EARLY_CORE + ["prev_defect"]
                  if c in df.columns]

print(f"\n[3] Full features  ({len(FULL_FEATURES)}): {FULL_FEATURES}")
print(f"    Early features ({len(EARLY_FEATURES)}): {EARLY_FEATURES}")

# ──────────────────────────────────────────────
# 5. HANDLE MISSING VALUES
# ──────────────────────────────────────────────
df[FULL_FEATURES] = df[FULL_FEATURES].fillna(df[FULL_FEATURES].median())
print(f"\n[4] Missing values filled with column medians")

# ──────────────────────────────────────────────
# 6. HELPER – train one model
# ──────────────────────────────────────────────
def train_model(df, features, label, model_name):
    print(f"\n{'─'*60}")
    print(f"  TRAINING: {model_name}")
    print(f"{'─'*60}")

    X = df[features].values
    y = df[label].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Scale
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    # SMOTE – gentle oversample minority (~20-30 % increase)
    minority_count  = (y_train == 1).sum()
    majority_count  = (y_train == 0).sum()
    target_minority = min(majority_count, int(minority_count * 1.25))

    if _USE_SMOTE:
        smote = SMOTE(
            sampling_strategy={1: target_minority},
            random_state=42,
            k_neighbors=min(5, minority_count - 1)
        )
        X_res, y_res = smote.fit_resample(X_train_s, y_train)
    else:
        np.random.seed(42)
        X_res, y_res = _simple_oversample(X_train_s, y_train, target_minority)

    print(f"  After SMOTE  → class 0: {(y_res==0).sum()}  class 1: {(y_res==1).sum()}")

    # Train RandomForest
    clf = RandomForestClassifier(
        n_estimators   = 300,
        max_depth      = 10,
        min_samples_leaf = 4,
        class_weight   = "balanced",
        random_state   = 42,
        n_jobs         = -1
    )
    clf.fit(X_res, y_res)

    # Evaluate
    y_pred = clf.predict(X_test_s)
    y_prob = clf.predict_proba(X_test_s)[:, 1]

    acc    = (y_pred == y_test).mean()
    f1     = f1_score(y_test, y_pred, zero_division=0)
    auc    = roc_auc_score(y_test, y_prob)

    print(f"\n  Test Accuracy : {acc:.4f}")
    print(f"  F1 Score      : {f1:.4f}")
    print(f"  ROC-AUC       : {auc:.4f}")
    print(f"\n  Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["No Defect","Defect"]))

    # Cross-val sanity check
    cv_scores = cross_val_score(clf, X_res, y_res, cv=5, scoring="f1")
    print(f"  5-Fold CV F1  : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    # Feature importances
    imp = pd.Series(clf.feature_importances_, index=features).sort_values(ascending=False)
    print(f"\n  Feature Importances:")
    print(imp.to_string())

    # Save
    model_path  = os.path.join(MODEL_DIR, f"{model_name}.pkl")
    scaler_path = os.path.join(MODEL_DIR, f"scaler_{model_name.split('_')[1]}.pkl")

    joblib.dump(clf,    model_path)
    joblib.dump(scaler, scaler_path)
    print(f"\n  ✅ Saved: {model_path}")
    print(f"  ✅ Saved: {scaler_path}")

    return clf, scaler, {"accuracy": acc, "f1": f1, "auc": auc}

# ──────────────────────────────────────────────
# 7. TRAIN BOTH MODELS
# ──────────────────────────────────────────────
clf_full,  scaler_full,  metrics_full  = train_model(df, FULL_FEATURES,  "defect", "model_full")
clf_early, scaler_early, metrics_early = train_model(df, EARLY_FEATURES, "defect", "model_early")

# ──────────────────────────────────────────────
# 8. SAVE FEATURE LISTS (for API to load)
# ──────────────────────────────────────────────
joblib.dump(FULL_FEATURES,  os.path.join(MODEL_DIR, "features_full.pkl"))
joblib.dump(EARLY_FEATURES, os.path.join(MODEL_DIR, "features_early.pkl"))

# ──────────────────────────────────────────────
# 9. FINAL COMPARISON
# ──────────────────────────────────────────────
print(f"\n{'='*60}")
print("  FINAL MODEL COMPARISON")
print(f"{'='*60}")
print(f"{'Metric':<15} {'Full Model':>15} {'Early Model':>15}")
print(f"{'─'*45}")
for k in ["accuracy", "f1", "auc"]:
    print(f"{k:<15} {metrics_full[k]:>15.4f} {metrics_early[k]:>15.4f}")

print(f"\n{'='*60}")
print("  ALL MODELS SAVED SUCCESSFULLY")
print(f"  Location: {MODEL_DIR}")
print(f"{'='*60}")
