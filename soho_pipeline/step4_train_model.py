"""
STEP 4: Train the three forecasting models.

  Model A  flare_classifier   : will a flare (C1+) start within 24 h?         (all observations)
  Model B  flare_intensity    : how strong will it be? (log10 peak flux)     (observations followed by a flare)
  Model C  flare_timing       : when will it start? (hours, learned as log)  (observations followed by a flare)

Splits are made by sunspot region, so the same region never appears in both training and test data.
Run from the project root:   python soho_pipeline/step4_train_model.py
"""
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, roc_auc_score, classification_report,
                             mean_absolute_error, r2_score)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

from config import *

FEATURES = ["sunspot_area_msh", "magnetic_complexity", "total_magnetic_flux",
            "growth_rate_24h_pct", "pil_gradient"]


def group_split(df, seed=42):
    a = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    tr, tmp = next(a.split(df, groups=df["active_region_id"]))
    tmp_df = df.iloc[tmp]
    b = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=seed)
    va, te = next(b.split(tmp_df, groups=tmp_df["active_region_id"]))
    return df.iloc[tr], tmp_df.iloc[va], tmp_df.iloc[te]


def main():
    df = pd.read_csv(DATASET_CSV).dropna(subset=FEATURES)
    print(f"{len(df)} observations, {df['active_region_id'].nunique()} regions, "
          f"flare-followed fraction {df['will_flare'].mean():.3f}")
    train, val, test = group_split(df)
    scaler = StandardScaler().fit(train[FEATURES])
    X = {n: scaler.transform(d[FEATURES]) for n, d in (("train", train), ("val", val), ("test", test))}
    metrics = {"observations": len(df), "regions": int(df["active_region_id"].nunique())}

    # ---------- Model A: will a flare happen? ----------
    pos, neg = train["will_flare"].sum(), (train["will_flare"] == 0).sum()
    clf = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
                        colsample_bytree=0.8, scale_pos_weight=neg / max(pos, 1),
                        eval_metric="logloss", random_state=42)
    clf.fit(X["train"], train["will_flare"], eval_set=[(X["val"], val["will_flare"])], verbose=False)
    proba = clf.predict_proba(X["test"])[:, 1]
    print("\n=== A. Flare within 24 h (classifier) ===")
    if test["will_flare"].nunique() > 1:
        metrics["flare_accuracy"] = round(accuracy_score(test["will_flare"], proba > 0.5), 3)
        metrics["flare_roc_auc"] = round(roc_auc_score(test["will_flare"], proba), 3)
        print("Accuracy:", metrics["flare_accuracy"], " ROC-AUC:", metrics["flare_roc_auc"])
        print(classification_report(test["will_flare"], proba > 0.5, zero_division=0))
    else:
        print("Test split has only one class; metrics skipped. Use a longer date range.")

    # ---------- Models B and C: only on observations that were followed by a flare ----------
    fl = {n: d[d["will_flare"] == 1].dropna(subset=["log10_peak_flux", "hours_to_flare"])
          for n, d in (("train", train), ("val", val), ("test", test))}
    intensity = XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05, random_state=42)
    intensity.fit(scaler.transform(fl["train"][FEATURES]), fl["train"]["log10_peak_flux"], verbose=False)
    timing = XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05, random_state=42)
    timing.fit(scaler.transform(fl["train"][FEATURES]), np.log1p(fl["train"]["hours_to_flare"]), verbose=False)

    print("\n=== B. Flare intensity (regressor, log10 peak flux) ===")
    if len(fl["test"]) > 1:
        p = intensity.predict(scaler.transform(fl["test"][FEATURES]))
        metrics["intensity_mae_log10"] = round(mean_absolute_error(fl["test"]["log10_peak_flux"], p), 3)
        metrics["intensity_r2"] = round(r2_score(fl["test"]["log10_peak_flux"], p), 3)
        print("MAE (orders of magnitude):", metrics["intensity_mae_log10"], " R2:", metrics["intensity_r2"])
    else:
        print("Too few flare cases in the test split for an intensity score.")

    print("\n=== C. Time to flare onset (regressor, hours) ===")
    if len(fl["test"]) > 1:
        p = np.expm1(timing.predict(scaler.transform(fl["test"][FEATURES]))).clip(min=0)
        metrics["timing_mae_hours"] = round(mean_absolute_error(fl["test"]["hours_to_flare"], p), 2)
        metrics["timing_median_abs_error_hours"] = round(float(np.median(np.abs(fl["test"]["hours_to_flare"] - p))), 2)
        print("MAE (hours):", metrics["timing_mae_hours"],
              " median abs error (hours):", metrics["timing_median_abs_error_hours"])
    else:
        print("Too few flare cases in the test split for a timing score.")

    ML_DIR.mkdir(exist_ok=True)
    joblib.dump(clf, ML_DIR / "flare_classifier.joblib")
    joblib.dump(intensity, ML_DIR / "flare_intensity.joblib")
    joblib.dump(timing, ML_DIR / "flare_timing.joblib")
    joblib.dump(scaler, ML_DIR / "feature_scaler.joblib")
    joblib.dump(FEATURES, ML_DIR / "feature_list.joblib")
    METRICS_JSON.write_text(json.dumps(metrics, indent=2))
    print("\nSaved models and metrics to", ML_DIR)


if __name__ == "__main__":
    main()
