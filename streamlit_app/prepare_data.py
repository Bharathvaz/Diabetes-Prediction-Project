"""
Builds the files the Streamlit dashboard reads, from the outputs of Model.ipynb.

Run once (from the streamlit_app folder):
    python prepare_data.py

Inputs  (../Model/): hgb_diabetes_final.joblib, test.csv and the results CSVs
Outputs (./data/):
    test_predictions.parquet   test set: 22 model features + actual label + predicted probability
    permutation_importance.csv drop in test AUC when each feature is shuffled (all 22 features)
    partial_dependence.csv     average predicted risk as each of the 9 lifestyle features is changed
    model_comparison.csv       validation metrics + AUC for the six models
    threshold_metrics_validation.csv, final_test_metrics.csv, cv_results.csv (copied)
    ./models/hgb_diabetes_final.joblib (copied, used by the risk simulator)
"""
import shutil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "Model"
DATA = HERE / "data"
MODELS = HERE / "models"
DATA.mkdir(exist_ok=True)
MODELS.mkdir(exist_ok=True)

RANDOM_STATE = 42
LIFESTYLE = [
    "smoking_status", "smokeless_tobacco_use", "e_cigarette_use", "pack_years",
    "alcohol_use_past_30_days", "alcohol_days_per_month", "alcohol_drinks_per_week",
    "binge_drinking_occasions", "heavy_alcohol_use",
]

bundle = joblib.load(SRC / "hgb_diabetes_final.joblib")
model, features = bundle["model"], bundle["features"]
shutil.copy(SRC / "hgb_diabetes_final.joblib", MODELS / "hgb_diabetes_final.joblib")

# 1) Test set with predictions -------------------------------------------------
test = pd.read_csv(SRC / "test.csv")
keep = ["row_id"] + features + ["diabetes_status", "target", "prob_final"]
test = test[keep]
# sanity check: the saved probabilities still match the model
check = model.predict_proba(test[features].head(2000))[:, 1]
assert np.allclose(check, test["prob_final"].head(2000)), "model output differs from saved predictions"
test.to_parquet(DATA / "test_predictions.parquet", index=False)
print(f"test_predictions.parquet  {len(test):,} rows")

# 2) Permutation importance (on a 20k sample of the test set, scored by AUC) ----
sample = test.sample(20000, random_state=RANDOM_STATE)
pi = permutation_importance(model, sample[features], sample["target"], scoring="roc_auc",
                            n_repeats=5, random_state=RANDOM_STATE, n_jobs=-1)
imp = pd.DataFrame({"feature": features,
                    "importance_mean": pi.importances_mean,
                    "importance_std": pi.importances_std})
imp["group"] = np.where(imp["feature"].isin(LIFESTYLE), "Smoking / tobacco / alcohol", "Other features")
imp.sort_values("importance_mean", ascending=False).to_csv(DATA / "permutation_importance.csv", index=False)
print("permutation_importance.csv written")

# 3) Partial dependence for the 9 lifestyle features ---------------------------
#    For each value v: set the feature to v for everyone in a 5k sample, average the predicted risk.
pd_sample = test.sample(5000, random_state=RANDOM_STATE)[features]
NUM_GRIDS = {
    "pack_years": [0, 1, 2, 5, 10, 15, 20, 25, 30, 40, 50, 60, 80],
    "alcohol_days_per_month": [0, 1, 2, 3, 4, 5, 8, 10, 12, 15, 20, 25, 30],
    "alcohol_drinks_per_week": [0, 0.25, 0.5, 1, 2, 3, 5, 7, 10, 14, 21, 28],
    "binge_drinking_occasions": [0, 1, 2, 3, 4, 5, 6, 8, 10, 15, 20],
}
rows = []
for feat in LIFESTYLE:
    values = NUM_GRIDS.get(feat) or sorted(test[feat].unique().tolist())
    for v in values:
        Xv = pd_sample.copy()
        Xv[feat] = v
        rows.append({"feature": feat, "value": str(v), "value_num": v if feat in NUM_GRIDS else np.nan,
                     "avg_pred_prob": model.predict_proba(Xv)[:, 1].mean()})
pd.DataFrame(rows).to_csv(DATA / "partial_dependence.csv", index=False)
print("partial_dependence.csv written")

# 3b) SHAP values (TreeExplainer on the HGB step of the pipeline) ---------------
#     One row per respondent (2,000-row test sample): a SHAP value per feature (log-odds units)
#     plus the respondent's raw answer, used for the SHAP summary (beeswarm) plot.
import shap  # noqa: E402

prep, clf = model.named_steps["prep"], model.named_steps["clf"]
enc_names = [n.split("__", 1)[1] for n in prep.get_feature_names_out()]
shap_sample = test.sample(2000, random_state=RANDOM_STATE)
explainer = shap.TreeExplainer(clf)
sv = explainer.shap_values(prep.transform(shap_sample[features]))
shap_df = pd.DataFrame(sv, columns=[f"shap__{c}" for c in enc_names])
for c in enc_names:
    shap_df[f"value__{c}"] = shap_sample[c].to_numpy()
shap_df["prob_final"] = shap_sample["prob_final"].to_numpy()
shap_df.attrs["base_value"] = float(np.ravel(explainer.expected_value)[0])
shap_df.to_parquet(DATA / "shap_values.parquet", index=False)
pd.DataFrame([{"base_value": float(np.ravel(explainer.expected_value)[0])}]).to_csv(DATA / "shap_base.csv", index=False)
print("shap_values.parquet written")

# 4) Results tables from the notebook ------------------------------------------
comp = pd.read_csv(SRC / "model_comparison_validation.csv")
auc = pd.read_csv(SRC / "auc_validation.csv")
comp.merge(auc, on="Model", how="left").to_csv(DATA / "model_comparison.csv", index=False)
for f in ["threshold_metrics_validation.csv", "final_test_metrics.csv", "cv_results.csv"]:
    shutil.copy(SRC / f, DATA / f)

meta = pd.DataFrame([{"threshold_best_accuracy": bundle["threshold_best_accuracy"],
                      "threshold_best_f1": bundle["threshold_best_f1"]}])
meta.to_csv(DATA / "thresholds.csv", index=False)
print("done")
