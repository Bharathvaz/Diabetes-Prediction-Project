# Streamlit dashboard: lifestyle behaviours & diabetes risk (DATA 230, Group 5)

Interactive dashboard of the tuned HistGradientBoosting model's results, seen through nine
smoking, tobacco and alcohol features (BRFSS 2024).

## Run it

```bash
pip install -r requirements.txt
python prepare_data.py      # once: builds data/ and models/ from ../Model
streamlit run app.py
```

`prepare_data.py` needs `../Model/` (the output of `Model.ipynb`): `hgb_diabetes_final.joblib`,
`test.csv` and the results CSVs. Use the same scikit-learn version the model was saved with (1.9.0).

## What's inside

| Tab | Visuals |
|---|---|
| Model performance | 1 model comparison (AUC), 2 ROC with live threshold, 3 confusion matrix, 4 metrics vs threshold, 5 probability distribution, 6 calibration |
| Lifestyle & risk | 7 actual vs predicted vs flagged rate per behaviour, 8 behaviour within age groups, 9 two-behaviour risk heatmap |
| Explainability | 10 permutation importance (22 features), 11 raw rate vs partial dependence |
| Risk simulator | live prediction from the saved model, 12 what-if habit changes, 13 risk across ages |

The sidebar threshold and population filters (gender, age group, general health) update every chart.
All results are on the held-out test set (91,318 respondents).
