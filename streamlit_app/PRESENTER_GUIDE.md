# Streamlit dashboard: presenter guide

All numbers are from the held-out **test set (91,318 respondents)**, with no filters, at threshold **0.24**, unless stated.

---

## 1. Opening line (15 seconds)

> "Our Power BI dashboard covered the overall results. This Streamlit app zooms in on one question:
> **how much do smoking, tobacco and alcohol habits really tell us about diabetes risk, according to our model?**
> We use nine lifestyle features and connect each one to the model's predictions."

The nine features:

| Category | Feature |
|---|---|
| Smoking | smoking_status |
| Tobacco | smokeless_tobacco_use |
| E-cigarettes | e_cigarette_use |
| Smoking intensity | pack_years |
| Alcohol use | alcohol_use_past_30_days |
| Alcohol frequency | alcohol_days_per_month |
| Alcohol quantity | alcohol_drinks_per_week |
| Binge drinking | binge_drinking_occasions |
| Heavy drinking | heavy_alcohol_use |

The model itself still uses all 22 features. The nine define what the dashboard looks at.

---

## 2. The layout (always visible)

### Sidebar
- **Decision threshold slider.** The model outputs a probability. If the probability is at least the threshold, we predict *diabetes*.
  - **0.24** = best F1 on validation. This is our recommended screening setting and the default.
  - **0.51** = best accuracy, but it catches only about 9% of diabetics.
  - *Every chart and number updates when you move it.*
- **Filters: gender, age group, general health.** These narrow the test population. Every chart recalculates for that subgroup.
  The line under the filters shows how many people are included.

### KPI row (top of the page)
| KPI | Value | What to say |
|---|---|---|
| Test AUC | **0.817** | "Given a random diabetic and a random non-diabetic, the model gives the diabetic a higher score 82% of the time." |
| Actual diabetes rate | **14.4%** | The classes are imbalanced: only about 1 in 7 respondents has diabetes. |
| Recall | **59.4%** | "We catch 7,820 of the 13,159 diabetics." |
| Precision | **37.0%** | "Of the people we flag, 37% really have diabetes." |
| Accuracy | **79.6%** | The grey note says "−6.0% vs always 'No'". A model that always says "no diabetes" scores 85.6% accuracy but catches nobody. That is why accuracy is the wrong metric here. |

---

## 3. Tab: 📊 Model performance (the 6 core ML visuals)

| # | Chart | What it shows | Key message |
|---|---|---|---|
| 1 | **Six models compared (validation AUC)**, a dot plot | AUC of all six models we trained. Dots, not bars, because the axis is zoomed in (0.73–0.83); bars on a cut-off axis would exaggerate the gaps. | HistGradientBoosting is best (0.813), then Random Forest (0.806) and Logistic Regression (0.805). We tuned HGB and kept it. |
| 2 | **ROC curve / Precision-recall curve** (toggle above the chart) | ROC: diabetics caught (y) vs false alarms (x). PR: precision (y) vs recall (x). The orange diamond is the current threshold. | Moving the slider slides the diamond along the curve. The PR curve suits rare outcomes better: a random guess gets only 14% precision, and our model starts near 60% and falls as recall rises. At 0.24 we get recall 0.59 and precision 0.37. Average precision is 0.403, compared with 0.144 for random guessing. |
| 3 | **Confusion matrix** | Counts in the 4 outcome boxes, with row percentages | At 0.24: **7,820 caught, 5,339 missed, 13,318 false alarms**. |
| 4 | **Metrics vs threshold** | Recall, precision, F1 and accuracy as the threshold changes. The dotted line is the current threshold. | Accuracy is highest only when the model flags almost nobody, so it would mislead us. F1 peaks near 0.24, which is why we chose it. |
| 5 | **Predicted probability by actual outcome** | Score distributions for diabetics (orange) and non-diabetics (blue) | Diabetics get higher scores, but the two groups overlap. Survey data alone can't separate them perfectly. |
| 6 | **Calibration** | People grouped into 10 risk levels: average predicted probability vs actual diabetes rate | The points sit on the diagonal. A predicted 30% really means about 30 in 100 such people have diabetes, so the probabilities can be trusted as risk estimates. |

**Demo:** drag the threshold from 0.24 to **0.51**. Recall drops from 59% to about 9%. Accuracy rises to 85.8%, only 0.2 points better than always saying "no". Then drag it back.

---

## 4. Tab: 🚬 Lifestyle & risk

Pick a behaviour from the **Behaviour** dropdown.

**Chart 7: actual vs predicted, by group.** Three bars per group:
- **Blue** = actual diabetes rate.
- **Orange** = the model's average predicted risk.
- **Aqua** = share flagged at the current threshold.
- The dotted line is the overall rate (14.4%).
- **Message:** blue and orange match in every group (the largest gap is about 1 point), so the model reproduces the real patterns.
- The text box to the right names the highest and lowest groups automatically. The table lists group sizes and average ages.

Example numbers:

| Feature | Group | Actual rate | Average age |
|---|---|---|---|
| Smoking status | Former smoker | **18.0%** (highest) | 61 |
| Smoking status | Never smoker | **12.6%** | 53 |
| E-cigarettes | Every day | **8.0%** | **38** |
| Alcohol past 30 days | No | **19.5%** | 57 |
| Alcohol past 30 days | Yes | **9.7%** | 53 |
| Heavy alcohol use | Yes | **6.6%** | 52 |

**Chart 8: behaviour within each age group.** One line per behaviour group across the four age groups. The radio button switches between actual rate and predicted risk.
- **Message:** with smoking status selected, the lines are bunched together. Within the same age group, smokers and non-smokers have similar diabetes rates.
- *"So most of the raw difference between groups comes from **age**, not the behaviour."*

**Chart 9: heatmap of two behaviours combined.** Choose any two behaviours (default: smoking status × alcohol use). Each cell is the average predicted risk. Cells with fewer than 30 people are left blank.
- Highest cell: **former smoker + no alcohol, 24.3%**.
- Lowest: **never smoker + drinks alcohol, 8.4%**.

---

## 5. Tab: 🔍 Explainability (rubric: "feature importance & AI explainability")

**Chart 10: permutation importance (all 22 features).** We shuffle one feature at a time and measure how much the test AUC drops. A bigger drop means the model relies on that feature more. Orange = our nine lifestyle features; grey = the others.
- Top four: **age (0.097), general health (0.051), BMI (0.028), routine check-up (0.022)**.
- The nine lifestyle features together account for only about **4%** of the total importance. Drinking days per month is the strongest of them (6th overall).

**Chart 12: SHAP summary (beeswarm).** Below charts 10 and 11. Each dot is one respondent (2,000 sampled), one row per feature, with the most important at the top.
- **Left/right** shows how much that person's answer pushed *their* prediction down or up (SHAP value, in log-odds).
- **Colour** shows the answer: blue = low/first option, red = high/last option (young → old, Excellent → Poor health). Grey means the answer has no natural order.
- The toggle switches between the top 12 features and your 9 lifestyle features.
- What it shows: older age, higher BMI and Fair/Poor health (red) sit to the right.
- A check-up **within the past year** raises risk. That reflects detection, because diagnosed people see doctors more often; it is not a cause.
- Your 9 features stay near 0. Pack-years pushes risk up a little, while drinking days pushes it down (reverse causation).
- **Difference from permutation importance:** importance says *how much* the model uses a feature overall; SHAP also shows the *direction* for every single person.

**Chart 11: raw rate vs partial dependence.** Pick a behaviour.
- **Blue** = the plain diabetes rate in each group (not adjusted for anything).
- **Orange** = the **model's effect of that behaviour alone**. We set *everyone* to that value, keep their other 21 answers the same, and average the predictions.
- If orange is flat, the behaviour itself doesn't change the prediction, and the blue differences come from other factors (mostly age).

What to say for each behaviour:
- **Pack-years:** the clearest harmful effect. Predicted risk rises from about 14.4% at 0 to about 17.7% at 80 pack-years.
- **Drinking days per month:** goes *down*, from 15.4% at 0 days to 9.6% at 30 days. This is **not** a health benefit of alcohol. The likely causes are
  1. **reverse causation**: people diagnosed with diabetes are told to stop drinking, and
  2. a **"healthy drinker" effect**: people who are already ill tend to drink less.
- **E-cigarettes:** the orange bars are flat (about 14.6% for every group). The low raw rate among vapers is because they are young.
- **Former smokers:** the high raw rate (18%) mostly disappears once age is held fixed.

---

## 6. Tab: 🧮 Risk simulator (live demo, uses the saved model)

**Left side:** set the 9 habits. Inputs turn off when they don't apply: pack-years for never smokers, and all drinking inputs when "Drank alcohol" is No.
"Other profile details" holds the other 13 features the model needs. They start at the most common values: female, age 58, BMI 27.4, good health, and so on.

**Right side:**
- **Predicted risk**, **Decision** (at the sidebar threshold) and **Risk percentile** (the share of respondents with a lower predicted risk).
- **Chart 13, SHAP waterfall, "why the model gives this person this risk"**: starts at the model's baseline (7.7%) and adds each answer's push. Red bars raise the risk and blue bars lower it, ending at the person's prediction. For the default person: age 58 +3.9 points, Good health +4.2, check-up in the past year +3.3, female −2.8, drinking 4 days/month −1.2, giving **10.7%**.
- **Chart 14, "What if this person changed their habits?"**: the change in risk if they had never smoked, never used other tobacco or vaped, drank no alcohol, or did none of the nine. Red = risk goes up, blue = risk goes down.
- **Chart 15, "Same person at different ages"**: risk across ages 20–80 with current habits (orange) vs none of the nine behaviours (blue). The black diamond is the person now.

**Suggested demo script (values from the actual model):**
1. Default person (58, female, good health, BMI 27.4, never smoked, drinks 4 days/month): **10.7%**.
2. Set smoking to **Current smoker, every day**, 40 pack-years: **13.7%**. Smoking adds about 3 points.
3. Instead, change only **General health → Fair** (back under "other details"): **17.4%**. One health answer moves the prediction more than heavy smoking.
4. Age 70 + Fair health + BMI 35: **26.0%**, above the 0.24 threshold, so the decision becomes **Diabetes**.
5. Point at chart 15: the lines rise steeply with age, while the gap between them (the habits) is small.

> **Say clearly:** "This is an educational illustration of the model, not a diagnosis tool."

---

## 7. Tab: ℹ️ About
Recap of the question, data, model and the nine features, plus the **main takeaways**. Good for the closing.

---

## 8. Closing takeaways (data → insight → decision)
1. The model **ranks risk well (AUC 0.82)** and its probabilities are **well calibrated**.
2. The threshold matters. At **0.24** we catch about 59% of diabetics instead of 9% at 0.51, at the cost of more false alarms. That is the right trade-off for **screening**.
3. **Age, general health, BMI and check-ups** drive predictions. **Smoking, tobacco and alcohol add little** on top (about 4% of importance).
4. Differences between lifestyle groups are mostly **age** (young vapers, older former smokers). Alcohol's "protective" look is most likely **reverse causation**.
5. **Decision:** screening programmes should target age, BMI and self-rated health first. Lifestyle answers are context, not strong risk flags on their own.

---

## 9. Likely Q&A

- **Why is accuracy lower than the baseline?** The baseline always says "no", so it gets 85.6% accuracy and catches 0 diabetics. For screening we care about recall and F1. Our model at 0.24 catches 59% of diabetics.
- **Why HistGradientBoosting?** It had the best AUC and CV accuracy, it's fast on 365k rows, and it handles non-linear effects and interactions.
- **Why threshold 0.24?** It maximised F1 on the **validation** set. It was chosen before touching the test set, so there is no leakage.
- **Does alcohol prevent diabetes?** No. The survey is cross-sectional, so we can't tell what came first. Diagnosed people are advised to stop drinking, which makes non-drinkers look higher-risk.
- **What is permutation importance?** We shuffle one feature, which breaks its link to the outcome, and measure how much AUC falls. It's computed on test data, so it reflects what the model really uses.
- **What is partial dependence?** We set everyone to the same value of one feature, keep everything else unchanged, and average the predictions. It isolates that feature's effect *inside the model*.
- **Why does the simulator need 22 inputs if you only study 9?** The saved model was trained on 22 features. The other 13 are filled with the most common values and can be changed.
- **Why "Unknown" categories?** Missing or non-answers were kept as an "Unknown" category instead of dropping rows (the cleaned data has no blank cells).
- **Pre-diabetes?** It is grouped with "no diabetes" in the target (Yes vs everything else).
