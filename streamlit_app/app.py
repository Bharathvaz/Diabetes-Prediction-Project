"""
DATA 230 - Group 5 - Streamlit dashboard
Smoking, tobacco & alcohol behaviours vs. diabetes: what the ML model (tuned HistGradientBoosting) learned.

Run:  streamlit run app.py      (after running prepare_data.py once)
"""
# Libraries: pandas/numpy for data, plotly for charts, streamlit for the web app,
# joblib to load the saved model and sklearn.metrics for ROC/PR curves and AUC.
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

# Folder paths, built relative to this file so the app runs from anywhere.
HERE = Path(__file__).resolve().parent
DATA = HERE / "data"

# Browser-tab title, icon and wide layout (must be the first Streamlit call).
st.set_page_config(page_title="Diabetes Risk & Lifestyle | Group 5", page_icon="🩺", layout="wide")

# ---------------------------------------------------------------- palette & chart style
# Colour palette, line styles and markers shared by all charts.
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
SERIES = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED]
GREY, INK, INK2, GRID, AXIS = "#9c9c9c", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SEQ_BLUE = [[0, "#eef5fe"], [0.25, "#9dc8f7"], [0.5, "#519ced"], [0.75, "#2370cd"], [1, "#0e3d7e"]]
DASHES = ["solid", "dash", "dot", "dashdot", "longdash", "longdashdot"]
SYMBOLS = ["circle", "square", "diamond", "triangle-up", "x", "star"]
FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'


# Applies one consistent look (title, font, margins, legend, gridlines) to any Plotly chart.
# pct_y=True shows the y-axis as percentages.
def style(fig, title=None, height=380, legend=True, xtitle=None, ytitle=None, pct_y=False):
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=INK), x=0, xanchor="left",
                   yref="container", y=1, yanchor="top", pad=dict(t=8)) if title else None,
        height=height, margin=dict(l=10, r=10, t=(78 if legend else 45) if title else 15, b=10),
        font=dict(family=FONT, size=12, color=INK2), plot_bgcolor="white", paper_bgcolor="white",
        hoverlabel=dict(bgcolor="white", font=dict(family=FONT, color=INK)),
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0, title=None),
        bargap=0.25, bargroupgap=0.08)
    fig.update_xaxes(showgrid=False, linecolor=AXIS, title=xtitle, ticks="")
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=AXIS, title=ytitle,
                     tickformat=".0%" if pct_y else None)
    return fig


# Draws a Plotly chart at full width without the Plotly logo.
def show(fig):
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})


# ---------------------------------------------------------------- feature metadata
# The nine smoking/tobacco/alcohol features studied, with readable labels for the UI.
LIFESTYLE = {
    "smoking_status": "Smoking status",
    "smokeless_tobacco_use": "Smokeless tobacco use",
    "e_cigarette_use": "E-cigarette use",
    "pack_years": "Pack-years (smoking intensity)",
    "alcohol_use_past_30_days": "Alcohol use (past 30 days)",
    "alcohol_days_per_month": "Drinking days per month",
    "alcohol_drinks_per_week": "Drinks per week",
    "binge_drinking_occasions": "Binge-drinking occasions (past 30 days)",
    "heavy_alcohol_use": "Heavy alcohol use",
}
# Short group name for each lifestyle feature, shown in dropdowns and the About tab.
CATEGORY_GROUP = {
    "smoking_status": "Smoking", "pack_years": "Smoking intensity",
    "smokeless_tobacco_use": "Tobacco", "e_cigarette_use": "E-cigarettes",
    "alcohol_use_past_30_days": "Alcohol use", "alcohol_days_per_month": "Alcohol frequency",
    "alcohol_drinks_per_week": "Alcohol quantity", "binge_drinking_occasions": "Binge drinking",
    "heavy_alcohol_use": "Heavy drinking",
}
# Lifestyle features that are numbers; these get grouped into bins for charts.
NUMERIC = ["pack_years", "alcohol_days_per_month", "alcohol_drinks_per_week", "binge_drinking_occasions"]
# Logical order of answers for each categorical feature, so charts don't sort alphabetically.
ORDER = {
    "smoking_status": ["Never smoker", "Former smoker", "Current smoker - some days",
                       "Current smoker - every day", "Unknown"],
    "smokeless_tobacco_use": ["Not at all", "Some days", "Every day", "Unknown"],
    "e_cigarette_use": ["Never used", "Used in the past, not currently", "Some days", "Every day", "Unknown"],
    "alcohol_use_past_30_days": ["No", "Yes", "Unknown"],
    "heavy_alcohol_use": ["No", "Yes", "Unknown"],
}
# Bin edges and labels for the numeric features (the -0.01 edge gives 0 its own bin).
BINS = {  # (edges, labels) used to group the numeric features for comparison charts
    "pack_years": ([-0.01, 0, 10, 20, 40, np.inf], ["0", "0-10", "10-20", "20-40", "40+"]),
    "alcohol_days_per_month": ([-0.01, 0, 4, 9, 19, 30], ["0", "1-4", "5-9", "10-19", "20-30"]),
    "alcohol_drinks_per_week": ([-0.01, 0, 1, 7, 14, np.inf], ["0", "<1", "1-7", "7-14", "14+"]),
    "binge_drinking_occasions": ([-0.01, 0, 1, 4, np.inf], ["0", "1", "2-4", "5+"]),
}
# Age bands used by the age filter and age-group charts.
AGE_BINS, AGE_LABELS = [17, 34, 49, 64, 200], ["18-34", "35-49", "50-64", "65+"]


# ---------------------------------------------------------------- data
# Loads the test-set predictions and the summary tables made by prepare_data.py, and adds
# age-group and binned columns. Cached so it only runs once.
@st.cache_data
def load_data():
    df = pd.read_parquet(DATA / "test_predictions.parquet")
    df["age_group"] = pd.cut(df["age"], AGE_BINS, labels=AGE_LABELS).astype(str)
    for f, (edges, labels) in BINS.items():
        df[f + "_bin"] = pd.cut(df[f], edges, labels=labels).astype(str)
    return (df,
            pd.read_csv(DATA / "model_comparison.csv"),
            pd.read_csv(DATA / "permutation_importance.csv"),
            pd.read_csv(DATA / "partial_dependence.csv"),
            pd.read_csv(DATA / "thresholds.csv").iloc[0])


# Loads the saved model pipeline and its feature list (cached, loaded once).
@st.cache_resource
def load_model():
    return joblib.load(HERE / "models" / "hgb_diabetes_final.joblib")


# Loads precomputed SHAP values and the SHAP base value for the summary plot.
@st.cache_data
def load_shap():
    return (pd.read_parquet(DATA / "shap_values.parquet"),
            float(pd.read_csv(DATA / "shap_base.csv")["base_value"].iloc[0]))


# Builds a SHAP explainer so the simulator can explain a single new profile.
@st.cache_resource
def load_explainer(_model):
    import shap  # imported lazily: only the simulator's live explanation needs it
    return shap.TreeExplainer(_model.named_steps["clf"])


# Load all data and the model once when the app starts.
df_all, comparison, importance, pdp, thr = load_data()
bundle = load_model()
model, FEATURES = bundle["model"], bundle["features"]
shap_df, SHAP_BASE = load_shap()
# Feature names after encoding, with prefixes removed so they match the SHAP columns.
ENC_NAMES = [n.split("__", 1)[1] for n in model.named_steps["prep"].get_feature_names_out()]
# Answer order used to colour the SHAP summary (first answer = "low", last = "high").
# Features without a natural order are drawn in grey.
VALUE_ORDER = {**{k: [v for v in vals if v != "Unknown"] for k, vals in ORDER.items()},
               "general_health": ["Excellent", "Very good", "Good", "Fair", "Poor"],
               "routine_checkup": ["Within the past year", "Within the past two years", "Within the past five years",
                                   "Five or more years ago", "Never"],
               "physical_activity": ["Yes", "No"], "stroke_history": ["No", "Yes"]}
# The two tuned thresholds: best F1 (slider default) and best accuracy.
THR_F1, THR_ACC = float(thr["threshold_best_f1"]), float(thr["threshold_best_accuracy"])


# Counts TP, FP, FN, TN when everyone with probability >= t is flagged as diabetic.
def confusion(y, p, t):
    pred = p >= t
    tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum()); tn = int((~pred & (y == 0)).sum())
    return tp, fp, fn, tn


# Turns the confusion counts into accuracy, precision, recall, specificity and F1.
def metrics(y, p, t):
    tp, fp, fn, tn = confusion(y, p, t)
    n = tp + fp + fn + tn
    return dict(accuracy=(tp + tn) / n if n else np.nan,
                precision=tp / (tp + fp) if tp + fp else 0.0,
                recall=tp / (tp + fn) if tp + fn else 0.0,
                specificity=tn / (tn + fp) if tn + fp else 0.0,
                f1=2 * tp / (2 * tp + fp + fn) if tp else 0.0,
                tp=tp, fp=fp, fn=fn, tn=tn)


# Puts a feature's values in logical order, keeping only values present in the data.
def ordered(feature, values):
    if feature in ORDER:
        return [v for v in ORDER[feature] if v in set(values)]
    if feature in BINS:
        return [v for v in BINS[feature][1] if v in set(values)]
    return sorted(values)


# Formats a fraction as a percentage string, e.g. 0.123 -> '12.3%'.
def pct(x, d=1):
    return f"{x:.{d}%}"


# ---------------------------------------------------------------- sidebar
# Sidebar: decision-threshold slider plus gender, age and health filters.
with st.sidebar:
    st.markdown("### Controls")
    threshold = st.slider("Decision threshold", 0.05, 0.80, THR_F1, 0.01,
                          help=f"Flag as diabetes when the predicted probability is at least this value. "
                               f"{THR_F1} = best F1 (default), {THR_ACC} = best accuracy.")
    st.divider()
    st.markdown("**Filters**")
    f_gender = st.multiselect("Gender", sorted(df_all["gender"].unique()), placeholder="All")
    f_age = st.multiselect("Age group", AGE_LABELS, placeholder="All")
    f_health = st.multiselect("General health", ["Excellent", "Very good", "Good", "Fair", "Poor"],
                              placeholder="All")

# Apply the filters; df is the filtered data, df_all stays unfiltered.
df = df_all
if f_gender:
    df = df[df["gender"].isin(f_gender)]
if f_age:
    df = df[df["age_group"].isin(f_age)]
if f_health:
    df = df[df["general_health"].isin(f_health)]
with st.sidebar:
    st.caption(f"{len(df):,} of {len(df_all):,} test-set respondents")

# Stop if the filters leave too few people or only one class to compute metrics.
if len(df) < 200 or df["target"].nunique() < 2:
    st.warning("The filters leave too few respondents (or only one class). Widen the filters in the sidebar.")
    st.stop()

# True labels, predicted probabilities, metrics and AUC for the filtered data.
y, p = df["target"].to_numpy(), df["prob_final"].to_numpy()
m = metrics(y, p, threshold)
auc = roc_auc_score(y, p)

# ---------------------------------------------------------------- header
# Page title and data source line.
st.title("Diabetes Risk & Lifestyle")
st.caption("CDC BRFSS 2024 · held-out test set · HistGradientBoosting model")

# Five headline KPIs; accuracy is compared with always predicting 'no diabetes'.
k = st.columns(5)
k[0].metric("Test AUC", f"{auc:.3f}", help="Area under the ROC curve: how well the model ranks diabetics above non-diabetics (0.5 = random, 1 = perfect).")
k[1].metric("Actual diabetes rate", pct(y.mean()), help="Share of the filtered test respondents who report diabetes.")
k[2].metric("Recall (diabetics caught)", pct(m["recall"]), help=f"{m['tp']:,} of {m['tp'] + m['fn']:,} diabetics are flagged at threshold {threshold:.2f}.")
k[3].metric("Precision", pct(m["precision"]), help="Of the people the model flags, the share who really have diabetes.")
k[4].metric("Accuracy", pct(m["accuracy"]), delta=f"{m['accuracy'] - (1 - y.mean()):+.1%} vs always 'No'",
            delta_color="off", help="Compared with a baseline that always predicts 'no diabetes'.")

# The five dashboard tabs.
tabs = st.tabs(["📊 Model performance", "🚬 Lifestyle & risk", "🔍 Explainability", "🧮 Risk simulator", "ℹ️ About"])

# ================================================================= TAB 1: performance
# TAB 1: how well the model performs, using the filtered test data and current threshold.
with tabs[0]:
    c1, c2 = st.columns(2)

    # 1. Model comparison
        # Dot plot of validation AUC for each model, with the chosen model highlighted.
    with c1:
        comp = comparison[comparison["Model"] != "Baseline (always 'No')"].sort_values("Val AUC")
        is_best = comp["Model"] == "HistGradientBoosting"
        # Dot plot (position only, no bar length), so a zoomed-in axis does not exaggerate differences.
        fig = go.Figure(go.Scatter(
            x=comp["Val AUC"], y=comp["Model"], mode="markers+text",
            marker=dict(color=np.where(is_best, ORANGE, GREY), size=np.where(is_best, 16, 12),
                        symbol=np.where(is_best, "diamond", "circle"), line=dict(color="white", width=2)),
            text=comp["Val AUC"].map("{:.3f}".format), textposition="middle right", cliponaxis=False,
            textfont=dict(color=INK), customdata=comp[["Val accuracy", "Recall", "F1"]],
            hovertemplate="<b>%{y}</b><br>AUC %{x:.3f}<br>Accuracy %{customdata[0]:.3f}"
                          "<br>Recall %{customdata[1]:.3f}<br>F1 %{customdata[2]:.3f}<extra></extra>"))
        style(fig, "Model comparison (validation AUC)", legend=False, xtitle="Validation AUC")
        fig.update_xaxes(range=[0.73, 0.83], showgrid=True, gridcolor=GRID, dtick=0.02)
        fig.update_yaxes(showgrid=True, gridcolor=GRID, griddash="dot")
        show(fig)

    # 2. ROC curve / precision-recall curve
    with c2:
        # ROC or precision-recall curve, with a marker showing where the current threshold sits.
        curve = st.radio("Curve", ["ROC curve", "Precision-recall curve"], horizontal=True, key="curve_type",
                         label_visibility="collapsed")
        fig = go.Figure()
        if curve == "ROC curve":
            fpr, tpr, _ = roc_curve(y, p)
            idx = np.linspace(0, len(fpr) - 1, min(len(fpr), 600)).astype(int)
            fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=AXIS, dash="dash", width=1.5),
                                     name="Random guess (AUC 0.5)", hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=fpr[idx], y=tpr[idx], mode="lines", line=dict(color=BLUE, width=2),
                                     name=f"Final model (AUC {auc:.3f})",
                                     hovertemplate="False-positive rate %{x:.2f}<br>Recall %{y:.2f}<extra></extra>"))
            fig.add_trace(go.Scatter(x=[1 - m["specificity"]], y=[m["recall"]], mode="markers",
                                     marker=dict(color=ORANGE, size=13, symbol="diamond", line=dict(color="white", width=2)),
                                     name=f"Threshold {threshold:.2f}",
                                     hovertemplate="Threshold " + f"{threshold:.2f}" +
                                                   "<br>FPR %{x:.2f}<br>Recall %{y:.2f}<extra></extra>"))
            style(fig, "ROC curve", xtitle="False-positive rate (1 − specificity)",
                  ytitle="True-positive rate (recall)")
            fig.update_layout(margin=dict(t=45), legend=dict(x=0.98, y=0.04, xanchor="right", yanchor="bottom",
                                                             orientation="v", bgcolor="rgba(255,255,255,0.85)"))
            fig.update_xaxes(range=[0, 1], showgrid=True, gridcolor=GRID)
            fig.update_yaxes(range=[0, 1.02])
            show(fig)
        else:
            prec, rec, _ = precision_recall_curve(y, p)
            ap = average_precision_score(y, p)
            idx = np.linspace(0, len(prec) - 1, min(len(prec), 600)).astype(int)
            fig.add_trace(go.Scatter(x=[0, 1], y=[y.mean(), y.mean()], mode="lines",
                                     line=dict(color=AXIS, dash="dash", width=1.5),
                                     name=f"Random guess (precision {y.mean():.0%})", hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=rec[idx], y=prec[idx], mode="lines", line=dict(color=BLUE, width=2),
                                     name=f"Final model (avg. precision {ap:.3f})",
                                     hovertemplate="Recall %{x:.2f}<br>Precision %{y:.2f}<extra></extra>"))
            fig.add_trace(go.Scatter(x=[m["recall"]], y=[m["precision"]], mode="markers",
                                     marker=dict(color=ORANGE, size=13, symbol="diamond", line=dict(color="white", width=2)),
                                     name=f"Threshold {threshold:.2f}",
                                     hovertemplate="Threshold " + f"{threshold:.2f}" +
                                                   "<br>Recall %{x:.2f}<br>Precision %{y:.2f}<extra></extra>"))
            style(fig, "Precision–recall curve", xtitle="Recall (share of diabetics caught)",
                  ytitle="Precision (share of flags that are correct)")
            fig.update_layout(margin=dict(t=45), legend=dict(x=0.98, y=0.98, xanchor="right", yanchor="top",
                                                             orientation="v", bgcolor="rgba(255,255,255,0.85)"))
            fig.update_xaxes(range=[0, 1], showgrid=True, gridcolor=GRID)
            fig.update_yaxes(range=[0, 1.02])
            show(fig)

    c3, c4 = st.columns(2)
    # 3. Confusion matrix
    with c3:
        # Actual vs. predicted counts at the current threshold, coloured by row percentage.
        z = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        row_tot = z.sum(axis=1, keepdims=True)
        text = [[f"<b>{z[i, j]:,}</b><br>{z[i, j] / row_tot[i, 0]:.0%} of row" for j in range(2)] for i in range(2)]
        fig = go.Figure(go.Heatmap(
            z=z / row_tot, x=["Predicted: no diabetes", "Predicted: diabetes"],
            y=["Actual: no diabetes / pre", "Actual: diabetes"], text=text, texttemplate="%{text}",
            textfont=dict(size=14), colorscale=SEQ_BLUE, zmin=0, zmax=1, showscale=False, xgap=2, ygap=2,
            hovertemplate="%{y}<br>%{x}<br>%{text}<extra></extra>"))
        style(fig, f"Confusion matrix (threshold {threshold:.2f})", legend=False)
        fig.update_yaxes(autorange="reversed", showgrid=False)
        show(fig)

    # 4. Metrics vs threshold
    with c4:
        # How recall, precision, F1 and accuracy change as the threshold moves.
        ts = np.round(np.arange(0.05, 0.71, 0.01), 2)
        rows = [metrics(y, p, t) for t in ts]
        fig = go.Figure()
        for key, color, dash, sym in [("recall", BLUE, "solid", "circle"), ("precision", ORANGE, "dash", "square"),
                                      ("f1", AQUA, "dot", "diamond"), ("accuracy", VIOLET, "dashdot", "triangle-up")]:
            fig.add_trace(go.Scatter(x=ts, y=[r[key] for r in rows], mode="lines+markers",
                                     line=dict(color=color, width=2, dash=dash),
                                     marker=dict(symbol=sym, size=7, maxdisplayed=12),
                                     name=key.capitalize() if key != "f1" else "F1",
                                     hovertemplate="Threshold %{x:.2f}<br>" + key + " %{y:.3f}<extra></extra>"))
        fig.add_vline(x=threshold, line=dict(color=INK, width=1, dash="dot"))
        fig.add_annotation(x=threshold, y=1.0, text=f"current {threshold:.2f}", showarrow=False,
                           xanchor="left", xshift=4, font=dict(color=INK, size=11))
        style(fig, "Metrics by threshold", xtitle="Threshold",
              ytitle="Score", pct_y=True)
        fig.update_layout(hovermode="x unified")
        fig.update_yaxes(range=[0, 1.05])
        show(fig)

    c5, c6 = st.columns(2)
    # 5. Probability distribution
    with c5:
        # Distribution of predicted probabilities for diabetics vs. non-diabetics.
        fig = go.Figure()
        edges = np.arange(0, 1.0001, 0.02)
        mids = (edges[:-1] + edges[1:]) / 2
        for lab, val, color, dash, fill in [("No diabetes / pre", 0, BLUE, "solid", "tozeroy"),
                                            ("Diabetes", 1, ORANGE, "dash", None)]:
            counts, _ = np.histogram(p[y == val], bins=edges)
            share = counts / max(counts.sum(), 1)
            # Step outlines (one solid, one dashed) instead of two overlapping coloured bar sets.
            fig.add_trace(go.Scatter(x=mids, y=share, mode="lines", name=lab, line=dict(color=color, width=2.5,
                                     dash=dash, shape="hvh"), fill=fill,
                                     fillcolor="rgba(37,125,224,0.12)" if fill else None,
                                     hovertemplate="Probability ≈ %{x:.2f}<br>%{y:.1%} of group<extra>" + lab + "</extra>"))
        fig.add_vline(x=threshold, line=dict(color=INK, width=1, dash="dot"))
        style(fig, "Predicted probability distribution", xtitle="Predicted probability of diabetes",
              ytitle="Share of group", pct_y=True)
        fig.update_xaxes(range=[0, 0.9])
        show(fig)

    # 6. Calibration
    with c6:
        # Compares predicted risk with the actual diabetes rate across 10 risk groups.
        cal = pd.DataFrame({"p": p, "y": y})
        cal["bin"] = pd.qcut(cal["p"], 10, duplicates="drop")
        cal = cal.groupby("bin", observed=True).agg(pred=("p", "mean"), actual=("y", "mean"), n=("y", "size")).reset_index()
        hi = max(cal["pred"].max(), cal["actual"].max()) * 1.08
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=[0, hi], y=[0, hi], mode="lines", line=dict(color=AXIS, dash="dash", width=1.5),
                                 name="Perfect calibration", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=cal["pred"], y=cal["actual"], mode="lines+markers", name="Model (10 risk deciles)",
                                 line=dict(color=BLUE, width=2), marker=dict(size=9, line=dict(color="white", width=2)),
                                 customdata=cal["n"],
                                 hovertemplate="Avg predicted %{x:.1%}<br>Actual rate %{y:.1%}<br>n = %{customdata:,}<extra></extra>"))
        style(fig, "Calibration", xtitle="Average predicted probability",
              ytitle="Actual diabetes rate", pct_y=True)
        fig.update_xaxes(tickformat=".0%", showgrid=True, gridcolor=GRID)
        show(fig)

# ================================================================= TAB 2: lifestyle & risk
with tabs[1]:
    # TAB 2: how each smoking/tobacco/alcohol behaviour relates to diabetes. Pick a behaviour first.
    feat = st.selectbox("Behaviour", list(LIFESTYLE), format_func=lambda f: f"{CATEGORY_GROUP[f]} — {LIFESTYLE[f]}")
    col = feat + "_bin" if feat in NUMERIC else feat

    # Per answer group: count, actual rate, average predicted risk, share flagged and average age.
    g = df.groupby(col).agg(n=("target", "size"), actual=("target", "mean"), pred=("prob_final", "mean"),
                            flagged=("prob_final", lambda s: (s >= threshold).mean()), age=("age", "mean")).reset_index()
    g = g.set_index(col).loc[ordered(feat, g[col])].reset_index()

    # Bar chart of actual vs. predicted vs. flagged per group, plus the same numbers as a table.
    c1, c2 = st.columns([3, 2])
    with c1:
        fig = go.Figure()
        for key, name, color in [("actual", "Actual diabetes rate", BLUE),
                                 ("pred", "Avg predicted risk", ORANGE),
                                 ("flagged", f"Flagged at threshold {threshold:.2f}", AQUA)]:
            fig.add_trace(go.Bar(x=g[col], y=g[key], name=name,
                                 marker=dict(color=color, cornerradius=4),
                                 customdata=np.c_[g["n"], g["age"]],
                                 hovertemplate="<b>%{x}</b><br>" + name + ": %{y:.1%}<br>n = %{customdata[0]:,}"
                                               "<br>Average age %{customdata[1]:.0f}<extra></extra>"))
        fig.add_hline(y=y.mean(), line=dict(color=INK, width=1, dash="dot"),
                      annotation_text=f"overall {y.mean():.1%}", annotation_position="top left",
                      annotation_font=dict(size=11, color=INK))
        style(fig, f"{LIFESTYLE[feat]}: observed vs. predicted", height=420, xtitle=LIFESTYLE[feat], pct_y=True)
        show(fig)
    with c2:
        st.dataframe(g.rename(columns={col: LIFESTYLE[feat], "n": "Respondents", "actual": "Actual rate",
                                       "pred": "Avg predicted", "flagged": "Flagged", "age": "Avg age"}),
                     hide_index=True, width="stretch",
                     column_config={"Actual rate": st.column_config.NumberColumn(format="percent"),
                                    "Avg predicted": st.column_config.NumberColumn(format="percent"),
                                    "Flagged": st.column_config.NumberColumn(format="percent"),
                                    "Avg age": st.column_config.NumberColumn(format="%.0f")})

    # Rates for each behaviour group within each age band, to see whether gaps hold up across ages.
    c3, c4 = st.columns(2)
    with c3:
        measure = st.radio("Measure", ["Actual diabetes rate", "Average predicted risk"], horizontal=True, key="age_measure")
        mcol = "target" if measure.startswith("Actual") else "prob_final"
        ga = df.groupby([col, "age_group"])[mcol].agg(["mean", "size"]).reset_index()
        fig = go.Figure()
        for i, cat in enumerate(ordered(feat, df[col].unique())):
            s = ga[(ga[col] == cat) & (ga["size"] >= 30)].set_index("age_group").reindex(AGE_LABELS)
            fig.add_trace(go.Scatter(x=AGE_LABELS, y=s["mean"], mode="lines+markers", name=str(cat),
                                     line=dict(color=SERIES[i % 8], width=2, dash=DASHES[i % len(DASHES)]),
                                     marker=dict(size=9, symbol=SYMBOLS[i % len(SYMBOLS)]),
                                     customdata=s["size"],
                                     hovertemplate=f"<b>{cat}</b>" + "<br>Age %{x}: %{y:.1%}<br>n = %{customdata:,}<extra></extra>"))
        style(fig, f"{LIFESTYLE[feat]} by age group", height=420, xtitle="Age group",
              ytitle=measure, pct_y=True)
        fig.update_layout(legend=dict(orientation="h", y=-0.25, x=0, xanchor="left", yanchor="top"))
        show(fig)
        st.caption("Groups with fewer than 30 respondents are hidden.")

    with c4:
        # Heatmap of average predicted risk for every combination of two chosen behaviours.
        cats = [f for f in LIFESTYLE if f not in NUMERIC] + [f + "_bin" for f in NUMERIC]
        label = {**{f: LIFESTYLE[f] for f in LIFESTYLE}, **{f + "_bin": LIFESTYLE[f] for f in NUMERIC}}
        r1, r2 = st.columns(2)
        hx = r1.selectbox("Columns", cats, index=cats.index("alcohol_use_past_30_days"), format_func=label.get)
        hy = r2.selectbox("Rows", cats, index=cats.index("smoking_status"), format_func=label.get)
        if hx == hy:
            st.info("Pick two different behaviours.")
        else:
            base = lambda c: c.replace("_bin", "")
            hm = df.groupby([hy, hx]).agg(pred=("prob_final", "mean"), n=("target", "size")).reset_index()
            hm.loc[hm["n"] < 30, "pred"] = np.nan
            piv = hm.pivot(index=hy, columns=hx, values="pred")
            npiv = hm.pivot(index=hy, columns=hx, values="n")
            rows_o, cols_o = ordered(base(hy), piv.index), ordered(base(hx), piv.columns)
            piv, npiv = piv.loc[rows_o, cols_o], npiv.loc[rows_o, cols_o].fillna(0)
            txt = [[("" if np.isnan(v) else f"{v:.1%}") for v in row] for row in piv.to_numpy()]
            fig = go.Figure(go.Heatmap(
                z=piv.to_numpy(), x=cols_o, y=rows_o, text=txt, texttemplate="%{text}", colorscale=SEQ_BLUE,
                customdata=npiv.to_numpy(), xgap=2, ygap=2, colorbar=dict(title="", tickformat=".0%", thickness=12),
                hovertemplate="%{y} × %{x}<br>Avg predicted risk %{z:.1%}<br>n = %{customdata:,}<extra></extra>"))
            style(fig, "Avg predicted risk by behaviour pair", height=420, legend=False,
                  xtitle=label[hx], ytitle=label[hy])
            fig.update_yaxes(autorange="reversed", showgrid=False)
            show(fig)
            st.caption("Cells with fewer than 30 respondents are left blank.")

# ================================================================= TAB 3: explainability
with tabs[2]:
    # TAB 3: what drives the model's predictions.
    c1, c2 = st.columns([2, 3])
    with c1:
        # Permutation importance: how much AUC drops when each feature is shuffled.
        imp = importance.sort_values("importance_mean")
        is_life = imp["feature"].isin(LIFESTYLE)
        fig = go.Figure()
        for grp, mask, color in [("Smoking / tobacco / alcohol", is_life, ORANGE), ("Other features", ~is_life, GREY)]:
            sub = imp[mask]
            fig.add_trace(go.Bar(x=sub["importance_mean"], y=sub["feature"], orientation="h", name=grp,
                                 marker=dict(color=color, cornerradius=4),
                                 error_x=dict(type="data", array=sub["importance_std"], color=AXIS, thickness=1),
                                 hovertemplate="<b>%{y}</b><br>AUC drop when shuffled: %{x:.4f}<extra></extra>"))
        style(fig, "Feature importance (permutation)", height=620,
              xtitle="AUC drop when shuffled")
        fig.update_layout(legend=dict(orientation="h", y=-0.08, x=0, xanchor="left", yanchor="top"),
                          margin=dict(t=45))
        fig.update_yaxes(categoryorder="array", categoryarray=imp["feature"].tolist(), showgrid=False)
        fig.update_xaxes(showgrid=True, gridcolor=GRID)
        show(fig)

    with c2:
        # Partial dependence: the model's average prediction at each value of the chosen feature,
        # shown next to the raw observed diabetes rate.
        pfeat = st.selectbox("Behaviour to explain", list(LIFESTYLE), index=5,
                             format_func=lambda f: f"{CATEGORY_GROUP[f]} — {LIFESTYLE[f]}", key="pdp_feat")
        d = pdp[pdp["feature"] == pfeat].copy()
        avg_pred = df_all["prob_final"].mean()
        fig = go.Figure()
        if pfeat in NUMERIC:
            grid = d["value_num"].to_numpy()
            raw = df_all[df_all[pfeat] <= grid.max()].copy()
            raw["g"] = grid[np.abs(raw[pfeat].to_numpy()[:, None] - grid[None, :]).argmin(axis=1)]
            raw = raw.groupby("g").agg(actual=("target", "mean"), n=("target", "size")).reset_index()
            raw = raw[raw["n"] >= 50]
            fig.add_trace(go.Scatter(x=raw["g"], y=raw["actual"], mode="lines+markers", name="Observed rate",
                                     line=dict(color=BLUE, width=2, dash="dash"), marker=dict(size=8, symbol="square"),
                                     customdata=raw["n"],
                                     hovertemplate="%{x}: %{y:.1%}<br>n = %{customdata:,}<extra>raw rate</extra>"))
            fig.add_trace(go.Scatter(x=d["value_num"], y=d["avg_pred_prob"], mode="lines+markers",
                                     name="Partial dependence", line=dict(color=ORANGE, width=2.5),
                                     marker=dict(size=9, symbol="circle"), hovertemplate="%{x}: %{y:.1%}<extra>model effect</extra>"))
        else:
            d = d.set_index("value").loc[ordered(pfeat, d["value"])].reset_index()
            raw = df_all.groupby(pfeat)["target"].mean().reindex(d["value"])
            fig.add_trace(go.Bar(x=d["value"], y=raw.values, name="Observed rate",
                                 marker=dict(color=BLUE, cornerradius=4),
                                 hovertemplate="%{x}: %{y:.1%}<extra>raw rate</extra>"))
            fig.add_trace(go.Bar(x=d["value"], y=d["avg_pred_prob"], name="Partial dependence",
                                 marker=dict(color=ORANGE, cornerradius=4),
                                 hovertemplate="%{x}: %{y:.1%}<extra>model effect</extra>"))
        fig.add_hline(y=avg_pred, line=dict(color=INK, width=1, dash="dot"),
                      annotation_text=f"average {avg_pred:.1%}", annotation_position="top left",
                      annotation_font=dict(size=11, color=INK))
        style(fig, f"Partial dependence: {LIFESTYLE[pfeat]}", height=460,
              xtitle=LIFESTYLE[pfeat], ytitle="Diabetes rate / predicted probability", pct_y=True)
        show(fig)

    # SHAP summary plot: each dot is one person, showing how much a feature pushed their prediction
    # up or down; colour shows their answer.
    st.divider()
    s1 = st.container()
    with s1:
        which = st.radio("Features shown", ["Top 12 features", "Lifestyle features"],
                         horizontal=True, key="shap_which", label_visibility="collapsed")
        mean_abs = pd.Series({f: shap_df[f"shap__{f}"].abs().mean() for f in ENC_NAMES}).sort_values(ascending=False)
        feats = list(mean_abs.index[:12]) if which.startswith("Top") else [f for f in mean_abs.index if f in LIFESTYLE]
        feats = feats[::-1]  # most important at the top
        rng = np.random.default_rng(0)
        xs, ys, cs, hov, gx, gy, ghov = [], [], [], [], [], [], []
        for i, f in enumerate(feats):
            sv = shap_df[f"shap__{f}"].to_numpy()
            raw = shap_df[f"value__{f}"]
            jitter = rng.uniform(-0.32, 0.32, len(sv))
            if f in NUMERIC or f in ["age", "bmi", "poor_health_days"]:
                col = raw.astype(float).rank(pct=True).to_numpy()
                txt = [f"{f}: {v:g}" for v in raw]
            elif f in VALUE_ORDER:
                order = VALUE_ORDER[f]
                col = raw.map({v: k / max(len(order) - 1, 1) for k, v in enumerate(order)}).to_numpy(dtype=float)
                txt = [f"{f}: {v}" for v in raw]
            else:
                col = np.full(len(sv), np.nan)
                txt = [f"{f}: {v}" for v in raw]
            ok = ~np.isnan(col)
            xs += list(sv[ok]); ys += list(i + jitter[ok]); cs += list(col[ok]); hov += list(np.array(txt)[ok])
            gx += list(sv[~ok]); gy += list(i + jitter[~ok]); ghov += list(np.array(txt)[~ok])
        fig = go.Figure()
        fig.add_trace(go.Scattergl(x=gx, y=gy, mode="markers", name="No natural order / Unknown",
                                   marker=dict(color="#c2c2c2", size=4, opacity=0.6), text=ghov,
                                   hovertemplate="%{text}<br>SHAP %{x:+.2f}<extra></extra>"))
        fig.add_trace(go.Scattergl(x=xs, y=ys, mode="markers", name="Coloured by answer",
                                   marker=dict(color=cs, colorscale=[[0, BLUE], [0.5, "#d9d9d9"], [1, RED]], size=4,
                                               opacity=0.75, colorbar=dict(title="Answer", tickvals=[0, 1],
                                                                           ticktext=["low / first", "high / last"],
                                                                           thickness=10, len=0.6)),
                                   text=hov, hovertemplate="%{text}<br>SHAP %{x:+.2f}<extra></extra>"))
        fig.add_vline(x=0, line=dict(color=AXIS, width=1))
        style(fig, "SHAP summary",
              height=max(380, 34 * len(feats) + 120), xtitle="SHAP value (log-odds)")
        fig.update_yaxes(tickvals=list(range(len(feats))), ticktext=feats, showgrid=False, zeroline=False)
        fig.update_xaxes(showgrid=True, gridcolor=GRID)
        show(fig)

# ================================================================= TAB 4: simulator
with tabs[3]:
    # TAB 4: enter a profile to see its predicted risk and how changing habits would affect it.
    st.caption("For illustration only. Not a medical diagnosis.")

    # Default inputs: the most common answer or median value from the data.
    base_cat = df_all[FEATURES].select_dtypes(exclude="number").mode().iloc[0]
    base_num = df_all[FEATURES].select_dtypes("number").median()

    # Input widgets; options that don't apply (e.g. pack-years for never smokers) are disabled and set to 0.
    left, right = st.columns([2, 3])
    with left:
        st.markdown("**Smoking & tobacco**")
        a1, a2 = st.columns(2)
        smoking = a1.selectbox("Smoking status", ORDER["smoking_status"][:-1], index=0)
        pack = a2.number_input("Pack-years", 0.0, 150.0, 0.0 if smoking == "Never smoker" else 20.0, 1.0,
                               disabled=smoking == "Never smoker",
                               help="Packs per day × years smoked. 0 for never smokers.")
        pack = 0.0 if smoking == "Never smoker" else pack
        smokeless = a1.selectbox("Smokeless tobacco", ORDER["smokeless_tobacco_use"][:-1], index=0)
        ecig = a2.selectbox("E-cigarettes", ORDER["e_cigarette_use"][:-1], index=0)

        st.markdown("**Alcohol**")
        b1, b2 = st.columns(2)
        alc = b1.selectbox("Drank alcohol in past 30 days", ["No", "Yes"], index=1)
        drinks_ok = alc == "Yes"
        days = b2.slider("Drinking days / month", 0, 30, 4 if drinks_ok else 0, disabled=not drinks_ok)
        dpw = b1.number_input("Drinks per week", 0.0, 100.0, 2.0 if drinks_ok else 0.0, 0.5, disabled=not drinks_ok)
        binge = b2.number_input("Binge occasions / month", 0, 30, 0, disabled=not drinks_ok)
        heavy = b1.selectbox("Heavy drinker", ["No", "Yes"], disabled=not drinks_ok)
        if not drinks_ok:
            days, dpw, binge, heavy = 0, 0.0, 0, "No"

        with st.expander("Other profile details", expanded=False):
            e1, e2 = st.columns(2)
            age = e1.slider("Age", 18, 80, int(base_num["age"]))
            bmi = e2.number_input("BMI", 12.0, 80.0, float(base_num["bmi"]), 0.5)
            gender = e1.selectbox("Gender", ["Female", "Male"], index=["Female", "Male"].index(base_cat["gender"]))
            gh_opts = ["Excellent", "Very good", "Good", "Fair", "Poor"]
            ghealth = e2.selectbox("General health", gh_opts, index=gh_opts.index(base_cat["general_health"]))
            pa = e1.selectbox("Physically active", ["Yes", "No"])
            stroke = e2.selectbox("Stroke history", ["No", "Yes"])
            checkup_opts = ["Within the past year", "Within the past two years", "Within the past five years",
                            "Five or more years ago", "Never"]
            checkup = e1.selectbox("Last routine check-up", checkup_opts)
            phd = e2.slider("Poor physical-health days / month", 0, 30, int(base_num["poor_health_days"]))
            other = {}
            for f in ["race_ethnicity", "education_level", "detailed_income_level", "marital_status", "employment_status"]:
                opts = sorted(df_all[f].unique())
                other[f] = st.selectbox(f.replace("_", " ").capitalize(), opts, index=opts.index(base_cat[f]))

    # Combine all inputs into one record with the model's column names.
    profile = {"physical_activity": pa, "bmi": bmi, "smoking_status": smoking, "smokeless_tobacco_use": smokeless,
               "e_cigarette_use": ecig, "pack_years": pack, "alcohol_days_per_month": float(days),
               "binge_drinking_occasions": float(binge), "alcohol_use_past_30_days": alc,
               "alcohol_drinks_per_week": float(dpw), "heavy_alcohol_use": heavy, "gender": gender, "age": float(age),
               "general_health": ghealth, "poor_health_days": float(phd), "stroke_history": stroke,
               "routine_checkup": checkup, **other}
    # The 'no exposure' value for each of the nine lifestyle features.
    NONE = {"smoking_status": "Never smoker", "pack_years": 0.0, "smokeless_tobacco_use": "Not at all",
            "e_cigarette_use": "Never used", "alcohol_use_past_30_days": "No", "alcohol_days_per_month": 0.0,
            "alcohol_drinks_per_week": 0.0, "binge_drinking_occasions": 0.0, "heavy_alcohol_use": "No"}
    # The user's profile plus four what-if versions with certain habits removed.
    scenarios = {
        "Your profile": {},
        "Never smoked cigarettes": {k: NONE[k] for k in ["smoking_status", "pack_years"]},
        "No smokeless tobacco / vaping": {k: NONE[k] for k in ["smokeless_tobacco_use", "e_cigarette_use"]},
        "No alcohol": {k: NONE[k] for k in ["alcohol_use_past_30_days", "alcohol_days_per_month",
                                             "alcohol_drinks_per_week", "binge_drinking_occasions", "heavy_alcohol_use"]},
        "None of the nine behaviours": NONE,
    }
    # Score all scenarios at once; probs[0] is the user's own profile.
    X = pd.DataFrame([{**profile, **chg} for chg in scenarios.values()])[FEATURES]
    probs = model.predict_proba(X)[:, 1]
    prob = probs[0]

    # Results: predicted risk, decision and risk percentile, followed by three charts.
    with right:
        r1, r2, r3 = st.columns(3)
        r1.metric("Predicted risk", pct(prob), help="Model probability that this person has diabetes.")
        r2.metric("Decision", "Diabetes" if prob >= threshold else "No diabetes",
                  help=f"Using the sidebar threshold {threshold:.2f}")
        r3.metric("Risk percentile", f"{(df_all['prob_final'] < prob).mean():.0%}",
                  help="Share of test respondents with a lower predicted probability.")

        # SHAP waterfall for this one person (live, exact for the saved model)
        # Shows how the top 8 features move this person's risk away from the average, in percentage points.
        explainer = load_explainer(model)
        Xp = model.named_steps["prep"].transform(X.iloc[[0]])
        sv_p = np.ravel(explainer.shap_values(Xp))
        contrib = pd.Series(sv_p, index=ENC_NAMES)
        top = contrib.abs().sort_values(ascending=False).index[:8]
        steps = [(f"{f} = {profile[f]:g}" if isinstance(profile[f], float) else f"{f} = {profile[f]}", contrib[f])
                 for f in top]
        steps.append((f"other {len(ENC_NAMES) - len(top)} features", contrib.drop(top).sum()))
        logit = SHAP_BASE
        start_p = 1 / (1 + np.exp(-SHAP_BASE))
        labels, deltas, hov = [], [], []
        for lab, v in steps:
            before = 1 / (1 + np.exp(-logit)); logit += v; after = 1 / (1 + np.exp(-logit))
            labels.append(lab); deltas.append(after - before); hov.append(f"SHAP {v:+.3f} (log-odds)")
        fig = go.Figure(go.Waterfall(
            orientation="h", measure=["absolute"] + ["relative"] * len(steps) + ["total"],
            y=["Model baseline"] + labels + ["This person"], x=[start_p] + deltas + [0],
            base=0, text=[f"{start_p:.1%}"] + [f"{d:+.1%}" for d in deltas] + [f"{prob:.1%}"],
            textposition="outside", cliponaxis=False, customdata=[""] + hov + [""],
            increasing=dict(marker=dict(color=RED)), decreasing=dict(marker=dict(color=BLUE)),
            totals=dict(marker=dict(color=INK2)), connector=dict(line=dict(color=AXIS, width=1)),
            hovertemplate="%{y}<br>%{text}<br>%{customdata}<extra></extra>"))
        style(fig, "Risk breakdown (SHAP)", height=420, legend=False,
              xtitle="Predicted probability of diabetes")
        fig.update_xaxes(tickformat=".0%", showgrid=True, gridcolor=GRID,
                         range=[0, max(prob, start_p, max(np.cumsum([start_p] + deltas))) * 1.35])
        fig.update_yaxes(autorange="reversed", showgrid=False)
        show(fig)

        # How much the predicted risk changes in each what-if scenario.
        diffs = probs[1:] - prob
        names = list(scenarios)[1:]
        fig = go.Figure(go.Bar(
            x=diffs, y=names, orientation="h",
            marker=dict(color=[BLUE if v < 0 else RED for v in diffs], cornerradius=4),
            text=[f"{v:+.1%} → {p_:.1%}" for v, p_ in zip(diffs, probs[1:])], textposition="outside", cliponaxis=False,
            hovertemplate="<b>%{y}</b><br>Change: %{x:+.1%}<extra></extra>"))
        fig.add_vline(x=0, line=dict(color=AXIS, width=1))
        lim = max(0.01, np.abs(diffs).max()) * 2.0
        style(fig, "What-if scenarios", height=300, legend=False,
              xtitle="Change in predicted probability (percentage points)")
        fig.update_xaxes(range=[-lim, lim], tickformat="+.0%", showgrid=True, gridcolor=GRID)
        fig.update_yaxes(autorange="reversed", showgrid=False)
        show(fig)

        # Predicted risk across ages 20-80, with current habits vs. none of the nine behaviours.
        ages = np.arange(20, 81, 5)
        Xa = pd.DataFrame([{**profile, "age": float(a)} for a in ages] +
                          [{**profile, **NONE, "age": float(a)} for a in ages])[FEATURES]
        pa_ = model.predict_proba(Xa)[:, 1]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=ages, y=pa_[:len(ages)], mode="lines+markers", name="Current habits",
                                 line=dict(color=ORANGE, width=2), marker=dict(size=7, symbol="circle"),
                                 hovertemplate="Age %{x}: %{y:.1%}<extra>current habits</extra>"))
        fig.add_trace(go.Scatter(x=ages, y=pa_[len(ages):], mode="lines+markers", name="None of the nine behaviours",
                                 line=dict(color=BLUE, width=2, dash="dash"), marker=dict(size=7, symbol="square"),
                                 hovertemplate="Age %{x}: %{y:.1%}<extra>no smoking/tobacco/alcohol</extra>"))
        fig.add_trace(go.Scatter(x=[age], y=[prob], mode="markers", name="This person now",
                                 marker=dict(color=INK, size=11, symbol="diamond", line=dict(color="white", width=2)),
                                 hovertemplate="Age %{x}: %{y:.1%}<extra>now</extra>"))
        style(fig, "Predicted risk by age", height=320, xtitle="Age", ytitle="Predicted probability",
              pct_y=True)
        show(fig)

# ================================================================= TAB 5: about
with tabs[4]:
    # TAB 5: summary of the data, model and lifestyle features.
    a, b = st.columns(2)
    with a:
        st.markdown("""
#### Data
- CDC BRFSS 2024 · 456,587 respondents · 22 model features
- Target: diabetes (14.4%) vs. no diabetes / pre-diabetes
- Split: 64% train · 16% validation · 20% test (91,318 respondents, shown in this dashboard)

#### Model
- HistGradientBoosting, best of six models, tuned with 5-fold randomized search
- Test AUC 0.817 · thresholds 0.24 (best F1) and 0.51 (best accuracy)
""")
    with b:
        st.markdown("#### Lifestyle features")
        st.dataframe(pd.DataFrame({"Category": [CATEGORY_GROUP[f] for f in LIFESTYLE], "Feature": list(LIFESTYLE),
                                   "Description": list(LIFESTYLE.values())}), hide_index=True, width="stretch")
