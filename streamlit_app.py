"""Local results dashboard. Run: python -m streamlit run streamlit_app.py"""
import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

st.set_page_config(page_title="VCT | Match predictor", page_icon="🎯", layout="wide")
st.markdown("""<style>
/* Shared spacing and type keep the results prominent at every width. */
.block-container {max-width:1200px;padding-top:2.6rem;padding-bottom:2rem;}
h1 {letter-spacing:-.04em;font-size:clamp(2rem,4vw,3rem);font-weight:700;}
h3 {letter-spacing:-.02em;}
[data-testid="stCaptionContainer"] {color:#b8c1cc;font-size:.875rem;}
[data-testid="stMetric"] {
    background:#1b2533;border:1px solid #303c4c;border-top:2px solid #ba3a46;
    border-radius:16px;padding:1.25rem;
}
[data-testid="stMetricValue"] {font-weight:650;font-variant-numeric:tabular-nums;letter-spacing:-.035em;}
[role="tablist"] {gap:.5rem;margin-bottom:1rem;}
[role="tab"] {min-height:44px;padding:.5rem 1.1rem;border-radius:10px;}
[role="tab"][aria-selected="true"] {background:#1b2533;color:#ff4654;}
[role="tab"]:hover {background:#1b2533;}
button:focus-visible, input:focus-visible, [role="tab"]:focus-visible {
    outline:2px solid #ff4654;outline-offset:3px;
}
@media (max-width:640px) {
    .block-container {padding-top:1.8rem;}
    [data-testid="stMetric"] {padding:1rem;}
}
</style>""", unsafe_allow_html=True)
ROOT = Path(__file__).resolve().parent / "data" / "dashboard"

@st.cache_data
def load_data(signature):
    return (json.loads((ROOT / "metrics.json").read_text()),
            pd.read_csv(ROOT / "predictions.csv", dtype={"match_id": str}, parse_dates=["match_date"]))

st.caption("VCT / MATCH PREDICTOR")
st.title("Match predictions")
files = [ROOT / name for name in ["metrics.json", "predictions.csv"]]
if not all(p.exists() for p in files):
    st.info("Results have not been generated yet. Run `python dashboard_data.py` from the project folder.")
    st.stop()
metrics, predictions = load_data(tuple(p.stat().st_mtime_ns for p in files))
overview, explorer = st.tabs(["Overview", "Match explorer"])

with overview:
    st.subheader("Model performance")
    st.caption(f"Test period: {predictions.match_date.min():%b %d, %Y} – {predictions.match_date.max():%b %d, %Y} · UTC")
    cards = st.columns(4)
    cards[0].metric("Model accuracy", f"{metrics['accuracy']:.1%}")
    cards[1].metric("Correct predictions", f"{metrics['correct']} / {metrics['test_count']}")
    cards[2].metric("Win-rate baseline", f"{metrics['winrate_accuracy']:.1%}")
    cards[3].metric("ROC-AUC", f"{metrics['auc']:.3f}" if metrics['auc'] is not None else "N/A")
    st.subheader("How does the model compare?")
    comparison = pd.DataFrame({"Method": ["Recent win rate", "Elo only", "Our model"], "Accuracy": [metrics['winrate_accuracy'], metrics['elo_accuracy'], metrics['accuracy']]})
    bars = alt.Chart(comparison).mark_bar(cornerRadiusEnd=5, size=35).encode(
        x=alt.X("Accuracy:Q", scale=alt.Scale(domain=[0,1]), axis=alt.Axis(format="%", labelFontSize=14, titleFontSize=14)),
        y=alt.Y("Method:N", sort=["Our model", "Elo only", "Recent win rate"], title=None, axis=alt.Axis(labelFontSize=14)),
        color=alt.Color("Method:N", scale=alt.Scale(domain=["Our model", "Elo only", "Recent win rate"], range=["#ff4654", "#ba3a46", "#718096"]), legend=None),
        tooltip=["Method", alt.Tooltip("Accuracy:Q", format=".1%")])
    labels = bars.mark_text(align="left", dx=7, color="white", fontSize=14).encode(text=alt.Text("Accuracy:Q", format=".1%"))
    st.altair_chart((bars + labels).properties(height=200), width="stretch")

with explorer:
    st.subheader("Test matches")
    a, b, c = st.columns([2,1,2])
    team = a.selectbox("Team", ["All teams"] + sorted(set(predictions.team_a) | set(predictions.team_b)))
    outcome = b.selectbox("Prediction result", ["All results", "Correct", "Incorrect"])
    dates = c.date_input("Match dates (UTC)", value=(predictions.match_date.min().date(), predictions.match_date.max().date()), min_value=predictions.match_date.min().date(), max_value=predictions.match_date.max().date())
    filtered = predictions.copy()
    if team != "All teams":
        filtered = filtered[(filtered.team_a == team) | (filtered.team_b == team)]
    if outcome != "All results":
        filtered = filtered[filtered.correct == (outcome == "Correct")]
    if len(dates) == 2:
        filtered = filtered[filtered.match_date.dt.date.between(*dates)]
    else:
        st.caption("Choose an end date to finish the date filter.")
    filtered = filtered.sort_values("match_date", ascending=False).reset_index(drop=True)
    st.caption(f"{len(filtered)} of {len(predictions)} test matches")
    if filtered.empty:
        st.info("No matches meet these filters. Try another team, result, or date range.")
    else:
        table = pd.DataFrame({"Date (UTC)": filtered.match_date.dt.strftime("%Y-%m-%d"), "Team A": filtered.team_a, "Team B": filtered.team_b, "Predicted winner": filtered.predicted_winner, "Estimated win chance": filtered.win_probability, "Actual winner": filtered.actual_winner, "Result": filtered.correct.map({True: "Correct", False: "Incorrect"})})
        st.dataframe(table, hide_index=True, width="stretch", height=330, column_config={"Estimated win chance": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1)})
        selected = st.selectbox("Inspect a match", filtered.match_id.tolist(), format_func=lambda mid: next(f"{r.match_date:%Y-%m-%d} · {r.team_a} vs {r.team_b}" for r in filtered.itertuples() if r.match_id == mid))
        row = filtered.loc[filtered.match_id == selected].iloc[0]
        with st.container(border=True):
            st.subheader(f"{row.team_a} vs {row.team_b}")
            st.caption(f"{row.event} · {row.match_date:%b %d, %Y %H:%M} UTC")
            predicted, actual = st.columns(2)
            with predicted:
                st.write("**Model prediction**")
                st.metric("Predicted winner", row.predicted_winner)
                st.metric("Prediction result", "Correct" if row.correct else "Incorrect")
            with actual:
                st.write("**Match outcome**")
                st.metric("Actual winner", row.actual_winner)
                st.metric("Final score", f"{row.score_a} : {row.score_b}")
                st.caption(f"Score order: {row.team_a} : {row.team_b}")
            st.write("**Model win probabilities**")
            probs = pd.DataFrame({"Team": [row.team_a, row.team_b], "Probability": [row.probability_a, 1-row.probability_a]})
            probability_chart = alt.Chart(probs).mark_bar(
                color="#ff4654", size=24, cornerRadiusEnd=4,
            ).encode(
                x=alt.X("Probability:Q", scale=alt.Scale(domain=[0, 1]),
                        axis=alt.Axis(format="%", tickCount=5, labelFontSize=14, titleFontSize=14)),
                y=alt.Y("Team:N", title=None, sort=[row.team_a, row.team_b],
                        scale=alt.Scale(paddingInner=0.5, paddingOuter=0.3),
                        axis=alt.Axis(labelFontSize=14, labelLimit=180, labelPadding=10)),
                tooltip=["Team", alt.Tooltip("Probability:Q", format=".1%")],
            ).properties(height=220)
            st.altair_chart(probability_chart, width="stretch")
            st.caption(f"Estimated win probabilities: {row.team_a} {row.probability_a:.1%} · {row.team_b} {1-row.probability_a:.1%}")
            st.write("**Before the match**")
            st.dataframe(pd.DataFrame({"Statistic": ["Elo", "Recent win rate", "Average player rating"], row.team_a: [f"{row.a_team_elo:.0f}", f"{row.a_recent_winrate:.0%}", f"{row.a_hist_rating:.2f}"], row.team_b: [f"{row.b_team_elo:.0f}", f"{row.b_recent_winrate:.0%}", f"{row.b_hist_rating:.2f}"]}), hide_index=True, width="stretch")
