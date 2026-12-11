"""UEBA analyst dashboard.   Run: streamlit run app/streamlit_app.py"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config  # noqa: E402
from src.predict import load_scores, record_feedback  # noqa: E402

st.set_page_config(page_title="Insider Threat UEBA", page_icon="🕵️", layout="wide")


@st.cache_data(show_spinner="Loading scores…")
def get_scores() -> pd.DataFrame:
    if not config.SCORES_PATH.exists():
        from src.train import run
        run()
    return load_scores()


df = get_scores()
st.title("🕵️ Insider Threat & Anomalous Behaviour (UEBA)")
st.caption("Per-user baselines · peer groups · Isolation Forest + LOF + autoencoder · decayed risk score. "
           "User IDs should be pseudonymised in production.")

days = sorted(df["day"].dt.date.unique())
c1, c2 = st.columns([1, 3])
day = c1.select_slider("Day", options=days, value=days[-1])
k = c1.slider("Analyst capacity (top K)", 3, 30, 10)
today = df[df["day"].dt.date == day].sort_values("risk", ascending=False)
c2.markdown(f"**Riskiest users on {day}**")
c2.dataframe(today[["user", "role", "risk", "ensemble", "reasons"]].head(k).style.format({"risk": "{:.2f}", "ensemble": "{:.3f}"}),
             hide_index=True)

st.divider()
peak = df.groupby("user")["risk"].max().sort_values(ascending=False)
user = st.selectbox("Investigate a user (sorted by peak risk)", peak.index.tolist())
u = df[df["user"] == user].set_index("day")
a, b, c = st.columns(3)
a.metric("Peak risk", f"{u['risk'].max():.2f}")
b.metric("Days with anomaly > p95", int((u["ensemble"] > 0.95).sum()))
c.metric("Role", str(u["role"].iloc[0]))
st.markdown("**Risk over time**")
st.line_chart(u[["risk"]])
signals = ["n_after_hours_logons", "n_usb", "n_files_to_usb", "n_job_site", "n_leak_hack", "n_personal_recipients", "n_other_pcs"]
st.markdown("**Behavioural signals**")
st.area_chart(u[signals])
flagged = u[u["reasons"].astype(str).str.len() > 0].sort_values("risk", ascending=False).head(15)
st.markdown("**Most anomalous days and why**")
st.dataframe(flagged[["risk", "ensemble", "reasons"]])

with st.form("feedback"):
    st.markdown("**Analyst verdict** (stored in `reports/analyst_feedback.csv` → future supervised re-ranker)")
    verdict = st.radio("Verdict", ["true positive", "false positive", "needs more info"], horizontal=True)
    note = st.text_input("Note")
    if st.form_submit_button("Save verdict"):
        record_feedback(user, str(day), verdict, note=note)
        st.success("Saved.")

mp = config.REPORTS_DIR / "metrics.json"
if mp.exists():
    with st.expander("Evaluation against ground truth (sample data)"):
        m = json.loads(mp.read_text())
        st.json({k: v for k, v in m.items() if k != "user_ranking"})
