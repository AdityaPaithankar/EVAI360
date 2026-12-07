"""Battery SOH dashboard.

Run:  streamlit run app.py
Needs soh_model.joblib in the same folder (saved as {"model": ..., "features": [...]}).
"""
import joblib
import numpy as np
import pandas as pd
import streamlit as st

MODEL_PATH = "soh_model.joblib"
EOL = 60.0  # end-of-life threshold, % SOH

REQUIRED = [
    "battery_id", "cycle", "temp_avg", "temp_max", "charge_c_rate",
    "dod", "discharge_time_min", "resistance_mohm", "voltage_sag_v",
]


# --- feature building: must match training exactly --------------------------
def baseline(s: pd.Series) -> pd.Series:
    b = s.expanding().mean()
    b.iloc[5:] = s.iloc[:5].mean()
    return b


def build_features(d: pd.DataFrame) -> pd.DataFrame:
    d = d.sort_values(["battery_id", "cycle"]).reset_index(drop=True)
    g = d.groupby("battery_id")
    roll = lambda s: s.rolling(10, min_periods=1).mean()
    d["res_delta"] = d["resistance_mohm"] - g["resistance_mohm"].transform(baseline)
    d["res_roll10"] = g["resistance_mohm"].transform(roll)
    d["sag_roll10"] = g["voltage_sag_v"].transform(roll)
    d["dtime_delta"] = d["discharge_time_min"] - g["discharge_time_min"].transform(baseline)
    d["dtime_roll10"] = g["discharge_time_min"].transform(roll)
    return d


@st.cache_resource
def load_model():
    bundle = joblib.load(MODEL_PATH)
    return bundle["model"], bundle["features"]


def check_history(d: pd.DataFrame) -> list[str]:
    """Return a list of problems with a battery's cycle history."""
    problems = []
    for bid, grp in d.groupby("battery_id"):
        c = grp["cycle"]
        if c.min() != 1:
            problems.append(f"{bid}: history starts at cycle {int(c.min())}, not 1.")
        if c.duplicated().any():
            problems.append(f"{bid}: duplicate cycle numbers.")
        elif c.max() - c.min() + 1 != c.count():
            problems.append(f"{bid}: missing cycles in the history.")
        if grp[REQUIRED].isna().any().any():
            problems.append(f"{bid}: empty values in some columns.")
    return problems


def status(soh: float) -> str:
    if soh >= 90:
        return "Healthy"
    if soh >= EOL:
        return "dipesh chamr"
    return "End of life"


def cycles_to_eol(soh_series: pd.Series, window: int = 50):
    """Rough straight-line extrapolation of the recent trend. Not validated."""
    recent = soh_series.tail(window)
    if len(recent) < 10 or recent.iloc[-1] <= EOL:
        return None
    slope = np.polyfit(np.arange(len(recent)), recent.values, 1)[0]
    if slope >= 0:
        return None
    return (recent.iloc[-1] - EOL) / -slope


# --- page --------------------------------------------------------------------
st.set_page_config(page_title="Battery SOH", layout="wide")
st.title("Battery state of health")
st.caption("Upload a battery's full cycle history to see predicted SOH per cycle.")

try:
    model, features = load_model()
except Exception as e:
    st.error(f"Could not load {MODEL_PATH}: {e}")
    st.stop()

with st.sidebar:
    st.header("About this model")
    st.write(
        "Gradient boosting on per-cycle measurements plus rolling and "
        "baseline-relative features of discharge time and resistance."
    )
    st.write("Typical error on unseen batteries: about 0.6 percentage points (grouped cross-validation, 36 batteries).")
    st.subheader("Limits")
    st.write(
        "- Needs every cycle from cycle 1, with no gaps.\n"
        "- Tested only on this dataset, which may be simulated.\n"
        "- Other chemistries or operating conditions are untested.\n"
        "- The cycles-to-80% figure is a straight-line guess, not a validated forecast."
    )

file = st.file_uploader("Cycle history (CSV)", type="csv")
if file is None:
    st.info(
        "Upload a CSV with these columns: " + ", ".join(REQUIRED)
        + ". Add a soh column (0 to 1) if you want to compare predictions with actual values."
    )
    st.stop()

raw = pd.read_csv(file)
missing = [c for c in REQUIRED if c not in raw.columns]
if missing:
    st.error("Missing columns: " + ", ".join(missing))
    st.stop()

problems = check_history(raw)
if problems:
    st.error("Fix these in your file, then upload again:\n\n" + "\n".join(f"- {p}" for p in problems))
    st.stop()

data = build_features(raw)
data["predicted_soh_pct"] = np.clip(model.predict(data[features]), 0, 105)
has_actual = "soh" in data.columns
if has_actual:
    data["actual_soh_pct"] = data["soh"] * 100

battery = st.selectbox("Battery", sorted(data["battery_id"].unique()))
b = data[data["battery_id"] == battery]
latest = b["predicted_soh_pct"].iloc[-1]
smooth_latest = b["predicted_soh_pct"].tail(5).mean()
left = cycles_to_eol(b["predicted_soh_pct"])

c1, c2, c3, c4 = st.columns(4)
c1.metric("Predicted SOH (last 5 cycles)", f"{smooth_latest:.1f}%")
c2.metric("Status", status(smooth_latest))
c3.metric("Cycles recorded", int(b["cycle"].max()))
c4.metric("Cycles to 80% (rough)", f"{left:.0f}" if left else "n/a")

chart = b.set_index("cycle")[["predicted_soh_pct"]].rename(columns={"predicted_soh_pct": "Predicted SOH (%)"})
if has_actual:
    chart["Actual SOH (%)"] = b.set_index("cycle")["actual_soh_pct"]
chart["80% threshold"] = EOL
st.line_chart(chart)

if has_actual:
    err = b["predicted_soh_pct"] - b["actual_soh_pct"]
    e1, e2 = st.columns(2)
    e1.metric("Mean absolute error", f"{err.abs().mean():.2f} points")
    e2.metric("Mean signed error", f"{err.mean():+.2f} points")

with st.expander("All batteries in this file"):
    summary = (
        data.groupby("battery_id")
        .agg(cycles=("cycle", "max"), predicted_soh_pct=("predicted_soh_pct", lambda s: s.tail(5).mean()))
        .round(1)
    )
    summary["status"] = summary["predicted_soh_pct"].map(status)
    st.dataframe(summary)

out_cols = ["battery_id", "cycle", "predicted_soh_pct"] + (["actual_soh_pct"] if has_actual else [])
st.download_button(
    "Download predictions",
    data[out_cols].to_csv(index=False),
    file_name="soh_predictions.csv",
    mime="text/csv",
)

