"""Interactive Streamlit view over the running API."""
import io
import json
import os
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Combine to Field", layout="wide")
st.title("Combine mirror drill → NFL pass protection")
st.caption("NFL Big Data Bowl 2027 research dashboard · evidence and position references")
st.write("Explore a synthetic mirror drill or upload one player's 10 Hz tracking CSV. The service compares drill movement with historical Combine players and displays an observed rookie position benchmark.")

position = st.selectbox("Position", ["C", "G", "T"])
mode = st.radio("Input", ["Try synthetic demo", "Upload CSV"], horizontal=True)
sample = Path(__file__).resolve().parents[2] / "examples/mirror_drill_sample.csv"

try:
    if mode == "Try synthetic demo":
        st.info("This drill is synthetic. Change its speed to explore the display; it is not a real prospect or a performance forecast.")
        speed_scale = st.slider("Demo speed scale", min_value=0.50, max_value=1.50,
                                value=1.00, step=0.05)
        data = pd.read_csv(sample)
        data["speed"] = (data["speed"] * speed_scale).round(3)
    else:
        uploaded = st.file_uploader("Mirror-drill tracking CSV", type=["csv"])
        if uploaded is None:
            st.info("Upload a CSV with exactly two columns: `time_ms,speed`.")
            if sample.is_file():
                st.download_button("Download synthetic CSV example", sample.read_text(),
                                   file_name="mirror_drill_sample.csv", mime="text/csv")
            st.stop()
        data = pd.read_csv(io.BytesIO(uploaded.getvalue()))
        if list(data.columns) != ["time_ms", "speed"]:
            raise ValueError("CSV must have exactly these columns, in order: time_ms,speed")
    data = data.apply(pd.to_numeric, errors="raise")
    if data.isna().any().any():
        raise ValueError("CSV contains missing values")
    payload = {"position": position, "frames": data.to_dict(orient="records")}
    request = Request(os.environ.get("NFL_API_URL", "http://localhost:8000") + "/assess",
                      data=json.dumps(payload, allow_nan=False).encode(),
                      headers={"Content-Type": "application/json"}, method="POST")
    with urlopen(request, timeout=10) as response:
        result = json.load(response)
except (ValueError, HTTPError, URLError, json.JSONDecodeError, TypeError) as exc:
    st.error(f"Could not assess the drill: {exc}")
    st.stop()

left, right = st.columns(2)
with left:
    st.plotly_chart(px.line(data, x="time_ms", y="speed", title="Mirror-drill speed over time"),
                    width="stretch")
with right:
    st.metric("Drill p90 speed", f"{result['drill']['p90_speed_source_unit']:.2f}")
    st.metric("Approx. position percentile of p90 speed", f"{result['drill']['approx_p90_speed_percentile']:.0f}th")
    st.metric("Time at ≤1 source speed unit", f"{result['drill']['stop_fraction']:.1%}")
ref = result["position_reference"]
st.subheader("Observed rookie position reference")
st.metric("Pressure allowed rate", f"{ref['rookie_pressure_rate']:.1%}")
st.write(f"95% player-bootstrap interval for the **position aggregate**: {ref['ci95_population_rate'][0]:.1%}–{ref['ci95_population_rate'][1]:.1%}. Based on {ref['historical_players']} rookies with at least 50 recorded opportunities.")
st.warning(result["interpretation"])
st.caption("A percentile measures this drill, not future player performance. This release does not rank prospects.")
