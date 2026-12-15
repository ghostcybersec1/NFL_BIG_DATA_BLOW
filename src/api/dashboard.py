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

st.set_page_config(page_title="NFL Combine distance audit", layout="wide")
st.title("When distance is not distance")
st.caption("NFL Big Data Bowl 2027 · Combine tracking to rookie game performance")
FIGURES = Path(__file__).resolve().parent / "assets"
try:
    with urlopen(os.environ.get("NFL_API_URL", "http://localhost:8000") + "/distance-study",
                 timeout=10) as response:
        study = json.load(response)
except (HTTPError, URLError, json.JSONDecodeError) as exc:
    st.error(f"Study artifact unavailable: {exc}")
    st.stop()

st.write("The competition dictionary describes `dis` as distance in yards. In the downloaded "
         "Combine tracking it behaves approximately like squared coordinate movement; "
         "game `dis` behaves like ordinary movement. Summing Combine `dis` therefore "
         "changes movement rankings in the pass-rush drill.")
rank = pd.DataFrame(study["rank_changes"])
checks = pd.DataFrame(study["field_checks"])
correlations = pd.DataFrame(study["getoff_correlations"])
adjusted = pd.DataFrame(study["position_adjusted"])
year_2025 = rank.set_index("year").loc[2025]
combine_check = checks[checks.source.eq("Combine")]
game_check = checks[checks.source.eq("Game")]
col1, col2, col3 = st.columns(3)
col1.metric("2025 ranks shifted ≥10 places",
            f"{int(year_2025.players_shifting_10_plus)} / {int(year_2025.players)}")
col2.metric("Combine median dis / step²", f"{combine_check.dis_over_step_squared.median():.3f}")
col3.metric("Game median dis / step", f"{game_check.dis_over_step.median():.3f}")
eligible_rushers = int(correlations.loc[correlations.metric.eq("Reported dis sum"), "players"].sum())
st.caption(f"{int(combine_check.frames.sum()):,} moving Combine frames; first 500,000 game rows per season. "
           f"NFL get-off analysis: {eligible_rushers} eligible rookie pass rushers.")
st.info(study["scouting_decision"])

st.subheader("Figures from the submitted Kaggle notebook")
figure_tabs = st.tabs(["1 · Tracking field", "2 · Movement ranks", "3 · NFL get-off"])
with figure_tabs[0]:
    st.image(FIGURES / "figure_1_distance_encoding.png",
             caption="Reported dis versus coordinate displacement in Combine and game tracking.")
with figure_tabs[1]:
    st.image(FIGURES / "figure_2_rank_changes.png",
             caption="Within-year pass-rush movement rank changes after reconstructing path from x/y.")
with figure_tabs[2]:
    st.image(FIGURES / "figure_3_getoff_link.png",
             caption="Drill-to-game get-off correlations with player-bootstrap intervals.")

left, right = st.columns(2)
with left:
    fig = px.bar(rank, x="year", y="median_rank_shift", text="median_rank_shift",
                 labels={"year": "Draft year", "median_rank_shift": "Median absolute rank change"},
                 title="Using reported dis changes movement rankings")
    fig.update_xaxes(type="category")
    fig.update_traces(marker_color="#d55e00", textposition="outside")
    st.plotly_chart(fig, width="stretch")
    st.dataframe(rank[["year", "players", "median_rank_shift", "players_shifting_10_plus"]],
                 hide_index=True, width="stretch")
with right:
    correlations["ci_up"] = correlations.ci_high - correlations.spearman_rho
    correlations["ci_down"] = correlations.spearman_rho - correlations.ci_low
    fig = px.scatter(correlations, x="year", y="spearman_rho", color="metric",
                     error_y="ci_up", error_y_minus="ci_down",
                     labels={"year": "Draft year", "spearman_rho": "Rank correlation with game get-off time",
                             "metric": "Combine measure"},
                     title="Drill movement and rookie NFL get-off")
    fig.add_hline(y=0, line_color="#444444")
    fig.update_xaxes(type="category")
    fig.update_yaxes(range=[-1, 1])
    st.plotly_chart(fig, width="stretch")
    st.caption("Negative means shorter, faster get-off time; bars are 95% player-bootstrap intervals.")
st.subheader("Tracking measurement by cohort")
st.dataframe(checks[["source", "year", "frames", "step_over_speed_time",
                     "dis_over_step", "dis_over_step_squared"]].round(3),
             hide_index=True, width="stretch")
st.subheader("Position and cohort adjusted association")
st.dataframe(adjusted[["feature", "players", "seconds_per_1sd", "ci_low", "ci_high"]].round(3),
             hide_index=True, width="stretch")
st.warning(study["limitation"])
st.caption("The 2025 outcome was previously examined. Movement ranks are not player-quality ranks.")
st.link_button("Open reproducible Kaggle notebook", study["notebook_url"])
st.link_button("Open submitted Kaggle writeup",
               "https://www.kaggle.com/competitions/nfl-big-data-bowl-2027/writeups/new-writeup-1797316302997")

st.divider()
st.subheader("Tracking distance audit")
st.write("Check whether a 10 Hz track's reported `dis` behaves like distance or squared frame movement. The path below is rebuilt from x/y coordinates.")
audit_mode = st.radio("Audit input", ["Try synthetic Combine-like track", "Upload x/y tracking CSV"],
                      horizontal=True, key="audit_input")
audit_data = None
if audit_mode == "Try synthetic Combine-like track":
    audit_data = pd.DataFrame([{"time_ms": i * 100, "x": 44 + i * .3, "y": 27,
                                "speed": 3, "dis": 0 if i == 0 else .09}
                               for i in range(40)])
    st.caption("Synthetic example: each 0.3-yard step is reported as 0.09 in dis.")
    st.download_button("Download synthetic tracking CSV", audit_data.to_csv(index=False),
                       file_name="tracking_audit_sample.csv", mime="text/csv")
else:
    audit_upload = st.file_uploader("Tracking CSV", type=["csv"], key="audit_upload")
    if audit_upload is not None:
        audit_data = pd.read_csv(io.BytesIO(audit_upload.getvalue()))
    else:
        st.info("Upload a CSV with exactly: time_ms,x,y,speed,dis. Use one tracking event per file.")
if audit_data is not None:
    try:
        if list(audit_data.columns) != ["time_ms", "x", "y", "speed", "dis"]:
            raise ValueError("CSV must have exactly these columns, in order: time_ms,x,y,speed,dis")
        audit_data = audit_data.apply(pd.to_numeric, errors="raise")
        if audit_data.isna().any().any():
            raise ValueError("CSV contains missing values")
        audit_payload = {"frames": audit_data.to_dict(orient="records")}
        audit_request = Request(os.environ.get("NFL_API_URL", "http://localhost:8000") + "/tracking-audit",
                                data=json.dumps(audit_payload, allow_nan=False).encode(),
                                headers={"Content-Type": "application/json"}, method="POST")
        with urlopen(audit_request, timeout=10) as response:
            audit_result = json.load(response)
        a, b = st.columns(2)
        a.metric("Path from coordinates", f"{audit_result['coordinate_path_yards']:.2f} yd")
        b.metric("Sum of reported dis", f"{audit_result['reported_dis_sum']:.2f}")
        st.write(f"Observed encoding: **{audit_result['observed_dis_encoding']}** · Checked {audit_result['moving_frames_checked']} moving frames")
        st.info(audit_result["interpretation"])
        audit_data["coordinate_step"] = ((audit_data.x.diff() ** 2 + audit_data.y.diff() ** 2) ** .5)
        st.plotly_chart(px.scatter(audit_data.iloc[1:], x="coordinate_step", y="dis",
                                   labels={"coordinate_step": "Coordinate step (yards)",
                                           "dis": "Reported dis"},
                                   title="Reported dis versus actual frame movement"), width="stretch")
    except (ValueError, HTTPError, URLError, json.JSONDecodeError, TypeError) as exc:
        st.error(f"Could not audit the track: {exc}")
st.caption("This audit checks sensor fields; it does not estimate an individual's NFL performance.")

st.divider()
st.subheader("Earlier offensive-line reference")
st.write("This experiment did not validate a prospect-level prediction. Explore descriptive "
         "mirror-drill percentiles and observed rookie position rates below.")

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
    st.metric("Drill p90 speed (yd/s)", f"{result['drill']['p90_speed_source_unit']:.2f}")
    st.metric("Approx. position percentile of p90 speed", f"{result['drill']['approx_p90_speed_percentile']:.0f}th")
    st.metric("Time at ≤1 yd/s", f"{result['drill']['stop_fraction']:.1%}")
ref = result["position_reference"]
st.subheader("Observed rookie position reference")
st.metric("Pressure allowed rate", f"{ref['rookie_pressure_rate']:.1%}")
st.write(f"95% player-bootstrap interval for the **position aggregate**: {ref['ci95_population_rate'][0]:.1%}–{ref['ci95_population_rate'][1]:.1%}. Based on {ref['historical_players']} rookies with at least 50 recorded opportunities.")
st.warning(result["interpretation"])
st.caption("A percentile measures this drill, not future player performance. This release does not rank prospects.")
