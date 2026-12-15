# %% [markdown]
# # The pass-rush distance trap
#
# The official NFL Big Data Bowl 2027 data dictionary calls both Combine and
# game tracking dis "distance traveled in yards." We test that claim against
# x/y coordinates. Then we check whether the discrepancy changes pass-rush
# drill movement rankings and the apparent link to rookie NFL get-off.
#
# Source: https://www.kaggle.com/competitions/nfl-big-data-bowl-2027/data
#
# This is a measurement and scouting audit, not an individual forecast.
# The 2025 outcome has been examined in prior research, so all outcome
# associations are exploratory.

# %%
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from IPython.display import display

SEED = 2027
root = Path.cwd() if (Path.cwd() / "data/raw/combine_tracking.csv").is_file() else Path.cwd().parent
choices = [root / "data/raw", Path("/kaggle/input/nfl-big-data-bowl-2027")]
kaggle_input = Path("/kaggle/input")
if kaggle_input.is_dir():
    choices.extend(p.parent for p in kaggle_input.rglob("combine_tracking.csv"))
data_dir = next((p for p in choices if (p / "combine_tracking.csv").is_file()), None)
if data_dir is None and kaggle_input.is_dir():
    print("Kaggle input mounts:", [p.name for p in kaggle_input.iterdir()])
assert data_dir is not None, "Attach the competition dataset or place the required CSVs in data/raw"
out = Path("/kaggle/working/distance_trap") if Path("/kaggle/working").is_dir() else root / "reports/submission_candidate"
out.mkdir(parents=True, exist_ok=True)
required = ["players.csv", "games.csv", "player_play.csv", "combine_tracking.csv"] + [
    f"game_tracking_{year}.csv" for year in (2023, 2024, 2025)]
assert all((data_dir / name).is_file() for name in required)
print("Data:", data_dir)

# %% [markdown]
# ## 1. Independent unit check
#
# At 10 Hz, coordinate displacement should roughly equal speed times 0.1 s.
# Use 0.1–0.8 yard steps to avoid stationary jitter, rounding near zero,
# and occasional long gaps. Check the full Combine file and the first
# 500,000 rows of each game-season file.

# %%
combine = pd.read_csv(data_dir / "combine_tracking.csv",
                      usecols=["draft_year", "event_id", "nfl_id", "entity_type",
                               "drill_name", "time", "x", "y", "s", "dis"])
combine = combine[combine.entity_type.eq("PLAYER")].copy()
assert not combine.duplicated(["event_id", "nfl_id", "time"]).any()

def check_steps(frame, keys, source, year):
    frame = frame.dropna(subset=keys + ["time", "x", "y", "s", "dis"]).copy()
    frame["timestamp"] = pd.to_datetime(frame.time, format="ISO8601", utc=True, errors="coerce")
    assert frame.timestamp.notna().all()
    frame = frame.sort_values(keys + ["timestamp"])
    grouped = frame.groupby(keys, sort=False)
    frame["dt"] = grouped.timestamp.diff().dt.total_seconds()
    frame["step"] = np.hypot(grouped.x.diff(), grouped.y.diff())
    valid = frame.dt.between(.08, .12) & frame.step.between(.1, .8) & frame.s.gt(1)
    z = frame.loc[valid, ["step", "s", "dt", "dis"]]
    assert len(z) > 10000
    record = {"source": source, "year": year, "frames": len(z),
              "step_over_speed_time": float((z.step / (z.s * z.dt)).median()),
              "dis_over_step": float((z.dis / z.step).median()),
              "dis_over_step_squared": float((z.dis / z.step.pow(2)).median())}
    return record, z

checks, sampled = [], {}
for year in (2023, 2024, 2025):
    record, z = check_steps(combine[combine.draft_year.eq(year)],
                            ["event_id", "nfl_id"], "Combine", year)
    checks.append(record)
    if year == 2025:
        sampled["Combine"] = z.sample(min(8000, len(z)), random_state=SEED)
for year in (2023, 2024, 2025):
    game = pd.read_csv(data_dir / f"game_tracking_{year}.csv",
                       usecols=["game_id", "play_id", "nfl_id", "time", "x", "y", "s", "dis"],
                       nrows=500_000)
    record, z = check_steps(game, ["game_id", "play_id", "nfl_id"], "Game", year)
    checks.append(record)
    if year == 2025:
        sampled["Game"] = z.sample(min(8000, len(z)), random_state=SEED)
    del game, z
checks = pd.DataFrame(checks)
checks.to_csv(out / "tracking_field_check.csv", index=False)
assert checks.step_over_speed_time.between(.9, 1.1).all()
assert checks.loc[checks.source.eq("Combine"), "dis_over_step_squared"].between(.8, 1.2).all()
assert checks.loc[checks.source.eq("Game"), "dis_over_step"].between(.9, 1.1).all()
display(checks.round(3))

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharex=True, sharey=True, constrained_layout=True)
xx = np.linspace(.1, .8, 200)
for ax, label, color in zip(axes, ["Combine", "Game"], ["#d55e00", "#0072b2"]):
    z = sampled[label]
    ax.scatter(z.step, z.dis, s=4, alpha=.10, color=color, rasterized=True)
    ax.plot(xx, xx, color="#222222", lw=1.8, label="distance: step")
    ax.plot(xx, xx**2, color="#5e3c99", lw=1.8, ls="--", label="squared step")
    ax.set(title=label, xlabel="Coordinate displacement (yards)", xlim=(.1, .8), ylim=(0, .8))
axes[0].set_ylabel("Reported dis")
axes[1].legend(frameon=False, fontsize=9)
fig.suptitle("The same field name encodes different movement", fontsize=13)
fig.savefig(out / "figure_1_distance_encoding.png", dpi=180)
display(fig)
plt.close(fig)

# %% [markdown]
# ## 2. Pass-rush drill ranking impact
#
# Reconstruct actual path from coordinate differences. Aggregate each attempt
# and then take a player median. Compare that path with a naive sum of Combine
# dis over the same noninitial frames. These are movement ranks, not quality ranks.

# %%
players = pd.read_csv(data_dir / "players.csv",
                      usecols=["nfl_id", "draft_year", "nfl_position"])
assert players.nfl_id.is_unique
rush = combine[combine.drill_name.eq("PASS_RUSH_DRILL")].copy()
rush["timestamp"] = pd.to_datetime(rush.time, format="ISO8601", utc=True)
rush = rush.sort_values(["nfl_id", "event_id", "timestamp"])
groups = rush.groupby(["nfl_id", "event_id"], sort=False)
rush["step"] = np.hypot(groups.x.diff(), groups.y.diff())
valid = rush[rush.step.notna()].copy()
attempts = valid.groupby(["nfl_id", "event_id"], as_index=False).agg(
    reported_dis_sum=("dis", "sum"),
    reconstructed_path_yards=("step", "sum"),
    frames=("step", "size"),
    p90_speed_yps=("s", lambda x: x.quantile(.9)))
assert attempts.frames.ge(30).all()
drill = attempts.groupby("nfl_id", as_index=False)[
    ["reported_dis_sum", "reconstructed_path_yards", "p90_speed_yps"]].median()
drill = drill.merge(players, on="nfl_id", validate="one_to_one")
rank_records = []
for year, group in drill.groupby("draft_year"):
    idx = group.index
    drill.loc[idx, "reported_rank"] = group.reported_dis_sum.rank()
    drill.loc[idx, "path_rank"] = group.reconstructed_path_yards.rank()
    shift = (drill.loc[idx, "reported_rank"] - drill.loc[idx, "path_rank"]).abs()
    rank_records.append({
        "year": int(year), "players": len(group),
        "rank_rho": float(spearmanr(group.reported_dis_sum, group.reconstructed_path_yards).statistic),
        "median_rank_shift": float(shift.median()),
        "players_shifting_10_plus": int(shift.ge(10).sum()),
        "reported_dis_vs_speed_rho": float(spearmanr(group.reported_dis_sum, group.p90_speed_yps).statistic)})
drill["absolute_rank_shift"] = (drill.reported_rank - drill.path_rank).abs()
rank_table = pd.DataFrame(rank_records)
rank_table.to_csv(out / "pass_rush_rank_changes.csv", index=False)
display(rank_table.round(3))

years = [2023, 2024, 2025]
fig, ax = plt.subplots(figsize=(8.5, 4.5), constrained_layout=True)
values = [drill.loc[drill.draft_year.eq(y), "absolute_rank_shift"].to_numpy() for y in years]
parts = ax.violinplot(values, positions=range(3), showmedians=True, showextrema=False)
for body, color in zip(parts["bodies"], ["#56b4e9", "#009e73", "#d55e00"]):
    body.set_facecolor(color)
    body.set_edgecolor("none")
    body.set_alpha(.65)
parts["cmedians"].set_color("#222222")
ax.axhline(10, color="#5e3c99", lw=1.5, ls="--", label="10 rank places")
ax.set(xticks=range(3), xticklabels=[f"{y}\n(n={len(v)})" for y, v in zip(years, values)],
       ylabel="Absolute within-year rank change",
       title="Summing Combine dis changes many movement rankings")
ax.legend(frameon=False)
fig.savefig(out / "figure_2_rank_changes.png", dpi=180)
display(fig)
plt.close(fig)

# %% [markdown]
# ## 3. Link to recorded rookie NFL get-off
#
# The dictionary defines player_get_off as seconds from snap until the rusher
# moves forward across the line of scrimmage. Keep rookie regular-season plays
# without nullified penalties, at least 50 get-off records per player, and the
# DE/DT/NT/OLB positions in this drill. The player is the independent unit.
# We compare reported dis, actual path, and recorded speed by draft cohort.

# %%
games = pd.read_csv(data_dir / "games.csv", usecols=["game_id", "season", "season_type"])
plays = pd.read_csv(data_dir / "player_play.csv",
                    usecols=["game_id", "play_id", "nfl_id", "player_get_off",
                             "play_nullified_by_penalty"], low_memory=False)
assert games.game_id.is_unique
assert not plays.duplicated(["game_id", "play_id", "nfl_id"]).any()
rookie = plays.merge(games, on="game_id", validate="many_to_one").merge(
    players, on="nfl_id", validate="many_to_one")
rookie = rookie[rookie.season.eq(rookie.draft_year) &
                rookie.season_type.eq("REG") &
                rookie.play_nullified_by_penalty.eq("N") &
                rookie.player_get_off.notna() &
                rookie.nfl_position.isin(["DE", "DT", "NT", "OLB"])]
game_player = rookie.groupby(["draft_year", "nfl_id", "nfl_position"], as_index=False).agg(
    getoff_plays=("player_get_off", "size"),
    median_getoff_seconds=("player_get_off", "median"))
game_player = game_player[game_player.getoff_plays.ge(50)]
linked = game_player.merge(drill, on=["draft_year", "nfl_id", "nfl_position"], validate="one_to_one")
assert len(linked) == len(game_player)
display(linked.groupby("draft_year").agg(players=("nfl_id", "size"),
                                          getoff_plays=("getoff_plays", "sum")))

names = {"reported_dis_sum": "Reported dis sum",
         "reconstructed_path_yards": "Reconstructed path",
         "p90_speed_yps": "Recorded p90 speed"}
records = []
rng = np.random.default_rng(SEED)
for year, group in linked.groupby("draft_year"):
    y = group.median_getoff_seconds.to_numpy()
    for column, name in names.items():
        x = group[column].to_numpy()
        rho = float(spearmanr(x, y).statistic)
        boot = []
        for _ in range(2000):
            idx = rng.integers(0, len(group), len(group))
            value = spearmanr(x[idx], y[idx]).statistic
            if np.isfinite(value):
                boot.append(value)
        records.append({"year": int(year), "metric": name, "players": len(group),
                        "spearman_rho": rho,
                        "ci_low": float(np.quantile(boot, .025)),
                        "ci_high": float(np.quantile(boot, .975))})
correlations = pd.DataFrame(records)
correlations.to_csv(out / "getoff_correlations.csv", index=False)
display(correlations.round(3))

fig, ax = plt.subplots(figsize=(9, 4.8), constrained_layout=True)
offsets = {"Reported dis sum": -.23, "Reconstructed path": 0, "Recorded p90 speed": .23}
colors = {"Reported dis sum": "#d55e00", "Reconstructed path": "#0072b2",
          "Recorded p90 speed": "#009e73"}
for name in names.values():
    z = correlations[correlations.metric.eq(name)]
    xs = np.arange(3) + offsets[name]
    ax.errorbar(xs, z.spearman_rho, yerr=[z.spearman_rho-z.ci_low,
                                          z.ci_high-z.spearman_rho],
                fmt="o", capsize=3, color=colors[name], label=name)
ax.axhline(0, color="#222222", lw=1)
counts = linked.groupby("draft_year").size()
ax.set(xticks=range(3), xticklabels=[f"{year}\n(n={counts[year]})" for year in years],
       ylabel="Rank correlation with game get-off time\n(negative = faster get-off)", ylim=(-1, 1),
       title="The apparent distance link tracks speed more than path length")
ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(.5, -.18))
fig.savefig(out / "figure_3_getoff_link.png", dpi=180, bbox_inches="tight")
display(fig)
plt.close(fig)

# %% [markdown]
# ## 4. Position and cohort adjustment
#
# DE, DT, NT and OLB differ in drill and game roles. The correlations above
# are descriptive. Fit each standardized drill measure against get-off with
# position and draft-year fixed effects, weighting by the square root of the
# number of observed plays. Resample players for an uncertainty interval.
# An interval spanning zero blocks individual scouting forecasts.

# %%
def adjusted_association(frame, feature, repeats=3000):
    z = frame.dropna(subset=[feature, "median_getoff_seconds"]).copy()
    dummy = pd.get_dummies(z[["draft_year", "nfl_position"]].astype(str),
                           drop_first=True, dtype=float)
    scaled = (z[feature] - z[feature].mean()) / z[feature].std()
    x = np.column_stack([np.ones(len(z)), scaled.to_numpy(), dummy.to_numpy()])
    y = z.median_getoff_seconds.to_numpy()
    w = np.sqrt(z.getoff_plays.to_numpy() / z.getoff_plays.mean())
    def fit(xx, yy, ww):
        return float(np.linalg.lstsq(xx * ww[:, None], yy * ww, rcond=None)[0][1])
    estimate = fit(x, y, w)
    random = np.random.default_rng(SEED)
    boot = []
    for _ in range(repeats):
        idx = random.integers(0, len(z), len(z))
        boot.append(fit(x[idx], y[idx], w[idx]))
    return {"feature": feature, "players": len(z), "seconds_per_1sd": estimate,
            "ci_low": float(np.quantile(boot, .025)),
            "ci_high": float(np.quantile(boot, .975))}

adjusted = pd.DataFrame([adjusted_association(linked, col) for col in names])
adjusted.to_csv(out / "getoff_position_adjusted.csv", index=False)
display(adjusted.round(3))
report = {
    "finding": "Combine dis behaves like squared coordinate step; game dis behaves like coordinate step",
    "source_file_bytes": {name: int((data_dir / name).stat().st_size)
                          for name in ["combine_tracking.csv", "player_play.csv"] +
                          [f"game_tracking_{year}.csv" for year in years]},
    "field_checks": checks.to_dict(orient="records"),
    "rank_changes": rank_table.to_dict(orient="records"),
    "getoff_correlations": correlations.to_dict(orient="records"),
    "position_adjusted": adjusted.to_dict(orient="records"),
    "outcome_status": "exploratory_2025_previously_examined",
    "scouting_decision": "reconstruct Combine path from x/y; do not interpret Combine dis sum as distance or rank individual prospects from it"}
(out / "research_report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
print("Saved report and three figures to", out)

# %% [markdown]
# ## Football decision
#
# Reconstruct Combine path from x/y coordinates and use s separately for
# speed. The reported Combine dis sum changes within-year movement rankings.
# Its apparent relationship to NFL get-off is not evidence that taking a
# longer drill path improves pass rushing. After position and cohort
# adjustment, this sample does not establish a prospect-level forecast.
# The method prevents a specific scouting error and is ready for independent
# validation when a new cohort is available.
