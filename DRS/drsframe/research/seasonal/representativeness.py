"""Do the 20 matches represent the season? Comparison with the SkillCorner 24/25 aggregates.

For every team the same measure is computed twice:
  - on the 20 matches, from the dynamic events;
  - on the season, from the per-player aggregates (sum weighted by minutes in possession).
Measures chosen because they do not need the minutes in possession (shares, percentages):
  share of each off-ball run type over the total, percentage of completed passes,
  share of long passes.
Statistics: Spearman between teams (13); for each team, a bootstrap interval over its matches
in the sample and whether the season value falls inside.
Note: the season also contains the 20 matches, so the two values are not independent;
the overlap is small (the sample has a median of 3 matches per team out of ~26).
"""
import glob
import numpy as np
import pandas as pd
from scipy import stats

DATA = "/mnt/user-data/uploads/opendata/data"
SUB = {"behind": "behindrun", "coming_short": "comingshortrun", "cross_receiver": "crossreceiverrun",
       "dropping_off": "droppingoffrun", "overlap": "overlaprun", "pulling_half_space": "pullinghalfspacerun",
       "pulling_wide": "pullingwiderun", "run_ahead_of_the_ball": "aheadoftheballrun",
       "support": "supportrun", "underlap": "underlaprun"}

# --- season -------------------------------------------------------------------
obr = pd.read_csv(f"{DATA}/aggregates/aus1league_obraggregates_20242025.csv")
pas = pd.read_csv(f"{DATA}/aggregates/aus1league_passingaggregates_20242025.csv")
season = {}
for t, g in obr.groupby("team_id"):
    w = g.minutes_tip / 30.0                       # p30tip -> total counts
    counts = {s: float((g[f"{c}_count_p30tip"] * w).sum()) for s, c in SUB.items()}
    tot = sum(counts.values())
    season[t] = {f"share_{s}": v / tot for s, v in counts.items()}
for t, g in pas.groupby("team_id"):
    w = g.minutes_tip / 30.0
    att = float((g.pass_count_attempted_p30tip * w).sum())
    season[t]["passes_completed"] = float((g.pass_count_completed_p30tip * w).sum()) / att
    season[t]["share_long"] = float((g.pass_count_longrange_attempted_p30tip * w).sum()) / att
S = pd.DataFrame(season).T
names = obr.drop_duplicates("team_id").set_index("team_id").team_name

# --- 20 matches, per team and per match ---------------------------------------
rows = []
for f in sorted(glob.glob(f"{DATA}/matches/*/*_dynamic_events.csv")):
    e = pd.read_csv(f, low_memory=False)
    mid = int(f.split("/")[-2])
    for t, g in e.groupby("team_id"):
        r = g[g.event_type == "off_ball_run"]
        p = g[(g.event_type == "player_possession") & (g.end_type == "pass")]
        row = dict(match_id=mid, team_id=t, n_runs=len(r), n_pass=len(p))
        for s in SUB:
            row[f"n_{s}"] = int((r.event_subtype == s).sum())
        row["n_completed"] = int((p.pass_outcome == "successful").sum())
        row["n_long"] = int((p.pass_range == "long").sum())
        rows.append(row)
M = pd.DataFrame(rows)


def team_values(g):
    out = {f"share_{s}": g[f"n_{s}"].sum() / g.n_runs.sum() for s in SUB}
    out["passes_completed"] = g.n_completed.sum() / g.n_pass.sum()
    out["share_long"] = g.n_long.sum() / g.n_pass.sum()
    return pd.Series(out)


T = M.groupby("team_id").apply(team_values)
nm = M.groupby("team_id").match_id.nunique()
metrics = list(T.columns)

print("Agreement between the 20 matches and the season (13 teams)\n")
res = []
rng = np.random.default_rng(0)
inside = {m: [] for m in metrics}
for m in metrics:
    rho, p = stats.spearmanr(T[m], S.loc[T.index, m])
    mad = float(np.median(np.abs(T[m] - S.loc[T.index, m])))
    res.append(dict(measure=m, spearman=round(rho, 2), p=round(p, 4), mean_20=round(T[m].mean(), 3),
                    mean_season=round(S[m].mean(), 3), median_gap=round(mad, 3)))
print(pd.DataFrame(res).to_string(index=False))

# per team: does the season value fall inside the bootstrap interval of its matches?
print("\nPer team: how many season measures fall inside the 95% bootstrap interval of its matches")
rows = []
for t, g in M.groupby("team_id"):
    bs = []
    for _ in range(2000):
        bs.append(team_values(g.sample(len(g), replace=True, random_state=int(rng.integers(1e9)))))
    bs = pd.DataFrame(bs)
    lo, hi = bs.quantile(0.025), bs.quantile(0.975)
    ok = [(lo[m] - 1e-9 <= S.loc[t, m] <= hi[m] + 1e-9) for m in metrics]
    rows.append(dict(team=names.get(t, t), matches=int(nm[t]), inside=f"{sum(ok)}/{len(ok)}",
                     outside=", ".join(m.replace("share_", "") for m, o in zip(metrics, ok) if not o)))
print(pd.DataFrame(rows).sort_values("matches", ascending=False).to_string(index=False))
T.join(S, lsuffix="_20", rsuffix="_season").to_csv("/home/claude/seasonal/representativeness.csv")
