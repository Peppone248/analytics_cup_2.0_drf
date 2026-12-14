"""Which 20-match / season correlation should be expected if the sample were representative?

Team mean over its n_i matches = true value + match noise (variance s2_w / n_i).
Reliability of the mean: rel_i = s2_b / (s2_b + s2_w / n_i), with
  s2_b = between-team variance of the season value (estimate of the true value),
  s2_w = within-team variance between matches (teams with >= 2 matches in the sample, pooled variance).
Expected correlation with the true value ~ mean of sqrt(rel_i). Share measures: every match weighs
by the number of runs (or passes), so s2_w is computed on match shares.
"""
import numpy as np, pandas as pd
exec(open("representativeness.py").read().split("# --- 20 matches")[0])   # S, names, SUB
import glob
rows = []
for f in sorted(glob.glob(f"{DATA}/matches/*/*_dynamic_events.csv")):
    e = pd.read_csv(f, low_memory=False); mid = int(f.split("/")[-2])
    for t, g in e.groupby("team_id"):
        r = g[g.event_type == "off_ball_run"]; p = g[(g.event_type == "player_possession") & (g.end_type == "pass")]
        row = dict(match_id=mid, team_id=t)
        for s in SUB: row[f"share_{s}"] = (r.event_subtype == s).mean()
        row["passes_completed"] = (p.pass_outcome == "successful").mean(); row["share_long"] = (p.pass_range == "long").mean()
        rows.append(row)
M = pd.DataFrame(rows); n = M.groupby("team_id").size()
out = []
for m in [c for c in M.columns if c not in ("match_id", "team_id")]:
    multi = M[M.team_id.map(n) >= 2]
    s2w = multi.groupby("team_id")[m].var(ddof=1).mean()
    s2b = S[m].var(ddof=1)
    rel = s2b / (s2b + s2w / n)
    out.append(dict(measure=m, var_between_teams=s2b, var_between_matches=s2w, ratio=s2w / s2b,
                    mean_reliability=rel.mean(), expected_corr=np.sqrt(rel).mean()))
d = pd.DataFrame(out)
obs = pd.read_csv("representativeness.csv", index_col=0)
from scipy import stats
d["observed_corr"] = [stats.spearmanr(obs[f"{m}_20"], obs[f"{m}_season"])[0] for m in d.measure]
pd.set_option("display.width", 200)
print(d.round(3).to_string(index=False))
