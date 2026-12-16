"""Does the direction of running predict coverage even when coverage does NOT use velocities?

Pipeline run with cfg.defender_velocity = False: the defenders' arrival times are computed
from positions alone (stationary defenders), so velocities no longer enter coverage.
Running (share of high intensity towards the ball / towards the goal) is still measured with
the real velocities. If the link holds, it goes through the positions that running produces
(recovering takes the defender where they cover), not through the intercept-time computation.
"""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.multitest import multipletests

R = pd.read_csv("DRS/drsframe/research/seasonal/running_team_match.csv")          # running with real velocities
st = pd.read_csv("DRS/drsframe/research/seasonal/run_static/team_match_scores.csv")[["match_id", "def_team", "DRF", "DRF_opt", "DRF_car", "danger_z_mean"]]
st = st.rename(columns={c: c + "_static" for c in ["DRF", "DRF_opt", "DRF_car", "danger_z_mean"]})
H = R.merge(st, on=["match_id", "def_team"])
print(f"team-matches: {len(H)}")
print("DRF_opt with and without velocities (Spearman):", round(stats.spearmanr(H.DRF_opt, H.DRF_opt_static)[0], 2),
      "| DRF_car:", round(stats.spearmanr(H.DRF_car, H.DRF_car_static)[0], 2))
sh = pd.read_csv("DRS/drsframe/research/seasonal/run_static/validation_split_half.csv").set_index("metric")["median"]
print("split-half with static defenders:", sh.round(2).to_dict())

z = lambda s: (s - s.mean()) / s.std()
for c in H.columns:
    if c not in ("match_id", "def_team"):
        H[c] = z(H[c])
rows = []
for x in ["share_high_int_towards_ball", "share_high_int_towards_goal", "high_int_m_min", "m_min"]:
    for y in ["DRF_opt", "DRF_opt_static", "DRF_car", "DRF_car_static"]:
        load = "danger_z_mean_static" if y.endswith("static") else "danger_z_mean"
        m = smf.ols(f"{y} ~ {x} + {load}", H).fit(cov_type="cluster", cov_kwds={"groups": H.match_id})
        lo, hi = m.conf_int().loc[x]
        rows.append(dict(run=x, outcome=y, beta=m.params[x], CI=f"[{lo:+.2f}, {hi:+.2f}]", p=m.pvalues[x]))
d = pd.DataFrame(rows)
d["p_holm"] = multipletests(d.p, method="holm")[1]
pd.set_option("display.width", 200)
print(d.round(4).to_string(index=False))
