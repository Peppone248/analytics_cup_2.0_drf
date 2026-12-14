"""Does the direction of running predict lane coverage even across DIFFERENT halves?

If the link were purely mechanical (the same speeds of the same frame enter the intercept
times), it would vanish when running is measured in one half and coverage in the other. If it
holds, it is a trait of the team in that match.

Per team-match-half:
  run:  share of high-intensity running (> 5.5 m/s) towards the ball / towards the own goal
  DRF_opt_half: mean of R_opt_win weighted by danger (danger_w), same formula as rank.py
  load_half: mean danger of the attacks suffered in that half
Models (standardised variables, errors clustered by match):
  same half:      DRF_opt(t) ~ run(t)      + load(t)
  opposite half:  DRF_opt(t) ~ run(other)  + load(t)
"""
import glob
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from drsframe.build import load_state

RUN = "/home/claude/run_ground"
CACHE = "/home/claude/cache_ground"

atk = pd.read_csv(f"{RUN}/attacks_ranked.csv", low_memory=False).dropna(subset=["R_win"])
g = atk.groupby(["match_id", "def_team", "period"])
drf = g.apply(lambda d: pd.Series({
    "DRF_opt": (d.danger_w * d.R_opt_win).sum() / d.danger_w.sum(),
    "DRF_car": (d.danger_w * d.R_car_win).sum() / d.danger_w.sum(),
    "load": d.danger_z.mean(), "n": len(d)}), include_groups=False).reset_index()

rows = []
for p in sorted(glob.glob(f"{CACHE}/*_state.npz")):
    st = load_state(p)
    for d in np.unique(st.def_team):
        for per in (1, 2):
            f = (st.def_team == d) & (st.period == per)
            if f.sum() < 600:
                continue
            D, Dv, gk = st.D[f], st.Dv[f], st.Dgk[f]
            ok = ~np.isnan(D[..., 0]) & ~gk & ~np.isnan(Dv[..., 0])
            spd = np.linalg.norm(Dv, axis=-1); hi = ok & (spd > 5.5)
            tb = st.ball[f][:, None, :2] - D
            cb = np.sum(Dv * tb, -1) / np.maximum(spd * np.linalg.norm(tb, axis=-1), 1e-9)
            cg = Dv[..., 0] / np.maximum(spd, 1e-9)
            vp = cb > 0.5; vg = ~vp & (cg > 0.5)
            rows.append(dict(match_id=st.match_id, def_team=int(d), period=per,
                             ball=(hi & vp).sum() / max(hi.sum(), 1), goal=(hi & vg).sum() / max(hi.sum(), 1),
                             high_int=float(np.where(hi, spd, 0).sum() / ok.sum() * 60)))
run = pd.DataFrame(rows)
H = drf.merge(run, on=["match_id", "def_team", "period"])
other = run.copy(); other["period"] = 3 - other["period"]
H = H.merge(other.rename(columns={"ball": "ball_other", "goal": "goal_other", "high_int": "high_int_other"}),
            on=["match_id", "def_team", "period"])
print(f"team-match-half: {len(H)} ({H.match_id.nunique()} matches)")

z = lambda s: (s - s.mean()) / s.std()
for c in ["DRF_opt", "DRF_car", "load", "ball", "goal", "high_int", "ball_other", "goal_other", "high_int_other"]:
    H[c] = z(H[c])
print("stability of running between the two halves (Spearman):",
      {k: round(H[[k, k + "_other"]].corr("spearman").iloc[0, 1], 2) for k in ["ball", "goal", "high_int"]})

rows = []
for y, x in [("DRF_opt", "ball"), ("DRF_opt", "goal"), ("DRF_car", "high_int")]:
    for lab, xx in [("same half", x), ("opposite half", x + "_other")]:
        m = smf.ols(f"{y} ~ {xx} + load", H).fit(cov_type="cluster", cov_kwds={"groups": H.match_id})
        lo, hi = m.conf_int().loc[xx]
        rows.append(dict(outcome=y, run=x, measure=lab, beta=round(m.params[xx], 2),
                         CI=f"[{lo:+.2f}, {hi:+.2f}]", p=round(m.pvalues[xx], 4)))
pd.set_option("display.width", 200)
print(pd.DataFrame(rows).to_string(index=False))
H.to_csv("/home/claude/seasonal/cross_half.csv", index=False)
