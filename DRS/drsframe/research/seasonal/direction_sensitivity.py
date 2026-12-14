"""Sensitivity of the direction decomposition to the angle threshold (cos 0.3 / 0.5 / 0.7)."""
import glob, numpy as np, pandas as pd, statsmodels.formula.api as smf
from drsframe.build import load_state
tm = pd.read_csv("/home/claude/run_ground/team_match_scores.csv")
rows = []
for p in sorted(glob.glob("/home/claude/cache_ground/*_state.npz")):
    st = load_state(p)
    for d in np.unique(st.def_team):
        f = st.def_team == d
        D, Dv, gk = st.D[f], st.Dv[f], st.Dgk[f]
        ok = ~np.isnan(D[..., 0]) & ~gk & ~np.isnan(Dv[..., 0])
        spd = np.linalg.norm(Dv, axis=-1); hi = ok & (spd > 5.5)
        tb = st.ball[f][:, None, :2] - D
        cb = np.sum(Dv * tb, -1) / np.maximum(spd * np.linalg.norm(tb, axis=-1), 1e-9); cg = Dv[..., 0] / np.maximum(spd, 1e-9)
        r = dict(match_id=st.match_id, def_team=int(d))
        for th in (0.3, 0.5, 0.7):
            vp = cb > th; vg = ~vp & (cg > th)
            r[f"ball_{int(th*10)}"] = (hi & vp).sum() / max(hi.sum(), 1); r[f"goal_{int(th*10)}"] = (hi & vg).sum() / max(hi.sum(), 1)
        rows.append(r)
R = pd.DataFrame(rows).merge(tm, on=["match_id", "def_team"])
z = lambda s: (s - s.mean()) / s.std()
for c in [c for c in R.columns if c.startswith(("ball_", "goal_"))] + ["DRF_opt", "DRF_car", "danger_z_mean"]:
    R[c] = z(R[c])
rng = np.random.default_rng(0); ms = R.match_id.unique()
for th in (0.3, 0.5, 0.7):
    for k in ("ball", "goal"):
        c = f"{k}_{int(th*10)}"; b = smf.ols(f"DRF_opt ~ {c} + danger_z_mean", R).fit().params[c]
        bs = [smf.ols(f"DRF_opt ~ {c} + danger_z_mean", pd.concat([R[R.match_id == m] for m in rng.choice(ms, len(ms))])).fit().params[c] for _ in range(1500)]
        print(f"cos threshold {th}: share of high intensity towards {k:5s} -> DRF_opt beta {b:+.2f} [{np.percentile(bs,2.5):+.2f},{np.percentile(bs,97.5):+.2f}]")
