"""Do better defenders run more, or run better?

Level 1 - season (13 teams): SkillCorner out-of-possession physical aggregates (otip), per minute.
Level 2 - our matches (40 team-matches): defenders' running from the tracking, only in the frames
where the opponent has the ball, goalkeeper excluded. Besides how much they run, how:
    towards the ball  direction within 60 degrees of the defender -> ball vector (closing down, pressing)
    towards the goal  otherwise, if the component towards their own goal is dominant (recovery)
    other             lateral movements or moving out
Oriented system: the attack goes towards +x, the defended goal is at +x.
Intensity thresholds as SkillCorner: high intensity > 19.8 km/h (5.5 m/s), sprint > 25.2 km/h (7 m/s).

Load matters: whoever is attacked more runs more. So besides Spearman we estimate
DRF ~ run + load (mean danger suffered), standardised coefficients, per-match bootstrap CI.
"""
import glob
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

from drsframe.build import load_state

DATA = "/mnt/user-data/uploads/opendata/data"
RUN = "/home/claude/run_ground"
CACHE = "/home/claude/cache_ground"
HI, SPR = 5.5, 7.0

league = pd.read_csv(f"{RUN}/team_league_table.csv")
tm = pd.read_csv(f"{RUN}/team_match_scores.csv")

# --- level 1: season -------------------------------------------------------------
ph = pd.read_csv(f"{DATA}/aggregates/aus1league_physicalaggregates_20242025.csv")
def per_min(g, col):
    return g[col].sum() / g["minutes_full_otip"].sum()
S = ph.groupby("team_id").apply(lambda g: pd.Series({
    "m_min": per_min(g, "total_distance_full_otip"),
    "high_int_m_min": per_min(g, "hsr_distance_full_otip"),
    "sprint_m_min": per_min(g, "sprint_distance_full_otip"),
    "accel_decel_min": (g["highaccel_count_full_otip"].sum() + g["highdecel_count_full_otip"].sum()) / g["minutes_full_otip"].sum(),
})) if "highdecel_count_full_otip" in ph.columns else None
L = league.set_index("def_team").join(S, how="inner")


def spear_boot(x, y, n=4000, seed=0):
    rng = np.random.default_rng(seed); r0 = stats.spearmanr(x, y)[0]; bs = []
    x, y = np.asarray(x), np.asarray(y)
    for _ in range(n):
        i = rng.integers(0, len(x), len(x))
        if len(set(i)) > 3:
            bs.append(stats.spearmanr(x[i], y[i])[0])
    return r0, np.nanpercentile(bs, [2.5, 97.5])


print(f"LEVEL 1 - season, {len(L)} teams (Spearman, bootstrap CI over teams)")
rows = []
for m in S.columns:
    row = {"out-of-possession running": m}
    for d in ["DRF", "DRF_opt", "DRF_car", "shots_conceded"]:
        r, ci = spear_boot(L[m], L[d]); row[d] = f"{r:+.2f} [{ci[0]:+.2f},{ci[1]:+.2f}]"
    rows.append(row)
print(pd.DataFrame(rows).to_string(index=False))

# --- level 2: tracking of the 20 matches --------------------------------------------
rows = []
for p in sorted(glob.glob(f"{CACHE}/*_state.npz")):
    st = load_state(p)
    for d in np.unique(st.def_team):
        f = st.def_team == d
        D, Dv, gk = st.D[f], st.Dv[f], st.Dgk[f]
        ok = ~np.isnan(D[..., 0]) & ~gk & ~np.isnan(Dv[..., 0])
        spd = np.linalg.norm(Dv, axis=-1)
        to_ball = st.ball[f][:, None, :2] - D
        cos_b = np.sum(Dv * to_ball, -1) / np.maximum(spd * np.linalg.norm(to_ball, axis=-1), 1e-9)
        cos_g = Dv[..., 0] / np.maximum(spd, 1e-9)           # towards +x = towards the own goal
        towards_ball = cos_b > 0.5
        towards_goal = ~towards_ball & (cos_g > 0.5)
        other = ~towards_ball & ~towards_goal
        n_pl = ok.sum(axis=1).mean()
        mm = lambda w: float(np.nansum(np.where(ok & w, spd, 0)) / ok.sum() * 60)   # metres per minute per player
        hi = spd > HI
        rows.append(dict(
            match_id=st.match_id, def_team=int(d), minutes=f.sum() / 600,
            m_min=mm(np.ones_like(ok)), high_int_m_min=mm(hi), sprint_m_min=mm(spd > SPR),
            high_int_towards_ball=mm(hi & towards_ball), high_int_towards_goal=mm(hi & towards_goal), high_int_other=mm(hi & other),
            share_high_int_towards_ball=float((ok & hi & towards_ball).sum() / max((ok & hi).sum(), 1)),
            share_high_int_towards_goal=float((ok & hi & towards_goal).sum() / max((ok & hi).sum(), 1)),
        ))
R = pd.DataFrame(rows).merge(tm[["match_id", "def_team", "DRF", "DRF_opt", "DRF_car", "shots_conceded", "danger_z_mean", "Xhat_mean"]],
                             on=["match_id", "def_team"])

# check: does the running measured on the tracking resemble the season's?
Rt = R.groupby("def_team")[["m_min", "high_int_m_min", "sprint_m_min"]].mean().join(S, rsuffix="_season", how="inner")
print(f"\ncheck: tracking (20 matches) vs season aggregates, {len(Rt)} teams:",
      {m: round(stats.spearmanr(Rt[m], Rt[m + "_season"])[0], 2) for m in ["m_min", "high_int_m_min", "sprint_m_min"]})

print(f"\nLEVEL 2 - our matches, {len(R)} team-matches")
cols = ["m_min", "high_int_m_min", "sprint_m_min", "high_int_towards_ball", "high_int_towards_goal", "high_int_other",
        "share_high_int_towards_ball", "share_high_int_towards_goal"]
print(R[cols].describe().loc[["mean", "std"]].round(2).to_string())
z = lambda s: (s - s.mean()) / s.std()
Rz = R.copy()
for c in cols + ["DRF", "DRF_opt", "DRF_car", "danger_z_mean"]:
    Rz[c] = z(R[c])
rng = np.random.default_rng(1); ms = R.match_id.unique()
out = []
for c in cols:
    row = {"run": c, "corr. with load": round(stats.spearmanr(R[c], R.danger_z_mean)[0], 2)}
    for d in ["DRF", "DRF_opt", "DRF_car"]:
        rho, p = stats.spearmanr(R[c], R[d])
        b = smf.ols(f"{d} ~ {c} + danger_z_mean", Rz).fit().params[c]
        bs = []
        for _ in range(2000):
            s = pd.concat([Rz[Rz.match_id == m] for m in rng.choice(ms, len(ms))])
            bs.append(smf.ols(f"{d} ~ {c} + danger_z_mean", s).fit().params[c])
        lo, hi_ = np.percentile(bs, [2.5, 97.5])
        row[f"{d}: rho (p)"] = f"{rho:+.2f} ({p:.3f})"
        row[f"{d}: beta|load [CI]"] = f"{b:+.2f} [{lo:+.2f},{hi_:+.2f}]"
    out.append(row)
pd.set_option("display.width", 260)
print(pd.DataFrame(out).to_string(index=False))
R.to_csv("/home/claude/seasonal/running_team_match.csv", index=False)
