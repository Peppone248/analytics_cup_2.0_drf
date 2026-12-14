"""Multiple-testing correction (Holm) for the exploratory analyses of 25 November.

Holm controls the probability of at least one false positive in the family (FWER) without
assuming independence between the tests. It is applied family by family:
  F1  season: 4 running measures x 4 outcomes (DRF, DRF_opt, DRF_car, shots conceded), Spearman, n = 13
  F2  our matches: 8 running measures x 3 channels, coefficient at equal load,
      errors clustered by match (OLS cluster), n = 40
  F3  representativeness: 12 measures, Spearman 20 matches vs season, n = 13
"""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.multitest import multipletests

DATA = "/mnt/user-data/uploads/opendata/data"
league = pd.read_csv("/home/claude/run_ground/team_league_table.csv")
ph = pd.read_csv(f"{DATA}/aggregates/aus1league_physicalaggregates_20242025.csv")
pm = lambda g, c: g[c].sum() / g["minutes_full_otip"].sum()
S = ph.groupby("team_id").apply(lambda g: pd.Series({
    "m_min": pm(g, "total_distance_full_otip"), "high_int_m_min": pm(g, "hsr_distance_full_otip"),
    "sprint_m_min": pm(g, "sprint_distance_full_otip"),
    "accel_decel_min": (g.highaccel_count_full_otip.sum() + g.highdecel_count_full_otip.sum()) / g.minutes_full_otip.sum()}),
    include_groups=False)
L = league.set_index("def_team").join(S, how="inner")


def holm(df, name):
    df = df.copy()
    df["p_holm"] = multipletests(df.p, method="holm")[1]
    df["holds"] = np.where(df.p_holm < 0.05, "yes", "no")
    print(f"\n{name}: {len(df)} tests, hold after Holm: {int((df.p_holm < 0.05).sum())}")
    print(df.round(4).to_string(index=False))
    return df


rows = []
for m in S.columns:
    for d in ["DRF", "DRF_opt", "DRF_car", "shots_conceded"]:
        r, p = stats.spearmanr(L[m], L[d]); rows.append(dict(run=m, outcome=d, rho=r, p=p))
f1 = holm(pd.DataFrame(rows), "F1 season (13 teams)")

R = pd.read_csv("/home/claude/seasonal/running_team_match.csv")
cols = ["m_min", "high_int_m_min", "sprint_m_min", "high_int_towards_ball", "high_int_towards_goal", "high_int_other",
        "share_high_int_towards_ball", "share_high_int_towards_goal"]
z = lambda s: (s - s.mean()) / s.std()
Rz = R.copy()
for c in cols + ["DRF", "DRF_opt", "DRF_car", "danger_z_mean"]:
    Rz[c] = z(R[c])
rows = []
for c in cols:
    for d in ["DRF", "DRF_opt", "DRF_car"]:
        m = smf.ols(f"{d} ~ {c} + danger_z_mean", Rz).fit(cov_type="cluster", cov_kwds={"groups": Rz.match_id})
        rows.append(dict(run=c, outcome=d, beta=m.params[c], p=m.pvalues[c]))
f2 = holm(pd.DataFrame(rows), "F2 our matches (40 team-matches, at equal load)")

rep = pd.read_csv("/home/claude/seasonal/representativeness.csv", index_col=0)
ms = [c[:-3] for c in rep.columns if c.endswith("_20")]
rows = [dict(measure=m, rho=stats.spearmanr(rep[m + "_20"], rep[m + "_season"])[0],
             p=stats.spearmanr(rep[m + "_20"], rep[m + "_season"])[1]) for m in ms]
f3 = holm(pd.DataFrame(rows), "F3 representativeness (13 teams)")
pd.concat([f1.assign(family="F1"), f2.assign(family="F2"), f3.assign(family="F3")]).to_csv(
    "/home/claude/seasonal/multiple_testing.csv", index=False)
