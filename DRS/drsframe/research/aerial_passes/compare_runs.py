"""Compare drsframe ground only (aerial=False) against min(ground, aerial) (aerial=True).

1. global validations of the pipeline (same tables as the CHANGELOG);
2. targeted test on the weak point: per run subtype, how well the runner's freedom measured
   by drsframe (att_open_max in the window) predicts targeted / received (AUROC), with a per-match
   bootstrap CI; and the effect of the response on the shot (OR per SD of R_pre).
"""
import sys
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.metrics import roc_auc_score

G, A = sys.argv[1], sys.argv[2]   # folders of the two runs
pd.set_option("display.width", 200)


def show(name):
    print(f"\n=== {name}")
    g = pd.read_csv(f"{G}/validation_{name}.csv", index_col=0)
    a = pd.read_csv(f"{A}/validation_{name}.csv", index_col=0)
    num = [c for c in g.columns if g[c].dtype.kind in "fi"]
    key = [c for c in g.columns if c not in num]
    out = g[key].copy()
    for c in num:
        out[c + "_ground"] = g[c].round(3)
        out[c + "_aerial"] = a[c].round(3)
    print(out.to_string(index=False))


for n in ["response", "channels", "lomo", "split_half", "analogs", "analog_support", "runs_open"]:
    try:
        show(n)
    except FileNotFoundError:
        pass

ag = pd.read_csv(f"{G}/attacks_ranked.csv", low_memory=False)
aa = pd.read_csv(f"{A}/attacks_ranked.csv", low_memory=False)
cols = ["event_id", "match_id", "event_type", "event_subtype", "targeted", "received", "lead_to_shot",
        "danger_z", "att_open_max", "att_open_start", "R_pre", "R_win"]
m = ag[cols].merge(aa[["match_id", "event_id", "att_open_max", "att_open_start", "R_pre", "R_win"]],
                   on=["match_id", "event_id"], suffixes=("_ground", "_aerial"))
assert len(m) == len(ag) == len(aa), (len(m), len(ag), len(aa))
runs = m[m.event_type == "off_ball_run"].copy()
for c in ["targeted", "received", "lead_to_shot"]:
    runs[c] = runs[c].astype(str).str.lower().eq("true").astype(int)


def auc_boot(s, y, col, n=500, seed=0):
    rng = np.random.default_rng(seed)
    ms = s.match_id.unique(); g = {k: d for k, d in s.groupby("match_id")}
    bs = []
    for _ in range(n):
        b = pd.concat([g[k] for k in rng.choice(ms, len(ms))])
        if b[y].nunique() == 2:
            bs.append(roc_auc_score(b[y], b[col + "_aerial"]) - roc_auc_score(b[y], b[col + "_ground"]))
    return np.percentile(bs, [2.5, 97.5])


print("\n=== Runner freedom (att_open_max) -> targeted / received, per subtype")
groups = [("behind", ["behind"]), ("cross_receiver", ["cross_receiver"]),
          ("run_ahead_of_the_ball", ["run_ahead_of_the_ball"]),
          ("deep (behind + cross + run_ahead)", ["behind", "cross_receiver", "run_ahead_of_the_ball"]),
          ("build-up (coming_short + dropping_off)", ["coming_short", "dropping_off"]),
          ("all", None)]
rows = []
for name, sub in groups:
    s = runs if sub is None else runs[runs.event_subtype.isin(sub)]
    s = s.dropna(subset=["att_open_max_ground", "att_open_max_aerial"])
    for y in ["targeted", "received"]:
        a0 = roc_auc_score(s[y], s.att_open_max_ground); a1 = roc_auc_score(s[y], s.att_open_max_aerial)
        ci = auc_boot(s, y, "att_open_max")
        rows.append(dict(group=name, outcome=y, n=len(s), auc_ground=round(a0, 3), auc_aerial=round(a1, 3),
                         delta=round(a1 - a0, 3), ci=f"[{ci[0]:+.3f}, {ci[1]:+.3f}]",
                         open_mean_ground=round(s.att_open_max_ground.mean(), 2),
                         open_mean_aerial=round(s.att_open_max_aerial.mean(), 2)))
print(pd.DataFrame(rows).to_string(index=False))

print("\n=== Response before the run -> shot, per group (OR per +1 SD of R_pre, at equal danger)")
for name, sub in groups:
    s = runs if sub is None else runs[runs.event_subtype.isin(sub)]
    out = []
    for v in ["ground", "aerial"]:
        d = s.dropna(subset=[f"R_pre_{v}", "danger_z"]).copy()
        d["r"] = d[f"R_pre_{v}"] / d[f"R_pre_{v}"].std()
        f = smf.logit("lead_to_shot ~ danger_z + r", d).fit(disp=0, cov_type="cluster",
                                                             cov_kwds={"groups": d.match_id})
        out.append(f"{v}: OR {np.exp(f.params.r):.3f} (p {f.pvalues.r:.3g})")
    print(f"{name:45s} n={len(s):5d}  " + "  |  ".join(out))
