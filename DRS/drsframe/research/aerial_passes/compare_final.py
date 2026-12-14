"""Final comparison between four versions of drsframe, same environment.

  v0.2           literature parameters, ground only
  aerial v1      literature parameters, min(ground, aerial with margin)
  estimated      estimated parameters (acceleration), ground only
  estimated+race estimated parameters, min(ground, race)
"""
import sys
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.metrics import roc_auc_score

RUNS = dict(zip(["v0.2", "aerial v1", "estimated", "estimated+race"], sys.argv[1:5]))
pd.set_option("display.width", 220)


def val(run, name):
    return pd.read_csv(f"{run}/validation_{name}.csv", index_col=0)


rows = []
for lab, run in RUNS.items():
    r = val(run, "response"); c = val(run, "channels"); lo = val(run, "lomo"); sh = val(run, "split_half").set_index("metric")
    an = val(run, "analogs").set_index("event_type"); ro = val(run, "runs_open").set_index("outcome")
    pick = lambda d, w, e, col: float(d[(d.window == w) & (d.event_type == e)][col].iloc[0])
    ch = lambda e, o, col: float(c[(c.event_type == e) & (c.outcome == o)][col].iloc[0])
    lm = lambda t, col: int(lo[lo.test == t][col].iloc[0])
    rows.append({
        "version": lab,
        "run→shot OR R_pre": pick(r, "R_pre", "off_ball_run", "or_R_per_sd"),
        "p": pick(r, "R_pre", "off_ball_run", "p_R"),
        "possession→shot OR R_pre": pick(r, "R_pre", "player_possession", "or_R_per_sd"),
        "options→shot OR": ch("off_ball_run", "lead_to_shot", "or_opt"),
        "carrier→turnover OR": ch("player_possession", "loss", "or_car"),
        "LOMO run→shot (logloss)": lm("off_ball_run:lead_to_shot + R_pre", "improves_logloss"),
        "LOMO run→shot (AUROC)": lm("off_ball_run:lead_to_shot + R_pre", "improves_auroc"),
        "LOMO possession→shot": lm("player_possession:lead_to_shot + R_pre", "improves_auroc"),
        "LOMO turnover": lm("player_possession:loss + R_car_pre", "improves_auroc"),
        "split DRF": sh.loc["DRF", "median"], "split DRF_opt": sh.loc["DRF_opt", "median"],
        "split DRF_car": sh.loc["DRF_car", "median"],
        "open→received AUROC": ro.loc["received", "auroc_open_max"],
        "AIC runs R/analogues": f"{an.loc['off_ball_run', 'aic_R']:.0f}/{an.loc['off_ball_run', 'aic_analogs']:.0f}",
    })
print(pd.DataFrame(rows).set_index("version").T.to_string(float_format=lambda x: f"{x:.3f}"))

# targeted test: deep runs
A = {lab: pd.read_csv(f"{run}/attacks_ranked.csv", low_memory=False) for lab, run in RUNS.items()}
ref = A["v0.2"][["match_id", "event_id", "event_type", "event_subtype", "targeted", "received", "lead_to_shot", "danger_z"]]
for lab, a in A.items():
    ref = ref.merge(a[["match_id", "event_id", "att_open_max", "R_pre"]].rename(
        columns={"att_open_max": f"open_{lab}", "R_pre": f"R_{lab}"}), on=["match_id", "event_id"])
assert len(ref) == len(A["v0.2"])
runs = ref[ref.event_type == "off_ball_run"].copy()
for c in ["targeted", "received", "lead_to_shot"]:
    runs[c] = runs[c].astype(str).str.lower().eq("true").astype(int)

groups = [("behind", ["behind"]), ("cross_receiver", ["cross_receiver"]), ("run_ahead", ["run_ahead_of_the_ball"]),
          ("deep", ["behind", "cross_receiver", "run_ahead_of_the_ball"]),
          ("build-up", ["coming_short", "dropping_off"]), ("all", None)]


def boot_ci(s, y, a, b, n=400, seed=0):
    rng = np.random.default_rng(seed); ms = s.match_id.unique(); g = {k: d for k, d in s.groupby("match_id")}; out = []
    for _ in range(n):
        x = pd.concat([g[k] for k in rng.choice(ms, len(ms))])
        if x[y].nunique() == 2:
            out.append(roc_auc_score(x[y], x[b]) - roc_auc_score(x[y], x[a]))
    return np.percentile(out, [2.5, 97.5])


print("\nRunner freedom (att_open_max) -> received / served: AUROC and mean freedom")
rows = []
for name, sub in groups:
    s = runs if sub is None else runs[runs.event_subtype.isin(sub)]
    s = s.dropna(subset=[f"open_{l}" for l in RUNS])
    for y in ["targeted", "received"]:
        row = dict(group=name, outcome=y, n=len(s))
        for l in RUNS:
            row[f"AUROC {l}"] = round(roc_auc_score(s[y], s[f"open_{l}"]), 3)
        for l in RUNS:
            row[f"open {l}"] = round(s[f"open_{l}"].mean(), 2)
        ci = boot_ci(s, y, "open_v0.2", "open_estimated+race")
        row["Δ race−v0.2 [CI]"] = f"{row['AUROC estimated+race'] - row['AUROC v0.2']:+.3f} [{ci[0]:+.3f},{ci[1]:+.3f}]"
        rows.append(row)
print(pd.DataFrame(rows).to_string(index=False))

print("\nResponse before the run -> shot (OR per +1 SD, at equal danger)")
for name, sub in groups:
    s = runs if sub is None else runs[runs.event_subtype.isin(sub)]
    out = []
    for l in RUNS:
        d = s.dropna(subset=[f"R_{l}", "danger_z"]).copy(); d["r"] = d[f"R_{l}"] / d[f"R_{l}"].std()
        f = smf.logit("lead_to_shot ~ danger_z + r", d).fit(disp=0, cov_type="cluster", cov_kwds={"groups": d.match_id})
        out.append(f"{l}: {np.exp(f.params.r):.3f} (p {f.pvalues.r:.3f})")
    print(f"{name:13s} n={len(s):5d}  " + " | ".join(out))
