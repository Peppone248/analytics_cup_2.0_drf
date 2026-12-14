"""Estimate the geometry parameters on a grid, with nested per-match selection.

Why a grid: the likelihood surface has several local minima (maximum over the line points,
thresholds) and numerical-gradient optimisation ended in solutions worse than the
starting values. The grid covers the physically plausible space and shows how flat it is.

Model for the outcome (defence touches first):  logit P = alpha + beta * logit C(theta),
alpha, beta estimated for every theta (maximum likelihood, unpenalised logistic).

Selection: GroupKFold 5 by match. In every fold theta* = argmax likelihood on the training set
(16 matches); evaluation on the 4 held out with the link estimated on the training set.
Same scheme for the race variant on aerial passes (duel on a grid, ground theta fixed).
"""
import itertools, json, sys
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
import fast_cover as F

EPS = 1e-4
DATA = "/mnt/user-data/uploads/opendata/data/matches"


def lgt(c):
    c = np.clip(c, EPS, 1 - EPS); return np.log(c / (1 - c))


def link_fit(c, y):
    return LogisticRegression(C=1e6, max_iter=1000).fit(lgt(c)[:, None], y)


def ll(y, p):
    p = np.clip(p, EPS, 1 - EPS); return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def nested(C, y, groups, keys):
    """C: (n_comb, n). Return out-of-sample predictions (raw and linked) and the chosen combinations."""
    raw = np.full(len(y), np.nan); cal = np.full(len(y), np.nan); chosen = []
    for tr, te in GroupKFold(5).split(y, y, groups):
        scores = []
        for i in range(len(C)):
            lr = link_fit(C[i, tr], y[tr]); scores.append(ll(y[tr], lr.predict_proba(lgt(C[i, tr])[:, None])[:, 1]))
        b = int(np.argmin(scores)); chosen.append(keys[b])
        lr = link_fit(C[b, tr], y[tr])
        raw[te] = C[b, te]; cal[te] = lr.predict_proba(lgt(C[b, te])[:, None])[:, 1]
    return raw, cal, chosen


def oof_fixed(c, y, groups):
    cal = np.full(len(y), np.nan)
    for tr, te in GroupKFold(5).split(y, y, groups):
        cal[te] = link_fit(c[tr], y[tr]).predict_proba(lgt(c[te])[:, None])[:, 1]
    return cal


def main():
    pitch = {}
    z0 = np.load("/home/claude/aerial/pass_states.npz")
    for m in np.unique(z0["match_id"]):
        j = json.load(open(f"{DATA}/{m}/{m}_match.json"))
        pitch[m] = (float(j.get("pitch_length") or 105), float(j.get("pitch_width") or 68))
    S, z = F.load("/home/claude/aerial/pass_states.npz", pitch)
    y = z["y"].astype(float); aer = z["aerial"]; mid = z["match_id"]
    g = ~aer
    Sg, yg, mg = F.subset(S, g), y[g], mid[g]
    Sa, ya, ma = F.subset(S, aer), y[aer], mid[aer]

    # ball measured on the tracking (median regressions)
    base = dict(F.LITERATURE, kick=0.487, v_ball=16.07, air_a=0.839, air_b=0.0457)
    lit = dict(F.LITERATURE)

    grid = dict(t_r=[0.3, 0.5, 0.7, 0.9], v_max=[5.0, 6.0, 7.0, 7.7, 8.5],
                sigma=[0.3, 0.45, 0.6, 0.9], slack=[-0.5, 0.0, 0.5])
    if len(sys.argv) > 1:   # grid passed on the command line (JSON), to widen it beyond the edges
        grid = json.loads(sys.argv[1])
    keys = [dict(zip(grid, v)) for v in itertools.product(*grid.values())]
    fixed = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
    base.update(fixed)
    print("parametri fissi:", fixed)
    Cg = np.stack([F.cover(Sg, dict(base, **k), "ground") for k in keys])
    print(f"ground grid: {len(keys)} combinations x {len(yg)} passes", flush=True)

    # full surface (all data) for identifiability
    surf = []
    for k, c in zip(keys, Cg):
        lr = link_fit(c, yg)
        surf.append(dict(**k, loglik=-ll(yg, lr.predict_proba(lgt(c)[:, None])[:, 1]) * len(yg),
                         auroc=roc_auc_score(yg, c)))
    surf = pd.DataFrame(surf); surf["dev"] = 2 * (surf.loglik.max() - surf.loglik)
    surf.to_csv("/home/claude/aerial/grid_surface.csv", index=False)
    best = surf.sort_values("loglik", ascending=False)
    print("\nbest 10 combinations (all data):\n", best.head(10).round(4).to_string(index=False))
    print("\nprofile (best log-likelihood per value, the others free on the grid):")
    for p in grid:
        pr = surf.groupby(p).agg(dev=("dev", "min"), auroc=("auroc", "max")).round(3)
        print(f"  {p}: " + "  ".join(f"{i}: dev {r.dev:.1f}" for i, r in pr.iterrows()))
    c_litm = F.cover(Sg, dict(base, t_r=0.7, v_max=7.0, sigma=0.45, slack=0.5), "ground")
    print("\nliterature with measured ball: AUROC", round(roc_auc_score(yg, c_litm), 4))

    # nested selection
    raw_g, cal_g, chosen_g = nested(Cg, yg, mg, keys)
    c_lit = F.cover(Sg, lit, "ground")
    cal_lit = oof_fixed(c_lit, yg, mg)
    print("\nchoices per fold (ground):"); [print("  ", c) for c in chosen_g]
    print(f"\n[ground, out of sample] literature AUROC {roc_auc_score(yg, c_lit):.3f} log-loss {ll(yg, cal_lit):.4f}"
          f" | estimated AUROC {roc_auc_score(yg, raw_g):.3f} log-loss {ll(yg, cal_g):.4f}")

    th = dict(base, **best.iloc[0][list(grid)].to_dict())

    # aerial passes: v1 (literature) against race with duel on a grid, estimated ground theta
    duels = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]
    dk = [dict(duel=d) for d in duels]
    Ca = np.stack([F.cover(Sa, dict(th, duel=d), "air_race") for d in duels])
    raw_a, cal_a, chosen_a = nested(Ca, ya, ma, dk)
    rows = []
    for name, c in [("v0.2 ground (literature)", F.cover(Sa, lit, "ground")),
                    ("aerial v1 (literature)", F.cover(Sa, lit, "air_v1")),
                    ("ground, estimated parameters", F.cover(Sa, th, "ground")),
                    ("aerial v1, estimated parameters", F.cover(Sa, th, "air_v1"))]:
        rows.append(dict(version=name, auroc=roc_auc_score(ya, c), logloss=ll(ya, oof_fixed(c, ya, ma)), C_mean=c.mean()))
    rows.append(dict(version="race, estimated parameters", auroc=roc_auc_score(ya, raw_a), logloss=ll(ya, cal_a), C_mean=raw_a.mean()))
    print("\n[aerial, out of sample] duel chosen per fold:", [c["duel"] for c in chosen_a])
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    sa = []
    for d, c in zip(duels, Ca):
        lr = link_fit(c, ya); sa.append(dict(duel=d, dev=0.0, loglik=-ll(ya, lr.predict_proba(lgt(c)[:, None])[:, 1]) * len(ya), auroc=roc_auc_score(ya, c), C_mean=c.mean()))
    sa = pd.DataFrame(sa); sa["dev"] = 2 * (sa.loglik.max() - sa.loglik)
    print("\nduel profile (all aerial passes):\n", sa.round(3).to_string(index=False))
    th["duel"] = float(sa.loc[sa.loglik.idxmax(), "duel"])

    json.dump(dict(params=th, literature=lit, chosen_ground=chosen_g, chosen_duel=[c["duel"] for c in chosen_a]),
              open("/home/claude/aerial/grid_params.json", "w"), indent=2)
    print("\nfinal parameters:", {k: th[k] for k in ["t_r", "v_max", "sigma", "slack", "kick", "v_ball", "air_a", "air_b", "duel"]})


if __name__ == "__main__":
    main()
