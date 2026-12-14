"""Validation of the geometry against the real outcome of passes (successful AND failed).

For every observed pass (aerial_diagnostics.py -> aerial_passes.csv) the frame
just before the kick is taken and the predicted coverage of the declared target
(player_targeted_id) is read in three versions:

    C_ground = drsframe v0.2 (ground only)
    C_new    = min(C_ground, C_aerial)       (cfg.aerial = True)
    C_type   = C_ground if the pass started low, C_aerial if it started high
               (uses the type observed from z: for validation only, never inside X(t))

Outcome: the defence touches the ball first (next possession of the defending team).
Metrics: AUROC for all passes, for ground passes and for aerial passes; per-match bootstrap CI.
"""
from __future__ import annotations

import argparse
import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import drsframe.geometry as G
from drsframe.config import Config
from drsframe.io import load_match

T_FIELDS = None


def full_state_without_coverage(md):
    """Full FrameState (orientation, velocities, slots) without coverage or marking."""
    cov, mark = G._coverage_chunk, G._marking
    G._coverage_chunk = lambda *a, **k: None
    G._marking = lambda *a, **k: None
    try:
        return G.build_frame_state(md, Config())
    finally:
        G._coverage_chunk, G._marking = cov, mark


def substate(st, rows):
    kw = {}
    for f in dataclasses.fields(st):
        v = getattr(st, f.name)
        kw[f.name] = v[rows].copy() if isinstance(v, np.ndarray) and v.shape[:1] == (st.n,) else v
    return G.FrameState(**kw)


def coverage(st, cfg):
    s = substate(st, np.arange(st.n))
    G._coverage_chunk(s, slice(0, s.n), cfg)
    return s.cover.copy(), s.air_mode.copy()


def coverage_air_only(st, cfg):
    """C_aerial alone (same formula as geometry.py, without the min with the ground version)."""
    A, Av, D, Dv = st.A, st.Av, st.D, st.Dv
    b = st.ball[:, :2]
    L, W = st.pitch_length, st.pitch_width
    dist_b = np.linalg.norm(A - b[:, None, :], axis=-1)
    Q = A + Av * np.minimum(cfg.air_time_intercept + cfg.air_time_per_m * dist_b, cfg.air_proj_cap)[..., None]
    Q[..., 0] = np.clip(Q[..., 0], -L / 2, L / 2)
    Q[..., 1] = np.clip(Q[..., 1], -W / 2, W / 2)
    dq = np.linalg.norm(Q - b[:, None, :], axis=-1)
    Dz = np.where(np.isnan(D), 1e4, D)
    tdef = G.time_to_point(Dz, Dv, np.nan_to_num(Q, nan=1e4), cfg)
    p = G.logistic_time((cfg.air_time_intercept + cfg.air_time_per_m * dq)[..., None]
                        + cfg.reception_slack - tdef, cfg.sigma)
    p[np.isnan(D[..., 0])[:, None, :].repeat(G.NSLOT, axis=1)] = 0
    return 1 - np.prod(1 - np.clip(p, 0, 0.999), axis=2)


def process(root, mid, passes):
    md = load_match(root, mid)
    st = full_state_without_coverage(md)
    ev = md.events.set_index("event_id")
    pos = {f: i for i, f in enumerate(st.frame)}
    rows, tslots, keep = [], [], []
    for r in passes.itertuples():
        i = pos.get(r.frame_kick - 1, pos.get(r.frame_kick))
        if i is None or st.att_team[i] != r.team_id:
            continue
        tid = ev.at[r.event_id, "player_targeted_id"]
        hit = np.where(st.Aid[i] == tid)[0]
        if len(hit) == 0 or hit[0] == st.carrier[i]:
            continue
        rows.append(i); tslots.append(hit[0]); keep.append(r.Index)
    if not rows:
        return pd.DataFrame()
    sub = substate(st, np.array(rows))
    k = np.arange(len(rows)); ts = np.array(tslots)
    c_ground, _ = coverage(sub, Config(aerial=False))
    c_new, air = coverage(sub, Config(aerial=True))
    c_air = coverage_air_only(sub, Config())
    out = passes.loc[keep].copy()
    out["C_ground"] = c_ground[k, ts]
    out["C_new"] = c_new[k, ts]
    out["C_aerial"] = c_air[k, ts]
    out["air_mode"] = air[k, ts]
    # share of options (all teammates, not only the target) that switch to the aerial delivery
    valid = (sub.Aid >= 0) & ~sub.Agk
    valid[k, np.clip(sub.carrier, 0, 10)] &= sub.carrier < 0
    out["share_options_air"] = (air & valid).sum(1) / np.maximum(valid.sum(1), 1)
    return out


def auc_ci(df, col, y="def_first", n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    ms = df.match_id.unique()
    g = {m: d for m, d in df.groupby("match_id")}
    base = roc_auc_score(df[y], df[col])
    bs = []
    for _ in range(n_boot):
        s = pd.concat([g[m] for m in rng.choice(ms, len(ms))])
        if s[y].nunique() == 2:
            bs.append(roc_auc_score(s[y], s[col]))
    return base, np.percentile(bs, [2.5, 97.5])


def diff_ci(df, a, b, y="def_first", n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    ms = df.match_id.unique()
    g = {m: d for m, d in df.groupby("match_id")}
    bs = []
    for _ in range(n_boot):
        s = pd.concat([g[m] for m in rng.choice(ms, len(ms))])
        if s[y].nunique() == 2:
            bs.append(roc_auc_score(s[y], s[b]) - roc_auc_score(s[y], s[a]))
    return roc_auc_score(df[y], df[b]) - roc_auc_score(df[y], df[a]), np.percentile(bs, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--passes", required=True, help="aerial_passes.csv")
    ap.add_argument("--out", default="aerial_coverage_validation.csv")
    a = ap.parse_args()
    P = pd.read_csv(a.passes)
    P = P[~P.uncertain]
    parts = []
    for mid, g in P.groupby("match_id"):
        parts.append(process(a.data, mid, g)); print("match", mid, len(parts[-1]), flush=True)
    df = pd.concat(parts, ignore_index=True)
    df["C_type"] = np.where(df.aerial, df.C_aerial, df.C_ground)
    df["def_first"] = df.def_first.astype(int)
    df.to_csv(a.out, index=False)
    report(df)


def report(df):
    print(f"\nvalidated passes: {len(df)} (aerial {df.aerial.sum()}), matches {df.match_id.nunique()}")
    print(f"targets switched to the aerial delivery: all {df.air_mode.mean():.1%} | "
          f"ground {df[~df.aerial].air_mode.mean():.1%} | aerial {df[df.aerial].air_mode.mean():.1%}")
    print(f"options (all teammates) switched to the aerial delivery: {df.share_options_air.mean():.1%}")
    print("\nthe defence touches first:", df.groupby("aerial").def_first.mean().round(3).to_dict())
    for name, s in [("all", df), ("ground", df[~df.aerial]), ("aerial", df[df.aerial])]:
        print(f"\n[{name}] n={len(s)}")
        for col in ["C_ground", "C_new", "C_type"]:
            auc, ci = auc_ci(s, col)
            print(f"   AUROC {col:8s} {auc:.3f}  CI [{ci[0]:.3f}, {ci[1]:.3f}]   mean C {s[col].mean():.2f}")
        for b in ["C_new", "C_type"]:
            d, ci = diff_ci(s, "C_ground", b)
            print(f"   delta {b} - C_ground: {d:+.3f}  CI [{ci[0]:+.3f}, {ci[1]:+.3f}]")


if __name__ == "__main__":
    main()
