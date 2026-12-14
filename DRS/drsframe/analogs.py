"""Best observed response: how other teams defended the same attack.

For every attack suffered, the league is searched for *analogue* attacks:
- same event type and, for runs, same subtype;
- similar attacking configuration at the start of the event: the same attack-only features
  used for X̂ (ball, attacker positions and velocities), plus the starting position of
  the player at the centre of the event;
- same expected load: the analogue's X̂ within a factor `xhat_ratio` of the event's
  (the model considers them equally threatening);
- different match and different defending team (no comparison with themselves).

Among the analogues the "best response" is the one with the highest R over the event
window, i.e. the lowest exposure conceded relative to expectation. The choice is made on R,
never on outcome: picking the analogue that did not concede a shot would be cherry-picking.

With fewer than `min_support` analogues the answer is "no reference": the system does not
invent a comparison the data cannot support.

This is not a causal estimate. It is a comparison between similar observed situations, the
way a staff reviewing video does it: "who defended this same situation better, and how".
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from .expected import context_matrix

ANALOG_COLS = ["analog_n", "analog_best_event_id", "analog_best_match_id", "analog_best_def_team",
               "analog_best_frame_start", "analog_best_frame_end", "analog_best_R", "analog_best_X",
               "analog_best_dist", "analog_median_R", "analog_median_X", "analog_shot_rate",
               "regret", "R_vs_analogs"]


def context_at_start(attacks: pd.DataFrame, frames: pd.DataFrame) -> pd.DataFrame:
    """Attack context at the start frame of every event (last valid frame <= start)."""
    ctx_cols = [c for c in frames.columns if c.startswith("c_")] + ["Xhat"]
    f = frames[["match_id", "frame"] + ctx_cols].sort_values("frame")
    a = attacks[["match_id", "event_id", "frame_start"]].sort_values("frame_start")
    m = pd.merge_asof(a, f, left_on="frame_start", right_on="frame", by="match_id",
                      direction="backward", tolerance=20)
    return m.drop(columns=["frame"])


def find_analogs(attacks: pd.DataFrame, frames: pd.DataFrame, k: int = 60, xhat_ratio: float = 1.5,
                 min_support: int = 5, max_dist_q: float = 0.5) -> pd.DataFrame:
    """Add the ANALOG_COLS columns to `attacks`.

    max_dist_q: a neighbour counts as an analogue if its standardised distance is below the
    `max_dist_q` quantile of the distances to the 10th eligible neighbour over the whole event type.
    """
    a = attacks.reset_index(drop=True).copy()
    ctx = context_at_start(a, frames)
    a = a.merge(ctx, on=["match_id", "event_id", "frame_start"], how="left")
    neigh_lists = {}
    for et in a["event_type"].unique():
        sel = a.index[(a["event_type"] == et) & a["Xhat"].notna() & a["R_win"].notna()]
        d = a.loc[sel]
        groups = d["event_subtype"].fillna("_") if et == "off_ball_run" else pd.Series("_", index=d.index)
        for _, idx in d.groupby(groups).groups.items():
            g = a.loc[idx]
            if len(g) < min_support + 1:
                continue
            C = context_matrix(g, use_phase=False)
            C["p_x"] = g["x_start"].astype(float)
            C["p_y"] = g["y_start"].astype(float)
            Z = StandardScaler().fit_transform(C.fillna(C.median()))
            kk = min(k, len(g) - 1)
            dist, nn = NearestNeighbors(n_neighbors=kk + 1).fit(Z).kneighbors(Z)
            dist, nn = dist[:, 1:], nn[:, 1:]
            mid = g["match_id"].to_numpy()
            dteam = g["def_team"].to_numpy()
            lx = np.log(g["Xhat"].to_numpy() + 1e-5)
            ok = ((mid[nn] != mid[:, None]) & (dteam[nn] != dteam[:, None])
                  & (np.abs(lx[nn] - lx[:, None]) <= np.log(xhat_ratio)))
            # distance threshold: quantile of the distances to the 10th eligible neighbour
            d10 = np.array([row[o][min(9, o.sum() - 1)] if o.any() else np.nan for row, o in zip(dist, ok)])
            thr = np.nanquantile(d10, max_dist_q)
            ok &= dist <= thr
            for i, gi in enumerate(g.index):
                neigh_lists[gi] = g.index[nn[i][ok[i]]].to_numpy()
    R = a["R_win"].to_numpy(float)
    X = a["X_win"].to_numpy(float)
    shot = a["lead_to_shot"].astype(float).to_numpy()
    rows = {}
    for gi, nb in neigh_lists.items():
        n = len(nb)
        r = {"analog_n": n}
        if n >= min_support:
            best = nb[np.nanargmax(R[nb])]
            r.update(
                analog_best_event_id=a.at[best, "event_id"], analog_best_match_id=a.at[best, "match_id"],
                analog_best_def_team=a.at[best, "def_team"], analog_best_frame_start=a.at[best, "frame_start"],
                analog_best_frame_end=a.at[best, "frame_end"], analog_best_R=R[best], analog_best_X=X[best],
                analog_median_R=np.nanmedian(R[nb]), analog_median_X=np.nanmedian(X[nb]),
                analog_shot_rate=np.nanmean(shot[nb]),
                regret=X[gi] - X[best],                       # extra exposure conceded compared with the best
                R_vs_analogs=np.nanmedian(X[nb]) - X[gi],     # >0 better than the typical analogue
            )
        rows[gi] = r
    out = pd.DataFrame.from_dict(rows, orient="index").reindex(a.index)
    for c in ANALOG_COLS:
        if c not in out:
            out[c] = np.nan
    out["analog_n"] = out["analog_n"].fillna(0).astype(int)
    out["has_reference"] = out["analog_n"] >= min_support
    base = attacks.reset_index(drop=True)
    return pd.concat([base, out[ANALOG_COLS + ["has_reference"]]], axis=1)


def support_table(attacks: pd.DataFrame) -> pd.DataFrame:
    a = attacks.copy()
    a["critical"] = a["critical"].astype(bool)
    rows = []
    for (et, crit), d in a.groupby(["event_type", "critical"]):
        rows.append(dict(event_type=et, critical=crit, n=len(d),
                         share_with_reference=d["has_reference"].mean(),
                         median_analogs=d["analog_n"].median()))
    return pd.DataFrame(rows)
