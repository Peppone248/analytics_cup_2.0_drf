"""Within-match ranking: episodes and teams.

Two levels, both computed **inside each match** (and then also reported at league
scale). The assessment is collective: the framework measures a defence that responds
badly, not a single defender who errs (individual ranking was removed in v0.3).

1. **episodes**: every attack suffered has a danger rank (z-score) and a response rank
   (mean R over the window). "Critical episodes" are dangerous attacks (z > 1) defended
   worse than expected (R < 0): they are the candidates for the video.
2. **teams**: DRF score = mean of R weighted by Phi(z), so the defence counts for more
   when the attack it faces is dangerous. The two teams of every match are ranked.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def add_def_team(ev: pd.DataFrame, frames: pd.DataFrame) -> pd.DataFrame:
    teams = frames.groupby("match_id")["att_team"].unique()
    def other(row):
        ts = teams.get(row.match_id, [])
        o = [t for t in ts if t != row.team_id]
        return o[0] if o else -1
    ev = ev.copy()
    ev["def_team"] = ev.apply(other, axis=1)
    return ev


def episode_ranking(ev: pd.DataFrame) -> pd.DataFrame:
    ev = ev.copy()
    g = ev.groupby(["match_id", "def_team"])
    ev["rank_danger_in_match"] = g["danger_z"].rank(ascending=False, method="first").astype(int)
    ev["rank_response_in_match"] = g["R_win"].rank(ascending=True, method="first")  # 1 = worst
    ev["critical"] = (ev["danger_z"] > 1.0) & (ev["R_win"] < 0)
    ev["danger_x_response"] = ev["danger_w"] * ev["R_win"]
    return ev


def team_match_scores(ev: pd.DataFrame, frames: pd.DataFrame, names: dict | None = None) -> pd.DataFrame:
    fr = frames.groupby(["match_id", "def_team"]).agg(
        frames=("X", "size"), X_mean=("X", "mean"), Xhat_mean=("Xhat", "mean"),
        R_frame_mean=("R", "mean"),
    )
    e = ev.dropna(subset=["R_win"])
    def agg(d):
        w = d["danger_w"].to_numpy()
        r = d["R_win"].to_numpy()
        return pd.Series({
            "n_attacks": len(d),
            "n_dangerous": int((d["danger_z"] > 1).sum()),
            "danger_z_mean": d["danger_z"].mean(),
            "DRF": float((w * r).sum() / max(w.sum(), 1e-9)),
            # channels: options covered (avoids shots) and pressure on the carrier (wins the ball)
            "DRF_opt": float((w * d["R_opt_win"]).sum() / max(w.sum(), 1e-9)) if "R_opt_win" in d else np.nan,
            "DRF_car": float((w * d["R_car_win"]).sum() / max(w.sum(), 1e-9)) if "R_car_win" in d else np.nan,
            "DRF_dangerous": float(r[d["danger_z"].to_numpy() > 1].mean()) if (d["danger_z"] > 1).any() else np.nan,
            "share_dangerous_contained": float((r[d["danger_z"].to_numpy() > 1] > 0).mean())
            if (d["danger_z"] > 1).any() else np.nan,
            "n_critical": int(d["critical"].sum()) if "critical" in d else np.nan,
            "shots_conceded": int(((d["event_type"] == "player_possession") & (d["end_type"] == "shot")).sum()),
        })
    ag = e.groupby(["match_id", "def_team"]).apply(agg, include_groups=False)
    out = fr.join(ag).reset_index()
    out["rank_in_match"] = out.groupby("match_id")["DRF"].rank(ascending=False).astype(int)
    out["DRF_z_league"] = (out["DRF"] - out["DRF"].mean()) / out["DRF"].std()
    if names:
        out.insert(2, "team", out["def_team"].map(names))
    return out.sort_values(["match_id", "rank_in_match"]).reset_index(drop=True)


def team_league_table(team_match: pd.DataFrame) -> pd.DataFrame:
    g = team_match.groupby(["def_team"] + (["team"] if "team" in team_match else []))
    t = g.agg(
        matches=("match_id", "nunique"), attacks=("n_attacks", "sum"),
        DRF=("DRF", "mean"), DRF_sd=("DRF", "std"), R_frame=("R_frame_mean", "mean"),
        DRF_opt=("DRF_opt", "mean"), DRF_car=("DRF_car", "mean"),
        shots_conceded=("shots_conceded", "mean"),
        X=("X_mean", "mean"), Xhat=("Xhat_mean", "mean"),
        share_dangerous_contained=("share_dangerous_contained", "mean"),
        wins_in_match=("rank_in_match", lambda s: int((s == 1).sum())),
    ).reset_index()
    # empirical-Bayes shrinkage towards the mean according to the number of matches
    between = max(t["DRF"].var() - (t["DRF_sd"].pow(2).fillna(t["DRF_sd"].pow(2).mean()) / t["matches"]).mean(), 1e-12)
    within = t["DRF_sd"].pow(2).fillna(t["DRF_sd"].pow(2).mean())
    k = between / (between + within / t["matches"])
    t["DRF_shrunk"] = t["DRF"].mean() + k * (t["DRF"] - t["DRF"].mean())
    t["shrink_k"] = k
    return t.sort_values("DRF_shrunk", ascending=False).reset_index(drop=True)

