"""Load axis: how much threat a defence had to deal with.

Load = mean danger of the attacks suffered (`danger_z_mean` from `rank.team_match_scores`):
the mean z-score of danger, computed per attack type (SkillCorner EPV for possessions,
xThreat for runs). Everything is computed inside drsframe, with no external source.

Load is NOT defensive quality: it says what the defence was asked to handle. The response
(DRF, and DRF_opt for the figure) says how it handled it.
"""
from __future__ import annotations

import pandas as pd

LOAD_SOURCE = "mean danger of attacks suffered (z)"


def add_load(team_match: pd.DataFrame) -> pd.DataFrame:
    """Add `load` and `load_source` to the team-match table."""
    tm = team_match.copy()
    tm["load"] = tm["danger_z_mean"]
    tm["load_source"] = LOAD_SOURCE
    return tm


def team_axes(tm: pd.DataFrame) -> pd.DataFrame:
    """One row per team: load, response, shots conceded per match."""
    cols = {"load": "mean", "DRF": "mean", "DRF_opt": "mean", "DRF_car": "mean",
            "shots_conceded": "mean", "match_id": "nunique"}
    cols = {k: v for k, v in cols.items() if k in tm}
    keys = ["def_team"] + (["team"] if "team" in tm else [])
    return tm.groupby(keys).agg(cols).rename(columns={"match_id": "matches"}).reset_index()
