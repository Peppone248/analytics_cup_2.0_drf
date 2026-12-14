"""Load a SkillCorner open-data match into frame-by-frame numpy arrays.

Expected layout (repo https://github.com/SkillCorner/opendata):
    data/matches/{match_id}/{match_id}_tracking_extrapolated.jsonl
    data/matches/{match_id}/{match_id}_match.json
    data/matches/{match_id}/{match_id}_dynamic_events.csv
    data/matches/{match_id}/{match_id}_phases_of_play.csv

Notes on the schema (verified):
- tracking has only x, y, player_id per player: team and role come from match.json
  through the key players[i].id (NOT trackable_object);
- tracking coordinates are absolute and centred (0,0 = centre of the pitch); teams
  switch sides at half-time;
- event coordinates are already oriented in the attacking direction.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

try:  # orjson is ~5x faster on the 60k frames of a match
    import orjson as _json

    def _loads(line: bytes):
        return _json.loads(line)
except ImportError:  # pragma: no cover
    def _loads(line: bytes):
        return json.loads(line)


@dataclass
class MatchData:
    match_id: int
    pitch_length: float
    pitch_width: float
    home_id: int
    away_id: int
    frame: np.ndarray          # (T,) SkillCorner frame number
    period: np.ndarray         # (T,)
    pos: np.ndarray            # (T, N, 2) absolute positions, NaN if absent
    ball: np.ndarray           # (T, 3)
    poss_team: np.ndarray      # (T,) team in possession from tracking, -1 if unknown
    poss_player: np.ndarray    # (T,) player_id in possession from tracking, -1 if unknown
    players: pd.DataFrame      # N rows: id, team_id, short_name, role, is_gk, number
    phases: pd.DataFrame
    events: pd.DataFrame
    team_names: dict

    @property
    def n_frames(self) -> int:
        return len(self.frame)

    def team_name(self, team_id: int) -> str:
        return self.team_names.get(int(team_id), str(team_id))


def _match_dir(root: Path, match_id: int) -> Path:
    d = Path(root) / str(match_id)
    if not d.exists():
        raise FileNotFoundError(f"match folder not found: {d}")
    return d


def list_matches(root: str | Path) -> list[int]:
    root = Path(root)
    out = []
    for d in sorted(root.iterdir()):
        if d.is_dir() and d.name.isdigit() and (d / f"{d.name}_match.json").exists():
            out.append(int(d.name))
    return out


def _players_table(meta: dict) -> pd.DataFrame:
    rows = []
    for p in meta["players"]:
        pt = (p.get("playing_time") or {}).get("total") or {}
        if pt.get("start_frame") is None:
            continue  # never entered the pitch
        role = (p.get("player_role") or {}).get("acronym", "")
        rows.append(
            dict(
                id=int(p["id"]),
                team_id=int(p["team_id"]),
                short_name=p.get("short_name") or f"{p.get('first_name','')} {p.get('last_name','')}",
                number=p.get("number"),
                role=role,
                is_gk=role == "GK",
            )
        )
    return pd.DataFrame(rows).reset_index(drop=True)


def load_match(root: str | Path, match_id: int, cache_dir: str | Path | None = None) -> MatchData:
    """Load a match. With cache_dir the JSONL parsing (~5 s) is saved to .npz."""
    d = _match_dir(Path(root), match_id)
    meta = json.loads((d / f"{match_id}_match.json").read_text(encoding="utf-8"))
    players = _players_table(meta)
    pid_to_idx = {pid: i for i, pid in enumerate(players["id"])}
    home_id, away_id = int(meta["home_team"]["id"]), int(meta["away_team"]["id"])
    team_names = {
        home_id: meta["home_team"].get("short_name") or meta["home_team"]["name"],
        away_id: meta["away_team"].get("short_name") or meta["away_team"]["name"],
    }

    cache = None
    if cache_dir is not None:
        cache = Path(cache_dir) / f"{match_id}_frames.npz"
    if cache is not None and cache.exists():
        z = np.load(cache)
        frame, period, pos, ball, poss, pplayer = (
            z["frame"], z["period"], z["pos"], z["ball"], z["poss"], z["pplayer"])
    else:
        frame, period, pos, ball, poss, pplayer = _parse_tracking(
            d / f"{match_id}_tracking_extrapolated.jsonl", pid_to_idx, home_id, away_id
        )
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache, frame=frame, period=period, pos=pos, ball=ball, poss=poss,
                                pplayer=pplayer)

    phases = pd.read_csv(d / f"{match_id}_phases_of_play.csv")
    events = pd.read_csv(d / f"{match_id}_dynamic_events.csv", low_memory=False)
    return MatchData(
        match_id=int(match_id),
        pitch_length=float(meta.get("pitch_length") or 105.0),
        pitch_width=float(meta.get("pitch_width") or 68.0),
        home_id=home_id,
        away_id=away_id,
        frame=frame,
        period=period,
        pos=pos,
        ball=ball,
        poss_team=poss,
        poss_player=pplayer,
        players=players,
        phases=phases,
        events=events,
        team_names=team_names,
    )


def _parse_tracking(path: Path, pid_to_idx: dict, home_id: int, away_id: int):
    n = len(pid_to_idx)
    frames, periods, poss, pplayer, balls, P = [], [], [], [], [], []
    group_to_team = {"home team": home_id, "away team": away_id}
    with open(path, "rb") as f:
        for line in f:
            r = _loads(line)
            if r.get("period") is None or not r.get("player_data"):
                continue  # stoppage / half-time: no tracked players
            row = np.full((n, 2), np.nan, dtype=np.float32)
            for p in r["player_data"]:
                i = pid_to_idx.get(p["player_id"])
                if i is not None and p["x"] is not None:
                    row[i, 0] = p["x"]
                    row[i, 1] = p["y"]
            b = r["ball_data"]
            balls.append([
                np.nan if b["x"] is None else b["x"],
                np.nan if b["y"] is None else b["y"],
                np.nan if b["z"] is None else b["z"],
            ])
            frames.append(r["frame"])
            periods.append(r["period"])
            pz = r.get("possession") or {}
            poss.append(group_to_team.get(pz.get("group"), -1))
            pplayer.append(pz.get("player_id") if pz.get("player_id") is not None else -1)
            P.append(row)
    return (
        np.asarray(frames, dtype=np.int64),
        np.asarray(periods, dtype=np.int8),
        np.stack(P).astype(np.float32),
        np.asarray(balls, dtype=np.float32),
        np.asarray(poss, dtype=np.int64),
        np.asarray(pplayer, dtype=np.int64),
    )


def phase_per_frame(md: MatchData) -> pd.DataFrame:
    """For every frame: team in possession, attacking side and phase types (from phases_of_play).

    Phase intervals are adjacent (frame_end of one = frame_start of the next): [start, end)
    is used, as in enrich_layer3.py. Frames outside every phase (stoppage, contested
    ball) have att_team = -1 and are excluded from the analysis.
    """
    ph = md.phases.sort_values("frame_start").reset_index(drop=True)
    T = md.n_frames
    out = pd.DataFrame({
        "frame": md.frame,
        "period": md.period,
        "att_team": np.full(T, -1, dtype=np.int64),
        "att_side": np.array([""] * T, dtype=object),
        "phase_index": np.full(T, -1, dtype=np.int64),
        "ip_phase": np.array([""] * T, dtype=object),
        "oop_phase": np.array([""] * T, dtype=object),
    })
    starts = ph["frame_start"].to_numpy()
    ends = ph["frame_end"].to_numpy()
    idx = np.searchsorted(starts, md.frame, side="right") - 1
    ok = (idx >= 0)
    ok[ok] &= md.frame[ok] < ends[idx[ok]]
    j = idx[ok]
    out.loc[ok, "att_team"] = ph["team_in_possession_id"].to_numpy()[j]
    out.loc[ok, "att_side"] = ph["attacking_side"].to_numpy()[j]
    out.loc[ok, "phase_index"] = ph["index"].to_numpy()[j]
    out.loc[ok, "ip_phase"] = ph["team_in_possession_phase_type"].to_numpy()[j]
    out.loc[ok, "oop_phase"] = ph["team_out_of_possession_phase_type"].to_numpy()[j]
    return out
