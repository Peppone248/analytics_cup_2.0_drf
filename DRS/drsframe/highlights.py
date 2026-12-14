"""Selection of the episodes to show, and video rendering."""
from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from .build import get_state
from .exposure import compute_exposure
from .io import load_match
from .render import legend_card, render_window


def pick_episodes(attacks: pd.DataFrame, match_id: int, n: int = 3, def_team=None,
                  min_gap_s: float = 15.0, fps: float = 10.0, prefer_reference: bool = False) -> pd.DataFrame:
    """Critical episodes: dangerous attacks (high z) with a response worse than expected.

    Ordered by danger_w * (-R_win): the product rewards attacks that are both
    dangerous and badly defended. Episodes that overlap in time are avoided.
    """
    a = attacks[(attacks["match_id"] == match_id)].dropna(subset=["R_win"])
    if def_team is not None:
        a = a[a["def_team"] == def_team]
    # critical episodes first (z > 1 and R < 0), then the others; within each: danger x response
    a = a.assign(score=a["danger_w"] * (-a["R_win"]), crit=a["critical"].astype(int))
    keys = ["crit", "score"]
    if prefer_reference and "has_reference" in a:
        # for the staff: first the critical episodes for which an observed reference exists
        a = a.assign(ref=a["has_reference"].astype(int))
        keys = ["crit", "ref", "score"]
    a = a.sort_values(keys, ascending=[False] * len(keys))
    keep, used = [], []
    for _, r in a.iterrows():
        if all(abs(r.frame_start - u) > min_gap_s * fps for u in used):
            keep.append(r)
            used.append(r.frame_start)
        if len(keep) >= n:
            break
    return pd.DataFrame(keep)


def pick_league_episodes(attacks: pd.DataFrame, n: int = 10, per_match: int = 2, per_team: int = 3,
                         per_subtype: int | None = None, min_gap_s: float = 15.0, fps: float = 10.0) -> pd.DataFrame:
    """The n most telling episodes of the whole league.

    Same criterion as `pick_episodes`, over all matches: critical episodes first
    (dangerous attack, z > 1, and response worse than expected, R < 0), then those with an
    observed reference for the comparison; within each, ordered by danger x response
    (danger_w * -R_win). The choice does not look at the outcome (shot or not).
    Variety: at most `per_match` episodes per match and `per_team` per defending team,
    so the montage is not all the same match or the same team; with `per_subtype` also at
    most that many episodes per attack type (crosses would otherwise dominate the list,
    and that is where the geometry, ground-ball only, is less reliable).
    """
    a = attacks.dropna(subset=["R_win"])
    a = a.assign(score=a["danger_w"] * (-a["R_win"]), crit=a["critical"].astype(int),
                 ref=a["has_reference"].astype(int) if "has_reference" in a else 0)
    a = a.sort_values(["crit", "ref", "score"], ascending=False)
    keep, used = [], []
    per_m, per_t, per_s = {}, {}, {}
    for _, r in a.iterrows():
        m, t = int(r.match_id), int(r.def_team)
        sub = r.event_subtype if isinstance(r.event_subtype, str) else r.event_type
        if per_m.get(m, 0) >= per_match or per_t.get(t, 0) >= per_team:
            continue
        if per_subtype is not None and per_s.get(sub, 0) >= per_subtype:
            continue
        if any(um == m and abs(r.frame_start - uf) <= min_gap_s * fps for um, uf in used):
            continue
        keep.append(r); used.append((m, r.frame_start))
        per_m[m] = per_m.get(m, 0) + 1; per_t[t] = per_t.get(t, 0) + 1; per_s[sub] = per_s.get(sub, 0) + 1
        if len(keep) >= n:
            break
    return pd.DataFrame(keep)


def render_highlights(res, data_root, cache_dir, match_id: int, out_dir, n: int = 3,
                      def_team=None, montage: bool = False, pre_s: float = 4.0, post_s: float = 3.0):
    cfg = res.cfg
    cache_dir = Path(cache_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    st = get_state(data_root, match_id, cfg, cache_dir)
    md = load_match(data_root, match_id, cache_dir=cache_dir)
    _, _, extra = compute_exposure(st, res.value_surface, cfg)
    fm = res.frames[res.frames["match_id"] == match_id]
    eps = pick_episodes(res.attacks, match_id, n=n, def_team=def_team, fps=cfg.fps)
    paths = []
    names = res.names
    tm = res.team_match[res.team_match["match_id"] == match_id].set_index("def_team")
    for k, (_, e) in enumerate(eps.iterrows(), 1):
        f0 = int(e.frame_start - pre_s * cfg.fps)
        f1 = int(e.frame_end + post_s * cfg.fps)
        t0 = int(np.searchsorted(st.frame, f0))
        t1 = int(np.searchsorted(st.frame, f1, side="right") - 1)
        t1 = min(t1, t0 + int(25 * cfg.fps))
        if t1 <= t0:
            continue
        dteam = int(e.def_team)
        drf = tm.loc[dteam, "DRF"] if dteam in tm.index else np.nan
        rk = tm.loc[dteam, "rank_in_match"] if dteam in tm.index else "?"
        kind = "off-ball run" if e.event_type == "off_ball_run" else "possession on the ball"
        sub = e.event_subtype if isinstance(e.event_subtype, str) else ""
        label = (
            f"EVENT\n {kind}\n {sub}\n {str(e.player_name)[:20]}\n"
            f" danger z = {e.danger_z:+.2f}\n danger rank {int(e.rank_danger_in_match)}"
            f" in the match\n mean R = {e.R_win:+.4f}\n"
            f" outcome: {'shot' if bool(e.lead_to_shot) else 'no shot'}"
        )
        if pd.notna(e.get("marker_id", np.nan)) and int(e.get("marker_id", -1)) >= 0:
            pl = md.players.set_index("id")
            mid_ = int(e.marker_id)
            mname = pl["short_name"].get(mid_, str(mid_))
            label += f"\n marker: {str(mname)[:16]}\n  mean dist {e.marker_d_mark:.1f} m"
            if pd.notna(e.get("marker_goal_side", np.nan)):
                label += f"\n  goal-side {100 * e.marker_goal_side:.0f}%"
        mm, ss = divmod(int(e.frame_start / cfg.fps), 60)
        title = f"{names.get(dteam, dteam)} defending against {names.get(int(e.team_id), e.team_id)} — {mm:02d}:{ss:02d}"
        subtitle = (f"match {match_id} · episode {k}/{len(eps)} · match DRF {1000 * drf:+.2f} mEPV"
                    f" (rank {rk}/2 in the match) · attacking to the right")
        p = render_window(st, extra, fm, md.players, t0, t1,
                          out_dir / f"{match_id}_ep{k}_{e.event_type}.mp4",
                          title=title, subtitle=subtitle, cfg=cfg,
                          highlight={"player_id": int(e.player_id), "label": label})
        paths.append(p)
    if montage and paths and all(p.suffix == ".mp4" for p in paths):
        card = legend_card(out_dir / "legend.png", cfg)
        card_mp4 = out_dir / "legend.mp4"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-loop", "1", "-i", str(card), "-t", "5",
                        "-r", str(cfg.video_fps), "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                        "-pix_fmt", "yuv420p", str(card_mp4)], check=True)
        lst = out_dir / "concat.txt"
        lst.write_text("".join(f"file '{q.resolve()}'\n" for q in [card_mp4] + paths))
        mont = out_dir / f"{match_id}_highlights.mp4"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
                        "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-pix_fmt", "yuv420p",
                        "-c:v", "libx264", str(mont)], check=True)
        paths.append(mont)
    return paths
