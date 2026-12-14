"""Diagnostics of aerial passes on the 20 matches (SkillCorner open data).

For every pass (player_possession with end_type == "pass"), successful AND failed:

1. flight window: from the kick frame (frame_end of the possession) to the start of the next
   possession, at most 6 s;
2. z as a direction, not as a trajectory: per-frame state rising / falling / on the ground from the
   sign of the change of smoothed z;
3. aerial / ground classification: aerial if the ball exceeds 2 m in the DETECTED frames. If the
   peak falls in a gap (rises before, falls after) the peak is worth at least the maximum of the edges:
   that lower bound is used, the curve is not invented. Fewer than 3 detected frames = uncertain;
4. landing: first frame after the peak that falls below z < 1.5 m;
5. first to touch: team of the next possession.

Output: aerial_passes.csv (one pass per row) and a summary on screen.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import orjson
    _loads = orjson.loads
except ImportError:  # pragma: no cover
    _loads = json.loads

FPS = 10
Z_AIR = 2.0        # m: "aerial" threshold, validated against high_pass
Z_LAND = 1.5       # m: below this height the ball is playable (landing)
MAX_FLIGHT = 60    # frame: 6 s
MIN_DET = 3        # minimum detected frames in the flight
DZ_EPS = 0.25      # m/s: below this vertical speed the ball neither "rises" nor "falls"


def read_ball(path: Path) -> pd.DataFrame:
    fr, x, y, z, det = [], [], [], [], []
    with open(path, "rb") as f:
        for line in f:
            r = _loads(line)
            b = r.get("ball_data") or {}
            if b.get("x") is None or b.get("z") is None:
                continue
            fr.append(r["frame"]); x.append(b["x"]); y.append(b["y"]); z.append(b["z"])
            det.append(bool(b.get("is_detected")))
    return pd.DataFrame({"x": x, "y": y, "z": z, "det": det}, index=pd.Index(fr, name="frame"))


def direction(z: np.ndarray) -> np.ndarray:
    """+1 rising, -1 falling, 0 still: sign of the derivative of smoothed z (median of 3)."""
    zs = pd.Series(z).rolling(3, center=True, min_periods=1).median().to_numpy()
    dz = np.gradient(zs) * FPS
    return np.where(dz > DZ_EPS, 1, np.where(dz < -DZ_EPS, -1, 0))


def classify(seg: pd.DataFrame) -> dict:
    z, det = seg["z"].to_numpy(), seg["det"].to_numpy()
    n_det = int(det.sum())
    out = dict(n_frames=len(z), n_det=n_det, det_share=n_det / max(len(z), 1),
               zmax_all=float(z.max()), zmax_det=float(z[det].max()) if n_det else np.nan)
    # peak inside a gap: last detected before it rises, first detected after it falls
    peak_lb = out["zmax_det"]
    gap_peak = False
    if n_det >= 2 and not det.all():
        d = direction(z)
        idx = np.where(det)[0]
        for a, b in zip(idx[:-1], idx[1:]):
            if b - a > 1 and d[a] >= 0 and d[b] <= 0 and (z[a] > 0.5 or z[b] > 0.5):
                lb = max(z[a], z[b])
                if lb > peak_lb:
                    peak_lb, gap_peak = lb, True
    out["peak_lb"] = peak_lb
    out["gap_peak"] = gap_peak
    out["uncertain"] = n_det < MIN_DET
    out["aerial"] = bool(peak_lb > Z_AIR) if n_det else False
    out["aerial_all_frames"] = bool(out["zmax_all"] > Z_AIR)  # also using the extrapolated frames
    # landing: after the peak, first frame that falls below Z_LAND
    ip = int(np.argmax(np.where(det, z, -np.inf))) if n_det else int(np.argmax(z))
    d = direction(z)
    land = next((i for i in range(ip, len(z)) if z[i] < Z_LAND and d[i] <= 0), len(z) - 1)
    out.update(i_peak=ip, i_land=land)
    return out


def process_match(mdir: str) -> pd.DataFrame:
    mdir = Path(mdir)
    mid = int(mdir.name)
    ball = read_ball(mdir / f"{mid}_tracking_extrapolated.jsonl")
    ev = pd.read_csv(mdir / f"{mid}_dynamic_events.csv", low_memory=False)
    pp = ev[ev.event_type == "player_possession"].sort_values("frame_start")
    starts, teams = pp.frame_start.to_numpy(), pp.team_id.to_numpy()
    rows = []
    for e in pp[pp.end_type == "pass"].itertuples():
        f0 = int(e.frame_end)
        k = np.searchsorted(starts, f0, side="right")
        f1 = int(starts[k]) if k < len(starts) else f0 + MAX_FLIGHT
        next_team = teams[k] if k < len(starts) else np.nan
        f1 = min(f1, f0 + MAX_FLIGHT)
        seg = ball.loc[(ball.index >= f0) & (ball.index <= f1)]
        if len(seg) < 3:
            continue
        c = classify(seg)
        x0, y0 = seg.iloc[0][["x", "y"]]
        xl, yl = seg.iloc[c["i_land"]][["x", "y"]]
        rows.append(dict(
            match_id=mid, event_id=e.event_id, team_id=e.team_id, frame_kick=f0,
            frame_land=int(seg.index[c["i_land"]]), frame_next=f1,
            pass_outcome=e.pass_outcome, high_pass=e.high_pass, pass_range=e.pass_range,
            x0=x0, y0=y0, x_land=xl, y_land=yl,
            dist_land=float(np.hypot(xl - x0, yl - y0)),
            t_land=(int(seg.index[c["i_land"]]) - f0) / FPS,
            def_first=bool(next_team == next_team and next_team != e.team_id),
            **{k_: v for k_, v in c.items() if k_ not in ("i_peak", "i_land")},
        ))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="data/matches folder of the open data")
    ap.add_argument("--out", default="aerial_passes.csv")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    mdirs = sorted(str(p) for p in Path(a.data).iterdir() if p.is_dir())
    with ProcessPoolExecutor(a.workers) as ex:
        df = pd.concat(list(ex.map(process_match, mdirs)), ignore_index=True)
    df.to_csv(a.out, index=False)
    summarize(df)


def summarize(df: pd.DataFrame) -> None:
    pd.set_option("display.width", 160)
    print(f"passes: {len(df)}  matches: {df.match_id.nunique()}")
    print(f"aerial: {df.aerial.sum()} ({df.aerial.mean():.1%})   uncertain (<{MIN_DET} detected frames): {df.uncertain.sum()}")
    print(f"peak recovered inside a gap: {df.gap_peak.sum()}  | flights with extrapolated frames: {(df.det_share < 1).sum()}")
    lab = df[df.high_pass.notna()].copy()
    h = lab.high_pass.astype(str).str.lower().eq("true")
    for col in ["aerial", "aerial_all_frames"]:
        p = lab[col]
        print(f"[{col}] vs high_pass (n={len(lab)}): found {p[h].mean():.1%} of the aerial passes, false alarms {p[~h].mean():.2%}")
    for t in (1.5, 2.0, 2.5):
        p = lab.peak_lb > t
        print(f"   threshold {t} m: found {p[h].mean():.1%}, false alarms {p[~h].mean():.2%}")
    print("\nhigh_pass is filled in by pass outcome:")
    print(pd.crosstab(df.pass_outcome.fillna("nan"), df.high_pass.astype(str), margins=True))
    print("\naerial by outcome:")
    g = df.groupby(df.pass_outcome.fillna("nan")).agg(n=("aerial", "size"), aerial=("aerial", "sum"))
    g["aerial_share"] = (g.aerial / g.n).round(3); print(g)
    print("\nfirst to touch (defence) by type:")
    print(df.groupby("aerial").def_first.mean().round(3))
    air = df[df.aerial & ~df.uncertain & (df.dist_land > 5) & (df.t_land > 0.2)]
    b = np.polyfit(air.dist_land, air.t_land, 1)
    res = air.t_land - np.polyval(b, air.dist_land)
    print(f"\naerial flight time (n={len(air)}): t = {b[1]:.2f} s + {b[0]:.3f} s/m * d   residual sd {res.std():.2f} s")
    for lo, hi in [(5, 15), (15, 25), (25, 35), (35, 50), (50, 80)]:
        s = air[(air.dist_land >= lo) & (air.dist_land < hi)]
        if len(s):
            print(f"   {lo:2d}-{hi:2d} m: n={len(s):4d}  median t {s.t_land.median():.2f} s  mean speed {(s.dist_land / s.t_land).median():.1f} m/s")
    gr = df[~df.aerial & ~df.uncertain & (df.dist_land > 5) & (df.t_land > 0.2)]
    print(f"ground (n={len(gr)}): median mean speed {(gr.dist_land / gr.t_land).median():.1f} m/s")
    print("\nper match: aerial share", df.groupby("match_id").aerial.mean().describe().round(3).to_dict())


if __name__ == "__main__":
    main()
