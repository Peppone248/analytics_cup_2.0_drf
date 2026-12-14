"""Command line.

    # the whole pipeline on the 20 open-data matches
    python -m drsframe.cli run --data opendata/data/matches --cache cache --out out/v1

    # video of the critical episodes of one match for the staff (needs `run` first)
    python -m drsframe.cli video --data opendata/data/matches --cache cache --out out/v1 \
        --match 1996436 --n 3 --style staff
"""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

from .config import Config


def main(argv=None):
    ap = argparse.ArgumentParser(prog="drsframe")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="full pipeline")
    r.add_argument("--data", required=True, help="data/matches folder of the SkillCorner open data")
    r.add_argument("--cache", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--matches", nargs="*", type=int, default=None)
    r.add_argument("--no-validate", action="store_true")
    v = sub.add_parser("video", help="2D clips of the critical episodes: of one match (--match) or of the league (--top)")
    v.add_argument("--data", required=True)
    v.add_argument("--cache", required=True)
    v.add_argument("--out", required=True, help="output folder of `run`")
    which = v.add_mutually_exclusive_group(required=True)
    which.add_argument("--match", type=int, help="critical episodes of this match")
    which.add_argument("--top", type=int, metavar="N", help="the N most telling episodes of the whole league")
    v.add_argument("--per-match", type=int, default=2, help="with --top: maximum episodes per match")
    v.add_argument("--per-team", type=int, default=3, help="with --top: maximum episodes per defending team")
    v.add_argument("--per-subtype", type=int, default=2,
                   help="with --top: maximum episodes per attack type (0 = no limit)")
    v.add_argument("--team", type=int, default=None, help="defending team (default: both)")
    v.add_argument("--n", type=int, default=3)
    v.add_argument("--montage", action="store_true", help="join the clips into a single MP4 (analyst style)")
    v.add_argument("--style", choices=["staff", "analyst"], default="staff",
                   help="staff: coach language, freeze frame, comparison with the best response "
                        "observed; analyst: every model quantity")
    a = ap.parse_args(argv)

    cfg = Config()
    if a.cmd == "run":
        from .pipeline import run_pipeline
        res = run_pipeline(a.data, a.cache, cfg, a.matches, validate=not a.no_validate)
        res.save(a.out)
        with open(Path(a.cache) / "result.pkl", "wb") as f:
            pickle.dump(res, f)
        print(res.league.to_string())
    elif a.cmd == "video":
        with open(Path(a.cache) / "result.pkl", "rb") as f:
            res = pickle.load(f)
        if a.top is not None:
            from .staff_video import render_staff_top
            idx = render_staff_top(res, a.data, a.cache, Path(a.out) / "staff", n=a.top,
                                   per_match=a.per_match, per_team=a.per_team,
                                   per_subtype=a.per_subtype or None)
            print(idx.to_string())
        elif a.style == "staff":
            from .staff_video import render_staff_highlights
            idx = render_staff_highlights(res, a.data, a.cache, a.match, Path(a.out) / "staff",
                                          n=a.n, def_team=a.team)
            print(idx.to_string())
        else:
            from .highlights import render_highlights
            paths = render_highlights(res, a.data, a.cache, a.match, Path(a.out) / "clips",
                                      n=a.n, def_team=a.team, montage=a.montage)
            for p in paths:
                print(p)


if __name__ == "__main__":
    main()
