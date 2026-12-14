"""drsframe figures from the output of `drsframe run`.

    python DRS/drsframe/scripts/make_figures.py --out out/run [--data <opendata>/data/matches --cache cache]

Writes to <out>/figures/:
    fig1_league.png          DRF per team (shrinkage) with the single matches
    fig2_response_effect.png effect of the response on shots
    fig3_load_response.png   load suffered against response (DRF_opt) and what shots conceded correlate with
    fig1_two_responses.png   README Figure 1 (with --data and --cache): the run of the video against the
                             best observed response to similar runs
"""
import argparse
from pathlib import Path

import pandas as pd

from drsframe.figures import fig_league, fig_load_response, fig_response_effect
from drsframe.load import add_load

FIG1 = (2006229, "1_7")   # 1', Melbourne City v Macarthur FC, run ahead of the ball by #9 C. Ikonomidis


def fig_two_responses(cache, data, out, episode=FIG1):
    """README Figure 1: one attack and the best response among its analogues, whole-run ratios."""
    import pickle

    from drsframe import staff_video as sv
    with open(Path(cache) / "result.pkl", "rb") as f:
        res = pickle.load(f)
    at = res.attacks
    ev = at[(at.match_id == episode[0]) & (at.event_id == episode[1])].iloc[0]
    rv = at[(at.match_id == ev.analog_best_match_id) & (at.event_id == ev.analog_best_event_id)].iloc[0]
    ep, ref = sv.prepare_episode(res, data, cache, ev), sv.prepare_episode(res, data, cache, rv)
    T = dict(sv.TEXT["en"], ours="", best="", free_tag="", the_normal="an average defence")
    return sv.compare_card(Path(out), ep, ref, T, float(ev.analog_shot_rate), int(ev.analog_n), res.cfg,
                           ratios=(float(ev.X_win / ev.Xhat_win), float(rv.X_win / rv.Xhat_win)))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="output folder of `drsframe run`")
    ap.add_argument("--data", help="<opendata>/data/matches, for Figure 1")
    ap.add_argument("--cache", help="cache folder of `drsframe run`, for Figure 1")
    a = ap.parse_args(argv)
    out = Path(a.out)
    figs = out / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    league = pd.read_csv(out / "team_league_table.csv")
    tm = pd.read_csv(out / "team_match_scores.csv")
    atk = pd.read_csv(out / "attacks_ranked.csv", low_memory=False)
    for c in ("targeted", "received", "lead_to_shot", "lead_to_goal"):
        if c in atk and atk[c].dtype == object:
            atk[c] = atk[c].astype(str).str.lower().eq("true")
    paths = [
        fig_league(league, tm, figs / "fig1_league.png"),
        fig_response_effect(atk, figs / "fig2_response_effect.png"),
        fig_load_response(add_load(tm), figs / "fig3_load_response.png"),
    ]
    if a.data and a.cache:
        paths.append(fig_two_responses(a.cache, a.data, figs / "fig1_two_responses.png"))
    for p in paths:
        print(p)


if __name__ == "__main__":
    main()
