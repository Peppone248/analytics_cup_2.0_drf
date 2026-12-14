# Aerial passes: diagnostics on the 20 matches

Exploratory study (24 November 2026). Script: `aerial_diagnostics.py`.

    python DRS/drsframe/research/aerial_passes/aerial_diagnostics.py --data E:/Projects/opendata/data/matches

Method: flight window from the kick (`frame_end` of the possession) to the next possession (max 6 s);
a pass is aerial if the ball exceeds 2 m in the detected frames; z is used as a direction (rising /
falling), with no trajectory invented across gaps; landing = first frame after the peak that falls
below 1.5 m; first to touch = team of the next possession. Successful AND failed passes.

| measure | value |
|---|---|
| passes analysed | 16,017 |
| aerial | 2,894 (18.1%; per match 9–25%) |
| against `high_pass` (n = 12,772) | found 94.0%, false alarms 0.53% |
| labelled aerial but not found (59) | peak between 1.8 and 2.0 m: mid-height balls |
| `high_pass` filled in | **only on successful passes** |
| share of aerial among successful / failed | 9.8% / **60.2%** |
| the defence touches first | ground 7.4%, **aerial 50.4%** |
| aerial flight time (n = 2,713) | t = 1.27 s + 0.041 s/m · d, residual sd 0.98 s |
| observed mean ground-pass speed | 12.0 m/s (the model uses 15 m/s + 0.3 s kick time) |

Reading: more than half of the aerial passes fail, and in half of the cases the defence touches
the ball first. Using only the `high_pass` label would discard exactly the cases the defence
wins. The peak "inside a gap" of the tracking was never needed: the z values extrapolated by
SkillCorner give the same classification as the detected frames alone (94.3% against 94.0%).

Flight time by distance (quartiles, s): 5–15 m 1.0/1.4/2.0 · 15–25 m 1.4/1.7/2.4 ·
25–35 m 1.8/2.1/2.5 · 35–50 m 2.5/2.8/3.3 · 50–80 m 3.1/3.6/4.1.

## Coverage with an aerial pass (proposal, not applied to the package)

`aerial_coverage.patch` changes `geometry.py` and `config.py` (`git apply` from the repo root):

- aerial delivery: the passing line cannot be cut, only whoever reaches the reception point first
  within the observed flight time `t = 1.27 + 0.041·d` counts;
- an aerial ball is played into space: the target runs for the whole flight (projection up to 3 s);
- `C_j = min(C_ground, C_aerial)`; `p_ij` is the one of the chosen delivery, so the LOO stays exact;
- `cfg.aerial = False` reproduces v0.2 exactly.

`test_aerial_scenes.py` (4 tests, passing): a runner behind a flat, stationary line
(coverage 0.96 → 0.54; line retreating towards the goal 0.95; line stepping up 0.12),
a short lay-off unchanged, a marked target stays covered, the min never increases coverage.

`validate_aerial_coverage.py`: predicted coverage of the declared target in the frame before the
kick against who touches first, 14,925 passes (2,326 aerial), per-match bootstrap CI.

| passes | AUROC v0.2 | AUROC with aerial | delta |
|---|---:|---:|---:|
| all | 0.870 | 0.870 | 0.000 [−0.001, +0.001] |
| ground | 0.848 | 0.848 | 0.000 |
| aerial | 0.625 | 0.635 | **+0.010 [+0.003, +0.016]** |

Reading: ground geometry predicts well who wins the ball (0.85) and the change does not make
it worse. On aerial balls it improves little because coverage saturates (mean C 0.88): in the air
arriving in time does not mean winning, the ball is contested in a duel (the defence wins
50%). The arrival margin is not the issue: with 0 s instead of 0.5 s the AUROC on aerial passes goes
from 0.64 to 0.65. Possible evolution: compare the defender's arrival with the attacker's.

## Whole pipeline with the patch (24 November 2026, evening)

Two runs in the same environment: `aerial=False` (v0.2) and `aerial=True`. Tables in `run_compare/`,
comparison with `compare_runs.py`, diagnosis with `inspect_deep_runs.py`.

| validation | ground only | with aerial |
|---|---:|---:|
| run → shot, OR per SD of R pre | 0.861 | 0.857 |
| possession → shot, OR per SD of R pre | 0.926 | 0.930 |
| options channel → shot (runs) | 0.901 | 0.901 |
| carrier channel → turnover | 1.242 | 1.248 |
| match by match, run → shot (AUROC) | 13/20 | 13/20 |
| split-half DRF / DRF_opt / DRF_car | 0.61 / 0.73 / 0.53 | 0.59 / 0.68 / 0.56 |
| runner freedom → received, deep runs (AUROC) | 0.790 | 0.787 |
| mean runner freedom, `behind` | 0.25 | 0.25 |

**The weak point is not solved.** The aerial delivery triggers (77% of the options beyond 40 m), but
coverage only drops from 0.99 to 0.975. Reason: coverage measures whether a defender *arrives*
at the point within the flight, not whether they arrive *before the runner*. With 2.5–3 s of flight almost every
defender within ~17 m arrives in time, so the far options stay saturated either
way. The same limit appeared in the per-pass validation (aerial coverage 0.88, AUROC 0.63).
The patch removes the line-cutting artefact but does not touch the bottleneck, and costs a little
stability (split-half DRF_opt 0.73 → 0.68).

Candidate fix: for the aerial delivery, a defender-versus-target race at the arrival
point (the defender must arrive before the runner, not just before the ball).

Warning: the `cache/*_state.npz` produced with v0.2 does not have the `air_mode` field.
With the new `geometry.py` it must be deleted (the `*_frames.npz` can be kept).

## Second test: race variant with estimated parameters (24 November 2026, night)

See `../parameters/README.md`. The race does not fix the weak point either: it makes deep runs more
open, but that openness predicts worse who gets served (`behind`: AUROC 0.849 → 0.683).
The aerial pass remains a declared limit, now with the diagnostics and two documented attempts.
Pipeline default: `aerial=False`, `accel=None`, parameters from the literature (= v0.2).
