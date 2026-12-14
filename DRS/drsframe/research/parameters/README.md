# Estimating the geometry parameters (24 November 2026)

Goal: replace the parameters taken from the literature (reaction 0.7 s, 7 m/s, uncertainty
0.45 s, margin 0.5 s, ball at 15 m/s) with values measured or estimated on SkillCorner data.

## Data

- 14,872 passes from the 20 matches (12,587 ground, 2,285 aerial; uncertain and offside excluded),
  with the geometric state in the frame before the kick (`extract_pass_states.py`);
- outcome: the defence touches the ball first (next possession), successful and failed passes;
- `fast_cover.py` computes the coverage of the target only; `check_fast_cover.py` checks that it
  matches `geometry.py` (maximum difference 1e-5).

## What is measured directly (not estimated on the outcome)

| quantity | method | value |
|---|---|---|
| player top speed | speed sustained over 1 s, jumps >12 m/s excluded, 454 player-matches (`player_speeds.py`) | median 99.9th percentile **7.7 m/s** (median peak 8.5) |
| ground ball | median regression t = kick + d/v on 11,764 successful passes (`ball_model.py`) | v = **16.07 m/s**, kick = **0.49 s** |
| aerial ball | median regression on 2,713 aerial passes | t = **0.84 + 0.046·d** s |

## Model for the outcome

Coverage C = 1 − ∏(1 − p_i) is the probability that at least one defender arrives to contest.
It is not the probability of winning the ball. The link is estimated separately:
logit P(defence wins) = α + β · logit C(θ). α and β absorb the base rate (7% on ground passes)
and selection (the carrier picks open teammates); θ describes only who arrives first.

## The path, including the discarded attempts

1. **C as a probability of winning, with no link** (`fit_params.py`, first version):
   to make C match the 7%, the optimiser slowed the defenders down (reaction 1.36 s,
   4.6 m/s) and the out-of-sample AUROC fell from 0.848 to 0.787. Discarded: wrong model.
2. **Logistic link + gradient optimiser**: parameters on the boundary (3 m/s, margin
   −1 s), incoherent profiles (with v = 7 a solution worse than the literature itself): the
   surface has several local minima. The method was discarded, not the model.
3. **Grid with nested per-match selection** (`grid_params.py`): in each fold θ is chosen
   on the 16 training matches and evaluated on the 4 held out; the link is estimated on the
   training set for the literature too (fair comparison). With the classic model (straight to v_max)
   the optimum gave an effective speed of 3.5–4.5 m/s (flat profile). In a test scene this
   always left the ball behind the line open, even with the line retreating at 5 m/s: a
   defender already running was treated as if going at 4 m/s. The low speed was imitating
   the acceleration the model does not have.
4. **Model with acceleration** (`geometry.time_to_point`, `cfg.accel`): the defender starts
   from the component of their velocity towards the point and accelerates up to v_max (measured, 7.7).
   Grid over reaction, acceleration, uncertainty, margin: interior optimum for acceleration
   (3 m/s²), uncertainty (0.2 s), margin (0.5 s); reaction at the physical limit of 0 s. Same
   choice in all 5 folds.

Reaction 0 s: the state is in the frame before the kick and the defenders read the pass while
the carrier prepares it. The 0.7 s of the literature applies to an unexpected stimulus. Limit:
the parameters are estimated on the passes that were played; applying them to options that
were not served is an extrapolation.

## Out-of-sample results (GroupKFold by match)

| | AUROC ground | log-loss ground | AUROC aerial | log-loss aerial |
|---|---:|---:|---:|---:|
| literature (v0.2) | 0.848 | 0.2020 | 0.624 | 0.667 |
| literature, aerial v1 | – | – | 0.639 | 0.644 |
| estimated constant speed (discarded) | 0.861 | 0.1885 | – | – |
| **acceleration, estimated parameters** | **0.854** | **0.1916** | – | – |
| acceleration + aerial v1 | – | – | 0.640 | 0.643 |
| **acceleration + race** | – | – | **0.648** | 0.650 |

Race variant: the estimated duel factor is 1.0 (the data do not support a discount), so the
race reduces to "the defender must arrive before whoever plays the ball, with no margin".

## Final parameters

`reaction_time=0.0, v_max=7.7, accel=3.0, sigma=0.2, reception_slack=0.5, kick_time=0.487,
ball_speed=16.07, air_time_intercept=0.839, air_time_per_m=0.0457, aerial_mode="race", air_duel=1.0`

## Effect on the whole pipeline (24 November 2026, night)

Four runs in the same environment (tables in `../aerial_passes/run_compare/`,
`final_comparison.txt`, script `../aerial_passes/compare_final.py`).

| | v0.2 | aerial v1 | estimated | estimated + race |
|---|---:|---:|---:|---:|
| run → shot, OR of prior response | 0.861 | 0.857 | 0.886 | 0.911 |
| options covered → shot (runs) | 0.901 | 0.901 | 0.900 | 0.944 |
| carrier → turnover | 1.242 | 1.248 | 1.232 | 1.236 |
| match by match, run → shot (AUROC) | 13/20 | 13/20 | 13/20 | 14/20 |
| split-half DRF / DRF_opt | 0.61 / 0.73 | 0.59 / 0.68 | 0.67 / 0.61 | 0.48 / 0.58 |
| runner freedom → received | 0.724 | 0.719 | 0.703 | 0.668 |
| `behind` runs: freedom → received | 0.849 | 0.844 | 0.756 | 0.683 |
| R² of the expectation X̂ | 0.46 | – | 0.29 | 0.36 |

**Reading.** The estimated parameters describe the single pass better (AUROC 0.848 → 0.854),
but the team-level metric gets worse: weaker effects, less stable from one half of the
matches to the other, and runner freedom predicts worse who gets served. They are estimated at a
specific moment (the frame before a pass that was played, when the defenders have already read it:
reaction 0 s) and applied to every frame and every option, including ones never played. The race
variant makes deep runs more "open" (0.25 → 0.40) but that openness predicts worse.

**Conclusion.** The main pipeline keeps the parameters from the literature (v0.2).
The useful result is another: **the main conclusions hold in all four
variants** (response → fewer shots with OR < 1 and p < 0.05; pressure → ball recovery, OR ≈ 1.24;
13–15 matches out of 20; split-half DRF always > 0.48). It is the sensitivity analysis that was missing.
