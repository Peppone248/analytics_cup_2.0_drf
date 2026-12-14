# Season aggregates, robustness without Auckland, running against response (25 November 2026)

Exploratory tests on the v0.2 run (parameters from the literature). The scripts use paths from my
working environment (`/home/claude/...`, `/mnt/user-data/...`): adapt them to rerun.

## 1. Do the 20 matches represent the season? (`representativeness.py`, `reliability.py`)

The same measure computed on the 20 matches (dynamic events) and on the season (SkillCorner aggregates):
shares of the 10 off-ball run types, successful passes, share of long passes.

- **League means: they coincide** (successful passes 83.5% against 83.4%; behind 7.8% against 7.9%;
  support 16.8% against 16.8%). Systematic gaps on run_ahead (27% against 30%) and dropping_off
  (11% against 9%): possibly a difference of definition between events and aggregates.
- **Ranking between teams: weak agreement** (Spearman from −0.27 to 0.53, none significant).
- **Why**: from one match to the next a team's share varies 1.4 to 9 times more than the
  differences between teams. With 2–3 matches the correlation expected even with a perfect sample
  would be 0.49–0.80 (reliability of team means). The observed one is lower (mean ~0.25):
  a team's tactical profile cannot be derived from a few matches.
- **The physical profile can**: out-of-possession running measured on our tracking agrees
  with the season aggregates (Spearman 0.95 metres per minute, 0.84 high intensity, 0.77 sprint).

## 2. Without the 7 Auckland matches (`without_auckland.py`)

| | 20 matches | without Auckland (13) |
|---|---:|---:|
| run → shot, OR of prior response (p) | 0.861 (0.001) | 0.854 (0.024) |
| possession → shot, OR (p) | 0.926 (0.021) | 0.945 (0.135) |
| options coverage → shot, OR (p) | 0.901 (0.002) | 0.895 (0.011) |
| pressure → turnover, OR (p) | 1.242 (6e-9) | 1.253 (2e-6) |
| match by match, run → shot | 13/20 | 8/13 |
| match by match, turnover | 16/20 | 10/13 |
| split-half DRF / DRF_opt / DRF_car | 0.61 / 0.73 / 0.53 | 0.54 / 0.77 / 0.35 |

All hold with almost identical effects, except possession → shot (already the weakest).

## 3. Do better defenders run more, or run better? (`running_vs_drf.py`, `direction_sensitivity.py`)

**Season (13 teams, out-of-possession aggregates)**: Spearman [bootstrap CI]:

| | DRF_opt (lane coverage) | DRF_car (carrier pressure) | shots conceded |
|---|---:|---:|---:|
| metres per minute | +0.25 [−0.43, +0.78] | +0.53 [+0.07, +0.76] | −0.65 [−0.94, −0.11] |
| high intensity per minute | +0.24 [−0.36, +0.77] | **+0.75 [+0.40, +0.93]** | −0.52 [−0.82, −0.02] |
| sprint per minute | +0.19 [−0.40, +0.67] | **+0.77 [+0.42, +0.92]** | −0.38 [−0.77, +0.17] |

**Our matches (40 team-matches, tracking, out of possession, goalkeeper excluded)**: standardised
coefficient at equal load [per-match bootstrap CI]:

| | DRF_opt | DRF_car |
|---|---:|---:|
| metres per minute | +0.02 [−0.40, +0.36] | **+0.63 [+0.35, +0.89]** |
| high intensity per minute | +0.02 [−0.31, +0.31] | **+0.53 [+0.29, +0.79]** |
| share of high intensity towards the ball | **−0.36 [−0.59, −0.12]** | +0.07 [−0.22, +0.25] |
| share of high intensity towards own goal | **+0.36 [+0.12, +0.66]** | +0.02 [−0.24, +0.34] |

Direction is robust to the angle threshold (cos 0.3 / 0.5 / 0.7: towards the ball −0.27 / −0.36 / −0.42;
towards the goal +0.30 / +0.36 / +0.39, all with a CI far from 0).

**Reading.** Pressing the carrier is a matter of *how much* a team runs: more high intensity and sprints.
Covering passing lanes does not depend on how much a team runs but on *where*: the teams that cover
best devote a larger share of their intense running to recovering towards their own goal, and
a smaller one to attacking the ball. This is consistent with the two channels (coverage → fewer shots,
pressure → ball recovery).

**Caveats.** In the tracking the relationship is partly mechanical: the same speeds enter the computation
of the intercept times. The season level is not (other matches, SkillCorner's own calculation)
and confirms the volume → pressure link, but does not contain direction. 13 teams and 40
team-matches: descriptive, not causal results; several tests on the same tables.
