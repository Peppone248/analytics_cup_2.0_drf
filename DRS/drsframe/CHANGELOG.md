# Changelog

Each entry: what changes, why, and the number that justifies it (or refutes it).

## [0.3.0] — 2026-11-27

### Robustness and validation (details and scripts in `research/`)
- **Who wins the ball**: the target's coverage in the frame before the kick predicts who touches
  the ball first, AUROC 0.87 on 14,925 passes (ground passes 0.85). A direct validation of the
  geometry, not mediated by the shot.
- **Parameters** (`research/parameters`): maximum speed measured on the tracking 7.7 m/s, which
  matches the SkillCorner seasonal psv99 (7.85). Fitting on who wins the ball (grid, nested
  selection by match, model with acceleration) improves the single pass (AUROC 0.848 → 0.854) but
  worsens the team metric (split-half DRF_opt 0.73 → 0.61). The literature parameters stay; the
  conclusions hold in all 4 variants tried.
- **Without Auckland** (7 matches out of 20): run → shot OR 0.854 (p 0.02), options → shot 0.895,
  carrier → turnover 1.25. Only possession → shot loses significance (p 0.14).
- **Load**: the measured danger also sees the defence (defending badly before a run raises its
  danger, p 4e-5). With an external load (the opponent's attacking strength in the other matches)
  DRF and load are uncorrelated (+0.08). X̂ calibrated within ±2% per decile.
- **Running vs channels** (`research/seasonal`): the volume of high-intensity off-possession running
  explains the pressure on the carrier (season ρ 0.75–0.77; matches β +0.53, also across different
  halves and without speed; holds under Holm). Coverage of the passing lines does not depend on
  volume but on direction: more running towards one's own goal, less towards the ball (β ±0.36;
  without speed ±0.30). Not mechanical, but at the edge of significance.
- **Representativeness**: league means equal to the season; the tactical profile of single teams
  cannot be derived from 2–3 matches (match noise is 1.4–9 times the differences between teams).

### Code
- `config.py` / `geometry.py`: research options, all off (the default reproduces v0.2, identical
  coverage): `aerial` + `aerial_mode` (aerial pass, "v1" or "race"), `accel` (arrival time with
  acceleration), `defender_velocity` (positions only).
- `build.py`: the state cache recomputes itself if the configuration or the format changes (config
  fingerprint saved in the file). Before, an old cache was silently reused.
- `scripts/reproduce.py`: full reproduction from scratch (data and LFS check, pipeline, figures,
  placebo, video, tests), cross-platform. `scripts/make_figures.py`: figures from `out/`.
- `pyproject.toml` at the repo root: `pip install -e .` installs the package (before, the file was
  inside the package and installed nothing). `requirements-lock.txt` with the versions tried.
- `drst` archived; the load is computed only inside drsframe (`load.py`).

### Staff video
- New "coach's tactics board" style (`staff_video.py`, rules in `DESIGN.md`): flat green pitch,
  pieces in the **real shirt colours** (from `match.json`) that change only if they get confused
  with the pitch, with the red of the free lines, or with the other team (perceptual distance
  < 150; in the open data: Western Sydney, Western United, Macarthur, Brisbane). The pitch answers
  a single question, who is free and who follows them: players far from the action faded,
  **pairings** as a dark line with the real distance, **free passing lines** as a red corridor
  with an arrow from the ball. Fixed framing on the action zone, overlapping pieces separated in
  the drawing, legend of the marks. A single font, IBM Plex Sans Condensed in three weights
  (SIL OFL licence, included). Text in **English**.
- Readability pass (frontend-design and dataviz skills): a single type scale (12/15/19/24/30/48
  pt); text always in ink, colour only on the marks; worse/normal/better as a validated diverging
  scale (red, grey, blue: CVD separation 9.0, the previous green was 4.0); red arrow of the free
  lines with a chalk border (red on green measured 1.03:1); space-conceded bar also on the title
  card and on the comparison card.
- `drsframe video --top N`: the N most significant episodes of the whole league
  (`highlights.pick_league_episodes`): critical (high danger and response worse than expected),
  with an observed reference, ordered by danger x response; the choice does not look at the
  outcome. Variety: at most 2 per match, 3 per team, 2 per attack type (without this limit 5 out of
  10 were crosses, the case where the ground-only geometry is least reliable). Default top 10:
  8 matches, 7 teams, 6 attack types, 5 shots; a 5.6-minute montage.

### Aerial pass: tried, not solved
- 2,894 aerial passes (18%), recognised from the ball's z (94% against `high_pass`, 0.5% false
  alarms); `high_pass` exists only on the successful ones, 60% of the failed ones are aerial.
- Two variants (ball + margin; race against whoever plays the ball): they slightly improve who wins
  the aerial ball (0.624 → 0.648) but not the freedom of the runners in behind nor the stability.
  Declared limit.

## [0.2.0] — 2026-10-21

### F1 · Response channels
- `exposure.py` already splits X into `X_opt` (uncovered passing options) and `X_car` (space at
  the carrier). `expected.add_expected` now estimates an expectation per channel (same
  attack-only context, same GroupKFold) → `R_opt`, `R_car`. `rank.py` adds `DRF_opt`, `DRF_car`.
- `validate.channel_test`: logistic regression with both channels, measured in the 2 s before the
  event.
- Result (20 matches): the channels are orthogonal (r = 0.01) and do different jobs.
  | attack | outcome | OR options | OR carrier |
  |---|---|---:|---:|
  | run | targeted / received | 0.99 / 0.98 (ns) | 1.03 / 1.02 (ns) |
  | run | shot | **0.90** (p 0.002) | 0.91 (p 0.07) |
  | possession | shot | **0.94** (p 0.03) | 0.95 (ns) |
  | possession | turnover | 1.01 (ns) | **1.24** (p 6e-9) |
  Covering the options prevents shots; pressing the carrier wins the ball back.
- Split-half per team: `DRF_opt` **0.73**, `DRF` 0.61, `DRF_car` 0.53, shots conceded 0.36.
  Coverage of the options is the most stable team trait measured so far.

### F3 · Per-match delta (leave-one-match-out)
- `validate.lomo_delta` / `lomo_all`: for each excluded match, a base logistic regression and one
  with the response terms estimated on the other 19, evaluated on the excluded match.
  | test | log-loss improves | AUROC improves |
  |---|---:|---:|
  | run → shot, + R (before the run) | **14/20** | 13/20 |
  | run → shot, + channels | 13/20 | **15/20** |
  | run → received, + R | 1/20 | 7/20 |
  | possession → shot, + R | 9/20 | 10/20 |
  | possession → turnover, + carrier channel | 13/20 | **16/20** (median ΔAUROC +0.038) |
- Reading: the dissociation holds also match by match (received 1/20). On possessions the
  response does **not** generalise to the shot: the pooled result (OR 0.88) was driven by a few
  matches. It has to be said in the paper.

### F4 · Load versus response
- `load.py`: load per team-match from the stress of `drst` (`runs_with_stress.parquet`), with an
  internal fallback on mean X̂.
- `figures.fig_load_response` (`docs/fig3_load_vs_response.png`): 13 teams on two axes, plus the
  panel "what today's metric correlates with".
- Team-match, Spearman with the drst load: **shots conceded +0.71**, DRF −0.32. Shots conceded
  mostly measure how much you were attacked.
- Direct labels with collision-avoiding placement (`_place_labels`).

### F6 · Best observed response (`analogs.py`)
- For each attack: analogues = same type and subtype, similar attack context at the start
  (X̂ features + position of the protagonist), X̂ within a factor 1.5, **another match and another
  team**. Best = highest R (never chosen by outcome). Fewer than 5 analogues = "no reference".
- Support with the subtype constraint (the first October estimate had none): runs 67% (critical
  **61%**), possessions 64% (critical only **21%**).
- `validate.analog_test`: the comparison with the analogues explains shots **better** than the
  model's expectation. AIC runs 3531 (R) → 3516 (analogues); possessions 2905 → 2890.
  Together in the same model the effect passes to the analogues: OR 0.74 (p 0.002) runs,
  0.61 (p < 1e-5) possessions. R and the comparison with the analogues correlate 0.78–0.81.
- Reading: the observed reference is a finer local expectation (same subtype, same protagonist
  position). It is also what makes the video prescriptive.

### F2 · Placebo: the defence of another moment (`placebo.py`)
- For each frame the positions of the defending team are replaced with its positions 90 s (and
  300 s) earlier, in the same half; attack, ball and possession stay real. Full recomputation:
  geometry, exposure, OOF expectation, response, tests.
- All effects go back to ~1:
  | test | real | placebo 90 s | placebo 300 s |
  |---|---:|---:|---:|
  | run → shot, R before the run | 0.86 (p 0.001) | 1.00 (p 0.99) | 1.01 (p 0.91) |
  | possession → shot, R before | 0.93 (p 0.02) | 1.01 (p 0.77) | 1.05 (p 0.15) |
  | run → shot, options channel | 0.90 (p 0.002) | 1.01 (p 0.91) | 1.01 (p 0.93) |
  | possession → turnover, carrier channel | 1.24 (p 6e-9) | 1.01 (p 0.79) | 1.03 (p 0.05) |
- R is not reading the attack nor the average shape of the team: it needs the defence of that
  moment. `scripts/run_placebo.py`.

### F7 · Staff video (`staff_video.py`, `cli video --style staff`)
- A single measure in words: **space conceded as a multiple of normal** (X / X̂), and the two
  channels in the same language (space at the carrier, uncovered passing lines). Bands: < 0.8×
  better, 0.8–1.25× normal, > 1.25× worse; saturation shown as ≥4×.
- On the pitch only what is needed: the protagonist with name and trail, their marker, the two
  most uncovered options; the other markings are thin lines. Team-colour legend at the top.
- Slow motion on the action and a **freeze frame** at the moment of maximum space conceded, with
  at most three automatic sentences ("#44 nobody marks him · nearest #17 at 12 m").
- Title card with the verdict, then the clip, then **how the team with the best observed response
  defended it** and a side-by-side comparison card with the reason for the difference. Without
  enough analogues it says so ("no reliable reference").
- For each episode also the PNG freeze frame for slides and a CSV index with the reading.
- The chosen episodes favour the critical ones with a reference available.

### Packaging
- `reproduce.sh` (data → tests → pipeline → placebo → figures → video; later replaced by
  `scripts/reproduce.py`), MIT `LICENSE`, v0.2.0.

### F5 · Tests on hand-built scenes (`tests/test_scenes.py`)
- 2 against 1, defender on the passing line, near/far pressure, back-pass at zero value, goal
  side, marking hysteresis, channels that sum to the total.
- **A real limit found**: a runner behind a flat line comes out covered, because the model knows
  only the ground pass (a ground pass through a 10 m gap really is interceptable). Kept as
  `xfail(strict=True)`: when the aerial pass arrives the test will pass and will signal to remove
  the xfail.

## [0.1.0] — 2026-10-20 · baseline

- Frame-by-frame geometry: time-to-intercept, coverage of the options (reception point or passing
  line), pressure on the carrier, Hungarian goal-side marking.
- Exposure X(t), expectation X̂(t) from the attack alone (GroupKFold by match), response
  R = X̂ − X.
- Attacks suffered (`player_possession`, `off_ball_run`) with danger as a z-score.
- Within-match ranking: episodes, teams (DRF), defenders (LOO, adjusted for role).
- 2D video of the critical episodes.
- Results: response OR on shot 0.83–0.88 (0.86 pre-event); split-half DRF 0.61; frame-level null
  ΔAUROC +0.0005 [−0.0007, +0.0017].
