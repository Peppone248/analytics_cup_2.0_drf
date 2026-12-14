# Load against response: why does the DRF fall with load?

Exploratory tests (24 November 2026) on the drsframe v0.2 run in `out/run/`
(620,378 frames, 27,982 attacks, 40 team-matches). They are not part of the pipeline.

Run from the repo root: `python DRS/drsframe/research/load_vs_response/test_A.py`
(option `--run` for another results folder). They need `pyarrow`, `scipy`, `statsmodels`.

Starting point: DRF vs load (mean danger suffered) ρ = −0.24 (p 0.13); DRF_opt ρ = −0.33 (p 0.04).

| test | question | outcome |
|---|---|---|
| A | Is X̂ more wrong on dangerous attacks? | **No.** Error within ±2% in every decile of X̂; per team-match X = 1.11·X̂, CI [0.91, 1.31] |
| B1 | Does defending badly before an attack raise its measured danger? | **Yes.** Runs −0.10 log-danger per SD of R_pre (p 4e-5); possessions −0.03 (p 2e-6) |
| B2 | With an exogenous load (the opponent's attacking strength in the other matches)? | DRF ρ = **+0.08** (p 0.63): the correlation disappears |
| C | Does the response drop after 10' of siege? | **No.** −0.01 SD, CI [−0.10, +0.08]; placebo 10' later 0.00; no drop with the minute |

Reading: the DRF does not depend on load. The weak negative correlation arises because
the measured danger (EPV, xThreat) also sees the defence.

Open question: DRF_opt vs X̂ conceded by the opponent in the other matches ρ = −0.41 (p 0.009).
X̂ knows the attacking situation but not who is attacking. A fragile hint (n = 39, 1 test out of 4).
