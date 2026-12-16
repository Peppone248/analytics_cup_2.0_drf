# Numbers outside `reproduce.py`

`reproduce.py` writes the main results to `out/run/`. Two numbers in the README come from the
scripts below. Run them from the repository root, after `reproduce.py`, with the open data in
`../opendata`.

## Coverage against who touches the ball first (AUROC 0.87, 14,925 passes)

```
python DRS/drsframe/research/aerial_passes/aerial_diagnostics.py --data ../opendata/data/matches --out out/aerial_passes.csv
python DRS/drsframe/research/aerial_passes/validate_aerial_coverage.py --data ../opendata/data/matches --passes out/aerial_passes.csv --out out/aerial_coverage_validation.csv
```

Read the `[all]` block, row `C_ground` (ground-ball geometry, the default).

## Shots and DRF against the opponent's strength (39 team-matches)

```
python DRS/drsframe/research/load_vs_response/test_B.py
```

In section B2: the line `shots conceded vs opp_danger_other` gives rho = +0.37 (p = 0.02), and
`DRF vs opp_danger_other` gives rho = +0.08.

The other folders hold exploratory work; each has its own notes or script docstrings.
