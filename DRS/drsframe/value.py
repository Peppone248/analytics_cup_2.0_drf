"""Position value V(x, y): how much it is worth to have the ball at that point.

Fitted non-parametrically on the EPV that SkillCorner provides at the start of every
player_possession (`possession_epv_for_start`, probability of scoring in the possession),
at the position where the possession starts (event coordinates, already oriented towards +x).

Estimator: Nadaraya-Watson with a Gaussian kernel, data mirrored on |y| (pitch
symmetry), evaluated on a 1 m grid and bilinearly interpolated. It is the analogue of
an xT grid (Singh 2018) but smooth and without arbitrary bins.

The value does not use defender positions: it measures the potential of the zone, while
the defence enters only through coverage (geometry.py). This separation is what makes
the residual of the expected model interpretable as a defensive response.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator


@dataclass
class ValueSurface:
    xs: np.ndarray
    ys: np.ndarray       # only |y| >= 0
    grid: np.ndarray     # (len(xs), len(ys))
    n_obs: int

    def __post_init__(self):
        self._f = RegularGridInterpolator(
            (self.xs, self.ys), self.grid, bounds_error=False, fill_value=None
        )

    def __call__(self, x, y):
        x = np.asarray(x, dtype=np.float64)
        y = np.abs(np.asarray(y, dtype=np.float64))
        shape = x.shape
        pts = np.stack([
            np.clip(x.ravel(), self.xs[0], self.xs[-1]),
            np.clip(y.ravel(), self.ys[0], self.ys[-1]),
        ], axis=1)
        out = self._f(np.nan_to_num(pts, nan=self.xs[0]))
        out = np.where(np.isnan(x.ravel()) | np.isnan(y.ravel()), 0.0, out)
        return np.clip(out, 0.0, 1.0).reshape(shape)


def possession_epv_table(events: pd.DataFrame) -> pd.DataFrame:
    pp = events[(events["event_type"] == "player_possession")]
    pp = pp[["match_id", "x_start", "y_start", "possession_epv_for_start"]].dropna()
    return pp.rename(columns={"possession_epv_for_start": "epv"})


def fit_value_surface(
    epv_table: pd.DataFrame,
    pitch_length: float = 105.0,
    pitch_width: float = 68.0,
    bandwidth: float = 4.0,
    step: float = 1.0,
) -> ValueSurface:
    x = epv_table["x_start"].to_numpy(float)
    y = np.abs(epv_table["y_start"].to_numpy(float))
    v = epv_table["epv"].to_numpy(float)
    # mirror on y=0 so the central band is not underestimated (kernel cut at the edge)
    x2 = np.concatenate([x, x])
    y2 = np.concatenate([y, -y])
    v2 = np.concatenate([v, v])
    xs = np.arange(-pitch_length / 2, pitch_length / 2 + step, step)
    ys = np.arange(0, pitch_width / 2 + step, step)
    grid = np.zeros((len(xs), len(ys)))
    h2 = 2 * bandwidth ** 2
    for i, gx in enumerate(xs):
        wx = np.exp(-((x2 - gx) ** 2) / h2)
        keep = wx > 1e-6
        if not keep.any():
            continue
        dy = (y2[keep][None, :] - ys[:, None]) ** 2
        w = wx[keep][None, :] * np.exp(-dy / h2)
        num = (w * v2[keep][None, :]).sum(axis=1)
        den = w.sum(axis=1)
        grid[i] = np.where(den > 1e-3, num / np.maximum(den, 1e-12), np.nan)
    # zones without data (behind the goal, extreme corners): value of the nearest column
    grid = pd.DataFrame(grid).ffill().bfill().T.ffill().bfill().T.to_numpy()
    return ValueSurface(xs=xs, ys=ys, grid=grid, n_obs=len(x))
