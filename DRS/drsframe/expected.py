"""Expected exposure from the attack context alone, out-of-fold (GroupKFold by match_id).

Idea (statistical "ghosting", cf. Le et al. 2017; Teranishi et al. 2025): given the
attacking configuration in a frame (ball, attacker positions and velocities,
possession phase), how much exposure does an average league defence concede?
The features do NOT contain defender positions, so

    R(t) = Xhat(t) - X(t)

is the part of the exposure explained by the defence: positive = the defence concedes
less than the average defence in the same attacking situation.

The model is trained on one frame every `train_stride` (reduces autocorrelation) and
predicts every frame of the held-out fold: no match contributes to its own expectation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

from .config import Config

PHASES = ["build_up", "create", "finish", "direct", "quick_break", "transition",
          "chaotic", "set_play"]


def context_matrix(frames: pd.DataFrame, use_phase: bool = False) -> pd.DataFrame:
    """Context features: ball and attackers only. The SkillCorner phase is excluded by
    default because it is labelled after the fact (a phase becomes "finish" partly because
    the defence let the attack reach the shooting zone)."""
    cols = [c for c in frames.columns if c.startswith("c_") and c != "c_ip_phase"]
    X = frames[cols].astype(float).copy()
    if use_phase:
        ph = frames["c_ip_phase"].astype(str)
        for p in PHASES:
            X[f"ph_{p}"] = (ph == p).astype(float)
    return X


def fit_expected(frames: pd.DataFrame, cfg: Config | None = None, target: str = "X",
                 verbose: bool = True) -> tuple[np.ndarray, pd.DataFrame]:
    cfg = cfg or Config()
    Xc = context_matrix(frames, cfg.context_phase)
    y = frames[target].to_numpy(float)
    groups = frames["match_id"].to_numpy()
    oof = np.full(len(frames), np.nan)
    rep = []
    n_groups = len(np.unique(groups))
    gkf = GroupKFold(n_splits=min(cfg.n_folds, n_groups))
    for k, (tr, te) in enumerate(gkf.split(Xc, y, groups)):
        tr_s = tr[:: cfg.train_stride]
        mdl = HistGradientBoostingRegressor(
            loss="poisson", max_iter=400, learning_rate=0.06, max_leaf_nodes=31,
            min_samples_leaf=80, l2_regularization=1.0, random_state=cfg.random_state,
        )
        mdl.fit(Xc.iloc[tr_s], y[tr_s])
        oof[te] = mdl.predict(Xc.iloc[te])
        r2 = 1 - np.mean((y[te] - oof[te]) ** 2) / np.var(y[te])
        sp = pd.Series(y[te]).corr(pd.Series(oof[te]), method="spearman")
        rep.append(dict(fold=k, n_train=len(tr_s), n_test=len(te),
                        test_matches=len(np.unique(groups[te])), r2=r2, spearman=sp))
        if verbose:
            print(f"  fold {k}: R2={r2:.3f} spearman={sp:.3f}", flush=True)
    return oof, pd.DataFrame(rep)


CHANNELS = {"opt": "X_opt", "car": "X_car"}


def add_expected(frames: pd.DataFrame, cfg: Config | None = None, verbose: bool = True) -> pd.DataFrame:
    """Add total and per-channel Xhat/R. Return the fold report of the total model.

    Response channels (orthogonal by construction of the data, corr ~0.01):
      R_opt = Xhat_opt - X_opt   coverage of the passing options
      R_car = Xhat_car - X_car   pressure on the carrier
    Each channel has its own expectation, estimated out-of-fold from the same attack context.
    """
    cfg = cfg or Config()
    frames["Xhat"], rep = fit_expected(frames, cfg, verbose=verbose)
    frames["R"] = frames["Xhat"] - frames["X"]
    for k, col in CHANNELS.items():
        frames[f"Xhat_{k}"], _ = fit_expected(frames, cfg, target=col, verbose=False)
        frames[f"R_{k}"] = frames[f"Xhat_{k}"] - frames[col]
    return rep
