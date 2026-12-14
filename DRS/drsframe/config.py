"""Model configuration. Every parameter is a documented modelling choice:
changing it changes the metric, so it has to be reported."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict


@dataclass
class Config:
    # --- tracking ---------------------------------------------------------
    fps: float = 10.0                 # SkillCorner broadcast tracking
    smooth_frames: int = 5            # moving average over positions before computing speeds
    max_speed_cap: float = 12.0       # m/s, anything above is tracking noise

    # --- time-to-intercept (Spearman 2018; Bekkers 2025, Pressing Intensity) --
    reaction_time: float = 0.7        # s, the defender keeps their current velocity
    v_max: float = 7.0                # m/s, top running speed
    defender_velocity: bool = True    # False: arrival times from positions only (research test)
    accel: float | None = None        # m/s^2; None = goes straight to v_max (v0.2). With a value the
                                      # defender starts from their velocity towards the point and accelerates
    sigma: float = 0.45               # s, logistic uncertainty on the arrival time
    ball_speed: float = 15.0          # m/s, mean speed of a ground pass
    kick_time: float = 0.3            # s, pass execution time
    reception_slack: float = 0.5      # s, the defender contests the pass if they arrive within this margin
    lane_points: int = 8              # points sampled along the passing line
    carrier_pressure_T: float = 1.5   # s, Pressing Intensity threshold for the carrier

    # --- aerial pass (research/aerial_passes, 2,713 aerial passes in the 20 matches) ---
    aerial: bool = False              # True: coverage = min(ground, aerial). Default False = v0.2:
                                      # the two tests (research/aerial_passes) do not improve the metric
    air_time_intercept: float = 1.27  # s, aerial flight time: t = a + b * distance
    air_time_per_m: float = 0.041     # s/m (observed median; residual sd ~1 s)
    air_proj_cap: float = 3.0         # s, the target runs for the whole flight (35-50 m long balls: 2.8 s)
    aerial_mode: str = "race"         # "race": race against whoever plays the ball; "v1": ball + margin
    air_duel: float = 1.0             # value of a defender if the target also arrives in time
                                      # (estimated: 1.0, the data do not support a duel discount)

    # --- marking ---------------------------------------------------------
    mark_goal_side_offset: float = 1.5  # m, ideal marking point towards the defender's own goal
    mark_max_distance: float = 12.0     # m, beyond this the defender is zonal (not assigned)
    mark_hysteresis: float = 2.0        # m, bonus for keeping the previous assignment

    # --- position value --------------------------------------------
    value_bandwidth: float = 4.0      # m, Nadaraya-Watson kernel on the EPV surface
    value_grid_step: float = 1.0      # m

    # --- exposure -------------------------------------------------------
    include_carrier: bool = True      # carrier exposure (value x (1 - pressure))
    project_attackers: bool = True    # project the attacker to where they will be when the ball arrives

    # --- expected model --------------------------------------------------
    n_folds: int = 5                  # GroupKFold by match_id
    train_stride: int = 5             # one frame in five (2 Hz) to reduce autocorrelation
    random_state: int = 42
    context_phase: bool = False       # SkillCorner possession phase in the context: OFF, it is labelled
                                      # after the fact (e.g. "finish") and absorbs part of the defensive effect

    # --- events and ranking --------------------------------------------------
    shot_horizon_s: float = 5.0       # window for "shot within K seconds" (validation)
    event_pre_s: float = 1.0          # defensive response window: event start - pre
    event_post_s: float = 0.0         #                                  event end + post
    z_weight_floor: float = 0.0       # minimum weight of an event in the weighted mean

    # --- video -------------------------------------------------------------
    video_fps: int = 10
    video_dpi: int = 110

    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)
