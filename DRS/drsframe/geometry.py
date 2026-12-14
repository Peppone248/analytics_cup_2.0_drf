"""Frame-by-frame defensive geometry.

For every frame with a team in possession (from phases_of_play):

1. **orientation**: everything is rotated by 180 degrees when the team in possession attacks
   from right to left, so the attack always goes towards +x and the defended goal is (L/2, 0);
2. **time-to-intercept** (Spearman 2018, Bekkers 2025 *Pressing Intensity*):
       T_i(q) = t_r + |p_i + v_i t_r - q| / v_max
   the time defender i needs to reach point q while keeping their current velocity for
   t_r seconds; turned into a probability with a logistic of scale sigma;
3. **coverage of a passing option** j: the defender contests it if they reach the
   reception point q_j by the time the ball arrives (+ margin) or if they cut the ball->q_j
   passing line before the ball does. C_j = 1 - prod_i (1 - p_ij);
   **aerial pass** (cfg.aerial): the line cannot be cut, only arrival at the reception
   point within the observed flight time t_air = a + b * d counts. The option is worth as
   much as the less covered of the two deliveries (the attacker picks the better one for
   them): C_j = min(C_j^ground, C_j^aerial), and p_ij is the one of the chosen delivery, so
   the LOO in exposure.py stays exact;
4. **marking**: Hungarian assignment of outfield defenders -> outfield attackers,
   cost = distance from the ideal marking point (goal side), "zonal" option beyond a
   maximum distance, hysteresis to stabilise the assignment over time.

The quantities that depend on position value (exposure) are computed afterwards,
in exposure.py, so the value surface can be refitted per fold without recomputing
the geometry.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.optimize import linear_sum_assignment

from .config import Config
from .io import MatchData, phase_per_frame

NSLOT = 11


@dataclass
class FrameState:
    """Oriented geometric state of the valid frames of a match.

    All coordinates are in the system of the team in possession (attacking towards +x).
    Empty slots have id -1 and NaN position.
    """
    match_id: int
    pitch_length: float
    pitch_width: float
    frame: np.ndarray        # (T,)
    period: np.ndarray       # (T,)
    sign: np.ndarray         # (T,) +1 if the attack goes towards +x in the absolute system
    att_team: np.ndarray     # (T,)
    def_team: np.ndarray     # (T,)
    phase_index: np.ndarray  # (T,)
    ip_phase: np.ndarray     # (T,) object
    oop_phase: np.ndarray    # (T,) object
    ball: np.ndarray         # (T, 3) oriented
    ball_vel: np.ndarray     # (T, 2)
    A: np.ndarray            # (T, 11, 2) attackers
    Av: np.ndarray           # (T, 11, 2)
    Aid: np.ndarray          # (T, 11)
    Agk: np.ndarray          # (T, 11) bool
    D: np.ndarray            # (T, 11, 2) defenders
    Dv: np.ndarray
    Did: np.ndarray
    Dgk: np.ndarray
    carrier: np.ndarray      # (T,) attacker slot in possession, -1 if the ball is loose/in flight
    Q: np.ndarray            # (T, 11, 2) projected reception point for every attacker
    p_int: np.ndarray        # (T, 11 att, 11 def) probability that the defender contests the option
    cover: np.ndarray        # (T, 11) coverage C_j
    air_mode: np.ndarray     # (T, 11) bool: the option is less covered if served in the air
    p_carrier: np.ndarray    # (T, 11 def) probability of reaching the carrier within T_press
    press_carrier: np.ndarray  # (T,) total pressure on the carrier
    mark: np.ndarray         # (T, 11 def) marked attacker slot, -1 = zonal / goalkeeper
    d_ball: np.ndarray       # (T, 11 def) defender-ball distance
    d_mark: np.ndarray       # (T, 11 def) defender to marked-attacker distance
    d_ideal: np.ndarray      # (T, 11 def) distance from the ideal marking point
    goal_side: np.ndarray    # (T, 11 def) 1 if closer to the goal than the marked attacker

    @property
    def n(self) -> int:
        return len(self.frame)

    @property
    def goal(self) -> np.ndarray:
        """Defended (attacked) goal in the oriented system."""
        return np.array([self.pitch_length / 2.0, 0.0], dtype=np.float32)


# ---------------------------------------------------------------------------
# vector primitives
# ---------------------------------------------------------------------------

def logistic_time(dt: np.ndarray, sigma: float) -> np.ndarray:
    """P(arrival in time) given the margin dt = t_ball - t_defender (seconds)."""
    k = np.pi / (np.sqrt(3.0) * sigma)
    return 1.0 / (1.0 + np.exp(-k * np.clip(dt, -30, 30)))


def time_to_point(Dp: np.ndarray, Dv: np.ndarray, target: np.ndarray, cfg: Config) -> np.ndarray:
    """Arrival time of the defenders at one or more points.

    Dp, Dv: (..., nd, 2); target: (..., m, 2) -> (..., m, nd)

    cfg.accel None: after the reaction the defender goes straight to v_max (Spearman 2018).
    cfg.accel > 0 : starts from the component of their velocity towards the point (u0 in [0, v_max])
                    and accelerates at cfg.accel up to v_max, then continues at constant speed.
    """
    if not cfg.defender_velocity:      # research test: positions only, stationary defenders
        Dv = np.zeros_like(Dv)
    start = Dp + Dv * cfg.reaction_time                       # (..., nd, 2)
    diff = target[..., :, None, :] - start[..., None, :, :]   # (..., m, nd, 2)
    d = np.linalg.norm(diff, axis=-1)
    if cfg.accel is None:
        return cfg.reaction_time + d / cfg.v_max
    e = diff / np.maximum(d, 1e-9)[..., None]
    u0 = np.clip(np.sum(Dv[..., None, :, :] * e, axis=-1), 0.0, cfg.v_max)
    t_acc = (cfg.v_max - u0) / cfg.accel
    d_acc = u0 * t_acc + 0.5 * cfg.accel * t_acc ** 2
    t_short = (-u0 + np.sqrt(u0 ** 2 + 2 * cfg.accel * d)) / cfg.accel
    t_long = t_acc + (d - d_acc) / cfg.v_max
    return cfg.reaction_time + np.where(d <= d_acc, t_short, t_long)


def _velocity(pos: np.ndarray, frame: np.ndarray, cfg: Config) -> np.ndarray:
    """Speeds on smoothed absolute positions; NaN across frame gaps."""
    sm = pos.copy()
    nan = np.isnan(sm)
    filled = np.where(nan, 0.0, sm)
    cnt = uniform_filter1d((~nan).astype(np.float32), cfg.smooth_frames, axis=0, mode="nearest")
    sm = uniform_filter1d(filled, cfg.smooth_frames, axis=0, mode="nearest") / np.maximum(cnt, 1e-6)
    sm[nan] = np.nan
    v = np.full_like(sm, np.nan)
    dt = 2.0 / cfg.fps
    v[1:-1] = (sm[2:] - sm[:-2]) / dt
    gap = np.zeros(len(frame), dtype=bool)
    gap[1:-1] = (frame[2:] - frame[:-2]) != 2
    v[gap] = np.nan
    speed = np.linalg.norm(v, axis=-1, keepdims=True)
    v = np.where(speed > cfg.max_speed_cap, v * cfg.max_speed_cap / np.maximum(speed, 1e-6), v)
    return np.nan_to_num(v, nan=0.0)


def _team_slots(pos, vel, players, team_ids, rows, teams_per_row):
    """Fill the 11 slots for the given team, row by row."""
    T = len(rows)
    P = np.full((T, NSLOT, 2), np.nan, dtype=np.float32)
    V = np.zeros((T, NSLOT, 2), dtype=np.float32)
    I = np.full((T, NSLOT), -1, dtype=np.int64)
    G = np.zeros((T, NSLOT), dtype=bool)
    pid = players["id"].to_numpy()
    gk = players["is_gk"].to_numpy()
    for team in np.unique(teams_per_row):
        sel = np.where(teams_per_row == team)[0]
        cols = np.where(team_ids == team)[0]
        sub = pos[rows[sel]][:, cols]                       # (n, nt, 2)
        present = ~np.isnan(sub[..., 0])
        order = np.argsort(~present, axis=1, kind="stable")[:, :NSLOT]
        k = order.shape[1]
        take = np.take_along_axis(sub, order[..., None], axis=1)
        okp = np.take_along_axis(present, order, axis=1)
        P[sel, :k] = np.where(okp[..., None], take, np.nan)
        V[sel, :k] = np.take_along_axis(vel[rows[sel]][:, cols], order[..., None], axis=1)
        I[sel, :k] = np.where(okp, pid[cols][order], -1)
        G[sel, :k] = np.where(okp, gk[cols][order], False)
    return P, V, I, G


# ---------------------------------------------------------------------------
# state construction
# ---------------------------------------------------------------------------

def build_frame_state(md: MatchData, cfg: Config | None = None, chunk: int = 4000) -> FrameState:
    cfg = cfg or Config()
    ph = phase_per_frame(md)
    ball_ok = ~np.isnan(md.ball[:, 0])
    valid = (ph["att_team"].to_numpy() >= 0) & ball_ok
    rows = np.where(valid)[0]

    vel = _velocity(md.pos, md.frame, cfg)
    bvel = _velocity(md.ball[:, None, :2], md.frame, cfg)[:, 0]

    att = ph["att_team"].to_numpy()[rows]
    deft = np.where(att == md.home_id, md.away_id, md.home_id)
    side = ph["att_side"].to_numpy()[rows]
    sign = np.where(side == "left_to_right", 1.0, -1.0).astype(np.float32)

    team_ids = md.players["team_id"].to_numpy()
    A, Av, Aid, Agk = _team_slots(md.pos, vel, md.players, team_ids, rows, att)
    D, Dv, Did, Dgk = _team_slots(md.pos, vel, md.players, team_ids, rows, deft)
    s3 = sign[:, None, None]
    A, Av, D, Dv = A * s3, Av * s3, D * s3, Dv * s3
    ball = md.ball[rows].copy()
    ball[:, :2] *= sign[:, None]
    bv = bvel[rows] * sign[:, None]

    carrier = _carrier_slots(md, rows, Aid, A, ball)

    st = FrameState(
        match_id=md.match_id, pitch_length=md.pitch_length, pitch_width=md.pitch_width,
        frame=md.frame[rows], period=md.period[rows], sign=sign,
        att_team=att, def_team=deft,
        phase_index=ph["phase_index"].to_numpy()[rows],
        ip_phase=ph["ip_phase"].to_numpy()[rows], oop_phase=ph["oop_phase"].to_numpy()[rows],
        ball=ball, ball_vel=bv, A=A, Av=Av, Aid=Aid, Agk=Agk, D=D, Dv=Dv, Did=Did, Dgk=Dgk,
        carrier=carrier,
        Q=np.full_like(A, np.nan), p_int=np.zeros((len(rows), NSLOT, NSLOT), np.float32),
        cover=np.zeros((len(rows), NSLOT), np.float32),
        air_mode=np.zeros((len(rows), NSLOT), bool),
        p_carrier=np.zeros((len(rows), NSLOT), np.float32),
        press_carrier=np.zeros(len(rows), np.float32),
        mark=np.full((len(rows), NSLOT), -1, np.int64),
        d_ball=np.full((len(rows), NSLOT), np.nan, np.float32),
        d_mark=np.full((len(rows), NSLOT), np.nan, np.float32),
        d_ideal=np.full((len(rows), NSLOT), np.nan, np.float32),
        goal_side=np.full((len(rows), NSLOT), np.nan, np.float32),
    )
    for a in range(0, st.n, chunk):
        _coverage_chunk(st, slice(a, min(a + chunk, st.n)), cfg)
    _marking(st, cfg)
    return st


def _carrier_slots(md, rows, Aid, A, ball) -> np.ndarray:
    """Carrier: the tracking player_id if from the team in possession, otherwise
    the attacker closest to the ball within 2.5 m with the ball below 1.5 m."""
    T = len(rows)
    out = np.full(T, -1, dtype=np.int64)
    pp = md.poss_player[rows]
    hit = (Aid == pp[:, None]) & (pp[:, None] >= 0)
    has = hit.any(axis=1)
    out[has] = hit[has].argmax(axis=1)
    d = np.linalg.norm(A - ball[:, None, :2], axis=-1)
    d = np.where(np.isnan(d), np.inf, d)
    near = d.argmin(axis=1)
    low = np.nan_to_num(ball[:, 2], nan=0.0) < 1.5
    fb = (~has) & (d.min(axis=1) < 2.5) & low
    out[fb] = near[fb]
    return out


def _coverage_chunk(st: FrameState, sl: slice, cfg: Config) -> None:
    A, Av, D, Dv = st.A[sl], st.Av[sl], st.D[sl], st.Dv[sl]
    b = st.ball[sl, :2]
    n = A.shape[0]
    L, W = st.pitch_length, st.pitch_width

    # projected reception point: the attacker keeps running until the ball arrives
    dist_b = np.linalg.norm(A - b[:, None, :], axis=-1)                    # (n, 11)
    t_ball = cfg.kick_time + dist_b / cfg.ball_speed
    if cfg.project_attackers:
        t_proj = np.minimum(t_ball, 1.5)[..., None]
        Q = A + Av * t_proj
    else:
        Q = A.copy()
    Q[..., 0] = np.clip(Q[..., 0], -L / 2, L / 2)
    Q[..., 1] = np.clip(Q[..., 1], -W / 2, W / 2)
    dist_q = np.linalg.norm(Q - b[:, None, :], axis=-1)
    t_ball_q = cfg.kick_time + dist_q / cfg.ball_speed

    Dz = np.where(np.isnan(D), 1e4, D)                                   # empty slots very far away
    # 1) arrival at the reception point
    t_def_q = time_to_point(Dz, Dv, np.nan_to_num(Q, nan=1e4), cfg)       # (n, 11a, 11d)
    p_rec = logistic_time(t_ball_q[..., None] + cfg.reception_slack - t_def_q, cfg.sigma)

    # 2) cutting the passing line
    K = cfg.lane_points
    f = (np.arange(1, K + 1) / (K + 1)).astype(np.float32)               # (K,)
    lane = b[:, None, None, :] + f[None, None, :, None] * (Q - b[:, None, :])[:, :, None, :]
    lane = np.nan_to_num(lane, nan=1e4).reshape(n, NSLOT * K, 2)
    t_def_l = time_to_point(Dz, Dv, lane, cfg).reshape(n, NSLOT, K, NSLOT)
    t_ball_l = cfg.kick_time + f[None, None, :] * dist_q[..., None] / cfg.ball_speed
    p_lane = logistic_time(t_ball_l[..., None] - t_def_l, cfg.sigma).max(axis=2)

    p = np.maximum(p_rec, p_lane).astype(np.float32)
    dead = np.isnan(D[..., 0])[:, None, :].repeat(NSLOT, axis=1) | np.isnan(A[..., 0])[..., None]
    p[dead] = 0.0
    cover = 1.0 - np.prod(1.0 - np.clip(p, 0, 0.999), axis=2)

    # 3) aerial delivery: no line cut, only arrival at the point within the flight time.
    #    An aerial ball is played into space: the target runs for the whole flight, so they have
    #    their own reception point Q_air (projection up to cfg.air_proj_cap seconds).
    air = np.zeros(cover.shape, bool)
    if cfg.aerial:
        if cfg.project_attackers:
            t_air_a = cfg.air_time_intercept + cfg.air_time_per_m * dist_b
            Q_air = A + Av * np.minimum(t_air_a, cfg.air_proj_cap)[..., None]
        else:
            Q_air = A.copy()
        Q_air[..., 0] = np.clip(Q_air[..., 0], -L / 2, L / 2)
        Q_air[..., 1] = np.clip(Q_air[..., 1], -W / 2, W / 2)
        dist_qa = np.linalg.norm(Q_air - b[:, None, :], axis=-1)
        t_air_q = cfg.air_time_intercept + cfg.air_time_per_m * dist_qa
        t_def_qa = time_to_point(Dz, Dv, np.nan_to_num(Q_air, nan=1e4), cfg)
        if cfg.aerial_mode == "race":
            # race: the defender wins if they arrive before whoever plays the ball,
            # t_play = max(ball arrival, target arrival); no margin.
            # If the target is also in time the defender contests in a duel (air_duel).
            spd = np.linalg.norm(Av, axis=-1)
            disp = np.linalg.norm(Q_air - A, axis=-1)
            t_att = np.where(disp < 1e-6, 0.0, disp / np.maximum(spd, 1e-6))
            t_play = np.maximum(t_air_q, t_att)
            att_in_time = logistic_time(t_air_q - t_att, cfg.sigma)
            duel = 1.0 - (1.0 - cfg.air_duel) * att_in_time
            p_air = logistic_time(t_play[..., None] - t_def_qa, cfg.sigma) * duel[..., None]
        else:   # "v1": arrives within ball + margin
            p_air = logistic_time(t_air_q[..., None] + cfg.reception_slack - t_def_qa, cfg.sigma)
        p_air = np.nan_to_num(p_air, nan=0.0).astype(np.float32)
        p_air[dead] = 0.0
        cover_air = 1.0 - np.prod(1.0 - np.clip(p_air, 0, 0.999), axis=2)
        air = cover_air < cover
        p = np.where(air[..., None], p_air, p)
        cover = np.where(air, cover_air, cover)
        Q = np.where(air[..., None], Q_air, Q)   # the gain is computed where the ball arrives

    st.Q[sl] = Q
    st.p_int[sl] = p
    st.cover[sl] = cover
    st.air_mode[sl] = air

    # pressure on the carrier (Pressing Intensity: threshold T on the arrival time)
    t_def_b = time_to_point(Dz, Dv, b[:, None, :], cfg)[:, 0, :]         # (n, 11d)
    pc = logistic_time(cfg.carrier_pressure_T - t_def_b, cfg.sigma).astype(np.float32)
    pc[np.isnan(D[..., 0])] = 0.0
    st.p_carrier[sl] = pc
    st.press_carrier[sl] = 1.0 - np.prod(1.0 - np.clip(pc, 0, 0.999), axis=1)

    st.d_ball[sl] = np.linalg.norm(D - b[:, None, :], axis=-1)


def _marking(st: FrameState, cfg: Config) -> None:
    """Assignment of defender -> attacker to mark, frame by frame.

    Cost = distance of the defender from the ideal marking point m_j, cfg.mark_goal_side_offset
    metres from the attacker towards the defended goal. The dummy "zonal" option costs
    cfg.mark_max_distance: a defender farther than that from every ideal point does not mark.
    Hysteresis: keeping the previous frame's pair costs cfg.mark_hysteresis metres less.
    """
    G = st.goal
    prev = {}  # (def_id) -> att_id
    prev_frame = None
    for t in range(st.n):
        dslots = np.where((st.Did[t] >= 0) & ~st.Dgk[t])[0]
        aslots = np.where((st.Aid[t] >= 0) & ~st.Agk[t])[0]
        if len(dslots) == 0 or len(aslots) == 0:
            continue
        if prev_frame is not None and st.frame[t] - prev_frame > 1:
            prev = {}
        prev_frame = st.frame[t]
        Ap = st.A[t, aslots]
        to_goal = G[None, :] - Ap
        to_goal /= np.maximum(np.linalg.norm(to_goal, axis=1, keepdims=True), 1e-6)
        m = Ap + cfg.mark_goal_side_offset * to_goal
        Dp = st.D[t, dslots]
        cost = np.linalg.norm(Dp[:, None, :] - m[None, :, :], axis=-1)
        did = st.Did[t, dslots]
        aid = st.Aid[t, aslots]
        if prev:
            pa = np.array([prev.get(int(x), -2) for x in did])
            cost = cost - cfg.mark_hysteresis * (pa[:, None] == aid[None, :])
        nd = len(dslots)
        big = np.full((nd, nd), 1e6)
        np.fill_diagonal(big, cfg.mark_max_distance)
        full = np.hstack([cost, big])
        r, c = linear_sum_assignment(full)
        prev = {}
        for ri, ci in zip(r, c):
            ds = dslots[ri]
            if ci < len(aslots):
                asl = aslots[ci]
                st.mark[t, ds] = asl
                st.d_mark[t, ds] = np.linalg.norm(st.D[t, ds] - st.A[t, asl])
                st.d_ideal[t, ds] = np.linalg.norm(st.D[t, ds] - m[ci])
                st.goal_side[t, ds] = float(
                    np.linalg.norm(st.D[t, ds] - G) < np.linalg.norm(st.A[t, asl] - G)
                )
                prev[int(did[ri])] = int(aid[ci])
