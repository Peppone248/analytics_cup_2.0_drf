"""Coverage of the target of a pass alone, as a function of the parameters.

Reproduces geometry._coverage_chunk (checked numerically in check_fast_cover) but computes
one option per row instead of 11: needed by parameter estimation, which evaluates it thousands of times.

Parametri (dict):
        t_r, v_max, sigma        defender time-to-intercept
        slack                    margin on the reception point (ground; and aerial in the v1 version)
        kick, v_ball             ground ball: t = kick + d / v_ball
        air_a, air_b, air_cap    aerial ball: t = air_a + air_b * d, target projection <= air_cap
        duel                     race variant: what a defender is worth if the attacker also arrives in time
"""
import numpy as np

K_LANE = 8


def sigm(dt, sigma):
    k = np.pi / (np.sqrt(3.0) * sigma)
    return 1.0 / (1.0 + np.exp(-k * np.clip(dt, -30, 30)))


def tti(D, Dv, q, t_r, v_max, accel=None):
    """Arrival time of the defenders (n, 11, 2) at point q (n, m, 2) -> (n, m, 11).

    accel None: classic model, after the reaction the defender goes straight to v_max.
    accel > 0 : starts from the component of their velocity towards the point (u0, between 0 and v_max)
                            and accelerates at `accel` up to v_max (uniformly accelerated motion, then uniform).
    """
    start = D + Dv * t_r
    diff = q[:, :, None, :] - start[:, None, :, :]
    d = np.linalg.norm(diff, axis=-1)
    if accel is None:
        return t_r + d / v_max
    e = diff / np.maximum(d, 1e-9)[..., None]
    u0 = np.clip(np.sum(Dv[:, None, :, :] * e, axis=-1), 0.0, v_max)
    t_acc = (v_max - u0) / accel
    d_acc = u0 * t_acc + 0.5 * accel * t_acc ** 2
    t_short = (-u0 + np.sqrt(u0 ** 2 + 2 * accel * d)) / accel
    t_long = t_acc + (d - d_acc) / v_max
    return t_r + np.where(d <= d_acc, t_short, t_long)


def _clip(Q, pitch):
    """Q (n, 2), pitch (n, 2) = (length, width) of the pitch."""
    return np.stack([np.clip(Q[:, 0], -pitch[:, 0] / 2, pitch[:, 0] / 2),
                     np.clip(Q[:, 1], -pitch[:, 1] / 2, pitch[:, 1] / 2)], axis=1)


def _combine(p, dead):
    p = np.where(dead, 0.0, p)
    return 1.0 - np.prod(1.0 - np.clip(p, 0, 0.999), axis=-1), p


def cover_ground(S, th):
    a, av, D, Dv, b, pitch = S["a"], S["av"], S["D"], S["Dv"], S["b"], S["pitch"]
    dead = np.isnan(D[..., 0])
    Dz = np.where(np.isnan(D), 1e4, D)
    dist_b = np.linalg.norm(a - b, axis=-1)
    t_proj = np.minimum(th["kick"] + dist_b / th["v_ball"], 1.5)
    Q = _clip(a + av * t_proj[:, None], pitch)
    dq = np.linalg.norm(Q - b, axis=-1)
    t_ball_q = th["kick"] + dq / th["v_ball"]
    T_q = tti(Dz, Dv, Q[:, None], th["t_r"], th["v_max"], th.get("accel"))[:, 0]           # (n, 11)
    p_rec = sigm(t_ball_q[:, None] + th["slack"] - T_q, th["sigma"])
    f = np.arange(1, K_LANE + 1) / (K_LANE + 1)
    lane = b[:, None] + f[None, :, None] * (Q - b)[:, None]               # (n, K, 2)
    T_l = tti(Dz, Dv, lane, th["t_r"], th["v_max"], th.get("accel"))                       # (n, K, 11)
    t_ball_l = th["kick"] + f[None] * dq[:, None] / th["v_ball"]
    p_lane = sigm(t_ball_l[..., None] - T_l, th["sigma"]).max(axis=1)
    C, p = _combine(np.maximum(p_rec, p_lane), dead)
    return C, Q, p


def air_point(S, th):
    a, av, b, pitch = S["a"], S["av"], S["b"], S["pitch"]
    dist_b = np.linalg.norm(a - b, axis=-1)
    tau = np.minimum(th["air_a"] + th["air_b"] * dist_b, th["air_cap"])
    Qa = _clip(a + av * tau[:, None], pitch)
    dqa = np.linalg.norm(Qa - b, axis=-1)
    return Qa, th["air_a"] + th["air_b"] * dqa, tau


def cover_air_v1(S, th):
    """Patch version: arrives within ball + margin."""
    D, Dv = S["D"], S["Dv"]
    dead = np.isnan(D[..., 0]); Dz = np.where(np.isnan(D), 1e4, D)
    Qa, t_ball, _ = air_point(S, th)
    T = tti(Dz, Dv, Qa[:, None], th["t_r"], th["v_max"], th.get("accel"))[:, 0]
    C, p = _combine(sigm(t_ball[:, None] + th["slack"] - T, th["sigma"]), dead)
    return C, Qa, p


def cover_air_race(S, th):
    """Race variant.

    t_att  = time for the target to reach the point (displacement / their speed; 0 if already there)
    t_play = max(t_ball, t_att): the ball can be played only when both are there
    p_ij   = sigma(t_play - T_i) * [1 - (1 - duel) * P(attacker in time)]
                      the race is won by whoever arrives before t_play; if the attacker is there in time, the
                      defender who arrives does not win the ball, they contest it in a duel (worth `duel`).
    No margin: the race is measured against whoever plays the ball, not against the ball.
    """
    a, av, D, Dv = S["a"], S["av"], S["D"], S["Dv"]
    dead = np.isnan(D[..., 0]); Dz = np.where(np.isnan(D), 1e4, D)
    Qa, t_ball, _ = air_point(S, th)
    spd = np.linalg.norm(av, axis=-1)
    disp = np.linalg.norm(Qa - a, axis=-1)
    t_att = np.where(disp < 1e-6, 0.0, disp / np.maximum(spd, 1e-6))
    t_play = np.maximum(t_ball, t_att)
    att_in_time = sigm(t_ball - t_att, th["sigma"])
    T = tti(Dz, Dv, Qa[:, None], th["t_r"], th["v_max"], th.get("accel"))[:, 0]
    duel_factor = 1.0 - (1.0 - th["duel"]) * att_in_time
    p = sigm(t_play[:, None] - T, th["sigma"]) * duel_factor[:, None]
    C, p = _combine(p, dead)
    return C, Qa, p


def cover(S, th, mode):
    """mode: 'ground' | 'min_v1' | 'min_race' | 'air_v1' | 'air_race'."""
    if mode == "ground":
        return cover_ground(S, th)[0]
    if mode == "air_v1":
        return cover_air_v1(S, th)[0]
    if mode == "air_race":
        return cover_air_race(S, th)[0]
    cg = cover_ground(S, th)[0]
    ca = cover_air_v1(S, th)[0] if mode == "min_v1" else cover_air_race(S, th)[0]
    return np.minimum(cg, ca)


def load(path, pitch_by_match=None):
    z = np.load(path)
    n = len(z["y"]); k = np.arange(n)
    S = dict(a=z["A"][k, z["slot"]].astype(float), av=z["Av"][k, z["slot"]].astype(float),
             D=z["D"].astype(float), Dv=z["Dv"].astype(float), b=z["ball"][:, :2].astype(float))
    S["pitch"] = np.tile([105.0, 68.0], (n, 1)) if pitch_by_match is None else \
        np.array([pitch_by_match[m] for m in z["match_id"]], float)
    return S, z


LITERATURE = dict(t_r=0.7, v_max=7.0, sigma=0.45, slack=0.5, kick=0.3, v_ball=15.0,
                  air_a=1.27, air_b=0.041, air_cap=3.0, duel=1.0)


def subset(S, m):
    return {k: v[m] for k, v in S.items()}
