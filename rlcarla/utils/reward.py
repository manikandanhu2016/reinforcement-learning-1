# ==========================================================
# rlcarla/utils/reward.py
# ----------------------------------------------------------
# Description:
#   Grouped reward for revision R2 (route following with
#   traffic-light compliance). Written as a pure function so
#   it can be unit-tested and reported exactly in the paper:
#
#     r_t = w1 r_prog + w2 r_speed + w3 r_lane + w4 r_comf
#           + w5 r_int  + w6 r_event
#
#   r_prog  : arc-length progress along the planned route in
#             this step (m), capped at v* * dt + 0.02 m (no reward
#             for exceeding the safe target speed). Moving
#             backwards is negative.
#   r_speed : -min(|v - v*| / V_REF, 1)  (penalty only, 0 at v*).
#             v* (target speed) comes from target_speed():
#             speed limit, a 40 km/h cap, slower before turns,
#             a comfortable braking profile to a red/yellow
#             stop line and to the vehicle ahead. Standing at a
#             red light costs nothing (v* = 0) but earns nothing
#             either, so waiting is never more rewarding than
#             driving and the return stays close to "metres driven
#             along the route + goal bonus - penalties".
#   r_lane  : -( |lateral| / D_REF + |heading_err| / PSI_REF ),
#             each term capped at 2.
#   r_comf  : -( |d steer| + 0.5 |d throttle| + 0.5 |d brake| ).
#   r_int   : -max(0, 1 - d_front / D_WARN) using the CURRENT
#             frame's forward LiDAR bins (ground-filtered).
#   r_event : one-off events: -1 for collision, off-road,
#             off-route, wrong-way, red-light violation, stuck;
#             +1 for reaching the goal (all terminal in training).
#
#   No reward clipping anywhere (the first submission clipped
#   to [-15, 15] in the env and [-10, 10] in the buffer, which
#   removed any incentive to drive faster than ~7 km/h and
#   capped the collision penalty).
#
#   Defaults (w1..w6) = (2.0, 0.5, 0.5, 0.2, 1.0, 100.0).
#   Calibrated on the development pilot (seed 99): with
#   (1.0, ..., 10.0) the penalties of ordinary driving (~0.3 per
#   step) cancelled the progress term (~0.39 per step at 7.8 m/s),
#   so a 300 m drive returned about the same as crashing after a
#   few metres, and agents learned to end episodes early
#   (off-road) or to stand still. Now ordinary driving nets about
#   +0.45 per step (~+45 discounted value at gamma 0.99), an early
#   termination costs -20 plus that lost value, and being stuck
#   is a penalised event, like the other failures.
#   w6 raised 20 -> 100 after pilot 3: agents saw the red light
#   for ~4.6 s (median) and crossed it at ~10.4 m/s. Not a
#   dilemma-zone effect: a red phase lasts ~30 s, so with
#   gamma = 0.99 the progress after waiting is discounted away and
#   running the light (+~1 progress per step until the line, -20)
#   was worth more than stopping. A failure penalty must exceed the
#   progress gained by not yielding; the same holds for rear-end
#   collisions behind queued vehicles.
#
# CARLA 0.9.16 | Python 3.10
# ==========================================================
import math

import numpy as np

# ---- weights (grouped w1..w6) ------------------------------------
W = {
    "w1_progress": 2.0,
    "w2_speed": 0.5,
    "w3_lane": 0.5,
    "w4_comfort": 0.2,
    "w5_interaction": 1.0,
    "w6_event": 100.0,
}

# ---- reference scales and thresholds -----------------------------
V_REF = 8.33            # m/s (30 km/h) scale of the speed error
V_CAP = 11.1            # m/s (40 km/h) global cap, as in the first submission
V_TURN = 5.5            # m/s target when a turn is within TURN_ZONE
TURN_ZONE = 15.0        # m
A_COMFORT = 2.5         # m/s^2 braking profile used for v*
STOP_MARGIN = 2.0       # m before the stop line
FOLLOW_GAP = 6.0        # m standstill gap to the vehicle ahead
D_REF = 1.5             # m lateral deviation scale
PSI_REF = 45.0          # deg heading error scale
D_WARN = 0.30           # normalised LiDAR range (= 9 m) for r_int
FRONT_BINS = (0, 1, 2, 69, 70, 71)   # +-15 deg ahead

EVENTS_NEG = ("collision", "offroad", "off_route", "wrong_way", "red_violation", "stuck")


def target_speed(speed_limit_ms, tl_state_red_or_yellow, tl_dist,
                 lead_gap, turn_dist):
    """Target speed v* (m/s).

    speed_limit_ms         : current road speed limit (m/s)
    tl_state_red_or_yellow : True if the next stop line's light
                             is red or yellow
    tl_dist                : distance to that stop line (m) or None
    lead_gap               : distance to the vehicle ahead in the
                             ego lane (m) or None
    turn_dist              : distance to the next turn command (m)
                             or None
    """
    v = min(speed_limit_ms if speed_limit_ms > 0.5 else V_CAP, V_CAP)
    if turn_dist is not None and turn_dist <= TURN_ZONE:
        v = min(v, V_TURN)
    if tl_state_red_or_yellow and tl_dist is not None:
        v = min(v, math.sqrt(2.0 * A_COMFORT * max(tl_dist - STOP_MARGIN, 0.0)))
    if lead_gap is not None:
        v = min(v, math.sqrt(2.0 * A_COMFORT * max(lead_gap - FOLLOW_GAP, 0.0)))
    return max(v, 0.0)


DT = 0.05                 # simulation step (s)
PROGRESS_MARGIN = 0.02    # m per step of tolerance above v* * DT


def compute_reward(progress, speed, v_target, lateral, heading_err_deg,
                   action, prev_action, lidar_hist, events, weights=W):
    """Pure reward function.

    progress        : arc-length progress this step (m)
    speed           : ego speed (m/s)
    v_target        : target speed v* (m/s)
    lateral         : signed lateral deviation from route (m)
    heading_err_deg : heading error to the route (deg)
    action          : applied [throttle, steer, brake]
    prev_action     : previous [throttle, steer, brake]
    lidar_hist      : (72,) normalised histogram, CURRENT frame
    events          : dict name -> bool (collision, offroad,
                      off_route, wrong_way, red_violation, goal)

    Returns (reward, terms) where terms holds each weighted group.
    """
    # progress counts only up to the safe target speed: driving faster
    # than v* (towards a red light, a queued car, into a turn) earns no
    # extra progress reward. Without this cap the progress term (+~1.9
    # per step at 9.5 m/s) outweighed the speed-tracking penalty
    # (at most -0.5 per step), so rushing a red light paid off.
    r_prog = float(min(progress, max(v_target, 0.0) * DT + PROGRESS_MARGIN))
    r_speed = -min(abs(speed - v_target) / V_REF, 1.0)
    r_lane = -(min(abs(lateral) / D_REF, 2.0) + min(abs(heading_err_deg) / PSI_REF, 2.0))
    a, p = np.asarray(action, dtype=np.float64), np.asarray(prev_action, dtype=np.float64)
    r_comf = -(abs(a[1] - p[1]) + 0.5 * abs(a[0] - p[0]) + 0.5 * abs(a[2] - p[2]))
    d_front = float(np.min(np.asarray(lidar_hist)[list(FRONT_BINS)]))
    r_int = -max(0.0, 1.0 - d_front / D_WARN)
    r_event = float(bool(events.get("goal", False))) - float(
        sum(bool(events.get(k, False)) for k in EVENTS_NEG))

    terms = {
        "progress": weights["w1_progress"] * r_prog,
        "speed": weights["w2_speed"] * r_speed,
        "lane": weights["w3_lane"] * r_lane,
        "comfort": weights["w4_comfort"] * r_comf,
        "interaction": weights["w5_interaction"] * r_int,
        "event": weights["w6_event"] * r_event,
    }
    return float(sum(terms.values())), terms
