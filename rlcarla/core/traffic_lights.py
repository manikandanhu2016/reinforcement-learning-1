# ==========================================================
# rlcarla/core/traffic_lights.py
# ----------------------------------------------------------
# Description:
#   Route-aware traffic-light perception and red-light
#   violation detection (revision R2).
#
#   At every reset the stop lines of all traffic lights are
#   matched to the planned route (same road_id and lane_id,
#   |s| difference below a tolerance), giving the arc-length
#   position of each stop line on the route. Each step then:
#
#     * lookahead(s)  -> state of the next stop line ahead
#       (RED / YELLOW / GREEN / NONE) and the distance to it.
#       This is what the observation and the target speed use.
#     * check_violation(prev_s, s) -> True when the ego crosses
#       a stop line while its light is RED (CARLA Leaderboard
#       definition: crossing the stop line on red). Crossing on
#       yellow is not a violation.
#
#   Fallback: only if NO stop line on the route could be matched
#   (map quirk), vehicle.get_traffic_light() is used while the
#   ego is inside a light's trigger volume.
#
#   Light timings can be shortened for training so waiting at
#   a red light is bounded (set_light_timings).
#
# CARLA 0.9.16 | Python 3.10
# ==========================================================
import carla
import numpy as np

TL_NONE, TL_RED, TL_YELLOW, TL_GREEN = 0, 1, 2, 3
_STATE_MAP = {
    carla.TrafficLightState.Red: TL_RED,
    carla.TrafficLightState.Yellow: TL_YELLOW,
    carla.TrafficLightState.Green: TL_GREEN,
}


def light_state(tl_actor):
    try:
        return _STATE_MAP.get(tl_actor.get_state(), TL_NONE)
    except RuntimeError:          # actor destroyed
        return TL_NONE


def set_light_timings(world, green=8.0, yellow=2.0, red=2.0):
    """Shorten every light's cycle (bounded waiting time)."""
    for tl in world.get_actors().filter("traffic.traffic_light*"):
        try:
            tl.set_green_time(green)
            tl.set_yellow_time(yellow)
            tl.set_red_time(red)
        except RuntimeError:
            pass


class RouteTrafficLights:
    """Stop lines on the current route and their lights."""

    S_TOL = 1.5          # m: |s| tolerance when matching stop waypoints
    LOOKAHEAD = 50.0     # m: lights further than this are ignored

    def __init__(self):
        self.stops = []      # sorted list of (route_s, tl_actor)
        self._next = 0

    GEO_DIST = 2.0       # m: max distance stop waypoint <-> route polyline
    GEO_YAW = 35.0       # deg: max heading difference

    def reset(self, world, plan):
        """Match all stop lines to the route.

        Two matchers, results merged per light:
          * lane match: a route waypoint on the same (road_id, lane_id)
            within S_TOL of the stop waypoint's s;
          * geometric match: the stop waypoint lies within GEO_DIST of
            the route polyline with a heading within GEO_YAW. This
            catches stop lines missed by the lane match (route
            waypoints are not exactly every metre, lane ids can change
            at the junction entry).
        """
        self.stops, self._next = [], 0
        self.unmatched_debug = []
        found = {}                                   # tl.id -> (route_s, tl, how)
        lights = []
        for tl in world.get_actors().filter("traffic.traffic_light*"):
            try:
                lights.append((tl, tl.get_stop_waypoints()))
            except RuntimeError:
                continue
        # ---- lane match ----
        index = {}
        for tl, swps in lights:
            for swp in swps:
                index.setdefault((swp.road_id, swp.lane_id), []).append((swp.s, tl))
        for i, wp in enumerate(plan.waypoints):
            if wp is None:
                continue
            for s_stop, tl in index.get((wp.road_id, wp.lane_id), ()):
                if abs(wp.s - s_stop) <= self.S_TOL and tl.id not in found:
                    found[tl.id] = (float(plan.cum[i]), tl, "lane")
        # ---- geometric match ----
        P = plan.points
        if len(P) >= 2:
            seg = P[1:] - P[:-1]
            seg_len2 = np.maximum((seg ** 2).sum(1), 1e-9)
            for tl, swps in lights:
                for swp in swps:
                    loc = swp.transform.location
                    q = np.array([loc.x, loc.y])
                    t = np.clip(((q - P[:-1]) * seg).sum(1) / seg_len2, 0.0, 1.0)
                    proj = P[:-1] + t[:, None] * seg
                    d = np.linalg.norm(proj - q, axis=1)
                    j = int(np.argmin(d))
                    if d[j] > self.GEO_DIST:
                        continue
                    dyaw = (swp.transform.rotation.yaw - plan.yaws[j] + 180.0) % 360.0 - 180.0
                    if abs(dyaw) > self.GEO_YAW:
                        continue
                    s_route = float(plan.cum[j] + t[j] * np.sqrt(seg_len2[j]))
                    if tl.id not in found or s_route < found[tl.id][0]:
                        how = "both" if tl.id in found else "geo"
                        found[tl.id] = (s_route, tl, how)
        self.match_info = [(v[0], v[1].id, v[2]) for v in found.values()]
        self.stops = sorted(((v[0], v[1]) for v in found.values()), key=lambda x: x[0])

    # ------------------------------------------------------
    def lookahead(self, s, vehicle=None, force_green=False):
        """(state, distance_m) of the next stop line ahead.
        distance is None when no light lies within LOOKAHEAD.
        force_green: lights are disabled ("off" mode); any light
        ahead is reported GREEN, matching the frozen-green world."""
        while self._next < len(self.stops) and self.stops[self._next][0] < s - 0.5:
            self._next += 1
        if self._next < len(self.stops):
            s_stop, tl = self.stops[self._next]
            d = s_stop - s
            if d <= self.LOOKAHEAD:
                return (TL_GREEN if force_green else light_state(tl)), max(d, 0.0)
        # fallback ONLY for routes with no matched stop line at all
        # (map quirk). With matched stop lines it could report a
        # light while the ego is already inside the junction.
        if vehicle is not None and not self.stops:
            try:
                if vehicle.is_at_traffic_light():
                    tl = vehicle.get_traffic_light()
                    if tl is not None:
                        return (TL_GREEN if force_green else light_state(tl)), 0.0
            except RuntimeError:
                pass
        return TL_NONE, None

    def check_violation(self, prev_s, s):
        """True if a stop line was crossed on RED between
        prev_s and s (call BEFORE lookahead advances)."""
        for s_stop, tl in self.stops:
            if prev_s < s_stop <= s and light_state(tl) == TL_RED:
                return True
            if s_stop > s:
                break
        return False
