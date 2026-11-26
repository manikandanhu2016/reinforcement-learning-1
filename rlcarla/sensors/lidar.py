# ==========================================================
# rlcarla/sensors/lidar.py
# ----------------------------------------------------------
# Description:
#   32-channel ray-cast LiDAR reduced to a 72-bin polar
#   obstacle histogram (min normalised range per 5 deg bin).
#
#   Revision R2 fixes:
#     1. Ground returns removed. With the sensor at 1.8 m and
#        a -25 deg lower FOV, road-surface hits from ~3.9 m
#        outward used to dominate the per-bin minimum and
#        masked real obstacles. Points below GROUND_Z
#        (sensor frame) are now discarded.
#     2. Ego-body returns removed (points inside the ego
#        footprint box).
#     3. Frame-synchronous read. In synchronous mode the scan
#        for tick N can arrive slightly after world.tick()
#        returns; get_histogram(frame) now waits for the scan
#        whose frame id matches the current tick instead of
#        taking whatever is in the queue (which could be one
#        tick old or older).
#     4. Vectorised binning (np.minimum.at) instead of a
#        72-iteration Python loop.
#
#   Bin 0 points straight ahead; bins increase clockwise
#   (towards the right, CARLA's +y).
#
# CARLA 0.9.16 | Python 3.10
# ==========================================================
import queue

import carla
import numpy as np


class LidarSensor:
    CHANNELS = 32
    RANGE = 30.0
    PTS_PER_SEC = 56000
    ROTATION_FREQ = 20.0          # one full sweep per 0.05 s tick
    UPPER_FOV = 15.0
    LOWER_FOV = -25.0
    N_BINS = 72
    SENSOR_HEIGHT = 1.8
    GROUND_Z = -(SENSOR_HEIGHT - 0.35)   # keep points >= 0.35 m above road
    EGO_HALF_LEN = 2.6                   # ego footprint (Tesla Model 3 + margin)
    EGO_HALF_WID = 1.1
    WAIT_TIMEOUT = 2.0                   # s to wait for the matching scan

    def __init__(self, vehicle, world):
        self.vehicle = vehicle
        self.world = world
        self._queue = queue.Queue()
        self._sensor = None
        self._histogram = np.ones(self.N_BINS, dtype=np.float32)
        self._points = np.zeros((0, 4), dtype=np.float32)
        self._last_frame = -1
        self._attach()

    def _attach(self):
        bp = self.world.get_blueprint_library().find("sensor.lidar.ray_cast")
        bp.set_attribute("channels", str(self.CHANNELS))
        bp.set_attribute("range", str(self.RANGE))
        bp.set_attribute("points_per_second", str(self.PTS_PER_SEC))
        bp.set_attribute("rotation_frequency", str(self.ROTATION_FREQ))
        bp.set_attribute("upper_fov", str(self.UPPER_FOV))
        bp.set_attribute("lower_fov", str(self.LOWER_FOV))
        # no random dropout / noise from the sensor itself;
        # observation noise is injected explicitly in evaluation
        if bp.has_attribute("dropoff_general_rate"):
            bp.set_attribute("dropoff_general_rate", "0.0")
            bp.set_attribute("dropoff_intensity_limit", "1.0")
            bp.set_attribute("dropoff_zero_intensity", "0.0")
        tf = carla.Transform(carla.Location(x=0.0, z=self.SENSOR_HEIGHT))
        self._sensor = self.world.spawn_actor(bp, tf, attach_to=self.vehicle)
        self._sensor.listen(self._queue.put)

    # ------------------------------------------------------
    @classmethod
    def histogram_from_points(cls, pts):
        """Pure function: (N,4) sensor-frame points -> 72 bins."""
        hist = np.ones(cls.N_BINS, dtype=np.float32)
        if len(pts) == 0:
            return hist
        x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
        keep = z >= cls.GROUND_Z
        keep &= ~((np.abs(x) <= cls.EGO_HALF_LEN) & (np.abs(y) <= cls.EGO_HALF_WID))
        x, y = x[keep], y[keep]
        if len(x) == 0:
            return hist
        dist = np.sqrt(x * x + y * y)
        az = np.degrees(np.arctan2(y, x)) % 360.0
        b = np.minimum((az / (360.0 / cls.N_BINS)).astype(np.int64), cls.N_BINS - 1)
        nd = np.clip(dist / cls.RANGE, 0.0, 1.0).astype(np.float32)
        np.minimum.at(hist, b, nd)
        return hist

    def _process(self, raw):
        pts = np.frombuffer(raw.raw_data, dtype=np.float32).reshape(-1, 4).copy()
        return self.histogram_from_points(pts), pts

    def _update(self, frame=None):
        """Consume the queue. If `frame` is given, block until the
        scan for that frame (or a newer one) has been processed."""
        latest = None
        while True:
            try:
                block = frame is not None and self._last_frame < frame and latest is None
                item = self._queue.get(block=block, timeout=self.WAIT_TIMEOUT if block else None)
            except queue.Empty:
                break
            latest = item
            if frame is None or item.frame >= frame:
                # drain anything newer without blocking
                while not self._queue.empty():
                    try:
                        latest = self._queue.get_nowait()
                    except queue.Empty:
                        break
                break
            latest = None   # stale scan: keep waiting
        if latest is not None:
            self._histogram, self._points = self._process(latest)
            self._last_frame = latest.frame

    def flush(self):
        n = 0
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
                n += 1
            except queue.Empty:
                break
        return n

    def get_histogram(self, frame=None):
        self._update(frame)
        return self._histogram.copy()

    def get_points(self):
        self._update()
        return self._points.copy()

    def get_histogram_and_points(self, frame=None):
        self._update(frame)
        return self._histogram.copy(), self._points.copy()

    def destroy(self):
        if self._sensor is not None:
            try:
                self._sensor.stop()
                self._sensor.destroy()
            except Exception:
                pass
            self._sensor = None
