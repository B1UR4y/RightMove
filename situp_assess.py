"""Streaming sit-up count and form assessment from Halpe-26 camera coordinates."""

from collections import deque
from dataclasses import dataclass, replace
import math

import numpy as np

from rep_counter import ASCENT, DESCENT
from squat_assess import AttemptResult, CAT_REP, ERR, NA, NORM, Thresholds, WARN, score_from_rules, summarize, zone


SITUP_RULES = {
    "S1": "Неполный подъём корпуса",
    "S2": "Неполное опускание корпуса",
    "S3": "Отрыв стопы",
    "S4": "Подъём таза внизу",
}
DOWN = "BOTTOM"
FEET = ((15, 20, 24), (16, 21, 25))
MIN_CONF = .22


@dataclass(frozen=True)
class SitupThresholds:
    top_warning_angle: float = 78
    top_error_angle: float = 75
    full_rise_height: float = .58
    bottom_warning_height: float = .060
    bottom_warning_angle: float = 7.5
    bottom_error_height: float = .115
    bottom_error_angle: float = 9.5
    foot_warning: float = .070
    foot_error: float = .095
    foot_partial_warning: float = .085
    pelvis_warning: float = .065
    pelvis_error: float = .10


ORIGINAL_THRESHOLDS = SitupThresholds()
MIRRORED_THRESHOLDS = replace(
    ORIGINAL_THRESHOLDS,
    top_warning_angle=88,
    top_error_angle=82,
    full_rise_height=.74,
    bottom_warning_height=.075,
    bottom_warning_angle=7.7,
    bottom_error_height=.110,
    bottom_error_angle=9.5,
    foot_warning=.095,
    foot_error=.145,
    foot_partial_warning=.105,
    pelvis_warning=.070,
    pelvis_error=.10,
)


def visible(points):
    return np.isfinite(points).all(axis=1) & (points[:, 2] >= MIN_CONF)


@dataclass(frozen=True)
class Sample:
    frame: int
    at: float
    height: float
    angle: float
    feet: tuple
    pelvis: float | None


class SitupAssessor:
    def __init__(self, thresholds=MIRRORED_THRESHOLDS):
        self.thresholds = thresholds
        self.results = []
        self.frame_idx = -1
        self.penalties = Thresholds()
        self.recent = deque(maxlen=3)
        self.setup = deque()
        self.recalibrate()

    def recalibrate(self):
        self.calibration = None
        self.progress = 0
        self.hint = "Лягте на спину, согните колени и поставьте стопы на пол."
        self.setup.clear()
        self.recent.clear()
        self.last_valid = None
        self.reset_cycle()

    def reset_cycle(self):
        self.state = DOWN
        self.samples = []
        self.angle = None
        self.peak = None
        self.low = None

    def calibrate(self, points, at):
        seen = visible(points)
        valid = []
        for side in range(2):
            shoulder, hip = 5 + side, 11 + side
            vector = points[shoulder, :2] - points[hip, :2]
            length = float(np.linalg.norm(vector))
            if not (seen[shoulder] and seen[hip] and length >= 35 and abs(vector[1]) <= .16 * length):
                continue
            direction = math.copysign(1, vector[0])
            # At least one bent leg and a visible ankle on the footward side.
            if any(seen[k] and seen[a] and (points[k, 0] - points[hip, 0]) * direction < 0
                   and (points[a, 0] - points[hip, 0]) * direction < -.30 * length
                   and points[a, 1] - points[k, 1] > .16 * length
                   and abs(points[a, 1] - points[hip, 1]) < .22 * length
                   for k, a in ((13, 15), (14, 16))):
                valid.append((length, side, direction))
        if not valid:
            self.setup.clear()
            self.progress = 0
            return
        length, side, direction = max(valid)
        if self.setup and (self.setup[-1][1] != side or at - self.setup[-1][0] > .25):
            self.setup.clear()
        self.setup.append((at, side, length, points))
        elapsed = at - self.setup[0][0]
        self.progress = min(95, int(elapsed / .65 * 100))
        if elapsed < .65 or len(self.setup) < 4:
            return
        frames = np.stack([sample[3] for sample in self.setup])
        heights = frames[:, 5 + side, 1]
        if np.ptp(heights) > .075 * length:
            self.setup.popleft()
            return
        base = np.median(frames, axis=0)
        self.calibration = base
        self.side = side
        self.direction = direction
        self.scale = float(np.median([sample[2] for sample in self.setup]))
        self.progress = 100
        self.hint = ""
        self.setup.clear()

    def measure(self, points, at):
        base = self.calibration
        scale = self.scale
        shoulder, hip = 5 + self.side, 11 + self.side
        seen = visible(points)
        if not seen[hip] and seen[19]:
            hip = 19
        vector = points[shoulder, :2] - points[hip, :2]
        height = float((base[shoulder, 1] - points[shoulder, 1]) / scale)
        angle = math.degrees(math.atan2(-vector[1], self.direction * vector[0]))
        hip_drift = abs(points[hip, 1] - base[hip, 1]) / scale
        if not (seen[shoulder] and seen[hip] and .42 < np.linalg.norm(vector) / scale < 1.55
                and hip_drift < .37 and -.19 <= height <= 1.10 and -32 <= angle <= 132):
            return None

        feet = []
        for ids in FEET:
            current, reference = points[list(ids)], base[list(ids)]
            tracked = (seen[list(ids)] & (reference[:, 2] >= MIN_CONF)
                       & (np.abs(current[:, 0] - reference[:, 0]) < .40 * scale))
            lift = (reference[:, 1] - current[:, 1]) / scale
            full = float(np.min(lift)) if np.all(tracked) else None
            partial = float(min(lift[0], np.max(lift[1:][tracked[1:]]))) if tracked[0] and any(tracked[1:]) else None
            feet.append((full, partial))
        hips = [index for index in (11, 12, 19) if seen[index] and base[index, 2] >= MIN_CONF
                and abs(points[index, 0] - base[index, 0]) < .48 * scale]
        pelvis = float(np.median(base[hips, 1] - points[hips, 1]) / scale) if len(hips) >= 2 else None
        return Sample(self.frame_idx, at, height, angle, tuple(feet), pelvis)

    def update(self, points, at):
        self.frame_idx += 1
        if self.calibration is None:
            if len(points):
                self.calibrate(points, at)
            else:
                self.setup.clear()
                self.progress = 0
            return None
        sample = self.measure(points, at) if len(points) else None
        completed = None
        if self.last_valid is not None and at - self.last_valid > .60:
            if self.bottom_observed():
                completed = self.complete("bottom_before_tracking_loss")
            self.recent.clear()
            self.reset_cycle()
        if sample is None:
            return completed
        self.last_valid = at
        self.recent.append(sample)
        if len(self.recent) < 3:
            return completed
        sample = Sample(sample.frame, sample.at, float(np.median([item.height for item in self.recent])),
                        float(np.median([item.angle for item in self.recent])), sample.feet, sample.pelvis)
        self.angle = sample.angle
        return self.advance(sample)

    def advance(self, sample):
        if self.state == DOWN:
            if sample.height < .17 or sample.angle < 15:
                return None
            self.state = ASCENT
            self.peak = sample
        self.samples.append(sample)
        if len(self.samples) > 1 and sample.at - self.samples[0].at > 15:
            self.reset_cycle()
            return None
        if self.state == ASCENT:
            if sample.height > self.peak.height:
                self.peak = sample
            if self.peak.height - sample.height >= .09:
                if self.peak.height < .38 or max(item.angle for item in self.samples) < 42:
                    self.reset_cycle()
                else:
                    self.state = DESCENT
                    self.low = sample
            return None

        if sample.height < self.low.height - .008:
            self.low = sample
        returned = self.peak.height - self.low.height >= .25 and self.low.height <= .29
        next_rise = sample.height - self.low.height >= .10 and sample.angle - self.low.angle >= 8
        settled = sample.at - self.low.at >= .30 and sample.height - self.low.height < (
            .10 if self.low.height <= .12 else .055
        )
        if returned and (settled or next_rise):
            result = self.complete("next_ascent" if next_rise else "bottom_confirmed")
            self.reset_cycle()
            self.angle = sample.angle
            if next_rise:
                self.advance(sample)
            return result
        return None

    @staticmethod
    def sustained(samples, value):
        """Maximum supported by consecutive samples spanning at least 0.08 seconds."""
        best = None
        window = deque()
        for item in samples:
            level = value(item)
            if level is None or (window and item.at - window[-1][0] > .16):
                window.clear()
            if level is None:
                continue
            window.append((item.at, level))
            while len(window) > 1 and item.at - window[1][0] >= .08:
                window.popleft()
            if item.at - window[0][0] >= .08:
                supported = min(entry[1] for entry in window)
                best = supported if best is None else max(best, supported)
        return best

    def complete(self, reason):
        thresholds = self.thresholds
        top = [s for s in self.samples if s.height >= self.peak.height - .085]
        bottom = [s for s in self.samples if abs(s.at - self.low.at) <= .18
                  and s.height <= self.low.height + .055]
        top_angle = float(np.percentile([s.angle for s in top], 70))
        bottom_angle = float(np.median([s.angle for s in bottom]))
        bottom_height = float(np.median([s.height for s in bottom]))
        def foot_level(kind):
            per_side = [self.sustained(self.samples, lambda s: s.feet[side][kind]) for side in (0, 1)]
            return max((level for level in per_side if level is not None), default=None)

        foot, foot_partial = foot_level(0), foot_level(1)
        foot_status = zone(foot, thresholds.foot_warning, thresholds.foot_error)
        partial_status = zone(foot_partial, thresholds.foot_partial_warning, math.inf)
        foot_status = max(foot_status, partial_status, key=(NA, NORM, WARN, ERR).index)
        pelvis = self.sustained(self.samples, lambda s: s.pelvis if s.at > self.peak.at
                                 and s.height < .20 and s.angle < 18 else None)
        bottom_status = (WARN if bottom_height > thresholds.bottom_warning_height
                         and bottom_angle > thresholds.bottom_warning_angle else NORM)
        if bottom_height > thresholds.bottom_error_height and bottom_angle > thresholds.bottom_error_angle:
            bottom_status = ERR
        top_status = NORM
        if self.peak.height < thresholds.full_rise_height:
            top_status = zone(-top_angle, -thresholds.top_warning_angle, -thresholds.top_error_angle)
        rules = {
            "S1": top_status,
            "S2": bottom_status,
            "S3": foot_status,
            "S4": zone(pelvis, thresholds.pelvis_warning, thresholds.pelvis_error),
        }
        result = AttemptResult(len(self.results) + 1, CAT_REP, self.samples[0].frame, self.peak.frame,
                               self.low.frame, rules=rules, score=score_from_rules(rules, self.penalties),
                               features={"top_angle": top_angle, "top_height": self.peak.height,
                                         "bottom_angle": bottom_angle, "bottom_height": bottom_height,
                                         "foot_lift": foot, "foot_partial": foot_partial,
                                         "pelvis_lift": pelvis}, finish_reason=reason)
        self.results.append(result)
        return result

    def bottom_observed(self):
        return (self.state == DESCENT and self.low.height <= .14
                and self.peak.height - self.low.height >= .25
                and any(.06 <= abs(s.at - self.low.at) <= .25 and s.height <= .15 and s.angle <= 12
                        for s in self.samples))

    def flush(self):
        if self.bottom_observed():
            result = self.complete("workout_finished")
            self.reset_cycle()
            return [result]
        return []

    def summary(self):
        return summarize(self.results)
