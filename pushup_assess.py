"""Streaming counter and technique assessment for side-view Halpe-26 push-ups."""
from collections import deque
from dataclasses import dataclass
import math

import numpy as np

from rep_counter import ASCENT, BOTTOM, DESCENT, UP, FrameResult, PersonTracker, SignalSample, box_area, joint_angle
from squat_assess import AttemptResult, CAT_REP, ERR, Thresholds, score_from_rules, summarize, zone


PUSHUP_RULES = {
    "P1": "Недостаточная глубина",
    "P2": "Неполное разгибание рук",
    "P3": "Таз провисает",
    "P4": "Таз поднят",
    "P5": "Голова опущена или поднята",
}
MIN_POINT_CONFIDENCE = .45


class KeypointFilter:
    """Filter the coordinates used by both the assessor and the pose overlay."""

    def __init__(self):
        self.recent = deque(maxlen=3)
        self.previous = None
        self.at = None

    @staticmethod
    def visible(points):
        return np.isfinite(points).all(axis=1) & (points[:, 2] >= MIN_POINT_CONFIDENCE)

    def update(self, points, at):
        elapsed = at - self.at if self.at is not None else 0
        if not 0 < elapsed < .25:
            self.recent.clear()
            self.previous = None
        self.at = at
        self.recent.append(points)
        result = points.copy()
        if self.previous is not None:
            visible = self.visible(points)
            continuous = visible & self.visible(self.previous)
            if continuous.any():
                target = points[continuous, :2].copy()
                if len(self.recent) == 3:
                    steady = np.logical_and.reduce([self.visible(frame)[continuous] for frame in self.recent])
                    target[steady] = np.median(
                        [frame[continuous, :2][steady] for frame in self.recent], axis=0
                    )
                previous = self.previous[continuous, :2]
                delta = target - previous
                span = max(1.0, float(np.ptp(points[visible, :2], axis=0).max()))
                speed = np.linalg.norm(delta, axis=1) / (span * elapsed)
                tau = .105 - .080 * np.minimum(1, speed / 1.1)
                weight = -np.expm1(-elapsed / tau)
                result[continuous, :2] = previous + weight[:, None] * delta
        self.previous = result
        return result


@dataclass(frozen=True)
class Pose:
    height: float
    scale: float
    elbow: float | None
    hip: float | None
    ear: float | None
    nose: float | None
    pitch: float | None
    wrist_offset: float


def point(points, index):
    p = points[index]
    return p[:2] if np.isfinite(p).all() and p[2] >= MIN_POINT_CONFIDENCE else None


def cross(a, b):
    return float(a[0] * b[1] - a[1] * b[0])


def measure(points, side, scale=None):
    sh, el, wrist, hip, ankle, ear = (point(points, i + side) for i in (5, 7, 9, 11, 15, 3))
    nose = point(points, 0)
    if any(p is None for p in (sh, hip, wrist)):
        return None
    torso = sh - hip
    length = float(np.linalg.norm(torso))
    if length < 20 or abs(torso[0]) < .66 * length:
        return None
    unit = torso / length
    sign = math.copysign(1, torso[0])
    scale = scale or length
    elbow = None if el is None else joint_angle(sh, el, wrist)
    hip_line = sh - ankle if ankle is not None else None
    hip_offset = None if hip_line is None or abs(hip_line[0]) < length else (
        cross(hip_line, hip - sh) * sign / np.linalg.norm(hip_line) / scale
    )
    nose_offset = None if nose is None else cross(unit, nose - sh) * sign / scale
    ear_offset = None if ear is None else cross(unit, ear - sh) * sign / scale
    pitch = None
    if ear is not None and nose is not None and np.linalg.norm(nose - ear) > 1:
        face = nose - ear
        pitch = math.degrees(math.atan2(sign * cross(unit, face), float(np.dot(unit, face))))
    return Pose(float(sh[1]), length, elbow, hip_offset, ear_offset, nose_offset, pitch,
                float((wrist[0] - sh[0]) * sign / length))


def statistic(poses, field, percentile=50):
    samples = [getattr(pose, field) for pose in poses]
    valid = [value for value in samples if value is not None]
    return float(np.percentile(valid, percentile)) if len(valid) >= max(2, len(samples) / 2) else None


@dataclass(frozen=True)
class Calibration:
    side: int
    scale: float
    elbow: float


class PushupAssessor:
    def __init__(self, fps):
        self.fps = fps
        self.penalties = Thresholds()
        self.tracker = PersonTracker()
        self.track_id = None
        self.frame_idx = -1
        self.results = []
        self.setup_frames = max(4, round(.65 * fps))
        self.pose_frames = max(2, round(.65 * fps))
        self.window = max(2, round(.10 * fps))
        self.buffer = deque(maxlen=math.ceil(12 * fps) + 2 * self.window)
        self.recalibrate()

    def recalibrate(self):
        self.calibration = None
        self.setup = deque(maxlen=self.setup_frames)
        self.setup_side = None
        self.hint = ""
        self.progress = 0
        self.reset_motion()

    def reset_motion(self):
        self.buffer.clear()
        self.keypoints = KeypointFilter()
        self.recent = deque(maxlen=5)
        self.scales = deque(maxlen=5)
        self.height = None
        self.top = None
        self.state = UP
        self.missing = 0

    def calibrate(self, points):
        candidates = []
        for side in range(2):
            pose = measure(points, side)
            wrist = point(points, 9 + side)
            if pose and pose.elbow is not None and pose.elbow >= 128 and wrist[1] - pose.height >= .35 * pose.scale:
                # The visible ear helps distinguish the near arm from the occluded arm.
                candidates.append((float(points[3 + side, 2]), side, pose))
        if not candidates:
            self.setup.clear()
            self.hint = "Займите верхнюю опору боком к камере и выпрямите руки."
            self.progress = 0
            return
        _, side, pose = max(candidates, key=lambda row: row[0])
        if side != self.setup_side:
            self.setup_side = side
            self.setup.clear()
        self.setup.append(pose)
        self.progress = min(95, round(100 * len(self.setup) / self.setup_frames))
        if len(self.setup) < self.setup_frames:
            return
        scale = statistic(self.setup, "scale")
        heights = [item.height for item in self.setup]
        if max(heights) - min(heights) > .10 * scale:
            self.hint = "Замрите в верхней опоре для калибровки."
            return
        # Halpe-26 conflates the direction on the two static P6 clips.
        if statistic(self.setup, "wrist_offset") < -.025:
            self.hint = "Поставьте кисти под плечи."
            return
        self.calibration = Calibration(side, scale, statistic(self.setup, "elbow"))
        self.hint = ""
        self.progress = 100

    def update(self, boxes, people, at=None):
        self.frame_idx += 1
        tracks = self.tracker.update(boxes)
        visible = dict(zip(tracks, people))
        if self.track_id not in self.tracker.tracks:
            if self.track_id is not None:
                # Tracking IDs may change during the same set. Keep its calibration
                # and discard the unfinished movement from the old trajectory.
                self.reset_motion()
                if self.calibration is None:
                    self.setup.clear()
                    self.progress = 0
            self.track_id = max(zip(tracks, boxes), key=lambda pair: box_area(pair[1]))[0] if tracks else None
        points = visible.get(self.track_id)
        if points is None:
            if self.keypoints.previous is not None:
                self.keypoints = KeypointFilter()
        else:
            points = self.keypoints.update(points, self.frame_idx / self.fps if at is None else at)
        completed = None
        pose = None
        if points is None and self.calibration is None:
            self.setup.clear()
            self.progress = 0
            self.hint = "Расположитесь боком так, чтобы руки и корпус были видны."
        elif self.calibration is None:
            self.calibrate(points)
        else:
            if points is not None:
                pose = measure(points, self.calibration.side, self.calibration.scale)
            if pose is None:
                self.missing += 1
                if self.missing >= self.pose_frames:
                    self.reset_motion()
            else:
                self.missing = 0
                self.buffer.append((self.frame_idx, pose))
                self.scales.append(pose.scale)
                completed = self.advance(pose.height)
        angle = pose.elbow if pose and pose.elbow is not None else math.nan
        sample = SignalSample(self.frame_idx, angle, angle, int(pose is not None))
        return FrameResult(self.track_id, points, sample, None, len(self.results)), completed

    def advance(self, height):
        previous = self.height
        self.recent.append(height)
        med = float(np.median(self.recent))
        self.height = med if previous is None else .5 * (previous + med)
        y, i = self.height, self.frame_idx
        if self.state != UP and i - self.start > 10 * self.fps:
            self.state, self.top = UP, None
        if self.state == UP:
            if self.top is None or y <= self.top:
                self.top, self.start = y, i
                self.motion_scale = float(np.median(self.scales))
            elif (y - self.top) / self.motion_scale >= .12:
                self.bottom, self.low = y, i
                self.state = DESCENT
        elif self.state in (DESCENT, BOTTOM):
            if y > self.bottom:
                self.bottom, self.low = y, i
            if (self.bottom - self.top) / self.motion_scale >= .20:
                self.state = BOTTOM
            if self.state == BOTTOM and (self.bottom - y) / self.motion_scale >= .08:
                self.peak, self.end = y, i
                self.steady = 0
                self.state = ASCENT
            elif self.state == DESCENT and (y - self.top) / self.motion_scale < .06:
                self.state, self.top, self.start = UP, y, i
        else:
            if y < self.peak - .004 * self.motion_scale:
                self.peak, self.end = y, i
            rise = (self.bottom - self.peak) / self.motion_scale
            turned = (y - self.peak) / self.motion_scale >= .10 and rise >= .17
            self.steady = self.steady + 1 if abs(y - previous) <= .008 * self.motion_scale else 0
            paused = i - self.end >= max(3, round(.18 * self.fps)) or self.steady >= max(3, round(.13 * self.fps))
            returned = rise >= max(.20, .65 * (self.bottom - self.top) / self.motion_scale)
            if turned or (paused and returned):
                result = self.complete("ascent_reversal" if turned else "top_confirmed")
                self.top, self.start = self.peak, self.end
                if turned:
                    self.bottom, self.low, self.state = y, i, DESCENT
                else:
                    self.state = UP
                return result
            if y > self.bottom:
                self.bottom, self.low, self.state = y, i, BOTTOM
        return None

    def complete(self, reason):
        if self.end - self.start < .45 * self.fps:
            return None
        # The causal angle/height filter delays the extrema by a few frames.
        delay = min(3, self.window)
        def around(frame):
            return [pose for i, pose in self.buffer if abs(i - frame + delay) <= self.window]

        start, bottom, top = (around(i) for i in (self.start, self.low, self.end))
        cycle = [pose for i, pose in self.buffer if self.start <= i <= self.end]
        elbow = statistic(top, "elbow")
        drop = (self.bottom - self.top) / self.motion_scale
        hip_low = statistic(cycle, "hip", 90)
        hip_high = statistic(cycle, "hip", 10)
        nose, ear = statistic(bottom, "nose"), statistic(bottom, "ear")
        offsets = [(statistic(group, "nose"), statistic(group, "ear")) for group in (start, top)]
        head = None if nose is None or ear is None else max(
            (min((nose - n) / .06, (ear - e) / .04)
             for n, e in offsets if n is not None and e is not None), default=None
        )
        pitch, nose_height = statistic(bottom, "pitch"), statistic(bottom, "nose")
        raised = pitch is not None and nose_height is not None and pitch < 56 and nose_height < .13
        rules = {
            "P1": zone(.50 - drop, .10, .17),
            "P2": zone(None if elbow is None else self.calibration.elbow - elbow, 9, 16),
            "P3": zone(hip_low, -.065, -.045),
            "P4": zone(None if hip_high is None else -hip_high, .25, .30),
            "P5": ERR if raised else zone(head, .999, 1.45),
        }
        result = AttemptResult(len(self.results) + 1, CAT_REP, self.start, self.low, self.end,
                               rules=rules, score=score_from_rules(rules, self.penalties),
                               features={"head_raised": raised, "shoulder_drop": drop, "top_elbow": elbow,
                                         "hip_low": hip_low, "hip_high": hip_high, "head_drop": head},
                               finish_reason=reason)
        self.results.append(result)
        return result

    def flush(self):
        if self.state == ASCENT and self.bottom - self.peak >= max(.20 * self.motion_scale, .65 * (self.bottom - self.top)):
            result = self.complete("workout_finished")
            self.state = UP
            return [result] if result is not None else []
        return []

    def summary(self):
        return summarize(self.results)
