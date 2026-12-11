"""Streaming counter and technique assessment for side-view push-ups."""
from collections import deque
from dataclasses import dataclass, replace
import math

import numpy as np

from rep_counter import ASCENT, BOTTOM, DESCENT, UP, FrameResult, PersonTracker, SignalSample, box_area, joint_angle
from squat_assess import AttemptResult, CAT_REP, ERR, NA, NORM, Thresholds, WARN, score_from_rules, summarize, zone


PUSHUP_RULES = {
    "P1": "Недостаточная глубина",
    "P2": "Неполное разгибание рук",
    "P3": "Таз провисает",
    "P4": "Таз поднят",
    "P5": "Голова опущена",
    "P6": "Голова поднята",
}
WRIST_PLACEMENT_HINTS = {
    "P7": ("Кисти впереди плеч", "Поставьте кисти ниже."),
    "P8": ("Кисти позади плеч", "Поставьте кисти выше."),
}
MIN_POINT_CONFIDENCE = .45
WRISTS_BEHIND_THRESHOLD = -.065
WRISTS_FORWARD_THRESHOLD = .09
MIN_SETUP_WRIST_OFFSET = -.025
WRIST_HOLD_SECONDS = 1.2
RAISED_HEAD_NOSE_LIMIT = .13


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


def point(points, index, confidence=MIN_POINT_CONFIDENCE):
    p = points[index]
    return p[:2] if np.isfinite(p).all() and p[2] >= confidence else None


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


def raised_head_status(pitch, nose_offset, top_pitch=None, top_nose=None, top_ear=None):
    # A clear lift at the end of the ascent can be missed at the bottom.
    # Require the ear near the torso axis to reject large torso-angle changes.
    if (top_pitch is not None and top_pitch < 50
            and top_nose is not None and top_nose < RAISED_HEAD_NOSE_LIMIT
            and top_ear is not None and top_ear >= -.02):
        return ERR
    if pitch is None or nose_offset is None:
        return NA
    return zone(-pitch, -53, -51) if nose_offset < RAISED_HEAD_NOSE_LIMIT else NORM


def setup_alignment_hint(points, side, pose):
    shoulder, wrist, hip, knee = (point(points, i + side) for i in (5, 9, 11, 13))
    coco = len(points) == 17
    ankle = point(points, 15 + side, confidence=.25 if coco else MIN_POINT_CONFIDENCE)
    if knee is None or ankle is None:
        return "Отойдите от камеры так, чтобы колени и стопы были видны."

    scale = pose.scale
    toward_feet = math.copysign(1, hip[0] - shoulder[0])
    # Combine the knee angle with the projected position and clearance.
    knee_angle = joint_angle(hip, knee, ankle)
    if (knee_angle is None or knee_angle < 85
            or (ankle[0] - hip[0]) * toward_feet < .43 * scale
            or wrist[1] - knee[1] < .10 * scale):
        return "Вытяните ноги назад, поднимите колени и обопритесь на носки."

    if (abs(shoulder[1] - hip[1]) > .50 * scale
            or ankle[1] - shoulder[1] < .20 * scale
            or abs(ankle[1] - wrist[1]) > (.55 if coco else .30) * scale):
        return "Выровняйте корпус и примите упор на полу."
    return ""


def forward_wrist_evidence(points, side, pose):
    """Recognize the arm geometry seen when Halpe-26 misplaces the near wrist."""
    if not WRISTS_BEHIND_THRESHOLD < pose.wrist_offset < MIN_SETUP_WRIST_OFFSET:
        return False
    far = measure(points, 1 - side)
    if far is None or far.elbow is None or far.elbow < 160 or far.elbow - pose.elbow < 20:
        return False
    shoulder, elbow, wrist, hip = (point(points, i + side) for i in (5, 7, 9, 11))
    forearm = wrist - elbow
    toward_head = math.copysign(1, shoulder[0] - hip[0])
    return forearm[1] >= .12 * pose.scale and .28 <= forearm[0] * toward_head / forearm[1] <= .42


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
        self.setup_issue = None
        self.clear_setup()
        self.reset_motion()

    def clear_setup(self):
        self.setup.clear()
        self.setup_last_at = None
        self.setup_wrist_since = None
        self.progress = 0

    def reset_motion(self):
        self.buffer.clear()
        self.keypoints = KeypointFilter()
        self.recent = deque(maxlen=5)
        self.scales = deque(maxlen=5)
        self.height = None
        self.top = None
        self.state = UP
        self.missing = 0

    def calibrate(self, points, at):
        previous_issue = self.setup_issue
        self.setup_issue = None
        candidates = []
        for side in range(2):
            pose = measure(points, side)
            wrist = point(points, 9 + side)
            if pose and pose.elbow is not None and pose.elbow >= 128 and wrist[1] - pose.height >= .35 * pose.scale:
                # The visible ear helps distinguish the near arm from the occluded arm.
                candidates.append((float(points[3 + side, 2]), side, pose))
        if not candidates:
            self.clear_setup()
            self.hint = "Займите верхнюю опору боком к камере и выпрямите руки."
            return
        _, side, pose = max(candidates, key=lambda row: row[0])
        self.hint = setup_alignment_hint(points, side, pose)
        if self.hint:
            self.clear_setup()
            return
        if side != self.setup_side or (
            self.setup_last_at is not None
            and not 0 < at - self.setup_last_at <= max(.35, 2.5 / self.fps)
        ):
            self.setup_side = side
            self.clear_setup()
            previous_issue = None
        self.setup_last_at = at
        coco = len(points) == 17
        forward_limit = .18 if coco else WRISTS_FORWARD_THRESHOLD
        if coco and (far_pose := measure(points, 1 - side)) is not None:
            # COCO-17 places the two wrists differently in the same side view.
            pose = replace(pose, wrist_offset=(pose.wrist_offset + far_pose.wrist_offset) / 2)
        self.setup.append((pose, not coco and forward_wrist_evidence(points, side, pose)))
        if not MIN_SETUP_WRIST_OFFSET <= pose.wrist_offset < forward_limit:
            self.setup_wrist_since = None
        elif self.setup_wrist_since is None:
            self.setup_wrist_since = at
        elapsed = 0 if self.setup_wrist_since is None else at - self.setup_wrist_since
        self.progress = min(95, round(100 * elapsed / WRIST_HOLD_SECONDS))
        if len(self.setup) < self.setup_frames:
            return
        poses, forward_evidence = zip(*self.setup)
        scale = statistic(poses, "scale")
        heights = [item.height for item in poses]
        if max(heights) - min(heights) > .10 * scale:
            self.setup_wrist_since = None
            self.progress = 0
            self.hint = "Замрите в верхней опоре для калибровки."
            return
        offset = statistic(poses, "wrist_offset")
        evidence_ratio = sum(forward_evidence) / len(forward_evidence)
        min_evidence = .50 if previous_issue == "P7" else .65
        ambiguous_forward = WRISTS_BEHIND_THRESHOLD < offset <= -.03 and evidence_ratio >= min_evidence
        # Positive points toward the head regardless of the camera side.
        if offset >= forward_limit or ambiguous_forward:
            self.setup_issue = "P7"
        elif offset <= WRISTS_BEHIND_THRESHOLD:
            self.setup_issue = "P8"
        if self.setup_issue:
            self.hint = WRIST_PLACEMENT_HINTS[self.setup_issue][1]
            return
        # A small negative offset alone does not establish a direction.
        if offset < MIN_SETUP_WRIST_OFFSET or self.setup_wrist_since is None:
            self.hint = "Поставьте кисти под плечи."
            return
        if elapsed < WRIST_HOLD_SECONDS:
            self.hint = "Удерживайте кисти под плечами до конца калибровки."
            return
        self.calibration = Calibration(side, scale, statistic(poses, "elbow"))
        self.hint = ""
        self.progress = 100

    def update(self, boxes, people, at=None):
        self.frame_idx += 1
        at = self.frame_idx / self.fps if at is None else at
        tracks = self.tracker.update(boxes)
        visible = dict(zip(tracks, people))
        if self.track_id not in self.tracker.tracks:
            if self.track_id is not None:
                # Tracking IDs may change during the same set. Keep its calibration
                # and discard the unfinished movement from the old trajectory.
                self.reset_motion()
                if self.calibration is None:
                    self.clear_setup()
            self.track_id = max(zip(tracks, boxes), key=lambda pair: box_area(pair[1]))[0] if tracks else None
        points = visible.get(self.track_id)
        if points is None:
            if self.keypoints.previous is not None:
                self.keypoints = KeypointFilter()
        else:
            points = self.keypoints.update(points, at)
        completed = None
        pose = None
        if points is None and self.calibration is None:
            self.clear_setup()
            self.setup_issue = None
            self.hint = "Расположитесь боком так, чтобы руки и корпус были видны."
        elif self.calibration is None:
            self.calibrate(points, at)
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
        pitch = statistic(bottom, "pitch")
        top_pitch = statistic(top, "pitch")
        top_nose, top_ear = offsets[-1]
        head_up = raised_head_status(pitch, nose, top_pitch, top_nose, top_ear)
        head_down = zone(head, 1.10, 1.80)
        # A downward change from an exaggerated lift is not a lowered head.
        if head is not None and (nose < RAISED_HEAD_NOSE_LIMIT or head_up in (WARN, ERR)):
            head_down = NORM
        rules = {
            "P1": zone(.50 - drop, .10, .17),
            "P2": zone(None if elbow is None else self.calibration.elbow - elbow, 7, 13),
            "P3": zone(hip_low, -.065, -.045),
            "P4": zone(None if hip_high is None else -hip_high, .25, .30),
            "P5": head_down,
            "P6": head_up,
        }
        result = AttemptResult(len(self.results) + 1, CAT_REP, self.start, self.low, self.end,
                               rules=rules, score=score_from_rules(rules, self.penalties),
                               features={"shoulder_drop": drop, "top_elbow": elbow, "hip_low": hip_low,
                                         "hip_high": hip_high, "head_drop": head, "head_pitch": pitch,
                                         "top_head_pitch": top_pitch},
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
