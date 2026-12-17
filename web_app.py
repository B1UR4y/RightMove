"""Local browser interface for the RightMove pose detector, rep counter and technique assessment."""
import argparse
import json
import math
import os
import secrets
import threading
import time
import webbrowser
from dataclasses import asdict, replace
from datetime import datetime
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

os.environ.setdefault("YOLO_OFFLINE", "true")

import cv2
import numpy as np
import torch
from camera_demo import DEVICE, YOLO, detect, overall_outcome

from rep_counter import MultiPersonRepCounter, SQUAT
from pushup_assess import PUSHUP_RULES, PushupAssessor
from situp_assess import SITUP_RULES, SitupAssessor
from rtm_pose import RTM_CACHE, RTMPOSE_CHECKPOINT, YOLOX_CHECKPOINT, RtmPose

from squat_assess import CAT_NA, ERR, NA, WARN, SquatAssessor

API_VERSION = "assessment-10"
ROOT = Path(__file__).resolve().parent
WARMUP_FRAMES = 8
RULE_NAMES = {
    "E1": "Недостаточная глубина",
    "E2": "Чрезмерный наклон корпуса",
    "E3": "Таз поднимается раньше плеч",
    "E4": "Неполное выпрямление",
}
EXERCISE_RULES = {"squat": RULE_NAMES, "pushup": PUSHUP_RULES, "situp": SITUP_RULES}
COCO_WEIGHTS = ROOT / "yolov8n-pose.pt"
HALPE_WEIGHTS = ROOT / "data/training_runs/halpe26_v1/weights/best.pt"
PUSHUP_WEIGHTS = {"coco17": COCO_WEIGHTS, "halpe26": HALPE_WEIGHTS}


def unrotate_keypoints(points, height):
    """Map pixel coordinates from a clockwise-rotated frame back to the camera."""
    points[:, :2] = np.column_stack((points[:, 1], height - 1 - points[:, 0]))


def detect_pushup(model, image):
    height = image.shape[0]
    boxes, people = detect(model, cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE))
    for points in people:
        unrotate_keypoints(points, height)
    # Box coordinates describe edges, which can reach the full frame height.
    for box in boxes:
        left, top, right, bottom = box
        box[:] = top, height - right, bottom, height - left
    return boxes, people


class Workout:
    def __init__(self, now, log_path=None, exercise="squat"):
        self.exercise = exercise
        self.rules = EXERCISE_RULES[exercise]
        self.last_seen = now
        self.warmup = []
        self.counter = None
        self.assessor = None
        self.rep_numbers = {}
        self.last_assessment = None
        self.assessments = []
        self.preliminary_assessments = []
        self.attempt_times = {}
        self.log_path = log_path
        self.wrong_view = False

    def update(self, boxes, people, now):
        self.last_seen = now
        self.assessments = []
        self.preliminary_assessments = []
        if self.assessor is None:
            self.warmup.append(now)
            if len(self.warmup) < WARMUP_FRAMES:
                return None
            elapsed = self.warmup[-1] - self.warmup[0]
            fps = max(1.0, min(60.0, (WARMUP_FRAMES - 1) / max(elapsed, 0.001)))
            if self.exercise == "pushup":
                self.assessor = PushupAssessor(fps)
            else:
                self.counter = MultiPersonRepCounter(replace(SQUAT, fps=fps))
                self.assessor = SquatAssessor(fps)

        if self.exercise == "pushup":
            frame, completed = self.assessor.update(boxes, people, now)
            if completed is not None:
                self.record_completed([completed], time.monotonic())
            return frame

        frame = self.counter.update(boxes, people)
        was_ready = self.assessor.calib is not None
        if was_ready and frame.event is not None and frame.event.valid:
            self.rep_numbers[frame.event.end_frame] = self.count + 1
        if was_ready and frame.event is not None:
            attempt = self.assessor.next_id
            self.attempt_times[attempt] = time.monotonic()
        completed = self.assessor.update(
            self.counter.frame_idx, frame.kpts, frame.event, self.counter.state
        )
        evaluated_at = time.monotonic()
        if not was_ready and self.assessor.calib is not None:
            if self.assessor.calib.view_ok:
                # После стойки ждём новое движение, сохраняя общую нумерацию кадров.
                for tracked_counter in self.counter.counters.values():
                    tracked_counter.fsm.reset()
                self.wrong_view = False
            else:
                self.wrong_view = True
                self.assessor.recalibrate()
        self.preliminary_assessments = [self.describe(result) for result in self.assessor.preliminary]
        if was_ready and frame.event is not None:
            self.log_timing("counter_event", attempt, self.attempt_times[attempt],
                            counted=frame.event.valid, counter_reason=frame.event.reason,
                            end_frame=frame.event.end_frame, ended_at_turn=frame.event.ended_at_turn,
                            frame=self.counter.frame_idx, fps=round(self.assessor.fps, 2))
        for result in self.assessor.preliminary:
            self.log_timing("preliminary_ready", result.attempt_id, evaluated_at,
                            rules=result.rules, frame=self.counter.frame_idx)
        self.record_completed(completed, evaluated_at)
        return frame

    @property
    def count(self):
        return len(self.rep_numbers)

    def recalibrate(self):
        if self.assessor is not None:
            self._flush()
            self.assessor.recalibrate()
            self.wrong_view = False

    def _flush(self):
        completed = (self.assessor.flush() if self.exercise in ("pushup", "situp")
                     else self.assessor.flush(self.counter.frame_idx))
        self.record_completed(completed, time.monotonic())

    def record_completed(self, completed, now):
        if self.exercise in ("pushup", "situp"):
            for result in completed:
                self.rep_numbers[result.end_frame] = result.attempt_id
                self.attempt_times[result.attempt_id] = now
        if completed:
            self.assessments = [self.describe(result) for result in completed]
            self.last_assessment = self.assessments[-1]
        for result in completed:
            self.log_timing("assessment_ready", result.attempt_id, now,
                            frame=(self.counter or self.assessor).frame_idx, rules=result.rules, score=result.score,
                            e4_gap_deg=result.features.get("F5"), finish_reason=result.finish_reason)

    def log_timing(self, event, attempt, now=None, **details):
        if self.log_path is None:
            return
        entry = {"time": datetime.now().astimezone().isoformat(timespec="milliseconds"),
                 "event": event, "attempt": attempt, **details}
        if now is not None and attempt in self.attempt_times:
            entry["counter_to_event_ms"] = round((now - self.attempt_times[attempt]) * 1000, 1)
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as file:
                file.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except OSError as exc:
            print(f"Не удалось записать журнал задержек: {exc}", flush=True)
            self.log_path = None

    def describe(self, result):
        return {
            "attempt": result.attempt_id,
            "rep": self.rep_numbers.get(result.end_frame),
            "category": result.category,
            "outcome": overall_outcome(result),
            "rules": {code: result.rules.get(code, NA) for code in self.rules},
            "score": result.score,
            "note": result.note if result.category == CAT_NA else "",
            "unchecked": [
                self.rules.get(code, code) for code, value in result.rules.items() if value == NA
            ],
            "issues": [
                {"name": self.rules.get(code, code), "status": value}
                for code, value in result.rules.items() if value in (ERR, WARN)
            ],
        }

    def finish(self):
        if self.assessor is not None:
            self._flush()
        assessor = self.assessor or SquatAssessor()
        rows = {result.end_frame: self.describe(result) for result in assessor.results}
        missing = self.rep_numbers.keys() - rows.keys()
        for frame_idx in missing:
            rows[frame_idx] = {
                "rep": self.rep_numbers[frame_idx], "category": CAT_NA, "outcome": NA,
                "score": None, "note": "нет результата оценивания", "issues": [],
                "rules": {}, "unchecked": [],
            }
        attempts = [
            {**rows[frame_idx], "attempt": number}
            for number, frame_idx in enumerate(sorted(rows), start=1)
        ]
        summary = asdict(assessor.summary())
        summary["not_evaluated"] += len(missing)
        summary["preliminary"] = bool(attempts) and summary["not_evaluated"] * 2 >= len(attempts)
        return {**summary, "exercise": self.exercise, "rule_names": self.rules,
                "reps": self.count, "attempts": attempts}

    def calibration_status(self):
        if self.assessor is None:
            return False, 0, ""
        if self.exercise in ("pushup", "situp"):
            return self.assessor.calibration is not None, self.assessor.progress, self.assessor.hint
        ready = self.assessor.calib is not None
        return ready, 100 if ready else round(100 * self.assessor.calibrator.progress), ""


class SitupWorkout(Workout):
    def __init__(self, now, log_path):
        super().__init__(now, log_path, "situp")
        self.assessor = SitupAssessor()
        self.box = None
        self.shape = None
        self.detected_at = -math.inf

    def frame(self, model, image, now):
        rotated = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
        if self.box is None or self.shape != image.shape or now - self.detected_at >= .1:
            self.box = model.person_box(rotated)
            self.shape = image.shape
            self.detected_at = now
        points = model.estimate(rotated, self.box)
        unrotate_keypoints(points, image.shape[0])
        if len(points) and np.count_nonzero(points[[5, 6, 11, 12, 13, 14], 2] >= .35) < 3:
            self.box = None
        self.last_seen = now
        self.assessments = []
        completed = self.assessor.update(points, now)
        if completed is not None:
            self.record_completed([completed], time.monotonic())
        return points


class PoseService:
    def __init__(self, weights, pushup_weights=HALPE_WEIGHTS):
        self.pushup_weights = Path(pushup_weights).resolve()
        self.model = YOLO(str(weights))
        self.pushup_model = self.model if Path(weights).resolve() == self.pushup_weights else None
        self.situp_model = None
        detect(self.model, np.zeros((480, 640, 3), dtype=np.uint8))
        self.sessions = {}
        self.lock = threading.Lock()

    def open(self, exercise="squat"):
        now = time.monotonic()
        with self.lock:
            if exercise == "situp" and self.situp_model is None:
                weights = RTM_CACHE / RTMPOSE_CHECKPOINT
                detector = RTM_CACHE / YOLOX_CHECKPOINT
                if not weights.is_file() or not detector.is_file():
                    raise FileNotFoundError(f"В папке {RTM_CACHE} нужны веса RTMPose Halpe-26 и YOLOX.")
                try:
                    model = RtmPose(weights, detector, require_cuda=True)
                    blank = np.zeros((480, 640, 3), dtype=np.uint8)
                    model.person_box(blank)
                    model.predict(blank, manual_box=True)
                except ImportError as exc:
                    raise RuntimeError("ONNX Runtime недоступен. Команда установки есть в README.md.") from exc
                self.situp_model = model
            if exercise == "pushup" and self.pushup_model is None:
                if not self.pushup_weights.is_file():
                    raise FileNotFoundError(f"Файл весов для отжиманий не найден: {self.pushup_weights}")
                self.pushup_model = YOLO(str(self.pushup_weights))
            self.sessions = {key: item for key, item in self.sessions.items()
                             if now - item.last_seen < 300}
            key = secrets.token_urlsafe(24)
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            log_path = ROOT / "logs" / f"web_latency_{stamp}.jsonl"
            self.sessions[key] = (SitupWorkout(now, log_path) if exercise == "situp"
                                  else Workout(now, log_path, exercise))
        return key

    def close(self, key):
        with self.lock:
            workout = self.sessions.pop(key, None)
            return workout.finish() if workout is not None else None

    def recalibrate(self, key):
        with self.lock:
            workout = self.sessions[key]
            workout.recalibrate()
            workout.last_seen = time.monotonic()

    def voice_started(self, key, attempt, code, from_frame_ms, queue_ms, now):
        with self.lock:
            workout = self.sessions[key]
            if attempt in workout.attempt_times:
                workout.log_timing("first_voice_started", attempt, now, rule=code,
                                   browser_frame_to_voice_ms=from_frame_ms, browser_queue_ms=queue_ms)

    def frame(self, key, image):
        with self.lock:
            workout = self.sessions[key]
            if isinstance(workout, SitupWorkout):
                points = workout.frame(self.situp_model, image, time.monotonic())
                angle = workout.assessor.angle
                sides = int(angle is not None)
                track_id = None
            else:
                if workout.exercise == "pushup":
                    boxes, people = detect_pushup(self.pushup_model, image)
                else:
                    boxes, people = detect(self.model, image)
                result = workout.update(boxes, people, time.monotonic())
                sample = result.sample if result is not None else None
                points = result.kpts if result is not None else None
                angle = sample.smoothed if sample and math.isfinite(sample.smoothed) else None
                sides = sample.sides_used if sample else 0
                track_id = result.track_id if result is not None else None
            ready, progress, hint = workout.calibration_status()
            return {
                "points": [] if points is None else np.where(np.isfinite(points), points, 0).tolist(),
                "track_id": track_id,
                "width": image.shape[1], "height": image.shape[0],
                "ready": ready,
                "calibration": progress,
                "setup_hint": hint,
                "setup_issue": (
                    workout.assessor.setup_issue
                    if workout.exercise == "pushup" and workout.assessor is not None
                    else None
                ),
                "wrong_view": workout.wrong_view,
                "phase": (workout.counter or workout.assessor).state if ready else "UP",
                "count": workout.count,
                "summary": asdict(workout.assessor.summary()) if workout.assessor is not None else None,
                "angle": angle if ready else None,
                "sides": sides if ready else 0,
                "assessment": workout.last_assessment,
                "assessments": workout.assessments,
                "preliminary_assessments": workout.preliminary_assessments,
            }


class Handler(SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def respond(self, status, payload):
        data = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("X-RightMove-API", API_VERSION)
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        host = self.headers.get("Host", "")
        origin = self.headers.get("Origin")
        if host != self.server.local_host or (origin and origin != "http://" + host):
            return self.respond(403, {"error": "Откройте сайт по адресу из окна запуска."})
        if self.headers.get("X-RightMove-API") != API_VERSION:
            return self.respond(409, {"error": "Обновите страницу RightMove. Если ошибка осталась, перезапустите сервер из SquatCounter."})
        service = self.server.pose
        key = self.headers.get("X-Session", "")
        if self.path == "/api/session":
            exercise = self.headers.get("X-Exercise", "squat")
            if exercise not in EXERCISE_RULES:
                return self.respond(400, {"error": "Упражнение не поддерживается."})
            try:
                return self.respond(201, {"session": service.open(exercise)})
            except (FileNotFoundError, RuntimeError) as exc:
                return self.respond(503, {"error": str(exc)})
        if self.path == "/api/finish":
            summary = service.close(key)
            if summary is None:
                return self.respond(410, {"error": "Сессия завершена. Начните тренировку ещё раз."})
            return self.respond(200, summary)
        if self.path == "/api/recalibrate":
            try:
                service.recalibrate(key)
            except KeyError:
                return self.respond(410, {"error": "Сессия завершена. Начните тренировку ещё раз."})
            except ValueError as exc:
                return self.respond(400, {"error": str(exc)})
            return self.respond(200, {})
        if self.path == "/api/voice-start":
            now = time.monotonic()
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if self.headers.get_content_type() != "application/json" or not 0 < size <= 512:
                    return self.respond(400, {})
                data = json.loads(self.rfile.read(size))
                attempt, code = data["attempt"], data["rule"]
                delays = data["frame_to_voice_ms"], data["queue_ms"]
                if type(attempt) is not int or code not in (*RULE_NAMES, *PUSHUP_RULES, *SITUP_RULES) or not all(
                    type(value) in (float, int) and 0 <= value <= 3600000 for value in delays
                ):
                    return self.respond(400, {})
            except (ValueError, KeyError, TypeError):
                return self.respond(400, {})
            try:
                service.voice_started(key, attempt, code, *delays, now)
            except KeyError:
                return self.respond(410, {})
            return self.respond(200, {})
        if self.path != "/api/frame":
            return self.respond(404, {})
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if self.headers.get_content_type() != "image/jpeg" or not 0 < size <= 2_000_000:
                return self.respond(400, {"error": "Некорректный кадр камеры."})
            image = cv2.imdecode(np.frombuffer(self.rfile.read(size), np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                return self.respond(400, {"error": "Не удалось прочитать кадр."})
            data = service.frame(key, image)
        except KeyError:
            return self.respond(410, {"error": "Сеанс завершён. Начните тренировку ещё раз."})
        except (ValueError, cv2.error, RuntimeError) as exc:
            print(exc, flush=True)
            return self.respond(500, {"error": "Не удалось обработать кадр камеры."})
        self.respond(200, data)

    def log_request(self, code="-", size="-"):
        if self.path not in ("/api/frame", "/api/voice-start") or code != 200:
            super().log_request(code, size)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--model", type=Path, default=COCO_WEIGHTS)
    parser.add_argument("--pushup-model", choices=PUSHUP_WEIGHTS, default="halpe26", help="модель для отжиманий")
    args = parser.parse_args()
    if DEVICE == "cpu":
        parser.error("CUDA недоступна. Запустите RightMove через Start-Web-Halpe26.bat "
                     "или используйте Python с CUDA-версией PyTorch.")
    print("Загрузка модели оценки позы…", flush=True)
    service = PoseService(args.model, PUSHUP_WEIGHTS[args.pushup_model])
    device = service.model.predictor.device
    print(f"Модель работает на {device} ({torch.cuda.get_device_name(device)}).", flush=True)
    handler = partial(Handler, directory=str(ROOT / "web"))
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
        server.pose = service
        server.local_host = f"127.0.0.1:{server.server_port}"
        url = f"http://{server.local_host}/"
        print(f"Верное движение — {url}\nДля остановки нажмите Ctrl+C.", flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
