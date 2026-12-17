"use strict";

const API_VERSION = "assessment-10";
const ruleLabels = {E1: "Глубина", E2: "Наклон", E3: "Подъём таза", E4: "Выпрямление"};
const ruleStyles = {"норма": "ok", "предупреждение": "warning", "ошибка": "error"};

const $ = (id) => document.getElementById(id);
const visible = (id, show) => $(id).classList.toggle("hidden", !show);
const camera = $("camera");
const poseGuide = $("poseGuide");
const capture = document.createElement("canvas");
const overlay = $("skeleton");
const edges = [[0,1], [0,2], [1,3], [2,4], [5,6], [5,7], [7,9], [6,8],
  [8,10], [5,11], [6,12], [11,12], [11,13], [13,15], [12,14], [14,16]];
const halpeEdges = [[17,18],[5,18],[6,18],[18,19],[11,19],[12,19],
  [15,24],[24,20],[20,22],[16,25],[25,21],[21,23]];
const phases = {UP: "Верх", DESCENT: "Опускание", BOTTOM: "Низ", ASCENT: "Подъём"};
const cues = {
  UP: "Начинайте присед из положения стоя",
  DESCENT: "Продолжайте опускаться",
  BOTTOM: "Возвращайтесь в исходное положение",
  ASCENT: "Закончите подъём",
};
const CORRECTION_MS = 4000;
const corrections = {
  E1: "Опускайтесь ниже.",
  E2: "Держите спину вертикально.",
  E3: "Поднимайте таз и плечи вместе.",
  E4: "Выпрямляйтесь полностью.",
};
const pushupSetupLabels = {P7: "Кисти впереди плеч", P8: "Кисти позади плеч"};
const exercises = {
  situp: {name: "Пресс (подъёмы корпуса)",
          labels: {S1: "Высота подъёма", S2: "Возврат вниз", S3: "Стопы", S4: "Положение таза"},
          corrections: {S1: "Поднимайтесь выше.", S2: "Опускайтесь до конца.",
                        S3: "Не отрывайте стопы.", S4: "Не отрывайте таз."},
          cues: {BOTTOM: "Начните подъём корпуса", ASCENT: "Продолжайте подъём",
                 DESCENT: "Плавно опуститесь на мат"},
          setup: "Лягте боком к камере так, чтобы тело целиком было видно.",
          view: "Плечи, таз и стопы должны быть видны сбоку."},
  squat: {name: "Приседания", labels: ruleLabels, corrections, cues,
          setup: "Встаньте боком в полный рост и стойте спокойно.",
          view: "Плечо, бедро, колено и лодыжка должны быть видны сбоку."},
  pushup: {name: "Отжимания",
          labels: {P1: "Глубина", P2: "Разгибание рук", P3: "Провисание таза", P4: "Подъём таза",
                   P5: "Голова опущена", P6: "Голова поднята"},
          corrections: {P1: "Опускайтесь ниже.", P2: "Выпрямляйте руки полностью.",
                        P3: "Держите таз вровень со спиной.", P4: "Опустите таз до линии корпуса.",
                        P5: "Поднимите голову.", P6: "Опустите голову."},
          cues: {UP: "Начните отжимание", DESCENT: "Продолжайте опускаться",
                 BOTTOM: "Начинайте подъём", ASCENT: "Выпрямляйте руки"},
          setup: "Примите верхнюю опору боком к камере, кисти под плечами.",
          view: "Плечи, локти, кисти и ноги должны быть видны сбоку."},
};
const correctionCodes = [
  ...Object.values(exercises).flatMap(exercise => Object.keys(exercise.corrections)),
  ...Object.keys(pushupSetupLabels),
];
let selectedExercise = "squat";
const voiceToggle = $("voiceHints");
const voiceQueue = [];
let voiceContext;
let voiceBuffers;
let voiceSource;
let active = null;
let report = null;

function prepareVoice() {
  if (!voiceToggle.checked || !window.AudioContext) return;
  try {
    if (!voiceContext) {
      voiceContext = new window.AudioContext();
      Promise.all(correctionCodes.map(async code => {
        try {
          const response = await fetch(`audio/${code.toLowerCase()}.wav`);
          if (!response.ok) return [code, null];
          return [code, await voiceContext.decodeAudioData(await response.arrayBuffer())];
        } catch {
          return [code, null];
        }
      })).then(entries => {
        voiceBuffers = new Map(entries);
        playNextVoiceHint();
      });
    }
    voiceContext.resume().then(playNextVoiceHint).catch(() => {});
  } catch { /* The written hints stay available. */ }
}

function playNextVoiceHint() {
  if (!voiceToggle.checked || voiceSource || !voiceBuffers || voiceContext.state !== "running") return;
  while (voiceQueue.length) {
    const hint = voiceQueue.shift();
    const buffer = voiceBuffers.get(hint.code);
    if (!buffer) continue;
    const source = voiceContext.createBufferSource();
    source.buffer = buffer;
    source.connect(voiceContext.destination);
    voiceSource = source;
    source.onended = () => {
      if (voiceSource !== source) return;
      voiceSource = null;
      source.disconnect();
      playNextVoiceHint();
    };
    try {
      source.start();
      if (hint.feedback && !hint.feedback.voiced) {
        hint.feedback.voiced = true;
        const now = performance.now();
        api("voice-start", {
          headers: {"X-Session": hint.key, "Content-Type": "application/json"},
          body: JSON.stringify({
            attempt: hint.attempt, rule: hint.code,
            frame_to_voice_ms: Math.round(now - hint.feedback.capturedAt),
            queue_ms: Math.round(now - hint.queuedAt),
          }),
        }).catch(() => {});
      }
      return;
    } catch {
      voiceSource = null;
      source.disconnect();
    }
  }
}

function stopVoiceHints() {
  voiceQueue.length = 0;
  if (!voiceSource) return;
  const source = voiceSource;
  voiceSource = null;
  source.onended = null;
  source.stop();
  source.disconnect();
}

voiceToggle.onchange = () => {
  if (voiceToggle.checked) prepareVoice();
  else {
    stopVoiceHints();
    if (active) active.setupHintQueued = false;
  }
};

function formatTime(ms) {
  const s = Math.floor(ms / 1000);
  return [Math.floor(s / 60), s % 60].map(n => String(n).padStart(2, "0")).join(":");
}

function setChoices(open) {
  visible("choices", open);
  $("exercise").setAttribute("aria-expanded", String(open));
}
$("exercise").onclick = () => setChoices($("choices").classList.contains("hidden"));
$("choices").onclick = (e) => {
  const button = e.target.closest("button");
  if (!button) return;
  setChoices(false);
  $("exercise").focus();
  if (!Object.hasOwn(exercises, button.dataset.exercise)) {
    $("devTitle").textContent = button.textContent;
    $("development").showModal();
    return;
  }
  selectedExercise = button.dataset.exercise;
  const {name, setup} = exercises[selectedExercise];
  $("exercise").textContent = name + " ▾";
  $("exerciseName").firstChild.textContent = name + " ";
  $("countdownInstruction").textContent = selectedExercise === "squat" ? "Встаньте боком, как на контуре" : setup;
  $("cue").textContent = selectedExercise === "squat" ? "Для начала тренировки нажмите «Старт»" : setup;
  $("reps").textContent = "0";
  $("timer").textContent = "00:00";
  visible("cameraError", false);
  updatePreview();
};
document.addEventListener("click", (e) => {
  if (!e.target.closest(".exercise-picker")) setChoices(false);
  if (!e.target.closest(".profile")) document.querySelector(".profile").open = false;
});
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && !$("choices").classList.contains("hidden")) {
    setChoices(false);
    $("exercise").focus();
  }
});
for (const modal of document.querySelectorAll("dialog")) {
  modal.onclick = (e) => {
    if (e.target !== modal) return;
    const box = modal.getBoundingClientRect();
    if (e.clientX < box.left || e.clientX > box.right || e.clientY < box.top || e.clientY > box.bottom) modal.close();
  };
}

const profile = document.querySelector(".profile-menu");
try {
  const saved = JSON.parse(localStorage.getItem("rightmove.profile") || "{}");
  for (const field of profile.elements) {
    if (field.name && typeof saved[field.name] === "string") field.value = saved[field.name];
  }
} catch { /* A browser may disable local storage. The form still works in this tab. */ }
profile.onsubmit = (e) => {
  e.preventDefault();
  try { localStorage.setItem("rightmove.profile", JSON.stringify(Object.fromEntries(new FormData(profile)))); }
  catch { /* Keep the current form values for this visit. */ }
  document.querySelector(".profile").open = false;
};

function sizePoseGuide() {
  if (!camera.videoWidth || !camera.videoHeight || !camera.clientWidth || !camera.clientHeight) return;
  const scale = Math.min(camera.clientWidth / camera.videoWidth, camera.clientHeight / camera.videoHeight);
  poseGuide.style.maxWidth = `${camera.videoWidth * scale * 0.92}px`;
  poseGuide.style.maxHeight = `${camera.videoHeight * scale * 0.96}px`;
}

camera.addEventListener("resize", sizePoseGuide);
new ResizeObserver(sizePoseGuide).observe(camera);

function drawPose(frame) {
  const ctx = overlay.getContext("2d");
  if (frame && (overlay.width !== frame.width || overlay.height !== frame.height)) {
    overlay.width = frame.width;
    overlay.height = frame.height;
  }
  ctx.clearRect(0, 0, overlay.width, overlay.height);
  if (!frame || !$("showSkeleton").checked) return;
  const points = frame.points;
  ctx.lineWidth = Math.max(2, overlay.width / 210);
  ctx.strokeStyle = "#32aaff";
  ctx.fillStyle = "#74ff9e";
  for (const [a,b] of (points.length === 26 ? edges.concat(halpeEdges) : edges)) {
    if (!points[a] || points[a][2] < 0.5 || points[b][2] < 0.5) continue;
    ctx.beginPath();
    ctx.moveTo(points[a][0], points[a][1]);
    ctx.lineTo(points[b][0], points[b][1]);
    ctx.stroke();
  }
  for (const [x,y,confidence] of points) {
    if (confidence < 0.5) continue;
    ctx.beginPath();
    ctx.arc(x, y, ctx.lineWidth * 1.4, 0, Math.PI * 2);
    ctx.fill();
  }
}

function updatePreview() {
  visible("demo", selectedExercise === "squat" && !active);
  visible("previewLabel", selectedExercise === "squat" && !active);
  $("demo").src = $("showSkeleton").checked ? "img/squat-pose.webp" : "img/squat.webp";
  drawPose(active?.frame);
}
$("showSkeleton").onchange = updatePreview;

async function api(route, options = {}) {
  const response = await fetch("/api/" + route, {
    method: "POST", signal: AbortSignal.timeout(20000), ...options,
    headers: {...options.headers, "X-RightMove-API": API_VERSION},
  });
  if (response.headers.get("X-RightMove-API") !== API_VERSION) {
    throw new Error("Открыта другая версия RightMove. Остановите старый сервер и запустите web_app.py из SquatCounter.");
  }
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "Ошибка локального сервера.");
  return data;
}

function releaseSession(key) {
  if (key) fetch("/api/finish", {method: "POST", headers: {"X-Session": key, "X-RightMove-API": API_VERSION}, keepalive: true}).catch(() => {});
}

function openReport() {
  if (!report) return;
  $("reportTitle").textContent = exercises[report.exercise].name;
  $("reportReps").textContent = report.reps;
  $("reportTime").textContent = formatTime(report.ms);
  $("reportRating").textContent = report.rating === null ? "—" : `${report.rating}/5`;
  const details = [];
  if (report.mean_score !== null) {
    details.push(`Средний балл — ${report.mean_score.toLocaleString("ru", {maximumFractionDigits: 1})}/100`);
  }
  if (report.not_evaluated) details.push(`Не оценено — ${report.not_evaluated}`);
  if (report.preliminary && report.rating !== null) details.push("Предварительная оценка");
  $("reportDetails").textContent = details.join(" · ");

  $("repRows").replaceChildren();
  for (const attempt of report.attempts) {
    const row = $("repRows").insertRow();
    const comments = attempt.issues.map(({name, status}) => `${name} (${status})`);
    if (attempt.note) comments.push(`Не оценено — ${attempt.note}`);
    if (!comments.length) comments.push("По проверенным правилам замечаний нет");
    if (attempt.unchecked.length) comments.push(`Не оценено — ${attempt.unchecked.join(", ")}`);
    const label = attempt.rep === null
      ? `Попытка ${attempt.attempt} · ${attempt.category}`
      : `№ ${attempt.rep}`;
    const score = attempt.score === null ? "—" : `${attempt.score}/100`;
    for (const value of [label, comments.join(" · "), score]) row.insertCell().textContent = value;
  }
  visible("repTable", report.attempts.length > 0);
  visible("reportEmpty", report.attempts.length === 0);
  renderReportCharts(report.attempts, report.exercise === "squat" ? undefined : report.rule_names);
  if (!$("report").open) $("report").showModal();
}

async function finish(run, message = "", showReport = true) {
  if (active !== run || run.finishing) return;
  run.finishing = true;
  stopVoiceHints();
  showCorrection();
  const duration = run.started === null ? 0 : performance.now() - run.started;
  clearInterval(run.clock);
  clearTimeout(run.next);
  run.stream?.getTracks().forEach(track => track.stop());
  camera.srcObject = null;
  for (const id of ["camera", "poseGuide", "skeleton", "countdown", "phase", "calibrationPanel", "assessmentPanel", "btnCalibrate"]) visible(id, false);
  visible("demo", run.exercise === "squat");
  visible("previewLabel", run.exercise === "squat");
  $("btnStop").disabled = $("btnCalibrate").disabled = true;
  let receivedReport = false;
  if (run.key && run.countdownDone && showReport) {
    $("cue").textContent = "Готовим отчёт…";
    try {
      await run.pending?.catch(() => {});
      await run.recalibration?.catch(() => {});
      const summary = await api("finish", {headers: {"X-Session": run.key}});
      report = {...summary, ms: duration};
      receivedReport = true;
      $("reps").textContent = summary.reps;
      $("timer").textContent = formatTime(duration);
    } catch (err) {
      message = [message, "Не удалось получить отчёт. " + err.message].filter(Boolean).join(" ");
    }
  } else {
    releaseSession(run.key);
  }
  active = null;
  $("btnStop").textContent = "Завершить";
  $("btnStart").disabled = false;
  $("exercise").disabled = false;
  $("btnReport").disabled = !report;
  $("cue").textContent = "Для начала тренировки нажмите «Начать»";
  $("cameraError").textContent = message;
  visible("cameraError", Boolean(message));
  if (receivedReport && !message) openReport();
}

function drawAssessment(frame, pending = null) {
  const exercise = exercises[selectedExercise];
  visible("poseGuide", !frame.ready && selectedExercise === "squat");
  visible("calibrationPanel", !frame.ready);
  visible("assessmentPanel", frame.ready);
  if (!frame.ready) {
    $("calibrationProgress").value = frame.calibration;
    $("calibrationPercent").textContent = frame.calibration + "%";
    $("calibrationStatus").textContent = pushupSetupLabels[frame.setup_issue] || frame.setup_hint || (frame.wrong_view
      ? "Ракурс не подходит. Повернитесь боком к камере."
      : exercise.setup);
    return;
  }
  const last = pending ?? frame.assessment;
  $("assessmentTitle").textContent = last
    ? [last.rep === null ? last.category : `Повторение № ${last.rep}`, last.outcome].join(" · ")
    : "Калибровка завершена. Ожидание первой попытки.";
  for (const [code, label] of Object.entries(exercise.labels)) {
    const outcome = last?.rules[code] ?? "не оценено";
    const mark = $("rule" + code);
    mark.textContent = label + " — " + outcome;
    mark.dataset.status = ruleStyles[outcome] ?? "unknown";
  }
  $("assessmentScore").textContent = pending ? "Проверяем выпрямление…" :
    last?.score != null ? `Балл — ${last.score}/100` : last?.note ?? "";
  const summary = frame.summary;
  if (summary) {
    const grade = summary.rating === null ? "—" : `${summary.rating}/5${summary.preliminary ? " (предварительно)" : ""}`;
    $("assessmentSummary").textContent = `Неполных — ${summary.partial} · Не оценено — ${summary.not_evaluated} · Оценка — ${grade}`;
  }
}

function showCorrection(message = "", severity = "") {
  const correction = $("correction");
  if (correction.textContent !== message) correction.textContent = message;
  $("hint").dataset.correction = severity;
  visible("cue", !message);
}

function handleFrame(run, frame, capturedAt) {
  const exercise = exercises[run.exercise];
  run.frame = frame;
  drawPose(run.frame);
  $("reps").textContent = frame.count;
  if (!frame.ready) {
    drawAssessment(frame);
    run.correctionUntil = 0;
    run.pendingAssessment = null;
    const setupIssue = frame.setup_issue ?? null;
    if (run.setupIssue !== setupIssue) {
      stopVoiceHints();
      run.setupIssue = setupIssue;
      run.setupHintQueued = false;
    }
    if (setupIssue && !run.setupHintQueued && voiceToggle.checked && voiceContext) {
      run.setupHintQueued = true;
      voiceQueue.push({code: setupIssue});
      playNextVoiceHint();
    }
    showCorrection();
    visible("phase", false);
    $("cue").textContent = frame.setup_hint || (frame.wrong_view && frame.calibration === 0
      ? "Повернитесь боком к камере."
      : exercise.setup);
    return;
  }
  if (run.setupIssue) {
    stopVoiceHints();
    run.setupIssue = null;
    run.setupHintQueued = false;
  }
  if (run.started === null) run.started = performance.now();
  const now = performance.now();
  for (const assessment of frame.preliminary_assessments) {
    run.pendingAssessment = assessment;
  }
  for (const assessment of [...frame.preliminary_assessments, ...frame.assessments]) {
    const newAttempt = !run.feedback.has(assessment.attempt);
    if (newAttempt) {
      run.feedback.set(assessment.attempt, {capturedAt, codes: new Set(), voiced: false});
    }
    const feedback = run.feedback.get(assessment.attempt);
    const unseen = Object.keys(exercise.corrections).filter(code => !feedback.codes.has(code));
    const errors = unseen.filter(key => assessment.rules[key] === "ошибка");
    const warnings = unseen.filter(key => assessment.rules[key] === "предупреждение");
    const code = errors[0] ?? warnings[0];
    if (code || newAttempt) {
      run.correction = exercise.corrections[code] ?? "";
      run.correctionStatus = code ? ruleStyles[assessment.rules[code]] : "";
      run.correctionUntil = code ? now + CORRECTION_MS : 0;
    }
    run.assessmentNotice = assessment.note ?? "";
    run.assessmentNoticeUntil = run.assessmentNotice ? now + CORRECTION_MS : 0;
    for (const issue of [...errors, ...warnings]) {
      feedback.codes.add(issue);
      if (voiceToggle.checked && voiceContext) {
        voiceQueue.push({code: issue, key: run.key, attempt: assessment.attempt, feedback, queuedAt: now});
      }
    }
  }
  if (frame.assessments.some(result => result.attempt === run.pendingAssessment?.attempt)) {
    run.pendingAssessment = null;
  }
  drawAssessment(frame, run.pendingAssessment);
  playNextVoiceHint();
  visible("phase", frame.angle !== null);
  if (frame.angle !== null) $("phase").textContent = phases[frame.phase] + " · " + Math.round(frame.angle) + "°";
  const showAdvice = frame.sides > 0 && now < run.correctionUntil;
  showCorrection(showAdvice ? run.correction : "", showAdvice ? run.correctionStatus : "");
  $("cue").textContent = !frame.sides
    ? exercise.view
    : now < run.assessmentNoticeUntil ? run.assessmentNotice : exercise.cues[frame.phase];
}

async function processFrame(run) {
  if (active !== run || run.finishing || run.recalibration) return;
  const epoch = run.frameEpoch;
  let nextDelay = 16;
  try {
    if (camera.readyState >= 2 && camera.currentTime !== run.videoTime) {
      run.videoTime = camera.currentTime;
      const capturedAt = performance.now();
      const scale = Math.min(1, 640 / Math.max(camera.videoWidth, camera.videoHeight));
      capture.width = Math.max(1, Math.round(camera.videoWidth * scale));
      capture.height = Math.max(1, Math.round(camera.videoHeight * scale));
      capture.getContext("2d").drawImage(camera, 0, 0, capture.width, capture.height);
      const blob = await new Promise(resolve => capture.toBlob(resolve, "image/jpeg", 0.84));
      if (active !== run || run.finishing || epoch !== run.frameEpoch) return;
      if (!blob) throw new Error("Не удалось получить кадр камеры.");
      run.pending = api("frame", {headers: {"X-Session": run.key}, body: blob});
      const frame = await run.pending;
      run.pending = null;
      if (active !== run || run.finishing || epoch !== run.frameEpoch) return;
      handleFrame(run, frame, capturedAt);
      if (run.exercise === "situp") nextDelay = 0;
    }
    run.next = setTimeout(() => processFrame(run), nextDelay);
  } catch (err) {
    finish(run, "Обработка остановлена. " + err.message);
  }
}

async function start() {
  if (active) return;
  const run = {stream: null, key: null, started: null, countdownDone: false, frameEpoch: 0,
               exercise: selectedExercise, correctionUntil: 0, feedback: new Map(), pendingAssessment: null,
               setupIssue: null, setupHintQueued: false};
  active = run;
  const exercise = exercises[run.exercise];
  prepareVoice();
  $("ruleGrid").replaceChildren(...Object.keys(exercise.labels).map(code => {
    const item = document.createElement("li");
    const mark = document.createElement("span");
    mark.id = "rule" + code;
    mark.className = "rule-mark";
    item.append(mark);
    return item;
  }));
  setChoices(false);
  $("exercise").disabled = $("btnStart").disabled = $("btnReport").disabled = true;
  $("btnStop").disabled = false;
  $("btnStop").textContent = "Отменить";
  $("cue").textContent = "Разрешите браузеру доступ к камере";
  visible("cameraError", false);
  try {
    if (!navigator.mediaDevices?.getUserMedia) throw new Error("Откройте сайт по локальному адресу из окна запуска.");
    const stream = await navigator.mediaDevices.getUserMedia({
      video: {width: {ideal: 960}, height: {ideal: 720}, facingMode: "user"}, audio: false,
    });
    if (active !== run) { stream.getTracks().forEach(track => track.stop()); return; }
    run.stream = stream;
    const track = stream.getVideoTracks()[0];
    track.onended = () => finish(run, "Камера отключена. Подключите её и нажмите «Начать».");
    camera.srcObject = stream;
    await camera.play();
    if (active !== run || run.finishing) return;
    if (track.readyState !== "live") throw new Error("Камера отключена.");
    visible("demo", false);
    visible("previewLabel", false);
    visible("camera", true);
    sizePoseGuide();
    visible("poseGuide", run.exercise === "squat");
    $("cue").textContent = "Подключение к модели…";
    const {session} = await api("session", {headers: {"X-Exercise": run.exercise}});
    if (active !== run) { releaseSession(session); return; }
    run.key = session;
    drawPose(null);
    $("reps").textContent = "0";
    $("timer").textContent = "00:00";
    if (run.exercise === "situp") {
      run.countdownDone = true;
      visible("skeleton", true);
      drawAssessment({ready: false, calibration: 0, wrong_view: false});
      visible("btnCalibrate", true);
      $("btnCalibrate").disabled = false;
      $("btnStop").textContent = "Завершить";
      $("cue").textContent = exercise.setup;
      run.clock = setInterval(() => {
        if (run.started !== null) $("timer").textContent = formatTime(performance.now() - run.started);
      }, 100);
      processFrame(run);
      return;
    }
    $("countdownNum").textContent = "10";
    visible("countdown", true);
    const deadline = performance.now() + 10000;
    run.clock = setInterval(() => {
      const now = performance.now();
      if (run.started !== null) { $("timer").textContent = formatTime(now - run.started); return; }
      if (run.countdownDone) return;
      const left = Math.ceil((deadline - now) / 1000);
      if (left > 0) { $("countdownNum").textContent = left; return; }
      run.countdownDone = true;
      visible("countdown", false);
      visible("skeleton", true);
      drawAssessment({ready: false, calibration: 0, wrong_view: false});
      visible("btnCalibrate", true);
      $("btnCalibrate").disabled = false;
      $("btnStop").textContent = "Завершить";
      $("cue").textContent = exercise.setup;
      processFrame(run);
    }, 100);
  } catch (err) {
    const reasons = {
      NotAllowedError: "Доступ к камере запрещён. Разрешите его в настройках сайта и снова нажмите «Начать».",
      NotFoundError: "Камера не найдена. Подключите камеру и попробуйте ещё раз.",
      NotReadableError: "Камера недоступна. Проверьте подключение и закройте приложения, которые её используют.",
    };
    finish(run, reasons[err.name] || "Не удалось начать тренировку. " + err.message);
  }
}
$("btnStart").onclick = start;
$("btnStop").onclick = () => { if (active) finish(active); };
$("btnReport").onclick = openReport;
$("btnCalibrate").onclick = async () => {
  const run = active;
  if (!run || run.finishing || run.recalibration) return;
  $("btnCalibrate").disabled = true;
  run.correctionUntil = 0;
  run.pendingAssessment = null;
  run.setupIssue = null;
  run.setupHintQueued = false;
  stopVoiceHints();
  showCorrection();
  run.frameEpoch += 1;
  run.frame = null;
  drawPose(null);
  clearTimeout(run.next);
  drawAssessment({ready: false, calibration: 0, wrong_view: false});
  visible("phase", false);
  run.recalibration = (async () => {
    await run.pending;
    if (!run.finishing) await api("recalibrate", {headers: {"X-Session": run.key}});
  })();
  try {
    await run.recalibration;
  } catch (err) {
    run.recalibration = null;
    finish(run, err.message);
    return;
  }
  run.recalibration = null;
  if (active !== run || run.finishing) return;
  $("btnCalibrate").disabled = false;
  processFrame(run);
};
window.addEventListener("pagehide", () => { if (active) finish(active, "", false); });
