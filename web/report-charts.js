"use strict";

const reportRuleNames = {
  E1: ["Недостаточная", "глубина"],
  E2: ["Чрезмерный наклон", "корпуса"],
  E3: ["Таз поднимается", "раньше плеч"],
  E4: ["Неполное", "выпрямление"],
};
const matrixStatuses = {
  "норма": {mark: "✓", style: "ok"},
  "предупреждение": {mark: "△", style: "warning"},
  "ошибка": {mark: "×", style: "error"},
  "не оценено": {mark: "—", style: "unknown"},
};
const barSeries = [
  {status: "предупреждение", label: "Предупреждения"},
  {status: "ошибка", label: "Ошибки"},
];

function reportChartData(attempts, names) {
  const counts = Object.fromEntries(Object.keys(names).map(code => [
    code, Object.fromEntries(barSeries.map(({status}) => [status, 0])),
  ]));
  let total = 0;
  let scored = 0;
  const repetitions = attempts.filter(attempt => attempt.rep !== null).map(attempt => {
    for (const [code, totals] of Object.entries(counts)) {
      const status = attempt.rules[code];
      if (Object.hasOwn(totals, status)) totals[status]++;
    }
    if (attempt.score !== null) {
      total += attempt.score;
      scored++;
    }
    return {...attempt, average: scored ? total / scored : null};
  });
  return {repetitions, counts, scored};
}

function renderErrorBars(counts, names) {
  const maximum = Math.max(1, ...Object.values(counts).flatMap(totals => Object.values(totals)));
  const bars = document.getElementById("errorBars");
  bars.style.gridTemplateColumns = `repeat(${Object.keys(names).length}, minmax(0, 1fr))`;
  const labels = document.getElementById("errorChartLabels");
  bars.replaceChildren();
  labels.replaceChildren();
  for (const [code, lines] of Object.entries(names)) {
    const name = lines.join(" ");
    const column = document.createElement("li");
    const pair = document.createElement("div");
    pair.className = "error-bar-pair";
    const label = document.createElement("b");
    label.textContent = code;
    column.setAttribute("aria-label", [name, ...barSeries.map(series => `${series.label} — ${counts[code][series.status]}`)].join(". "));
    for (const {status} of barSeries) {
      const track = document.createElement("div");
      track.className = "error-bar-track";
      const bar = document.createElement("div");
      bar.className = "error-bar";
      bar.dataset.status = matrixStatuses[status].style;
      const count = document.createElement("span");
      count.textContent = counts[code][status];
      bar.style.height = `${100 * counts[code][status] / maximum}px`;
      track.append(count, bar);
      pair.append(track);
    }
    column.append(pair, label);
    bars.append(column);

    const description = document.createElement("li");
    const key = document.createElement("b");
    key.textContent = code;
    description.append(key, ` ${name}`);
    labels.append(description);
  }
}

function renderErrorMatrix(repetitions, names) {
  const table = document.getElementById("errorMatrix");
  table.replaceChildren();
  const header = table.createTHead().insertRow();
  const first = document.createElement("th");
  first.scope = "col";
  first.textContent = "Признак";
  header.append(first);
  for (const {rep} of repetitions) {
    const cell = document.createElement("th");
    cell.scope = "col";
    cell.textContent = rep;
    cell.setAttribute("aria-label", `Повторение ${rep}`);
    header.append(cell);
  }

  const body = table.createTBody();
  for (const [code, [firstLine, secondLine]] of Object.entries(names)) {
    const row = body.insertRow();
    const label = document.createElement("th");
    label.scope = "row";
    label.textContent = `${code} ${firstLine}`;
    if (secondLine) label.append(document.createElement("br"), secondLine);
    row.append(label);
    for (const {rules} of repetitions) {
      const status = rules[code] ?? "не оценено";
      const {mark, style} = matrixStatuses[status];
      const cell = row.insertCell();
      cell.dataset.status = style;
      cell.textContent = mark;
      cell.title = status;
      cell.setAttribute("aria-label", status);
    }
  }

  const legend = document.getElementById("matrixLegend");
  legend.replaceChildren();
  for (const [status, {mark, style}] of Object.entries(matrixStatuses)) {
    const item = document.createElement("li");
    const symbol = document.createElement("span");
    symbol.dataset.status = style;
    symbol.textContent = mark;
    symbol.setAttribute("aria-hidden", "true");
    item.append(symbol, status);
    legend.append(item);
  }
}

function scorePlotElement(parent, tag, attributes = {}, text = "") {
  const element = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [name, value] of Object.entries(attributes)) element.setAttribute(name, value);
  if (text) element.textContent = text;
  parent.append(element);
  return element;
}

function renderScorePlot(repetitions) {
  const plot = document.getElementById("scorePlot");
  plot.replaceChildren();
  const width = Math.max(460, 92 + repetitions.length * 34);
  const left = 46, right = width - 18, top = 14, bottom = 178;
  const x = index => left + (index + 0.5) * (right - left) / repetitions.length;
  const y = value => bottom - value * (bottom - top) / 100;
  plot.setAttribute("viewBox", `0 0 ${width} 225`);
  plot.style.minWidth = `${width}px`;
  scorePlotElement(plot, "title", {id: "scorePlotTitle"}, "Балл за повторение и накопительный средний балл, от 0 до 100");
  for (const value of [0, 25, 50, 75, 100]) {
    scorePlotElement(plot, "line", {x1: left, x2: right, y1: y(value), y2: y(value)});
    scorePlotElement(plot, "text", {x: left - 8, y: y(value), "text-anchor": "end", "dominant-baseline": "middle"}, String(value));
  }
  repetitions.forEach(({rep}, index) => {
    scorePlotElement(plot, "text", {x: x(index), y: bottom + 19, "text-anchor": "middle"}, String(rep));
  });
  scorePlotElement(plot, "text", {x: (left + right) / 2, y: 218, "text-anchor": "middle"}, "Номер повторения");

  for (const [key, label] of [["average", "Средний балл"], ["score", "Баллы за повторение"]]) {
    const series = scorePlotElement(plot, "g", {class: `score-series ${key}`});
    const path = repetitions.map((rep, index) => {
      if (rep[key] === null) return "";
      const connect = index > 0 && repetitions[index - 1][key] !== null;
      return `${connect ? "L" : "M"}${x(index)} ${y(rep[key])}`;
    }).join(" ");
    scorePlotElement(series, "path", {d: path});
    repetitions.forEach((rep, index) => {
      if (rep[key] === null) return;
      const point = scorePlotElement(series, "circle", {cx: x(index), cy: y(rep[key]), r: key === "average" ? 5 : 3});
      const value = rep[key].toLocaleString("ru", {maximumFractionDigits: 1});
      scorePlotElement(point, "title", {}, `Повторение ${rep.rep} · ${label} — ${value}/100`);
    });
  }
}

function renderReportCharts(attempts, ruleNames) {
  const names = ruleNames ? Object.fromEntries(Object.entries(ruleNames).map(([code, name]) => [code, [name]])) : reportRuleNames;
  const {repetitions, counts, scored} = reportChartData(attempts, names);
  document.getElementById("reportCharts").classList.toggle("hidden", !repetitions.length);
  document.getElementById("reportChartEmpty").classList.toggle("hidden", Boolean(repetitions.length));
  if (!repetitions.length) return;
  document.getElementById("reportChartScope").classList.toggle("hidden", attempts.length === repetitions.length);
  renderErrorBars(counts, names);
  renderErrorMatrix(repetitions, names);
  document.getElementById("scoreChart").classList.toggle("hidden", !scored);
  document.getElementById("scoreChartEmpty").classList.toggle("hidden", Boolean(scored));
  if (scored) renderScorePlot(repetitions);
}
