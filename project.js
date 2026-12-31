"use strict";
const el = (id) => document.getElementById(id);
const palette = [
  [120, 74, 251],
  [76, 79, 255],
  [41, 140, 255],
  [14, 221, 246],
  [116, 255, 227],
];
const features = [
  [164, 145, 250],
  [80, 81, 167],
  [29, 55, 101],
  [44, 155, 194],
  [93, 248, 213],
];
function ramp(stops, n) {
  return Array.from({ length: n + 1 }, (_, i) => {
    const v = (i * (stops.length - 1)) / n,
      j = Math.min(stops.length - 2, Math.floor(v));
    const rgb = stops[j].map((a, k) => Math.round(a + (v - j) * (stops[j + 1][k] - a)));
    return "rgb(" + rgb.join(",") + ")";
  });
}
const color = ramp(palette, 255),
  feature = ramp(features, 40);
const csi = el("terrain").getContext("2d"),
  scan = el("scan").getContext("2d");
csi.scale(2, 2);
scan.scale(2, 2);
const time = el("time"),
  inspect = el("inspect");
let flat = false,
  activeChannel = 57;

// Each vertex uses one of the 114 x 250 display samples.
// Depth moves from the back-left to the front-right of the surface.
function point(c, t, h) {
  const z = c / 113,
    x = t / 249;
  return [24 + 172 * z + 574 * x, 204 + 134 * z + 79 * x - h * 0.68];
}
const mesh = ridges.map((row, c) => row.map((h, t) => point(c, t, h)));

function surface() {
  csi.save();
  csi.lineWidth = 0.7;
  csi.strokeStyle = "#5188ff55";
  csi.setLineDash([2, 5]);
  for (const t of [0, 50, 100, 150, 200, 249]) {
    csi.beginPath();
    csi.moveTo(...point(0, t, 270));
    csi.lineTo(...point(0, t, 0));
    csi.lineTo(...point(113, t, 0));
    csi.lineTo(...point(113, t, 270));
    csi.stroke();
  }
  for (const c of [0, 28, 56, 84, 113]) {
    csi.beginPath();
    csi.moveTo(...point(c, 0, 270));
    csi.lineTo(...point(c, 0, 0));
    csi.lineTo(...point(c, 249, 0));
    csi.stroke();
  }
  csi.setLineDash([]);
  // A translucent curtain attenuates the rear traces without hiding them.
  for (let c = 0; c < 114; c++) {
    const line = new Path2D();
    mesh[c].forEach(([x, y]) => line.lineTo(x, y));
    const fill = new Path2D(line);
    fill.lineTo(...point(c, 249, 0));
    fill.lineTo(...point(c, 0, 0));
    fill.closePath();
    csi.fillStyle = "rgba(7,13,40,.126)";
    csi.fill(fill);
    csi.globalCompositeOperation = "lighter";
    for (let t = 0; t < 250; t++) {
      const [x, y] = mesh[c][t],
        h = ridges[c][t];
      const ink = color[h];
      csi.fillStyle = ink;
      csi.globalAlpha = 0.47 + h / 730;
      const size = 1.05 + h / 400;
      csi.fillRect(x - size / 2, y - size / 2, size, size);
      if (t < 249) {
        csi.globalAlpha = c % 4 === 0 ? 0.69 : 0.23;
        csi.strokeStyle = ink;
        csi.lineWidth = c % 4 === 0 ? 1.05 : 0.75;
        csi.beginPath();
        csi.moveTo(x, y);
        csi.lineTo(...mesh[c][t + 1]);
        csi.stroke();
      }
      if (c && t % 4 === 0) {
        csi.globalAlpha = 0.18;
        csi.lineWidth = 0.7;
        csi.strokeStyle = ink;
        csi.beginPath();
        csi.moveTo(x, y);
        csi.lineTo(...mesh[c - 1][t]);
        csi.stroke();
      }
    }
    csi.globalAlpha = 1;
    csi.globalCompositeOperation = "source-over";
  }
  // Bloom is computed once. Only the cursor is redrawn during playback.
  csi.filter = "blur(10px)";
  csi.globalAlpha = 0.44;
  csi.globalCompositeOperation = "lighter";
  csi.drawImage(csi.canvas, 0, 0, 800, 440);
  csi.restore();
}
function heatmap() {
  csi.save();
  ridges.forEach((row, c) =>
    row.forEach((v, t) => {
      csi.fillStyle = color[v];
      csi.fillRect(25 + t * 3, 45 + c * 3, 3, 3);
    }),
  );
  csi.font = "14px monospace";
  csi.fillStyle = "#abc6ea";
  csi.fillText("CHANNEL 000", 25, 32);
  csi.fillText("CHANNEL 113", 25, 412);
  csi.textAlign = "right";
  csi.fillText("250 TIME STEPS →", 775, 412);
  csi.restore();
}

function drawScan(t) {
  scan.clearRect(0, 0, 800, 440);
  scan.save();
  const path = new Path2D();
  const ends = flat
    ? [
        [26.5 + t * 3, 45],
        [26.5 + t * 3, 387],
      ]
    : [mesh[0][t], mesh[113][t]];
  if (flat) ends.forEach((p) => path.lineTo(...p));
  else mesh.forEach((row) => path.lineTo(...row[t]));
  scan.lineJoin = "round";
  scan.lineCap = "round";
  scan.strokeStyle = "#071937aa";
  scan.lineWidth = 3.5;
  scan.stroke(path);
  scan.shadowColor = "#6bfcff";
  scan.shadowBlur = 16;
  scan.strokeStyle = "white";
  scan.lineWidth = 1.65;
  scan.stroke(path);
  for (const [x, y] of ends) {
    scan.beginPath();
    scan.arc(x, y, 5, 0, Math.PI * 2);
    scan.fillStyle = "#fff";
    scan.fill();
    scan.beginPath();
    scan.arc(x, y, 10, 0, Math.PI * 2);
    scan.strokeStyle = "#eaffff99";
    scan.lineWidth = 1;
    scan.stroke();
  }
  if (flat) {
    const y = 46.5 + activeChannel * 3;
    scan.shadowBlur = 0;
    scan.fillStyle = "#ffffffcc";
    scan.fillRect(25, y - 1, 750, 2);
    scan.fillStyle = "#edfaff";
    scan.font = "16px monospace";
    scan.textAlign = "right";
    scan.fillText("SELECTED CHANNEL  " + String(activeChannel).padStart(3, "0"), 775, 32);
    scan.strokeStyle = "#111633";
    scan.lineWidth = 3;
    scan.beginPath();
    scan.arc(ends[0][0], y, 6, 0, 2 * Math.PI);
    scan.stroke();
  }
  scan.restore();
}

function switchView(mode) {
  flat = mode;
  el("surface").setAttribute("aria-pressed", String(!mode));
  el("map").setAttribute("aria-pressed", String(mode));
  csi.clearRect(0, 0, 800, 440);
  if (mode) heatmap();
  else surface();
  drawScan(Number(time.value) - 1);
}
el("surface").onclick = () => {
  play(false);
  switchView(false);
};
el("map").onclick = () => {
  play(false);
  switchView(true);
};

const waveform = el("wave").getContext("2d");
const amplitude = ridges[0].map(
  (_, t) => ridges.reduce((sum, row) => sum + row[t], 0) / (255 * ridges.length),
);
function strip(t) {
  waveform.clearRect(0, 0, 1000, 66);
  amplitude.forEach((v, i) => {
    waveform.fillStyle = i <= t ? "#67f5e4" : "#536881";
    waveform.fillRect(i * 4, 33 - v * 33, 2, 66 * v);
  });
  waveform.fillStyle = "#fff";
  waveform.fillRect(t * 4, 0, 4, 66);
}

function grid(id, values) {
  const ctx = el(id).getContext("2d");
  values.forEach((v, i) => {
    ctx.fillStyle = feature[v + 20];
    ctx.fillRect((i % 16) * 32, Math.floor(i / 16) * 32, 29, 29);
  });
}
grid("summary", tokens[250]);
grid("classifier", tokens[251]);
const timeline = el("timeline").getContext("2d");
tokens.slice(0, 250).forEach((row, t) =>
  row.forEach((v, i) => {
    timeline.fillStyle = feature[v + 20];
    timeline.fillRect(t * 3, i, 3, 1);
  }),
);

function select(step) {
  const t = step - 1;
  time.value = inspect.value = step;
  const digits = String(step).padStart(3, "0");
  el("current").value = el("number").textContent = el("step").textContent = digits;
  el("cursor").style.left = (t + 0.5) * 0.4 + "%";
  drawScan(t);
  strip(t);
  grid("heat", tokens[t]);
}
let timer;
function play(run, intro = false) {
  clearInterval(timer);
  timer = run
    ? setInterval(
        () => {
          select((Number(time.value) % 250) + 1);
          if (intro && time.value === time.defaultValue) play(false);
        },
        intro ? 30 : 60,
      )
    : null;
  const label = run ? "Pause time sweep" : "Play time sweep";
  el("play").setAttribute("aria-label", label);
  el("play").title = label;
  el("play")
    .querySelector("path")
    .setAttribute("d", run ? "M6 5h3v14H6zM15 5h3v14h-3z" : "M8 5v14l11-7Z");
}
el("play").onclick = () => play(!timer);
for (const input of [time, inspect]) {
  input.oninput = () => {
    play(false);
    select(Number(input.value));
  };
}
const plot = el("scan");
function scrub(e, start) {
  const box = plot.getBoundingClientRect();
  const x = (800 * (e.clientX - box.left)) / box.width;
  const y = (440 * (e.clientY - box.top)) / box.height;
  let t;
  if (flat) {
    activeChannel = Math.min(113, Math.max(0, Math.floor((y - 45) / 3)));
    t = Math.floor((x - 25) / 3);
  } else if (start) {
    // Pick the closest projected sample. Keep that channel fixed during drag.
    let closest = Infinity;
    mesh.forEach((row, c) =>
      row.forEach(([u, v], i) => {
        const d = (u - x) ** 2 + (v - y) ** 2;
        if (d <= closest) {
          closest = d;
          activeChannel = c;
          t = i;
        }
      }),
    );
  } else {
    t = Math.round(((x - mesh[activeChannel][0][0]) * 249) / 574);
  }
  select(1 + Math.max(0, Math.min(249, t)));
}
plot.onpointerdown = (e) => {
  play(false);
  plot.setPointerCapture(e.pointerId);
  scrub(e, true);
};
plot.onpointermove = (e) => {
  if (plot.hasPointerCapture(e.pointerId)) scrub(e, false);
};
document.addEventListener("visibilitychange", () => {
  if (document.hidden) play(false);
});
switchView(false);
select(Number(time.value));
const motion = matchMedia("(prefers-reduced-motion: reduce)");
if (!motion.matches && !location.hash && !document.hidden && time.value === time.defaultValue) {
  select(1);
  play(true, true);
}
motion.addEventListener("change", () => play(false));
document.querySelectorAll("a[href^='#']").forEach((a) => a.addEventListener("click", () => play(false)));
document.querySelectorAll("[data-copy]").forEach((button) => {
  const label = button.querySelector("span");
  const initial = label.textContent;
  button.onclick = async () => {
    const target = el(button.dataset.copy);
    try {
      await navigator.clipboard.writeText(target.textContent);
      label.textContent = "Copied";
    } catch {
      const selection = window.getSelection();
      selection.selectAllChildren(target);
      label.textContent = "Selected";
    }
    setTimeout(() => {
      label.textContent = initial;
    }, 2200);
  };
});

function menu(open) {
  el("links").classList.toggle("open", open);
  el("menu").setAttribute("aria-expanded", String(open));
}
el("menu").onclick = () => menu(!el("links").classList.contains("open"));
el("links").onclick = () => menu(false);
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") menu(false);
});
function reveal() {
  if (location.hash === "#recording") el("recording").open = true;
}
window.addEventListener("hashchange", reveal);
document.querySelectorAll('a[href="#recording"]').forEach((link) => {
  link.onclick = () => {
    el("recording").open = true;
  };
});
reveal();
