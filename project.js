"use strict";

const el = (id) => document.getElementById(id);
const channel = el("channel");
const ctx = el("terrain").getContext("2d");
ctx.scale(2, 2);

// Orthographic projection. The display values are normalized to 0–255 per channel.
function xy(c, t, height) {
  const depth = c / 113;
  return [34 + depth * 186 + (t / 249) * 497, 326 - depth * 200 + (t / 249) * 94 - height * 0.45];
}
const paths = ridges.map((row, c) => {
  const line = new Path2D();
  row.forEach((height, t) => line.lineTo(...xy(c, t, height)));
  const fill = new Path2D(line);
  fill.lineTo(...xy(c, 249, -5));
  fill.lineTo(...xy(c, 0, -5));
  fill.closePath();
  return { line, fill };
});

function terrain() {
  const chosen = Number(channel.value);
  channel.style.setProperty("--pos", (100 * chosen) / channel.max + "%");
  el("current").value = String(chosen).padStart(3, "0");
  ctx.clearRect(0, 0, 750, 450);
  ctx.save();
  ctx.strokeStyle = "#c5d6f0";
  ctx.lineWidth = 1;
  ctx.setLineDash([3, 5]);
  for (const c of [0, 28, 56, 84, 113]) {
    ctx.beginPath();
    ctx.moveTo(...xy(c, 0, 305));
    ctx.lineTo(...xy(c, 0, 0));
    ctx.lineTo(...xy(c, 249, 0));
    ctx.lineTo(...xy(c, 249, 305));
    ctx.stroke();
  }
  for (const t of [0, 50, 100, 150, 200, 249]) {
    ctx.beginPath();
    ctx.moveTo(...xy(0, t, 0));
    ctx.lineTo(...xy(113, t, 0));
    ctx.stroke();
  }
  ctx.restore();
  for (let c = 113; c >= 0; c--) {
    if (c % 3 && c !== 113 && c !== chosen) continue;
    const depth = c / 113;
    const { line, fill } = paths[c];
    ctx.fillStyle = "rgba(248,252,255,0.62)";
    ctx.fill(fill);
    ctx.lineWidth = 1.85;
    ctx.lineJoin = "round";
    ctx.strokeStyle = "hsl(" + (236 - depth * 62) + " 85% " + (51 - depth * 10) + "%)";
    ctx.stroke(line);
  }
  ctx.strokeStyle = "white";
  ctx.lineWidth = 6;
  ctx.stroke(paths[chosen].line);
  ctx.strokeStyle = "#1332ad";
  ctx.lineWidth = 3.2;
  ctx.stroke(paths[chosen].line);
  for (const t of [0, 249]) {
    ctx.beginPath();
    ctx.arc(...xy(chosen, t, ridges[chosen][t]), 5.5, 0, 2 * Math.PI);
    ctx.fillStyle = "#1233ae";
    ctx.fill();
    ctx.strokeStyle = "white";
    ctx.lineWidth = 2;
    ctx.stroke();
  }
}

let loop;
function play(enabled) {
  clearInterval(loop);
  loop = null;
  if (enabled) {
    loop = setInterval(() => {
      channel.value = (Number(channel.value) + 1) % ridges.length;
      terrain();
    }, 110);
  }
  const title = enabled ? "Pause channel sweep" : "Play channel sweep";
  el("play").title = title;
  el("play").setAttribute("aria-label", title);
  el("play")
    .querySelector("path")
    .setAttribute("d", enabled ? "M6 5h3v14H6zM15 5h3v14h-3z" : "M8 5v14l11-7Z");
}
el("play").onclick = () => play(!loop);
channel.oninput = () => {
  play(false);
  terrain();
};
document.addEventListener("visibilitychange", () => {
  if (document.hidden) play(false);
});
terrain();

const buttons = Array.from(el("choices").children);
const panels = document.querySelectorAll(".token figcaption div");
const grid = el("heat").getContext("2d");
const colors = [
  [164, 145, 250],
  [80, 81, 167],
  [29, 55, 101],
  [44, 155, 194],
  [93, 248, 213],
];
function token(index) {
  buttons.forEach((button, i) => {
    button.setAttribute("aria-pressed", String(i === index));
    panels[i].hidden = i !== index;
  });
  tokens[index].forEach((v, i) => {
    const k = Math.min(3, Math.floor((v + 20) / 10));
    const f = (v + 20) / 10 - k;
    const rgb = colors[k].map((a, j) => Math.round(a * (1 - f) + colors[k + 1][j] * f));
    grid.fillStyle = "rgb(" + rgb.join(",") + ")";
    grid.fillRect((i % 16) * 32, Math.floor(i / 16) * 32, 29, 29);
  });
}
buttons.forEach((button, i) => {
  button.onclick = () => token(i);
});
token(0);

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
