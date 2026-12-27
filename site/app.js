import { describe, grid, judge, verdict } from "./judge.js";
import { text } from "./text.js";

const $ = (id) => document.getElementById(id);
const json = (f) => fetch(f).then((r) => { if (!r.ok) throw new Error(f); return r.json(); });
const MARK = { release: "M5 13l4.5 4.5L19 7", hold: "M7 7l10 10M17 7L7 17", ultrasound: "M4 12h3l2-6 4 12 2.5-6H20" };
const lang = () => (location.hash === "#de" ? "de" : location.hash === "#en" ? "en" : navigator.language.startsWith("de") ? "de" : "en");
let t = text[lang()], model, parts, judged, now, turn = 0;

function svg(tag, at, inner) {
  const e = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const k in at) e.setAttribute(k, at[k]);
  if (inner !== undefined) e.textContent = inner;
  return e;
}
const label = (x, y, s, anchor = "middle", size = 12, fill = "#52647c") => svg("text", { x, y, "text-anchor": anchor, "font-size": size, fill }, s);

function drawSurface({ flat, smooth, at }, h, w, mm) {
  const c = $("surface"), g = c.getContext("2d"), im = g.createImageData(w, h);
  c.width = w; c.height = h;
  const peak = smooth.reduce((m, v) => Math.max(m, Math.abs(v)), 0), span = Math.min(0.3, Math.max(0.03, peak)), tilt = 0.9 / (span * 0.35);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const i = y * w + x, v = Math.max(-1, Math.min(1, smooth[i] / span)), k = Math.sqrt(Math.abs(v));
    const sx = (flat[y * w + Math.min(w - 1, x + 2)] - flat[y * w + Math.max(0, x - 2)]) * tilt, sy = (flat[Math.min(h - 1, y + 2) * w + x] - flat[Math.max(0, y - 2) * w + x]) * tilt;
    const light = Math.max(0.45, Math.min(1.25, (1 + 0.55 * (sx + sy)) / Math.sqrt(1 + 0.3 * (sx * sx + sy * sy))));
    const to = v > 0 ? [16, 84, 168] : [222, 104, 20], base = [205, 214, 224];
    for (let p = 0; p < 3; p++) im.data[4 * i + p] = (base[p] + (to[p] - base[p]) * k) * light;
    im.data[4 * i + 3] = 255;
  }
  g.putImageData(im, 0, 0);
  g.fillStyle = "#0b2545"; g.fillRect(14, h - 18, 10 / mm, 4); g.font = "600 15px Segoe UI, sans-serif"; g.fillText("10 mm", 14, h - 25);
}

function drawProfile({ smooth, at }, w, mm, depth) {
  const s = $("profile"), W = s.clientWidth || 600, H = 120, row = at[0] * w, half = Math.round(20 / mm); s.replaceChildren(); s.setAttribute("viewBox", `0 0 ${W} ${H}`);
  const v = []; for (let x = Math.max(0, at[1] - half); x <= Math.min(w - 1, at[1] + half); x++) v.push(smooth[row + x]);
  const hi = Math.max(0.03, ...v), lo = Math.min(-0.015, ...v), y = (z) => 24 + ((z - lo) / (hi - lo)) * (H - 48), x = (i) => (i / (v.length - 1)) * W;
  const line = v.map((z, i) => `${i ? "L" : "M"}${x(i).toFixed(1)} ${y(z).toFixed(1)}`).join("");
  s.append(svg("path", { d: `${line}L${W} ${H}L0 ${H}Z`, fill: "#dbe5f0" }), svg("path", { d: line, fill: "none", stroke: "#0b2545", "stroke-width": 2 }), svg("line", { x1: 0, x2: W, y1: y(0), y2: y(0), stroke: "#7d8da3", "stroke-dasharray": "3 5" }));
  s.append(label(W - 4, 14, t.dent(depth.toFixed(2)), "end", 13, "#0b2545")); s.setAttribute("aria-label", t.dent(depth.toFixed(2)));
}

function drawRange(j, limit, colour) {
  const s = $("range"), W = s.clientWidth || 280, H = 92, top = Math.max(650, j.high * 1.08), x = (v) => 8 + (v / top) * (W - 16); s.replaceChildren(); s.setAttribute("viewBox", `0 0 ${W} ${H}`);
  s.append(svg("rect", { x: 8, y: 42, width: W - 16, height: 10, rx: 5, fill: "#e4eaf1" }));
  if (!j.unknown) s.append(svg("rect", { x: x(j.low), y: 42, width: Math.max(6, x(j.high) - x(j.low)), height: 10, rx: 5, fill: colour, opacity: 0.45 }), svg("circle", { cx: x(j.estimate), cy: 47, r: 8, fill: colour, stroke: "#fff", "stroke-width": 2 }));
  if (!j.unknown) s.append(label(Math.min(W - 60, Math.max(52, x(j.estimate))), 76, `${t.range} ${Math.round(j.estimate)} mm²`));
  s.append(svg("line", { x1: x(limit), x2: x(limit), y1: 24, y2: 60, stroke: "#0b2545", "stroke-width": 2, "stroke-dasharray": "5 4" }), label(Math.min(W - 58, Math.max(56, x(limit))), 16, `${t.limitShort} ${limit} mm²`, "middle", 12, "#0b2545"));
  s.setAttribute("aria-label", `${t.range} ${Math.round(j.estimate)} mm², ${t.limitShort} ${limit} mm²`);
}

function drawVerdict() {
  const limit = +$("limit").value; $("limitout").textContent = `${limit} mm²`; drawProof(limit);
  if (!now) return;
  const large = !!now.part.other_standard; $("refs").hidden = !large;
  now.judged = judge(model, now.surface.numbers, now.part.plies, now.part.quasi, large && $("useplate").checked ? model.plate : null);
  const j = now.judged, v = verdict(j, limit), r = { estimate: Math.round(j.estimate), low: Math.floor(j.low), high: Math.ceil(j.high) };
  $("result").className = `result ${v}`; $("mark").setAttribute("d", MARK[v]); $("word").textContent = t.word[v];
  $("why").textContent = t.why[j.unknown ? "unknown" : v](r, limit);
  drawRange(j, limit, { release: "#0a7a4b", hold: "#b3261e", ultrasound: "#9a5b00" }[v]);
}

function count(limit) {
  const s = { limit, n: judged.length, bad: 0, miss: 0, free: 0, hold: 0, ask: 0 };
  for (const [area, , low, high, unknown] of judged) {
    const v = verdict({ low, high, unknown }, limit), bad = area > limit;
    s.bad += bad; if (v === "release") bad ? s.miss++ : s.free++; else v === "hold" ? s.hold++ : s.ask++;
  }
  s.good = Math.round((100 * s.free) / Math.max(1, s.n - s.bad)); return s;
}

function drawProof(limit) {
  $("score").innerHTML = t.score(count(limit));
  const s = $("chart"), W = s.clientWidth || 900, H = s.clientHeight || 420, L = 58, B = 48, top = 1800, root = (v) => Math.sqrt(v / top);
  const x = (v) => L + root(Math.min(v, 1000)) / root(1000) * (W - L - 14), y = (v) => H - B - root(Math.min(v, top)) * (H - B - 12); s.replaceChildren(); s.setAttribute("viewBox", `0 0 ${W} ${H}`); s.setAttribute("aria-label", $("score").textContent);
  for (const v of [100, 300, 600, 1000, 1500]) s.append(svg("line", { x1: L, x2: W - 14, y1: y(v), y2: y(v), stroke: "#e4eaf1" }), label(L - 8, y(v) + 4, v, "end"));
  for (const v of [0, 50, 100, 200, 300, 500, 700, 1000]) s.append(label(x(v), H - B + 18, v));
  s.append(label((W + L) / 2, H - 8, t.x, "middle", 13)); const yl = label(14, H / 2 - 10, t.y, "middle", 13); yl.setAttribute("transform", `rotate(-90 14 ${H / 2 - 10})`); s.append(yl);
  s.append(svg("rect", { x: x(0), y: y(limit), width: W - 14 - x(0), height: y(0) - y(limit), fill: "#0a7a4b", opacity: 0.07 }), svg("line", { x1: x(limit), x2: x(limit), y1: 12, y2: H - B, stroke: "#0b2545", "stroke-width": 1.5, "stroke-dasharray": "5 4" }));
  s.append(label(x(limit) + 6, 22, `${t.limitShort} ${limit}`, "start", 12, "#0b2545"));
  for (const [area, , low, high, unknown] of judged) {
    const go = verdict({ low, high, unknown }, limit) === "release", cx = x(area), cy = y(high), miss = go && area > limit;
    const dot = miss ? svg("rect", { x: cx - 6, y: cy - 6, width: 12, height: 12, fill: "#b3261e", transform: `rotate(45 ${cx} ${cy})` }) : svg("circle", { cx, cy, r: 5, fill: go ? "#0a7a4b" : "#fff", stroke: go ? "#fff" : "#7d8da3", "stroke-width": go ? 1 : 1.8 });
    const hit = svg("circle", { cx, cy, r: 11, fill: "transparent" });
    hit.onpointerenter = () => { const b = $("tip"); b.hidden = false; b.textContent = t.tip(Math.round(area), high); b.style.left = Math.min(cx + 24, W - 170) + "px"; b.style.top = Math.max(4, cy - 34) + "px"; };
    hit.onpointerleave = () => ($("tip").hidden = true); s.append(dot, hit);
  }
}

function drawTable() {
  const row = (tag, cells) => { const r = document.createElement("tr"); for (const c of cells) { const e = document.createElement(tag); e.textContent = c; r.append(e); } return r; };
  $("table").replaceChildren(row("th", t.head), ...[130, 200, 300, 400, 500, 600].map((l) => { const s = count(l); return row("td", [l, s.bad, s.miss, s.good + "%", s.hold, s.ask]); }));
}

function drawPart() {
  const { part: p, data, seen } = now;
  $("partname").textContent = p.id ? `${t.part} ${parts.indexOf(p) + 1}` : t.mine; $("partinfo").textContent = t.info(p);
  $("inside").classList.toggle("open", seen); $("scancap").textContent = !p.id ? t.none : seen ? t.truth(p) : "";
  $("reveal").hidden = !p.id; if (p.id) { $("scan").src = `parts/${p.id}.jpg`; $("scan").alt = t.truth(p); }
  drawSurface(now.surface, data.h, data.w, data.mm); drawProfile(now.surface, data.w, data.mm, now.surface.numbers.depth);
  $("surface").setAttribute("aria-label", `${t.surfaceCap} ${t.dent(now.surface.numbers.depth.toFixed(2))}`);
  for (const [i, b] of [...$("parts").children].entries()) b.setAttribute("aria-pressed", parts[i] === p);
  const on = $("parts").querySelector("[aria-pressed=true]"); if (on) $("parts").scrollLeft = on.offsetLeft - $("parts").offsetLeft - 60;
  drawVerdict();
}

function check(p, data) {
  const s = describe(data);
  now = { part: p, data, surface: s, seen: false }; drawPart();
}

async function open(p) {
  const mine = ++turn, r = await fetch(`parts/${p.id}.bin`); if (!r.ok) throw new Error(p.id);
  const v = new DataView(await r.arrayBuffer()); if (mine !== turn) return;   // a newer click wins
  check(p, { a: Float64Array.from({ length: p.h * p.w }, (_, i) => v.getInt16(2 * i, true) / 1e4), h: p.h, w: p.w, mm: p.mm });
}

async function readScan(file) {
  const lines = file.stream().pipeThrough(new TextDecoderStream()).getReader(), rows = []; let rest = "", w = 0;
  const add = (l) => {
    if (!l.trim()) return;
    const v = Float32Array.from(l.trim().split(/[,;\t]/), (c) => (c.trim() === "" ? NaN : Number(c)));
    if (w && v.length !== w) throw new Error("read"); w = v.length; rows.push(v);
    if (rows.length * w > 25e6) throw new Error("big");
  };
  for (;;) { const { done, value } = await lines.read(); if (done) break; const part = (rest + value.replace(/^\uFEFF/, "")).split("\n"); rest = part.pop(); part.forEach(add); }
  add(rest);
  const a = new Float32Array(rows.length * w); rows.forEach((r, i) => a.set(r, i * w));
  if (a.length < 100 || a.reduce((n, v) => n + Number.isFinite(v), 0) < a.length * 0.9) throw new Error("read");
  return { a, h: rows.length, w };
}

function speak() {
  t = text[lang()]; document.documentElement.lang = lang(); $("lang").textContent = lang() === "de" ? "English" : "Deutsch"; $("lang").lang = lang() === "de" ? "en" : "de";
  document.querySelectorAll("[data-t]").forEach((e) => (e.textContent = t[e.dataset.t]));
  if (!parts) return;
  $("parts").replaceChildren(...parts.map((p, i) => { const b = document.createElement("button"); b.type = "button"; b.textContent = `${t.part} ${i + 1}`; b.onclick = () => open(p).catch(fail); return b; }));
  drawTable(); now ? drawPart() : drawVerdict();
}
const fail = () => { $("why").textContent = t.loadError; };

$("lang").onclick = () => { location.hash = lang() === "de" ? "en" : "de"; };
addEventListener("hashchange", speak); $("limit").oninput = $("useplate").onchange = drawVerdict;
const sized = new ResizeObserver(() => { if (now) { drawProfile(now.surface, now.data.w, now.data.mm, now.surface.numbers.depth); drawVerdict(); } });
["profile", "range", "chart"].forEach((id) => sized.observe($(id)));
$("reveal").onclick = () => { now.seen = true; drawPart(); };
$("form").onsubmit = async (e) => {
  e.preventDefault(); const file = $("file").files[0], mine = ++turn; $("problem").textContent = t.reading;
  try {
    const s = await readScan(file), data = grid(s.a, s.h, s.w, +$("step").value); if (mine !== turn) return;
    check({ plies: +$("plies").value, quasi: +$("layup").value }, data); $("problem").textContent = "";
  } catch (x) { $("problem").textContent = t.bad[x.message] ?? t.bad.read; }
};
$("print").onclick = () => {
  if (!now) return; const j = now.judged, r = $("report"), put = (tag, s, to = r) => { const e = document.createElement(tag); e.textContent = s; to.append(e); return e; };
  r.replaceChildren(); put("h1", `AeroGate: ${t.report}`); const b = put("table", "");
  for (const [k, v] of [[t.date, new Date().toLocaleString(lang() === "de" ? "de-DE" : "en-GB")], [t.part, $("partname").textContent], [t.layers, t.info(now.part)], [t.est, j.unknown ? "-" : `${Math.round(j.estimate)} mm² (${Math.floor(j.low)} - ${Math.ceil(j.high)} mm²)`], ...(now.part.other_standard && $("useplate").checked ? [[t.refsUsed, "4"]] : []), [t.limit, `${$("limit").value} mm²`], [t.decision, $("word").textContent]]) { const row = put("tr", "", b); put("th", k, row); put("td", v, row); }
  put("p", $("why").textContent); const im = put("img", ""); im.src = $("surface").toDataURL(); if (now.seen) put("img", "").src = $("scan").src; put("p", t.demo); put("p", t.sign).className = "sign"; im.decode().finally(() => print());
};

speak();
try { [model, parts, judged] = await Promise.all(["model.json", "parts.json", "judged.json"].map(json)); speak(); await open(parts[9]); } catch { fail(); }
