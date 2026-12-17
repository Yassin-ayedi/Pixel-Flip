// EO-RX Integrity Monitor: live console over the receiver's verdicts.
"use strict";

const MAX_ROWS = 400;
const AOI = { lat0: 47.85, lat1: 48.55, lon0: 11.25, lon1: 11.95 };   // emulated farm region
const S = { events: [], attackMap: {}, selected: null, health: null, live: false, acked: loadAcked() };
const $ = (id) => document.getElementById(id);

function loadAcked() {
  try { return new Set(JSON.parse(localStorage.getItem("eorx-acked") || "[]")); } catch { return new Set(); }
}
function saveAcked() {
  try { localStorage.setItem("eorx-acked", JSON.stringify([...S.acked])); } catch { /* storage unavailable */ }
}

function el(tag, attrs = {}, ...kids) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") n.className = v; else if (k === "text") n.textContent = v; else n.setAttribute(k, v);
  }
  for (const c of kids) if (c != null) n.append(c);
  return n;
}

// 2026-11-20T17:10:21Z -> 2026-324T17:10:21Z (day of year, as ground systems print it)
function doy(iso) {
  if (!iso || typeof iso !== "string") return "--";
  const d = new Date(iso);
  if (isNaN(d)) return String(iso);
  const start = Date.UTC(d.getUTCFullYear(), 0, 1);
  const n = Math.floor((d - start) / 86400000) + 1;
  return `${d.getUTCFullYear()}-${String(n).padStart(3, "0")}T${iso.slice(11, 19)}Z`;
}
const num = (x) => (typeof x === "number" && isFinite(x) ? x : null);
const lowThr = (e) => num(e.review_threshold) ?? num(e.threshold);   // start of the REVIEW band
const severity = (v) => (v === "REJECTED" ? "ALARM" : v === "NOT_DETECTED" ? null : "WARN");
const imgUrl = (id, kind = "image") => `/api/products/${encodeURIComponent(id)}/${kind}`;

function codesOf(e) {
  const keys = e.reason_codes?.length ? e.reason_codes : (e.verdict === "SUSPECTED" ? ["SUSPECTED"] : []);
  return keys.map((c) => ({ code: c, ...(S.attackMap[c] || { phase: "?", technique: "?", meaning: c }) }));
}

/* ---------- product log ---------- */
function logRow(e, isNew) {
  const sc = num(e.score), th = num(e.threshold), lo = lowThr(e);
  const over = sc != null && lo != null && sc >= lo;
  const l1 = e.layer1 + (e.reason_codes?.length ? ` ${e.reason_codes.join(",")}` : "");
  // Short time in the log (the full day-of-year timestamp is in the inspector).
  const tr = el("tr", isNew ? { class: "new" } : {},
    el("td", { text: (e.time || "").slice(11, 19) || "--" }),
    el("td", { class: "hl", text: e.image_id }),
    el("td", {}, el("span", { class: `st st-${e.verdict}`, text: e.verdict })),
    el("td", { class: `l1-${e.layer1}`, text: l1 }),
    el("td", { class: "r" + (over ? " over" : ""), text: sc == null ? "----" : sc.toFixed(3),
      title: th == null ? "" : (lo != null && lo < th ? `review ${lo.toFixed(3)} · alarm ${th.toFixed(3)}` : `threshold ${th.toFixed(3)}`) }),
    el("td", { class: "r", text: Math.round(e.timings_ms?.total_ms ?? 0) }),
    el("td", { class: "dim", text: e.sensor_id ?? "--" }),
    el("td", { class: "dim", text: e.key_id ?? "--" }));
  tr.dataset.id = e.image_id;
  tr.onclick = () => select(e);
  return tr;
}

/* ---------- alarms ---------- */
// Alert ids repeat (ALERT-<code>): each alert is acknowledged on its own (id + time).
const akey = (e) => (e.verdict === "ALERT" ? `${e.image_id}@${e.time}` : e.image_id);
function alarmItem(e) {
  const sev = severity(e.verdict);
  const acked = S.acked.has(akey(e));
  const c = codesOf(e);
  const ackBtn = el("button", { class: "btn ack", text: acked ? "ACKED" : "ACK" });
  ackBtn.onclick = (ev) => { ev.stopPropagation(); ack(akey(e)); };
  const li = el("li", { class: `sev-${sev} ${acked ? "acked" : "unacked"}` },
    el("div", { class: "al-top" },
      el("span", {}, el("span", { class: "sev", text: sev }), " ", el("span", { class: "dim", text: doy(e.time) })),
      ackBtn),
    el("div", {}, el("span", { class: "al-code", text: c.map((x) => x.code).join(" ") || e.verdict }),
      " ", el("span", { text: e.detail?.image_id || e.image_id })),
    el("div", { text: c.map((x) => x.meaning).join(" ") }),
    el("div", { class: "al-tech", text: c.map((x) => `${x.phase.toUpperCase()} · ${x.technique}`).join(" | ") }));
  li.dataset.id = akey(e);
  li.onclick = () => select(e);
  return li;
}

function ack(id) {
  S.acked.add(id); saveAcked();
  const li = document.querySelector(`#alarms li[data-id="${CSS.escape(id)}"]`);
  if (li) { li.classList.replace("unacked", "acked"); li.querySelector(".ack").textContent = "ACKED"; }
  renderCounts();
}
$("ack-all").onclick = () => {
  for (const e of S.events) if (severity(e.verdict)) S.acked.add(akey(e));
  saveAcked();
  document.querySelectorAll("#alarms li").forEach((li) => {
    li.classList.replace("unacked", "acked"); li.querySelector(".ack").textContent = "ACKED";
  });
  renderCounts();
};

/* ---------- inspector ---------- */
async function select(e) {
  S.selected = e.image_id;
  document.querySelectorAll("#log tr.sel").forEach((r) => r.classList.remove("sel"));
  document.querySelector(`#log tr[data-id="${CSS.escape(e.image_id)}"]`)?.classList.add("sel");
  $("insp-empty").hidden = true; $("insp").hidden = false;
  $("i-id").textContent = e.image_id;
  const alert = e.verdict === "ALERT";
  $("i-img").style.visibility = "visible";
  $("i-img").onerror = (ev) => { ev.target.style.visibility = "hidden"; $("i-img-cap").textContent = "RX IMAGE · NOT STORED (REJECTED BEFORE DECODING)"; };
  $("i-img-cap").textContent = "RX IMAGE";
  $("i-img").onload = null;
  if (alert) { $("i-img").src = ""; }
  else {
    // The server sends a small preview; the original size comes in a header.
    const want = e.image_id;
    fetch(imgUrl(want)).then(async (r) => {
      if (!r.ok) throw new Error(r.status);
      const size = (r.headers.get("X-Original-Size") || "").replace("x", "×");
      const url = URL.createObjectURL(await r.blob());
      if (S.selected !== want) return;
      $("i-img").src = url;
      $("i-img-cap").textContent = size ? `RX IMAGE · ${size} RGB` : "RX IMAGE";
    }).catch(() => $("i-img").onerror({ target: $("i-img") }));
  }
  const sc = num(e.score), th = num(e.threshold), lo = lowThr(e);
  const flagged = sc != null && lo != null && sc >= lo;
  $("i-ov").style.visibility = alert ? "hidden" : "visible";
  $("i-ov").onerror = (ev) => { ev.target.style.visibility = "hidden"; };
  if (!alert) $("i-ov").src = flagged ? imgUrl(e.image_id, "overlay") : imgUrl(e.image_id);
  $("i-ov").style.opacity = flagged ? 1 : 0.25;
  $("i-ov-cap").textContent = flagged ? (e.kind === "synthetic" ? "L2 · WHOLE IMAGE FLAGGED (AI-GENERATED)" : "L2 MASK · FLAGGED REGIONS (RED)") :
    (sc == null ? "L2 · NOT RUN (REJECTED AT L1)" : "L2 MASK · NO REGION ABOVE THR");
  const lat = num(e.lat), lon = num(e.lon);
  const rows = [
    ["STATUS", e.verdict], ["L1 PROVENANCE", e.layer1 + (e.reason_codes?.length ? " · " + e.reason_codes.join(", ") : "")],
    ["L2 SCORE / THR", sc == null ? "not run" : (lo != null && lo < th
      ? `${sc.toFixed(4)} · review ≥ ${lo.toFixed(4)} · alarm ≥ ${th.toFixed(4)}` : `${sc.toFixed(4)} / ${th.toFixed(4)}`)],
    ["L2 FORMAT", e.profile ? `${e.profile}${e.kind ? " · " + e.kind : ""}` : "--"],
    ["RX TIME", doy(e.time)], ["OBSERVED", doy(e.observed)], ["SIGNED", doy(e.signed_at)],
    ["SENSOR", e.sensor_id ?? "--"],
    ["POSITION", lat != null && lon != null ? `${lat.toFixed(5)}N ${lon.toFixed(5)}E` : "--"],
    ["KEY", e.key_id ?? "--"], ["SHA-256", e.sha256 ?? "--"],
    ["PROC ms", ["security_ms", "signals_ms", "model_ms", "total_ms"]
      .map((k) => `${k.replace("_ms", "")} ${e.timings_ms?.[k] ?? "-"}`).join(" · ")],
  ];
  $("i-fields").replaceChildren(...rows.flatMap(([k, v]) => [el("dt", { text: k }), el("dd", { text: String(v) })]));
  $("i-expl").textContent = e.explanation || (alert ? alertText(e) : "");
  if (alert) { $("i-img").style.visibility = "hidden"; $("i-img-cap").textContent = "SYSTEM ALERT · NO IMAGE"; }
  $("i-codes").replaceChildren(...codesOf(e).map((x) =>
    el("div", { class: "code" }, el("b", { text: x.code }), " ", x.meaning,
      el("div", { class: "dim", text: `${x.phase.toUpperCase()} · ${x.technique}` }))));
  $("i-report").href = imgUrl(e.image_id, "report");
  $("i-checks").replaceChildren(); $("i-checks-sum").textContent = "";
  try {
    const r = await (await fetch(imgUrl(e.image_id, "json"))).json();
    if (S.selected !== e.image_id) return;
    const checks = r.validation?.evidence?.checks || [];
    const failed = checks.filter((c) => !c.passed).length;
    $("i-checks-sum").textContent = `${checks.length - failed}/${checks.length} PASS`;
    $("i-checks").replaceChildren(...checks.map((c) =>
      el("li", { class: c.passed ? "" : "f", title: `${c.step}: ${c.check}${c.passed ? "" : " · " + (c.code || "")}` },
        el("i"), `${c.check}${c.passed ? "" : " · " + (c.code || "FAIL")}`)));
  } catch { $("i-checks-sum").textContent = "REPORT N/A"; }
}

function alertText(e) {
  const d = e.detail || {};
  const parts = Object.entries(d).filter(([, v]) => v != null && typeof v !== "object")
    .map(([k, v]) => `${k}: ${String(v).length > 70 ? String(v).slice(0, 67) + "..." : v}`);
  return parts.join(" · ");
}

/* ---------- coverage map ---------- */
function drawMap() {
  const cv = $("map"), dpr = window.devicePixelRatio || 1;
  const w = cv.clientWidth, h = Math.round(w * 230 / 300);
  if (cv.width !== w * dpr) { cv.width = w * dpr; cv.height = h * dpr; }
  const g = cv.getContext("2d");
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.fillStyle = "#0b1016"; g.fillRect(0, 0, w, h);
  const x = (lon) => ((lon - AOI.lon0) / (AOI.lon1 - AOI.lon0)) * w;
  const y = (lat) => h - ((lat - AOI.lat0) / (AOI.lat1 - AOI.lat0)) * h;
  g.strokeStyle = "#1a2632"; g.lineWidth = 1; g.font = "9px Consolas, monospace"; g.fillStyle = "#4b5c6d";
  for (let lon = 11.3; lon < AOI.lon1; lon += 0.1) {
    g.beginPath(); g.moveTo(x(lon) + 0.5, 0); g.lineTo(x(lon) + 0.5, h); g.stroke();
    g.fillText(lon.toFixed(1) + "E", x(lon) + 2, h - 3);
  }
  for (let lat = 47.9; lat < AOI.lat1; lat += 0.1) {
    g.beginPath(); g.moveTo(0, y(lat) + 0.5); g.lineTo(w, y(lat) + 0.5); g.stroke();
    g.fillText(lat.toFixed(1) + "N", 2, y(lat) - 2);
  }
  g.strokeStyle = "#2c4a5e"; g.setLineDash([3, 3]);                 // area of interest
  g.strokeRect(x(11.35), y(48.45), x(11.85) - x(11.35), y(47.95) - y(48.45)); g.setLineDash([]);
  const color = { NOT_DETECTED: "#3fb950", SUSPECTED: "#f0883e", REVIEW: "#e3b341", REJECTED: "#f85149" };
  const pts = S.events.slice(-MAX_ROWS);
  for (const e of pts) {
    const lat = num(e.lat), lon = num(e.lon);
    if (lat == null || lon == null) continue;
    g.fillStyle = color[e.verdict] || "#888";
    const s = e.verdict === "NOT_DETECTED" ? 2 : 4;
    g.fillRect(x(lon) - s / 2, y(lat) - s / 2, s, s);
  }
  const last = pts[pts.length - 1];
  if (last && num(last.lat) != null) {
    g.strokeStyle = "#4fb3d9"; g.beginPath(); g.arc(x(last.lon), y(last.lat), 7, 0, Math.PI * 2); g.stroke();
  }
}

/* ---------- status ---------- */
function lamp(id, cls) { $(id).className = `lamp ${cls}`; }

function renderCounts() {
  const total = S.events.length;
  const by = {};
  for (const e of S.events) by[e.verdict] = (by[e.verdict] || 0) + 1;
  const alarms = total - (by.NOT_DETECTED || 0);
  const unacked = S.events.filter((e) => severity(e.verdict) && !S.acked.has(akey(e))).length;
  $("t-total").textContent = total;
  $("t-ok").textContent = by.NOT_DETECTED || 0;
  $("t-alarm").textContent = `${alarms}${unacked ? ` (${unacked} NEW)` : ""}`;
  $("t-rate").textContent = total ? `${((100 * alarms) / total).toFixed(1)}%` : "--";
  $("alm-count").textContent = alarms ? `${unacked} UNACK / ${alarms}` : "";
  $("alm-empty").hidden = alarms > 0;
  $("log-count").textContent = `${Math.min(total, MAX_ROWS)} SHOWN`;
  return unacked;
}

function renderChain() {
  const h = S.health;
  const unacked = renderCounts();
  if (!h) return;
  const age = h.receiver.last_event_age_s;
  const stages = [
    ["DISTRIBUTION", "eo-ground:8080 · HTTP", h.distribution.ok ? "nom" : "alm",
      h.distribution.ok ? `${h.distribution.ms} ms` : "NO LINK"],
    ["RECEIVER", "pull · poll 5 s", age == null ? "wrn" : age < 90 ? "nom" : "wrn", age == null ? "--" : `${age} s ago`],
    ["L1 PROVENANCE", "Ed25519 · 22 checks", h.trust_store.active ? "nom" : "alm",
      `${h.trust_store.active} KEY${h.trust_store.revoked ? ` · ${h.trust_store.revoked} REV` : ""}`],
    ["L2 FORENSICS", h.model.file, h.model.present ? "nom" : "alm",
      S.events.length ? `THR ${num(S.events.at(-1).threshold)?.toFixed(3) ?? "--"}` : "--"],
    ["LEDGER", "replay memory", "nom", `${h.ledger.entries}`],
    ["ALARM HANDLING", "operator", unacked ? "alm" : "nom", unacked ? `${unacked} UNACK` : "CLEAR"],
  ];
  $("stages").replaceChildren(...stages.map(([nm, host, st, val]) =>
    el("li", { class: st }, el("i"), el("span", {}, el("span", { class: "nm", text: nm }), el("span", { class: "host", text: host })),
      el("span", { class: "val", text: val }))));
  lamp("lamp-link", h.distribution.ok ? "nom" : "alm");
  $("t-ledger").textContent = h.ledger.entries;
  $("t-age").textContent = age == null ? "--" : `${age} s`;
}

async function refresh() {
  try {
    const [st, hl] = await Promise.all([fetch("/api/stats").then((r) => r.json()), fetch("/api/health").then((r) => r.json())]);
    $("t-time").textContent = st.mean_ms == null ? "--" : `${Math.round(st.mean_ms)} / ${Math.round(st.p95_ms)} ms`;
    S.health = hl;
  } catch { lamp("lamp-link", "wrn"); }
  renderChain();
}

/* ---------- data flow ---------- */
function add(e, isNew) {
  S.events.push(e);
  const log = $("log");
  log.prepend(logRow(e, isNew));
  while (log.children.length > MAX_ROWS) log.lastChild.remove();
  if (severity(e.verdict)) $("alarms").prepend(alarmItem(e));
}

function connect() {
  const es = new EventSource("/api/stream");
  es.onopen = () => lamp("lamp-stream", "nom");
  es.onerror = () => lamp("lamp-stream", "wrn");
  es.onmessage = (m) => {
    let e; try { e = JSON.parse(m.data); } catch { return; }
    add(e, true); renderCounts(); drawMap();
    if (severity(e.verdict) || !S.selected) select(e);
  };
}

async function init() {
  const tick = () => { $("utc").textContent = doy(new Date().toISOString().slice(0, 19) + "Z"); };
  tick(); setInterval(tick, 1000);
  S.attackMap = await (await fetch("/api/attack-map")).json();
  const recent = await (await fetch(`/api/events?limit=${MAX_ROWS}`)).json();
  for (const e of recent) add(e, false);
  drawMap();
  if (recent.length) select(recent[recent.length - 1]);
  await refresh();
  setInterval(refresh, 5000);
  window.addEventListener("resize", drawMap);
  connect();
}
init();
