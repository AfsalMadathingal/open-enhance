import { MixPlayer } from "./player.js";
import { Waveform } from "./waveform.js";
import { initRecorder } from "./recorder.js";

const API = "/api";
const $ = (id) => document.getElementById(id);
const views = ["viewUpload", "viewProgress", "viewError", "viewResult"];

const state = {
  engines: null,
  job: null,
  player: null,
  wave: null,
  pollTimer: 0,
  xhr: null,
  pendingId: null,
};

// ---------- helpers ----------
function show(id) {
  for (const v of views) $(v).hidden = v !== id;
  window.scrollTo({ top: 0 });
}

function fmtTime(s) {
  if (!isFinite(s) || s < 0) s = 0;
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), sec = Math.floor(s % 60);
  const mm = h ? String(m).padStart(2, "0") : String(m);
  return (h ? h + ":" : "") + mm + ":" + String(sec).padStart(2, "0");
}

function fmtBytes(n) {
  if (n < 1024 * 1024) return Math.max(1, Math.round(n / 1024)) + " KB";
  if (n < 1024 * 1024 * 1024) return (n / 1024 / 1024).toFixed(n < 100 * 1024 * 1024 ? 1 : 0) + " MB";
  return (n / 1024 / 1024 / 1024).toFixed(2) + " GB";
}

function fmtAgo(ts) {
  if (!ts) return "";
  const t = typeof ts === "number" ? (ts < 1e12 ? ts * 1000 : ts) : Date.parse(ts);
  const d = (Date.now() - t) / 1000;
  if (d < 60) return "just now";
  if (d < 3600) return Math.floor(d / 60) + " min ago";
  if (d < 86400) return Math.floor(d / 3600) + " h ago";
  return Math.floor(d / 86400) + " d ago";
}

async function errorText(res) {
  try {
    const j = await res.json();
    const d = j.detail ?? j.error ?? j.message;
    if (typeof d === "string") return d;
    if (Array.isArray(d)) return d.map((x) => x.msg || JSON.stringify(x)).join("; ");
  } catch { /* not JSON */ }
  return "The server answered with HTTP " + res.status + ".";
}

async function api(path, opts) {
  let res;
  try {
    res = await fetch(API + path, opts);
  } catch {
    throw new Error("Cannot reach the server. Check that it is running and try again.");
  }
  if (!res.ok) {
    const err = new Error(await errorText(res));
    err.status = res.status;
    throw err;
  }
  return res;
}

function setHash(id) {
  const want = id ? "#/job/" + id : "";
  if (location.hash !== want) history.replaceState(null, "", want || location.pathname);
}

function el(tag, attrs = {}, ...kids) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") n.className = v;
    else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
    else if (v !== false && v != null) n.setAttribute(k, v === true ? "" : v);
  }
  for (const k of kids) if (k != null) n.append(k);
  return n;
}

// ---------- server status + engines ----------
async function loadHealth() {
  const s = $("serverState");
  try {
    const h = await (await api("/health")).json();
    s.dataset.state = "ok";
    s.textContent = h.device ? "Server ready, " + String(h.device).toUpperCase() : "Server ready";
  } catch {
    s.dataset.state = "down";
    s.textContent = "Server offline";
  }
}

async function loadEngines() {
  const sel = $("engineSelect");
  try {
    const data = await (await api("/engines")).json();
    state.engines = data;
    sel.innerHTML = "";
    // "dereverb" is driven by the Reduce echo toggle, not picked as a model
    const list = (data.enhancers || []).filter((e) => e.name !== "dereverb");
    data.enhancers = list;
    const lim = data.limits || {};
    state.maxBytes = lim.max_upload_mb ? lim.max_upload_mb * 1024 * 1024 : 0;
    const parts = [];
    if (lim.max_upload_mb) parts.push("up to " + fmtBytes(lim.max_upload_mb * 1024 * 1024));
    if (lim.max_minutes) parts.push(lim.max_minutes >= 60 ? (lim.max_minutes / 60).toFixed(lim.max_minutes % 60 ? 1 : 0) + " hours" : lim.max_minutes + " minutes");
    if (parts.length) $("dropSub").textContent = "WAV, MP3, M4A, FLAC, MP4, MOV and most other formats, " + parts.join(" and ") + ".";
    const def = list.find((e) => e.default && e.available) || list.find((e) => e.available);
    sel.append(el("option", { value: "auto" }, "Automatic" + (def ? " (" + def.label + ")" : "")));
    for (const e of list) {
      const label = e.available ? e.label : e.label + " (unavailable)";
      sel.append(el("option", { value: e.name, disabled: !e.available, title: e.available ? e.description : e.reason }, label));
    }
    const saved = localStorage.getItem("oe:engine");
    if (saved && list.some((e) => e.name === saved && e.available)) sel.value = saved;
    const sep = data.separator;
    if (sep && !sep.available) {
      $("optMusic").checked = false;
      $("optMusic").disabled = true;
      $("musicHint").textContent = "Not available on this server" + (sep.reason ? ": " + sep.reason : ".");
    }
  } catch {
    // keep the default "Automatic" option; the upload itself will report a real failure
  }
  engineHint();
}

function engineHint() {
  const v = $("engineSelect").value;
  const list = state.engines?.enhancers || [];
  const unavailable = list.filter((e) => !e.available);
  let text;
  if (v === "auto") text = "Picks the best model installed on this server.";
  else text = list.find((e) => e.name === v)?.description || "";
  if (unavailable.length) {
    text += " Not installed: " + unavailable.map((e) => e.label + (e.reason ? " (" + e.reason + ")" : "")).join(", ") + ".";
  }
  $("engineHint").textContent = text;
}

// ---------- upload ----------
const MEDIA_EXT = /\.(wav|wave|mp3|m4a|aac|flac|ogg|oga|opus|webm|weba|aif|aiff|caf|wma|amr|mp4|m4v|mov|mkv|avi|3gp)$/i;

function startUpload(file) {
  $("uploadError").hidden = true;
  if (!file) return;
  if (!(file.type.startsWith("audio/") || file.type.startsWith("video/") || MEDIA_EXT.test(file.name))) {
    showUploadError("\"" + file.name + "\" does not look like an audio or video file. Choose a recording such as WAV, MP3, M4A or MP4.");
    return;
  }
  if (state.maxBytes && file.size > state.maxBytes) {
    showUploadError("\"" + file.name + "\" is " + fmtBytes(file.size) + ". This server accepts files up to " + fmtBytes(state.maxBytes) + ". Trim the recording or export it as MP3 first.");
    return;
  }
  stopPlayer();
  const fd = new FormData();
  fd.append("file", file, file.name);
  fd.append("engine", $("engineSelect").value);
  fd.append("separate_music", $("optMusic").checked ? "true" : "false");
  fd.append("dereverb", $("optDereverb").checked ? "true" : "false");
  localStorage.setItem("oe:engine", $("engineSelect").value);

  $("progressTitle").textContent = file.name;
  $("progressNote").textContent = "Uploading " + fmtBytes(file.size) + ". Keep this tab open until the upload finishes.";
  setProgress(0, "Uploading");
  show("viewProgress");

  const xhr = new XMLHttpRequest();
  state.xhr = xhr;
  xhr.open("POST", API + "/jobs");
  xhr.responseType = "json";
  xhr.upload.onprogress = (e) => {
    if (e.lengthComputable) setProgress(e.loaded / e.total, e.loaded >= e.total ? "Upload complete, starting" : "Uploading");
  };
  xhr.onload = () => {
    state.xhr = null;
    if (xhr.status >= 200 && xhr.status < 300 && xhr.response?.id) {
      state.pendingId = xhr.response.id;
      window.dispatchEvent(new CustomEvent("oe:uploaded", { detail: { id: xhr.response.id } }));
      setHash(xhr.response.id);
      $("progressNote").textContent = "You can leave this page open in the background. Long recordings take a few minutes.";
      setProgress(0, "Queued");
      pollJob(xhr.response.id);
      loadRecent();
    } else {
      const r = xhr.response || {};
      const d = typeof r.detail === "string" ? r.detail : r.error;
      let msg = d || "Upload failed with HTTP " + xhr.status + ".";
      if (xhr.status === 413 && !d) msg = "This file is larger than the server accepts. Try a shorter clip or ask the admin to raise OE_MAX_UPLOAD_MB.";
      backToUpload(msg);
    }
  };
  xhr.onerror = () => { state.xhr = null; backToUpload("The upload was interrupted. Check your connection and that the server is running, then try again."); };
  xhr.onabort = () => { state.xhr = null; };
  xhr.send(fd);
}

function showUploadError(msg) {
  const b = $("uploadError");
  b.textContent = msg;
  b.hidden = false;
}

function backToUpload(msg) {
  clearTimeout(state.pollTimer);
  state.pendingId = null;
  setHash(null);
  show("viewUpload");
  if (msg) showUploadError(msg);
  renderRecent();
}

function setProgress(p, stage) {
  const bar = $("progressBar");
  const pct = Math.round(Math.max(0, Math.min(1, p)) * 100);
  bar.classList.toggle("indeterminate", /^queued/i.test(stage));
  $("progressFill").style.width = pct + "%";
  bar.setAttribute("aria-valuenow", String(pct));
  $("progressStage").textContent = stage;
  $("progressPct").textContent = pct + "%";
}

// ---------- job polling ----------
async function pollJob(id) {
  clearTimeout(state.pollTimer);
  if (state.pendingId !== id) return;
  let job;
  try {
    job = await (await api("/jobs/" + id)).json();
  } catch (e) {
    if (e.status === 404) return backToUpload("That job no longer exists on the server. It may have expired.");
    $("progressNote").textContent = e.message + " Retrying.";
    state.pollTimer = setTimeout(() => pollJob(id), 3000);
    return;
  }
  if (state.pendingId !== id) return;
  $("progressTitle").textContent = job.filename || "Recording";
  if (job.status === "done") {
    state.pendingId = null;
    loadRecent();
    openResult(job);
  } else if (job.status === "error") {
    state.pendingId = null;
    loadRecent();
    showJobError(job);
  } else {
    let stage = job.status === "queued" ? "Queued" : (job.stage || "Processing");
    if (job.status === "queued" && job.queue_position > 0) stage = "Queued, " + job.queue_position + (job.queue_position === 1 ? " file" : " files") + " ahead";
    setProgress(job.progress || 0, stage);
    state.pollTimer = setTimeout(() => pollJob(id), 1000);
  }
}

function showJobError(job) {
  setHash(job.id);
  $("errorText").textContent = (job.error || "Processing stopped without a reason.") + " You can try again with a different model or file.";
  show("viewError");
}

async function openJob(id) {
  try {
    const job = await (await api("/jobs/" + id)).json();
    if (job.status === "done") return openResult(job);
    if (job.status === "error") return showJobError(job);
    stopPlayer();
    state.pendingId = id;
    setHash(id);
    $("progressTitle").textContent = job.filename || "Recording";
    setProgress(job.progress || 0, job.stage || "Queued");
    show("viewProgress");
    pollJob(id);
  } catch (e) {
    backToUpload(e.status === 404 ? "That job no longer exists on the server. It may have expired." : e.message);
  }
}

async function cancel() {
  if (state.xhr) state.xhr.abort();
  const id = state.pendingId;
  backToUpload();
  if (id) {
    try { await api("/jobs/" + id, { method: "DELETE" }); } catch { /* best effort */ }
    loadRecent();
  }
}

// ---------- result ----------
const sliders = {
  strength: { input: "sStrength", out: "vStrength", row: "rowStrength" },
  music: { input: "sMusic", out: "vMusic", row: "rowMusic" },
  background: { input: "sBackground", out: "vBackground", row: "rowBackground" },
};

function defaults(job) {
  const d = job.defaults || {};
  return { strength: d.strength ?? 0.8, music: d.music ?? 0.1, background: d.background ?? 0.1 };
}

function readLevels() {
  const out = {};
  for (const [k, s] of Object.entries(sliders)) out[k] = Number($(s.input).value) / 100;
  if (!state.job?.stems?.music) out.music = 0;
  return out;
}

function writeLevels(levels) {
  for (const [k, s] of Object.entries(sliders)) {
    const v = Math.round((levels[k] ?? 0) * 100);
    $(s.input).value = String(v);
    paintSlider(k);
  }
}

function paintSlider(k) {
  const s = sliders[k];
  const input = $(s.input);
  input.style.setProperty("--pct", input.value + "%");
  $(s.out).textContent = input.value + "%";
}

function onSlider(k) {
  paintSlider(k);
  const levels = readLevels();
  state.player?.setLevels(levels);
  if (state.player && state.player.view === "original") setView("enhanced");
  if (state.job) localStorage.setItem("oe:levels:" + state.job.id, JSON.stringify(levels));
}

async function openResult(job) {
  stopPlayer();
  state.job = job;
  setHash(job.id);
  $("resultTitle").textContent = job.filename || "Recording";
  const meta = $("resultMeta");
  meta.innerHTML = "";
  const engLabel = job.engine === "auto" ? "Automatic" : (state.engines?.enhancers || []).find((e) => e.name === job.engine)?.label || job.engine;
  const bits = [
    job.duration ? fmtTime(job.duration) : null,
    job.channels ? (job.channels === 1 ? "Mono" : "Stereo") : null,
    engLabel ? "Model: " + engLabel : null,
    job.stems?.music ? "Music separated" : null,
    job.has_video ? "Video" : null,
  ].filter(Boolean);
  for (const b of bits) meta.append(el("span", {}, b));
  const notes = $("resultNotes");
  notes.textContent = Array.isArray(job.notes) ? job.notes.join(" ") : "";
  notes.hidden = !notes.textContent;

  const hasMusic = !!job.stems?.music;
  $("rowMusic").hidden = !hasMusic;

  let levels = defaults(job);
  try { levels = { ...levels, ...JSON.parse(localStorage.getItem("oe:levels:" + job.id) || "{}") }; } catch { /* ignore */ }
  writeLevels(levels);

  const fmt = $("formatSelect");
  fmt.querySelector('option[value="mp4"]')?.remove();
  if (job.has_video) {
    fmt.prepend(el("option", { value: "mp4" }, "MP4 (video)"));
    fmt.value = "mp4";
  } else if (fmt.value === "mp4" || !fmt.value) fmt.value = "wav";
  $("exportError").hidden = true;

  setView("enhanced", true);
  $("playBtn").disabled = true;
  $("playBtn").classList.remove("playing");
  $("timeLabel").textContent = "0:00 / " + fmtTime(job.duration || 0);
  $("waveStatus").hidden = false;
  $("waveStatus").textContent = "Loading audio";
  show("viewResult");
  renderRecent();

  if (!state.wave) state.wave = new Waveform($("wave"), { onSeek: (p) => state.player && state.player.seek(p * state.player.duration) });
  state.wave.peaks = {};
  state.wave.setProgress(0);
  state.wave.draw();

  const stems = {};
  for (const n of ["original", "enhanced", "music", "background"]) if (job.stems?.[n]) stems[n] = job.stems[n];
  const mode = new URLSearchParams(location.search).get("mode") || "auto";
  const player = new MixPlayer({ stems, duration: job.duration, channels: job.channels || 2, previewGainDb: previewGain(job), mode });
  state.player = player;
  window.__oe = { player, job };
  player.setLevels(readLevels());
  player.addEventListener("time", onTime);
  player.addEventListener("state", () => {
    $("playBtn").classList.toggle("playing", player.playing);
    $("playBtn").setAttribute("aria-label", player.playing ? "Pause" : "Play");
  });
  try {
    await player.load((p) => { if (state.player === player) $("waveStatus").textContent = "Loading audio " + Math.round(p * 100) + "%"; });
  } catch (e) {
    if (state.player !== player) return;
    $("waveStatus").textContent = e.message || "Could not load audio for preview.";
    return;
  }
  if (state.player !== player) return;
  $("playBtn").disabled = false;
  $("wave").setAttribute("aria-valuemax", String(Math.round(player.duration)));
  onTime();
  $("waveStatus").textContent = "Drawing waveform";
  try {
    const n = Math.min(4000, Math.max(600, Math.round(player.duration * 20)));
    state.wave.setPeaks("enhanced", await player.peaks("enhanced", n));
    if (state.player !== player) return;
    $("waveStatus").hidden = true;
    state.wave.setPeaks("original", await player.peaks("original", n));
  } catch {
    $("waveStatus").hidden = true; // playback still works without a waveform
  }
}

// Previews of original/music/background are normally pre-scaled by the server to match the
// loudness-normalised enhanced stem (previews_matched: true). If a server says they are not,
// apply the reported gain in the browser instead.
function previewGain(job) {
  if (typeof job.preview_gain_db === "number") return job.preview_gain_db;
  if (job.previews_matched === false) return job.enhanced_gain_db || 0;
  return 0;
}

function onTime() {
  const p = state.player;
  if (!p) return;
  const t = p.currentTime, d = p.duration || 1;
  $("timeLabel").textContent = fmtTime(t) + " / " + fmtTime(p.duration);
  state.wave?.setProgress(t / d);
  const w = $("wave");
  w.setAttribute("aria-valuenow", String(Math.round(t)));
  w.setAttribute("aria-valuetext", fmtTime(t) + " of " + fmtTime(p.duration));
}

function setView(view, quiet) {
  for (const b of document.querySelectorAll(".ab button")) b.setAttribute("aria-checked", String(b.dataset.view === view));
  state.player?.setView(view);
  state.wave?.setView(view);
  if (!quiet) $("wave").setAttribute("aria-label", "Playback position, " + view);
}

function stopPlayer() {
  if (state.player) {
    state.player.destroy();
    state.player = null;
  }
  state.job = null;
}

function togglePlay() {
  const p = state.player;
  if (!p || $("playBtn").disabled) return;
  Promise.resolve(p.toggle()).catch(() => { $("waveStatus").hidden = false; $("waveStatus").textContent = "The browser blocked playback. Press play again."; });
}

async function download() {
  const job = state.job;
  if (!job) return;
  const btn = $("downloadBtn");
  const err = $("exportError");
  err.hidden = true;
  const format = $("formatSelect").value;
  const body = { ...readLevels(), format, normalize: $("normalizeChk").checked, target_lufs: -16 };
  btn.disabled = true;
  btn.textContent = "Preparing";
  $("exportHint").textContent = "Rendering at full quality. Long files take a moment.";
  try {
    const res = await api("/jobs/" + job.id + "/render", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const blob = await res.blob();
    const name = filenameFrom(res.headers.get("Content-Disposition")) ||
      (job.filename || "audio").replace(/\.[^.]+$/, "") + "-enhanced." + format;
    const url = URL.createObjectURL(blob);
    const a = el("a", { href: url, download: name });
    document.body.append(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 60000);
    $("exportHint").textContent = "Saved " + name + " (" + fmtBytes(blob.size) + ").";
  } catch (e) {
    err.textContent = "Download failed: " + e.message;
    err.hidden = false;
    $("exportHint").textContent = "Exports at the slider settings above.";
  } finally {
    btn.disabled = false;
    btn.textContent = "Download";
  }
}

function filenameFrom(cd) {
  if (!cd) return null;
  const star = /filename\*\s*=\s*(?:UTF-8|utf-8)''([^;]+)/.exec(cd);
  if (star) { try { return decodeURIComponent(star[1].trim().replace(/^"|"$/g, "")); } catch { /* fall through */ } }
  const plain = /filename\s*=\s*"?([^";]+)"?/.exec(cd);
  return plain ? plain[1].trim() : null;
}

// ---------- recent jobs ----------
let recentJobs = [];

async function loadRecent() {
  try {
    const data = await (await api("/jobs")).json();
    recentJobs = Array.isArray(data) ? data : data.jobs || [];
  } catch {
    recentJobs = [];
  }
  renderRecent();
}

function renderRecent() {
  const list = $("recentList");
  list.innerHTML = "";
  const currentId = state.job?.id || state.pendingId;
  const items = recentJobs.slice().sort((a, b) => toMs(b.created_at) - toMs(a.created_at));
  $("recent").hidden = items.length === 0;
  for (const j of items) {
    let status;
    if (j.status === "done") status = j.duration ? fmtTime(j.duration) : "Ready";
    else if (j.status === "error") status = "Failed";
    else if (j.status === "queued") status = "Waiting";
    else status = "Processing " + Math.round((j.progress || 0) * 100) + "%";
    const name = j.filename || "Recording";
    list.append(el("li", { class: "recent-item" + (j.id === currentId ? " current" : "") },
      el("button", { type: "button", class: "recent-open", onclick: () => openJob(j.id), "aria-label": "Open " + name },
        el("span", { class: "recent-name" }, name),
        el("span", { class: "recent-sub" }, fmtAgo(j.created_at))),
      el("span", { class: "recent-status", "data-s": j.status }, status),
      deleteButton(j, name)));
  }
}

function toMs(ts) {
  if (!ts) return 0;
  return typeof ts === "number" ? (ts < 1e12 ? ts * 1000 : ts) : Date.parse(ts) || 0;
}

function deleteButton(j, name) {
  const b = el("button", { type: "button", class: "icon-btn", "aria-label": "Delete " + name, title: "Delete from server" });
  b.innerHTML = '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M3 4.5h10M6.5 4.5V3h3v1.5M4.5 4.5l.6 8.5h5.8l.6-8.5" fill="none" stroke="currentColor" stroke-width="1.3" stroke-linecap="round" stroke-linejoin="round"/></svg>';
  b.addEventListener("click", async () => {
    if (!confirm("Delete \"" + name + "\" and its enhanced versions from the server? This cannot be undone.")) return;
    try {
      await api("/jobs/" + j.id, { method: "DELETE" });
    } catch (e) {
      if (e.status !== 404) { alert("Could not delete: " + e.message); return; }
    }
    if (state.job?.id === j.id || state.pendingId === j.id) { stopPlayer(); backToUpload(); }
    recentJobs = recentJobs.filter((x) => x.id !== j.id);
    renderRecent();
  });
  return b;
}

// ---------- wiring ----------
function wire() {
  const drop = $("drop");
  const input = $("fileInput");
  $("chooseBtn").addEventListener("click", () => input.click());
  input.addEventListener("change", () => { startUpload(input.files[0]); input.value = ""; });
  let depth = 0;
  window.addEventListener("dragover", (e) => e.preventDefault());
  window.addEventListener("drop", (e) => e.preventDefault());
  drop.addEventListener("dragenter", (e) => { e.preventDefault(); depth++; drop.classList.add("over"); });
  drop.addEventListener("dragleave", () => { if (--depth <= 0) { depth = 0; drop.classList.remove("over"); } });
  drop.addEventListener("drop", (e) => {
    e.preventDefault();
    depth = 0;
    drop.classList.remove("over");
    const f = e.dataTransfer?.files?.[0];
    if (f) startUpload(f);
  });
  $("engineSelect").addEventListener("change", engineHint);
  $("cancelBtn").addEventListener("click", cancel);
  $("errorRetry").addEventListener("click", () => backToUpload());
  $("newBtn").addEventListener("click", () => { stopPlayer(); backToUpload(); });
  $("playBtn").addEventListener("click", togglePlay);
  for (const b of document.querySelectorAll(".ab button")) b.addEventListener("click", () => setView(b.dataset.view));
  for (const k of Object.keys(sliders)) $(sliders[k].input).addEventListener("input", () => onSlider(k));
  $("resetBtn").addEventListener("click", () => {
    if (!state.job) return;
    writeLevels(defaults(state.job));
    localStorage.removeItem("oe:levels:" + state.job.id);
    state.player?.setLevels(readLevels());
  });
  $("downloadBtn").addEventListener("click", download);

  document.addEventListener("keydown", (e) => {
    if ($("viewResult").hidden || e.metaKey || e.ctrlKey || e.altKey) return;
    const t = e.target;
    const tag = t.tagName;
    if (tag === "SELECT" || tag === "TEXTAREA" || (tag === "INPUT" && t.type !== "range")) return;
    const k = e.key;
    if (k === " " || k === "k") {
      if (tag === "BUTTON" && k === " ") return; // a focused button (including play) handles its own click
      e.preventDefault();
      togglePlay();
    } else if (k === "a" || k === "A") setView("original");
    else if (k === "b" || k === "B") setView("enhanced");
    else if ((k === "ArrowLeft" || k === "ArrowRight") && !(tag === "INPUT")) {
      if (!state.player) return;
      e.preventDefault();
      state.player.seek(state.player.currentTime + (k === "ArrowLeft" ? -5 : 5));
    } else if ((k === "Home" || k === "End") && t.id === "wave" && state.player) {
      e.preventDefault();
      state.player.seek(k === "Home" ? 0 : state.player.duration);
    }
  });

  window.addEventListener("hashchange", route);
}

function route() {
  const m = /^#\/job\/([\w-]+)/.exec(location.hash);
  if (m && m[1] !== state.job?.id && m[1] !== state.pendingId) openJob(m[1]);
}

wire();
initRecorder({ upload: startUpload, limits: () => state.engines?.limits });
loadHealth();
loadEngines();
loadRecent();
route();
