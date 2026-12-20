// Live recording: mic check, record / pause / stop, review, then hand the take to the upload flow.
//
// The microphone is opened with the browser's own echo cancellation, noise suppression and
// auto gain turned off. The server does the cleanup, and those browser filters smear speech
// in ways that are hard to undo. The mic is released whenever we are not on the Record tab
// or after a take is stopped, so the browser's "in use" indicator only shows while it matters.

import { MixPlayer } from "./player.js";
import { Waveform } from "./waveform.js";

const $ = (id) => document.getElementById(id);
const MIME_CANDIDATES = [
  "audio/webm;codecs=opus",
  "audio/webm",
  "audio/mp4;codecs=mp4a.40.2",
  "audio/mp4",
  "audio/ogg;codecs=opus",
];

function fmtClock(s) {
  s = Math.max(0, Math.floor(s));
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), sec = s % 60;
  return (h ? h + ":" + String(m).padStart(2, "0") : String(m)) + ":" + String(sec).padStart(2, "0");
}

function pickMime() {
  if (!window.MediaRecorder) return null;
  for (const t of MIME_CANDIDATES) if (MediaRecorder.isTypeSupported(t)) return t;
  return "";
}

function extFor(mime) {
  if (/mp4/.test(mime)) return "m4a";
  if (/ogg/.test(mime)) return "ogg";
  return "webm";
}

function stampName(ext) {
  const d = new Date();
  const p = (n) => String(n).padStart(2, "0");
  return "recording-" + d.getFullYear() + "-" + p(d.getMonth() + 1) + "-" + p(d.getDate()) + "-" + p(d.getHours()) + p(d.getMinutes()) + "." + ext;
}

export function initRecorder({ upload, limits }) {
  const s = {
    mode: "file",
    phase: "intro", // intro | error | ready | recording | paused | review
    stream: null,
    ctx: null,
    analyser: null,
    buf: null,
    raf: 0,
    cols: [],
    recorder: null,
    chunks: [],
    mime: "",
    elapsed: 0,
    segStart: 0,
    take: null, // {blob, duration, url}
    review: null, // {player, wave}
    musicBefore: null,
    level: -90,
  };

  const tabs = { file: $("tabFile"), rec: $("tabRec") };
  const panels = { file: $("drop"), rec: $("recPanel") };

  // ---------- mode tabs ----------
  function setMode(mode, focus) {
    if (s.phase === "recording" || s.phase === "paused") return;
    s.mode = mode;
    localStorage.setItem("oe:inputMode", mode);
    for (const k of ["file", "rec"]) {
      const on = k === mode;
      tabs[k].setAttribute("aria-selected", String(on));
      tabs[k].tabIndex = on ? 0 : -1;
      panels[k].hidden = !on;
    }
    if (focus) tabs[mode].focus();
    const music = $("optMusic");
    if (mode === "rec") {
      // a voice recording rarely has music under it, so skip the separation step by default
      if (!music.disabled) { s.musicBefore = music.checked; music.checked = false; }
      if (s.phase === "ready" || s.phase === "intro") maybeAutoStart();
    } else {
      if (!music.disabled && s.musicBefore !== null) music.checked = s.musicBefore;
      s.musicBefore = null;
      if (s.phase === "ready") releaseMic(), setPhase("intro");
      stopReviewPlayback();
    }
  }

  for (const k of ["file", "rec"]) {
    tabs[k].addEventListener("click", () => setMode(k));
    tabs[k].addEventListener("keydown", (e) => {
      if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
        e.preventDefault();
        setMode(k === "file" ? "rec" : "file", true);
      }
    });
  }

  async function maybeAutoStart() {
    // if the user already granted access before, go straight to the mic check
    try {
      const p = await navigator.permissions?.query({ name: "microphone" });
      if (p && p.state === "granted" && s.mode === "rec" && s.phase === "intro") openMic();
    } catch { /* permissions API not available for microphone in this browser */ }
  }

  // ---------- phases ----------
  function setPhase(phase, info) {
    s.phase = phase;
    $("recIntro").hidden = phase !== "intro";
    $("recError").hidden = phase !== "error";
    $("recLive").hidden = !(phase === "ready" || phase === "recording" || phase === "paused");
    $("recReview").hidden = phase !== "review";
    const live = phase === "recording" || phase === "paused";
    tabs.file.disabled = live;
    $("recDevice").disabled = live;
    const big = $("recBig");
    big.classList.toggle("is-recording", live);
    big.setAttribute("aria-label", live ? "Stop recording" : "Start recording");
    $("recBigLabel").textContent = live ? "Stop" : "Record";
    $("recPause").hidden = !live;
    $("recPause").textContent = phase === "paused" ? "Resume" : "Pause";
    $("recPause").setAttribute("aria-pressed", String(phase === "paused"));
    $("recCancel").hidden = !live;
    $("scope").dataset.phase = phase;
    const label = { ready: "Mic check", recording: "Recording", paused: "Paused" }[phase] || "";
    $("recStateLabel").textContent = label;
    const announce = {
      ready: "Microphone ready. Press Record or the R key to start.",
      recording: "Recording started.",
      paused: "Recording paused.",
      review: "Recording stopped. Review your take.",
      error: info || "",
    }[phase];
    if (announce) $("recLiveRegion").textContent = announce;
    if (phase === "error") $("recErrorText").textContent = info;
    updateLimitHint();
  }

  function maxSeconds() {
    const m = limits()?.max_minutes;
    return m ? m * 60 : 0;
  }

  function updateLimitHint() {
    const max = maxSeconds();
    $("recLimit").textContent = max ? "Up to " + fmtClock(max) + " per take." : "";
  }

  // ---------- microphone ----------
  function micError(e) {
    const n = e && e.name;
    if (n === "NotAllowedError" || n === "SecurityError") {
      return "Microphone access is blocked for this site. Allow it from the site settings next to the address bar, then try again.";
    }
    if (n === "NotFoundError" || n === "OverconstrainedError") return "No microphone was found. Connect one, then try again.";
    if (n === "NotReadableError" || n === "AbortError") return "The microphone is busy or could not start. Close other apps that use it, then try again.";
    return "Could not open the microphone" + (e && e.message ? ": " + e.message : ".");
  }

  async function getStream(deviceId) {
    const audio = {
      echoCancellation: false,
      noiseSuppression: false,
      autoGainControl: false,
      channelCount: { ideal: 1 },
      sampleRate: { ideal: 48000 },
    };
    if (deviceId) audio.deviceId = { exact: deviceId };
    try {
      return await navigator.mediaDevices.getUserMedia({ audio });
    } catch (e) {
      if (deviceId && (e.name === "OverconstrainedError" || e.name === "NotFoundError")) {
        delete audio.deviceId; // remembered mic is gone, fall back to the default one
        localStorage.removeItem("oe:mic");
        return navigator.mediaDevices.getUserMedia({ audio });
      }
      throw e;
    }
  }

  async function openMic(deviceId = localStorage.getItem("oe:mic") || "") {
    if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
      return setPhase("error", "Recording needs a secure page. Open this app over https, or on localhost, to use the microphone.");
    }
    if (pickMime() === null) return setPhase("error", "This browser cannot record audio. Try a current version of Chrome, Firefox or Safari.");
    $("recOpen").disabled = true;
    $("recOpen").textContent = "Waiting for permission";
    let stream;
    try {
      stream = await getStream(deviceId);
    } catch (e) {
      $("recOpen").disabled = false;
      $("recOpen").textContent = "Turn on microphone";
      return setPhase("error", micError(e));
    }
    $("recOpen").disabled = false;
    $("recOpen").textContent = "Turn on microphone";
    if (s.mode !== "rec") { stream.getTracks().forEach((t) => t.stop()); return; }
    releaseMic();
    s.stream = stream;
    s.ctx = new AudioContext();
    if (s.ctx.state === "suspended") s.ctx.resume().catch(() => {});
    const src = s.ctx.createMediaStreamSource(stream);
    s.analyser = s.ctx.createAnalyser();
    s.analyser.fftSize = 2048;
    s.buf = new Float32Array(s.analyser.fftSize);
    src.connect(s.analyser); // not connected to the speakers: no feedback
    const track = stream.getAudioTracks()[0];
    track.addEventListener("ended", () => {
      if (s.phase === "recording" || s.phase === "paused") stopRecording();
      else if (s.phase === "ready") setPhase("error", "The microphone was disconnected. Reconnect it, then try again.");
    });
    await listDevices(track.getSettings().deviceId);
    s.cols = [];
    setPhase("ready");
    loop();
  }

  function releaseMic() {
    cancelAnimationFrame(s.raf);
    s.stream?.getTracks().forEach((t) => t.stop());
    s.stream = null;
    s.ctx?.close().catch(() => {});
    s.ctx = null;
    s.analyser = null;
    setMeter(-90);
  }

  async function listDevices(activeId) {
    const sel = $("recDevice");
    let devices = [];
    try { devices = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "audioinput"); } catch { /* ignore */ }
    sel.innerHTML = "";
    devices.forEach((d, i) => {
      const o = document.createElement("option");
      o.value = d.deviceId;
      o.textContent = d.label || "Microphone " + (i + 1);
      sel.append(o);
    });
    if (!devices.length) {
      const o = document.createElement("option");
      o.textContent = "Default microphone";
      o.value = "";
      sel.append(o);
    }
    if (activeId && devices.some((d) => d.deviceId === activeId)) sel.value = activeId;
  }

  $("recDevice").addEventListener("change", (e) => {
    localStorage.setItem("oe:mic", e.target.value);
    openMic(e.target.value);
  });
  navigator.mediaDevices?.addEventListener?.("devicechange", () => {
    if (s.stream) listDevices(s.stream.getAudioTracks()[0]?.getSettings().deviceId);
  });

  // ---------- meter + live waveform ----------
  function setMeter(db) {
    const pct = Math.max(0, Math.min(100, ((db + 60) / 60) * 100));
    const fill = $("recMeterFill");
    fill.style.width = pct + "%";
    const m = $("recMeter");
    m.dataset.zone = db >= -1 ? "clip" : db >= -6 ? "hot" : db > -50 ? "ok" : "quiet";
    m.setAttribute("aria-valuenow", String(Math.round(db)));
    $("recDb").textContent = db <= -60 ? "-inf dB" : Math.round(db) + " dB";
    const hint = { clip: "Too loud, move back a little", hot: "Good, a little hot", ok: "Good level", quiet: "Speak to test" }[m.dataset.zone];
    if ($("recMeterHint").textContent !== hint) $("recMeterHint").textContent = hint;
  }

  function loop() {
    if (!s.analyser) return;
    s.analyser.getFloatTimeDomainData(s.buf);
    let peak = 0;
    for (let i = 0; i < s.buf.length; i++) { const v = Math.abs(s.buf[i]); if (v > peak) peak = v; }
    const db = peak > 0 ? 20 * Math.log10(peak) : -90;
    // fast attack, slow release, so the meter is readable
    s.level = db > s.level ? db : s.level - 0.6;
    setMeter(s.level);
    if (s.phase !== "paused") {
      s.cols.push({ v: peak, live: s.phase === "recording" });
      if (s.cols.length > 600) s.cols.shift();
    }
    if (s.phase === "recording") {
      const t = s.elapsed + (performance.now() - s.segStart) / 1000;
      $("recTimer").textContent = fmtClock(t);
      const max = maxSeconds();
      if (max && t >= max) {
        $("recLiveRegion").textContent = "Reached the " + fmtClock(max) + " limit. Recording stopped.";
        stopRecording();
      }
    }
    drawScope();
    s.raf = requestAnimationFrame(loop);
  }

  function drawScope() {
    const c = $("scopeCanvas");
    const dpr = window.devicePixelRatio || 1;
    const w = c.clientWidth, h = c.clientHeight;
    if (!w) return;
    if (c.width !== Math.round(w * dpr)) { c.width = Math.round(w * dpr); c.height = Math.round(h * dpr); }
    const g = c.getContext("2d");
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, w, h);
    const step = 3, n = Math.floor(w / step);
    const cols = s.cols.slice(-n);
    const mid = h / 2;
    g.fillStyle = "#2a3039";
    g.fillRect(0, mid - 0.5, w, 1);
    for (let i = 0; i < cols.length; i++) {
      const x = w - (cols.length - i) * step;
      const amp = Math.min(1, Math.pow(cols[i].v, 0.6));
      const bh = Math.max(1.5, amp * (h - 10));
      g.fillStyle = cols[i].live ? "#f1f3f6" : "#4d5664";
      g.fillRect(x, mid - bh / 2, 2, bh);
    }
  }

  // ---------- recording ----------
  function startRecording() {
    if (!s.stream || s.phase !== "ready") return;
    const mime = pickMime();
    let mr;
    try {
      mr = new MediaRecorder(s.stream, mime ? { mimeType: mime, audioBitsPerSecond: 160000 } : undefined);
    } catch (e) {
      return setPhase("error", "This browser could not start recording" + (e.message ? ": " + e.message : "."));
    }
    s.mime = mr.mimeType || mime || "audio/webm";
    s.chunks = [];
    s.discard = false;
    mr.ondataavailable = (e) => { if (e.data && e.data.size) s.chunks.push(e.data); };
    mr.onstop = onStopped;
    mr.onerror = () => setPhase("error", "Recording stopped because of a browser error. Try again.");
    s.recorder = mr;
    s.elapsed = 0;
    s.segStart = performance.now();
    s.cols = s.cols.map((c) => ({ v: c.v, live: false }));
    mr.start(1000);
    $("recTimer").textContent = "0:00";
    setPhase("recording");
  }

  function togglePause() {
    const mr = s.recorder;
    if (!mr) return;
    if (s.phase === "recording") {
      mr.pause();
      s.elapsed += (performance.now() - s.segStart) / 1000;
      setPhase("paused");
    } else if (s.phase === "paused") {
      mr.resume();
      s.segStart = performance.now();
      setPhase("recording");
    }
  }

  function stopRecording() {
    const mr = s.recorder;
    if (!mr || mr.state === "inactive") return;
    if (s.phase === "recording") s.elapsed += (performance.now() - s.segStart) / 1000;
    mr.stop();
  }

  function cancelRecording() {
    s.discard = true;
    stopRecording();
  }

  async function onStopped() {
    const duration = s.elapsed;
    const blob = new Blob(s.chunks, { type: s.mime.split(";")[0] });
    s.recorder = null;
    s.chunks = [];
    releaseMic();
    if (s.discard || !blob.size) {
      s.discard = false;
      $("recLiveRegion").textContent = "Recording discarded.";
      if (s.mode === "rec") openMic();
      return;
    }
    if (duration < 0.5) {
      $("recLiveRegion").textContent = "That take was too short.";
      if (s.mode === "rec") openMic();
      return;
    }
    s.take = { blob, duration, url: URL.createObjectURL(blob), name: stampName(extFor(s.mime)) };
    setPhase("review");
    showReview();
  }

  // ---------- review ----------
  async function showReview() {
    stopReviewPlayback();
    const t = s.take;
    $("revName").textContent = t.name;
    $("revMeta").textContent = fmtClock(t.duration) + ", " + Math.max(1, Math.round(t.blob.size / 1024)) + " KB";
    $("revTime").textContent = "0:00 / " + fmtClock(t.duration);
    $("revPlay").disabled = true;
    const wave = s.review?.wave || new Waveform($("revWave"), { onSeek: (p) => s.review?.player?.seek(p * s.review.player.duration) });
    wave.peaks = {};
    wave.setProgress(0);
    const player = new MixPlayer({ stems: { original: t.url }, duration: t.duration, channels: 1 });
    player.setView("original");
    s.review = { player, wave };
    const sync = () => {
      const d = player.duration || t.duration || 1;
      wave.setProgress(player.currentTime / d);
      $("revTime").textContent = fmtClock(player.currentTime) + " / " + fmtClock(d);
    };
    player.addEventListener("time", sync);
    player.addEventListener("state", () => {
      $("revPlay").classList.toggle("playing", player.playing);
      $("revPlay").setAttribute("aria-label", player.playing ? "Pause take" : "Play take");
    });
    try {
      await player.load();
      if (s.review?.player !== player) return;
      $("revPlay").disabled = false;
      sync();
      wave.setPeaks("enhanced", await player.peaks("original", Math.min(3000, Math.max(300, Math.round(player.duration * 25)))));
    } catch {
      $("revMeta").textContent += ". Preview is not available in this browser, but the take can still be enhanced.";
    }
  }

  function stopReviewPlayback() {
    if (s.review?.player) { s.review.player.destroy(); s.review.player = null; }
  }

  function dropTake() {
    stopReviewPlayback();
    if (s.take) URL.revokeObjectURL(s.take.url);
    s.take = null;
  }

  $("revPlay").addEventListener("click", () => s.review?.player?.toggle());
  $("revRedo").addEventListener("click", () => { dropTake(); openMic(); });
  $("revDiscard").addEventListener("click", () => {
    dropTake();
    setPhase("intro");
    $("recLiveRegion").textContent = "Take discarded.";
    $("recOpen").focus();
  });
  $("revEnhance").addEventListener("click", () => {
    if (!s.take) return;
    stopReviewPlayback();
    const file = new File([s.take.blob], s.take.name, { type: s.take.blob.type || "audio/webm" });
    upload(file);
  });
  // the take is only thrown away once the server has accepted it, so a failed upload can be retried
  window.addEventListener("oe:uploaded", () => {
    if (s.phase === "review") { dropTake(); setPhase("intro"); }
  });

  // ---------- buttons + keys ----------
  $("recOpen").addEventListener("click", () => openMic());
  $("recRetry").addEventListener("click", () => openMic());
  $("recBig").addEventListener("click", () => {
    if (s.phase === "ready") startRecording();
    else if (s.phase === "recording" || s.phase === "paused") stopRecording();
  });
  $("recPause").addEventListener("click", togglePause);
  $("recCancel").addEventListener("click", cancelRecording);

  document.addEventListener("keydown", (e) => {
    if ($("viewUpload").hidden || s.mode !== "rec" || e.metaKey || e.ctrlKey || e.altKey || e.repeat) return;
    const tag = e.target.tagName;
    if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;
    if (e.key === "r" || e.key === "R") {
      if (s.phase === "ready") { e.preventDefault(); startRecording(); }
      else if (s.phase === "recording" || s.phase === "paused") { e.preventDefault(); stopRecording(); }
      else if (s.phase === "intro") { e.preventDefault(); openMic(); }
    } else if (e.key === " " && tag !== "BUTTON") {
      if (s.phase === "recording" || s.phase === "paused") { e.preventDefault(); togglePause(); }
      else if (s.phase === "review" && s.review?.player) { e.preventDefault(); s.review.player.toggle(); }
    }
  });

  window.addEventListener("beforeunload", (e) => {
    if (s.phase === "recording" || s.phase === "paused") { e.preventDefault(); e.returnValue = ""; }
  });

  // leaving the upload view (job started, result opened) releases the mic
  new MutationObserver(() => {
    if ($("viewUpload").hidden) {
      if (s.phase === "ready") { releaseMic(); setPhase("intro"); }
      stopReviewPlayback();
    } else if (s.mode === "rec" && s.phase === "intro") maybeAutoStart();
  }).observe($("viewUpload"), { attributes: true, attributeFilter: ["hidden"] });

  setPhase("intro");
  setMode(localStorage.getItem("oe:inputMode") === "rec" ? "rec" : "file");
  window.__oeRec = s;
}
