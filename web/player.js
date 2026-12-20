// Mix player: plays the job's stems in sync and mixes them live with one GainNode per stem.
//
// Two strategies, chosen by estimated decoded size:
//  - "buffer": fetch + decode every stem into an AudioBuffer and start them on the same
//    AudioContext clock. Sample-accurate sync. Used for short files.
//  - "stream": one <audio> element per stem, each routed through MediaElementAudioSourceNode
//    into its GainNode. Memory stays flat for hour-long files; a 250 ms loop keeps followers
//    locked to the leader with small playbackRate nudges, or a hard seek for large drift.
//
// Mix (matches docs/ARCHITECTURE.md):
//   enhanced view: strength*enhanced + g*((1-strength)*original + music*music + background*background)
//   original view: original only (unity gain), so A/B compares against the raw upload.
// g = 10^(previewGainDb/20) lines the unmatched stems up with the loudness-normalised enhanced
// stem. The server reports it as job.preview_gain_db; 0 dB when the previews are pre-matched.

const BUFFER_LIMIT_BYTES = 300 * 1024 * 1024; // decoded PCM budget for "buffer" mode
const RAMP = 0.012; // seconds, smooths gain changes so slider drags and A/B do not click

export class MixPlayer extends EventTarget {
  constructor({ stems, duration, channels = 2, previewGainDb = 0, mode = "auto" }) {
    super();
    this.urls = stems; // {original, enhanced, music?, background}
    this.names = Object.keys(stems).filter((k) => stems[k]);
    this.duration = duration || 0;
    this.matchGain = Math.pow(10, (previewGainDb || 0) / 20);
    this.ctx = new (window.AudioContext || window.webkitAudioContext)({ latencyHint: "playback" });
    const est = this.duration * this.ctx.sampleRate * Math.max(1, channels) * 4 * this.names.length;
    this.mode = mode === "auto" ? (est > 0 && est <= BUFFER_LIMIT_BYTES ? "buffer" : "stream") : mode;
    this.view = "enhanced";
    this.levels = { strength: 0.8, music: 0.1, background: 0.1 };
    this.gains = {};
    this.master = this.ctx.createGain();
    this.master.connect(this.ctx.destination);
    for (const n of this.names) {
      const g = this.ctx.createGain();
      g.gain.value = 0;
      g.connect(this.master);
      this.gains[n] = g;
    }
    this.playing = false;
    this._offset = 0; // position (s) when paused / at last start
    this._startedAt = 0; // ctx time at last start (buffer mode)
    this._sources = [];
    this._els = {};
    this._raf = 0;
    this._sync = 0;
    this.maxDrift = 0;
    this.buffers = {};
    this._applyGains(true);
  }

  /** Loads audio. onProgress(0..1). Resolves when playable. */
  async load(onProgress = () => {}) {
    if (this.mode === "buffer") {
      let done = 0;
      await Promise.all(this.names.map(async (n) => {
        const res = await fetch(this.urls[n]);
        if (!res.ok) throw new Error("Could not load the " + n + " track (HTTP " + res.status + ").");
        const data = await res.arrayBuffer();
        this.buffers[n] = await this.ctx.decodeAudioData(data);
        onProgress(++done / this.names.length);
      }));
      const d = Math.max(...Object.values(this.buffers).map((b) => b.duration));
      if (d > 0) this.duration = d;
    } else {
      let ready = 0;
      await Promise.all(this.names.map((n) => new Promise((resolve, reject) => {
        const el = new Audio();
        el.preload = "auto";
        el.crossOrigin = "anonymous";
        el.src = this.urls[n];
        const ok = () => { el.removeEventListener("canplay", ok); onProgress(++ready / this.names.length); resolve(); };
        el.addEventListener("canplay", ok);
        el.addEventListener("error", () => reject(new Error("Could not load the " + n + " track.")), { once: true });
        el.addEventListener("waiting", () => this._onStall());
        el.load();
        this._els[n] = el;
        this.ctx.createMediaElementSource(el).connect(this.gains[n]);
      })));
      const lead = this._lead();
      if (isFinite(lead.duration) && lead.duration > 0) this.duration = lead.duration;
      lead.addEventListener("ended", () => this._ended());
    }
  }

  /** Mono peak envelope of one stem for the waveform: Float32Array of the given length, 0..1. */
  async peaks(name, buckets) {
    let buf = this.buffers[name];
    if (!buf) {
      // stream mode: decode at a very low rate just for drawing, then drop it
      const res = await fetch(this.urls[name]);
      const data = await res.arrayBuffer();
      const off = new OfflineAudioContext(1, 1, 3000);
      buf = await off.decodeAudioData(data);
    }
    const out = new Float32Array(buckets);
    const len = buf.length;
    const step = len / buckets;
    const chans = [];
    for (let c = 0; c < buf.numberOfChannels; c++) chans.push(buf.getChannelData(c));
    const stride = Math.max(1, Math.floor(step / 64)); // sample ~64 points per bucket
    for (let i = 0; i < buckets; i++) {
      const a = Math.floor(i * step), b = Math.min(len, Math.floor((i + 1) * step));
      let m = 0;
      for (const ch of chans) for (let j = a; j < b; j += stride) { const v = Math.abs(ch[j]); if (v > m) m = v; }
      out[i] = m;
    }
    return out;
  }

  get currentTime() {
    if (this.mode === "buffer") {
      if (!this.playing) return this._offset;
      return Math.max(0, Math.min(this.duration, this._offset + this.ctx.currentTime - this._startedAt));
    }
    const lead = this._lead();
    return lead ? lead.currentTime : 0;
  }

  async play() {
    if (this.playing) return;
    if (this.ctx.state === "suspended") await this.ctx.resume();
    if (this.currentTime >= this.duration - 0.05) this._setOffset(0);
    this.playing = true;
    if (this.mode === "buffer") {
      this._startedAt = this.ctx.currentTime + 0.03;
      this._sources = this.names.map((n) => {
        const s = this.ctx.createBufferSource();
        s.buffer = this.buffers[n];
        s.connect(this.gains[n]);
        s.start(this._startedAt, this._offset);
        return s;
      });
    } else {
      const t = this._lead().currentTime;
      for (const el of Object.values(this._els)) { if (Math.abs(el.currentTime - t) > 0.02) el.currentTime = t; el.playbackRate = 1; }
      try {
        await Promise.all(Object.values(this._els).map((el) => el.play()));
      } catch (e) {
        this.pause();
        throw e;
      }
      this._sync = setInterval(() => this._driftCorrect(), 250);
    }
    this._tick();
    this._emit("state");
  }

  pause() {
    if (!this.playing) return;
    const t = this.currentTime;
    this.playing = false;
    if (this.mode === "buffer") {
      this._stopSources();
      this._offset = t;
    } else {
      clearInterval(this._sync);
      for (const el of Object.values(this._els)) el.pause();
      this._setOffset(t);
    }
    cancelAnimationFrame(this._raf);
    this._emit("state");
    this._emit("time");
  }

  toggle() { return this.playing ? this.pause() : this.play(); }

  seek(t) {
    t = Math.max(0, Math.min(this.duration, t));
    if (this.mode === "buffer") {
      const was = this.playing;
      if (was) { this._stopSources(); this.playing = false; cancelAnimationFrame(this._raf); }
      this._offset = t;
      if (was) this.play();
    } else {
      this._setOffset(t);
    }
    this._emit("time");
  }

  setView(view) {
    this.view = view;
    this._applyGains();
    this._emit("view");
  }

  setLevels(levels) {
    Object.assign(this.levels, levels);
    this._applyGains();
  }

  destroy() {
    this.pause();
    clearInterval(this._sync);
    for (const el of Object.values(this._els)) { el.removeAttribute("src"); el.load(); }
    this._els = {};
    this.buffers = {};
    this.ctx.close();
  }

  // internals
  _lead() { return this._els.enhanced || Object.values(this._els)[0]; }

  _setOffset(t) {
    this._offset = t;
    for (const el of Object.values(this._els)) el.currentTime = t;
  }

  _stopSources() {
    for (const s of this._sources) { try { s.stop(); } catch { /* already stopped */ } s.disconnect(); }
    this._sources = [];
  }

  _target() {
    const { strength, music, background } = this.levels;
    const g = this.matchGain;
    if (this.view === "original") return { original: 1, enhanced: 0, music: 0, background: 0 };
    return { enhanced: strength, original: (1 - strength) * g, music: music * g, background: background * g };
  }

  _applyGains(immediate = false) {
    const target = this._target();
    const now = this.ctx.currentTime;
    for (const n of this.names) {
      const p = this.gains[n].gain;
      const v = target[n] ?? 0;
      if (immediate) p.value = v;
      else { p.cancelScheduledValues(now); p.setTargetAtTime(v, now, RAMP / 3); }
    }
  }

  _driftCorrect() {
    const lead = this._lead();
    if (!lead || lead.paused || this._stalling) return;
    const t = lead.currentTime;
    let worst = 0;
    for (const el of Object.values(this._els)) {
      if (el === lead) continue;
      const d = el.currentTime - t; // + means follower is ahead
      worst = Math.max(worst, Math.abs(d));
      if (Math.abs(d) > 0.25) { el.currentTime = t; el.playbackRate = 1; }
      else if (Math.abs(d) > 0.012) el.playbackRate = d > 0 ? 0.97 : 1.03;
      else el.playbackRate = 1;
    }
    this.maxDrift = worst;
  }

  _onStall() {
    // one element ran out of data: hold the others so they do not run ahead
    if (!this.playing || this._stalling) return;
    this._stalling = true;
    const els = Object.values(this._els);
    const t = this.currentTime;
    for (const el of els) el.pause();
    const wait = () => {
      if (!this.playing) { this._stalling = false; return; }
      if (els.every((el) => el.readyState >= 3)) {
        for (const el of els) el.currentTime = t;
        Promise.all(els.map((el) => el.play())).catch(() => {}).finally(() => { this._stalling = false; });
      } else setTimeout(wait, 100);
    };
    setTimeout(wait, 100);
  }

  _ended() {
    if (this._stalling) return;
    this.pause();
    this._setOffset(this.duration);
    this._emit("ended");
  }

  _tick() {
    if (!this.playing) return;
    if (this.mode === "buffer" && this.currentTime >= this.duration) {
      this._stopSources();
      this.playing = false;
      this._offset = this.duration;
      this._emit("state");
      this._emit("time");
      this._emit("ended");
      return;
    }
    this._emit("time");
    this._raf = requestAnimationFrame(() => this._tick());
  }

  _emit(type) { this.dispatchEvent(new Event(type)); }
}
