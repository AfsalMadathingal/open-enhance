// Canvas waveform with seek. Draws the peaks of the selected view (original or enhanced),
// so switching A/B also shows how much of the noise floor went away.

export class Waveform {
  constructor(canvas, { onSeek }) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.onSeek = onSeek;
    this.peaks = {};
    this.view = "enhanced";
    this.progress = 0; // 0..1
    this.hover = -1;
    this.bar = 2;
    this.gap = 1;
    new ResizeObserver(() => this._resize()).observe(canvas);
    const pos = (e) => {
      const r = canvas.getBoundingClientRect();
      return Math.max(0, Math.min(1, (e.clientX - r.left) / r.width));
    };
    canvas.addEventListener("pointerdown", (e) => {
      canvas.setPointerCapture(e.pointerId);
      this.dragging = true;
      this.onSeek(pos(e));
    });
    canvas.addEventListener("pointermove", (e) => {
      this.hover = pos(e);
      if (this.dragging) this.onSeek(this.hover);
      this.draw();
    });
    const up = () => { this.dragging = false; };
    canvas.addEventListener("pointerup", up);
    canvas.addEventListener("pointercancel", up);
    canvas.addEventListener("pointerleave", () => { this.hover = -1; this.draw(); });
    this._resize();
  }

  get buckets() {
    return Math.max(50, Math.floor(this.canvas.clientWidth / (this.bar + this.gap)));
  }

  setPeaks(view, data) {
    // normalise each view to its own loudest point so both fill the height
    let m = 0;
    for (const v of data) if (v > m) m = v;
    const k = m > 0 ? 1 / m : 1;
    this.peaks[view] = Float32Array.from(data, (v) => Math.pow(v * k, 0.8));
    this.draw();
  }

  setView(view) { this.view = view; this.draw(); }

  setProgress(p) {
    if (Math.abs(p - this.progress) < 1e-4) return;
    this.progress = p;
    this.draw();
  }

  _resize() {
    const dpr = window.devicePixelRatio || 1;
    const w = this.canvas.clientWidth, h = this.canvas.clientHeight;
    if (!w || !h) return;
    this.canvas.width = Math.round(w * dpr);
    this.canvas.height = Math.round(h * dpr);
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    this.draw();
  }

  draw() {
    const { ctx } = this;
    const w = this.canvas.clientWidth, h = this.canvas.clientHeight;
    ctx.clearRect(0, 0, w, h);
    const data = this.peaks[this.view];
    const mid = h / 2;
    const n = this.buckets;
    const step = w / n;
    const playX = this.progress * w;
    const played = this.view === "enhanced" ? "#f1f3f6" : "#c9ced6";
    const rest = this.view === "enhanced" ? "#4d5664" : "#424a55";
    if (!data) {
      ctx.fillStyle = "#2a3039";
      ctx.fillRect(0, mid - 0.5, w, 1);
      return;
    }
    for (let i = 0; i < n; i++) {
      const a = Math.floor((i / n) * data.length), b = Math.max(a + 1, Math.floor(((i + 1) / n) * data.length));
      let m = 0;
      for (let j = a; j < b; j++) if (data[j] > m) m = data[j];
      const bh = Math.max(1.5, m * (h - 8));
      const x = i * step;
      ctx.fillStyle = x + this.bar <= playX ? played : rest;
      ctx.fillRect(x, mid - bh / 2, this.bar, bh);
    }
    // playhead
    ctx.fillStyle = "#8fb0ff";
    ctx.fillRect(Math.min(w - 2, playX), 0, 2, h);
    if (this.hover >= 0 && !this.dragging) {
      ctx.fillStyle = "rgba(241,243,246,.35)";
      ctx.fillRect(this.hover * w, 0, 1, h);
    }
  }
}
