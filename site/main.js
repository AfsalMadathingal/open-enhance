// Open Enhance site: A/B player, copy buttons, graceful media fallbacks.
(() => {
  'use strict';

  // Header border once scrolled
  const top = document.querySelector('.top');
  const onScroll = () => top && top.classList.toggle('scrolled', window.scrollY > 8);
  window.addEventListener('scroll', onScroll, { passive: true });
  onScroll();

  // Images: try fallbacks, then hide the whole figure if nothing loads
  document.querySelectorAll('main img').forEach((img) => {
    const fail = () => {
      const queue = (img.dataset.fallback || '').split(/\s+/).filter(Boolean);
      if (queue.length) {
        img.dataset.fallback = queue.slice(1).join(' ');
        img.src = queue[0];
        return;
      }
      const fig = img.closest('figure');
      (fig || img).classList.add('missing');
    };
    img.addEventListener('error', fail);
    if (img.complete && img.naturalWidth === 0 && img.currentSrc) fail();
  });

  // Copy buttons
  document.querySelectorAll('[data-copy]').forEach((btn) => {
    btn.addEventListener('click', async () => {
      const el = document.getElementById(btn.dataset.copy);
      const text = el ? el.innerText.trim() : '';
      const label = btn.querySelector('span');
      try {
        await navigator.clipboard.writeText(text);
        label.textContent = 'Copied';
        btn.classList.add('done');
      } catch {
        const r = document.createRange(); r.selectNodeContents(el);
        const s = getSelection(); s.removeAllRanges(); s.addRange(r);
        label.textContent = 'Press Cmd+C';
      }
      setTimeout(() => { label.textContent = 'Copy'; btn.classList.remove('done'); }, 1600);
    });
  });

  // A/B player
  const root = document.getElementById('abPlayer');
  if (!root) return;
  const aud = { A: document.getElementById('audA'), B: document.getElementById('audB') };
  const playBtn = document.getElementById('abPlay');
  const timeEl = document.getElementById('abTime');
  const canvas = document.getElementById('abWave');
  const status = document.getElementById('abStatus');
  const radios = [...root.querySelectorAll('.ab button')];
  let cur = 'A';
  let peaks = { A: null, B: null };
  let failed = 0;
  let raf = 0;

  const fmt = (t) => { t = Math.max(0, t || 0); const m = Math.floor(t / 60); const s = Math.floor(t % 60); return m + ':' + String(s).padStart(2, '0'); };
  const dur = () => aud.A.duration || aud.B.duration || 0;
  const active = () => aud[cur];

  function setStatus(msg) { status.textContent = msg || ''; status.hidden = !msg; }

  function markUnavailable(which) {
    failed++;
    if (failed >= 2 || which === cur) {
      if (failed >= 2) {
        root.classList.add('unavailable');
        playBtn.disabled = true;
        setStatus('Audio sample not available yet. See the spectrogram below.');
      }
    }
  }
  aud.A.addEventListener('error', () => markUnavailable('A'));
  aud.B.addEventListener('error', () => markUnavailable('B'));
  [aud.A, aud.B].forEach((a) => a.addEventListener('loadedmetadata', () => { update(); draw(); }));

  // Decode for waveform bars
  async function loadPeaks(key) {
    try {
      const res = await fetch(aud[key].getAttribute('src'));
      if (!res.ok) throw new Error(res.status);
      const buf = await res.arrayBuffer();
      const Ctx = window.AudioContext || window.webkitAudioContext;
      const ctx = new Ctx();
      const audio = await new Promise((ok, no) => ctx.decodeAudioData(buf, ok, no));
      ctx.close && ctx.close();
      const ch = audio.getChannelData(0);
      const N = 600; const step = Math.floor(ch.length / N) || 1; const out = new Float32Array(N);
      for (let i = 0; i < N; i++) {
        let sum = 0; const s = i * step;
        for (let j = 0; j < step; j++) { const v = ch[s + j] || 0; sum += v * v; }
        out[i] = Math.sqrt(sum / step);
      }
      peaks[key] = out;
    } catch { peaks[key] = null; }
  }
  Promise.all([loadPeaks('A'), loadPeaks('B')]).then(() => {
    // Shared scale so the noise floor difference is visible
    const max = Math.max(...['A', 'B'].map((k) => peaks[k] ? Math.max(...peaks[k]) : 0)) || 1;
    ['A', 'B'].forEach((k) => { if (peaks[k]) peaks[k] = peaks[k].map((v) => Math.min(1, Math.pow(v / max, 0.7))); });
    if (peaks.A || peaks.B) setStatus(''); else if (!root.classList.contains('unavailable')) setStatus('');
    draw();
  });

  function draw() {
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth; const h = canvas.clientHeight;
    if (!w) return;
    if (canvas.width !== Math.round(w * dpr)) { canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr); }
    const g = canvas.getContext('2d');
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, w, h);
    const p = peaks[cur] || peaks[cur === 'A' ? 'B' : 'A'];
    const d = dur(); const t = active().currentTime || 0; const frac = d ? t / d : 0;
    const bar = w < 500 ? 2 : 3; const gap = 2; const n = Math.floor((w + gap) / (bar + gap));
    const mid = h / 2;
    for (let i = 0; i < n; i++) {
      const x = i * (bar + gap);
      let v = 0.04;
      if (p) { const a = Math.floor(i / n * p.length); const b = Math.max(a + 1, Math.floor((i + 1) / n * p.length)); for (let k = a; k < b; k++) v = Math.max(v, p[k]); }
      const bh = Math.max(2, v * (h - 8));
      const played = x / w < frac;
      if (cur === 'B') g.fillStyle = played ? '#ffffff' : '#7d8794';
      else g.fillStyle = played ? '#b7bfc9' : '#4d5664';
      g.fillRect(x, mid - bh / 2, bar, bh);
    }
    if (d) {
      const px = Math.round(frac * w);
      g.fillStyle = '#6f95ff';
      g.fillRect(px - 1, 0, 2, h);
    }
  }

  function update() {
    const d = dur(); const t = active().currentTime || 0;
    timeEl.textContent = fmt(t) + ' / ' + fmt(d);
    canvas.setAttribute('aria-valuemax', String(Math.round(d)));
    canvas.setAttribute('aria-valuenow', String(Math.round(t)));
    canvas.setAttribute('aria-valuetext', fmt(t));
  }
  function loop() { update(); draw(); if (!active().paused) raf = requestAnimationFrame(loop); }

  function setPlaying(on) { playBtn.classList.toggle('playing', on); playBtn.setAttribute('aria-label', on ? 'Pause' : 'Play'); }

  async function play() {
    try { await active().play(); setPlaying(true); cancelAnimationFrame(raf); loop(); } catch { setPlaying(false); }
  }
  function pause() { active().pause(); setPlaying(false); update(); draw(); }

  playBtn.addEventListener('click', () => (active().paused ? play() : pause()));
  [aud.A, aud.B].forEach((a) => a.addEventListener('ended', () => { if (a === active()) { setPlaying(false); a.currentTime = 0; update(); draw(); } }));

  function select(v) {
    if (v === cur) return;
    const from = active(); const wasPlaying = !from.paused; const t = from.currentTime;
    from.pause();
    cur = v;
    radios.forEach((r) => { const on = r.dataset.v === v; r.setAttribute('aria-checked', String(on)); r.tabIndex = on ? 0 : -1; });
    try { active().currentTime = t; } catch {}
    if (wasPlaying) play(); else { update(); draw(); }
  }
  radios.forEach((r) => {
    r.tabIndex = r.getAttribute('aria-checked') === 'true' ? 0 : -1;
    r.addEventListener('click', () => select(r.dataset.v));
    r.addEventListener('keydown', (e) => {
      if (['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown'].includes(e.key)) {
        e.preventDefault(); const next = cur === 'A' ? 'B' : 'A'; select(next);
        radios.find((x) => x.dataset.v === next).focus();
      }
    });
  });

  // Keyboard shortcuts while the player has focus
  root.addEventListener('keydown', (e) => {
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    const k = e.key.toLowerCase();
    if (k === 'a' || k === 'b') { e.preventDefault(); select(k.toUpperCase()); }
  });

  function seekTo(frac) {
    const d = dur(); if (!d) return;
    active().currentTime = Math.min(d - 0.01, Math.max(0, frac * d));
    update(); draw();
  }
  let dragging = false;
  const fracAt = (e) => { const r = canvas.getBoundingClientRect(); return (e.clientX - r.left) / r.width; };
  canvas.addEventListener('pointerdown', (e) => { if (root.classList.contains('unavailable')) return; dragging = true; canvas.setPointerCapture(e.pointerId); seekTo(fracAt(e)); });
  canvas.addEventListener('pointermove', (e) => { if (dragging) seekTo(fracAt(e)); });
  canvas.addEventListener('pointerup', () => { dragging = false; });
  canvas.addEventListener('keydown', (e) => {
    const d = dur(); if (!d) return;
    const t = active().currentTime;
    if (e.key === 'ArrowRight') { e.preventDefault(); seekTo((t + 2) / d); }
    else if (e.key === 'ArrowLeft') { e.preventDefault(); seekTo((t - 2) / d); }
    else if (e.key === 'Home') { e.preventDefault(); seekTo(0); }
    else if (e.key === ' ' || e.key === 'Enter') { e.preventDefault(); active().paused ? play() : pause(); }
  });

  window.addEventListener('resize', draw);
  update(); draw();
})();
