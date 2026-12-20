# Open Enhance — architecture & shared contract

Self-hostable, open-source alternative to Adobe Podcast "Enhance Speech" (v2).
Adobe v2 UI: upload audio/video -> processing -> A/B "Original / Enhanced" player and three sliders:
**Speech strength** (default 50%... we default 80%), **Music** (keep 0-100%, default 10%), **Background** (keep 0-100%, default 10%) -> Download.
We copy the *behaviour*, not the branding.

## Layout (repo root = /Volumes/AFSAL/Projects/open-enhance)
```
server/app/main.py          FastAPI app; mounts /api and serves ../web as static at /
server/app/config.py        settings from env (OE_DATA_DIR, OE_MAX_UPLOAD_MB, OE_MAX_MINUTES, OE_DEVICE, OE_DEFAULT_ENGINE, OE_WORKERS)
server/app/api.py           HTTP routes (below)
server/app/jobs.py          job store + background worker queue (in-process thread, persisted job.json per job dir)
server/app/audio_io.py      ffmpeg decode -> float32 numpy (channels, samples) @ 48 kHz; encode wav/mp3/flac/m4a; video remux
server/app/pipeline.py      orchestrates: decode -> separate -> enhance -> post-fx -> write stems
server/app/postfx.py        DSP polish: HPF, EQ, de-ess, compressor, loudness normalise (pyloudnorm), true-peak limiter
server/app/mixing.py        mix(stems, strength, music, background) + final render
server/app/engines/base.py  Enhancer / Separator interfaces (FROZEN — see below)
server/app/engines/__init__.py  registry: list_enhancers(), get_enhancer(name), get_separator()
server/app/engines/classic.py     no-ML fallback (spectral gating, noisereduce)            [backend agent]
server/app/engines/deepfilter.py  DeepFilterNet3 (48 kHz, fast, default)                [ml agent]
server/app/engines/resemble.py    Resemble Enhance (denoise + bandwidth/quality enhancer)  [ml agent]
server/app/engines/<others>.py    e.g. ClearerVoice MossFormer2_SE_48K, dereverb            [ml agent]
server/app/engines/demucs_sep.py  Demucs htdemucs music/vocal separation                   [ml agent]
web/                        static frontend (index.html, app.js, styles.css) — no build step
docs/RESEARCH.md            how Adobe Enhance works + open-source landscape            [research agent]
samples/                    generated test clips (noisy speech, speech+music, reverb)
data/                       runtime job storage (gitignored)
```
Python env: `uv` project at repo root, Python 3.11 (`.python-version`). Run: `uv run python -m server.app` or `uv run uvicorn server.app.main:app --port 8000`.

## Audio conventions
- Internal format: `np.ndarray float32`, shape **(channels, samples)**, range ~[-1, 1], sample rate **48000**.
- Engines may resample internally but MUST return audio at the sr they report back.

## Engine interface (server/app/engines/base.py)
See the file. `Enhancer.enhance(audio, sr, progress) -> (audio, sr)` returns *clean speech only*.
`Separator.separate(audio, sr, progress) -> {"vocals": arr, "music": arr}` (same length/sr as input).

## Pipeline & stems
For each job the server writes, in `data/jobs/<id>/`:
- `original.wav`   decoded input @48k (stereo kept if stereo)
- `enhanced.wav`   enhanced speech after post-fx, loudness ~ -16 LUFS
- `music.wav`      music stem (only when separation ran; else absent)
- `background.wav` residual = original - music - denoised_speech (noise/ambience)
- `gain.json`      {"enhanced_gain_db": x} the loudness gain applied to enhanced, so others can be matched
Plus browser preview versions (mono or stereo mp3/opus, e.g. `preview/<stem>.mp3`).

Mix formula (browser preview AND server render must match):
`out = strength*enhanced + (1-strength)*original_matched + music*music_stem + background*background_stem`
where original_matched/music/background are scaled by the same loudness gain as enhanced so levels line up.
Then optional final loudness normalise to target LUFS (default -16) + true-peak limit -1 dBTP.

## HTTP API (JSON unless noted)
- `GET  /api/health` -> {ok, device, version}
- `GET  /api/engines` -> {enhancers:[{name,label,description,available,reason?,default?}], separator:{name,available}}
- `POST /api/jobs` multipart: `file` (audio or video), `engine` (str, optional, "auto"), `separate_music` (bool, default true), `dereverb` (bool, default false)
   -> 201 {id}
- `GET  /api/jobs/{id}` -> {id, filename, status: "queued"|"processing"|"done"|"error", progress: 0..1, stage: str, error?: str,
   duration: seconds, sample_rate, channels, has_video: bool, engine, created_at,
   stems: {original: url, enhanced: url, music?: url, background: url}   // preview urls, present when done
   defaults: {strength: 0.8, music: 0.1, background: 0.1}}
- `GET  /api/jobs/{id}/stems/{name}` -> audio file (preview mp3 by default; `?quality=full` -> wav)
- `POST /api/jobs/{id}/render` JSON {strength, music, background, format: "wav"|"mp3"|"flac"|"m4a"|"mp4", normalize: bool, target_lufs: -16}
   -> audio/video file download (Content-Disposition with "<orig-name>-enhanced.<ext>"). mp4 only when has_video (remux original video + new audio).
- `DELETE /api/jobs/{id}`
- `GET /api/jobs` -> recent jobs list
Jobs auto-expire after OE_RETENTION_HOURS (default 72).
