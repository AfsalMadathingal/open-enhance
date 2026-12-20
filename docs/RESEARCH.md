# Open Enhance: research notes

How Adobe Podcast "Enhance Speech" works, what open-source pieces exist, and which ones Open Enhance uses.
Last updated 2026-12-20. Every factual claim has a link next to it. Anything about Adobe's internals that Adobe has not published is marked **(speculation)**.

---

## 1. Adobe Podcast Enhance Speech

### 1.1 Product history
| When | What happened | Source |
|---|---|---|
| 2019 | "Project Awesome Audio" Sneak: one-click cleanup for Audition, by Zeyu Jin with intern Jiaqi Su | https://www.engadget.com/2019-11-05-adobe-project-awesome-audio-one-click-audio-editing.html |
| Dec 2021 | "Project Shasta" (browser-based recording and editing) in Adobe Labs | https://ai.miraheze.org/wiki/Adobe_Podcast |
| Oct 2022 to early 2023 | Shasta renamed Adobe Podcast; Enhance Speech (v1) released widely | https://research.adobe.com/news/behind-the-tech-enhance-speech-in-adobe-podcast/ |
| 20 Nov 2024 | **Enhance Speech v2**: "natural clarity", a **Strength slider "powered by our Sound Lift AI model"**, removal of noise, reverb and music, a "clarity boost" for quiet or distant voices | https://community.adobe.com/t5/adobe-podcast-discussions/enhance-speech-v2-is-here/m-p/14997753 |
| Mar 2026 | **Source separation**: a Music control slider ("adjust, rebalance, or mute background music"), independent speech, background-noise and music levels, downloadable **stems** (speech / background / music), video input (MP4, MOV) | https://podcast.adobe.com/en/guides/whats-new-in-adobe-podcast-march-2026 |
| 2025-2026 | Premiere Pro has Enhance Speech with a "Mix Amount" slider. Per Adobe, the beta version runs **locally**. Premiere 27.0 adds a cloud "Enhance Speech V2" that costs credits | https://www.redsharknews.com/using-premiere-pros-latest-ai-audio-tools , https://www.heyeddie.ai/learn/premiere-pro/26.5.2/ai-features-in-premiere-pro |

The v1 model runs on-device inside Premiere. That suggests v1 is a moderately sized discriminative or GAN model, not a large diffusion or LM system **(speculation)**.

### 1.2 Controls (what we copy)
- **Speech strength (0-100%)**: blends the enhanced voice with the original. 0% gives back the original. Users found that early v2 builds sounded the same from 1-100%, and this was fixed around Feb 2025 (community thread above). Third-party guides suggest 30-80% to avoid a robotic sound. These are not official Adobe numbers (https://audioforgepro.com/blog/adobe-podcast-enhance-vs-krisp , https://www.yaps.ai/blog/adobe-podcast-enhance-alternative).
- **Music (0-100%)** and **Background (0-100%)**: keep that much of the separated music or ambience. These arrived in Mar 2026 and are Premium-only per several reviews (https://gauravtiwari.org/adobe-podcast-review/).
- **Download**: the mix as audio, or the remuxed video. Premium also offers stems.

### 1.3 Limits and pricing (checked Dec 2026)
- Adobe's plans page lists: enhance up to **4 h/day**, files up to **1 GB**, video, bulk upload, and adjustable speech/music/ambience levels, sold with Adobe Firefly Pro (https://podcast.adobe.com/en/plans).
- Third-party reviews put the free tier at **30 min / 500 MB per file and 1 h/day**, one file at a time, with no strength slider (fixed strength). Premium is reported as 2 h / 1 GB per file and about $19.99/mo through Firefly Pro. Prices vary by source (https://diffio.ai/adobe-podcast-enhance-speech/ , https://aivario.com/tools/adobe-podcast). Treat these as approximate.

### 1.4 What is publicly known about the model
Adobe has never published an architecture for Enhance Speech v1 or v2, or for "Sound Lift". The people behind it are known: Adobe Research's "Behind the Tech" names **Jiaqi Su** and **Zeyu Jin** (https://research.adobe.com/news/behind-the-tech-enhance-speech-in-adobe-podcast/). Their published line of work is the best public evidence of the approach:

1. **HiFi-GAN** (Su, Jin, Finkelstein, Interspeech 2020): denoising and dereverberation with a WaveNet generator, trained adversarially with deep-feature losses. https://arxiv.org/abs/2006.05694
2. **"Bandwidth Extension is All You Need"** (Su, Wang, Finkelstein, Jin, ICASSP 2021): a HiFi-GAN-style 16 kHz to 48 kHz extender. The authors report it is "typically indistinguishable from real 48kHz". https://pixl.cs.princeton.edu/pubs/Su_2021_BEI/ICASSP2021_Su_Wang_BWE.pdf
3. **HiFi-GAN-2** (WASPAA 2021), titled "Studio-quality speech enhancement". It runs in three stages: (a) a recurrent net predicts the **clean MFCCs** from noisy, reverberant input; (b) a feed-forward WaveNet conditioned on those MFCCs generates **clean 16 kHz** speech, trained with multi-resolution waveform and spectrogram discriminators; (c) a pretrained **BWE network takes it to 48 kHz**. It is trained on studio speech with simulated **noise + reverb + EQ distortion**, so it also fixes tonal balance, not only noise. https://pixl.cs.princeton.edu/pubs/Su_2021_HSS/
4. **Genhancer** (Yang, Su, Kim, Jin, Interspeech 2024): generative enhancement that predicts **discrete codec tokens** (DAC) conditioned on SSL features of the noisy input. It improves quality and speaker-identity retention. https://github.com/haiciyang/Genhancer , https://www.researchgate.net/publication/383654248

**Our reading (speculation):** v1 behaves like the HiFi-GAN-2 recipe: it re-synthesises the voice instead of masking noise. That explains its strengths (removes reverb and EQ problems, outputs 48 kHz) and its failures (lisps, metallic or "robotic" timbre, invented phonemes). v2 ("Sound Lift", with "natural clarity" marketed as less robotic) is likely a newer generative model, plausibly in the Genhancer/codec-token family, plus a strength mix. The Mar 2026 sliders imply a separate **source-separation** model that yields speech, music and residual stems.

### 1.5 Typical artifacts (what users complain about)
- Robotic, alien or "not the same speaker" voices at high strength. Voice colour shifts when the background changes (v2 thread above).
- **Hallucination**: fills in mumbled syllables, turns breaths into noise, and with v1 sometimes makes up words in heavy noise. This is a known risk of generative SE: SGMSE-type models can produce "vocalizing and breathing artifacts" (https://github.com/sp-uhh/sgmse ; see also https://arxiv.org/html/2307.08029v2).
- Laughter, music and singing are removed or mangled. Adobe says singing and music are out of scope.
- A background talker can be taken for the main speaker.
- Lesson for us: always keep a **dry/wet strength mix** and keep the original phase-aligned. Prefer non-hallucinating (masking) models as the default and offer generative ones as opt-in.

### 1.6 What makes it sound "studio"
The result is a chain of fixes, which we copy explicitly:
1. **Denoise**: stationary and non-stationary noise.
2. **Dereverb**: remove room reflections. This matters as much as noise for "laptop mic" audio.
3. **Bandwidth extension**: rebuild the 8-24 kHz band (phone or Zoom audio has nothing above 4-8 kHz).
4. **Spectral/EQ correction**: match a target "broadcast voice" curve (HiFi-GAN-2 trains on EQ distortion for this).
5. **Dynamics + loudness**: compression, de-essing, loudness normalisation to about -16 LUFS (podcast norm), true-peak limit around -1 dBTP.
6. **Strength mix**, plus optional music and background beds.

---

## 2. Open-source landscape

Speed figures are reported by the authors or the community unless they say "measured". RTF = processing time / audio time (lower is faster).

### 2.1 Speech enhancement / restoration models
| Model | Repo | License (code / weights) | SR | Fixes | Speed / notes |
|---|---|---|---|---|---|
| **DeepFilterNet 1/2/3** | https://github.com/Rikorose/DeepFilterNet | MIT or Apache-2.0, **weights included** | **48 k** | Noise (not reverb) | Real-time on one CPU core (DFN2 paper: https://arxiv.org/abs/2205.05474). ~2 M params. `pip install deepfilternet`, `init_df()` / `enhance()`. **Gotcha:** 0.5.6 imports `torchaudio.backend`, which newer torchaudio removed; pin torch/torchaudio around 2.5 or shim it (https://github.com/srbmaury/FreeEdit). Prebuilt ARM wheels: `deepfilternet-rs` (https://pypi.org/project/deepfilternet-rs/). Masking-based, so it does not hallucinate. |
| **RNNoise** | https://gitlab.xiph.org/xiph/rnnoise | BSD-3 | 48 k | Noise (mild) | Tiny GRU, 10 ms frames, essentially free on CPU. Clearly worse than DFN3. Useful only as an ultra-light fallback. |
| **Facebook denoiser** (Demucs-based) | https://github.com/facebookresearch/denoiser | **CC-BY-NC 4.0**, archived Oct 2023 | 16 k | Noise | Non-commercial and 16 kHz: **not recommended**. |
| **Resemble Enhance** | https://github.com/resemble-ai/resemble-enhance | MIT (code + weights) | 44.1 k | Noise (denoiser) + distortion/**bandwidth** (CFM latent enhancer) | `pip install resemble-enhance`. Two stages: UNet denoiser, then conditional flow-matching enhancer with knobs `nfe` (steps), `solver`, `lambd` (denoise strength), `tau` (prior temperature). GPU recommended, slow on CPU. Generative stage can change timbre. Mono, ~30 s chunks with crossfade (https://comfy.icu/node/ResembleEnhance). |
| **ClearerVoice-Studio** (Alibaba Tongyi) | https://github.com/modelscope/ClearerVoice-Studio | Apache-2.0 repo. The paper lists CC BY-NC-SA, so **check per checkpoint** (https://arxiv.org/html/2506.19398v1) | 48 k / 16 k | **MossFormer2_SE_48K** (noise, full-band); MossFormerGAN_SE_16K, FRCRN_SE_16K; **MossFormer2_SR_48K** (super-resolution) | `pip install clearvoice`, `ClearVoice(task='speech_enhancement', model_names=['MossFormer2_SE_48K'])`, numpy in and out. Community ONNX: ~0.19 s per audio-second on an M3 Max CPU (https://huggingface.co/Oulasong/MossFormer2_SE_48K-ONNX). Very strong discriminative 48 k model. |
| **Inworld Voice Isolator v1** (new, Nov 2026) | https://github.com/inworld-ai/voice-isolator | **Apache-2.0 code + weights** | 48 k | Noise + background sounds; writes a **background stem** too | 64 M offline model, 58 M realtime (20 ms lookahead). `pip install inworld-voice-isolation`. Supports CUDA / **MPS (torch ≥2.6)** / CPU. 8 s chunks with 2 s overlap. Big CPU RAM use in fp32 (issue #5). No BWE yet. A strong candidate engine. |
| **VoiceFixer** | https://github.com/haoheliu/voicefixer | MIT code, **CC-BY-4.0 weights** (attribution) | 44.1 k | Noise, reverb, low-res, **clipping** (general restoration) | Analysis net + neural vocoder: re-synthesises, so it can change voice identity. 2021-era quality. |
| **MP-SENet** | https://github.com/yxlu-0102/MP-SENet | MIT | 16 k | Noise | VoiceBank PESQ ≈3.5. Inference package https://github.com/JacobLinCool/MPSENet. 16 k only, so needs BWE afterwards. |
| **SGMSE+ / StoRM** | https://github.com/sp-uhh/sgmse | MIT | 16 k; **48 k EARS-WHAM / EARS-Reverb** checkpoints | Noise; **dereverb** checkpoints | Diffusion: tens of network passes, so slow. StoRM (predictive + diffusion) cuts artifacts and steps (https://arxiv.org/abs/2212.11851). |
| **AnyEnhance** (TASLP 2025) | https://github.com/viewfinder-annn/AnyEnhance-v1 | see repo | 44.1 k | Denoise, dereverb, declip, SR, target speaker; speech + singing | Masked generative model, one model for all tasks (https://arxiv.org/abs/2501.15417). Research code. |
| **LLaSE-G1** (ACL 2025) | https://github.com/Kevin-naticl/LLaSE-G1 | Apache-2.0 weights (HF ASLP-lab/LLaSE-G1) | **16 k only** | NS, TSE, PLC, AEC, separation | WavLM to LLaMA to X-codec2. Heavy, and 16 k output (https://arxiv.org/html/2503.00493v1). |
| **GenSE** (ICLR 2025) | https://openreview.net/pdf?id=1p6xFLBU4J | anonymous repo | 16 k | Noise, reverb | Hierarchical semantic/acoustic token LM. Research-grade. |
| **FlowSE** (Interspeech 2025) | https://github.com/Honee-W/FlowSE | see repo | mel/vocoder | Noise | Flow matching, fewer steps than diffusion (https://arxiv.org/abs/2505.19476). Also FlowMSE https://github.com/seongq/flowmse. |
| **UniPASE** (TASLP 2026) | https://github.com/Xiaobin-Rong/unipase , weights https://huggingface.co/Xiaobin-Rong/unipase | see repo | up to **48 k** (PostNet) | Universal: noise, reverb, BWE, codec, etc. | DeWavLM-Omni + adapter + vocoder + PostNet. Backbone of a **1st-place (objective) URGENT 2026** entry (https://arxiv.org/abs/2604.14606). The most "Adobe-like" open model; worth an experimental engine. |
| **Sidon v0.1** (ICASSP 2026) | https://github.com/sarulab-speech/Sidon , https://huggingface.co/sarulab-speech/sidon-v0.1 | MIT (v0.1). DialogueSidon / MT-Sidon are **CC BY-NC** | out 48 k | Universal restoration (Miipher-like, multilingual) | "Up to 500× real time on a single GPU" (https://arxiv.org/abs/2509.17052). SSL-feature then vocoder, so re-synthesis and some hallucination risk. Core ML / GGUF ports exist. |
| **Miipher / Miipher-2** (Google) | paper https://arxiv.org/abs/2505.04457 | **not released** | 24 k | Universal | Unofficial: https://github.com/yukara-ikemiya/Open-Miipher-2 |
| **Genhancer** (Adobe) | https://github.com/haiciyang/Genhancer | samples/project page | DAC 44.1 k | Noise, reverb | Adobe-authored. No production weights are confirmed public. |

### 2.2 Bandwidth extension (super-resolution)
| Model | Repo | License | Notes |
|---|---|---|---|
| **AudioSR** | https://github.com/haoheliu/versatile_audio_super_resolution | MIT | Any rate to 48 k, latent diffusion, general audio (speech and music). Slow (GPU), 5-10 s windows. |
| **NU-Wave 2** | https://github.com/maum-ai/nuwave2 | see repo | Diffusion upsampler for various input rates (https://arxiv.org/abs/2206.08545). |
| **LavaSR** (Interspeech 2026) | https://github.com/ysharma3501/LavaSR | Apache-2.0 | Vocos-based, 8-48 k in, **48 k out**, ~50 MB, claims "50x realtime on CPU" (third-party RTF ≈0.13). v2 resamples to 16 k internally and **regenerates** the upper band. ONNX: https://github.com/Topping1/LavaSR-ONNX. **The best light BWE option.** |
| **ClearerVoice MossFormer2_SR_48K** | ClearerVoice-Studio | Apache-2.0* | ≥16 k effective in, 48 k out. Same package as our SE engine. |
| Resemble Enhance enhancer | above | MIT | Combined denoise and BWE to 44.1 k. |

### 2.3 Music / background separation
- **Demucs v4 (htdemucs, htdemucs_ft)**: https://github.com/adefossez/demucs (the original facebookresearch repo is archived). Code is MIT. The README says the **weights license is "not clear"** because of MusDB research-only data, so self-hosters doing commercial work should be told. Hybrid transformer, 44.1 k, vocals/drums/bass/other (we sum the non-vocal stems into "music"). Several GB of RAM for long files; we must chunk (`segment`).
- **audio-separator** (UVR models from Python): https://pypi.org/project/audio-separator/ (MIT). Loads MDX-Net ONNX (e.g. `UVR-MDX-NET-Inst_HQ_3`) and **BS-RoFormer / Mel-RoFormer** checkpoints (e.g. `model_bs_roformer_ep_317_sdr_12.9755.ckpt`). RoFormers beat htdemucs on vocal SDR. Model licenses vary because they are community-trained.
- **Inworld Voice Isolator** already outputs a voice + background split for speech-vs-everything.

### 2.4 Dereverberation
- **nara_wpe** (WPE, MIT): https://github.com/fgnt/nara_wpe. Classic linear-prediction dereverb, numpy/torch, no training. Safe (no hallucination) but only moderately strong on single-channel audio. Params: taps ~10, delay ~3, iterations ~3, in the STFT domain.
- **SGMSE+ EARS-Reverb (48 k)** and **StoRM** WSJ0-REVERB checkpoints (sp-uhh/sgmse) are strong neural dereverb, but slow.
- Generative restorers (Resemble Enhance, Sidon, UniPASE, VoiceFixer) remove reverb implicitly.
- Commercial reference: Ian Sampson's **Hush** (Mac, $49.99, closed) does noise + reverb (https://www.prosoundweb.com/ai-driven-hush-noise-reverb-removal-app-now-availble/). Open-source Mac "Hush" apps (https://github.com/erikreagan/hush GPL-3.0, https://github.com/alshell7/hush-ai Apache-2.0) wrap **DeepFilterNet3** or Apple Voice Isolation for live mics.

### 2.5 Classic DSP
- **noisereduce** (spectral gating, MIT): https://github.com/timsainb/noisereduce. Stationary and non-stationary modes, `prop_decrease` for strength. Good no-ML fallback, but leaves musical noise on babble.
- **pyloudnorm** (BS.1770 LUFS), scipy filters for HPF/EQ/de-ess, a simple compressor and a true-peak limiter (4× oversampled peak) make up the "studio polish" stage.

### 2.6 Benchmarks and challenges to track
- **URGENT 2025 (Interspeech)**: the best system was *discriminative*. Most top systems were hybrid. Some generative systems were *preferred subjectively*. Purely generative models showed **language dependency** (https://arxiv.org/abs/2505.23212). This supports our choice of a discriminative default with generative opt-in.
- **URGENT 2026 (ICASSP)**: Track 1 universal SE (now with whisper, singing, emotional and accented speech), Track 2 quality assessment. 29 valid entries. Baselines are BSRNN (discriminative) and flow matching (generative) (https://arxiv.org/abs/2601.13531 , https://urgent-challenge.github.io/urgent2026/).
- Curated list: https://github.com/wildminder/awesome-ai-voice

---

## 3. Recommendations for Open Enhance

| Use case | Pick | Why |
|---|---|---|
| **(a) Fast default** | **DeepFilterNet3** (engine "deepfilter") + postfx | Native 48 k, permissive weights, real-time on CPU, and masking-based so it **never invents words**. Weakness: it does not dereverb or extend bandwidth, so pair it with WPE (optional) and the postfx EQ. |
| **(b) Highest quality "studio"** | **Resemble Enhance** (denoise + CFM enhancer, `lambd≈0.9, tau≈0.5, nfe 32-64`) now. Evaluate **UniPASE**, **Sidon** and **ClearerVoice MossFormer2_SE_48K + MossFormer2_SR_48K** next | Resemble is the only mature MIT model that does denoise + BWE + "studio" timbre in one pass, closest to HiFi-GAN-2 behaviour. Generative, so it is opt-in and the strength mix stays important. MossFormer2_SE_48K is the best *non-generative* 48 k quality. |
| **(c) Music / background separation** | **Demucs htdemucs** (default), with `audio-separator` BS-RoFormer as an optional upgrade | Demucs installs with pip and is good enough for podcast beds. RoFormer gives cleaner vocals. Flag the weights-license caveat in the README. |
| **(d) Dereverb** | **nara_wpe** (cheap, safe, CPU) as the "dereverb" toggle. Generative engines for strong rooms | WPE adds no artifacts. Strong neural dereverb (SGMSE EARS-Reverb) is too slow for a default. |
| **(e) CPU-only self-hosting** | DeepFilterNet3 → (WPE) → postfx; skip separation or use Demucs with a small `segment`. `classic` (noisereduce) when torch is missing | DFN3 runs faster than real time on one core. Resemble, AudioSR and diffusion are impractical on CPU for long files. LavaSR (ONNX) is a good future CPU BWE add-on. |
| Watch list | Inworld Voice Isolator (Apache-2.0, 48 k, MPS, gives a background stem) | Could replace DFN3 + separation for the "background" slider once tested on 16 GB machines. |

### 3.1 How Adobe features map to our pipeline (see ARCHITECTURE.md)
| Adobe feature | Open Enhance implementation |
|---|---|
| Upload audio/video | `POST /api/jobs`. ffmpeg decodes to 48 k float32 (`audio_io.py`). Video is remuxed on render (`format=mp4`). |
| Noise / reverb / music removal | `pipeline.py`: **separate** (Demucs gives vocals + music) → **enhance** vocals (`engines/*`: DeepFilterNet3 / Resemble / ClearerVoice / classic) → optional WPE dereverb |
| "Studio" tone, clarity boost | `postfx.py`: HPF ~80 Hz, presence/air EQ, de-ess, gentle compression, loudness to -16 LUFS, -1 dBTP limiter. Generative engines add BWE. |
| Speech strength slider | `strength*enhanced + (1-strength)*original_matched` (`mixing.py`). The browser previews the same formula live with WebAudio gains, and the server renders it identically. |
| Music slider | `+ music*music_stem` (Demucs non-vocal sum) |
| Background slider | `+ background*background_stem`, where background = original - music - denoised speech |
| Stems download | `GET /api/jobs/{id}/stems/{name}?quality=full` |
| Free-tier limits | Self-hosted, so the operator sets them: `OE_MAX_UPLOAD_MB`, `OE_MAX_MINUTES`, `OE_RETENTION_HOURS` |

### 3.2 Practical engineering notes
- Process long files in 20-30 s windows with 0.5-2 s crossfade overlap-add. Load **one model at a time** on 16 GB machines and free it (`del model; torch.mps.empty_cache()`).
- Resample at engine boundaries (soxr/torchaudio). Return to 48 k before mixing so stems stay sample-aligned (needed for the dry/wet mix not to comb-filter). Check for engines that add latency (compensate DFN's lookahead if it is non-zero).
- Stereo: enhance mid (mono) speech and keep the original stereo only for the dry and background paths.
- Generative engines change phase and timbre. The strength mix against the original can then sound phasey at mid values. Mitigate by time-aligning (cross-correlation) and, if needed, mixing the original only below ~40% strength.

---

## 4. Evaluation plan

### 4.1 Metrics
| Metric | Needs clean reference? | What it tells | Tooling |
|---|---|---|---|
| **DNSMOS P.835** (SIG / BAK / OVRL) | No | Predicted MOS for speech distortion, background intrusiveness, overall. 16 k input. **Loudness-sensitive**, so normalise first | ONNX models in https://github.com/microsoft/DNS-Challenge/tree/master/DNSMOS (CC BY 4.0). Also in TorchMetrics (https://lightning.ai/docs/torchmetrics/stable/all-metrics.html) |
| **UTMOS / UTMOSv2** | No | Naturalness MOS (good at catching robotic or vocoder artifacts) | https://github.com/sarulab-speech/UTMOS22 , https://huggingface.co/sarulab-speech/UTMOSv2 (MIT) |
| **NISQA v2**, **TorchAudio-SQUIM** | No | Alternative MOS, and reference-free PESQ/STOI/SI-SDR estimates | TorchMetrics / `torchaudio.pipelines.SQUIM_*` |
| **PESQ** (wb, 16 k) | Yes | Perceptual quality vs reference. Penalises generative re-synthesis even when it sounds good | `pesq` pip package |
| **STOI / ESTOI** | Yes | Intelligibility | `pystoi` |
| **SI-SDR** | Yes | Waveform fidelity. Low for generative models by design | numpy / TorchMetrics |
| **WER** (Whisper) | Transcript | Catches **hallucinated or dropped words**, the most important safety check for generative modes | faster-whisper / openai-whisper |
| **Speaker similarity** | Original | Did the voice stay the same speaker? (cosine of ECAPA/WavLM-SV embeddings) | speechbrain ECAPA |

All of the above (UTMOS, DNSMOS, NISQA, SIGMOS, STOI, SI-SDR, WER) are bundled on numpy + onnxruntime in https://github.com/TigreGotico/speechonnxmetrics (MIT, install from git). That avoids heavy deps for a CI eval script.

### 4.2 Practical plan
1. **Test set (synthetic, with reference)**: about 20 clean 48 k utterances (macOS `say`, or EARS/VCTK clips if their licenses allow) × degradations: white/pink/babble noise at 0, 5 and 10 dB SNR; reverb (synthetic RIR, RT60 0.3-0.8 s); 8 k and 16 k band-limit; music bed at -10 dB; clipping. Generated by `scripts/make_samples.py`.
2. **Real set (no reference)**: 10-20 real laptop/phone/Zoom recordings. Use non-intrusive metrics plus listening only.
3. For every engine × setting (strength 0.5/0.8/1.0, dereverb on/off), report DNSMOS OVRL/SIG/BAK, UTMOS, PESQ, ESTOI, SI-SDR, WER delta vs clean, speaker similarity, and **RTF + peak RAM** on the M4 / CPU.
4. Normalise every output to -23 LUFS before scoring (DNSMOS is loudness-sensitive). Resample to 16 k for DNSMOS/PESQ/STOI.
5. Accept a new default only if it improves DNSMOS OVRL and UTMOS **and** does not raise WER by more than about 1 pt absolute **and** speaker similarity stays above about 0.85. Generative engines that fail the WER/similarity gate stay "experimental".
6. Run a blind A/B MUSHRA-style listening check (5-10 listeners, a hidden reference + anchor) for any major default change. Objective MOS predictors are imperfect for generative SE (URGENT 2025 found subjective and objective rankings diverge).
