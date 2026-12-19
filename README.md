# face-engine v3

Turns any video of one or more people (interviews, movie scenes, debates, podcasts, self-coaching pitches, UX sessions) into a structured, scientifically honest **12-domain behavioural & cinematic evidence pack** (`report.md`, `report.json`, interactive `report.html`, `frames/`, optional HUD/Shorts MP4 & Eulerian Video Magnification) with a built-in **67-indicator / 15-construct psychological interpretation layer** for humans and LLMs.

> **For AI agents & LLMs:** Read [`LLM_GUIDE.md`](LLM_GUIDE.md) first, consult the complete 67-indicator & 15-construct encyclopedia in [`docs/METRICS_AND_PSYCHOLOGY.md`](docs/METRICS_AND_PSYCHOLOGY.md), or run `fengine schema` for the live machine-readable JSON ontology.

```
video ──► extract (multi-person Re-ID up to 6 faces / 4 poses, iris, eye/skin/neck ROIs, scene & objects)
      ──► signals & facial_dynamics (extended FACS AU1–43, onset/apex/offset, hemiface bias, pupillometry, oculomics)
      ──► body, hands & kinetics (ventral fronting, posture expansion, 3-plane body torque, feet/gait, barriers, proxemics)
      ──► social (multi-person gaze network, attention center, alliance checks, laugh gaze target, interruptions, mirroring)
      ──► voice, transcript & psycholinguistics (faster-whisper EN/RU, HNR/jitter/shimmer, vocal tremor, LIWC distancing & clashes)
      ──► physiology & cinema (breathing, POS rPPG + HRV, laryngeal swallow, carotid pulse, pallor/sheen, shot scale, lighting, editing, EVM)
      ──► dual talking/listening baseline + cut-guarded events + hotspots + 4 self-checked intention predictors
      ──► executive presence (0–100) + 15-construct psychology layer ──► report.md / report.json / report.html / HUD / Shorts MP4
```

## Quick start

```bash
pip install -e .                         # or pip install -r requirements.txt
pip install -e ".[asr]"                  # optional built-in faster-whisper ASR (EN/RU)

fengine analyze clip.mp4 --out runs/clip --profile interview --auto-asr
fengine analyze scene.mp4 --out runs/scene --profile cinema --auto-asr
fengine analyze pitch.mp4 --out runs/pitch --profile coaching --auto-asr --lang ru
fengine report runs/clip/tracks.npz --out runs/clip --profile cinema
fengine lips runs/clip/tracks.npz --t0 12.0 --t1 14.5 --cand "привет как дела" --cand "пока всё хорошо"
fengine render runs/clip/tracks.npz --out runs/clip/hud.mp4 --layout 9:16 --style short
fengine evm clip.mp4 --out runs/clip/evm_pulse.mp4 --t0 2.0 --duration 6.0 --alpha 18
fengine interpret runs/clip --dry-run    # or set OPENAI_API_KEY / FENGINE_LLM_BASE_URL (Ollama/OpenRouter/OpenAI)
fengine live --out runs/live --duration 30 --profile coaching
fengine schema                           # live machine-readable JSON ontology (67 indicators, 15 constructs)
fengine benchmark                        # run 8-pillar accuracy & regression suite
```

## Profiles (`--profile`)
- `interview` *(default)*: multi-person tracking, iris gaze, body, hands, voice, physiology, presence, psychology & intent (skips heavy phone/object detector for speed).
- `coaching`: executive presence & dignified composure focus with built-in ASR + LIWC enabled.
- `cinema`: movie scenes, debates & viral videos — all 12 domains enabled (cinematography, chiaroscuro/split lighting, editing ASL/acceleration, multi-person gaze network & alliance checks, lower-body torque/feet/gait, object barriers, LIWC, laryngeal swallow & carotid pulse).
- `ux-phone`: enables phone object detector + screen optical flow + finger taps/scrolls/typing.
- `full`: all subsystems enabled across all 12 domains.

## What v3 measures (12 domains)

| Domain | Signals, Events & Constructs |
|---|---|
| **1. Face & Extended FACS (`signals.py`, `facial_dynamics.py`)** | Calibrated FACS proxies + extended AUs (**AU10/18/21 platysma/23/36 tongue-in-cheek/38 nostril flare/43**), optional `py-feat`/`libreface` hook, **onset/apex/offset timing**, `prolonged_apex_smile`, **hemiface dominance** (left vs right), emotional volatility / affective flattening, **eyebrow flash**, unilateral **contempt/smirk (AU14)**, **upper/lower mismatch**, **abrupt smile drop**, **appeasement smile** |
| **2. Gaze & Oculomics (`signals.py`, `facial_dynamics.py`)** | **Iris-fused gaze & eye contact**, **Visual Dominance Ratio (VDR)**, gaze-hold on sentence endings, **rapid eye darts**, scanpath entropy, EAR+pitch-guarded blinks, **visual blocking**, **blink suppression → post-load release burst**, **eyelid flutter**, luminance-corrected **pupil dilation**, sclera exposure, ocular wetness rise |
| **3. Upper Body & Posture (`body.py`)** | Multi-person Re-ID (up to 6 faces / 4 poses + wide-shot pose-head fallback), **ventral fronting** vs. blading, **postural expansion** vs. collapse, **micro-recoil**, receptive **head tilt**, **chin tuck/lift**, **postural freeze**, **rapid appeasement nods**, head micro-jitter, one-shoulder & full shrugs, **verbal/head mismatch**, shot-cut masking everywhere |
| **4. Hands & Gestures (`hands.py`, `kinetics.py`)** | **Steepling**, **hand clasping/wringing**, **baton accents**, **illustrator drop**, **pacifying neck/collar touch**, **palms up**, **palm down**, **finger point**, **fist clench**, **4–11 Hz hand tremor**, **hand jerk** |
| **5. Lower Body, Gait & Kinetics (`kinetics.py`)** | 3-plane **body torque** (head vs. shoulders vs. pelvis/feet), **foot pointing**, **leg crossed**, **figure-four legs**, **ankle lock**, **foot bounce** (1.5–5 Hz), gait cadence, **hesitation step**, **postural sway** |
| **6. Objects, Proxemics & Haptics (`kinetics.py`)** | **Object barriers** (cup, bag, laptop, book, phone across torso centerline), **object adaptors**, **Hall proxemic zones** (intimate/personal/social/public), **Kendon F-formations**, **interpersonal touch / haptics** |
| **7. Multi-Person Social & Group Dynamics (`social.py`, `presence.py`)** | Directed **gaze network matrix**, **attention center person**, **alliance check** (3rd-party social referencing), **laugh gaze target**, **mutual gaze share**, **blink synchrony**, **dyadic mirroring & rhythm leader**, airtime & **competitive interruptions**, **crowd coherence** |
| **8. Voice & Deep Acoustics (`voice.py`, `psycholinguistics.py`)** | Parabolic F0 pitch, **jitter, shimmer, Boersma-normalized HNR**, **vocal fry**, **downward authority endings vs. uptalk**, **power pauses** vs. hesitation pauses, turn-taking latency, **pre-speech sharp inhales**, **trailing off**, **4–11 Hz vocal tremor**, **laughter**, **throat-clear / dry-mouth clicks** |
| **9. ASR, Psycholinguistics (LIWC) & Lips (`transcript.py`, `psycholinguistics.py`, `lips.py`)** | Built-in `faster-whisper` (ffmpeg-decoded) with **audio-visual speaker attribution** (`subject`/`other`), **question detection** + `[after Q +Xs]` hotspot linking, EN/RU fillers & WPM shifts, **EN/RU LIWC** (`linguistic_distancing`, I/We/You balance, passive agency avoidance, `convincing_marker`, non-contracted denial, question echoing), **sentiment-vs-face modality clash**, **expression–word onset lag**, bilingual EN/RU 8-class viseme DTW **lip phrase check** |
| **10. Physiology & Sub-Visual Biometrics (`physiology.py`, `cinema.py`)** | Quality-gated **POS rPPG** heart-rate, trend & **HRV (RMSSD)**, CIELAB `a*` **facial flushing** & **facial pallor**, thoracic **breathing rate, deep sighs & breath-holds**, **laryngeal swallow**, **carotid pulse**, **perspiration sheen**, plus real **Eulerian Video Magnification (`fengine evm`)** |
| **11. Cinematography, Lighting & Editing (`cinema.py`)** | **Shot scale** (ECU/CU/MCU/MS/WS), **camera elevation** (high/eye/low angle), **Dutch tilt**, **dolly push-in / pull-out**, **short-siding framing**, **chiaroscuro / split lighting**, eye **catchlight**, **editing ASL (average shot length)** & cut acceleration, **soundscape drop** (audio vacuum) |
| **12. Presence, Intent & Psychology (`presence.py`, `predict.py`, `psychology.py`)** | **Executive Presence Scorecard (0–100)** + timestamped coaching tips; **Openness / Cognitive Load / Channel Congruence**; **67-indicator catalog** & **15-construct Psychological Interpretation Layer** (`psychology.py`) with minimal purpose, working hypotheses, benign alternatives & practical actions; self-documenting `active_indicator_guide` in every `report.json`; 4 self-checked predictors (`speak`, `touch`, `turn_take`, `disengage`); phone UX actions (`ux-phone`) |

## Shorts / Video-Essay Showcase Pipeline
- [`demo/render_v3_showcase.py`](demo/render_v3_showcase.py) demonstrates rendering vertical `9:16` viewer-friendly breakdown Shorts directly from `report.json` + `tracks.npz` (body-part pointer callouts, synchronized live graphs, translated subtitles, and a plain-language 3-tier scene card: *What's happening now → What the engine caught → Viewer takeaway*).

## Documentation
- [`LLM_GUIDE.md`](LLM_GUIDE.md) — Complete integration guide for AI agents & LLMs (v3 12-domain architecture, CLI, Python API, full `report.json` schema, 7-step reasoning playbook).
- [`docs/METRICS_AND_PSYCHOLOGY.md`](docs/METRICS_AND_PSYCHOLOGY.md) — Complete Russian encyclopedia of all **67 indicators** (minimal purpose, standalone vs. cluster meaning, confounders, evidence tier, coaching advice) and all **15 psychological constructs**.
- [`prompts/analyst.md`](prompts/analyst.md) — Ready-to-use system prompt for any LLM analyzing `face-engine v3` output.

## Scientific limits (stated honestly)
Nothing here detects lies or reads thoughts (Bond & DePaulo 2006). Every continuous cue is normalized against the person's own talking/listening baseline; rPPG, pupillometry, carotid pulse, swallow, and breathing automatically disable themselves when video resolution, fps, lighting, or motion cannot support them.

## Tests & Benchmarks
```bash
pytest -v tests
python -m fengine benchmark
```
