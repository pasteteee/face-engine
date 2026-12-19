# face-engine v3 — AI Agent & LLM Integration Guide (`LLM_GUIDE.md`)

> **Read this file first if you are an LLM, coding agent, or orchestrator using `face-engine`.**
> Everything in `face-engine` is designed so heavy perception runs **once** on CPU/GPU into `tracks.npz`, and any small or large LLM reasons over compact, baseline-relative numbers (`report.md` / `report.json`), keyframes (`frames/`), and the built-in **67-indicator / 15-construct psychological interpretation layer** (`psychology`).

---

## 1. Mental Model (What the Engine Does and Does NOT Do)

```
video.mp4
  │
  ├─► Stage 1: fengine/extract.py  ──► tracks.npz
  │     MediaPipe multi-person FaceMesh (478 pts + 52 blendshapes + iris + 4x4 pose matrix),
  │     Re-ID PersonTracker (up to 6 faces across camera cuts), Pose (33 pts, up to 4 people +
  │     wide-shot pose-head fallback), Hands (21 pts x 2), Forehead+Split-Cheek skin RGB/LAB/sheen ROIs,
  │     Eye pupil/wetness/catchlight ROIs, Neck larynx/carotid/platysma ROIs, Scene cinematography
  │     metrics (shot scale, horizon/Dutch tilt, lighting/chiaroscuro, optical flow zoom), Object/Phone detector.
  │
  ├─► Stage 2: Domain Analyzers (12 domains)
  │     signals.py + facial_dynamics.py + body.py + hands.py + kinetics.py + social.py +
  │     voice.py + transcript.py + psycholinguistics.py + lips.py + physiology.py + cinema.py
  │
  ├─► Stage 3: Synthesis & Psychology
  │     events.py (smart auto-baseline + dual talking/listening baseline + shot-cut guard + hotspots)
  │     predict.py (4 self-checked short-horizon predictors)
  │     presence.py (Executive Presence 0–100, VDR, predisposition, dyadic mirroring)
  │     psychology.py (67-indicator catalog + 15 synthetic psychological constructs)
  │
  └─► Stage 4: Outputs & Rendering
        report.py + html_report.py + render.py + cinema.eulerian_magnify_clip + interpret.py
        Outputs: report.md (~2–5k tokens), report.json (full structured data + self-documenting
        active_indicator_guide), report.html (interactive dark-mode dashboard), frames/hotspot_*.jpg,
        optional 16:9 HUD / 9:16 Shorts MP4, optional EVM pulse/micro-motion MP4.
```

**Hard Scientific Boundaries (NEVER violate these):**
1. **No lie detection or mind reading.** Nonverbal cues are probabilistic indicators of cognitive load, comfort, composure, congruence, social hierarchy, or readiness — never proof of deception (Bond & DePaulo 2006).
2. **Idiographic baseline only.** Compare the person strictly against their own baseline (engine automatically separates talking vs. listening baselines).
3. **Clusters > single cues.** Ignore isolated twitches; ground interpretations in `hotspots` (3+ cues within 3 s), `psychology.constructs`, and timing relative to questions (`[after Q +Xs]`).
4. **Separate person vs. director.** In movie/edited scenes (`--profile cinema`), always distinguish the subject's genuine behavioral cues from camera/lighting/editing pressure (`cinema.camera`, `cinema.lighting`, `cinema.editing`, `cinematic_pressure`).
5. **Respect quality gates.** Check `quality.face_reliability`, `quality.lip_reliability`, `physiology.rppg.rppg_available`, `physiology.breathing.available`, `facial_dynamics.oculomics.pupil_available`, and `cinema.subvisual` availability flags before citing delicate metrics.

---

## 2. Module Map

| File | Responsibility |
|---|---|
| `fengine/__main__.py` | Unified CLI (`analyze`, `report`, `lips`, `live`, `render`, `interpret`, `schema`, `evm`, `benchmark`) |
| `fengine/profiles.py` | Preset configs (`interview`, `coaching`, `cinema`, `ux-phone`, `full`) controlling active subsystems |
| `fengine/extract.py` | Stage 1 video/webcam extraction, multi-person `PersonTracker` Re-ID (up to 6 faces / 4 poses), eye/skin/neck/scene/object ROIs, wide-shot pose-head fallback, optional `py-feat`/`libreface` AU hook |
| `fengine/signals.py` | Per-frame normalized face, iris gaze, eye contact, gaze velocity, head jitter, self-touch (face + neck/collar), hand openness, gesture box |
| `fengine/body.py` | Zoom-proof lean, ventral fronting, posture expansion, micro-recoil, head tilt, chin tuck/lift, postural freeze, shrugs, palms, shot-cut detector |
| `fengine/events.py` | Smart auto-baseline, dual talking/listening baseline, EAR+pitch-guarded blinks, blink suppression→burst, eyebrow flash, smile masks, verbal/head mismatches, hotspots |
| `fengine/hands.py` | Behavioral hand cues (`steepling`, `hand_clasp_wring`, `baton_accent`, `illustrator_drop`) + phone interaction actions (`tap`, `scroll`, `typing`) |
| `fengine/voice.py` | Parabolic F0 pitch, Boersma-normalized HNR, jitter, shimmer, vocal fry, downward authority inflection vs uptalk, pre-speech inhale, turn latency |
| `fengine/transcript.py` | Built-in `faster-whisper` ASR (decoded via ffmpeg), audio-visual speaker attribution (`subject`/`other`), question detection, EN/RU fillers, WPM shifts |
| `fengine/lips.py` | Silent speech activity, 8-class viseme track, bilingual EN + RU DTW candidate phrase scoring (`score_phrases`) |
| `fengine/physiology.py` | Quality-gated POS rPPG heart-rate & trend, CIELAB `a*` facial flushing, thoracic breathing rate/sighs/breath-holds |
| `fengine/predict.py` | 4 self-checked short-horizon predictors (`speak`, `touch`, `turn_take`, `disengage`) with `precision`, `recall`, `median_lead_s`, `chance_precision` |
| `fengine/presence.py` | Executive Presence Scorecard (0–100), Visual Dominance Ratio (VDR), gaze-hold on endings, gesture–speech synchrony, coaching tips, dyadic mirroring |
| `fengine/facial_dynamics.py` | Extended FACS (AU10/18/21/23/36/38/43), onset/apex/offset timing, `prolonged_apex_smile`, hemiface dominance, luminance-corrected pupillometry, eyelid flutter, sclera exposure, ocular wetness & scanpath entropy |
| `fengine/kinetics.py` | Lower-body feet/pelvis 3-plane `body_torque`, leg crossing/figure-four/ankle lock/foot bounce, gait cadence & sway, fine hand gestures (palm down, finger point, fist clench, tremor, jerk), object barriers/adaptors, Hall proxemics, Kendon F-formations & interpersonal haptics |
| `fengine/social.py` | Multi-person directed Gaze Network, `attention_center`, `alliance_check` (social referencing), `laugh_gaze_target`, mutual gaze, blink synchrony, airtime/competitive interruptions, crowd coherence |
| `fengine/psycholinguistics.py` | Deep acoustics (`trailing_off`, 4–11 Hz `vocal_tremor`, `laughter`, `throat_clear_or_click`) + EN/RU LIWC (`linguistic_distancing`, I/We/You balance, passive agency avoidance, `convincing_marker`, non-contracted denial, question echoing, `sentiment_modality_clash`, `expression_word_lag_ms`) |
| `fengine/cinema.py` | Cinematography (`shot_scale`, `camera_elevation`, `dutch_tilt`, `dolly_push_in`/`pull_out`, `short_siding_framing`, chiaroscuro/split lighting, catchlight, editing ASL & cut acceleration, `soundscape_drop`) + sub-visual `laryngeal_swallow`, `carotid_pulse`, `facial_pallor`, `perspiration_sheen`, HRV RMSSD + real `eulerian_magnify_clip()` |
| `fengine/psychology.py` | **Psychological layer**: `INDICATOR_CATALOG` (**67 indicators** with minimal purpose, standalone vs cluster meaning, confounders, tier, coaching) + **15 `CONSTRUCT_SPECS`** + `synthesise_psychology()` + `export_knowledge_schema()` |
| `fengine/report.py` | Orchestrates full 12-domain pipeline and writes `report.md`, `report.json`, `report.html`, and `frames/` |
| `fengine/html_report.py` | Self-contained offline dark-mode timeline dashboard (`report.html`) |
| `fengine/render.py` | Parameterized HUD/Shorts/Coaching video overlay renderer (`16:9` or `9:16`) |
| `fengine/interpret.py` | OpenAI-compatible LLM runner with multimodal frames & automatic `check_lips` tool-calling |
| `fengine/benchmark.py` | 8-pillar synthetic regression & accuracy verification suite |
| `demo/render_v3_showcase.py` | Reference 9:16 Shorts renderer turning `report.json` + `tracks.npz` into viewer-friendly plain-language breakdowns with body pointers & live graphs |

---

## 3. CLI Commands & When to Use Each

```bash
# 1. Full interview / negotiation / podcast analysis
fengine analyze clip.mp4 --out runs/clip --profile interview --auto-asr

# 2. Movie scenes, debates, viral videos (ALL 12 domains + cinematography + social + LIWC + sub-visual)
fengine analyze scene.mp4 --out runs/scene --profile cinema --auto-asr

# 3. Self-coaching analysis (executive presence, vocal authority, fillers, posture, gaze hold)
fengine analyze pitch.mp4 --out runs/pitch --profile coaching --auto-asr --lang ru

# 4. Phone interaction / UX testing (enables phone detector + screen optical flow)
fengine analyze phone_ux.mp4 --out runs/ux --profile ux-phone

# 5. Fast re-analysis without re-running MediaPipe (tweak profile, baseline, or ASR)
fengine report runs/clip/tracks.npz --out runs/clip --profile cinema --baseline 5 25

# 6. Bilingual (EN or RU) lip hypothesis verification on silent/unclear segments
fengine lips runs/clip/tracks.npz --t0 12.0 --t1 14.5 \
  --cand "мы закончим в пятницу" --cand "мы начнём в понедельник"

# 7. Render an annotated 16:9 HUD or 9:16 vertical Short video
fengine render runs/clip/tracks.npz --out runs/clip/hud.mp4 --layout 9:16 --style short

# 8. Eulerian Video Magnification (visualize subtle carotid pulse / micro-motion)
fengine evm clip.mp4 --out runs/clip/evm_pulse.mp4 --t0 2.0 --duration 6.0 --alpha 18

# 9. Live webcam self-coaching session (records N seconds + instant report.html)
fengine live --out runs/live --duration 30 --profile coaching

# 10. Query the live machine-readable ontology of ALL 67 indicators & 15 psychological constructs
fengine schema
fengine schema --section psychological_constructs
fengine schema --section indicators

# 11. Run automated LLM interpretation with check_lips tool-calling (OpenAI / Ollama / OpenRouter)
fengine interpret runs/clip --dry-run
fengine interpret runs/clip --model gpt-4o-mini --question "Break down every hidden behavioral shift in this scene"

# 12. Verify engine accuracy & zero regressions
fengine benchmark
```

---

## 4. Programmatic Python API

```python
from fengine import extract as X, report as RP, psychology as PSY, cinema as CIN

# Stage 1 (once per video)
tracks = X.extract("scene.mp4", "runs/scene/tracks.npz", X.ExtractConfig(max_faces=6, max_poses=4, enable_objects=True))

# Stage 2-4 (fast, repeatable)
d = X.load(tracks)
R = RP.analyse(d, profile="cinema", auto_asr=True, asr_lang=None)
md = RP.write(R, "runs/scene", video=d["video"], title="Scene Breakdown")

# Inspect psychological layer & ontology directly
for c in R["psychology"]["constructs"]:
    print(c["title"], c["level"], c["score"], c["conclusions"][0], "->", c["practical_action"])

schema = PSY.export_knowledge_schema()

# Optional: render Eulerian Video Magnification clip for pulse/micro-motion
CIN.eulerian_magnify_clip("scene.mp4", "runs/scene/evm_pulse.mp4", t0=2.0, duration=6.0, alpha=18.0)
```

---

## 5. `report.json` Schema Overview (For Downstream Agents)

Every `report.json` contains these top-level keys:
- `profile`: active profile name (`interview` | `coaching` | `cinema` | `ux-phone` | `full`)
- `quality`: `face_px_median`, `face_found_share`, `frontal_share`, `hands_visible_share`, `fps`, `people_tracked`, `face_reliability` (0..1), `lip_reliability` (0..1), `notes[]`
- `baseline`: `t0`, `t1`, `auto_selected`, `dual_state` (bool), `blink_rate_per_min`, `median{}`, `spread{}`
- `presence`:
  - `executive_presence`: `overall` (0–100), `dimensions` (`posture_gravitas`, `gaze_command`, `vocal_authority`, `gesture_synchrony`, `composure_congruence`), `eye_contact_share`, `visual_dominance_ratio` (VDR), `gaze_hold_endings`, `gesture_speech_sync`, `ventral_fronting_mean`, `head_jitter_median_deg`, `coaching_tips[]`
  - `predisposition`: `openness_receptivity` (0–100), `cognitive_load` (0–100), `channel_congruence` (0–100), `dyadic_rapport` (`available`, `mirroring_index`, `rhythm_leader`, `sync_lag_s`, `channels{}`)
- `psychology`:
  - `constructs[]`: sorted triggered psychological patterns (from 15 constructs), each with `id`, `title`, `title_ru`, `level` (`low`|`moderate`|`elevated`), `score` (0–100), `confidence` (0..1), `distinct_cues[]`, `evidence[]`, `min_purpose`, `conclusions[]`, `alternative_explanations[]`, `practical_action`
  - `summary_bullets[]`: top pre-synthesized findings
  - `guardrail`: scientific disclaimer
- `facial_dynamics`: `hemiface_bias`, `hemiface_label`, `emotional_volatility`, `affective_flattening`, `expression_dynamics` (onset/apex/offset, prolonged apex smiles, extended AU summary), `oculomics` (luminance-corrected pupillometry, eyelid flutter, sclera exposure, ocular wetness, scanpath entropy)
- `kinetics`: `lower_body` (3-plane `body_torque`, foot pointing, leg crossing, figure-four, ankle lock, foot bounce, gait cadence & sway), `fine_hands_objects` (palm down, finger point, fist clench, hand tremor/jerk, object barriers & adaptors), `proxemics_haptics` (Hall zones, Kendon F-formations, interpersonal touch)
- `social`: `available`, `people_tracked`, `conversation` (directed gaze network matrix, `attention_center_person`, `alliance_check` events, `laugh_gaze_target`, mutual gaze share, blink synchrony, airtime & competitive interruptions, crowd coherence)
- `psycholinguistics`: `deep_acoustics` (`trailing_off`, 4–11 Hz `vocal_tremor`, `laughter`, `throat_clear_or_click`), `liwc` (EN/RU `distancing_score`, `I/We/You` ratios, passive voice, `convincing_marker`, non-contracted denial, question echoing, `sentiment_modality_clash`, `expression_word_lag_ms`)
- `cinema`: `camera` (`shot_scale`, `camera_elevation`, `dutch_tilt`, dolly push/pull, `short_siding_framing`), `lighting` (chiaroscuro/split lighting, key-to-fill, catchlight), `editing` (`average_shot_length_s`, cut acceleration, `soundscape_drop`), `subvisual` (`laryngeal_swallow`, `carotid_pulse`, `facial_pallor`, `perspiration_sheen`, HRV `rmssd_ms`)
- `voice_metrics`: `pitch_mean_hz`, `pitch_cv`, `hnr_db`, `jitter_pct`, `shimmer_pct`, `downward_inflection_share`, `uptalk_share`, `turn_latency_median_s`
- `transcript_metrics`: `subject_wpm`, `median_wpm`, `fillers_count`, `repetitions_count`, `disfluency_per_min`, `questions_count`, `questions[]`
- `physiology`: `breathing` (`available`, `breath_rpm`, `still_share`), `rppg` (`rppg_available`, `rppg_quality`, `hr_bpm`, `hr_trend`, `flushing_available`)
- `events[]`, `hotspots[]` (with `after_question` & `question_lag_s` when linked), `speech[]`, `transcript[]`, `phone{}`, `timeline[]` (1 s grid), `predictions{}` (`speak`, `touch`, `turn_take`, `disengage`), `signal_info{}`, `viseme_info{}`
- `active_indicator_guide`: dictionary mapping **only the event kinds that actually fired in this clip** to their full `INDICATOR_CATALOG` definitions (`what`, `min_purpose`, `standalone`, `in_cluster`, `confounders`, `coaching`, `tier`). This makes every `report.json` **self-documenting** for any LLM!

---

## 6. How an LLM Should Reason Over `face-engine v3` Output (7-Step Playbook)

1. **Check `quality` first.** If `face_reliability < 0.5`, rely primarily on voice/body/transcript/kinetics and explicitly state visual limits.
2. **Read `baseline` and `psychology.constructs`.** Understand how this person normally looks/sounds and which multi-cue constructs crossed threshold (always weighing `confidence` and `alternative_explanations`).
3. **Separate person behavior from directorial framing (`cinema`).** In films and edited YouTube clips, note whether tension comes from the person (`lip_press`, `laryngeal_swallow`, `body_torque`, `linguistic_distancing`) or from camera/editing pressure (`dutch_tilt`, `short_siding_framing`, chiaroscuro, cut acceleration) — or both working together.
4. **Walk through `hotspots` in chronological order.** Prioritize hotspots tagged `[after Q +Xs]` and multi-channel clashes (`sentiment_modality_clash`, `verbal_mismatch`, `upper_lower_mismatch`, `alliance_check`).
5. **Cross-check `active_indicator_guide` (or `docs/METRICS_AND_PSYCHOLOGY.md`).** Never over-interpret a `medium`/`exploratory` cue without corroborating channels or context.
6. **Adapt framing to the user's goal:**
   - *Coaching:* synthesize `presence.executive_presence` (`VDR`, `gaze_hold_endings`, `uptalk` vs `downward_inflection`, `gesture_speech_sync`, `steepling`/`baton_accent`/`power_pause`, `pacifying_neck`, fillers, WPM) into 3–5 concrete, respectful drills with exact timestamps.
   - *Viewer-facing breakdown / Shorts:* translate technical events into 3 plain lines per moment: **What is happening right now** (quote/context) → **What the camera literally caught** (visible body cue + metric) → **Plain takeaway** (why a viewer immediately recognizes it as true).
7. **For silent/unclear speech:** inspect `speech[]` visemes + syllable counts, generate 3–6 plausible context phrases (EN or RU), and call `fengine lips` (`check_lips` tool). Report the winner only if the top-two `fit` margin is `>= 0.15`.

For the complete encyclopedia of all 67 indicators, minimal purposes, and 15 psychological constructs, see [docs/METRICS_AND_PSYCHOLOGY.md](docs/METRICS_AND_PSYCHOLOGY.md).
