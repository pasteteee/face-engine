# face-engine

Turns a video of a person into a short, structured **evidence pack** that a small language model can read and
reason about: what the face, eyes, lips, hands and fingers did, compared with the person's own baseline.

The heavy perception runs once (MediaPipe models on CPU). Everything after that is plain numbers and text, so
the model reading it does not need to be large or multimodal.

```
video ──► extract ──► signals ──► baseline + events ──► report.md / report.json / frames/
          (models)    (per frame)  (vs. the person)      (what a small model reads)
```

## Quick start

```bash
pip install -r requirements.txt          # Linux also needs libegl1 libgles2 for MediaPipe
python -m fengine analyze clip.mp4 --out runs/clip            # models download on first run (~28 MB)
python -m fengine analyze clip.mp4 --out runs/clip --baseline 0 20 --transcript words.json
python -m fengine report runs/clip/tracks.npz --out runs/clip # re-run analysis, no model pass
python -m fengine lips runs/clip/tracks.npz --t0 65.6 --t1 67.9 \
    --cand "we would do similar things on the moon" --cand "I slept there five nights"
```

Give the model `runs/clip/report.md` together with `prompts/analyst.md` as its system prompt.

## What it measures

| Area | Signals | How |
|---|---|---|
| Face | smile, eye-smile (AU6+12), one-sided smile, brow raise, worry brow (AU1), furrow (AU4), lip press, lip corners down, chin raise, nose wrinkle, lip stretch, eye widen / squint; micro-expressions (40-500 ms flashes) | 52 face blendshapes, small faces re-run on an upscaled crop |
| Eyes & head | blinks and blink rate, blink bursts, gaze aversion with direction, head turn/tilt, nods, head shakes | blendshapes + eye aspect ratio + head matrix |
| Body | hand-to-face touch with region (mouth, nose, eyes, chin, cheek, forehead), arms crossed, shoulder raise, gesture energy, finger fidget, hand freezes | pose + hand landmarks |
| Lips | when the lips are talking (works with no audio), mouth-shape track (8 visemes), syllable estimate, **phrase check**: rank candidate phrases by how well they fit the mouth movement, with per-word timing | articulatory trajectory (opening, rounding, width, closure) matched by DTW |
| Body | lean toward/away from camera (head vs shoulders, zoom-proof), body turn, posture shifts, one-shoulder shrug, quick shrug; ignored around camera cuts | pose landmarks (`fengine/body.py`) |
| Hands, more | palm facing up / toward camera ("palms up" gesture), hand-to-face distance | hand landmarks, palm normal |
| Voice | pitch and loudness vs the person's own baseline, silence before they start talking; counted only while their own lips move | audio track, autocorrelation pitch (`fengine/voice.py`) |
| Prediction | "about to speak" (lips part while quiet, 1.5 s horizon) and "hand to face" (fast approach, 1 s horizon), each checked against what happened next in the same clip, with precision, recall, lead time and the blind-guess rate | `fengine/predict.py` |
| Phone | phone visible, looking at it, taps, double taps, long press, scroll, swipe, pinch/spread, typing bursts (tap count, rate, keyboard zone, two thumbs) | phone detector + finger landmarks, plus optical flow inside the screen when fingers can't be tracked |

Every continuous signal becomes a z-score against the person's own baseline window (default: first 25% of the
clip, min 10 s). Events fire only when the person deviates from themselves. **Hotspots** = 3+ different tension
signals inside 3 s, the moments worth a closer look.

## How accurate is it (measured, Dec 2026)

| Test | Result |
|---|---|
| Talking vs listening from lips only (NASA interview, 2 min, audio as truth) | listening frames flagged as talk: 0-7%; talk frames found: 66-75% |
| Phrase check: true phrase vs 4 same-length distractors, 32 phrases, 8 random draws | right first **53%** (chance 20%), in top two **82%** |
| Syllable estimate per phrase | median error 27% |
| Phone actions on 3 stock clips, hand-labelled | scroll episodes 2/2 and 1/1 found with correct times; typing found 4.6-15 s (truth 4.5-15 s); clip with the phone's back to camera reads as taps, not typing |

Limits worth knowing: open-vocabulary lip reading is not attempted (it needs big dedicated models and still fails
often); the phrase check is how a small model gets lips right. Faces under ~120 px high make expression and lip
numbers unreliable, and the report says so. Nothing here detects lies: nonverbal cues are weak evidence
(Bond & DePaulo 2006). The engine stops at the action level on phones and does not reconstruct typed text.

## Files

- `fengine/extract.py` video → `tracks.npz` (face mesh, blendshapes, head matrix, hands, pose, phone box, screen flow)
- `fengine/signals.py` per-frame signals; `fengine/events.py` baseline, events, hotspots
- `fengine/lips.py` speech activity, visemes, phrase check; `fengine/hands.py` finger and phone actions
- `fengine/body.py` torso, shrugs, palms, shot-cut guard; `fengine/voice.py` pitch/loudness/silences;
  `fengine/predict.py` short-horizon predictions that score themselves
- `fengine/report.py` evidence pack; `prompts/analyst.md` system prompt for the reading model
- `demo/render_test.py` the test video (`delivery/engine-test/`)
- `demo/render_shorts.py` 9:16 Shorts showing the engine on NASA footage (`delivery/shorts/`)
- `tests/` `python -m pytest -q tests`
