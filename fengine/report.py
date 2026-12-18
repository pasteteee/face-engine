"""Stage 4: everything -> an evidence pack a small model can read in one go.

report.json  full structured data (events, timeline, speech, phone actions)
report.md    the same, compressed to ~1-3k tokens: quality, baseline, what changed and when
frames/      a key frame per hotspot so a vision model can double-check
"""
from __future__ import annotations

import json
import os

import numpy as np

from . import body as BD
from . import events as E
from . import hands as HN
from . import lips as L
from . import predict as PR
from . import signals as SG
from . import voice as VC

TIMELINE_SIGNALS = ["blink_rate", "gaze_off", "head_yaw", "head_pitch", "smile", "duchenne", "brow_raise",
                    "brow_furrow", "lip_press", "lip_corner_down", "face_touch", "gesture_energy", "fidget",
                    "speech", "lean", "torso_yaw", "palm_up", "pitch_hz", "voice_db"]


def quality(S: dict) -> dict:
    fpx = S["face_px"]
    pres = S["face_present"]
    yaw = np.abs(S["head_yaw"])
    med_px = float(np.nanmedian(fpx)) if np.isfinite(fpx).any() else 0.0
    q_face = float(np.clip((med_px - 60) / 140, 0, 1)) * float(pres.mean())
    frontal = float(np.nanmean(yaw < 30)) if np.isfinite(yaw).any() else 0.0
    hands = float((S["hands_visible"] > 0).mean())
    fps = 1.0 / float(np.median(np.diff(S["t"])))
    notes = []
    if med_px < 120:
        notes.append(f"face is small ({med_px:.0f}px high): micro-expressions and lip shapes are unreliable")
    if frontal < 0.7:
        notes.append("head often turned >30 deg: gaze and lip readings degrade")
    if fps < 20:
        notes.append(f"low frame rate ({fps:.0f} fps): blinks and taps may be missed")
    if hands < 0.2:
        notes.append("hands rarely visible: gesture/phone analysis limited")
    return {"face_px_median": round(med_px, 1), "face_found_share": round(float(pres.mean()), 3),
            "frontal_share": round(frontal, 3), "hands_visible_share": round(hands, 3), "fps": round(fps, 1),
            "face_reliability": round(q_face * (0.5 + 0.5 * frontal), 2),
            "lip_reliability": round(float(np.clip((med_px - 100) / 200, 0, 1)) * frontal, 2),
            "notes": notes}


def analyse(d: dict, baseline: tuple[float, float] | None = None, transcript: list | None = None,
            audio: bool = True) -> dict:
    S = SG.compute(d)
    t = S["t"]
    BD.compute_body(d, S)
    act = L.speech_activity(S)
    S["speech"] = act
    if audio:
        VC.compute_voice(d, S)
    else:
        _no_voice(S)
    # the audio may carry other voices: keep pitch/loudness only while the subject's lips move
    own = act > 0.25
    for k in ("pitch_hz", "voice_db"):
        S[k] = np.where(own, S[k], np.nan)
    base = E.fit_baseline(S, *(baseline or (None, None)))
    evs = E.detect_events(S, base)            # also adds S["gaze_off"]
    evs += E.blink_bursts(S, base)
    evs += BD.detect_body_events(S, base)
    evs += VC.detect_voice_events(S, base, act)
    S["blink_rate"] = E.blink_rate_series(S)
    segs = L.speech_segments(S, act)
    # pauses inside talk: a long gap between two speech segments
    for (a0, a1), (b0, b1) in zip(segs, segs[1:]):
        if 0.8 <= b0 - a1 <= 4.0:
            evs.append(E.Event("speech_pause", a1, b0, b0 - a1))
    P = L.viseme_probs(d, S, act)
    speech = []
    for a, b in segs:
        sel = (t >= a) & (t <= b)
        track = L.viseme_track(P[sel], t[sel])
        speech.append({"t0": round(a, 2), "t1": round(b, 2), "syllables_seen": L.count_syllables(S, a, b),
                       "visemes": "".join(v for v, _, _ in track if v != "_")})
    ph = HN.phone_summary(S)
    evs += ph["actions"] + ph["typing"]
    evs.sort(key=lambda e: e.t0)
    hots = E.hotspots(evs)
    pred = PR.run(S, act)

    # 1-second timeline
    tl = []
    step = 1.0
    for s0 in np.arange(t[0], t[-1], step):
        sel = (t >= s0) & (t < s0 + step)
        if not sel.any():
            continue
        row = {"t": round(float(s0), 1)}
        for n in TIMELINE_SIGNALS:
            v = S[n][sel]
            row[n] = None if np.isnan(v).all() else round(float(np.nanmean(v)), 3)
        tl.append(row)

    return {"S": S, "P": P, "base": base, "events": evs, "hotspots": hots, "speech": speech,
            "phone": ph, "timeline": tl, "quality": quality(S), "transcript": transcript or [],
            "predictions": pred}


def _no_voice(S: dict):
    n = len(S["t"])
    S["voice_db"] = np.full(n, np.nan)
    S["pitch_hz"] = np.full(n, np.nan)
    S["voiced"] = np.zeros(n)
    S["sound"] = np.zeros(n)
    S["_has_audio"] = False


def _fmt_t(x):
    m, s = divmod(float(x), 60)
    return f"{int(m)}:{s:04.1f}"


EVENT_TEXT = {
    "smile": "smile", "duchenne": "eye-smile (genuine-type)", "smile_asym": "one-sided smile",
    "brow_raise": "brows up", "brow_inner": "inner brows up (worry marker)", "brow_furrow": "brow furrow",
    "lip_press": "lips pressed", "lip_corner_down": "lip corners down", "chin_raise": "chin raise",
    "nose_wrinkle": "nose wrinkle", "lip_stretch": "lips stretched sideways", "eye_wide": "eyes widen",
    "eye_squint": "eyes narrow", "fidget": "finger fidget", "shoulder_raise": "shoulders rise",
    "gaze_away": "looks away", "nod": "nod", "head_shake": "head shake", "face_touch": "touches face",
    "arms_crossed": "arms crossed", "hands_still": "hands freeze", "gesture": "gestures",
    "blink_burst": "blink burst", "speech_pause": "pause in speech", "tap": "tap", "double_tap": "double tap",
    "long_press": "long press", "scroll": "scroll", "swipe": "swipe", "pinch": "pinch", "spread": "spread",
    "typing": "typing",
    "lean_in": "leans in", "lean_back": "leans back", "body_turn": "turns body away",
    "posture_shift": "shifts posture", "shoulder_shrug_one": "one-shoulder shrug", "shrug": "shrug",
    "palms_up": "palms up", "pitch_up": "voice pitch up", "voice_louder": "voice louder",
    "voice_quieter": "voice quieter", "answer_delay": "silence before talking",
    "predict_speak": "predicted: about to speak", "predict_touch": "predicted: hand to face",
}


def to_markdown(R: dict, title: str = "") -> str:
    q, base = R["quality"], R["base"]
    S = R["S"]
    lines = [f"# Behaviour evidence{(': ' + title) if title else ''}", ""]
    dur = float(S["t"][-1] - S["t"][0])
    lines.append(f"Clip: {dur:.1f} s. Baseline window: {_fmt_t(base.t0)}-{_fmt_t(base.t1)}. "
                 f"Face reliability {q['face_reliability']}, lip reliability {q['lip_reliability']} (0-1).")
    for n in q["notes"]:
        lines.append(f"- quality: {n}")
    lines += ["", "## Baseline (how this person normally looks)",
              f"blink rate {base.blink_rate:.0f}/min; smile {base.med['smile']:.2f}; brow furrow {base.med['brow_furrow']:.2f}; "
              f"lip press {base.med['lip_press']:.2f}; head yaw {base.med['head_yaw']:+.0f} deg, pitch {base.med['head_pitch']:+.0f} deg; "
              f"hand movement {base.med['gesture_energy']:.2f} sw/s."]

    # counts per kind (after baseline)
    evs = [e for e in R["events"] if e.kind != "blink"]
    after = [e for e in evs if e.t0 > base.t1]
    lines += ["", "## Counts after baseline (per minute)"]
    span = max(1e-6, (S["t"][-1] - base.t1) / 60)
    span_b = max(1e-6, (base.t1 - base.t0) / 60)
    kinds = sorted({e.kind for e in evs})
    rows = []
    for k in kinds:
        a = sum(1 for e in after if e.kind == k) / span
        b = sum(1 for e in evs if e.kind == k and e.t0 <= base.t1) / span_b
        rows.append(f"{EVENT_TEXT.get(k, k)} {a:.1f} (baseline {b:.1f})")
    blinks = [e for e in R["events"] if e.kind == "blink"]
    ba = sum(1 for e in blinks if e.t0 > base.t1) / span
    rows.insert(0, f"blinks {ba:.0f} (baseline {base.blink_rate:.0f})")
    lines.append("; ".join(rows))

    if R["hotspots"]:
        lines += ["", "## Hotspots (3+ different tension signals within 3 s)"]
        for h in R["hotspots"]:
            sig = ", ".join(EVENT_TEXT.get(s, s) for s in h.detail["signals"])
            said = _said(R, h.t0 - 1, h.t1 + 1)
            lines.append(f"- {_fmt_t(h.t0)}-{_fmt_t(h.t1)}: {sig}" + (f' | said: "{said}"' if said else ""))

    lines += ["", "## Event log (time, event, strength)"]
    for e in evs[:120]:
        extra = ""
        if "region" in e.detail:
            extra = f" ({e.detail['region']})"
        elif "direction" in e.detail:
            extra = f" ({e.detail['direction']})"
        elif "side" in e.detail:
            extra = f" ({e.detail['side']})"
        elif e.kind == "typing":
            extra = f" ({e.detail['taps']} taps, {e.detail['taps_per_s']}/s)"
        lines.append(f"{_fmt_t(e.t0)} {EVENT_TEXT.get(e.kind, e.kind)}{extra} {e.strength:.1f}")
    if len(evs) > 120:
        lines.append(f"... {len(evs) - 120} more in report.json")

    if R["speech"]:
        lines += ["", "## Lips (visible speech)",
                  "viseme letters: " + "; ".join(f"{k}={v}" for k, v in L.VISEME_INFO.items() if k != "_"),
                  "To test what was said, propose candidate phrases and run: "
                  "python -m fengine lips <tracks.npz> --t0 A --t1 B --cand \"...\" --cand \"...\""]
        for s in R["speech"][:60]:
            said = _said(R, s["t0"], s["t1"])
            lines.append(f"- {_fmt_t(s['t0'])}-{_fmt_t(s['t1'])}: ~{s['syllables_seen']} syllables, "
                         f"visemes {s['visemes'][:80]}" + (f' | audio: "{said}"' if said else ""))

    pr = R.get("predictions")
    if pr and pr["events"]:
        lines += ["", "## Short-term predictions (checked against this clip)"]
        for key, what in (("speak", "starts talking within 1.5 s after lips part"),
                          ("touch", "touches face within 1.0 s after a fast hand move toward it")):
            sc = pr[key]
            if sc.get("n"):
                lines.append(f"- {what}: {sc['hits']}/{sc['n']} predictions right (precision {sc['precision']}), "
                             f"caught {sc['caught']}/{sc['events']} events (recall {sc['recall']}), "
                             f"median lead {sc['median_lead_s']} s; a blind guess would be right {sc['chance_precision']}")
    if not R["S"].get("_has_audio"):
        lines += ["", "Voice: no usable audio track."]
    else:
        lines += ["", "Voice: pitch/loudness counted only while the subject's lips move (audio may hold other voices)."]

    ph = R["phone"]
    if ph["phone_visible_share"] > 0.02 or ph["actions"]:
        lines += ["", "## Hands on phone",
                  f"phone visible {ph['phone_visible_share'] * 100:.0f}% of the time, looking at it "
                  f"{ph['looking_at_phone_share'] * 100:.0f}%."]
        c = {}
        for e in ph["actions"]:
            c[e.kind] = c.get(e.kind, 0) + 1
        lines.append("actions: " + ", ".join(f"{EVENT_TEXT.get(k, k)} x{v}" for k, v in sorted(c.items())))
        for e in ph["typing"]:
            lines.append(f"- typing {_fmt_t(e.t0)}-{_fmt_t(e.t1)}: {e.detail['taps']} taps, "
                         f"{ {True: 'two thumbs', False: 'one hand', None: 'from screen motion'}[e.detail['two_thumbs']] }, "
                         f"keyboard-zone share {e.detail['keyboard_zone_share']}")
    lines += ["", "## How to read this",
              "Compare with baseline, never with other people. One signal means nothing; look for clusters "
              "(hotspots) and for changes right after a question or topic shift. These are measurements of "
              "movement, not of thoughts: describe what changed and offer possible reasons, never a verdict "
              "like 'lying'. Low reliability scores mean say less."]
    return "\n".join(lines) + "\n"


def _said(R, t0, t1):
    ws = [w["w"] for seg in R["transcript"] for w in seg.get("words", []) if t0 <= w["t0"] <= t1]
    return " ".join(ws).strip()


def to_json(R: dict) -> dict:
    base = R["base"]
    ph = R["phone"]
    return {
        "quality": R["quality"],
        "baseline": {"t0": base.t0, "t1": base.t1, "blink_rate_per_min": round(base.blink_rate, 1),
                     "median": {k: round(v, 3) for k, v in base.med.items()},
                     "spread": {k: round(v, 3) for k, v in base.mad.items()}},
        "events": [e.as_dict() for e in R["events"]],
        "hotspots": [e.as_dict() for e in R["hotspots"]],
        "speech": R["speech"],
        "phone": {"phone_visible_share": ph["phone_visible_share"],
                  "looking_at_phone_share": ph["looking_at_phone_share"],
                  "typing": [e.as_dict() for e in ph["typing"]]},
        "timeline": R["timeline"],
        "predictions": {k: (v if k != "events" else [e.as_dict() for e in v])
                        for k, v in (R.get("predictions") or {}).items()},
        "signal_info": {k: {"label": v[0], "meaning": v[1], "scale": v[2]} for k, v in SG.SIGNAL_INFO.items()},
        "viseme_info": L.VISEME_INFO,
    }


def save_frames(R: dict, video: str, outdir: str, max_n: int = 8):
    import cv2

    os.makedirs(outdir, exist_ok=True)
    cap = cv2.VideoCapture(video)
    paths = []
    for i, h in enumerate(R["hotspots"][:max_n]):
        tm = (h.t0 + h.t1) / 2
        cap.set(cv2.CAP_PROP_POS_MSEC, tm * 1000)
        ok, fr = cap.read()
        if ok:
            p = os.path.join(outdir, f"hotspot_{i + 1:02d}_{tm:06.1f}s.jpg")
            cv2.imwrite(p, fr, [cv2.IMWRITE_JPEG_QUALITY, 85])
            paths.append(p)
    cap.release()
    return paths


def write(R: dict, outdir: str, video: str | None = None, title: str = ""):
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "report.json"), "w") as f:
        json.dump(to_json(R), f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    md = to_markdown(R, title)
    with open(os.path.join(outdir, "report.md"), "w") as f:
        f.write(md)
    if video and R["hotspots"]:
        save_frames(R, video, os.path.join(outdir, "frames"))
    return md
