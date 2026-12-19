"""Short-horizon intention & next-action prediction (0.2-2.5 s ahead), self-checked on the same clip.

The engine does not read minds. It detects physical preparatory kinematics that precede visible
actions, and verifies every single prediction against what actually happened next:

  predict_speak      lips part / jaw drops / sharp inhale while quiet -> starts talking within 1.5 s
  predict_touch      hand closes rapidly toward face/neck             -> touches face/neck within 1.0 s
  predict_turn_take  lean-in or hand lift while listening             -> starts talking within 2.5 s
  predict_disengage  micro-lean-back / rapid gaze break initiation    -> sustained look-away / turn within 2.0 s

Every predictor reports hits, precision, recall, median lead time, and the blind-guess rate.
"""
from __future__ import annotations

import numpy as np

from .events import Event, runs, smooth


def _onsets(mask: np.ndarray, t: np.ndarray, quiet_before: float) -> list[int]:
    """Frame indices where mask turns on after at least `quiet_before` seconds off."""
    out = []
    last_end = -1e9
    for a, b in runs(mask):
        if t[a] - last_end >= quiet_before:
            out.append(a)
        last_end = t[b - 1]
    return out


def _eval_cue(cue: np.ndarray, eligible: np.ndarray, onsets: list[int], t: np.ndarray,
              kind: str, horizon: float, cooldown: float = 1.0) -> tuple[list[Event], dict]:
    preds = []
    last = -1e9
    for i in np.where(cue)[0]:
        if t[i] - last < cooldown:
            continue
        last = t[i]
        hit = [o for o in onsets if 0.0 <= t[o] - t[i] <= horizon]
        lead = float(t[hit[0]] - t[i]) if hit else None
        preds.append(Event(kind, float(t[i]), float(t[i] + horizon), 1.0,
                           {"hit": bool(hit), "lead_s": None if lead is None else round(lead, 2)}))
    return preds, _score(preds, onsets, t, horizon, _chance(eligible, onsets, t, horizon))


def predict_speak(S: dict, act: np.ndarray, horizon: float = 1.5) -> tuple[list[Event], dict]:
    t = S["t"]
    fps = 1.0 / max(1e-6, float(np.median(np.diff(t))))
    speaking = act > 0.25
    if S.get("_has_audio"):
        speaking = speaking & (smooth(S["voiced"], max(1, int(fps * 0.3))) > 0.1)
    onsets = _onsets(speaking, t, quiet_before=1.0)
    quiet = ~speaking
    g = S["mouth_gap"]
    q = g[quiet & ~np.isnan(g)]
    if len(q) < 20:
        return [], {"n": 0}
    med = float(np.median(q))
    mad = float(np.median(np.abs(q - med)) * 1.4826) + 1e-4
    zg = smooth((g - med) / mad, 2)
    jaw = S["jaw_open"]
    jq = jaw[quiet & ~np.isnan(jaw)]
    if len(jq) >= 10:
        jm = float(np.median(jq))
        zj = smooth((jaw - jm) / (float(np.median(np.abs(jq - jm)) * 1.4826) + 1e-3), 2)
    else:
        zj = np.zeros_like(zg)

    k = max(1, int(fps * 0.5))
    quiet_run = np.convolve(quiet.astype(float), np.ones(k), mode="full")[:len(t)] >= k
    # Optional vocal inhale cue (high-freq unvoiced breath intake right before speaking)
    inhale = np.zeros(len(t), bool)
    if S.get("_has_audio") and "voice_hf" in S and "voiced" in S:
        inhale = (S["voiced"] < 0.12) & (S["voice_hf"] > 0.34)
    cue = quiet_run & ((np.nan_to_num(zg) > 3.0) | (np.nan_to_num(zj) > 3.0) | inhale)
    return _eval_cue(cue, quiet_run, onsets, t, "predict_speak", horizon)


def predict_touch(S: dict, horizon: float = 1.0) -> tuple[list[Event], dict]:
    t = S["t"]
    if "hand_face_dist" not in S:
        return [], {"n": 0}
    fps = 1.0 / max(1e-6, float(np.median(np.diff(t))))
    dist = smooth(S["hand_face_dist"], 3)
    v = np.gradient(dist) * fps
    touching = (S["face_touch"] >= 1.0) | (S.get("neck_touch", np.zeros(len(t))) >= 0.5)
    onsets = _onsets(touching, t, quiet_before=1.0)
    fast = np.nan_to_num(v, nan=0) < -1.5
    fast3 = np.convolve(fast.astype(float), np.ones(3), mode="full")[:len(t)] >= 3
    cue = fast3 & (np.nan_to_num(dist, nan=9) < 1.0) & (np.nan_to_num(dist, nan=0) > 0.3) & ~touching
    elig = ~touching & np.isfinite(dist)
    return _eval_cue(cue, elig, onsets, t, "predict_touch", horizon)


def predict_turn_take(S: dict, act: np.ndarray, horizon: float = 2.5) -> tuple[list[Event], dict]:
    """Predict floor-taking / readiness to interrupt while listening: forward micro-lean OR sudden
    hand lift from rest during quiet listening -> begins speaking within 2.5 s."""
    t = S["t"]
    fps = 1.0 / max(1e-6, float(np.median(np.diff(t))))
    speaking = act > 0.25
    onsets = _onsets(speaking, t, quiet_before=1.5)
    if not onsets:
        return [], {"n": 0}
    quiet = ~speaking
    k = max(1, int(fps * 1.0))
    quiet_run = np.convolve(quiet.astype(float), np.ones(k), mode="full")[:len(t)] >= k
    cuts = S.get("_cut", np.zeros(len(t), bool))

    lean_cue = np.zeros(len(t), bool)
    if "lean" in S and np.isfinite(S["lean"]).sum() > 20:
        ln = smooth(S["lean"], max(2, int(fps * 0.25)))
        dl = np.gradient(np.nan_to_num(ln, nan=0.0)) * fps
        lean_cue = (dl > 0.14) & np.isfinite(S["lean"])

    hand_cue = np.zeros(len(t), bool)
    if "gesture_energy" in S and np.isfinite(S["gesture_energy"]).sum() > 20:
        ge = smooth(S["gesture_energy"], max(2, int(fps * 0.2)))
        dge = np.gradient(np.nan_to_num(ge, nan=0.0)) * fps
        hand_cue = (dge > 2.2) & (np.nan_to_num(ge) > 0.5)

    cue = quiet_run & (lean_cue | hand_cue) & ~cuts
    return _eval_cue(cue, quiet_run, onsets, t, "predict_turn_take", horizon, cooldown=1.5)


def predict_disengage(S: dict, horizon: float = 2.0) -> tuple[list[Event], dict]:
    """Predict imminent gaze/body disengagement: rapid gaze velocity spike or micro-lean-back
    while currently engaged -> sustained gaze aversion (>16 deg) within 2.0 s."""
    t = S["t"]
    if "gaze_off" not in S or "gaze_vel" not in S:
        return [], {"n": 0}
    fps = 1.0 / max(1e-6, float(np.median(np.diff(t))))
    cuts = S.get("_cut", np.zeros(len(t), bool))
    away = np.nan_to_num(S["gaze_off"], nan=0.0) > 16.0
    # Require sustained away (>= 0.6 s) to count as disengagement onset
    sust = np.zeros(len(t), bool)
    for a, b in runs(away):
        if t[b - 1] - t[a] >= 0.6:
            sust[a:b] = True
    onsets = _onsets(sust, t, quiet_before=1.5)
    if not onsets:
        return [], {"n": 0}

    engaged = ~sust & (np.nan_to_num(S["gaze_off"], nan=99.0) < 11.0)
    k = max(1, int(fps * 0.5))
    eng_run = np.convolve(engaged.astype(float), np.ones(k), mode="full")[:len(t)] >= k

    recoil = np.zeros(len(t), bool)
    if "lean" in S and np.isfinite(S["lean"]).sum() > 20:
        ln = smooth(S["lean"], max(2, int(fps * 0.2)))
        recoil = (np.gradient(np.nan_to_num(ln, nan=0.0)) * fps < -0.14) & np.isfinite(S["lean"])
    eye_shift = np.nan_to_num(S["gaze_vel"], nan=0.0) > 75.0
    cue = eng_run & (recoil | eye_shift) & ~cuts
    return _eval_cue(cue, eng_run, onsets, t, "predict_disengage", horizon, cooldown=1.5)


def _chance(eligible: np.ndarray, onsets: list[int], t: np.ndarray, horizon: float) -> float | None:
    if not eligible.any():
        return None
    ot = t[onsets] if onsets else np.zeros(0)
    te = t[eligible]
    ok = np.array([((ot - x >= 0) & (ot - x <= horizon)).any() for x in te]) if len(ot) else np.zeros(len(te), bool)
    return round(float(ok.mean()), 2)


def _score(preds: list[Event], onsets: list[int], t: np.ndarray, horizon: float, chance: float | None = None) -> dict:
    hits = [p for p in preds if p.detail["hit"]]
    caught = sum(1 for o in onsets if any(0 <= t[o] - p.t0 <= horizon for p in preds))
    leads = [p.detail["lead_s"] for p in hits]
    return {"n": len(preds), "hits": len(hits), "events": len(onsets), "caught": caught,
            "precision": round(len(hits) / len(preds), 2) if preds else None,
            "recall": round(caught / len(onsets), 2) if onsets else None,
            "median_lead_s": round(float(np.median(leads)), 2) if leads else None,
            "chance_precision": chance}


def run(S: dict, act: np.ndarray) -> dict:
    ps, ss = predict_speak(S, act)
    pt, st = predict_touch(S)
    pk, sk = predict_turn_take(S, act)
    pd, sd = predict_disengage(S)
    return {
        "events": ps + pt + pk + pd,
        "speak": ss,
        "touch": st,
        "turn_take": sk,
        "disengage": sd,
    }
