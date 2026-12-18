"""Short-horizon prediction (0.2-2 s ahead), checked on the same clip.

The engine does not predict thoughts or plans. It predicts the next visible action from the
movements that physically come before it, and then checks itself against what really happened:

  predict_speak  lips part / jaw drops while the person is quiet  -> starts talking within 1.5 s
  predict_touch  a hand moves fast toward the face               -> touches the face within 1.0 s

Every prediction carries hit / miss and the lead time, and the report prints precision and recall,
so a video can show "called it 0.6 s early" only where that is true.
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


def predict_speak(S: dict, act: np.ndarray, horizon: float = 1.5) -> tuple[list[Event], dict]:
    t = S["t"]
    fps = 1.0 / float(np.median(np.diff(t)))
    speaking = act > 0.25
    if S.get("_has_audio"):
        # confirm talk with the audio track so lip noise alone does not count as an onset
        speaking = speaking & (smooth(S["voiced"], max(1, int(fps * 0.3))) > 0.1)
    onsets = _onsets(speaking, t, quiet_before=1.0)
    quiet = ~speaking
    # lip opening level the person keeps while quiet
    g = S["mouth_gap"]
    q = g[quiet & ~np.isnan(g)]
    if len(q) < 20:
        return [], {"n": 0}
    med = float(np.median(q))
    mad = float(np.median(np.abs(q - med)) * 1.4826) + 1e-4
    zg = smooth((g - med) / mad, 2)
    jaw = S["jaw_open"]
    jq = jaw[quiet & ~np.isnan(jaw)]
    zj = smooth((jaw - np.median(jq)) / (np.median(np.abs(jq - np.median(jq))) * 1.4826 + 1e-3), 2)
    # quiet for the last 0.5 s, then lips part
    k = max(1, int(fps * 0.5))
    quiet_run = np.convolve(quiet.astype(float), np.ones(k), mode="full")[:len(t)] >= k
    cue = quiet_run & ((np.nan_to_num(zg) > 3.0) | (np.nan_to_num(zj) > 3.0))
    preds = []
    last = -1e9
    for i in np.where(cue)[0]:
        if t[i] - last < 1.0:
            continue
        last = t[i]
        hit = [o for o in onsets if 0.0 <= t[o] - t[i] <= horizon]
        lead = float(t[hit[0]] - t[i]) if hit else None
        preds.append(Event("predict_speak", float(t[i]), float(t[i] + horizon), 1.0,
                           {"hit": bool(hit), "lead_s": None if lead is None else round(lead, 2)}))
    return preds, _score(preds, onsets, t, horizon, _chance(quiet_run, onsets, t, horizon))


def predict_touch(S: dict, horizon: float = 1.0) -> tuple[list[Event], dict]:
    t = S["t"]
    fps = 1.0 / float(np.median(np.diff(t)))
    dist = smooth(S["hand_face_dist"], 3)
    v = np.gradient(dist) * fps                     # face heights per second, negative = closing in
    touching = S["face_touch"] >= 1.0
    onsets = _onsets(touching, t, quiet_before=1.0)
    # closing in fast for 3+ frames in a row, already within ~1 face height
    fast = np.nan_to_num(v, nan=0) < -1.5
    fast3 = np.convolve(fast.astype(float), np.ones(3), mode="full")[:len(t)] >= 3
    cue = fast3 & (np.nan_to_num(dist, nan=9) < 1.0) & (np.nan_to_num(dist, nan=0) > 0.3) & ~touching
    preds = []
    last = -1e9
    for i in np.where(cue)[0]:
        if t[i] - last < 1.0:
            continue
        last = t[i]
        hit = [o for o in onsets if 0.0 <= t[o] - t[i] <= horizon]
        lead = float(t[hit[0]] - t[i]) if hit else None
        preds.append(Event("predict_touch", float(t[i]), float(t[i] + horizon), 1.0,
                           {"hit": bool(hit), "lead_s": None if lead is None else round(lead, 2)}))
    elig = ~touching & np.isfinite(dist)
    return preds, _score(preds, onsets, t, horizon, _chance(elig, onsets, t, horizon))


def _chance(eligible: np.ndarray, onsets: list[int], t: np.ndarray, horizon: float) -> float | None:
    """Precision a blind guess would get: share of eligible frames followed by an onset within the horizon."""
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
    return {"events": ps + pt, "speak": ss, "touch": st}
