"""Stage 3: signals -> baseline-relative scores and discrete events.

The single most important rule of behaviour reading is "compare the person with themselves".
So every signal is turned into a z-score against the person's own baseline window, and events
are only reported when they stand out from that baseline.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

CONTINUOUS = ["blink", "gaze_x", "gaze_y", "head_yaw", "head_pitch", "head_roll", "smile", "duchenne",
              "smile_asym", "brow_raise", "brow_inner", "brow_furrow", "lip_press", "lip_corner_down",
              "chin_raise", "nose_wrinkle", "lip_stretch", "eye_wide", "eye_squint", "jaw_open",
              "gesture_energy", "fidget", "shoulder_raise",
              # body and voice (fengine.body / fengine.voice); missing ones get a neutral baseline
              "lean", "torso_yaw", "shoulder_asym", "pitch_hz", "voice_db"]


@dataclass
class Event:
    kind: str
    t0: float
    t1: float
    strength: float = 0.0      # z-score or 0..1, see kind
    detail: dict = field(default_factory=dict)

    def as_dict(self):
        return {"kind": self.kind, "t0": round(self.t0, 2), "t1": round(self.t1, 2),
                "strength": round(float(self.strength), 2), **self.detail}


def runs(mask: np.ndarray):
    """Yield (start, end) index pairs of True runs (end exclusive)."""
    m = np.concatenate([[False], mask.astype(bool), [False]])
    d = np.diff(m.astype(int))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def smooth(x: np.ndarray, n: int) -> np.ndarray:
    if n <= 1:
        return x
    y = x.copy()
    ok = ~np.isnan(y)
    if ok.sum() < 2:
        return y
    y[~ok] = np.interp(np.where(~ok)[0], np.where(ok)[0], y[ok])
    k = np.ones(n) / n
    y = np.convolve(np.pad(y, (n // 2, n - 1 - n // 2), mode="edge"), k, mode="valid")
    y[~ok] = np.nan
    return y


@dataclass
class Baseline:
    t0: float
    t1: float
    med: dict
    mad: dict
    blink_rate: float

    def z(self, name: str, x: np.ndarray) -> np.ndarray:
        return (x - self.med[name]) / self.mad[name]


def fit_baseline(S: dict, t0: float | None = None, t1: float | None = None) -> Baseline:
    """Baseline window: given, or the first 25% of the clip (min 10 s)."""
    t = S["t"]
    if t0 is None:
        t0 = float(t[0])
    if t1 is None:
        t1 = float(t[0] + max(10.0, 0.25 * (t[-1] - t[0])))
    sel = (t >= t0) & (t <= t1)
    med, mad = {}, {}
    for n in CONTINUOUS:
        if n not in S:
            med[n], mad[n] = 0.0, 1.0
            continue
        x = S[n][sel]
        x = x[~np.isnan(x)]
        if len(x) < 5:
            med[n], mad[n] = 0.0, 1.0
            continue
        m = float(np.median(x))
        s = float(np.median(np.abs(x - m)) * 1.4826)
        # floor the spread so near-constant signals don't explode
        floor = {"head_yaw": 2.0, "head_pitch": 2.0, "head_roll": 1.5, "torso_yaw": 4.0,
                 "pitch_hz": 8.0, "voice_db": 2.0}.get(n, 0.03)
        med[n], mad[n] = m, max(s, floor)
    blinks = [e for e in detect_blinks(S) if t0 <= e.t0 <= t1]
    rate = len(blinks) / max(1e-6, (t1 - t0)) * 60
    return Baseline(t0, t1, med, mad, rate)


def detect_blinks(S: dict) -> list[Event]:
    b = S["blink"]
    t = S["t"]
    ev = []
    hi, lo = 0.45, 0.30
    on = False
    for i in range(len(b)):
        v = b[i]
        if np.isnan(v):
            continue
        if not on and v > hi:
            on, s = True, i
        elif on and v < lo:
            on = False
            dur = t[i] - t[s]
            if 0.04 <= dur <= 0.6:
                ev.append(Event("blink", float(t[s]), float(t[i]), float(np.nanmax(b[s:i + 1])),
                                {"dur_ms": int(dur * 1000)}))
    return ev


def blink_rate_series(S: dict, win: float = 10.0) -> np.ndarray:
    t = S["t"]
    bt = np.array([e.t0 for e in detect_blinks(S)])
    out = np.zeros(len(t))
    for i, ti in enumerate(t):
        lo, hi = ti - win / 2, ti + win / 2
        span = min(hi, t[-1]) - max(lo, t[0])
        out[i] = ((bt >= lo) & (bt < hi)).sum() / max(span, 1.0) * 60
    return out


def oscillations(x: np.ndarray, t: np.ndarray, min_amp: float, kind: str, max_period=0.9) -> list[Event]:
    """Nods (pitch) / shakes (yaw): >= 2 direction reversals with amplitude >= min_amp within 1.5 s."""
    xs = smooth(x, 3)
    ev = []
    ext = []  # local extrema
    for i in range(1, len(xs) - 1):
        if np.isnan(xs[i - 1:i + 2]).any():
            continue
        if (xs[i] - xs[i - 1]) * (xs[i + 1] - xs[i]) < 0:
            ext.append(i)
    i = 0
    while i < len(ext) - 2:
        a, b, c = ext[i], ext[i + 1], ext[i + 2]
        if (abs(xs[b] - xs[a]) >= min_amp and abs(xs[c] - xs[b]) >= min_amp
                and t[c] - t[a] <= 2 * max_period):
            j = i + 2
            while j + 1 < len(ext) and abs(xs[ext[j + 1]] - xs[ext[j]]) >= min_amp * 0.7 \
                    and t[ext[j + 1]] - t[ext[j]] <= max_period:
                j += 1
            amp = float(np.nanmax(xs[a:ext[j] + 1]) - np.nanmin(xs[a:ext[j] + 1]))
            ev.append(Event(kind, float(t[a]), float(t[ext[j]]), amp, {"swings": j - i}))
            i = j
        else:
            i += 1
    return ev


def detect_events(S: dict, base: Baseline, z_thr: float = 3.0, min_dur: float = 0.25) -> list[Event]:
    t = S["t"]
    fps = 1.0 / max(1e-6, float(np.median(np.diff(t)))) if len(t) > 1 else 30
    ev: list[Event] = []
    ev += detect_blinks(S)

    # expression / posture spikes vs baseline
    for n in ["smile", "duchenne", "smile_asym", "brow_raise", "brow_inner", "brow_furrow", "lip_press",
              "lip_corner_down", "chin_raise", "nose_wrinkle", "lip_stretch", "eye_wide", "eye_squint",
              "fidget", "shoulder_raise"]:
        z = smooth(base.z(n, S[n]), max(1, int(fps * 0.15)))
        # absolute floor so tiny blendshape wiggles are ignored
        absmin = {"fidget": 0.8, "shoulder_raise": -9.0}.get(n, 0.12)
        hot = (z > z_thr) & (S[n] > absmin)
        for a, b in runs(np.nan_to_num(hot)):
            if t[min(b, len(t) - 1)] - t[a] >= min_dur:
                ev.append(Event(n, float(t[a]), float(t[b - 1]), float(np.nanmax(z[a:b])),
                                {"peak": round(float(np.nanmax(S[n][a:b])), 2)}))

    # micro-expressions: very short (40-500 ms) expression flashes far above baseline
    for n in ["brow_furrow", "lip_corner_down", "nose_wrinkle", "smile_asym", "lip_stretch", "lip_press"]:
        z = base.z(n, S[n])
        hot = np.nan_to_num(z > z_thr + 1.5) & (S[n] > 0.2)
        for a, b in runs(hot):
            dur = t[b - 1] - t[a] + 1 / fps
            if 0.04 <= dur <= 0.5:
                ev.append(Event("micro_" + n, float(t[a]), float(t[b - 1]), float(np.nanmax(z[a:b])),
                                {"dur_ms": int(dur * 1000)}))

    # gaze aversion: eyes+head away from the person's usual direction for > 0.6 s
    gx = smooth(S["gaze_x"], 3) * 30 + S["head_yaw"]          # ~degrees, eyes scaled roughly
    gy = smooth(S["gaze_y"], 3) * 25 + S["head_pitch"]
    mx = base.med["gaze_x"] * 30 + base.med["head_yaw"]
    my = base.med["gaze_y"] * 25 + base.med["head_pitch"]
    off = np.hypot(gx - mx, gy - my)
    S["gaze_off"] = off
    for a, b in runs(np.nan_to_num(off > 14)):
        if t[b - 1] - t[a] >= 0.6:
            dx, dy = np.nanmean(gx[a:b] - mx), np.nanmean(gy[a:b] - my)
            direction = ("left" if dx > 0 else "right") if abs(dx) > abs(dy) else ("up" if dy > 0 else "down")
            ev.append(Event("gaze_away", float(t[a]), float(t[b - 1]), float(np.nanmax(off[a:b])),
                            {"direction": direction, "note": "subject's left/right"}))

    # head nods / shakes
    ev += oscillations(S["head_pitch"], t, 4.0, "nod")
    ev += oscillations(S["head_yaw"], t, 6.0, "head_shake")

    # self-touch episodes with face region
    touch = S["face_touch"] >= 1.0
    for a, b in runs(touch):
        if t[b - 1] - t[a] >= 0.2:
            regs = [r for r in S["_touch_region"][a:b] if r]
            reg = max(set(regs), key=regs.count) if regs else "face"
            ev.append(Event("face_touch", float(t[a]), float(t[b - 1]), 1.0, {"region": reg}))
    for a, b in runs(np.nan_to_num(S["arms_crossed"]) > 0.5):
        if t[b - 1] - t[a] >= 0.8:
            ev.append(Event("arms_crossed", float(t[a]), float(t[b - 1]), 1.0))

    # stillness (freeze): hands visible and almost not moving for > 2 s while speaking or not
    ge = smooth(S["gesture_energy"], int(fps * 0.5))
    for a, b in runs(np.nan_to_num(ge < 0.05) & (S["hands_visible"] > 0)):
        if t[b - 1] - t[a] >= 2.0:
            ev.append(Event("hands_still", float(t[a]), float(t[b - 1]), 0.0))
    for a, b in runs(np.nan_to_num(ge > max(0.8, base.med["gesture_energy"] + 3 * base.mad["gesture_energy"]))):
        if t[b - 1] - t[a] >= 0.3:
            ev.append(Event("gesture", float(t[a]), float(t[b - 1]), float(np.nanmax(ge[a:b]))))
    ev.sort(key=lambda e: e.t0)
    return ev


# which events count towards a "hotspot" (cluster of changes) - tension / load related
CLUSTER_KINDS = {"brow_furrow", "lip_press", "lip_corner_down", "chin_raise", "lip_stretch", "eye_squint",
                 "brow_inner", "smile_asym", "nose_wrinkle", "gaze_away", "face_touch", "head_shake",
                 "fidget", "shoulder_raise", "arms_crossed", "blink_burst", "speech_pause",
                 "lean_back", "body_turn", "posture_shift", "shoulder_shrug_one", "shrug", "palms_up",
                 "pitch_up", "voice_quieter", "answer_delay"}


def blink_bursts(S: dict, base: Baseline, win: float = 4.0) -> list[Event]:
    bl = detect_blinks(S)
    bt = np.array([e.t0 for e in bl])
    out = []
    if len(bt) == 0:
        return out
    exp = max(base.blink_rate, 6) / 60 * win
    i = 0
    while i < len(bt):
        n = ((bt >= bt[i]) & (bt < bt[i] + win)).sum()
        if n >= max(3, 2.2 * exp):
            j = i + n - 1
            out.append(Event("blink_burst", float(bt[i]), float(bt[j]), float(n / exp), {"count": int(n)}))
            i = j + 1
        else:
            i += 1
    return out


def hotspots(events: list[Event], win: float = 3.0, min_kinds: int = 3) -> list[Event]:
    """Moments where >= min_kinds different tension-related signals change within `win` seconds."""
    ev = sorted([e for e in events if e.kind.replace("micro_", "") in CLUSTER_KINDS], key=lambda e: e.t0)
    out = []
    i = 0
    while i < len(ev):
        grp = [e for e in ev if ev[i].t0 <= e.t0 <= ev[i].t0 + win]
        kinds = sorted({e.kind for e in grp})
        if len(kinds) >= min_kinds:
            t1 = max(e.t1 for e in grp)
            out.append(Event("hotspot", ev[i].t0, t1, float(len(kinds)), {"signals": kinds}))
            while i < len(ev) and ev[i].t0 <= t1:
                i += 1
        else:
            i += 1
    return out
