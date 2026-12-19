"""Stage 3: signals -> smart dual-state baseline-relative scores and discrete events.

Core principles:
1. Compare the person ONLY with themselves — and compare talking frames with their talking
   baseline, silent/listening frames with their listening baseline (prevents speech articulation
   from triggering fake 'lip_press' or 'worry brow' alerts).
2. Auto-pick the cleanest high-reliability baseline window instead of blindly taking [0, 25%].
3. Mask shot-cut zones across ALL detectors so camera edits never look like body language.
4. Fuse EAR + blendshapes + pitch guard for realistic blink rates, plus detect blink suppression
   and post-load blink release bursts.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

CONTINUOUS = [
    "blink", "ear", "gaze_x", "gaze_y", "eye_contact", "gaze_vel",
    "head_yaw", "head_pitch", "head_roll", "head_jitter",
    "smile", "duchenne", "smile_asym", "contempt_asym",
    "brow_raise", "brow_inner", "brow_furrow", "lip_press", "lip_suck",
    "lip_corner_down", "chin_raise", "nose_wrinkle", "lip_stretch",
    "eye_wide", "eye_squint", "jaw_open", "jaw_clench",
    "gesture_energy", "fidget", "shoulder_raise", "hand_openness",
    "lean", "torso_yaw", "ventral_fronting", "posture_expansion", "shoulder_asym",
    "pitch_hz", "voice_db", "voice_hnr", "face_redness",
]

# Signals strongly affected by ordinary speech articulation -> always use dual (talk/quiet) baseline
SPEECH_CONFOUNDED = {
    "lip_press", "lip_suck", "lip_corner_down", "chin_raise", "lip_stretch",
    "smile", "smile_asym", "contempt_asym", "brow_raise", "brow_inner",
    "jaw_open", "jaw_clench",
}

FLOORS = {
    "head_yaw": 2.0, "head_pitch": 2.0, "head_roll": 1.5, "head_jitter": 0.4,
    "torso_yaw": 4.0, "pitch_hz": 8.0, "voice_db": 2.0, "voice_hnr": 2.0,
    "gaze_vel": 15.0, "face_redness": 1.2, "ear": 0.02, "posture_expansion": 0.05,
}


@dataclass
class Event:
    kind: str
    t0: float
    t1: float
    strength: float = 0.0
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


def _cut_mask(S: dict, pad: float = 0.5) -> np.ndarray:
    t = S["t"]
    cut = S.get("_cut")
    if cut is None or not np.any(cut):
        return np.zeros(len(t), bool)
    out = np.zeros(len(t), bool)
    for i in np.where(cut)[0]:
        out |= (t >= t[i] - pad) & (t <= t[i] + pad)
    return out


@dataclass
class Baseline:
    t0: float
    t1: float
    med: dict
    mad: dict
    blink_rate: float
    med_talk: dict = field(default_factory=dict)
    mad_talk: dict = field(default_factory=dict)
    med_quiet: dict = field(default_factory=dict)
    mad_quiet: dict = field(default_factory=dict)
    auto_selected: bool = False

    def z(self, name: str, x: np.ndarray) -> np.ndarray:
        return (x - self.med.get(name, 0.0)) / self.mad.get(name, 1.0)

    def z_state(self, name: str, x: np.ndarray, speaking: np.ndarray | None = None) -> np.ndarray:
        """Compare talking frames against the talking baseline and silent frames against the quiet baseline."""
        if speaking is None or name not in SPEECH_CONFOUNDED:
            return self.z(name, x)
        mt, st = self.med_talk.get(name), self.mad_talk.get(name)
        mq, sq = self.med_quiet.get(name), self.mad_quiet.get(name)
        if mt is None or mq is None:
            return self.z(name, x)
        return np.where(speaking, (x - mt) / st, (x - mq) / sq)


def talking_mask(S: dict, win_s: float = 0.4) -> np.ndarray:
    """True where the lips move like speech (rolling mean of lip-gap speed above the clip's quiet level).
    Speech reshapes the mouth constantly, so mouth-based expression detectors must be stricter there."""
    t = S["t"]
    g = S.get("mouth_gap")
    if g is None or len(t) < 10:
        return np.zeros(len(t), bool)
    fps = 1.0 / float(np.median(np.diff(t)))
    g = g.copy()
    ok = np.isfinite(g)
    if ok.sum() < 10:
        return np.zeros(len(t), bool)
    g[~ok] = np.interp(np.where(~ok)[0], np.where(ok)[0], g[ok])
    act = smooth(np.abs(np.gradient(g)) * fps, max(3, int(win_s * fps)))
    lo, hi = np.percentile(act, 20), np.percentile(act, 90)
    return act > lo + 0.3 * (hi - lo)


def _auto_baseline_window(S: dict) -> tuple[float, float]:
    """Scan candidate windows and pick the cleanest frontal, low-cut, low-turbulence segment."""
    t = S["t"]
    dur = float(t[-1] - t[0])
    win = min(max(10.0, 0.25 * dur), 30.0, dur)
    if dur <= win * 1.15:
        return float(t[0]), float(t[0] + win)

    pres = S.get("face_present", np.ones(len(t))) > 0
    yaw = np.abs(np.nan_to_num(S.get("head_yaw", np.zeros(len(t))), nan=90.0))
    cuts = S.get("_cut", np.zeros(len(t), bool))
    # Prefer earlier windows slightly (conventional baseline) while rejecting low-quality / cut-heavy intros
    best_score = -1e9
    best_win = (float(t[0]), float(t[0] + win))
    step = max(2.0, win * 0.25)
    t_cur = float(t[0])
    while t_cur + win <= float(t[-1]) + 0.1:
        sel = (t >= t_cur) & (t <= t_cur + win)
        if sel.sum() >= 10:
            p_share = float(pres[sel].mean())
            f_share = float((yaw[sel] < 25.0).mean())
            cut_pen = float(cuts[sel].sum()) * 0.35
            # Slight preference for first half of clip (0..0.25 bonus)
            early_bonus = 0.20 * (1.0 - (t_cur - t[0]) / max(1e-6, dur))
            # Penalize extreme jaw/brow turbulence
            brow_std = float(np.nanstd(S["brow_furrow"][sel])) if "brow_furrow" in S and np.isfinite(S["brow_furrow"][sel]).any() else 0.0
            score = 1.5 * p_share + 1.0 * f_share - cut_pen - 0.8 * brow_std + early_bonus
            if score > best_score:
                best_score = score
                best_win = (t_cur, min(float(t[-1]), t_cur + win))
        t_cur += step
    return best_win


def _fit_med_mad(x: np.ndarray, name: str) -> tuple[float, float] | None:
    x = x[~np.isnan(x)]
    if len(x) < 5:
        return None
    m = float(np.median(x))
    s = float(np.median(np.abs(x - m)) * 1.4826)
    floor = FLOORS.get(name, 0.03)
    return m, max(s, floor)


def fit_baseline(S: dict, t0: float | None = None, t1: float | None = None,
                 speaking: np.ndarray | None = None) -> Baseline:
    """Baseline window: explicit [t0, t1], or auto-selected cleanest frontal window."""
    t = S["t"]
    auto = False
    if t0 is None or t1 is None:
        a0, a1 = _auto_baseline_window(S)
        t0 = a0 if t0 is None else t0
        t1 = a1 if t1 is None else t1
        auto = True
    sel = (t >= t0) & (t <= t1)
    med, mad = {}, {}
    med_talk, mad_talk, med_quiet, mad_quiet = {}, {}, {}, {}

    for n in CONTINUOUS:
        if n not in S:
            med[n], mad[n] = 0.0, 1.0
            continue
        mm = _fit_med_mad(S[n][sel], n)
        if mm is None:
            med[n], mad[n] = 0.0, 1.0
        else:
            med[n], mad[n] = mm
        # Dual talk/quiet baseline across the whole clip if baseline window lacks one state
        if speaking is not None and n in SPEECH_CONFOUNDED:
            mm_t = _fit_med_mad(S[n][sel & speaking], n) or _fit_med_mad(S[n][speaking], n)
            mm_q = _fit_med_mad(S[n][sel & ~speaking], n) or _fit_med_mad(S[n][~speaking], n)
            if mm_t is not None and mm_q is not None:
                med_talk[n], mad_talk[n] = mm_t
                med_quiet[n], mad_quiet[n] = mm_q

    blinks = [e for e in detect_blinks(S) if t0 <= e.t0 <= t1 and e.kind == "blink"]
    rate = len(blinks) / max(1e-6, (t1 - t0)) * 60
    return Baseline(t0, t1, med, mad, rate, med_talk, mad_talk, med_quiet, mad_quiet, auto_selected=auto)


def detect_blinks(S: dict) -> list[Event]:
    """Blink detector fusing MediaPipe blink blendshape + geometric EAR drop + pitch/cut guards.

    Prevents looking down / smiling squint from causing false 70/min blink counts, and separates
    normal blinks (50-380 ms) from prolonged visual-blocking closures (380-1500 ms).
    """
    b = S["blink"]
    t = S["t"]
    N = len(b)
    if N < 3:
        return []
    cut_z = _cut_mask(S, pad=0.25)

    # Personal open-eye baseline EAR (if available and realistic)
    ear = S.get("ear")
    has_ear = ear is not None and np.isfinite(ear).sum() > 15 and float(np.nanmedian(ear)) > 0.12
    ear_med = float(np.nanmedian(ear[np.isfinite(ear)])) if has_ear else 0.0

    # Downward gaze/head-pitch guard: looking down lowers upper eyelid passively (high blendshape, slow)
    pitch = np.nan_to_num(S.get("head_pitch", np.zeros(N)), nan=0.0)
    gy = np.nan_to_num(S.get("gaze_y", np.zeros(N)), nan=0.0)
    look_down = (pitch < -18.0) | (gy < -0.55)

    # Adaptive baseline-aware threshold for blink blendshape (some subjects rest at 0.15-0.25)
    b_ok = b[np.isfinite(b) & ~look_down]
    b_rest = float(np.percentile(b_ok, 30)) if len(b_ok) > 10 else 0.05
    hi = max(0.50, min(0.75, b_rest + 0.35))
    lo = max(0.28, b_rest + 0.16)

    ev: list[Event] = []
    on = False
    s = 0
    for i in range(N):
        v = b[i]
        if np.isnan(v) or cut_z[i]:
            on = False
            continue
        if not on and v > hi:
            on, s = True, i
        elif on and v < lo:
            on = False
            dur = float(t[i] - t[s])
            # Reject if entire episode was passive downward gaze without sharp peak
            seg_b = b[s:i + 1]
            peak_b = float(np.nanmax(seg_b))
            if look_down[s:i + 1].all() and peak_b < 0.72:
                continue
            # If EAR is available, require either clear EAR dip (< 78% of open EAR) or strong blink peak (> 0.72)
            if has_ear:
                seg_ear = ear[s:i + 1]
                if np.isfinite(seg_ear).any():
                    min_ear = float(np.nanmin(seg_ear))
                    if min_ear > 0.80 * ear_med and peak_b < 0.75:
                        continue
            if 0.04 <= dur <= 0.38:
                ev.append(Event("blink", float(t[s]), float(t[i]), peak_b, {"dur_ms": int(dur * 1000)}))
            elif 0.38 < dur <= 1.50:
                ev.append(Event("visual_block", float(t[s]), float(t[i]), peak_b,
                                {"dur_ms": int(dur * 1000), "note": "prolonged eyelid closure"}))
    return ev


def blink_rate_series(S: dict, win: float = 10.0) -> np.ndarray:
    t = S["t"]
    bt = np.array([e.t0 for e in detect_blinks(S) if e.kind == "blink"])
    out = np.zeros(len(t))
    for i, ti in enumerate(t):
        lo, hi = ti - win / 2, ti + win / 2
        span = min(hi, t[-1]) - max(lo, t[0])
        out[i] = ((bt >= lo) & (bt < hi)).sum() / max(span, 1.0) * 60
    return out


def blink_bursts(S: dict, base: Baseline, win: float = 4.0) -> list[Event]:
    """Detect blink bursts, prolonged blink suppression (freeze), and suppression->burst cognitive load release."""
    bl = [e for e in detect_blinks(S) if e.kind == "blink"]
    bt = np.array([e.t0 for e in bl])
    out: list[Event] = []
    if len(bt) < 2:
        return out

    # 1) Blink bursts
    exp = max(base.blink_rate, 6.0) / 60.0 * win
    bursts: list[Event] = []
    i = 0
    while i < len(bt):
        n = int(((bt >= bt[i]) & (bt < bt[i] + win)).sum())
        if n >= max(3, 2.0 * exp):
            j = i + n - 1
            e = Event("blink_burst", float(bt[i]), float(bt[j]), float(n / exp), {"count": n})
            bursts.append(e)
            out.append(e)
            i = j + 1
        else:
            i += 1

    # 2) Blink suppression (unusually long blink-free stretch while face is steadily visible)
    ibis = np.diff(bt)
    med_ibi = float(np.median(ibis)) if len(ibis) >= 3 else (60.0 / max(base.blink_rate, 12.0))
    sup_thr = max(6.0, 2.6 * med_ibi)
    t = S["t"]
    pres = S.get("face_present", np.ones(len(t))) > 0
    for a, b in zip(bt[:-1], bt[1:]):
        gap = float(b - a)
        if gap >= sup_thr:
            sel = (t >= a) & (t <= b)
            if sel.any() and float(pres[sel].mean()) >= 0.85:
                out.append(Event("blink_suppression", float(a), float(b), round(gap / med_ibi, 2),
                                 {"dur_s": round(gap, 1)}))
                # Check if immediately followed by a blink burst (classic cognitive-load release!)
                rel = [bu for bu in bursts if 0.0 <= bu.t0 - b <= 2.5]
                if rel:
                    out.append(Event("blink_load_release", float(a), float(rel[0].t1),
                                     round(gap / med_ibi, 2),
                                     {"suppression_s": round(gap, 1), "burst_count": rel[0].detail["count"]}))
    return out


def oscillations(x: np.ndarray, t: np.ndarray, min_amp: float, kind: str,
                 max_period: float = 0.9, cut_mask: np.ndarray | None = None) -> list[Event]:
    """Nods (pitch) / shakes (yaw): >= 2 direction reversals with amplitude >= min_amp within 2*max_period."""
    xs = smooth(x, 3)
    if cut_mask is not None:
        xs = xs.copy()
        xs[cut_mask] = np.nan
    ev = []
    ext = []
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


def detect_events(S: dict, base: Baseline, z_thr: float = 3.0, min_dur: float = 0.25,
                  speaking: np.ndarray | None = None) -> list[Event]:
    t = S["t"]
    fps = 1.0 / max(1e-6, float(np.median(np.diff(t)))) if len(t) > 1 else 30.0
    cut_z = _cut_mask(S, pad=0.45)
    ev: list[Event] = []
    ev += detect_blinks(S)

    # expression / posture spikes vs dual-state baseline
    for n in ["smile", "duchenne", "smile_asym", "contempt_asym", "brow_raise", "brow_inner",
              "brow_furrow", "lip_press", "lip_suck", "lip_corner_down", "chin_raise", "nose_wrinkle",
              "lip_stretch", "jaw_clench", "eye_wide", "eye_squint", "fidget", "shoulder_raise"]:
        if n not in S:
            continue
        z = smooth(base.z_state(n, S[n], speaking), max(1, int(fps * 0.15)))
        z[cut_z] = np.nan
        absmin = {"fidget": 0.8, "shoulder_raise": -9.0, "contempt_asym": 0.16,
                  "brow_inner": 0.18, "jaw_clench": 0.18}.get(n, 0.12)
        hot = (z > z_thr) & (S[n] > absmin)
        if n == "jaw_clench" and speaking is not None:
            hot = hot & ~speaking
        for a, b in runs(np.nan_to_num(hot)):
            if t[min(b, len(t) - 1)] - t[a] >= min_dur:
                ev.append(Event(n, float(t[a]), float(t[b - 1]), float(np.nanmax(z[a:b])),
                                {"peak": round(float(np.nanmax(S[n][a:b])), 2)}))

    # eyebrow flash: rapid bilateral AU1+2 greeting/recognition/interest flash (0.10-0.42 s)
    if "brow_raise" in S:
        zb = base.z_state("brow_raise", S["brow_raise"], speaking)
        zb = zb.copy()
        zb[cut_z] = np.nan
        hot_fl = np.nan_to_num(zb > max(2.8, z_thr)) & (S["brow_raise"] > 0.25)
        for a, b in runs(hot_fl):
            dur = float(t[b - 1] - t[a] + 1.0 / fps)
            if 0.10 <= dur <= 0.42:
                ev.append(Event("eyebrow_flash", float(t[a]), float(t[b - 1]), float(np.nanmax(zb[a:b])),
                                {"dur_ms": int(dur * 1000)}))

    # micro-expressions: very short (40-500 ms) expression flashes far above dual-state baseline
    for n in ["brow_furrow", "lip_corner_down", "nose_wrinkle", "contempt_asym", "lip_stretch", "lip_press"]:
        if n not in S:
            continue
        z = base.z_state(n, S[n], speaking).copy()
        z[cut_z] = np.nan
        hot = np.nan_to_num(z > z_thr + 1.5) & (S[n] > 0.22)
        for a, b in runs(hot):
            dur = float(t[b - 1] - t[a] + 1.0 / fps)
            if 0.04 <= dur <= 0.5:
                ev.append(Event("micro_" + n, float(t[a]), float(t[b - 1]), float(np.nanmax(z[a:b])),
                                {"dur_ms": int(dur * 1000)}))

    # upper-vs-lower face incongruence ("social mask" / forced smile: smiling while brow furrowed or eyes uninvolved+tense)
    if "smile" in S and "brow_furrow" in S:
        cheek = S.get("cheek_raise", np.ones_like(S["smile"]))
        lpress = S.get("lip_press", np.zeros_like(S["smile"]))
        mask_expr = (S["smile"] > 0.35) & ((S["brow_furrow"] > 0.25) | ((cheek < 0.08) & (lpress > 0.22)))
        mask_expr = np.nan_to_num(mask_expr) & ~cut_z
        for a, b in runs(mask_expr):
            if t[b - 1] - t[a] >= 0.45:
                ev.append(Event("upper_lower_mismatch", float(t[a]), float(t[b - 1]),
                                float(np.nanmax(S["smile"][a:b])),
                                {"note": "smile paired with upper-face tension"}))

    # abrupt smile drop ("off-switch smile"): a smile HELD for >= 0.5 s snaps off within <= 0.25 s and
    # stays off for >= 0.5 s. Speech makes the smile value flicker constantly, so flickers are ignored.
    if "smile" in S:
        sm = smooth(S["smile"].copy(), max(2, int(round(fps * 0.08))))
        sm[cut_z] = np.nan
        k_drop = max(2, int(round(fps * 0.25)))
        k_hold = max(3, int(round(fps * 0.5)))
        last_t = -9.0
        for i in range(k_hold, len(t) - k_drop - k_hold):
            pre = sm[i - k_hold:i + 1]
            post = sm[i + k_drop:i + k_drop + k_hold]
            if np.isnan(pre).any() or np.isnan(post).any():
                continue
            held, after = float(np.min(pre)), float(np.max(post))
            if held > 0.38 and after < held * 0.45 and held - after > 0.26 and t[i] - last_t > 1.5:
                ev.append(Event("abrupt_smile_drop", float(t[i]), float(t[i + k_drop]), round(held - after, 2),
                                {"note": "held smile snapped off (<=0.25 s) and stayed off"}))
                last_t = float(t[i])

    # appeasement / nervous smile: non-Duchenne smile right after brow furrow or lip press
    if "smile" in S and "brow_furrow" in S:
        cheek = S.get("cheek_raise", np.ones_like(S["smile"]))
        tense_times = [e.t1 for e in ev if e.kind in ("brow_furrow", "lip_press", "lip_suck")]
        non_duch = (S["smile"] > 0.32) & (cheek < 0.14) & ~cut_z
        for a, b in runs(np.nan_to_num(non_duch)):
            if t[b - 1] - t[a] >= 0.4 and any(0.0 <= t[a] - tt <= 2.0 for tt in tense_times):
                ev.append(Event("appeasement_smile", float(t[a]), float(t[b - 1]),
                                round(float(np.nanmax(S["smile"][a:b])), 2),
                                {"note": "non-Duchenne smile immediately following tension cue"}))

    # gaze aversion: iris+head away from person's usual direction for > 0.6 s
    gx = smooth(S["gaze_x"], 3) * 28.0 + S["head_yaw"]
    gy = smooth(S["gaze_y"], 3) * 22.0 + S["head_pitch"]
    mx = base.med["gaze_x"] * 28.0 + base.med["head_yaw"]
    my = base.med["gaze_y"] * 22.0 + base.med["head_pitch"]
    off = np.hypot(gx - mx, gy - my)
    S["gaze_off"] = off
    off_c = off.copy()
    off_c[cut_z] = np.nan
    for a, b in runs(np.nan_to_num(off_c > 14.0)):
        if t[b - 1] - t[a] >= 0.6:
            dx, dy = np.nanmean(gx[a:b] - mx), np.nanmean(gy[a:b] - my)
            direction = ("left" if dx > 0 else "right") if abs(dx) > abs(dy) else ("up" if dy > 0 else "down")
            ev.append(Event("gaze_away", float(t[a]), float(t[b - 1]), float(np.nanmax(off_c[a:b])),
                            {"direction": direction, "note": "subject's left/right"}))

    # rapid eye-darting / saccade burst (high gaze velocity spikes >= 3 times within 2.5 s)
    if "gaze_vel" in S:
        gv = S["gaze_vel"].copy()
        gv[cut_z] = np.nan
        dart_t = [float(t[a]) for a, b in runs(np.nan_to_num(gv) > 95.0) if (b - a) >= 1]
        i = 0
        while i < len(dart_t):
            j = i
            while j + 1 < len(dart_t) and dart_t[j + 1] - dart_t[i] <= 2.5:
                j += 1
            if j - i + 1 >= 3:
                ev.append(Event("gaze_dart_burst", dart_t[i], dart_t[j], float(j - i + 1),
                                {"darts": j - i + 1}))
                i = j + 1
            else:
                i += 1

    # head nods / shakes (cut-guarded) + rapid low-amplitude appeasement nodding
    nods = oscillations(S["head_pitch"], t, 4.0, "nod", cut_mask=cut_z)
    ev += nods
    fast_nods = oscillations(S["head_pitch"], t, 2.0, "rapid_nod_appease", max_period=0.40, cut_mask=cut_z)
    for fn in fast_nods:
        if fn.detail.get("swings", 0) >= 3 and fn.strength < 8.0:
            ev.append(fn)
    ev += oscillations(S["head_yaw"], t, 6.0, "head_shake", cut_mask=cut_z)

    # self-touch episodes with face/neck region
    touch = S["face_touch"] >= 1.0
    for a, b in runs(touch):
        if t[b - 1] - t[a] >= 0.2:
            regs = [r for r in S["_touch_region"][a:b] if r]
            reg = max(set(regs), key=regs.count) if regs else "face"
            ev.append(Event("face_touch", float(t[a]), float(t[b - 1]), 1.0, {"region": reg}))
    for a, b in runs(np.nan_to_num(S["arms_crossed"]) > 0.5):
        if t[b - 1] - t[a] >= 0.8:
            ev.append(Event("arms_crossed", float(t[a]), float(t[b - 1]), 1.0))

    # stillness (freeze) & energetic gestures
    ge = smooth(S["gesture_energy"], max(1, int(fps * 0.5)))
    for a, b in runs(np.nan_to_num(ge < 0.05) & (S["hands_visible"] > 0)):
        if t[b - 1] - t[a] >= 2.0:
            ev.append(Event("hands_still", float(t[a]), float(t[b - 1]), 0.0))
    for a, b in runs(np.nan_to_num(ge > max(0.8, base.med["gesture_energy"] + 3 * base.mad["gesture_energy"]))):
        if t[b - 1] - t[a] >= 0.3:
            ev.append(Event("gesture", float(t[a]), float(t[b - 1]), float(np.nanmax(ge[a:b]))))
    ev.sort(key=lambda e: e.t0)
    return ev


_AFFIRM_RE = re.compile(r"\b(yes|yeah|yep|sure|definitely|absolutely|certainly|correct|exactly|true|да|конечно|точно|верно|абсолютно|безусловно)\b", re.I)
_NEGATE_RE = re.compile(r"\b(no|nope|never|nothing|nobody|nowhere|not at all|нет|никогда|ничего|никого|вовсе нет)\b", re.I)


def detect_verbal_nonverbal_mismatches(events: list[Event], transcript: list | None) -> list[Event]:
    """Flag head shakes during explicit verbal affirmations or nods during explicit negations."""
    if not transcript:
        return []
    out: list[Event] = []
    words = [w for seg in transcript for w in seg.get("words", [])]
    if not words:
        return []
    for e in events:
        if e.kind not in ("head_shake", "nod"):
            continue
        seg_w = [w["w"] for w in words if e.t0 - 0.35 <= w["t0"] <= e.t1 + 0.35]
        phrase = " ".join(seg_w)
        if not phrase:
            continue
        if e.kind == "head_shake" and _AFFIRM_RE.search(phrase) and not _NEGATE_RE.search(phrase):
            out.append(Event("verbal_mismatch", e.t0, e.t1, e.strength,
                             {"cue": "head_shake while affirming", "words": phrase[:80]}))
        elif e.kind == "nod" and _NEGATE_RE.search(phrase) and not _AFFIRM_RE.search(phrase):
            out.append(Event("verbal_mismatch", e.t0, e.t1, e.strength,
                             {"cue": "nod while negating", "words": phrase[:80]}))
    return out


# which events count towards a "hotspot" (cluster of tension / cognitive-load / incongruence changes)
CLUSTER_KINDS = {
    "brow_furrow", "lip_press", "lip_suck", "lip_corner_down", "chin_raise", "lip_stretch",
    "jaw_clench", "eye_squint", "brow_inner", "smile_asym", "contempt_asym", "nose_wrinkle",
    "au10_disgust_lip", "au21_platysma", "au23_lip_tighten", "au36_tongue_cheek", "au38_nostril_flare",
    "brow_unilateral", "prolonged_apex_smile",
    "upper_lower_mismatch", "verbal_mismatch", "abrupt_smile_drop", "appeasement_smile",
    "gaze_away", "gaze_dart_burst", "visual_block", "eyelid_flutter", "sclera_exposure",
    "pupil_dilation", "ocular_wetness_rise",
    "face_touch", "pacifying_neck", "hand_clasp_wring", "illustrator_drop",
    "fist_clench", "finger_point", "hand_tremor", "object_barrier", "object_adaptor",
    "body_torque", "leg_crossed", "ankle_lock", "foot_bounce", "hesitation_step", "weight_shift",
    "proxemic_retreat", "competitive_interruption",
    "head_shake", "rapid_nod_appease", "fidget", "shoulder_raise", "arms_crossed",
    "blink_burst", "blink_suppression", "blink_load_release",
    "speech_pause", "answer_delay", "filler_burst",
    "lean_back", "micro_recoil", "body_turn", "posture_shift", "posture_collapse",
    "chin_tuck", "postural_freeze", "shoulder_shrug_one", "shrug", "palms_up",
    "pitch_up", "voice_quieter", "voice_strain", "vocal_fry", "vocal_tremor", "trailing_off",
    "throat_clear_or_click", "uptalk", "speech_slower", "speech_faster",
    "linguistic_distancing", "convincing_marker", "non_contracted_denial", "question_echoing",
    "sentiment_modality_clash",
    "pre_speech_inhale", "deep_breath_sigh", "breath_hold", "facial_flush", "facial_pallor",
    "laryngeal_swallow", "perspiration_sheen",
}


def hotspots(events: list[Event], win: float = 3.0, min_kinds: int = 3) -> list[Event]:
    """Moments where >= min_kinds different tension/load signals change within `win` seconds."""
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
