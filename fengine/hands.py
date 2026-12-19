"""What the hands and fingers are doing, with a focus on phones.

Outputs per hand: grip state, and finger actions on a phone screen:
  tap, double_tap, long_press, scroll (vertical), swipe (horizontal), pinch / spread, typing bursts.
Positions are reported in phone-screen coordinates (u = 0 left .. 1 right, v = 0 top .. 1 bottom)
when the phone is detected, so a model can say "typing on the keyboard area" or "scrolling a feed".

We deliberately stop at the action level (no key-by-key reconstruction of typed text).
"""
from __future__ import annotations

import numpy as np

from .events import Event, runs, smooth

THUMB_TIP, INDEX_TIP, MIDDLE_TIP = 4, 8, 12
WRIST, INDEX_MCP, MIDDLE_MCP, PINKY_MCP = 0, 5, 9, 17


def _hand_size(h: np.ndarray) -> np.ndarray:
    return np.linalg.norm(h[:, WRIST, :2] - h[:, MIDDLE_MCP, :2], axis=1)


def _finger_curl(h: np.ndarray) -> np.ndarray:
    """0 = open hand, 1 = fist. Mean tip-to-wrist distance of 4 fingers relative to hand size."""
    hs = _hand_size(h)
    tips = h[:, [8, 12, 16, 20], :2]
    dd = np.linalg.norm(tips - h[:, None, WRIST, :2], axis=2).mean(1) / (hs + 1e-6)
    return np.clip((2.0 - dd) / 1.0, 0, 1)


def phone_box_for_hand(h: np.ndarray, ph: np.ndarray) -> np.ndarray:
    """Phone box per frame: detector box if it overlaps the hand, else an estimate from the grip."""
    N = len(h)
    out = np.full((N, 4), np.nan)
    hs = _hand_size(h)
    for i in range(N):
        if np.isnan(h[i, 0, 0]):
            continue
        xs, ys = h[i, :, 0], h[i, :, 1]
        if not np.isnan(ph[i, 0]):
            x0, y0, x1, y1 = ph[i, :4]
            pad = 0.6 * hs[i]
            if x0 - pad < xs.mean() < x1 + pad and y0 - pad < ys.mean() < y1 + pad:
                out[i] = ph[i, :4]
    return out


def to_screen(p: np.ndarray, box: np.ndarray) -> np.ndarray:
    u = (p[:, 0] - box[:, 0]) / (box[:, 2] - box[:, 0])
    v = (p[:, 1] - box[:, 1]) / (box[:, 3] - box[:, 1])
    return np.stack([u, v], 1)


def finger_actions(S: dict, side: int, finger: int | None = None) -> list[Event]:
    """Detect taps / scrolls / swipes / pinches for one hand (0 = subject's left, 1 = right).

    The working finger is the one that moves most relative to the hand (thumb when one-handed,
    index finger when the other hand holds the phone)."""
    t = S["t"]
    H = S["_hands"][:, side]
    N = len(t)
    if np.isnan(H[:, 0, 0]).mean() > 0.9:
        return []
    fps = 1.0 / float(np.median(np.diff(t)))
    hs = smooth(_hand_size(H), int(fps * 0.3))
    if finger is None:
        rel = {f: np.nanstd(H[:, f, :2] - H[:, WRIST, :2]) for f in (THUMB_TIP, INDEX_TIP)}
        finger = max(rel, key=rel.get)
    tip = H[:, finger, :2].copy()
    # motion of the fingertip relative to the palm (removes hand/camera drift)
    palm = H[:, [WRIST, INDEX_MCP, PINKY_MCP], :2].mean(1)
    rel = (tip - palm) / hs[:, None]
    rel = np.stack([smooth(rel[:, 0], 2), smooth(rel[:, 1], 2)], 1)
    vel = np.linalg.norm(np.gradient(rel, axis=0), axis=1) * fps            # hand-sizes per second
    # tip depth relative to its knuckle: a tap pushes the tip toward the screen
    z = (H[:, finger, 2] - H[:, finger - 2, 2]) / hs
    z = smooth(z, 2)
    box = phone_box_for_hand(H, S["_phone"])
    uv = to_screen(H[:, finger, :2], box)
    ev: list[Event] = []

    # --- strokes: sustained directional motion = scroll / swipe ---
    moving = np.nan_to_num(vel) > 1.2
    for a, b in runs(moving):
        if b - a < 3:
            continue
        d = rel[b - 1] - rel[a]
        dist = float(np.linalg.norm(d))
        dur = t[b - 1] - t[a]
        if dist > 0.35 and dur < 0.8:
            kind = "scroll" if abs(d[1]) > abs(d[0]) else "swipe"
            direction = ("up" if d[1] < 0 else "down") if kind == "scroll" else ("left" if d[0] < 0 else "right")
            ev.append(Event(kind, float(t[a]), float(t[b - 1]), dist,
                            {"direction": direction, "finger": "thumb" if finger == THUMB_TIP else "index",
                             "hand": "left" if side == 0 else "right",
                             "screen_uv": _uv(uv, a, b)}))
    stroke_mask = np.zeros(N, bool)
    for e in ev:
        stroke_mask |= (t >= e.t0 - 0.05) & (t <= e.t1 + 0.05)

    # --- taps: short press (z dip or small down-up movement) between still moments ---
    zz = np.nan_to_num(z - smooth(z, int(fps * 0.8)))
    yy = np.nan_to_num(rel[:, 1] - smooth(rel[:, 1], int(fps * 0.8)))
    press = -zz * 0.8 + yy * 0.6        # finger goes into the screen and slightly down
    thr = max(0.04, np.percentile(np.abs(press), 85))
    i = 1
    taps = []
    while i < N - 1:
        if press[i] > thr and press[i] >= press[i - 1] and press[i] >= press[i + 1] and not stroke_mask[i]:
            # extent of the press
            a = i
            while a > 0 and press[a - 1] > thr * 0.4:
                a -= 1
            b = i
            while b < N - 1 and press[b + 1] > thr * 0.4:
                b += 1
            dur = t[b] - t[a]
            if dur <= 0.35:
                taps.append((a, b, i))
            elif dur >= 0.5 and np.nanmax(vel[a:b + 1]) < 1.0:
                ev.append(Event("long_press", float(t[a]), float(t[b]), float(press[i]),
                                {"hand": "left" if side == 0 else "right", "screen_uv": _uv(uv, a, b + 1)}))
            i = b + 1
        else:
            i += 1
    k = 0
    while k < len(taps):
        a, b, pk = taps[k]
        if k + 1 < len(taps) and t[taps[k + 1][2]] - t[pk] < 0.3:
            ev.append(Event("double_tap", float(t[a]), float(t[taps[k + 1][1]]), float(press[pk]),
                            {"hand": "left" if side == 0 else "right", "screen_uv": _uv(uv, a, b + 1)}))
            k += 2
            continue
        ev.append(Event("tap", float(t[a]), float(t[b]), float(press[pk]),
                        {"hand": "left" if side == 0 else "right",
                         "finger": "thumb" if finger == THUMB_TIP else "index", "screen_uv": _uv(uv, a, b + 1)}))
        k += 1

    # --- pinch / spread: thumb-index distance changes fast while both are near the screen ---
    pinch = np.linalg.norm(H[:, THUMB_TIP, :2] - H[:, INDEX_TIP, :2], axis=1) / hs
    pv = np.gradient(smooth(pinch, 3)) * fps
    for a, b in runs(np.nan_to_num(np.abs(pv)) > 1.5):
        if b - a >= 3:
            change = float(pinch[min(b, N - 1)] - pinch[a])
            if abs(change) > 0.35:
                ev.append(Event("pinch" if change < 0 else "spread", float(t[a]), float(t[b - 1]), abs(change),
                                {"hand": "left" if side == 0 else "right"}))
    ev.sort(key=lambda e: e.t0)
    return ev


def _uv(uv, a, b):
    seg = uv[a:b]
    seg = seg[~np.isnan(seg).any(1)]
    if not len(seg):
        return None
    return [round(float(np.clip(seg[:, 0].mean(), -0.2, 1.2)), 2), round(float(np.clip(seg[:, 1].mean(), -0.2, 1.2)), 2)]


def typing_bursts(actions: list[Event], min_taps=4, max_gap=0.7) -> list[Event]:
    """Groups of quick taps, mostly in the lower part of the screen, = typing."""
    taps = sorted([e for e in actions if e.kind in ("tap", "double_tap")], key=lambda e: e.t0)
    out, grp = [], []

    def flush():
        if len(grp) >= min_taps:
            uvs = [e.detail.get("screen_uv") for e in grp if e.detail.get("screen_uv")]
            low = np.mean([u[1] > 0.55 for u in uvs]) if uvs else None
            hands = sorted({e.detail.get("hand") for e in grp})
            out.append(Event("typing", grp[0].t0, grp[-1].t1, float(len(grp)),
                             {"taps": len(grp), "taps_per_s": round(len(grp) / max(0.1, grp[-1].t1 - grp[0].t0), 1),
                              "keyboard_zone_share": None if low is None else round(float(low), 2),
                              "hands": hands, "two_thumbs": len(hands) == 2}))

    for e in taps:
        if grp and e.t0 - grp[-1].t1 > max_gap:
            flush()
            grp = []
        grp.append(e)
    flush()
    return out


def hand_states(S: dict) -> dict:
    """Per-frame coarse hand state for each hand: 'none', 'rest', 'gesture', 'phone', 'face', 'fist'."""
    t = S["t"]
    out = {}
    for side, nm in ((0, "left"), (1, "right")):
        H = S["_hands"][:, side]
        st = np.array(["none"] * len(t), dtype=object)
        vis = ~np.isnan(H[:, 0, 0])
        curl = _finger_curl(H)
        box = phone_box_for_hand(H, S["_phone"])
        spd = S[f"hand_{'l' if side == 0 else 'r'}_speed"]
        st[vis] = "rest"
        st[vis & (np.nan_to_num(spd) > 0.6)] = "gesture"
        st[vis & (curl > 0.8)] = "fist"
        st[~np.isnan(box[:, 0])] = "phone"
        out[nm] = st
    return out


def phone_summary(S: dict) -> dict:
    acts = finger_actions(S, 0) + finger_actions(S, 1)
    scr = screen_actions(S)
    # landmark path is more precise; fall back to the screen-motion path where it saw little
    covered = np.zeros(len(S["t"]), bool)
    for e in acts:
        covered |= (S["t"] >= e.t0 - 0.5) & (S["t"] <= e.t1 + 0.5)
    for e in scr:
        i = int(np.searchsorted(S["t"], e.t0))
        if i >= len(covered) or not covered[i]:
            acts.append(e)
    acts.sort(key=lambda e: e.t0)
    # finger motion away from any phone is gesturing, not phone use: keep actions with a phone seen
    # within 1.5 s (the screen-motion path already needs a phone box)
    # (a phone must be in view for a fair part of the surrounding 3 s, and for >= 2% of the clip,
    # so a one-frame false detection does not turn gestures into "taps")
    seen = (S["phone_visible"] > 0).astype(float)
    tt = S["t"]
    if seen.mean() < 0.02:
        acts = []
    else:
        acts = [e for e in acts if seen[(tt >= e.t0 - 1.5) & (tt <= e.t1 + 1.5)].mean() >= 0.3]
    typing = typing_bursts([e for e in acts if e.kind != "typing"]) + [e for e in acts if e.kind == "typing"]
    acts = [e for e in acts if e.kind != "typing"]
    t = S["t"]
    looking_down = np.nan_to_num(S.get("head_pitch", np.zeros(len(t)))) < -10
    phone = S["phone_visible"] > 0
    states = hand_states(S)
    return {
        "actions": acts,
        "typing": typing,
        "phone_visible_share": round(float(phone.mean()), 3),
        "looking_at_phone_share": round(float((phone & looking_down).mean()), 3),
        "hand_states": states,
    }


# ---------------------------------------------------------------------------------------------
# Screen-motion path: works when finger landmarks fail (close-ups, partial hands, motion blur).
def screen_activity(S: dict) -> dict:
    """From optical flow inside the phone box: finger activity (motion that is not the whole
    screen moving), split into lower half (keyboard zone) and upper half."""
    F = S.get("_phone_flow")
    t = S["t"]
    N = len(t)
    if F is None or np.isnan(F).all():
        z = np.zeros(N)
        return {"bottom": z, "top": z, "content": z}
    V = F[:, :, :, :2].reshape(N, -1, 2)
    M = F[:, :, :, 2]
    rows = M.shape[1]
    import warnings
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        coh = np.linalg.norm(np.nanmedian(V, 1), axis=1)
        bot = np.nanmean(M[:, rows // 2:].reshape(N, -1), 1) - coh
        top = np.nanmean(M[:, :rows // 2].reshape(N, -1), 1) - coh
        content = np.nanmedian(V, 1)[:, 1]
    return {"bottom": np.clip(np.nan_to_num(bot), 0, None) * 100,
            "top": np.clip(np.nan_to_num(top), 0, None) * 100,
            "content": np.nan_to_num(content) * 100}


def _peaks(x, t, thr, min_gap=0.12):
    out = []
    for i in range(1, len(x) - 1):
        if x[i] > thr and x[i] >= x[i - 1] and x[i] >= x[i + 1]:
            if out and t[i] - t[out[-1]] < min_gap:
                if x[i] > x[out[-1]]:
                    out[-1] = i
                continue
            out.append(i)
    return out


def screen_actions(S: dict, stroke_amp: float = 0.9) -> list[Event]:
    """Peaks of finger motion on the screen. Big sweeping peaks = scroll strokes, small sharp
    peaks = taps; quick runs of taps in the lower half = typing."""
    t = S["t"]
    A = screen_activity(S)
    bot = smooth(A["bottom"], 2)
    top = smooth(A["top"], 2)
    act = np.fmax(bot, top)
    phone = S["phone_visible"] > 0
    if phone.sum() < 5:
        return []
    quiet = np.percentile(act[phone], 10)
    thr = max(2.5 * quiet, 0.07)
    act = np.where(phone, act, 0)
    pk = _peaks(act, t, thr)
    strokes, taps = [], []
    def width(i):
        a = b = i
        while a > 0 and act[a - 1] > 0.5 * act[i]:
            a -= 1
        while b < len(act) - 1 and act[b + 1] > 0.5 * act[i]:
            b += 1
        return t[b] - t[a]

    for i in pk:
        big = act[i] > stroke_amp or (act[i] > 0.4 and width(i) >= 0.17)
        (strokes if big else taps).append(i)
    ev = []

    def group(idx, gap):
        out = []
        for i in idx:
            if out and t[i] - t[out[-1][-1]] <= gap:
                out[-1].append(i)
            else:
                out.append([i])
        return out

    for g in group(strokes, 0.7):
        if len(g) >= 2:
            ev.append(Event("scroll", float(t[g[0]]), float(t[g[-1]]), float(np.max(act[g])),
                            {"source": "screen_motion", "strokes": len(g)}))
        else:
            ev.append(Event("swipe", float(t[g[0]]), float(t[g[0]]), float(act[g[0]]), {"source": "screen_motion"}))
    taps = [i for i in taps if not any(e.t0 - 0.3 <= t[i] <= e.t1 + 0.3 for e in ev)]
    for g in group(taps, 0.8):
        low = float(np.mean([bot[i] >= top[i] for i in g]))
        dur = t[g[-1]] - t[g[0]]
        if len(g) >= 5 and low >= 0.5:
            ev.append(Event("typing", float(t[g[0]]), float(t[g[-1]]), float(len(g)),
                            {"source": "screen_motion", "taps": len(g),
                             "taps_per_s": round(float(len(g) / max(float(dur), 0.1)), 1), "keyboard_zone_share": round(low, 2),
                             "two_thumbs": None, "hands": []}))
        else:
            for i in g:
                ev.append(Event("tap", float(t[i]), float(t[i]), float(act[i]),
                                {"source": "screen_motion", "zone": "lower" if bot[i] >= top[i] else "upper"}))
    ev.sort(key=lambda e: e.t0)
    return ev
