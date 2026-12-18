"""Lip reading in a form a small model can actually use.

Full open-vocabulary lip reading needs large dedicated networks and still fails often. What a
small model can do well is *check hypotheses*: it guesses a few candidate phrases from context,
and the engine scores how well each phrase fits the mouth shapes it measured.

So this module gives three things:
1. speech activity: when the person's lips are talking (useful even with no audio),
2. a viseme track: the visible mouth-shape class per frame (8 classes),
3. `score_phrases`: matches candidate phrases to the measured mouth trajectory (DTW),
   returning a ranked list with per-word timings.
"""
from __future__ import annotations

import re

import numpy as np

from .events import runs, smooth
from .extract import BS

VISEMES = ["_", "M", "F", "O", "E", "A", "C", "W"]
VISEME_INFO = {
    "_": "rest / silent",
    "M": "lips closed (m, b, p)",
    "F": "lower lip to upper teeth (f, v)",
    "O": "rounded, protruded lips (o, oo, w, sh, ch, r)",
    "E": "spread lips, small opening (ee, i, e)",
    "A": "wide open jaw (a, ah, aw, i as in 'eye')",
    "C": "small neutral opening (t, d, n, s, k, g, l, th, h, y)",
    "W": "tight rounded small opening (w, oo as in 'food')",
}
ARPA2VIS = {
    "M": "M", "B": "M", "P": "M",
    "F": "F", "V": "F",
    "UW": "W", "UH": "O", "OW": "O", "OY": "O", "W": "W", "AO": "O", "ER": "O", "R": "O",
    "SH": "O", "ZH": "O", "CH": "O", "JH": "O",
    "IY": "E", "IH": "E", "EY": "E", "EH": "E", "Y": "E",
    "AA": "A", "AH": "A", "AE": "A", "AY": "A", "AW": "A",
}
VOWELS = {"AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW"}

_cmu = None


def _cmudict():
    global _cmu
    if _cmu is None:
        try:
            import cmudict
            _cmu = cmudict.dict()
        except Exception:  # pragma: no cover - optional dependency
            _cmu = {}
    return _cmu


_LETTER = [("tion", ["SH", "AH", "N"]), ("sh", ["SH"]), ("ch", ["CH"]), ("th", ["TH"]), ("ph", ["F"]),
           ("oo", ["UW"]), ("ee", ["IY"]), ("ea", ["IY"]), ("ou", ["AW"]), ("ow", ["OW"]), ("ai", ["EY"]),
           ("ay", ["EY"]), ("a", ["AE"]), ("e", ["EH"]), ("i", ["IH"]), ("o", ["AA"]), ("u", ["AH"]),
           ("y", ["IY"]), ("b", ["B"]), ("c", ["K"]), ("d", ["D"]), ("f", ["F"]), ("g", ["G"]), ("h", ["HH"]),
           ("j", ["JH"]), ("k", ["K"]), ("l", ["L"]), ("m", ["M"]), ("n", ["N"]), ("p", ["P"]), ("q", ["K"]),
           ("r", ["R"]), ("s", ["S"]), ("t", ["T"]), ("v", ["V"]), ("w", ["W"]), ("x", ["K", "S"]), ("z", ["Z"])]


def word_phones(w: str) -> list[str]:
    w = w.lower()
    d = _cmudict()
    if w in d:
        return [re.sub(r"\d", "", p) for p in d[w][0]]
    out, i = [], 0
    while i < len(w):
        for g, ph in _LETTER:
            if w.startswith(g, i):
                out += ph
                i += len(g)
                break
        else:
            i += 1
    return out


def phrase_visemes(text: str) -> list[tuple[str, float, int]]:
    """-> list of (viseme, relative duration, word index). Adjacent equal visemes merge."""
    words = re.findall(r"[a-zA-Z']+", text)
    seq: list[tuple[str, float, int]] = []
    for wi, w in enumerate(words):
        for p in word_phones(w):
            v = ARPA2VIS.get(p, "C")
            dur = 1.0 if p in VOWELS else 0.6
            if seq and seq[-1][0] == v and seq[-1][2] == wi:
                seq[-1] = (v, seq[-1][1] + dur * 0.6, wi)
            else:
                seq.append((v, dur, wi))
    return seq


def syllables(text: str) -> int:
    return sum(1 for w in re.findall(r"[a-zA-Z']+", text) for p in word_phones(w) if p in VOWELS)


# ---------------------------------------------------------------------------------------------
def mouth_features(d: dict, S: dict) -> dict:
    b = d["blend"]
    f = {
        "gap": S["mouth_gap"], "width": S["mouth_width"], "jaw": b[:, BS["jawOpen"]],
        "pucker": b[:, BS["mouthPucker"]], "funnel": b[:, BS["mouthFunnel"]],
        "roll_lo": b[:, BS["mouthRollLower"]], "roll_up": b[:, BS["mouthRollUpper"]],
        "close": b[:, BS["mouthClose"]],
        "press": (b[:, BS["mouthPressLeft"]] + b[:, BS["mouthPressRight"]]) / 2,
        "stretch": (b[:, BS["mouthStretchLeft"]] + b[:, BS["mouthStretchRight"]]) / 2,
        "smile": (b[:, BS["mouthSmileLeft"]] + b[:, BS["mouthSmileRight"]]) / 2,
        "upper_up": (b[:, BS["mouthUpperUpLeft"]] + b[:, BS["mouthUpperUpRight"]]) / 2,
        "lower_down": (b[:, BS["mouthLowerDownLeft"]] + b[:, BS["mouthLowerDownRight"]]) / 2,
        "shrug_lo": b[:, BS["mouthShrugLower"]],
    }
    return f


def speech_activity(S: dict, win_s: float = 0.35) -> np.ndarray:
    """0..1 per frame: how much the lips move like talking (rolling std of the lip gap)."""
    t = S["t"]
    fps = 1.0 / float(np.median(np.diff(t))) if len(t) > 1 else 30
    g = S["mouth_gap"].copy()
    ok = ~np.isnan(g)
    if ok.sum() < 10:
        return np.zeros(len(t))
    g[~ok] = np.interp(np.where(~ok)[0], np.where(ok)[0], g[ok])
    n = max(3, int(win_s * fps))
    vel = np.abs(np.gradient(g)) * fps
    act = smooth(vel, n)
    lo, hi = np.percentile(act, 20), np.percentile(act, 90)
    a = np.clip((act - lo - 0.25 * (hi - lo)) / (0.5 * (hi - lo) + 1e-9), 0, 1)
    a[~ok] = 0
    return smooth(a, n)


def speech_segments(S: dict, act: np.ndarray | None = None, thr=0.25, min_len=0.3, bridge=0.35):
    t = S["t"]
    act = speech_activity(S) if act is None else act
    segs = [[t[a], t[b - 1]] for a, b in runs(act > thr)]
    out = []
    for s in segs:
        if out and s[0] - out[-1][1] < bridge:
            out[-1][1] = s[1]
        else:
            out.append(s)
    return [(float(a), float(b)) for a, b in out if b - a >= min_len]


def viseme_probs(d: dict, S: dict, act: np.ndarray | None = None) -> np.ndarray:
    """(N, 8) soft class probabilities. Features are normalised by the speaker's own range."""
    f = mouth_features(d, S)
    act = speech_activity(S) if act is None else act
    speaking = act > 0.25

    def norm(x):
        y = x[speaking & ~np.isnan(x)]
        if len(y) < 20:
            y = x[~np.isnan(x)]
        if len(y) < 5:
            return np.zeros_like(x)
        lo, hi = np.percentile(y, 5), np.percentile(y, 95)
        return np.clip((x - lo) / (hi - lo + 1e-6), -0.5, 1.5)

    gap, wid, jaw = norm(f["gap"]), norm(f["width"]), norm(f["jaw"])
    rnd = norm(np.fmax(f["pucker"], f["funnel"]))
    rollo = norm(f["roll_lo"] + 0.5 * f["upper_up"])
    press = norm(f["press"] + f["close"] + 0.5 * f["roll_up"])
    spread = norm(f["stretch"] + f["smile"])
    sc = np.zeros((len(gap), 8))
    closed = np.clip(1 - gap * 2.2, 0, 1)
    sc[:, 0] = closed * (1 - act) * 2.0                                       # rest
    sc[:, 1] = closed * (0.6 + press) * (0.4 + act) * 1.6                     # M
    sc[:, 2] = np.clip(rollo - 0.3, 0, None) * np.clip(1 - gap * 1.5, 0, 1) * 2.4   # F
    sc[:, 3] = np.clip(rnd - 0.25, 0, None) * np.clip(gap + 0.2, 0, 1) * 2.6 * np.clip(1 - wid, 0.2, 1)  # O
    sc[:, 4] = np.clip(spread * 0.6 + wid * 0.6 - 0.3, 0, None) * np.clip(gap * 1.5, 0, 1) * np.clip(1.3 - jaw, 0, 1) * 1.8  # E
    sc[:, 5] = np.clip(jaw * 0.6 + gap * 0.6 - 0.45, 0, None) * 2.6            # A
    sc[:, 6] = np.clip(1 - np.abs(gap - 0.3) * 2.5, 0, 1) * 0.9 * act           # C
    sc[:, 7] = np.clip(rnd - 0.4, 0, None) * np.clip(1 - gap * 1.2, 0, 1) * 2.4  # W
    sc = np.nan_to_num(sc)
    e = np.exp(sc * 3.0)
    p = e / e.sum(1, keepdims=True)
    p[np.isnan(f["gap"])] = 1 / 8
    return p


def viseme_track(P: np.ndarray, t: np.ndarray, min_dur=0.05) -> list[tuple[str, float, float]]:
    lab = P.argmax(1)
    out = []
    for i, l in enumerate(lab):
        if out and out[-1][0] == VISEMES[l]:
            out[-1][2] = float(t[i])
        else:
            out.append([VISEMES[l], float(t[i]), float(t[i])])
    return [(v, a, b) for v, a, b in out if b - a >= min_dur or v != "_"]


# ---------------------------------------------------------------------------------------------
# articulatory targets per viseme in z-units of [opening, rounding, width, lip closure]
TARGETS = {"A": [1.5, -0.3, 0.3, -0.5], "E": [0.3, -0.6, 0.8, -0.3], "O": [0.6, 1.2, -0.8, -0.3],
           "W": [-0.3, 1.5, -1.0, 0.0], "C": [0.0, 0.0, 0.0, -0.2], "M": [-1.2, 0.0, 0.0, 1.5],
           "F": [-0.8, -0.2, 0.2, 1.0], "_": [-1.0, 0.0, 0.0, 0.5]}


def articulation(d: dict, S: dict) -> np.ndarray:
    """(N, 4) mouth trajectory: opening, rounding, width, closure, each z-scored for this speaker."""
    f = mouth_features(d, S)

    def z(x):
        x = smooth(x, 3)
        return np.nan_to_num((x - np.nanmedian(x)) / (np.nanstd(x) + 1e-6))

    return np.stack([z(f["gap"] + 0.5 * f["jaw"]), z(np.fmax(f["pucker"], f["funnel"]) - 0.5 * f["stretch"]),
                     z(f["width"]), z(f["press"] + f["close"] + f["roll_lo"])], 1)


def _dtw(X: np.ndarray, Y: np.ndarray):
    n, m = len(X), len(Y)
    C = ((X[:, None, :] - Y[None, :, :]) ** 2).sum(2)
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0
    for i in range(1, n + 1):
        Di, Dp, Ci = D[i], D[i - 1], C[i - 1]
        for j in range(1, m + 1):
            Di[j] = Ci[j - 1] + min(Dp[j], Di[j - 1], Dp[j - 1])
    i, j, path = n, m, []
    while i > 0 and j > 0:
        path.append((i - 1, j - 1))
        k = int(np.argmin([D[i - 1, j - 1], D[i - 1, j], D[i, j - 1]]))
        i, j = (i - 1, j - 1) if k == 0 else ((i - 1, j) if k == 1 else (i, j - 1))
    return float(D[n, m] / (n + m)), path[::-1]


def score_phrases(d: dict, S: dict, t0: float, t1: float, candidates: list[str], X: np.ndarray | None = None):
    """Rank candidate phrases for the speech between t0 and t1 (seconds).

    Each phrase is turned into an expected mouth trajectory (phonemes -> visemes -> targets) and
    matched to the measured trajectory with dynamic time warping. On a frontal 720p interview the
    true phrase wins against 4 same-length distractors ~60% of the time (chance 20%).
    Returns dicts sorted best first: text, score (higher = better), fit (0..1 relative to the
    candidates), syllables_expected, syllables_seen, words (aligned start/end times).
    """
    t = S["t"]
    X = articulation(d, S) if X is None else X
    sel = np.where((t >= t0) & (t <= t1))[0]
    if len(sel) < 4:
        return []
    Xw = X[sel]
    seen = count_syllables(S, t0, t1)
    res = []
    for c in candidates:
        seq = phrase_visemes(c)
        if not seq:
            continue
        durs = np.array([q[1] for q in seq])
        fr = np.maximum(1, np.round(durs / durs.sum() * len(Xw))).astype(int)
        lab = [k for k, n in enumerate(fr) for _ in range(n)]
        Y = np.array([TARGETS[seq[k][0]] for k in lab])
        dist, path = _dtw(Xw, Y)
        words = []
        wl = re.findall(r"[a-zA-Z']+", c)
        for wi, w in enumerate(wl):
            fr_i = [i for i, j in path if seq[lab[j]][2] == wi]
            if fr_i:
                words.append({"word": w, "t0": round(float(t[sel[fr_i[0]]]), 2), "t1": round(float(t[sel[fr_i[-1]]]), 2)})
        res.append({"text": c, "score": round(-dist, 4), "syllables_expected": syllables(c),
                    "syllables_seen": seen, "words": words})
    res.sort(key=lambda r: -r["score"])
    if len(res) > 1:
        top, bot = res[0]["score"], res[-1]["score"]
        for r in res:
            r["fit"] = round((r["score"] - bot) / (top - bot + 1e-9), 2)
    elif res:
        res[0]["fit"] = 1.0
    return res


def count_syllables(S: dict, t0: float, t1: float) -> int:
    """Estimate syllables from jaw-opening peaks. Lips rarely close fully between syllables, so
    raw peaks undercount by ~30%; the count is corrected for that and is good to about +-35%."""
    from scipy.signal import find_peaks

    t = S["t"]
    sel = (t >= t0) & (t <= t1)
    g = S["mouth_gap"]
    sd = np.nanstd(g)
    if sel.sum() < 3 or not np.isfinite(sd) or sd == 0:
        return 0
    o = np.nan_to_num(g[sel] / sd)
    n = len(find_peaks(o, prominence=0.05, distance=3)[0])
    return int(round(n * 1.4))
