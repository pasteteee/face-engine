"""Render YouTube Shorts (1080x1920, 30 fps) that show face-engine working on real footage.

Three Shorts, every number and marker on screen comes from the engine run on that clip:
  predict  "His face starts talking first"   lips part -> engine calls it -> he speaks (with hit rate)
  muscles  "What the machine sees in a face"  facial action units light up live, baseline vs moment
  hands    "What hands do in zero-g"          hand/arm skeleton, trails, palms up, gesture energy

  python demo/render_shorts.py --runs /tmp --clips /home/user/clips --fonts /tmp/fonts --out delivery/shorts
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from fengine import extract as X  # noqa: E402
from fengine import report as RP  # noqa: E402
from render_test import AMBER, GRID, INK, MUTED, PAPER, ROSE, TEAL, Clip, Fonts, ease, ease_out, rounded  # noqa: E402

W, H, FPS = 1080, 1920, 30
SR = 48000
BLUE = (120, 160, 245)
GREEN = (120, 210, 140)

# face mesh contours
BROW_L = [336, 296, 334, 293, 300]
BROW_R = [70, 63, 105, 66, 107]
LIPS_OUT = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146, 61]
EYE_L = [362, 385, 387, 263, 373, 380, 362]
EYE_R = [33, 160, 158, 133, 153, 144, 33]
OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176,
        149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109, 10]
NOSE = [168, 6, 197, 195, 5, 4]
CHEEK_L, CHEEK_R = [425, 411, 427], [205, 187, 207]
CHIN = [175, 152, 377, 400, 378, 379]
HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
              (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]
ARM_EDGES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24)]


def mix(c, a):
    return tuple(int(v * a + INK[i] * (1 - a)) for i, v in enumerate(c[:3]))


def background():
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    r = np.hypot((xx - W * 0.5) / W, (yy - H * 0.42) / H)
    v = np.clip(1.0 - r * 0.6, 0.5, 1.0)[..., None]
    base = np.array(INK, np.float32) * v + np.array([5, 5, 7], np.float32) * (1 - v)
    noise = np.random.default_rng(5).normal(0, 1.5, (H, W, 1))
    return Image.fromarray(np.clip(base + noise, 0, 255).astype(np.uint8)).convert("RGBA")


class Run:
    """An engine run: tracks + analysis + the clip it came from."""

    def __init__(self, run_dir, video):
        self.d = X.load(os.path.join(run_dir, "tracks.npz"))
        self.d["video"] = video
        self.R = RP.analyse(self.d)
        self.S = self.R["S"]
        self.t = self.S["t"]
        self.clip = Clip(video)
        self.ev = self.R["events"]
        self.blinks = [e.t0 for e in self.ev if e.kind == "blink"]
        # smoothed face centre and size for a steady crop
        fc = self.S["_face_c"]
        ok = ~np.isnan(fc[:, 0])
        self.fc = np.stack([np.interp(np.arange(len(fc)), np.where(ok)[0], fc[ok, k]) for k in range(2)], 1)
        k = np.ones(31) / 31
        self.fc = np.stack([np.convolve(np.pad(self.fc[:, j], 15, mode="edge"), k, mode="valid") for j in range(2)], 1)
        fh = self.S["face_h"]
        okh = ~np.isnan(fh)
        self.fh = float(np.median(fh[okh]))

    def idx(self, ts):
        return int(np.clip(np.searchsorted(self.t, ts), 0, len(self.t) - 1))

    def val(self, name, ts, win=4):
        i = self.idx(ts)
        v = self.S[name][max(0, i - win):i + 1]
        return float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")


class Crop:
    """Source-pixel window shown in the video panel."""

    def __init__(self, cx, cy, w, h, src_w, src_h):
        w, h = min(w, src_w), min(h, src_h)
        self.l = min(max(0, cx - w / 2), src_w - w)
        self.t = min(max(0, cy - h / 2), src_h - h)
        self.w, self.h = w, h

    def map(self, p, box):
        x, y, bw, bh = box
        return [((px - self.l) * bw / self.w + x, (py - self.t) * bh / self.h + y) for px, py in p]


class Short:
    title = ""

    def __init__(self, F):
        self.F = F
        self.bg = background()
        self.scenes = []        # (t0, t1, fn, kwargs)
        self.sfx = []           # (t, kind)
        self.audio_segs = []    # (out_t0, src_video, src_t0, dur, gain)

    @property
    def duration(self):
        return self.scenes[-1][1]

    # ------------------------------------------------------------- drawing helpers
    def text(self, dr, xy, s, kind="semi", size=40, fill=PAPER, alpha=1.0, anchor="la", spacing=0):
        if alpha <= 0.01:
            return
        f = self.F.get(kind, size)
        c = mix(fill, alpha)
        if spacing:
            x, y = xy
            if anchor[0] == "m":
                tw = sum(f.getlength(ch) + spacing for ch in s) - spacing
                x -= tw / 2
                anchor = "l" + anchor[1]
            for ch in s:
                dr.text((x, y), ch, font=f, fill=c, anchor=anchor)
                x += f.getlength(ch) + spacing
            return
        dr.text(xy, s, font=f, fill=c, anchor=anchor)

    def wrap(self, s, kind, size, maxw):
        f = self.F.get(kind, size)
        out, line = [], ""
        for w in s.split():
            cand = (line + " " + w).strip()
            if f.getlength(cand) > maxw and line:
                out.append(line)
                line = w
            else:
                line = cand
        if line:
            out.append(line)
        return out

    def headline(self, dr, kicker, title, a, y=150, color=AMBER):
        self.text(dr, (W // 2, y), kicker.upper(), "mono", 26, color, ease_out(a * 2.5), anchor="mm", spacing=3)
        lines = []
        for part in title.split("\n"):
            lines += self.wrap(part, "bold", 74, W - 120)
        for i, ln in enumerate(lines):
            dy = int((1 - ease_out(a * 2.2 - 0.1 * i)) * 20)
            self.text(dr, (W // 2, y + 70 + i * 84 + dy), ln, "bold", 74, PAPER, ease_out(a * 2.2 - 0.1 * i), anchor="mm")

    def chip(self, img, xy, label, color, alpha, size=28, anchor="l"):
        if alpha <= 0.01:
            return
        f = self.F.get("mono", size)
        w = int(f.getlength(label)) + 44
        h = size + 30
        layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        d.rounded_rectangle([0, 0, w - 1, h - 1], h // 2, fill=(*INK, int(225 * alpha)),
                            outline=(*color, int(255 * alpha)), width=3)
        d.text((22, h // 2), label, font=f, fill=(*color, int(255 * alpha)), anchor="lm")
        x = int(xy[0] - (w / 2 if anchor == "m" else w if anchor == "r" else 0))
        img.alpha_composite(layer, (x, int(xy[1] + (1 - alpha) * 12)))

    def glow(self, img, polylines, color, alpha, width=3, dots=False):
        polylines = [p for p in polylines if p and len(p) > 1]
        if alpha <= 0.01 or not polylines:
            return
        pts = np.concatenate([np.array(p) for p in polylines])
        x0, y0 = np.floor(pts.min(0) - 30).astype(int)
        x1, y1 = np.ceil(pts.max(0) + 30).astype(int)
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        if x1 <= x0 or y1 <= y0:
            return
        layer = Image.new("RGBA", (x1 - x0, y1 - y0), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        for p in polylines:
            d.line([(px - x0, py - y0) for px, py in p], fill=(*color, int(255 * alpha)), width=width * 3, joint="curve")
        g = layer.filter(ImageFilter.GaussianBlur(7))
        d2 = ImageDraw.Draw(g)
        for p in polylines:
            d2.line([(px - x0, py - y0) for px, py in p], fill=(*color, int(255 * alpha)), width=width, joint="curve")
            if dots:
                for px, py in p:
                    d2.ellipse([px - x0 - width - 1, py - y0 - width - 1, px - x0 + width + 1, py - y0 + width + 1],
                               fill=(*color, int(255 * alpha)))
        img.alpha_composite(g, (x0, y0))

    def panel(self, img, frame, crop, box, alpha=1.0, r=36, dim=0.0):
        x, y, w, h = box
        fr = frame.crop((int(crop.l), int(crop.t), int(crop.l + crop.w), int(crop.t + crop.h))).resize((w, h), Image.LANCZOS)
        if dim > 0:
            fr = Image.blend(fr, Image.new("RGB", fr.size, INK), dim)
        fr = rounded(fr, r)
        if alpha < 1:
            fr.putalpha(fr.getchannel("A").point(lambda v: int(v * alpha)))
        img.alpha_composite(fr, (x, y))

    def footer(self, dr, src, a=1.0):
        self.text(dr, (W // 2, H - 70), src, "mono", 20, MUTED, 0.8 * a, anchor="mm")

    def progress(self, dr, T):
        p = T / self.duration
        dr.rectangle([0, 0, int(W * p), 6], fill=AMBER)

    def render(self, T):
        img = self.bg.copy()
        for t0, t1, fn, kw in self.scenes:
            if t0 <= T < t1:
                loc = T - t0
                fade = min(ease(loc / 0.35), ease((t1 - T) / 0.35))
                fn(img, loc, t1 - t0, fade, **kw)
                break
        dr = ImageDraw.Draw(img)
        self.progress(dr, T)
        return img.convert("RGB")


# =========================================================================================== predict
class PredictShort(Short):
    title = "predict"

    def __init__(self, F, run: Run, video, n_moments=3):
        super().__init__(F)
        self.r = run
        self.video = video
        pr = run.R["predictions"]
        self.score = pr["speak"]
        hits = [e for e in pr["events"] if e.kind == "predict_speak" and e.detail["hit"] and e.detail["lead_s"] >= 0.3]
        hits.sort(key=lambda e: -e.detail["lead_s"])
        chosen = sorted(hits[:n_moments], key=lambda e: e.t0)
        self.moments = chosen
        self.src = "NASA video, public domain  ·  Reid Wiseman live shots, Aug 2019  ·  analysis: face-engine"
        # crop: tight on the face, square
        fcx, fcy = np.median(run.fc, 0)
        side = run.fh * 2.6
        self.crop = Crop(fcx, fcy + run.fh * 0.15, side, side, run.d["W"], run.d["H"])
        T = 0.0
        hook_src = chosen[0].t0 - 1.0
        self.scenes.append((T, T + 3.2, self.s_hook, {"ts": hook_src}))
        self.audio_segs.append((T, video, hook_src - 0.0, 0.0, 0.0))
        T += 3.2
        for k, e in enumerate(chosen):
            s0 = e.t0 - 2.2
            onset = e.t0 + e.detail["lead_s"]
            s1 = onset + 2.4
            self.scenes.append((T, T + (s1 - s0), self.s_moment, {"s0": s0, "e": e, "k": k}))
            self.audio_segs.append((T, video, s0, s1 - s0, 1.0))
            self.sfx.append((T + (e.t0 - s0), "ping"))
            self.sfx.append((T + (onset - s0), "tick"))
            T += s1 - s0
        self.scenes.append((T, T + 5.0, self.s_score, {}))
        self.sfx.append((T + 0.3, "soft"))
        T += 5.0
        self.scenes.append((T, T + 3.6, self.s_end, {}))
        self.sfx.append((T + 0.2, "soft"))

    def box(self):
        return (60, 470, W - 120, W - 120)

    def mouth(self, ts, box):
        i = self.r.idx(ts)
        p = self.r.d["face"][i][LIPS_OUT, :2]
        return None if np.isnan(p).any() else self.crop.map(p, box)

    def s_hook(self, img, loc, dur, fade, ts):
        box = self.box()
        self.panel(img, self.r.clip.at(ts), self.crop, box, fade, dim=0.35)
        dr = ImageDraw.Draw(img)
        self.headline(dr, "face-engine  ·  live test", "His face starts\ntalking first", loc / 1.4 * fade)
        a = ease_out((loc - 1.0) / 0.8) * fade
        for i, ln in enumerate(["Watch the lips. The machine calls", "it before a single word comes out."]):
            self.text(dr, (W // 2, 1650 + i * 52), ln, "reg", 40, PAPER, a, anchor="mm")
        self.footer(dr, self.src, fade)

    def s_moment(self, img, loc, dur, fade, s0, e, k):
        ts = s0 + loc
        box = self.box()
        self.panel(img, self.r.clip.at(ts), self.crop, box, fade)
        dr = ImageDraw.Draw(img)
        onset = e.t0 + e.detail["lead_s"]
        sp = self.r.val("speech", ts, 2)
        talking = ts >= onset
        called = ts >= e.t0
        # mouth outline: teal while quiet, amber once called, rose when talking
        col = ROSE if talking else (AMBER if called else TEAL)
        m = self.mouth(ts, box)
        if m:
            self.glow(img, [m], col, 0.9 * fade, 3)
        self.text(dr, (W // 2, 150), f"MOMENT {k + 1} OF {len(self.moments)}", "mono", 26, AMBER, fade, anchor="mm", spacing=3)
        if not called:
            self.text(dr, (W // 2, 240), "Listening.", "bold", 74, PAPER, fade, anchor="mm")
            self.text(dr, (W // 2, 320), "Mouth still. The question is playing.", "reg", 40, MUTED, fade, anchor="mm")
        elif not talking:
            self.text(dr, (W // 2, 240), "Lips just parted.", "bold", 74, AMBER, fade, anchor="mm")
            self.text(dr, (W // 2, 320), "Prediction: he speaks within 1.5 s", "reg", 40, PAPER, fade, anchor="mm")
        else:
            self.text(dr, (W // 2, 240), f"Called it {e.detail['lead_s']:.1f} s early", "bold", 74, GREEN, fade, anchor="mm")
            self.text(dr, (W // 2, 320), "First sound of his answer", "reg", 40, MUTED, fade, anchor="mm")
        # chip on the panel
        if called and not talking:
            pulse = 0.75 + 0.25 * math.sin((ts - e.t0) * 14)
            self.chip(img, (W // 2, box[1] + 36), "ABOUT TO SPEAK", AMBER, fade * pulse, 32, "m")
        elif talking:
            self.chip(img, (W // 2, box[1] + 36), "SPEAKING", ROSE, fade, 32, "m")
        else:
            self.chip(img, (W // 2, box[1] + 36), "QUIET", TEAL, fade, 32, "m")
        # timeline: lip gap trace + prediction mark + onset mark
        self.timeline(img, dr, ts, s0, e, onset, fade)
        self.footer(dr, self.src, fade)

    def timeline(self, img, dr, ts, s0, e, onset, fade):
        x0, x1, y = 80, W - 80, 1560
        t = self.r.t
        lo, hi = s0, s0 + (onset + 2.4 - s0)
        px = lambda tt: x0 + (tt - lo) / (hi - lo) * (x1 - x0)
        self.text(dr, (x0, y - 70), "LIP OPENING", "mono", 22, MUTED, fade, spacing=2)
        self.text(dr, (x0, y + 120), "AUDIO (BOTH VOICES)", "mono", 22, MUTED, fade, spacing=2)
        sel = (t >= lo) & (t <= ts)
        g = self.r.S["mouth_gap"][sel]
        if sel.sum() > 1 and np.isfinite(g).any():
            gmax = np.nanpercentile(self.r.S["mouth_gap"], 98)
            pts = [(px(a), y + 70 - 90 * min(1.0, (v if np.isfinite(v) else 0) / gmax)) for a, v in zip(t[sel], g)]
            dr.line(pts, fill=mix(TEAL, fade), width=4)
            snd = self.r.S["sound"][sel]
            pts2 = [(px(a), y + 210 - 50 * float(np.nan_to_num(v))) for a, v in zip(t[sel], snd)]
            dr.line(pts2, fill=mix(ROSE, fade), width=4)
        dr.line([(x0, y + 72), (x1, y + 72)], fill=mix(GRID, fade), width=2)
        dr.line([(x0, y + 212), (x1, y + 212)], fill=mix(GRID, fade), width=2)
        if ts >= e.t0:
            xx = px(e.t0)
            dr.line([(xx, y - 30), (xx, y + 230)], fill=mix(AMBER, fade), width=3)
            self.text(dr, (xx, y - 40), "call", "mono", 22, AMBER, fade, anchor="mb")
        if ts >= onset:
            xx = px(onset)
            dr.line([(xx, y - 30), (xx, y + 230)], fill=mix(GREEN, fade), width=3)
            self.text(dr, (xx, y + 262), "speech", "mono", 22, GREEN, fade, anchor="mt")
        nx = px(ts)
        dr.line([(nx, y - 10), (nx, y + 220)], fill=mix((95, 99, 108), fade), width=1)

    def s_score(self, img, loc, dur, fade):
        dr = ImageDraw.Draw(img)
        sc = self.score
        self.text(dr, (W // 2, 360), "THE HONEST SCORE", "mono", 28, AMBER, fade, anchor="mm", spacing=3)
        self.text(dr, (W // 2, 450), f"In this {int(round(self.r.t[-1] - self.r.t[0]))}-second clip", "semi", 52, PAPER, fade, anchor="mm")
        rows = [(f"{sc['hits']} of {sc['n']}", "calls were right", GREEN),
                (f"{sc['caught']} of {sc['events']}", "answers it saw coming", TEAL),
                (f"{sc['median_lead_s']:.1f} s", "typical head start", AMBER),
                (f"{int(round(100 * sc['chance_precision']))}%", "right by blind guessing", MUTED)]
        for i, (big, lab, col) in enumerate(rows):
            a = ease_out((loc - 0.4 - 0.35 * i) / 0.6) * fade
            y = 640 + i * 230
            self.text(dr, (W // 2, y), big, "bold", 110, col, a, anchor="mm")
            self.text(dr, (W // 2, y + 82), lab, "reg", 40, PAPER, a, anchor="mm")
        self.footer(dr, self.src, fade)

    def s_end(self, img, loc, dur, fade):
        dr = ImageDraw.Draw(img)
        a = ease_out(loc / 0.8) * fade
        self.text(dr, (W // 2, 780), "It reads movement,", "bold", 78, PAPER, a, anchor="mm")
        self.text(dr, (W // 2, 870), "not minds.", "bold", 78, AMBER, ease_out((loc - 0.4) / 0.8) * fade, anchor="mm")
        self.text(dr, (W // 2, 1010), "Lips part about half a second before speech.", "reg", 38, MUTED,
                  ease_out((loc - 0.9) / 0.8) * fade, anchor="mm")
        self.text(dr, (W // 2, 1062), "That's physics, not a hidden thought.", "reg", 38, MUTED,
                  ease_out((loc - 1.1) / 0.8) * fade, anchor="mm")
        self.footer(dr, self.src, fade)


# =========================================================================================== muscles
AU_ROWS = [  # label, AU, signal, colour, landmarks to light
    ("Brows up", "AU1+2", "brow_raise", AMBER, "brows"),
    ("Inner brows (worry)", "AU1", "brow_inner", AMBER, "brows"),
    ("Brow furrow", "AU4", "brow_furrow", ROSE, "brows"),
    ("Eyes narrow", "AU7", "eye_squint", TEAL, "eyes"),
    ("Smile", "AU12", "smile", GREEN, "lips"),
    ("Cheek raise (eye-smile)", "AU6", "cheek_raise", GREEN, "cheeks"),
    ("Lips pressed", "AU24", "lip_press", ROSE, "lips"),
    ("Chin raise", "AU17", "chin_raise", BLUE, "chin"),
]


class MusclesShort(Short):
    title = "muscles"

    def __init__(self, F, run: Run, video):
        super().__init__(F)
        self.r = run
        self.src = "NASA video, public domain  ·  Reid Wiseman live shots, Aug 2019  ·  analysis: face-engine"
        fcx, fcy = np.median(run.fc, 0)
        side = run.fh * 2.1
        self.crop = Crop(fcx, fcy, side, side, run.d["W"], run.d["H"])
        base = run.R["base"]
        self.base = base
        evs = run.ev
        # pick moments: strongest eye-smile, strongest brow raise, a quiet listening window
        def best(kind):
            c = [e for e in evs if e.kind == kind and e.t0 > base.t1 - 30]
            return max(c, key=lambda e: e.strength) if c else None
        smile = best("duchenne") or best("smile")
        brow = best("brow_raise") or best("brow_inner")
        self.picks = [p for p in (brow, smile) if p is not None]
        self.picks.sort(key=lambda e: e.t0)
        T = 0.0
        ts0 = self.picks[0].t0 - 1.5 if self.picks else float(run.t[0]) + 5
        self.scenes.append((T, T + 3.0, self.s_hook, {"ts": ts0}))
        T += 3.0
        # live run ~ 9 s ending after the first pick
        live0 = max(float(run.t[0]) + 1, ts0 - 4.0)
        self.scenes.append((T, T + 9.0, self.s_live, {"s0": live0}))
        self.audio_segs.append((T, video, live0, 9.0, 1.0))
        T += 9.0
        for k, e in enumerate(self.picks):
            s0 = max(float(run.t[0]), e.t0 - 1.2)
            dur = min(5.5, (e.t1 - s0) + 2.0)
            self.scenes.append((T, T + dur, self.s_live, {"s0": s0, "focus": e}))
            self.audio_segs.append((T, video, s0, dur, 1.0))
            self.sfx.append((T + (e.t0 - s0), "ping"))
            T += dur
            self.scenes.append((T, T + 3.6, self.s_compare, {"e": e}))
            self.sfx.append((T + 0.2, "soft"))
            T += 3.6
        self.scenes.append((T, T + 5.2, self.s_myth, {"ts": self.picks[-1].t0 if self.picks else ts0}))
        self.sfx.append((T + 0.2, "soft"))

    def box(self):
        return (60, 420, W - 120, W - 120)

    def pts(self, ts, ids, box):
        i = self.r.idx(ts)
        p = self.r.d["face"][i][ids, :2]
        return None if np.isnan(p).any() else self.crop.map(p, box)

    def light(self, img, ts, box, fade, focus=None):
        # every frame: faint mesh outline; muscles glow by their z-score vs baseline
        self.glow(img, [self.pts(ts, OVAL, box)], (200, 200, 210), 0.18 * fade, 1)
        groups = {"brows": [BROW_L, BROW_R], "eyes": [EYE_L, EYE_R], "lips": [LIPS_OUT], "cheeks": [CHEEK_L, CHEEK_R],
                  "chin": [CHIN]}
        level = {}
        for lab, au, sig, col, grp in AU_ROWS:
            z = (self.r.val(sig, ts, 3) - self.base.med.get(sig, 0)) / self.base.mad.get(sig, 0.05) if sig in self.base.med \
                else (self.r.val(sig, ts, 3) - np.nanmedian(self.r.S[sig])) / 0.05
            a = float(np.clip((z - 1.0) / 3.0, 0, 1)) if np.isfinite(z) else 0
            if a > level.get(grp, (0, None))[0]:
                level[grp] = (a, col)
        for grp, (a, col) in level.items():
            if a > 0.05:
                self.glow(img, [self.pts(ts, ids, box) for ids in groups[grp]], col, a * fade, 3, dots=True)
        return level

    def meters(self, img, dr, ts, fade, y0=1440, focus=None):
        x0, bw = 80, 420
        for i, (lab, au, sig, col, grp) in enumerate(AU_ROWS):
            cx = x0 + (i % 2) * 470
            y = y0 + (i // 2) * 92
            v = self.r.val(sig, ts, 3)
            hl = focus is not None and (sig == focus.kind or (focus.kind == "duchenne" and sig in ("smile", "cheak_raise", "cheek_raise")))
            a = fade * (1.0 if hl or focus is None else 0.45)
            self.text(dr, (cx, y), lab, "reg", 28, PAPER, a)
            self.text(dr, (cx + bw, y), au, "mono", 22, col, a, anchor="ra")
            dr.rounded_rectangle([cx, y + 42, cx + bw, y + 58], 8, fill=mix(GRID, fade))
            vv = 0 if not np.isfinite(v) else float(np.clip(v, 0, 1))
            if vv > 0.01:
                dr.rounded_rectangle([cx, y + 42, cx + max(16, int(bw * vv)), y + 58], 8, fill=mix(col, a))
            b = self.base.med.get(sig)
            if b is not None:
                bx = cx + int(bw * float(np.clip(b, 0, 1)))
                dr.line([(bx, y + 34), (bx, y + 66)], fill=mix(PAPER, a), width=2)

    def s_hook(self, img, loc, dur, fade, ts):
        box = self.box()
        self.panel(img, self.r.clip.at(ts), self.crop, box, fade, dim=0.3)
        self.light(img, ts, box, fade * 0.6)
        dr = ImageDraw.Draw(img)
        self.headline(dr, "face-engine  ·  live test", "What a machine sees\nin your face", loc / 1.3 * fade, y=140)
        self.text(dr, (W // 2, 1560), "Every muscle, against his own normal.", "reg", 42, PAPER,
                  ease_out((loc - 0.9) / 0.8) * fade, anchor="mm")
        self.footer(dr, self.src, fade)

    def s_live(self, img, loc, dur, fade, s0, focus=None):
        ts = s0 + loc
        box = self.box()
        self.panel(img, self.r.clip.at(ts), self.crop, box, fade)
        self.light(img, ts, box, fade, focus)
        dr = ImageDraw.Draw(img)
        if focus is None:
            self.text(dr, (W // 2, 160), "52 FACE SIGNALS, 30 TIMES A SECOND", "mono", 26, AMBER, fade, anchor="mm", spacing=2)
            self.text(dr, (W // 2, 250), "Lit = above his normal", "bold", 70, PAPER, fade, anchor="mm")
            self.text(dr, (W // 2, 330), "white tick on each bar = his baseline", "reg", 34, MUTED, fade, anchor="mm")
        else:
            label = {"duchenne": "Smile + cheek raise", "smile": "Smile", "brow_raise": "Brows up",
                     "brow_inner": "Inner brows up"}.get(focus.kind, focus.kind)
            on = ts >= focus.t0
            self.text(dr, (W // 2, 160), "CAUGHT", "mono", 26, AMBER, fade, anchor="mm", spacing=3)
            self.text(dr, (W // 2, 250), label if on else "Watch...", "bold", 74, GREEN if on else PAPER, fade, anchor="mm")
            if on:
                self.text(dr, (W // 2, 330), "far above his own normal", "reg", 36, MUTED, fade, anchor="mm")
        self.meters(img, dr, ts, fade, focus=focus)
        self.footer(dr, self.src, fade)

    def s_compare(self, img, loc, dur, fade, e):
        dr = ImageDraw.Draw(img)
        bt = (self.base.t0 + self.base.t1) / 2
        # baseline frame: the moment of the baseline window closest to his usual value
        sel = (self.r.t >= self.base.t0) & (self.r.t <= self.base.t1)
        sig = "smile" if e.kind in ("duchenne", "smile") else "brow_raise"
        cand = np.where(sel)[0]
        if len(cand):
            v = np.abs(np.nan_to_num(self.r.S[sig][cand] - self.base.med[sig], nan=9))
            bt = float(self.r.t[cand[int(np.argmin(v))]])
        peak_t = e.t0 + 0.4 * (e.t1 - e.t0) if e.t1 - e.t0 < 3 else e.t0 + 1.0
        self.text(dr, (W // 2, 150), "SAME FACE, TWO MOMENTS", "mono", 26, AMBER, fade, anchor="mm", spacing=3)
        name = {"smile": "Smile (AU12)", "brow_raise": "Brows up (AU1+2)"}[sig]
        self.text(dr, (W // 2, 230), name, "bold", 64, PAPER, fade, anchor="mm")
        bw, bh = W - 160, 560
        fcx, fcy = np.median(self.r.fc, 0)
        crop = Crop(fcx, fcy, self.crop.w, self.crop.w * bh / bw, self.r.d["W"], self.r.d["H"])
        for i, (ts, lab) in enumerate(((bt, "HIS NORMAL"), (peak_t, "THIS MOMENT"))):
            a = ease_out((loc - 0.25 * i) / 0.6) * fade
            box = (80, 330 + i * (bh + 50), bw, bh)
            self.panel(img, self.r.clip.at(ts), crop, box, a, r=28)
            if i == 1:
                saved = self.crop
                self.crop = crop
                self.light(img, ts, box, a)
                self.crop = saved
            v = self.r.val(sig, ts, 2)
            self.chip(img, (box[0] + 24, box[1] + 24), f"{lab}  {v:.2f}", GREEN if i else PAPER, a, 30)
        self.text(dr, (W // 2, 1560), "One flash means little.", "bold", 56, PAPER, ease_out((loc - 1.0) / 0.6) * fade, anchor="mm")
        self.text(dr, (W // 2, 1630), "Change against the same person is the signal.", "reg", 36, MUTED,
                  ease_out((loc - 1.3) / 0.6) * fade, anchor="mm")
        self.footer(dr, self.src, fade)

    def s_myth(self, img, loc, dur, fade, ts):
        dr = ImageDraw.Draw(img)
        self.text(dr, (W // 2, 520), "MYTH CHECK", "mono", 28, ROSE, fade, anchor="mm", spacing=3)
        lines = ["\"Eye crinkles mean", "the smile is real.\""]
        for i, ln in enumerate(lines):
            self.text(dr, (W // 2, 640 + i * 90), ln, "bold", 76, PAPER, ease_out((loc - 0.1 * i) / 0.7) * fade, anchor="mm")
        a = ease_out((loc - 1.2) / 0.7) * fade
        self.text(dr, (W // 2, 960), "60-83%", "bold", 150, ROSE, a, anchor="mm")
        self.text(dr, (W // 2, 1080), "of posed, fake smiles have them too", "reg", 42, PAPER, a, anchor="mm")
        self.text(dr, (W // 2, 1140), "(Krumhuber & Kappas review)", "reg", 32, MUTED, a, anchor="mm")
        self.text(dr, (W // 2, 1400), "The engine measures muscles.", "semi", 50, PAPER, ease_out((loc - 2.4) / 0.7) * fade, anchor="mm")
        self.text(dr, (W // 2, 1470), "Feelings are your guess.", "semi", 50, AMBER, ease_out((loc - 2.8) / 0.7) * fade, anchor="mm")
        self.footer(dr, self.src, fade)


# =========================================================================================== hands
class HandsShort(Short):
    title = "hands"

    def __init__(self, F, run: Run, video, s0, dur=12.0):
        super().__init__(F)
        self.r = run
        self.src = "NASA video, public domain  ·  Chris Cassidy on the ISS, May 2020  ·  analysis: face-engine"
        P = run.d["pose"]
        mid = np.nanmedian((P[:, 11, :2] + P[:, 12, :2]) / 2, 0)
        sw = float(np.nanmedian(run.S["shoulder_w"]))
        side = sw * 3.4
        self.crop = Crop(mid[0], mid[1] + sw * 0.35, side * 0.9, side * 0.9 * 1.0, run.d["W"], run.d["H"])
        self.H = run.S["_hands"]
        T = 0.0
        self.scenes.append((T, T + 3.0, self.s_hook, {"ts": s0}))
        T += 3.0
        self.scenes.append((T, T + dur, self.s_live, {"s0": s0}))
        self.audio_segs.append((T, video, s0, dur, 1.0))
        for e in run.ev:
            if s0 <= e.t0 <= s0 + dur and e.kind in ("palms_up", "face_touch", "gesture", "hands_still", "lean_in", "lean_back", "posture_shift"):
                self.sfx.append((T + e.t0 - s0, "ping" if e.kind != "hands_still" else "soft"))
        T += dur
        self.scenes.append((T, T + 5.0, self.s_stats, {}))
        self.sfx.append((T + 0.2, "soft"))
        T += 5.0
        self.scenes.append((T, T + 4.4, self.s_end, {}))

    def box(self):
        return (60, 420, W - 120, W - 120)

    def skeleton(self, img, ts, box, fade):
        i = self.r.idx(ts)
        P = self.r.d["pose"][i]
        lines = []
        for a, b in ARM_EDGES:
            if P[a, 3] > 0.5 and P[b, 3] > 0.5:
                lines.append(self.crop.map([P[a, :2], P[b, :2]], box))
        self.glow(img, lines, BLUE, 0.55 * fade, 3, dots=True)
        # hands, with a short motion trail of the index fingertip
        for j, col in ((0, TEAL), (1, AMBER)):
            h = self.H[i, j]
            if np.isnan(h[0, 0]):
                continue
            hl = [self.crop.map([h[a, :2], h[b, :2]], box) for a, b in HAND_EDGES]
            self.glow(img, hl, col, 0.9 * fade, 2)
            trail = []
            for k in range(max(0, i - 14), i + 1):
                p = self.H[k, j, 8, :2]
                if not np.isnan(p[0]):
                    trail.append(tuple(p))
            if len(trail) > 2:
                self.glow(img, [self.crop.map(trail, box)], col, 0.5 * fade, 4)

    def active(self, ts, kinds, pre=0.1, post=0.5):
        for e in self.r.ev:
            if e.kind in kinds and e.t0 - pre <= ts <= e.t1 + post:
                return e
        return None

    def s_hook(self, img, loc, dur, fade, ts):
        box = self.box()
        self.panel(img, self.r.clip.at(ts), self.crop, box, fade, dim=0.3)
        self.skeleton(img, ts, box, fade * 0.7)
        dr = ImageDraw.Draw(img)
        self.headline(dr, "face-engine  ·  live test", "What hands say\nin zero gravity", loc / 1.3 * fade, y=140)
        self.text(dr, (W // 2, 1560), "21 points per hand, 30 times a second.", "reg", 42, PAPER,
                  ease_out((loc - 0.9) / 0.8) * fade, anchor="mm")
        self.footer(dr, self.src, fade)

    def s_live(self, img, loc, dur, fade, s0):
        ts = s0 + loc
        box = self.box()
        self.panel(img, self.r.clip.at(ts), self.crop, box, fade)
        self.skeleton(img, ts, box, fade)
        dr = ImageDraw.Draw(img)
        labels = [("palms_up", "PALMS UP", GREEN, "open-hands gesture"), ("face_touch", "HAND TO FACE", ROSE, "self-touch"),
                  ("gesture", "BIG GESTURE", AMBER, "above his normal"), ("hands_still", "HANDS FREEZE", TEAL, "stillness"),
                  ("lean_in", "LEANS IN", BLUE, "head forward of shoulders"), ("lean_back", "LEANS BACK", BLUE, ""),
                  ("posture_shift", "POSTURE SHIFT", BLUE, "")]
        shown = None
        for kind, lab, col, sub in labels:
            e = self.active(ts, {kind}, post=1.0)
            if e:
                shown = (lab, col, sub)
                break
        if shown:
            self.text(dr, (W // 2, 170), "DETECTED", "mono", 26, shown[1], fade, anchor="mm", spacing=3)
            self.text(dr, (W // 2, 260), shown[0].title(), "bold", 80, shown[1], fade, anchor="mm")
            if shown[2]:
                self.text(dr, (W // 2, 340), shown[2], "reg", 36, MUTED, fade, anchor="mm")
            self.chip(img, (W // 2, box[1] + 36), shown[0], shown[1], fade, 30, "m")
        else:
            self.text(dr, (W // 2, 170), "TRACKING", "mono", 26, AMBER, fade, anchor="mm", spacing=3)
            self.text(dr, (W // 2, 260), "Hands + arms", "bold", 80, PAPER, fade, anchor="mm")
            self.text(dr, (W // 2, 340), "teal = his left, amber = his right", "reg", 36, MUTED, fade, anchor="mm")
        # gesture energy strip + palm meter
        self.energy(dr, ts, s0, fade)
        self.footer(dr, self.src, fade)

    def energy(self, dr, ts, s0, fade):
        x0, x1, y = 80, W - 80, 1500
        t = self.r.t
        lo, hi = ts - 8, ts + 0.5
        px = lambda tt: x0 + (tt - lo) / (hi - lo) * (x1 - x0)
        self.text(dr, (x0, y - 50), "HAND MOVEMENT", "mono", 22, MUTED, fade, spacing=2)
        sel = (t >= max(lo, s0)) & (t <= ts)
        ge = self.r.S["gesture_energy"][sel]
        top = max(1.0, float(np.nanpercentile(self.r.S["gesture_energy"], 97)))
        if sel.sum() > 1:
            pts = [(px(a), y + 110 - 110 * min(1.0, float(np.nan_to_num(v)) / top)) for a, v in zip(t[sel], ge)]
            dr.line(pts, fill=mix(AMBER, fade), width=4)
        b = self.r.R["base"].med["gesture_energy"]
        by = y + 110 - 110 * min(1.0, b / top)
        dr.line([(x0, by), (x1, by)], fill=mix((90, 94, 102), fade), width=1)
        self.text(dr, (x1, by - 8), "his normal", "reg", 22, MUTED, fade, anchor="rb")
        # palm orientation meter
        yy = y + 190
        self.text(dr, (x0, yy), "PALM FACING", "mono", 22, MUTED, fade, spacing=2)
        pu = self.r.val("palm_up", ts, 3)
        labels = ["down", "sideways", "up"]
        for k, lab in enumerate(labels):
            cx = x0 + 120 + k * 330
            on = np.isfinite(pu) and ((k == 0 and pu < -0.4) or (k == 1 and -0.4 <= pu <= 0.6) or (k == 2 and pu > 0.6))
            dr.rounded_rectangle([cx, yy + 40, cx + 280, yy + 100], 30, outline=mix(GREEN if on else GRID, fade),
                                 width=3, fill=mix((30, 46, 36) if on else INK, fade))
            self.text(dr, (cx + 140, yy + 70), lab, "semi", 34, GREEN if on else MUTED, fade, anchor="mm")

    def s_stats(self, img, loc, dur, fade):
        dr = ImageDraw.Draw(img)
        span = float(self.r.t[-1] - self.r.t[0])
        cnt = {}
        for e in self.r.ev:
            cnt[e.kind] = cnt.get(e.kind, 0) + 1
        ge = self.r.S["gesture_energy"]
        b = self.r.R["base"]
        above = float(np.nanmean(np.nan_to_num(ge) > b.med["gesture_energy"] + 2 * b.mad["gesture_energy"]))
        self.text(dr, (W // 2, 360), f"WHOLE {int(round(span / 60))}-MINUTE ANSWER", "mono", 28, AMBER, fade, anchor="mm", spacing=3)
        rows = [(str(cnt.get("gesture", 0)), "big gestures", AMBER), (str(cnt.get("palms_up", 0)), "palms-up moments", GREEN),
                (str(cnt.get("face_touch", 0)), "hand-to-face touches", ROSE), (str(cnt.get("lean_in", 0)), "leans toward camera", BLUE),
                (f"{above:.0%}", "of the time hands moved more than his normal", TEAL)]
        rows = [r for r in rows if r[0] not in ("0", "0%")][:4]
        for i, (n, lab, col) in enumerate(rows):
            a = ease_out((loc - 0.3 - 0.3 * i) / 0.6) * fade
            y = 560 + i * 220
            self.text(dr, (W // 2, y), n, "bold", 120, col, a, anchor="mm")
            self.text(dr, (W // 2, y + 86), lab, "reg", 40, PAPER, a, anchor="mm")
        self.footer(dr, self.src, fade)

    def s_end(self, img, loc, dur, fade):
        dr = ImageDraw.Draw(img)
        a = ease_out(loc / 0.8) * fade
        self.text(dr, (W // 2, 760), "Crossed arms can", "bold", 76, PAPER, a, anchor="mm")
        self.text(dr, (W // 2, 850), "just mean it's cold.", "bold", 76, AMBER, ease_out((loc - 0.4) / 0.8) * fade, anchor="mm")
        self.text(dr, (W // 2, 1000), "A gesture means something only when", "reg", 38, MUTED, ease_out((loc - 1.0) / 0.8) * fade, anchor="mm")
        self.text(dr, (W // 2, 1052), "it breaks the person's own pattern.", "reg", 38, MUTED, ease_out((loc - 1.2) / 0.8) * fade, anchor="mm")
        self.footer(dr, self.src, fade)


# =========================================================================================== audio + encode
def sfx_wave(kind):
    t = np.arange(int(SR * 0.5)) / SR
    if kind == "ping":
        w = 0.22 * np.sin(2 * np.pi * 1320 * t) * np.exp(-t * 14) + 0.12 * np.sin(2 * np.pi * 1980 * t) * np.exp(-t * 20)
    elif kind == "tick":
        w = 0.3 * np.sin(2 * np.pi * 880 * t) * np.exp(-t * 40)
    else:  # soft
        w = 0.14 * np.sin(2 * np.pi * 440 * t) * np.exp(-t * 6) + 0.08 * np.sin(2 * np.pi * 660 * t) * np.exp(-t * 7)
    return w.astype(np.float32)


def build_audio(short: Short, path: str):
    n = int(short.duration * SR) + SR
    out = np.zeros(n, np.float32)
    cache = {}
    for t0, video, s0, dur, gain in short.audio_segs:
        if dur <= 0 or gain <= 0:
            continue
        if video not in cache:
            raw = subprocess.run(["ffmpeg", "-v", "error", "-i", video, "-vn", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
                                 capture_output=True, check=True).stdout
            cache[video] = np.frombuffer(raw, np.float32)
        a = cache[video]
        seg = a[int(s0 * SR):int((s0 + dur) * SR)].copy()
        f = min(len(seg) // 4, int(0.08 * SR))
        if f > 0:
            seg[:f] *= np.linspace(0, 1, f)
            seg[-f:] *= np.linspace(1, 0, f)
        i = int(t0 * SR)
        out[i:i + len(seg)] += seg * gain
    for t, kind in short.sfx:
        w = sfx_wave(kind)
        i = int(t * SR)
        out[i:i + len(w)] += w[:max(0, min(len(w), n - i))]
    peak = np.max(np.abs(out)) + 1e-9
    out = out / max(1.0, peak / 0.9)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "-", path],
                   input=out.tobytes(), check=True)


def encode(short: Short, out: str, stills_dir: str | None = None):
    wav = out.replace(".mp4", ".wav")
    build_audio(short, wav)
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
           "-i", "-", "-i", wav, "-c:v", "libx264", "-preset", "medium", "-crf", "19", "-pix_fmt", "yuv420p",
           "-af", "loudnorm=I=-16:TP=-1.5:LRA=11", "-c:a", "aac", "-b:a", "160k", "-shortest", "-movflags", "+faststart", out]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    n = int(short.duration * FPS)
    for k in range(n):
        T = k / FPS
        fr = short.render(T)
        if stills_dir and k % (FPS * 3) == FPS:
            os.makedirs(stills_dir, exist_ok=True)
            fr.resize((W // 3, H // 3)).save(os.path.join(stills_dir, f"{short.title}_{T:05.1f}.jpg"), quality=80)
        p.stdin.write(fr.tobytes())
    p.stdin.close()
    p.wait()
    os.remove(wav)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="/tmp")
    ap.add_argument("--clips", default="/home/user/clips")
    ap.add_argument("--fonts", default="/tmp/fonts")
    ap.add_argument("--out", default="delivery/shorts")
    ap.add_argument("--which", default="predict,muscles,hands")
    ap.add_argument("--stills", default=None)
    ap.add_argument("--predict-run", default="wiseman_a")
    ap.add_argument("--muscles-run", default="wiseman_a")
    ap.add_argument("--hands-run", default="cassidy_a")
    ap.add_argument("--hands-start", type=float, default=None)
    ap.add_argument("--plan", action="store_true", help="print the chosen moments and exit")
    a = ap.parse_args()
    F = Fonts(a.fonts)
    os.makedirs(a.out, exist_ok=True)
    runs = {}

    def run(name):
        if name not in runs:
            runs[name] = Run(os.path.join(a.runs, f"run_{name}"), os.path.join(a.clips, f"{name}.mp4"))
        return runs[name]

    for which in a.which.split(","):
        if which == "predict":
            r = run(a.predict_run)
            s = PredictShort(F, r, os.path.join(a.clips, f"{a.predict_run}.mp4"))
            info = {"score": s.score, "moments": [e.as_dict() for e in s.moments]}
        elif which == "muscles":
            r = run(a.muscles_run)
            s = MusclesShort(F, r, os.path.join(a.clips, f"{a.muscles_run}.mp4"))
            info = {"picks": [e.as_dict() for e in s.picks]}
        else:
            r = run(a.hands_run)
            s0 = a.hands_start
            if s0 is None:
                # densest 12 s window of hand events
                ks = {"palms_up", "face_touch", "gesture"}
                ts = np.array([e.t0 for e in r.ev if e.kind in ks])
                best, s0 = -1, float(r.t[0]) + 5
                for x in np.arange(r.t[0] + 2, r.t[-1] - 14, 0.5):
                    c = ((ts >= x + 1) & (ts <= x + 11)).sum()
                    if c > best:
                        best, s0 = c, float(x)
            s = HandsShort(F, r, os.path.join(a.clips, f"{a.hands_run}.mp4"), s0)
            info = {"start": s0}
        print(which, f"{s.duration:.1f}s", json.dumps(info, default=str))
        if not a.plan:
            out = encode(s, os.path.join(a.out, f"face_engine_short_{which}.mp4"), a.stills)
            print("->", out)


if __name__ == "__main__":
    main()
