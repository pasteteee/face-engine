"""Render the face-engine test video (1920x1080, 30 fps, ~70 s).

Sections: title -> face while talking -> listening -> compare chart -> lips -> phrase chart ->
fingers on a phone -> what the model reads. All numbers on screen come from the engine runs.

  python demo/render_test.py --clips /home/user/clips --fonts /tmp/fonts --out delivery/engine-test/face_engine_test.mp4
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fengine import extract as X  # noqa: E402
from fengine import hands as HN  # noqa: E402
from fengine import lips as L  # noqa: E402
from fengine import report as RP  # noqa: E402
from fengine import signals as SG  # noqa: E402

W, H, FPS = 1920, 1080, 30
INK = (16, 18, 22)
PAPER = (238, 232, 220)
MUTED = (150, 146, 138)
AMBER = (242, 170, 76)
TEAL = (88, 196, 182)
ROSE = (232, 112, 112)
GRID = (44, 47, 54)


def ease(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def ease_out(x):
    x = min(1.0, max(0.0, x))
    return 1 - (1 - x) ** 3


class Fonts:
    def __init__(self, d):
        self.d = d
        self.cache = {}

    def get(self, kind, size):
        k = (kind, size)
        if k not in self.cache:
            if kind == "mono":
                f = ImageFont.truetype(os.path.join(self.d, "IBMPlexMono-500.woff2"), size)
            elif kind == "serif":
                f = ImageFont.truetype(os.path.join(self.d, "Newsreader-opsz-italic.woff2"), size)
                f.set_variation_by_name("Italic")
            else:
                f = ImageFont.truetype(os.path.join(self.d, "Archivo-wdth-wght.woff2"), size)
                f.set_variation_by_name({"bold": "Bold", "semi": "SemiBold", "reg": "Regular", "light": "Light"}[kind])
            self.cache[k] = f
        return self.cache[k]


def background():
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    r = np.hypot((xx - W * 0.45) / W, (yy - H * 0.4) / H)
    v = np.clip(1.0 - r * 0.55, 0.55, 1.0)[..., None]
    base = np.array(INK, np.float32) * v + np.array([6, 6, 8], np.float32) * (1 - v)
    noise = np.random.default_rng(3).normal(0, 1.6, (H, W, 1))
    return Image.fromarray(np.clip(base + noise, 0, 255).astype(np.uint8))


def rounded(img: Image.Image, r: int) -> Image.Image:
    m = Image.new("L", img.size, 0)
    ImageDraw.Draw(m).rounded_rectangle([0, 0, img.size[0] - 1, img.size[1] - 1], r, fill=255)
    out = img.convert("RGBA")
    out.putalpha(m)
    return out


class Clip:
    def __init__(self, path):
        self.cap = cv2.VideoCapture(path)
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.pos = -1
        self.frame = None

    def at(self, t):
        idx = int(round(t * self.fps))
        if idx != self.pos:
            if idx < self.pos or idx > self.pos + 5:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                self.pos = idx - 1
            while self.pos < idx:
                ok, f = self.cap.read()
                if not ok:
                    break
                self.frame = f
                self.pos += 1
        return Image.fromarray(cv2.cvtColor(self.frame, cv2.COLOR_BGR2RGB))


# ---------------------------------------------------------------------------------------------
class Demo:
    def __init__(self, clips, fonts):
        self.F = Fonts(fonts)
        self.bg = background()
        self.clips = clips
        # interview
        d = X.load(os.path.join(clips, "epps.npz"))
        words = json.load(open(os.path.join(clips, "epps_words.json")))
        self.ep = RP.analyse(d, None, words)
        self.ep_d = d
        self.words = [w for s in words for w in s["words"]]
        self.epS = self.ep["S"]
        self.ep_clip = Clip(os.path.join(clips, "epps_60_180.mp4"))
        self.blinks = [e.t0 for e in self.ep["events"] if e.kind == "blink"]
        # talk vs listen numbers (for the chart)
        t = self.epS["t"]

        def stats(a, b):
            sel = (t >= a) & (t < b)
            n = sum(a <= x < b for x in self.blinks)
            return {"smile": float(np.nanmean(self.epS["smile"][sel])),
                    "blinks": n / (b - a) * 60,
                    "brows": float(np.nanmean(self.epS["brow_raise"][sel])),
                    "lips": float(np.mean(self.epS["speech"][sel] > 0.25))}
        self.cmp = [("Cave story", stats(0, 84)), ("Listening", stats(88.5, 102)), ("Her answer", stats(103, 120))]
        # lips: phrase check
        self.lip_seg = (65.6, 67.9)
        cands = ["we would do similar things on the moon", "I slept there five nights",
                 "and perform the mission", "it's an underground world", "as a team to keep each other safe"]
        Xa = L.articulation(d, self.epS)
        self.lip_res = L.score_phrases(d, self.epS, *self.lip_seg, cands, Xa)
        self.lip_true = cands[0]
        P = L.viseme_probs(d, self.epS)
        sel = (t >= self.lip_seg[0] - 0.3) & (t <= self.lip_seg[1] + 0.3)
        self.visemes = [(v, a, b) for v, a, b in L.viseme_track(P[sel], t[sel]) if v != "_"]
        # phones
        self.ph = {}
        for vid in ("42133", "41173"):
            dd = X.load(os.path.join(clips, f"out_{vid}", "tracks.npz"))
            S = SG.compute(dd)
            acts = HN.screen_actions(S)
            A = HN.screen_activity(S)
            self.ph[vid] = {"S": S, "acts": acts, "act": np.fmax(A["bottom"], A["top"]),
                            "clip": Clip(os.path.join(clips, "mk", f"{vid}.mp4"))}

        # timeline (seconds in the final video)
        self.sections = [
            ("title", 0.0, 4.5),
            ("face", 4.5, 20.5, 12.0),        # source t0 in interview
            ("listen", 20.5, 34.5, 88.2),
            ("compare", 34.5, 41.0),
            ("lips", 41.0, 50.0),
            ("phrase", 50.0, 57.0),
            ("scroll", 57.0, 67.5, 0.0),
            ("typing", 67.5, 78.5, 4.0),
            ("report", 78.5, 86.0),
        ]
        self.duration = self.sections[-1][2]

    # ---------------- drawing helpers ----------------
    def text(self, dr, xy, s, kind="semi", size=40, fill=PAPER, alpha=1.0, anchor="la", spacing=0):
        f = self.F.get(kind, size)
        c = tuple(int(v * alpha + INK[i] * (1 - alpha)) for i, v in enumerate(fill[:3]))
        if spacing:
            x, y = xy
            for ch in s:
                dr.text((x, y), ch, font=f, fill=c, anchor=anchor)
                x += f.getlength(ch) + spacing
            return
        dr.text(xy, s, font=f, fill=c, anchor=anchor)

    def header(self, dr, kicker, title, a, x=1240, y=150, sub=None):
        k = ease_out(a * 2.5)
        self.text(dr, (x, y), kicker.upper(), "mono", 22, AMBER, k, spacing=3)
        dy = int((1 - ease_out(a * 2.2)) * 18)
        lines = title.split("\n")
        for i, ln in enumerate(lines):
            self.text(dr, (x, y + 40 + i * 62 + dy), ln, "semi", 54, PAPER, ease_out(a * 2.2 - 0.1 * i))
        if sub:
            yy = y + 40 + len(lines) * 62 + 18
            for i, ln in enumerate(sub.split("\n")):
                self.text(dr, (x, yy + i * 36), ln, "reg", 27, MUTED, ease_out(a * 2 - 0.3))

    def chip(self, img, xy, label, color, alpha):
        if alpha <= 0.01:
            return
        f = self.F.get("mono", 22)
        w = int(f.getlength(label)) + 34
        layer = Image.new("RGBA", (w, 44), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        d.rounded_rectangle([0, 0, w - 1, 43], 22, fill=(*INK, int(220 * alpha)), outline=(*color, int(255 * alpha)), width=2)
        d.text((17, 22), label, font=f, fill=(*color, int(255 * alpha)), anchor="lm")
        img.alpha_composite(layer, (int(xy[0]), int(xy[1] + (1 - alpha) * 10)))

    def glow_lines(self, img, polylines, color, alpha, width=3, box=None):
        if alpha <= 0.01 or not polylines:
            return
        pts = np.concatenate([np.array(p) for p in polylines])
        x0, y0 = pts.min(0) - 30
        x1, y1 = pts.max(0) + 30
        x0, y0 = max(0, int(x0)), max(0, int(y0))
        x1, y1 = min(W, int(x1)), min(H, int(y1))
        if x1 <= x0 or y1 <= y0:
            return
        layer = Image.new("RGBA", (x1 - x0, y1 - y0), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        for p in polylines:
            d.line([(px - x0, py - y0) for px, py in p], fill=(*color, int(255 * alpha)), width=width * 3, joint="curve")
        g = layer.filter(ImageFilter.GaussianBlur(8))
        d2 = ImageDraw.Draw(g)
        for p in polylines:
            d2.line([(px - x0, py - y0) for px, py in p], fill=(*color, int(255 * alpha)), width=width, joint="curve")
        img.alpha_composite(g, (x0, y0))

    def video_panel(self, img, frame, box, r=26, alpha=1.0, zoom=None):
        x, y, w, h = box
        if zoom:  # zoom = (cx, cy, scale) in source pixels
            cx, cy, s = zoom
            fw, fh = frame.size
            cw, ch = fw / s, fh / s
            l = min(max(0, cx - cw / 2), fw - cw)
            t = min(max(0, cy - ch / 2), fh - ch)
            frame = frame.crop((int(l), int(t), int(l + cw), int(t + ch)))
        fr = frame.resize((w, h), Image.LANCZOS)
        fr = rounded(fr, r)
        if alpha < 1:
            a = fr.getchannel("A").point(lambda v: int(v * alpha))
            fr.putalpha(a)
        shadow = Image.new("RGBA", (w + 80, h + 80), (0, 0, 0, 0))
        ImageDraw.Draw(shadow).rounded_rectangle([40, 50, w + 40, h + 40], r, fill=(0, 0, 0, int(120 * alpha)))
        img.alpha_composite(shadow.filter(ImageFilter.GaussianBlur(18)), (x - 40, y - 40))
        img.alpha_composite(fr, (x, y))

    # ---------------- sections ----------------
    def render(self, T):
        img = self.bg.copy().convert("RGBA")
        for sec in self.sections:
            name, a, b = sec[:3]
            if a <= T < b:
                loc = T - a
                fade = min(ease((loc) / 0.45), ease((b - T) / 0.45)) if name != "title" else ease((b - T) / 0.5)
                getattr(self, "s_" + name)(img, loc, b - a, sec, fade)
                break
        return img.convert("RGB")

    def s_title(self, img, loc, dur, sec, fade):
        dr = ImageDraw.Draw(img)
        a = ease_out(loc / 1.2) * fade
        self.text(dr, (W // 2, 420), "FACE-ENGINE  ·  TEST RUN", "mono", 26, AMBER, a, anchor="mm")
        self.text(dr, (W // 2, 520), "What a camera can read", "bold", 92, PAPER, ease_out((loc - 0.3) / 1.2) * fade, anchor="mm")
        self.text(dr, (W // 2, 620), "face  ·  eyes  ·  lips  ·  fingers", "serif", 46, MUTED, ease_out((loc - 0.7) / 1.2) * fade, anchor="mm")
        # thin line growing
        lw = int(360 * ease_out((loc - 0.5) / 1.5))
        if lw > 0:
            dr.line([(W // 2 - lw, 690), (W // 2 + lw, 690)], fill=tuple(int(c * fade + INK[i] * (1 - fade)) for i, c in enumerate(GRID)), width=2)

    # interview helpers
    def face_pts(self, ts, ids, box, zoom=None):
        S = self.ep_d
        i = int(np.clip(np.searchsorted(self.epS["t"], ts), 0, len(self.epS["t"]) - 1))
        p = S["face"][i][ids, :2]
        if np.isnan(p).any():
            return None
        x, y, w, h = box
        fw, fh = self.ep_d["W"], self.ep_d["H"]
        if zoom:
            cx, cy, s = zoom
            cw, ch = fw / s, fh / s
            l = min(max(0, cx - cw / 2), fw - cw)
            t = min(max(0, cy - ch / 2), fh - ch)
            p = (p - [l, t]) * [w / cw, h / ch] + [x, y]
        else:
            p = p * [w / fw, h / fh] + [x, y]
        return [tuple(q) for q in p]

    BROW_L = [336, 296, 334, 293, 300]
    BROW_R = [70, 63, 105, 66, 107]
    LIPS_OUT = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146, 61]
    LIPS_IN = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95, 78]
    EYE_L = [362, 385, 387, 263, 373, 380, 362]
    EYE_R = [33, 160, 158, 133, 153, 144, 33]

    def event_alpha(self, kinds, ts, pre=0.15, post=0.6):
        best = 0.0
        for e in self.ep["events"]:
            if e.kind in kinds and e.t0 - pre <= ts <= e.t1 + post:
                v = min(ease((ts - e.t0 + pre) / pre), ease((e.t1 + post - ts) / post))
                best = max(best, v)
        return best

    def strip(self, img, dr, ts, t0, x, y, w, rows, span=8.0, fade=1.0):
        """Scrolling timeline under the video: rows of (label, kind, color)."""
        t = self.epS["t"]
        for r, (label, key, color) in enumerate(rows):
            yy = y + r * 54
            self.text(dr, (x, yy + 4), label.upper(), "mono", 18, MUTED, fade, spacing=1)
            lx = x + 190
            dr.line([(lx, yy + 30), (lx + w - 190, yy + 30)], fill=GRID, width=1)
            lo, hi = ts - span * 0.75, ts + span * 0.25
            px = lambda tt: lx + (tt - lo) / (hi - lo) * (w - 190)
            if key == "speech":
                sel = (t >= max(lo, t0)) & (t <= ts)
                xs, vs = t[sel], self.epS["speech"][sel]
                pts = [(px(a), yy + 40 - 26 * v) for a, v in zip(xs, vs)]
                if len(pts) > 1:
                    dr.line(pts, fill=color, width=3)
            elif key == "blink":
                for bt in self.blinks:
                    if max(lo, t0) <= bt <= ts:
                        xx = px(bt)
                        dr.line([(xx, yy + 14), (xx, yy + 42)], fill=color, width=3)
            else:
                for e in self.ep["events"]:
                    if e.kind in key and e.t1 >= max(lo, t0) and e.t0 <= ts:
                        a, b = px(max(e.t0, max(lo, t0))), px(min(e.t1, ts))
                        dr.rounded_rectangle([a, yy + 20, max(a + 6, b), yy + 40], 6, fill=color)
            nx = px(ts)
            dr.line([(nx, y - 6), (nx, y + len(rows) * 54 - 10)], fill=(90, 94, 102), width=1)

    def s_face(self, img, loc, dur, sec, fade):
        ts = sec[3] + loc
        box = (90, 170, 1056, 594)
        self.video_panel(img, self.ep_clip.at(ts), box, alpha=fade)
        dr = ImageDraw.Draw(img)
        ab = self.event_alpha({"brow_raise", "brow_inner"}, ts) * fade
        for ids in (self.BROW_L, self.BROW_R):
            p = self.face_pts(ts, ids, box)
            if p:
                self.glow_lines(img, [p], AMBER, ab, 3)
        # eyes flash on blink
        bl = max([max(0, 1 - abs(ts - b) / 0.25) for b in self.blinks if abs(ts - b) < 0.25] + [0]) * fade
        for ids in (self.EYE_L, self.EYE_R):
            p = self.face_pts(ts, ids, box)
            if p:
                self.glow_lines(img, [p], TEAL, bl, 2)
        sm = self.event_alpha({"smile"}, ts) * fade
        p = self.face_pts(ts, self.LIPS_OUT, box)
        if p:
            self.glow_lines(img, [p], ROSE, max(sm, 0.0), 2)
        self.header(dr, "01 · face while talking", "Compared with\nherself", loc / 2.5 * fade + 0 * fade,
                    sub="The engine learns her normal face\nfirst, then flags what stands out.")
        # counters
        n_bl = sum(sec[3] <= b <= ts for b in self.blinks)
        n_br = sum(1 for e in self.ep["events"] if e.kind == "brow_raise" and sec[3] <= e.t0 <= ts)
        y0 = 520
        for i, (lab, val, col) in enumerate([("blinks", n_bl, TEAL), ("brow raises", n_br, AMBER)]):
            a = ease_out((loc - 1.0 - 0.3 * i) / 0.8) * fade
            self.text(dr, (1240, y0 + i * 110), f"{val}", "bold", 72, col, a)
            self.text(dr, (1340, y0 + 22 + i * 110), lab, "reg", 28, MUTED, a)
        if ab > 0.3:
            self.chip(img, (box[0] + 30, box[1] + 30), "BROWS UP  ·  emphasis", AMBER, ab)
        self.strip(img, dr, ts, sec[3], 90, 815, 1056, [("lips talking", "speech", TEAL), ("blinks", "blink", TEAL),
                                                         ("brows up", {"brow_raise"}, AMBER)], fade=fade)
        self.caption(dr, ts, fade)

    def caption(self, dr, ts, fade, y=1010):
        ws = [w for w in self.words if ts - 2.2 <= w["t0"] <= ts]
        line = " ".join(w["w"] for w in ws[-9:])
        if line:
            self.text(dr, (618, y), line, "serif", 34, PAPER, 0.85 * fade, anchor="mm")

    def s_listen(self, img, loc, dur, sec, fade):
        ts = sec[3] + loc
        box = (90, 170, 1056, 594)
        self.video_panel(img, self.ep_clip.at(ts), box, alpha=fade)
        dr = ImageDraw.Draw(img)
        sp = float(self.epS["speech"][min(len(self.epS["t"]) - 1, np.searchsorted(self.epS["t"], ts))])
        p = self.face_pts(ts, self.LIPS_OUT, box)
        if p:
            self.glow_lines(img, [p], TEAL if sp < 0.25 else ROSE, 0.45 * fade, 1)
        speaking = ts > 102.6
        self.header(dr, "02 · listening", "Lips still,\nsmile up", loc / 2.5 * fade,
                    sub="The interviewer asks what being the\nfirst woman on the Moon would mean.")
        st = "LIPS: TALKING" if speaking else "LIPS: STILL  ·  LISTENING"
        self.chip(img, (box[0] + 30, box[1] + 30), st, ROSE if speaking else TEAL, fade)
        # smile meter
        i = min(len(self.epS["t"]) - 1, int(np.searchsorted(self.epS["t"], ts)))
        sm = float(np.nanmean(self.epS["smile"][max(0, i - 8):i + 1]))
        a = ease_out((loc - 0.8) / 0.8) * fade
        self.text(dr, (1240, 540), "SMILE", "mono", 22, MUTED, a, spacing=2)
        bx, by, bw = 1240, 580, 560
        dr.rounded_rectangle([bx, by, bx + bw, by + 18], 9, fill=GRID)
        base = self.ep["base"].med["smile"]
        dr.rounded_rectangle([bx, by, bx + max(18, int(bw * min(1, sm))), by + 18], 9, fill=ROSE)
        mx = bx + int(bw * base)
        dr.line([(mx, by - 10), (mx, by + 28)], fill=PAPER, width=2)
        self.text(dr, (mx, by + 40), "her baseline", "reg", 22, MUTED, a, anchor="ma")
        self.strip(img, dr, ts, sec[3], 90, 815, 1056, [("lips talking", "speech", TEAL), ("blinks", "blink", TEAL),
                                                         ("smile", {"smile"}, ROSE)], fade=fade)
        self.caption(dr, ts, fade)

    def s_compare(self, img, loc, dur, sec, fade):
        dr = ImageDraw.Draw(img)
        self.text(dr, (160, 140), "WHAT CHANGED", "mono", 24, AMBER, fade, spacing=3)
        self.text(dr, (160, 185), "Same person, three moments", "semi", 60, PAPER, fade)
        metrics = [("Smile", "smile", 1.0, ROSE, "{:.0%}"), ("Blinks per minute", "blinks", 80, TEAL, "{:.0f}"),
                   ("Brows up", "brows", 0.5, AMBER, "{:.0%}")]
        colx = [160, 740, 1320]
        for mi, (lab, key, mx, col, fmt) in enumerate(metrics):
            x0 = colx[mi]
            self.text(dr, (x0, 330), lab, "semi", 34, PAPER, ease_out((loc - 0.2 * mi) / 0.6) * fade)
            for gi, (gname, st) in enumerate(self.cmp):
                a = ease_out((loc - 0.4 - 0.2 * mi - 0.12 * gi) / 0.8) * fade
                v = st[key]
                y = 400 + gi * 150
                bw = int(430 * min(1, v / mx) * a)
                dr.rounded_rectangle([x0, y + 40, x0 + 430, y + 76], 18, fill=GRID)
                hl = gname == "Listening"
                c = col if hl else tuple(int(c * 0.55 + INK[i] * 0.45) for i, c in enumerate(col))
                if bw > 0:
                    dr.rounded_rectangle([x0, y + 40, x0 + max(36, bw), y + 76], 18, fill=c)
                self.text(dr, (x0, y), gname, "reg", 26, PAPER if hl else MUTED, a)
                self.text(dr, (x0 + 430, y), fmt.format(v), "mono", 26, PAPER if hl else MUTED, a, anchor="ra")
        self.text(dr, (160, 900), "Listening to the question: smile triples, blinks drop by a third.",
                  "serif", 40, PAPER, ease_out((loc - 1.6) / 0.8) * fade)
        self.text(dr, (160, 955), "Measured movement, not a mind-reading. The engine reports changes, the reader explains them.",
                  "reg", 24, MUTED, ease_out((loc - 2.2) / 0.8) * fade)

    def s_lips(self, img, loc, dur, sec, fade):
        a0, a1 = self.lip_seg
        # play the phrase at real speed twice, second time at 0.6x
        if loc < 3.2:
            ts = a0 - 0.4 + loc
        else:
            ts = a0 - 0.4 + (loc - 3.2) * 0.55
        ts = min(ts, a1 + 0.4)
        i = int(np.searchsorted(self.epS["t"], ts))
        mouth = self.ep_d["face"][min(i, len(self.epS["t"]) - 1)][[13, 14, 61, 291], :2]
        cx, cy = np.nanmean(mouth[:, 0]), np.nanmean(mouth[:, 1])
        box = (90, 170, 1056, 594)
        zoom = (cx, cy - 10, 5.0)
        self.video_panel(img, self.ep_clip.at(ts), box, alpha=fade, zoom=zoom)
        for ids, col in ((self.LIPS_OUT, PAPER), (self.LIPS_IN, ROSE)):
            p = self.face_pts(ts, ids, box, zoom)
            if p:
                self.glow_lines(img, [p], col, 0.75 * fade, 2)
        dr = ImageDraw.Draw(img)
        self.header(dr, "03 · lips", "Reading the\nmouth shapes", loc / 2.5 * fade,
                    sub="Each sound has a visible shape.\nThe engine tracks them frame by frame.")
        # viseme ribbon
        y = 820
        lo, hi = a0 - 0.4, a1 + 0.4
        px = lambda tt: 90 + (tt - lo) / (hi - lo) * 1056
        dr.line([(90, y + 70), (1146, y + 70)], fill=GRID, width=1)
        f = self.F.get("mono", 30)
        for v, va, vb in self.visemes:
            if va <= ts:
                aa = ease_out((ts - va) / 0.25) * fade
                x = px(va)
                col = {"A": AMBER, "E": AMBER, "O": TEAL, "W": TEAL, "M": ROSE, "F": ROSE}.get(v, MUTED)
                dr.rounded_rectangle([x, y + 18, max(x + 4, px(vb)), y + 30], 5, fill=col)
                dr.text((x, y + 40), v, font=f, fill=tuple(int(c * aa + INK[k] * (1 - aa)) for k, c in enumerate(col)))
        self.text(dr, (90, y - 20), "MOUTH SHAPES", "mono", 18, MUTED, fade, spacing=1)
        ws = [w for w in self.words if a0 - 0.2 <= w["t0"] <= min(ts, a1)]
        for w in ws:
            x = px(w["t0"])
            self.text(dr, (x, y + 95), w["w"], "serif", 32, PAPER, ease_out((ts - w["t0"]) / 0.3) * fade)
        self.text(dr, (1240, 560), "M  lips closed   F  lip to teeth", "mono", 22, ROSE, ease_out((loc - 1) / 0.8) * fade)
        self.text(dr, (1240, 600), "O W  rounded     A E  open, spread", "mono", 22, TEAL, ease_out((loc - 1.2) / 0.8) * fade)
        if loc > 3.2:
            self.chip(img, (box[0] + 30, box[1] + 30), "0.55x", PAPER, ease((loc - 3.2) / 0.3) * fade)

    def s_phrase(self, img, loc, dur, sec, fade):
        dr = ImageDraw.Draw(img)
        self.text(dr, (160, 140), "LIP CHECK", "mono", 24, AMBER, fade, spacing=3)
        self.text(dr, (160, 185), "Which phrase fits her lips?", "semi", 60, PAPER, fade)
        self.text(dr, (160, 262), "Sound off. A small model suggests phrases, the engine scores the fit.",
                  "reg", 28, MUTED, fade)
        res = self.lip_res
        for k, r in enumerate(res):
            y = 360 + k * 92
            a = ease_out((loc - 0.3 - 0.15 * k) / 0.7) * fade
            win = r["text"] == self.lip_true
            col = TEAL if win else (80, 84, 92)
            bw = int(620 * max(0.04, r["fit"]) * ease_out((loc - 0.9 - 0.1 * k) / 1.0))
            self.text(dr, (160, y + 12), f'"{r["text"]}"', "serif", 36, PAPER if win else MUTED, a)
            dr.rounded_rectangle([1000, y + 14, 1620, y + 46], 16, fill=GRID)
            if bw > 0:
                dr.rounded_rectangle([1000, y + 14, 1000 + max(32, bw), y + 46], 16, fill=col)
            if win and loc > 2.0:
                self.text(dr, (1650, y + 30), "what she said", "mono", 22, TEAL, ease((loc - 2.0) / 0.4) * fade, anchor="lm")
        a = ease_out((loc - 2.6) / 0.8) * fade
        self.text(dr, (160, 870), "On 32 phrases from this interview:", "reg", 30, MUTED, a)
        for i, (big, small, col) in enumerate([("53%", "right on the first guess", TEAL), ("82%", "in the top two", PAPER),
                                               ("20%", "by pure chance", MUTED)]):
            aa = ease_out((loc - 3.0 - 0.25 * i) / 0.7) * fade
            x = 160 + i * 520
            self.text(dr, (x, 915), big, "bold", 64, col, aa)
            self.text(dr, (x + 170, 945), small, "reg", 28, MUTED, aa)

    def phone_section(self, img, loc, dur, sec, fade, vid, kicker, title, sub):
        P = self.ph[vid]
        ts = sec[3] + loc
        S = P["S"]
        frame = P["clip"].at(ts)
        box = (180, 70, 524, 932)
        self.video_panel(img, frame, box, alpha=fade)
        dr = ImageDraw.Draw(img)
        # phone outline
        i = min(len(S["t"]) - 1, int(np.searchsorted(S["t"], ts)))
        pb = S["_phone"][i]
        cur = [e for e in P["acts"] if e.t0 - 0.15 <= ts <= e.t1 + 0.35]
        col = {"scroll": TEAL, "swipe": TEAL, "typing": AMBER, "tap": ROSE}
        self.header(dr, kicker, title, loc / 2.5 * fade, x=860, y=140, sub=sub)
        # live label
        if cur:
            e = cur[0]
            lab = {"scroll": "SCROLL", "swipe": "SWIPE", "typing": "TYPING", "tap": "TAP"}[e.kind]
            self.chip(img, (box[0] + 24, box[1] + 24), lab, col[e.kind], fade)
        # activity strip with labelled segments
        sx0, sx1, sy = 860, 1800, 640
        t = S["t"]
        span = (sec[3], sec[3] + dur)
        px = lambda tt: sx0 + (tt - span[0]) / (span[1] - span[0]) * (sx1 - sx0)
        self.text(dr, (sx0, sy - 70), "FINGER MOTION ON THE SCREEN", "mono", 18, MUTED, fade, spacing=1)
        dr.line([(sx0, sy + 60), (sx1, sy + 60)], fill=GRID, width=1)
        sel = (t >= span[0]) & (t <= ts)
        act = P["act"][sel]
        if sel.sum() > 1:
            pts = [(px(a), sy + 60 - min(1.6, v) / 1.6 * 110) for a, v in zip(t[sel], act)]
            dr.line(pts, fill=(120, 124, 132), width=2)
        for e in P["acts"]:
            if span[0] <= e.t0 <= ts:
                a, b = px(e.t0), px(min(e.t1, ts))
                c = col[e.kind]
                if e.kind == "tap":
                    dr.ellipse([a - 7, sy + 78, a + 7, sy + 92], fill=c)
                else:
                    dr.rounded_rectangle([a, sy + 78, max(a + 8, b), sy + 92], 7, fill=c)
                    if ts - e.t0 > 0.3:
                        lab = {"scroll": f"scroll · {e.detail.get('strokes', '')} strokes", "swipe": "swipe",
                               "typing": f"typing · {e.detail.get('taps', '')} taps"}[e.kind]
                        self.text(dr, (a, sy + 104), lab, "mono", 20, c, ease((ts - e.t0 - 0.3) / 0.4) * fade)
        nx = px(ts)
        dr.line([(nx, sy - 50), (nx, sy + 96)], fill=(90, 94, 102), width=1)
        inside = [e for e in P["acts"] if span[0] <= e.t0 and e.t1 <= ts]
        n_tap = sum(1 for e in inside if e.kind == "tap")
        for e in P["acts"]:   # typing taps count up while the burst is running
            if e.kind == "typing" and span[0] <= e.t0 <= ts:
                n_tap += int(round(e.detail.get("taps", 0) * min(1.0, (ts - e.t0) / max(0.1, e.t1 - e.t0))))
        n_scr = sum(int(e.detail.get("strokes", 1)) for e in inside if e.kind in ("scroll", "swipe"))
        y0 = 830
        for i, (lab, val, c) in enumerate([("scroll strokes", n_scr, TEAL), ("taps", n_tap, AMBER)]):
            a = ease_out((loc - 0.8 - 0.3 * i) / 0.8) * fade
            self.text(dr, (860 + i * 420, y0), f"{val}", "bold", 72, c, a)
            self.text(dr, (860 + i * 420 + 110, y0 + 24), lab, "reg", 28, MUTED, a)

    def s_scroll(self, img, loc, dur, sec, fade):
        self.phone_section(img, loc, dur, sec, fade, "42133", "04 · fingers", "Scrolling a shop",
                           "No finger tracking needed: the engine\nwatches motion inside the screen.")

    def s_typing(self, img, loc, dur, sec, fade):
        self.phone_section(img, loc, dur, sec, fade, "41173", "04 · fingers", "Typing a message",
                           "Quick taps in the keyboard zone\nturn into a typing burst.")

    def report_lines(self):
        R, q, b = self.ep, self.ep["quality"], self.ep["base"]
        fm = RP._fmt_t
        sm = [e for e in R["events"] if e.kind == "smile" and 88 <= e.t0 <= 102]
        sp = [e for e in R["events"] if e.kind == "speech_pause"]
        top = self.lip_res[0]
        p1 = self.ph["42133"]["acts"]
        p2 = self.ph["41173"]["acts"]
        scr = [e for e in p1 if e.kind == "scroll"]
        typ = [e for e in p2 if e.kind == "typing"]
        return [
            f"baseline {fm(b.t0)}-{fm(b.t1)} | face reliability {q['face_reliability']} | lips {q['lip_reliability']}",
            f"blink rate {b.blink_rate:.0f}/min, smile {b.med['smile']:.2f}, head yaw {b.med['head_yaw']:+.0f} deg",
            "listening: " + "   ".join(f"{fm(e.t0)} smile (z {e.strength:.1f})" for e in sm[:2]),
            f"{len(sp)} pauses in speech; longest {max(e.t1 - e.t0 for e in sp):.1f} s",
            f'lip check {fm(self.lip_seg[0])}-{fm(self.lip_seg[1])} -> "{top["text"]}"',
            f"phone: scroll x{len(scr)} ({sum(e.detail['strokes'] for e in scr)} strokes); "
            f"typing x{len(typ)} ({sum(e.detail['taps'] for e in typ)} taps)",
        ]

    def s_report(self, img, loc, dur, sec, fade):
        dr = ImageDraw.Draw(img)
        self.text(dr, (160, 140), "WHAT A SMALL MODEL READS", "mono", 24, AMBER, fade, spacing=3)
        self.text(dr, (160, 185), "Two minutes of video, one page of facts", "semi", 60, PAPER, fade)
        lines = self.report_lines()
        card = (160, 300, 1600, 520)
        dr.rounded_rectangle([card[0], card[1], card[0] + card[2], card[1] + card[3]], 24, fill=(26, 28, 34), outline=GRID, width=2)
        for i, ln in enumerate(lines):
            a = ease_out((loc - 0.4 - 0.25 * i) / 0.6) * fade
            self.text(dr, (card[0] + 50, card[1] + 50 + i * 72), ln, "mono", 30, PAPER if i % 2 == 0 else MUTED, a)
        self.text(dr, (W // 2, 900), "Measure first. Interpret second. Never a verdict.", "serif", 46, PAPER,
                  ease_out((loc - 2.4) / 0.8) * fade, anchor="mm")
        self.text(dr, (W // 2, 975), "Footage: NASA (public domain) · Mixkit free stock", "reg", 22, MUTED,
                  ease_out((loc - 3) / 0.8) * fade, anchor="mm")


# ---------------------------------------------------------------------------------------------
def music(duration, sr=48000):
    """Soft pad: four slow chords, gentle filtered noise air, low pulse. Generated in code."""
    t = np.arange(int(duration * sr)) / sr
    chords = [[57, 60, 64, 67], [53, 57, 60, 64], [55, 59, 62, 67], [52, 55, 59, 64]]  # Am7 Fmaj7 G Em
    out = np.zeros_like(t)
    seg = 8.0
    for ci in range(int(duration / seg) + 2):
        ch = chords[ci % 4]
        s0 = ci * seg - 1.5
        env = np.clip((t - s0) / 2.5, 0, 1) * np.clip((s0 + seg + 3.0 - t) / 2.5, 0, 1)
        if env.max() == 0:
            continue
        for n in ch:
            f = 440 * 2 ** ((n - 69) / 12)
            for det in (-0.12, 0.12):
                ff = f * 2 ** (det / 12)
                out += env * (np.sin(2 * np.pi * ff * t) * 0.5 + 0.18 * np.sin(2 * np.pi * 2 * ff * t)) * 0.05
    bass = np.zeros_like(t)
    for ci in range(int(duration / seg) + 1):
        f = 440 * 2 ** ((chords[ci % 4][0] - 12 - 69) / 12)
        s0 = ci * seg
        env = np.clip((t - s0) / 0.8, 0, 1) * np.exp(-np.clip(t - s0, 0, None) / 5) * (t < s0 + seg)
        bass += env * np.sin(2 * np.pi * f * t) * 0.12
    rng = np.random.default_rng(1)
    air = np.convolve(rng.normal(0, 1, len(t)), np.ones(40) / 40, mode="same") * 0.02
    mix = out + bass + air
    fade = np.clip(t / 2.0, 0, 1) * np.clip((duration - t) / 3.0, 0, 1)
    mix *= fade
    mix /= np.max(np.abs(mix)) + 1e-9
    return (mix * 0.32).astype(np.float32)


def build_audio(demo: Demo, path: str, clips: str, sr=48000):
    dur = demo.duration
    m = music(dur, sr)
    st = np.stack([m, m], 1)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", os.path.join(clips, "epps_60_180.mp4"), "-f", "f32le",
                          "-ac", "1", "-ar", str(sr), "-"], capture_output=True).stdout
    voice = np.frombuffer(raw, np.float32)
    voice = voice / (np.max(np.abs(voice)) + 1e-9) * 0.8
    for sec in demo.sections:
        name, a, b = sec[:3]
        if name in ("face", "listen"):
            src = sec[3]
            n = int((b - a) * sr)
            seg = voice[int(src * sr):int(src * sr) + n]
            env = np.minimum(1, np.minimum(np.arange(len(seg)) / (0.4 * sr), (len(seg) - np.arange(len(seg))) / (0.4 * sr)))
            st[int(a * sr):int(a * sr) + len(seg)] += (seg * env * 0.9)[:, None]
            st[int(a * sr):int(a * sr) + len(seg)] -= st[int(a * sr):int(a * sr) + len(seg)] * 0  # keep music
        if name == "lips":
            a0, a1 = demo.lip_seg
            seg = voice[int((a0 - 0.4) * sr):int((a1 + 0.4) * sr)]
            env = np.minimum(1, np.minimum(np.arange(len(seg)) / (0.1 * sr), (len(seg) - np.arange(len(seg))) / (0.1 * sr)))
            st[int(a * sr):int(a * sr) + len(seg)] += (seg * env)[:, None]
    # soft ticks on chips (phone actions)
    tick = np.sin(2 * np.pi * 1800 * np.arange(int(0.03 * sr)) / sr) * np.exp(-np.arange(int(0.03 * sr)) / (0.006 * sr)) * 0.08
    for sec in demo.sections:
        name, a, b = sec[:3]
        if name in ("scroll", "typing"):
            vid = "42133" if name == "scroll" else "41173"
            for e in demo.ph[vid]["acts"]:
                tt = a + e.t0 - sec[3]
                if a <= tt < b - 0.1:
                    i = int(tt * sr)
                    st[i:i + len(tick)] += tick[:, None]
    st = np.clip(st, -1, 1)
    st.astype(np.float32).tofile(path)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", required=True)
    ap.add_argument("--fonts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stills", help="write a few still frames to this folder and exit")
    args = ap.parse_args()
    demo = Demo(args.clips, args.fonts)
    if args.stills:
        os.makedirs(args.stills, exist_ok=True)
        for T in (2.5, 9.0, 27.0, 38.5, 45.0, 54.5, 62.0, 74.0, 83.0):
            demo.render(T).save(os.path.join(args.stills, f"still_{T:05.1f}.jpg"), quality=88)
        return
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    apath = args.out + ".f32"
    build_audio(demo, apath, args.clips)
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
           "-i", "-", "-f", "f32le", "-ar", "48000", "-ac", "2", "-i", apath, "-c:v", "libx264", "-preset", "medium",
           "-crf", "19", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart",
           args.out]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    n = int(demo.duration * FPS)
    for k in range(n):
        p.stdin.write(np.asarray(demo.render(k / FPS)).tobytes())
        if k % 300 == 0:
            print(f"frame {k}/{n}", flush=True)
    p.stdin.close()
    p.wait()
    os.remove(apath)
    print("->", args.out)


if __name__ == "__main__":
    main()
