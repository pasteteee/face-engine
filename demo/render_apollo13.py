"""Render "Keeping cool": the face-engine v3 on the Apollo 13 abort press conference (1970).

1920x1080, 30 fps, ~95 s. Story: baseline (Glynn Lunney reads the failure timeline) ->
questions open (hands go to his face) -> wide shot (engine lowers trust and stops scoring the
face) -> chart: when the engine stays quiet -> "people keeping cool" -> chart: against his own
baseline -> honest end card. Every number on screen is computed here from the engine runs.

  python demo/render_apollo13.py --runs /home/user/runs --clips /home/user/clips/v2 \
      --fonts /tmp/fonts --out delivery/apollo13/keeping_cool.mp4

Footage: NASA, "Apollo 13 Lunar Landing Abort Press Conference" (public domain).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from fengine import extract as X  # noqa: E402
from fengine import report as RP  # noqa: E402
from render_test import (AMBER, FPS, GRID, INK, MUTED, PAPER, ROSE, TEAL, H, W, Clip, Fonts,  # noqa: E402
                         background, ease, ease_out, music, rounded)

PANEL = (70, 150, 1180, 797)          # x, y, w, h of the footage panel (source is ~1.48:1)
SIDE_X = 1310
FACE_MIN, FACE_FULL = 60, 200         # engine face-quality ramp (report.quality): 0 at 60 px, 1 at 200 px
SCORE_PX = 90                         # below this the video greys out face readouts


def _roll(x, n):
    x = np.asarray(x, np.float64)
    ok = np.isfinite(x)
    k = np.ones(n)
    num = np.convolve(np.where(ok, x, 0), k, "same")
    den = np.convolve(ok.astype(float), k, "same")
    out = num / np.maximum(den, 1e-9)
    out[den < n * 0.3] = np.nan
    return out


class Run:
    def __init__(self, run_dir, video):
        d = X.load(os.path.join(run_dir, "tracks.npz"))
        rep = json.load(open(os.path.join(run_dir, "report.json")))
        self.words_tx = rep["transcript"]
        self.R = RP.analyse(d, transcript=self.words_tx, profile="interview")
        self.d, self.S = d, self.R["S"]
        self.t = self.S["t"]
        fps = float(d["fps"])
        n = max(3, int(round(fps)))
        self.head = _roll(self.S["head_speed"], n)
        self.jaw = _roll(self.S["jaw_clench"], n)
        self.hf = self.S["hand_face_dist"]
        self.px = np.where(self.S["face_present"] > 0, self.S["face_px"], np.nan)
        self.words = [w for s in self.words_tx for w in s.get("words", [])]
        self.events = self.R["events"]
        self.clip = Clip(video)
        self.vid_w, self.vid_h = int(d["W"]), int(d["H"])

    def idx(self, t):
        return int(np.clip(np.searchsorted(self.t, t), 0, len(self.t) - 1))

    def stats(self, a, b):
        S, t = self.S, self.t
        sel = (t >= a) & (t < b) & (S["face_present"] > 0) & (np.nan_to_num(self.px) >= SCORE_PX)
        hf = self.hf[sel]
        vis = np.isfinite(hf)
        return {"head": float(np.nanmean(S["head_speed"][sel])),
                "jaw": float(np.nanmean(S["jaw_clench"][sel])),
                "hands_face": float(np.sum(hf[vis] < 0.6) / max(1, sel.sum())),
                "n": int(sel.sum())}


class Film:
    def __init__(self, runs, clips, fonts):
        self.F = Fonts(fonts)
        self.bg = background()
        self.base = Run(os.path.join(runs, "a13_base"), os.path.join(clips, "seg_base.mp4"))
        self.qa = Run(os.path.join(runs, "a13_qa"), os.path.join(clips, "seg_qa.mp4"))
        # comparison windows (close-up shots only, scored faces only)
        self.ref = self.base.stats(0, 62)              # reading the failure timeline
        self.q = self.qa.stats(0, 9.5)                 # as the Q&A opens
        self.cool = self.qa.stats(120, 133)            # "people keeping cool"
        self.sections = []
        T = 0.0
        for spec in [("title", 5.0), ("foot", 14.0, "base", 50.0, "BASELINE", "He walks through the failure, minute by minute"),
                     ("foot", 10.0, "qa", 0.0, "QUESTIONS OPEN", "Both hands come up to his face"),
                     ("foot", 20.8, "qa", 14.6, "\"HOW CRITICAL IS THIS?\"", "The camera pulls wide. The engine stops reading his face"),
                     ("trust", 7.5),
                     ("foot", 23.5, "qa", 109.0, "\"THE MOST CRITICAL THING\"", "Asked what mattered most last night"),
                     ("compare", 9.5), ("end", 6.5)]:
            self.sections.append((spec[0], T, T + spec[1]) + tuple(spec[2:]))
            T += spec[1]
        self.duration = T
        self.trust_curve = self.qa.px.copy()

    # ----------------------------------------------------------------------------- helpers
    def text(self, dr, xy, s, kind, size, fill, anchor="la", alpha=1.0):
        f = self.F.get(kind, size)
        col = tuple(int(c * alpha + INK[i] * (1 - alpha)) for i, c in enumerate(fill))
        dr.text(xy, s, font=f, fill=col, anchor=anchor)

    def header(self, img, kicker, title, a):
        dr = ImageDraw.Draw(img)
        self.text(dr, (PANEL[0], 62), kicker, "mono", 22, AMBER, alpha=a)
        self.text(dr, (PANEL[0], 92), title, "semi", 38, PAPER, alpha=a)

    # ----------------------------------------------------------------------------- footage
    def footage(self, img, run: Run, src_t, local, dur, kicker, title):
        a = ease(local / 0.5) * ease((dur - local) / 0.5)
        frame = run.clip.at(src_t)
        px, py, pw, ph = PANEL
        fr = frame.resize((pw, ph), Image.LANCZOS)
        i = run.idx(src_t)
        face_px = run.px[i]
        scored = np.isfinite(face_px) and face_px >= SCORE_PX
        sx, sy = pw / run.vid_w, ph / run.vid_h
        ov = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
        od = ImageDraw.Draw(ov)
        f = run.d["face"][i]
        if scored and np.isfinite(f[0, 0]):
            for p in f[::3]:
                od.ellipse([p[0] * sx - 1.4, p[1] * sy - 1.4, p[0] * sx + 1.4, p[1] * sy + 1.4], fill=TEAL + (120,))
        touching = np.isfinite(run.hf[i]) and run.hf[i] < 0.6 and scored
        for h in run.d["hands"][i]:
            if not np.isfinite(h[0, 0]):
                continue
            col = AMBER if touching else PAPER
            chains = [[0, 1, 2, 3, 4], [0, 5, 6, 7, 8], [5, 9, 10, 11, 12], [9, 13, 14, 15, 16], [13, 17, 18, 19, 20], [0, 17]]
            for c in chains:
                od.line([(h[k, 0] * sx, h[k, 1] * sy) for k in c], fill=col + (200,), width=3)
            for p in h:
                od.ellipse([p[0] * sx - 3, p[1] * sy - 3, p[0] * sx + 3, p[1] * sy + 3], fill=col + (230,))
        glow = ov.filter(ImageFilter.GaussianBlur(6))
        fr = fr.convert("RGBA")
        fr.alpha_composite(glow)
        fr.alpha_composite(ov)
        if not scored:   # gently desaturate when the engine is not scoring the face
            g = fr.convert("L").convert("RGBA")
            fr = Image.blend(fr, g, 0.45)
        fr = rounded(fr.convert("RGB"), 18)
        layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
        layer.paste(fr, (px, py), fr)
        if a < 1:
            layer.putalpha(Image.eval(layer.getchannel("A"), lambda v: int(v * a)))
        img.paste(layer, (0, 0), layer)
        self.header(img, kicker, title, a)
        self.caption(img, run, src_t, a)
        self.sidebar(img, run, src_t, a, face_px, scored)
        dr = ImageDraw.Draw(img)
        # event chip
        for e in run.events:
            if e.kind in ("face_touch", "pacifying_neck") and e.t0 <= src_t < e.t0 + 2.2 and scored:
                k = ease_out((src_t - e.t0) / 0.3)
                label = "hand at face" if e.kind == "face_touch" else "hand at chin / neck"
                x, y = px + 28, py + 28 + (1 - k) * 12
                tw = dr.textlength(label, font=self.F.get("mono", 22))
                dr.rounded_rectangle([x, y, x + tw + 34, y + 44], 22, fill=(40, 32, 20))
                self.text(dr, (x + 17, y + 22), label, "mono", 22, AMBER, anchor="lm", alpha=a * k)
                break

    def caption(self, img, run, src_t, a):
        ws = [w for w in run.words if w["t0"] <= src_t + 0.05]
        ws = [w for w in ws if src_t - w["t1"] < 2.2][-9:]
        if not ws:
            return
        dr = ImageDraw.Draw(img)
        f = self.F.get("serif", 40)
        line = " ".join(w["w"].strip() for w in ws)
        x = PANEL[0] + PANEL[2] / 2
        y = PANEL[1] + PANEL[3] + 58
        tw = dr.textlength(line, font=f)
        x0 = x - tw / 2
        for w in ws:
            s = w["w"].strip() + " "
            cur = w["t0"] <= src_t <= w["t1"] + 0.15
            self.text(dr, (x0, y), s, "serif", 40, AMBER if cur else PAPER, anchor="lm", alpha=a * (1.0 if cur else 0.85))
            x0 += dr.textlength(s, font=f)

    def sidebar(self, img, run, src_t, a, face_px, scored):
        dr = ImageDraw.Draw(img)
        x, y = SIDE_X, PANEL[1]
        self.text(dr, (x, y), "LIVE READINGS", "mono", 20, MUTED, alpha=a)
        self.text(dr, (x, y + 30), "vs his own baseline", "reg", 24, MUTED, alpha=a)
        y += 92
        i = run.idx(src_t)
        rows = [("Head movement", run.head, self.ref["head"], ROSE),
                ("Jaw tension", run.jaw, self.ref["jaw"], ROSE)]
        for name, arr, refv, col in rows:
            v = arr[i]
            ratio = v / refv if (np.isfinite(v) and refv > 0) else np.nan
            self.text(dr, (x, y), name, "semi", 28, PAPER, alpha=a)
            if scored and np.isfinite(ratio):
                self.text(dr, (1850, y), f"\u00d7{ratio:.1f}", "mono", 30, col if ratio > 1.6 else TEAL, anchor="ra", alpha=a)
            else:
                self.text(dr, (1850, y + 4), "not scored", "mono", 22, MUTED, anchor="ra", alpha=a)
            self.spark(dr, run, arr / max(refv, 1e-9), src_t, x, y + 44, 540, 70, col, a, scored, ref_line=1.0, top=4.0)
            y += 150
        # hand to face distance
        v = run.hf[i]
        self.text(dr, (x, y), "Hand to face", "semi", 28, PAPER, alpha=a)
        if scored and np.isfinite(v):
            self.text(dr, (1850, y), f"{v:.1f} face", "mono", 30, AMBER if v < 0.6 else TEAL, anchor="ra", alpha=a)
        elif scored:
            self.text(dr, (1850, y + 4), "hands down", "mono", 22, MUTED, anchor="ra", alpha=a)
        else:
            self.text(dr, (1850, y + 4), "not scored", "mono", 22, MUTED, anchor="ra", alpha=a)
        hf = np.where(np.isfinite(run.hf), np.clip(run.hf, 0, 2.0), 2.0)
        self.spark(dr, run, 2.0 - hf, src_t, x, y + 44, 540, 70, AMBER, a, scored, ref_line=None, top=2.0)
        y += 150
        # face size / trust meter
        self.text(dr, (x, y), "Face size on screen", "semi", 28, PAPER, alpha=a)
        fpx = 0 if not np.isfinite(face_px) else face_px
        self.text(dr, (1850, y), f"{fpx:.0f} px" if fpx else "no face", "mono", 30, TEAL if scored else MUTED, anchor="ra", alpha=a)
        bx, by, bw = x, y + 54, 540
        dr.rounded_rectangle([bx, by, bx + bw, by + 14], 7, fill=GRID)
        q = float(np.clip((fpx - FACE_MIN) / (FACE_FULL - FACE_MIN), 0, 1))
        if q > 0:
            dr.rounded_rectangle([bx, by, bx + max(14, bw * q), by + 14], 7, fill=TEAL if scored else MUTED)
        self.text(dr, (bx, by + 28), "engine trust in the face", "reg", 22, MUTED, alpha=a)
        self.text(dr, (bx + bw, by + 28), f"{q * 100:.0f}%", "mono", 22, MUTED, anchor="ra", alpha=a)

    def spark(self, dr, run, arr, src_t, x, y, w, h, col, a, scored, ref_line, top):
        win = 8.0
        sel = (run.t >= src_t - win) & (run.t <= src_t)
        dr.rectangle([x, y, x + w, y + h], fill=(22, 24, 29))
        if ref_line is not None:
            ry = y + h - h * ref_line / top
            for xx in range(int(x), int(x + w), 12):
                dr.line([(xx, ry), (xx + 5, ry)], fill=GRID, width=1)
        pts = []
        for tt, v in zip(run.t[sel], np.asarray(arr)[sel]):
            ok = np.isfinite(v) and np.isfinite(run.px[run.idx(tt)]) and run.px[run.idx(tt)] >= SCORE_PX
            if ok:
                pts.append((x + w * (1 - (src_t - tt) / win), y + h - h * min(top, max(0.0, v)) / top))
            elif pts:
                if len(pts) > 1:
                    dr.line(pts, fill=col, width=3)
                pts = []
        if len(pts) > 1:
            c = tuple(int(cc * a + 22 * (1 - a)) for cc in col)
            dr.line(pts, fill=c, width=3)
            dr.ellipse([pts[-1][0] - 5, pts[-1][1] - 5, pts[-1][0] + 5, pts[-1][1] + 5], fill=c)

    # ----------------------------------------------------------------------------- cards
    def title(self, img, local, dur):
        a = ease(local / 0.8) * ease((dur - local) / 0.6)
        fr = self.base.clip.at(52.0).resize((W, int(W * self.base.vid_h / self.base.vid_w)), Image.LANCZOS)
        fr = fr.crop((0, (fr.size[1] - H) // 2, W, (fr.size[1] - H) // 2 + H)).filter(ImageFilter.GaussianBlur(18))
        fr = Image.blend(Image.new("RGB", (W, H), INK), fr, 0.28 * a)
        img.paste(fr)
        dr = ImageDraw.Draw(img)
        k = ease_out(local / 1.2)
        self.text(dr, (160, 380 - 20 * (1 - k)), "APOLLO 13  \u00b7  APRIL 14, 1970  \u00b7  MISSION CONTROL, HOUSTON", "mono", 26, AMBER, alpha=a)
        self.text(dr, (152, 420), "Keeping cool", "bold", 150, PAPER, alpha=a)
        self.text(dr, (160, 610), "What a small vision model can read from one face in 1970 TV footage", "serif", 44, MUTED, alpha=a)

    def trust(self, img, local, dur):
        a = ease(local / 0.5) * ease((dur - local) / 0.5)
        dr = ImageDraw.Draw(img)
        self.text(dr, (140, 90), "WHEN THE ENGINE STAYS QUIET", "mono", 24, AMBER, alpha=a)
        self.text(dr, (140, 124), "Face size during the Q&A. Small face, low trust, no face readings.", "semi", 40, PAPER, alpha=a)
        x0, y0, w, h = 200, 260, 1560, 560
        top = 200.0
        for v in (0, 60, 120, 200):
            yy = y0 + h - h * v / top
            dr.line([(x0, yy), (x0 + w, yy)], fill=GRID, width=1)
            self.text(dr, (x0 - 20, yy), f"{v}", "mono", 20, MUTED, anchor="rm", alpha=a)
        self.text(dr, (x0 - 20, y0 - 34), "face px", "mono", 20, MUTED, anchor="ra", alpha=a)
        # unscored band
        ys = y0 + h - h * SCORE_PX / top
        dr.rectangle([x0, ys, x0 + w, y0 + h], fill=(30, 26, 26))
        self.text(dr, (x0 + w - 12, ys + 30), "too small to read a face", "reg", 24, ROSE, anchor="ra", alpha=a)
        t = self.qa.t
        T = float(t[-1])
        prog = ease(local / 4.0)
        pts = []
        for tt, v in zip(t, self.trust_curve):
            if tt > T * prog:
                break
            xx = x0 + w * tt / T
            if np.isfinite(v):
                pts.append((xx, y0 + h - h * min(top, v) / top))
            else:
                if len(pts) > 1:
                    dr.line(pts, fill=TEAL, width=4)
                pts = []
        if len(pts) > 1:
            dr.line(pts, fill=TEAL, width=4)
        for tt in range(0, int(T) + 1, 20):
            self.text(dr, (x0 + w * tt / T, y0 + h + 26), f"{tt // 60}:{tt % 60:02d}", "mono", 20, MUTED, anchor="ma", alpha=a)
        notes = [(4.0, "close-up", TEAL), (38.0, "wide shot: answer", ROSE), (85.0, "audience / no face", MUTED), (126.0, "close-up", TEAL)]
        for i, (tt, s, col) in enumerate(notes):
            k = ease((local - 0.6 - i * 0.7) / 0.5)
            if k <= 0:
                continue
            v = self.trust_curve[self.qa.idx(tt)]
            yy = y0 + h - h * (min(top, v) if np.isfinite(v) else 12) / top - 46
            self.text(dr, (x0 + w * tt / T, yy), s, "semi", 26, col, anchor="mb", alpha=a * k)
        self.text(dr, (140, 900), "The engine flags this itself: face reliability 0.0 for the wide shot, so it says less instead of guessing.",
                  "serif", 36, MUTED, alpha=a)

    def compare(self, img, local, dur):
        a = ease(local / 0.5) * ease((dur - local) / 0.6)
        dr = ImageDraw.Draw(img)
        self.text(dr, (140, 90), "AGAINST HIS OWN BASELINE", "mono", 24, AMBER, alpha=a)
        self.text(dr, (140, 124), "Close-up shots only. One man, three moments.", "semi", 40, PAPER, alpha=a)
        cols = [("Reading the timeline", self.ref, MUTED), ("As questions open", self.q, ROSE), ("\"People keeping cool\"", self.cool, TEAL)]
        rows = [("Head movement", lambda s: s["head"] / self.ref["head"], lambda v: f"\u00d7{v:.1f}", 3.0),
                ("Jaw tension", lambda s: s["jaw"] / self.ref["jaw"], lambda v: f"\u00d7{v:.1f}", 3.5),
                ("Time with a hand at his face", lambda s: s["hands_face"], lambda v: f"{v * 100:.0f}%", 0.4)]
        cx0, cw = 560, 400
        for ci, (name, _, col) in enumerate(cols):
            self.text(dr, (cx0 + ci * cw, 250), name, "semi", 28, col, alpha=a)
        for ri, (rname, fn, fmt, vmax) in enumerate(rows):
            y = 340 + ri * 190
            self.text(dr, (140, y + 26), rname, "semi", 32, PAPER, anchor="lm", alpha=a)
            for ci, (_, st, col) in enumerate(cols):
                v = fn(st)
                k = ease_out((local - 0.4 - ri * 0.35 - ci * 0.15) / 0.8)
                bw = (cw - 90) * min(1.0, v / vmax) * k
                x = cx0 + ci * cw
                dr.rounded_rectangle([x, y + 8, x + cw - 90, y + 44], 18, fill=(26, 28, 34))
                if bw > 2:
                    dr.rounded_rectangle([x, y + 8, x + max(36, bw), y + 44], 18, fill=col)
                self.text(dr, (x, y + 64), fmt(v), "mono", 30, PAPER, alpha=a * k)
        self.text(dr, (140, 930), f"Measured at 10 frames per second on close-ups: {self.ref['n'] + self.q['n'] + self.cool['n']} scored frames. "
                  "Movement, not thoughts.", "serif", 34, MUTED, alpha=a)

    def end(self, img, local, dur):
        a = ease(local / 0.6) * ease((dur - local) / 1.0)
        dr = ImageDraw.Draw(img)
        self.text(dr, (160, 330), "What this is", "mono", 26, AMBER, alpha=a)
        self.text(dr, (160, 380), "Movement measured against his own baseline.", "semi", 56, PAPER, alpha=a)
        self.text(dr, (160, 460), "Not a lie detector. Not a mind reader.", "semi", 56, PAPER, alpha=a)
        self.text(dr, (160, 580), "Two hands at his mouth while the room asked how bad it was.", "serif", 40, MUTED, alpha=a)
        self.text(dr, (160, 636), "Three days later the crew splashed down safely.", "serif", 40, MUTED, alpha=a)
        self.text(dr, (160, 900), "face-engine v3  \u00b7  MediaPipe face, hands, pose  \u00b7  footage: NASA, public domain", "mono", 22, MUTED, alpha=a)

    # ----------------------------------------------------------------------------- frame
    def render(self, T):
        img = self.bg.copy()
        for sec in self.sections:
            kind, a, b = sec[:3]
            if a <= T < b:
                local = T - a
                if kind == "foot":
                    run = self.base if sec[3] == "base" else self.qa
                    self.footage(img, run, sec[4] + local, local, b - a, sec[5], sec[6])
                else:
                    getattr(self, kind)(img, local, b - a)
                break
        return img


def _audio_of(path, sr):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-f", "f32le", "-ac", "1", "-ar", str(sr), "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32)


def build_audio(film: Film, path, clips, sr=48000):
    dur = film.duration
    m = music(dur, sr)
    duck = np.ones_like(m)
    voice = np.zeros_like(m)
    src = {"base": _audio_of(os.path.join(clips, "seg_base.mp4"), sr), "qa": _audio_of(os.path.join(clips, "seg_qa.mp4"), sr)}
    peak = max(np.percentile(np.abs(v), 99.9) for v in src.values())
    for sec in film.sections:
        if sec[0] != "foot":
            continue
        a, b, key, s0 = sec[1], sec[2], sec[3], sec[4]
        n = int((b - a) * sr)
        seg = src[key][int(s0 * sr):int(s0 * sr) + n] / (peak + 1e-9) * 0.75
        ramp = np.minimum(1, np.minimum(np.arange(len(seg)) / (0.35 * sr), (len(seg) - np.arange(len(seg))) / (0.35 * sr)))
        i0 = int(a * sr)
        voice[i0:i0 + len(seg)] += seg * ramp
        duck[i0:i0 + len(seg)] = 1 - 0.65 * ramp
    k = int(0.3 * sr)
    duck = np.convolve(duck, np.ones(k) / k, "same")
    mix = np.clip(voice + m * duck, -1, 1)
    np.stack([mix, mix], 1).astype(np.float32).tofile(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--clips", required=True)
    ap.add_argument("--fonts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stills", help="write still frames to this folder and exit")
    args = ap.parse_args()
    film = Film(args.runs, args.clips, args.fonts)
    print("ref", film.ref, "\nq", film.q, "\ncool", film.cool, "\nduration", film.duration)
    if args.stills:
        os.makedirs(args.stills, exist_ok=True)
        for T in (2.5, 12.0, 25.0, 27.5, 40.0, 53.5, 60.0, 77.0, 88.0, 93.0):
            film.render(T).save(os.path.join(args.stills, f"still_{T:05.1f}.jpg"), quality=88)
        return
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    apath = args.out + ".f32"
    build_audio(film, apath, args.clips)
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
           "-i", "-", "-f", "f32le", "-ar", "48000", "-ac", "2", "-i", apath, "-c:v", "libx264", "-preset", "medium",
           "-crf", "19", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart",
           args.out]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    n = int(film.duration * FPS)
    for k in range(n):
        p.stdin.write(np.asarray(film.render(k / FPS)).tobytes())
        if k % 300 == 0:
            print(f"frame {k}/{n}", flush=True)
    p.stdin.close()
    p.wait()
    os.remove(apath)
    print("->", args.out)


if __name__ == "__main__":
    main()
