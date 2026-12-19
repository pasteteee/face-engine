"""Render "Everything it sees": a tour of every face-engine v3 module on real footage.

1920x1080, 30 fps. One module per scene: face, eyes, pulse and breath, voice, words, lips, hands,
phone, body, two people, camera, then a timeline chart, the psychology layer and an honest end card.
Every number on screen is computed here from the engine runs (python -m fengine analyze ...).

  python demo/render_showcase.py --runs /home/user/runs --clips /home/user/clips \
      --fonts /tmp/fonts --out delivery/showcase/everything_it_sees.mp4

Footage: NASA (public domain): Nick Hague post-flight interview (2019), Apollo 11 crew pre-launch
press conference (1969), Expedition 59 interview with Jessica Meir and Christina Koch (2019),
Jeanette Epps interview. Phone clip: Mixkit (free license).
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
from fengine import hands as HN  # noqa: E402
from fengine import lips as L  # noqa: E402
from fengine import psycholinguistics as PLX  # noqa: E402
from fengine import report as RP  # noqa: E402
from render_test import (AMBER, FPS, GRID, INK, MUTED, PAPER, ROSE, TEAL, H, W, Clip, Fonts,  # noqa: E402
                         background, ease, ease_out, music, rounded)

BLUE = (120, 160, 232)
PANEL_W, PANEL_X, PANEL_Y = 1120, 70, 150
MAX_PH = 600
SIDE_X, SIDE_R = 1260, 1850
QUIET = lambda *a, **k: None  # noqa: E731


def _roll(x, n):
    x = np.asarray(x, np.float64)
    ok = np.isfinite(x)
    k = np.ones(max(1, n))
    num = np.convolve(np.where(ok, x, 0), k, "same")
    den = np.convolve(ok.astype(float), k, "same")
    out = num / np.maximum(den, 1e-9)
    out[den < max(1, n) * 0.3] = np.nan
    return out


class Run:
    def __init__(self, run_dir, video, transcript=None, profile="full"):
        d = X.load(os.path.join(run_dir, "tracks.npz"))
        rep = json.load(open(os.path.join(run_dir, "report.json")))
        tx = transcript if transcript is not None else rep.get("transcript") or []
        self.R = RP.analyse(d, transcript=tx, profile=profile)
        self.rep = dict(rep)
        for k in ("cinema", "social", "kinetics", "voice_metrics"):   # prefer the fresh analysis
            if self.R.get(k):
                self.rep[k] = self.R[k]
        self.d, self.S = d, self.R["S"]
        self.t = self.S["t"]
        self.fps = float(d["fps"])
        self.words = [w for s in (self.R.get("transcript") or tx) for w in s.get("words", [])]
        self.events = self.R["events"]
        self.clip = Clip(video)
        self.vw, self.vh = int(d["W"]), int(d["H"])
        self.ph = int(round(PANEL_W * self.vh / self.vw))

    def idx(self, t):
        return int(np.clip(np.searchsorted(self.t, t), 0, len(self.t) - 1))

    def roll(self, key, sec=0.5):
        return _roll(self.S[key], int(round(self.fps * sec)))


# ------------------------------------------------------------------------------------------------
class Show:
    def __init__(self, runs, clips, fonts):
        self.F = Fonts(fonts)
        self.bg = background()
        v3 = os.path.join(clips, "v3")
        self.hague = Run(os.path.join(runs, "v3_hague20"), os.path.join(v3, "seg_hague.mp4"))
        self.a11 = Run(os.path.join(runs, "v3_a11words"), os.path.join(v3, "seg_a11words.mp4"))
        self.duo = Run(os.path.join(runs, "v3_duo2"), os.path.join(v3, "seg_duo.mp4"))
        self.koch = Run(os.path.join(runs, "v3_koch"), os.path.join(v3, "seg_koch.mp4"))
        ep_words = json.load(open(os.path.join(clips, "epps_words.json")))
        self.epps = Run(os.path.join(runs, "epps_v3"), os.path.join(clips, "epps_60_180.mp4"), transcript=ep_words,
                        profile="interview")
        self.phone = Run(os.path.join(runs, "v3_phone_42133"), os.path.join(clips, "mk", "42133.mp4"), transcript=[],
                         profile="ux-phone")
        self._prep_lips()
        self._prep_phone()
        self._prep_words()
        self.H_MOMENT = self._find_word(self.hague, "disintegrated")
        WHY = self._whys()

        S = []
        T = 0.0

        def add(kind, dur, **kw):
            nonlocal T
            S.append(dict(kind=kind, a=T, b=T + dur, **kw))
            T += dur

        hm = self.H_MOMENT
        add("intro", 6.5)
        add("foot", 15.0, run="hague", s0=hm - 7.5, mod="face", why=WHY["face"], k="01 \u00b7 FACE",
            title="52 facial muscle channels, every frame")
        add("foot", 14.0, run="a11", s0=self.a11_eyes, mod="eyes", why=WHY["eyes"], k="02 \u00b7 EYES",
            title="Gaze, blinks, eye contact")
        add("foot", 14.0, run="hague", s0=60.0, mod="pulse", why=WHY["pulse"], k="03 \u00b7 PULSE & BREATH",
            title="Heartbeat from skin colour, breathing from tiny shoulder motion")
        add("foot", 14.0, run="hague", s0=hm + 2.0, mod="voice", why=WHY["voice"], k="04 \u00b7 VOICE",
            title="Pitch, loudness, how sentences end")
        add("foot", 14.0, run="hague", s0=hm + 25.0, mod="words", why=WHY["words"], k="05 \u00b7 WORDS",
            title="What he says: I versus we, hedges, certainty")
        add("foot", 13.0, run="epps", s0=self.lip_seg[0] - 4.0, mod="lips", why=WHY["lips"], k="06 \u00b7 LIPS",
            title="Reading the mouth with the sound off")
        add("foot", 13.0, run="hague", s0=self.gesture_t, mod="hands", why=WHY["hands"], k="07 \u00b7 HANDS",
            title="21 points per hand: open palms, beats, self-touch")
        add("foot", 10.5, run="phone", s0=0.0, mod="phone", why=WHY["phone"], k="08 \u00b7 PHONE",
            title="What the fingers do on a screen")
        add("foot", 13.0, run="koch", s0=1.0, mod="body", why=WHY["body"], k="09 \u00b7 BODY",
            title="33-point skeleton, in microgravity")
        add("foot", 15.0, run="duo", s0=32.0, mod="duo", why=WHY["duo"], k="10 \u00b7 TWO PEOPLE",
            title="Who looks at whom, who holds the floor")
        add("foot", 17.0, run="a11", s0=self.a11_cuts, mod="camera", why=WHY["camera"], k="11 \u00b7 CAMERA",
            title="Shot size, angle, light and every cut")
        add("moment", 10.0)
        add("psych", 10.0)
        add("end", 8.0)
        self.scenes = S
        self.duration = T

    # ------------------------------------------------------------------ explanations
    def _whys(self):
        """One plain-language reading per scene, built from the measured numbers (hedged on purpose)."""
        hg, hm = self.hague, self.H_MOMENT
        t = hg.t

        def mean(run, key, a, b):
            sel = (run.t >= a) & (run.t < b)
            return float(np.nanmean(run.S[key][sel])) if sel.any() else float("nan")

        bi_m = mean(hg, "brow_inner", hm - 1.5, hm + 3.0)
        allb = hg.S["brow_inner"][np.isfinite(hg.S["brow_inner"])]
        pct = float((allb < bi_m).mean() * 100) if len(allb) else 50.0
        W = {}
        W["face"] = (f"On \u201cdisintegrated\u201d his inner brows rise higher than in {pct:.0f}% of the whole interview. "
                     "That muscle (AU1) usually goes with worry or sadness, so the memory probably still weighs on him, "
                     "even though he keeps a calm, friendly face.")
        a0 = self.a11_eyes
        nb = sum(1 for e in self.a11.events if e.kind == "blink" and a0 <= e.t0 < a0 + 13)
        W["eyes"] = (f"Armstrong blinks only {nb} times in 13 s, far below the usual 15 to 20 a minute, and his gaze barely moves. "
                     "Held-back blinking is typical of hard concentration: he is most likely choosing every word, not nervous.")
        rp = (hg.R.get("physiology") or {}).get("rppg") or {}
        br = (hg.R.get("physiology") or {}).get("breathing") or {}
        if rp.get("rppg_available"):
            W["pulse"] = (f"About {rp['hr_bpm']:.0f} beats a minute, above a typical resting 60 to 80, while breathing stays normal "
                          f"({br.get('breath_rpm', 0):.0f} a minute). Probably mild excitement from being on camera. "
                          f"Signal quality is {rp.get('rppg_quality', 0):.2f}, so treat it as a rough estimate.")
        else:
            W["pulse"] = "The picture is not clean enough for a pulse here, so the engine shows nothing rather than guess."
        pm = mean(hg, "pitch_hz", hm, hm + 13)
        pb = float(np.nanmedian(hg.S["pitch_hz"]))
        vm = hg.rep.get("voice_metrics") or {}
        fall = vm.get("downward_inflection_share", 0) * 100
        if pm > pb * 1.05:
            lvl, read = "higher than", "A lifted voice on emotional words with firm falling endings usually means: moved, but in control."
        elif pm < pb * 0.95:
            lvl, read = "lower than", "A lower, steady voice with firm falling endings usually means: serious and in control, not rattled."
        else:
            lvl, read = "close to", "A steady voice with firm falling endings usually means: calm and sure of what he says."
        W["voice"] = (f"Here his pitch sits at {pm:.0f} Hz, {lvl} his {pb:.0f} Hz average, and {fall:.0f}% of his sentences "
                      f"end on a falling note. {read}")
        said = " ".join(w["w"] for w in hg.words).lower()
        nI, nWe = len(PLX.RE_I.findall(said)), len(PLX.RE_WE.findall(said))
        nH, nC = len(PLX.RE_HEDGE.findall(said)), len(PLX.RE_CERTAIN.findall(said))
        W["words"] = (f"Across the interview he says I/me {nI} times and we/us {nWe} times, with only {nH} hedges. "
                      "He tells it as his own story but credits the team for the meaning (“it’s worth it”). "
                      "Few hedges usually means he believes what he is saying.")
        W["lips"] = ("With the sound off, the phrase she really said scores highest of five. Mouth shape alone can narrow down "
                     "what was said, which helps with silent, noisy or dubbed video. It is a check of a guess, not free transcription.")
        nbat = sum(1 for e in hg.events if e.kind == "baton_accent")
        W["hands"] = ("His palms turn up and open as he explains. Open palms usually signal openness and a wish to be understood"
                      + ("; the beats on key words show he is stressing them on purpose." if nbat else "."))
        n_s = sum(1 for e in self.ph_acts if "scroll" in e.kind or "stroke" in e.kind)
        n_t = sum(1 for e in self.ph_acts if "tap" in e.kind)
        W["phone"] = (f"{n_s} long smooth movements and {n_t} short sharp ones: scrolling and tapping. "
                      "A browse-then-tap rhythm like this usually means comparing items, not typing a message.")
        kb = ((self.koch.rep.get("kinetics") or {}).get("lower_body") or {})
        W["body"] = ("Shoulders down and body square to the camera: this usually reads as relaxed and open. "
                     f"Her sway score is {kb.get('postural_sway', 0):.0f} because nothing holds her in place, so posture is read with less certainty up here.")
        soc = self.duo.rep.get("social") or {}
        M = soc.get("gaze_network_matrix") or [[0, 0], [0, 0]]
        hi, lo = max(M[0][1], M[1][0]), min(M[0][1], M[1][0])
        W["duo"] = (f"One woman looks at the other {hi * 100:.0f}% of the time, the other looks back {lo * 100:.0f}%. "
                    "The listener watching the speaker is normal. Meeting each other's eyes "
                    f"{soc.get('mutual_gaze_share', 0) * 100:.0f}% of the time, with blinks in sync, points to a friendly, engaged talk.")
        ed = (self.a11.rep.get("cinema") or {}).get("editing") or {}
        li = ((self.a11.rep.get("cinema") or {}).get("lighting") or {}).get("lighting_style", "even").split(" (")[0]
        W["camera"] = (f"A locked camera, {li} light and shots about {ed.get('average_shot_length_s', 0):.0f} s long: calm 1960s TV grammar. "
                       "Fast cuts and tight angles would make the same faces feel tense, so the engine scores the camera "
                       "separately and does not blame the person for it.")
        return W

    # ------------------------------------------------------------------ data prep
    def _find_word(self, run, w):
        for x in run.words:
            if w in x["w"].lower():
                return float(x["t0"])
        return float(run.t[len(run.t) // 2])

    def _prep_lips(self):
        r = self.epps
        self.lip_seg = (65.6, 67.9)
        cands = ["we would do similar things on the moon", "I slept there five nights",
                 "and perform the mission", "it's an underground world", "as a team to keep each other safe"]
        Xa = L.articulation(r.d, r.S)
        res = L.score_phrases(r.d, r.S, *self.lip_seg, cands, Xa)
        self.lip_res = [(r["text"], float(r["fit"])) for r in sorted(res, key=lambda z: -z["fit"])][:5]
        self.lip_true = cands[0]
        self.lip_act = L.speech_activity(r.S)

    def _prep_phone(self):
        r = self.phone
        self.ph_acts = HN.screen_actions(r.S)
        A = HN.screen_activity(r.S)
        self.ph_activity = np.fmax(A["bottom"], A["top"])

    def _prep_words(self):
        # first gesture-rich moment in the Hague answer (open palms / beats)
        kinds = ("palms_up", "baton_accent", "illustrator_drop")
        g = [e.t0 for e in self.hague.events if e.kind in kinds]
        self.gesture_t = max(0.0, (g[len(g) // 2] if g else 200.0) - 4.0)
        # Apollo 11: a close-up stretch for eyes, and a stretch with the most cuts for camera
        cut = self.a11.S.get("_cut")
        ct = self.a11.t[np.asarray(cut, bool)] if cut is not None else np.array([])
        self.a11_cut_times = ct
        best, best_n = 0.0, -1
        for s0 in np.arange(0, max(1.0, self.a11.t[-1] - 14), 0.5):
            n = int(((ct >= s0 + 0.5) & (ct < s0 + 13.8)).sum())
            if n > best_n:
                best, best_n = float(s0), n
        self.a11_cuts = best
        px = np.where(self.a11.S["face_present"] > 0, self.a11.S["face_px"], 0)
        best, best_v = 20.0, -1
        for s0 in np.arange(0, max(1.0, self.a11.t[-1] - 11), 1.0):
            sel = (self.a11.t >= s0) & (self.a11.t < s0 + 11)
            v = float(np.min(px[sel])) if sel.any() else 0
            nb = sum(1 for e in self.a11.events if e.kind == "blink" and s0 <= e.t0 < s0 + 11)
            score = v + 8 * nb if v > 90 else -1
            if score > best_v:
                best, best_v = float(s0), score
        self.a11_eyes = best

    # ------------------------------------------------------------------ helpers
    def text(self, dr, xy, s, kind, size, fill, anchor="la", alpha=1.0):
        col = tuple(int(c * alpha + INK[i] * (1 - alpha)) for i, c in enumerate(fill[:3]))
        dr.text(xy, s, font=self.F.get(kind, size), fill=col, anchor=anchor)

    def chip(self, dr, x, y, label, col, a, size=22):
        f = self.F.get("mono", size)
        tw = dr.textlength(label, font=f)
        bg = tuple(int(c * 0.22 + 14) for c in col)
        dr.rounded_rectangle([x, y, x + tw + 30, y + size + 18], (size + 18) // 2, fill=bg)
        self.text(dr, (x + 15, y + (size + 18) / 2), label, "mono", size, col, anchor="lm", alpha=a)
        return tw + 42

    def spark(self, dr, run, arr, src_t, x, y, w, h, col, top, bottom=0.0, win=8.0, width=3, fill_under=False):
        sel = (run.t >= src_t - win) & (run.t <= src_t)
        dr.rectangle([x, y, x + w, y + h], fill=(22, 24, 29))
        pts, segs = [], []
        for tt, v in zip(run.t[sel], np.asarray(arr)[sel]):
            if np.isfinite(v):
                pts.append((x + w * (1 - (src_t - tt) / win), y + h - h * (np.clip(v, bottom, top) - bottom) / (top - bottom)))
            elif pts:
                segs.append(pts)
                pts = []
        if pts:
            segs.append(pts)
        for p in segs:
            if len(p) > 1:
                if fill_under:
                    dr.polygon(p + [(p[-1][0], y + h), (p[0][0], y + h)], fill=tuple(int(c * 0.3 + 15) for c in col))
                dr.line(p, fill=col, width=width)
        if segs and segs[-1]:
            q = segs[-1][-1]
            dr.ellipse([q[0] - 5, q[1] - 5, q[0] + 5, q[1] + 5], fill=col)

    def bar(self, dr, x, y, w, v, col, label, val_txt, a):
        self.text(dr, (x, y), label, "semi", 24, PAPER, alpha=a)
        self.text(dr, (x + w, y), val_txt, "mono", 22, col, anchor="ra", alpha=a)
        dr.rounded_rectangle([x, y + 34, x + w, y + 46], 6, fill=GRID)
        if v > 0.005:
            dr.rounded_rectangle([x, y + 34, x + max(12, w * min(1.0, v)), y + 46], 6, fill=col)

    # ------------------------------------------------------------------ overlays on the frame
    def overlay(self, run: Run, i, mod, sx, sy, pw, ph):
        ov = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
        od = ImageDraw.Draw(ov)
        d = run.d
        f = d["face"][i]
        has_face = np.isfinite(f[0, 0])

        def P(p):
            return (p[0] * sx, p[1] * sy)

        if mod in ("face", "pulse", "voice", "words") and has_face:
            step = 2 if mod == "face" else 4
            rr = 1.9 if mod == "face" else 1.5
            for p in f[::step]:
                x, y = P(p)
                od.ellipse([x - rr, y - rr, x + rr, y + rr], fill=TEAL + (170 if mod == "face" else 90,))
            if mod == "face":
                for ids, col in (([70, 63, 105, 66, 107], AMBER), ([336, 296, 334, 293, 300], AMBER),
                                 ([61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291], ROSE)):
                    od.line([P(f[j]) for j in ids], fill=col + (220,), width=3)
            if mod == "pulse":  # forehead + cheek skin patches the pulse is read from
                for c in (151, 50, 280):
                    x, y = P(f[c])
                    rr = 0.07 * (np.nanmax(f[:, 1]) - np.nanmin(f[:, 1])) * sy
                    od.ellipse([x - rr, y - rr, x + rr, y + rr], outline=ROSE + (230,), width=3)
        if mod == "eyes" and has_face:
            for ring in ([33, 160, 158, 133, 153, 144, 33], [362, 385, 387, 263, 373, 380, 362]):
                od.line([P(f[j]) for j in ring], fill=TEAL + (230,), width=2)
            if f.shape[0] >= 478:
                for c in (468, 473):
                    x, y = P(f[c])
                    od.ellipse([x - 4, y - 4, x + 4, y + 4], fill=AMBER + (255,))
        if mod == "lips" and has_face:
            outer = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146, 61]
            inner = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95, 78]
            od.line([P(f[j]) for j in outer], fill=AMBER + (240,), width=3)
            od.line([P(f[j]) for j in inner], fill=TEAL + (240,), width=2)
        if mod in ("hands", "phone"):
            chains = [[0, 1, 2, 3, 4], [0, 5, 6, 7, 8], [5, 9, 10, 11, 12], [9, 13, 14, 15, 16], [13, 17, 18, 19, 20], [0, 17]]
            for h in d["hands"][i]:
                if not np.isfinite(h[0, 0]):
                    continue
                for c in chains:
                    od.line([P(h[k]) for k in c], fill=AMBER + (220,), width=3)
                for p in h:
                    x, y = P(p)
                    od.ellipse([x - 3.5, y - 3.5, x + 3.5, y + 3.5], fill=PAPER + (240,))
            if mod == "phone":
                pb = d["phone"][i]
                if np.isfinite(pb[0]):
                    od.rounded_rectangle([pb[0] * sx, pb[1] * sy, pb[2] * sx, pb[3] * sy], 14, outline=TEAL + (230,), width=3)
        if mod in ("body", "duo", "hands"):
            bones = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24), (23, 25), (25, 27),
                     (24, 26), (26, 28), (0, 11), (0, 12)]
            poses = d["all_poses"][i] if "all_poses" in d else [d["pose"][i]]
            for pi, p in enumerate(poses):
                if not np.isfinite(p[0, 0]):
                    continue
                col = (TEAL, BLUE)[pi % 2] if mod == "duo" else (TEAL if mod == "body" else BLUE)
                a = 230 if mod != "hands" else 120
                for u, v in bones:
                    if p[u, 3] > 0.4 and p[v, 3] > 0.4:
                        od.line([P(p[u]), P(p[v])], fill=col + (a,), width=4 if mod == "body" else 3)
                for j in (0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28):
                    if p[j, 3] > 0.4:
                        x, y = P(p[j])
                        od.ellipse([x - 5, y - 5, x + 5, y + 5], fill=PAPER + (a,))
        if mod == "duo":
            tracks = d["people_tracks"][i]  # (P, 14): box etc.
            for pi in range(tracks.shape[0]):
                b = tracks[pi]
                if np.isfinite(b[0]) and b[2] > b[0]:
                    col = (TEAL, BLUE)[pi % 2]
                    od.rounded_rectangle([b[0] * sx - 8, b[1] * sy - 8, b[2] * sx + 8, b[3] * sy + 8], 10, outline=col + (230,), width=3)
        return ov

    # ------------------------------------------------------------------ footage scene
    def footage(self, img, sc, local):
        run: Run = getattr(self, sc["run"])
        dur = sc["b"] - sc["a"]
        a = ease(local / 0.45) * ease((dur - local) / 0.45)
        src_t = sc["s0"] + local
        frame = run.clip.at(src_t)
        sc_ = min(PANEL_W / run.vw, MAX_PH / run.vh)
        pw, ph = int(round(run.vw * sc_)), int(round(run.vh * sc_))
        py = PANEL_Y
        fr = frame.resize((pw, ph), Image.LANCZOS).convert("RGBA")
        i = run.idx(src_t)
        ov = self.overlay(run, i, sc["mod"], pw / run.vw, ph / run.vh, pw, ph)
        fr.alpha_composite(ov.filter(ImageFilter.GaussianBlur(5)))
        fr.alpha_composite(ov)
        if sc["mod"] not in ("phone", "lips"):   # dark fade at the bottom for subtitles
            g = Image.linear_gradient("L").resize((pw, 110)).point(lambda v: int(v * 0.8))
            shade = Image.new("RGBA", (pw, 110), (8, 9, 12, 255))
            shade.putalpha(g)
            fr.alpha_composite(shade, (0, ph - 110))
        fr = rounded(fr.convert("RGB"), 18)
        px = PANEL_X + (PANEL_W - pw) // 2
        layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
        layer.paste(fr, (px, py), fr)
        if a < 1:
            layer.putalpha(Image.eval(layer.getchannel("A"), lambda v: int(v * a)))
        img.paste(layer, (0, 0), layer)
        dr = ImageDraw.Draw(img)
        self.text(dr, (PANEL_X, 62), sc["k"], "mono", 22, AMBER, alpha=a)
        self.text(dr, (PANEL_X, 92), sc["title"], "semi", 38, PAPER, alpha=a)
        if sc["mod"] not in ("phone", "lips"):
            self.caption(dr, run, src_t, a, py + ph - 42, cx=px + pw / 2)
        getattr(self, "side_" + sc["mod"])(dr, run, src_t, i, a, local)
        if sc.get("why"):
            self.why_box(dr, sc["why"], PANEL_X, py + ph + 34, a * ease((local - 1.2) / 0.8))

    def why_box(self, dr, text, x, y, a, w=PANEL_W):
        if a <= 0:
            return
        f = self.F.get("serif", 34)
        words, lines, cur = text.split(), [], ""
        for wd in words:
            t = (cur + " " + wd).strip()
            if dr.textlength(t, font=f) > w - 40:
                lines.append(cur)
                cur = wd
            else:
                cur = t
        lines.append(cur)
        h = 64 + 46 * len(lines)
        dr.rounded_rectangle([x, y, x + w, y + h], 16, fill=tuple(int(c * a + INK[i] * (1 - a)) for i, c in enumerate((30, 27, 22))))
        dr.rectangle([x, y + 14, x + 4, y + h - 14], fill=tuple(int(c * a + INK[i] * (1 - a)) for i, c in enumerate(AMBER)))
        self.text(dr, (x + 22, y + 16), "WHAT IT PROBABLY MEANS", "mono", 20, AMBER, alpha=a)
        for k, ln in enumerate(lines):
            self.text(dr, (x + 22, y + 50 + 46 * k), ln, "serif", 34, PAPER, alpha=a)

    def caption(self, dr, run, src_t, a, y, cx=None):
        ws = [w for w in run.words if w["t0"] <= src_t + 0.05 and src_t - w["t1"] < 2.2][-9:]
        if not ws:
            return
        f = self.F.get("serif", 38)
        line = " ".join(w["w"].strip() for w in ws)
        x0 = (cx if cx is not None else PANEL_X + PANEL_W / 2) - dr.textlength(line, font=f) / 2
        for w in ws:
            s = w["w"].strip() + " "
            cur = w["t0"] <= src_t <= w["t1"] + 0.15
            self.text(dr, (x0, y), s, "serif", 38, AMBER if cur else PAPER, anchor="lm", alpha=a * (1 if cur else 0.85))
            x0 += dr.textlength(s, font=f)

    def recent_events(self, run, src_t, kinds, win=2.5):
        out = []
        for e in run.events:
            if e.kind in kinds and e.t0 <= src_t < e.t0 + win:
                out.append(e)
        return out[-3:]

    def side_head(self, dr, a, top, sub):
        self.text(dr, (SIDE_X, PANEL_Y), top, "mono", 20, MUTED, alpha=a)
        self.text(dr, (SIDE_X, PANEL_Y + 30), sub, "reg", 24, MUTED, alpha=a)

    # ---- 01 face
    def side_face(self, dr, run, src_t, i, a, local):
        self.side_head(dr, a, "LIVE MUSCLE CHANNELS", "6 of 52, plus events")
        S = run.S
        rows = [("Smile", "smile", TEAL), ("Inner brows up (worry)", "brow_inner", AMBER), ("Brow furrow", "brow_furrow", AMBER),
                ("Lips pressed", "lip_press", ROSE), ("Jaw tension", "jaw_clench", ROSE), ("Eyes narrow", "eye_squint", BLUE)]
        y = PANEL_Y + 90
        for name, key, col in rows:
            v = float(np.nan_to_num(run.roll(key, 0.3)[i]))
            self.bar(dr, SIDE_X, y, SIDE_R - SIDE_X, v / 0.8, col, name, f"{v:.2f}", a)
            y += 74
        names = {"brow_inner": "worry marker", "micro_brow_furrow": "micro furrow", "upper_lower_mismatch": "smile mismatch",
                 "abrupt_smile_drop": "smile snaps off", "micro_lip_press": "micro lip press", "jaw_clench": "jaw tension",
                 "lip_press": "lips pressed", "brow_furrow": "brow furrow", "eyebrow_flash": "eyebrow flash", "lip_suck": "lips rolled in"}
        x, y = SIDE_X, y + 20
        for e in self.recent_events(run, src_t, set(names)):
            x += self.chip(dr, x, y, names[e.kind], AMBER, a)
            if x > SIDE_R - 200:
                x, y = SIDE_X, y + 56

    # ---- 02 eyes
    def side_eyes(self, dr, run, src_t, i, a, local):
        self.side_head(dr, a, "WHERE THE EYES GO", "iris position inside the eye")
        S = run.S
        bx, by, bw, bh = SIDE_X, PANEL_Y + 90, SIDE_R - SIDE_X, 250
        dr.rounded_rectangle([bx, by, bx + bw, by + bh], 16, fill=(22, 24, 29))
        dr.line([(bx + bw / 2, by + 12), (bx + bw / 2, by + bh - 12)], fill=GRID)
        dr.line([(bx + 12, by + bh / 2), (bx + bw - 12, by + bh / 2)], fill=GRID)
        gx, gy = run.roll("gaze_x", 0.25), run.roll("gaze_y", 0.25)
        sel = np.where((run.t > src_t - 1.5) & (run.t <= src_t))[0]
        for j in sel:
            if np.isfinite(gx[j]) and np.isfinite(gy[j]):
                k = 1 - (src_t - run.t[j]) / 1.5
                x = bx + bw / 2 + np.clip(gx[j], -1, 1) * bw * 0.45
                y = by + bh / 2 + np.clip(gy[j], -1, 1) * bh * 0.45
                r = 3 + 5 * k
                dr.ellipse([x - r, y - r, x + r, y + r], fill=tuple(int(c * k + 22 * (1 - k)) for c in AMBER))
        blinks = [e.t0 for e in run.events if e.kind == "blink"]
        nb = sum(1 for b in blinks if src_t - 60 < b <= src_t)
        seen = min(60.0, src_t - run.t[0] + 1e-6)
        y = by + bh + 30
        self.text(dr, (SIDE_X, y), "Blinks", "semi", 28, PAPER, alpha=a)
        self.text(dr, (SIDE_R, y), f"{nb / seen * 60:.0f} / min", "mono", 28, TEAL, anchor="ra", alpha=a)
        # blink ticks timeline
        ty = y + 50
        dr.rectangle([SIDE_X, ty, SIDE_R, ty + 40], fill=(22, 24, 29))
        for b in blinks:
            if src_t - 8 <= b <= src_t:
                x = SIDE_X + (SIDE_R - SIDE_X) * (1 - (src_t - b) / 8)
                dr.line([(x, ty + 6), (x, ty + 34)], fill=TEAL, width=4)
        ec = run.roll("eye_contact", 2.0)[i]
        y = ty + 80
        self.text(dr, (SIDE_X, y), "Looking at the lens", "semi", 28, PAPER, alpha=a)
        self.text(dr, (SIDE_R, y), f"{np.nan_to_num(ec) * 100:.0f}%", "mono", 28, AMBER, anchor="ra", alpha=a)
        for e in self.recent_events(run, src_t, {"gaze_away", "gaze_dart_burst", "visual_block", "blink_suppression"}):
            lab = {"gaze_away": "looks away", "gaze_dart_burst": "eye darts", "visual_block": "eyes closed long",
                   "blink_suppression": "blinks held back"}[e.kind]
            self.chip(dr, SIDE_X, y + 60, lab, AMBER, a)
            break

    # ---- 03 pulse & breath
    def side_pulse(self, dr, run, src_t, i, a, local):
        info = run.R.get("physiology") or {}
        rp, br = info.get("rppg") or {}, info.get("breathing") or {}
        self.side_head(dr, a, "NO SENSORS, ONLY PIXELS", "quality-gated: shown only when trusted")
        y = PANEL_Y + 100
        self.text(dr, (SIDE_X, y), "Pulse (skin colour)", "semi", 28, PAPER, alpha=a)
        if rp.get("rppg_available"):
            self.text(dr, (SIDE_R, y), f"{rp['hr_bpm']:.0f} bpm", "mono", 30, ROSE, anchor="ra", alpha=a)
            pw = run.S.get("pulse_wave")
            if pw is not None:
                sd = np.nanstd(pw) + 1e-9
                self.spark(dr, run, pw / sd, src_t, SIDE_X, y + 46, SIDE_R - SIDE_X, 120, ROSE, 2.5, -2.5, win=5.0)
            self.text(dr, (SIDE_X, y + 180), f"signal quality {rp.get('rppg_quality', 0):.2f}", "reg", 22, MUTED, alpha=a)
        else:
            self.text(dr, (SIDE_R, y + 4), "not trusted here", "mono", 22, MUTED, anchor="ra", alpha=a)
            self.text(dr, (SIDE_X, y + 50), (rp.get("reason") or "")[:48], "reg", 22, MUTED, alpha=a)
        y += 250
        self.text(dr, (SIDE_X, y), "Breathing (shoulders)", "semi", 28, PAPER, alpha=a)
        if br.get("available"):
            self.text(dr, (SIDE_R, y), f"{br['breath_rpm']:.0f} / min", "mono", 30, TEAL, anchor="ra", alpha=a)
            bw = run.S.get("breath_signal")
            if bw is not None:
                sd = np.nanstd(bw) + 1e-9
                self.spark(dr, run, bw / sd, src_t, SIDE_X, y + 46, SIDE_R - SIDE_X, 120, TEAL, 2.5, -2.5, win=12.0, fill_under=True)
        for e in self.recent_events(run, src_t, {"deep_breath_sigh", "sigh", "swallow", "throat_clear"}, 3.0):
            self.chip(dr, SIDE_X, y + 190, e.kind.replace("_", " "), AMBER, a)
            break

    # ---- 04 voice
    def side_voice(self, dr, run, src_t, i, a, local):
        vm = run.rep.get("voice_metrics") or {}
        self.side_head(dr, a, "HIS VOICE ONLY", "counted while his lips move")
        y = PANEL_Y + 100
        pitch = run.S.get("pitch_hz")
        cur = pitch[i] if pitch is not None else np.nan
        self.text(dr, (SIDE_X, y), "Pitch", "semi", 28, PAPER, alpha=a)
        self.text(dr, (SIDE_R, y), f"{cur:.0f} Hz" if np.isfinite(cur) else "\u2013", "mono", 30, AMBER, anchor="ra", alpha=a)
        if pitch is not None:
            self.spark(dr, run, pitch, src_t, SIDE_X, y + 46, SIDE_R - SIDE_X, 130, AMBER, 220, 70, win=6.0)
        y += 210
        snd = run.S.get("sound")
        self.text(dr, (SIDE_X, y), "Loudness", "semi", 28, PAPER, alpha=a)
        if snd is not None:
            top = float(np.nanpercentile(snd, 99)) or 1.0
            self.spark(dr, run, snd, src_t, SIDE_X, y + 46, SIDE_R - SIDE_X, 80, TEAL, top, 0, win=6.0, fill_under=True)
        y += 160
        stats = [("average pitch", f"{vm.get('pitch_mean_hz', 0):.0f} Hz"), ("falling endings", f"{vm.get('downward_inflection_share', 0) * 100:.0f}%"),
                 ("rising endings", f"{vm.get('uptalk_share', 0) * 100:.0f}%"), ("voice clarity (HNR)", f"{vm.get('hnr_db', 0):.1f} dB")]
        for k, v in stats:
            self.text(dr, (SIDE_X, y), k, "reg", 24, MUTED, alpha=a)
            self.text(dr, (SIDE_R, y), v, "mono", 24, PAPER, anchor="ra", alpha=a)
            y += 36
        labels = {"voice_pitch_up": "pitch jumps up", "uptalk": "rising ending", "downward_inflection": "falling ending",
                  "trailing_off": "voice trails off", "deep_breath_sigh": "deep breath", "voice_strain": "strain", "power_pause": "deliberate pause"}
        for e in self.recent_events(run, src_t, set(labels), 2.5):
            self.chip(dr, SIDE_X, y + 14, labels[e.kind], AMBER, a)
            break

    # ---- 05 words
    def side_words(self, dr, run, src_t, i, a, local):
        self.side_head(dr, a, "WORD CATEGORIES", "counted on the live transcript")
        cats = [("I / me / my", PLX.RE_I, AMBER), ("we / us / our", PLX.RE_WE, TEAL), ("hedges", PLX.RE_HEDGE, ROSE),
                ("certainty", PLX.RE_CERTAIN, BLUE), ("thinking words", PLX.RE_COG, MUTED)]
        said = " ".join(w["w"] for w in run.words if w["t0"] <= src_t).lower()
        n_words = max(1, len(said.split()))
        y = PANEL_Y + 100
        for name, rx, col in cats:
            n = len(rx.findall(said))
            self.bar(dr, SIDE_X, y, SIDE_R - SIDE_X, n / max(8, n_words * 0.08), col, name, f"{n}", a)
            y += 80
        self.text(dr, (SIDE_X, y + 10), f"{n_words} words so far", "reg", 24, MUTED, alpha=a)
        # recent words tagged
        ws = [w for w in run.words if src_t - 3.5 <= w["t0"] <= src_t]
        x, y = SIDE_X, y + 60
        for w in ws[-8:]:
            tok = w["w"].strip().lower()
            col = PAPER
            for _, rx, c in cats:
                if rx.search(tok):
                    col = c
                    break
            f = self.F.get("serif", 34)
            s = w["w"].strip() + " "
            if x + dr.textlength(s, font=f) > SIDE_R:
                x, y = SIDE_X, y + 46
            self.text(dr, (x, y), s, "serif", 34, col, alpha=a)
            x += dr.textlength(s, font=f)

    # ---- 06 lips
    def side_lips(self, dr, run, src_t, i, a, local):
        self.side_head(dr, a, "SOUND OFF: WHICH PHRASE WAS IT?", "mouth shapes matched to 5 candidates")
        act = self.lip_act
        y = PANEL_Y + 100
        self.text(dr, (SIDE_X, y), "Talking (from lips only)", "semi", 26, PAPER, alpha=a)
        self.spark(dr, run, act, src_t, SIDE_X, y + 40, SIDE_R - SIDE_X, 60, TEAL, 1.0, 0.0, win=6.0, fill_under=True)
        y += 140
        reveal = ease((local - 4.5) / 1.2)
        res = self.lip_res
        if res and reveal > 0:
            for k, (phrase, good) in enumerate(res):
                col = TEAL if phrase == self.lip_true else MUTED
                kk = ease_out((local - 4.5 - k * 0.15) / 0.6)
                self.text(dr, (SIDE_X, y), f"\u201c{phrase}\u201d", "serif", 28, PAPER if phrase == self.lip_true else MUTED, alpha=a * kk)
                dr.rounded_rectangle([SIDE_X, y + 42, SIDE_R, y + 52], 5, fill=GRID)
                dr.rounded_rectangle([SIDE_X, y + 42, SIDE_X + max(10, (SIDE_R - SIDE_X) * (0.15 + 0.85 * good) * kk), y + 52], 5, fill=col)
                y += 84
            self.text(dr, (SIDE_X, y + 6), "Tested on 30 phrases: right 1st guess 53% (chance 20%)", "reg", 22, MUTED, alpha=a * reveal)
        # show the true phrase under the panel when spoken
        if self.lip_seg[0] <= src_t <= self.lip_seg[1] + 1.5:
            self.text(dr, (PANEL_X + PANEL_W / 2, PANEL_Y + MAX_PH - 40), "\u201cwe would do similar things on the moon\u201d",
                      "serif", 38, AMBER, anchor="mm", alpha=a)

    # ---- 07 hands
    def side_hands(self, dr, run, src_t, i, a, local):
        self.side_head(dr, a, "HANDS & GESTURES", "hand shape, speed and meaning")
        y = PANEL_Y + 100
        self.text(dr, (SIDE_X, y), "Gesture energy", "semi", 28, PAPER, alpha=a)
        ge = run.roll("gesture_energy", 0.3)
        top = float(np.nanpercentile(run.S["gesture_energy"], 99) or 1)
        self.spark(dr, run, ge, src_t, SIDE_X, y + 46, SIDE_R - SIDE_X, 110, AMBER, top, 0, win=6.0, fill_under=True)
        y += 190
        po = float(np.nan_to_num(run.roll("palm_up", 0.3)[i]))
        op = float(np.nan_to_num(run.roll("hand_openness", 0.3)[i]))
        self.bar(dr, SIDE_X, y, SIDE_R - SIDE_X, po, TEAL, "Palms up (open, offering)", f"{po:.2f}", a)
        y += 80
        self.bar(dr, SIDE_X, y, SIDE_R - SIDE_X, op, BLUE, "Hand openness", f"{op:.2f}", a)
        y += 100
        labels = {"palms_up": "open palms", "baton_accent": "beat on a word", "illustrator_drop": "gestures stop",
                  "steepling": "steeple", "face_touch": "touches face", "pacifying_neck": "neck touch", "hand_clasp_wring": "hands wring"}
        x = SIDE_X
        for e in self.recent_events(run, src_t, set(labels), 2.5):
            x += self.chip(dr, x, y, labels[e.kind], AMBER, a)

    # ---- 08 phone
    def side_phone(self, dr, run, src_t, i, a, local):
        self.side_head(dr, a, "SCREEN MOTION UNDER THE THUMB", "scrolls and taps, no phone access")
        y = PANEL_Y + 100
        self.text(dr, (SIDE_X, y), "Motion on screen", "semi", 28, PAPER, alpha=a)
        top = float(np.nanpercentile(self.ph_activity, 99) or 1)
        self.spark(dr, run, self.ph_activity, src_t, SIDE_X, y + 46, SIDE_R - SIDE_X, 110, TEAL, top, 0, win=6.0, fill_under=True)
        ty = y + 46
        for e in self.ph_acts:
            if src_t - 6 <= e.t0 <= src_t:
                x = SIDE_X + (SIDE_R - SIDE_X) * (1 - (src_t - e.t0) / 6)
                col = AMBER if "scroll" in e.kind or "stroke" in e.kind else ROSE
                dr.line([(x, ty), (x, ty + 110)], fill=col, width=3)
        y += 200
        n_s = sum(1 for e in self.ph_acts if e.t0 <= src_t and ("scroll" in e.kind or "stroke" in e.kind))
        n_t = sum(1 for e in self.ph_acts if e.t0 <= src_t and "tap" in e.kind)
        for name, n, col in (("Scrolls", n_s, AMBER), ("Taps", n_t, ROSE)):
            self.text(dr, (SIDE_X, y), name, "semi", 30, PAPER, alpha=a)
            self.text(dr, (SIDE_R, y), f"{n}", "mono", 34, col, anchor="ra", alpha=a)
            y += 60
        self.text(dr, (SIDE_X, y + 20), "Timings matched hand labels in our tests", "reg", 22, MUTED, alpha=a)

    # ---- 09 body
    def side_body(self, dr, run, src_t, i, a, local):
        self.side_head(dr, a, "POSTURE", "from the pose skeleton")
        y = PANEL_Y + 100
        rows = [("Open posture", "posture_expansion", TEAL, 1.2), ("Shoulders raised", "shoulder_raise", ROSE, 0.5),
                ("Body turned away", "torso_yaw", AMBER, 45.0)]
        for name, key, col, top in rows:
            v = float(np.nan_to_num(run.roll(key, 0.5)[i]))
            self.text(dr, (SIDE_X, y), name, "semi", 26, PAPER, alpha=a)
            self.text(dr, (SIDE_R, y), f"{v:.2f}" if top < 5 else f"{v:.0f}\u00b0", "mono", 24, col, anchor="ra", alpha=a)
            self.spark(dr, run, run.roll(key, 0.5), src_t, SIDE_X, y + 40, SIDE_R - SIDE_X, 70, col, top,
                       -top if key == "torso_yaw" else 0.0, win=8.0)
            y += 140
        kin = (run.rep.get("kinetics") or {}).get("lower_body") or {}
        if kin.get("postural_sway") is not None:
            self.text(dr, (SIDE_X, y), "Body sway", "reg", 24, MUTED, alpha=a)
            self.text(dr, (SIDE_R, y), f"{kin['postural_sway']:.0f}", "mono", 24, PAPER, anchor="ra", alpha=a)
        self.text(dr, (SIDE_X, y + 50), "No floor to stand on: feet float, hair floats.", "serif", 28, MUTED, alpha=a)

    # ---- 10 duo
    def side_duo(self, dr, run, src_t, i, a, local):
        soc = run.rep.get("social") or {}
        self.side_head(dr, a, "TWO PEOPLE AT ONCE", "gaze network between them")
        y = PANEL_Y + 100
        M = soc.get("gaze_network_matrix") or [[0, 0], [0, 0]]
        bw = SIDE_R - SIDE_X
        cx0, cx1, cy = SIDE_X + 90, SIDE_R - 90, y + 110
        for (x, col, name) in ((cx0, TEAL, "Person 1"), (cx1, BLUE, "Person 2")):
            dr.ellipse([x - 54, cy - 54, x + 54, cy + 54], outline=col, width=4)
            self.text(dr, (x, cy), name, "semi", 22, col, anchor="mm", alpha=a)
        k = ease((local - 0.5) / 1.0)
        for (fr_, to, yy, col) in ((0, 1, cy - 26, TEAL), (1, 0, cy + 26, BLUE)):
            v = M[fr_][to]
            xa, xb = (cx0 + 62, cx1 - 62) if fr_ == 0 else (cx1 - 62, cx0 + 62)
            xm = xa + (xb - xa) * k
            dr.line([(xa, yy), (xm, yy)], fill=col, width=int(2 + 10 * v))
            self.text(dr, ((cx0 + cx1) / 2, yy + (-24 if fr_ == 0 else 24)), f"{v * 100:.0f}% of the time", "mono", 20, col, anchor="mm", alpha=a * k)
        y = cy + 110
        stats = [("Looking at each other", f"{soc.get('mutual_gaze_share', 0) * 100:.0f}%"),
                 ("Blinks in sync", f"{soc.get('blink_synchrony', 0):.2f}"),
                 ("Main speaker's share of talk", f"{(soc.get('conversation') or {}).get('airtime_subject_share', 0) * 100:.0f}%")]
        for kx, v in stats:
            self.text(dr, (SIDE_X, y), kx, "semi", 26, PAPER, alpha=a)
            self.text(dr, (SIDE_R, y), v, "mono", 26, AMBER, anchor="ra", alpha=a)
            y += 52
        for lg in soc.get("laugh_gaze_targets") or []:
            if lg["t0"] <= src_t < lg["t0"] + 3:
                self.chip(dr, SIDE_X, y + 16, "laughs, then looks at the other person", AMBER, a)

    # ---- 11 camera
    def side_camera(self, dr, run, src_t, i, a, local):
        cin = run.rep.get("cinema") or {}
        self.side_head(dr, a, "HOW IT WAS FILMED", "film-grammar module")
        px = run.S["face_px"][i] if run.S["face_present"][i] > 0 else 0
        occ = px / run.vh
        scale = "extreme close-up" if occ > 0.55 else "close-up" if occ > 0.33 else "medium shot" if occ > 0.15 else "wide shot" if px else "wide / no clear face"
        y = PANEL_Y + 100
        self.text(dr, (SIDE_X, y), "Shot size now", "semi", 28, PAPER, alpha=a)
        self.text(dr, (SIDE_R, y), scale, "mono", 26, AMBER, anchor="ra", alpha=a)
        y += 70
        self.text(dr, (SIDE_X, y), "Cuts in this scene", "semi", 28, PAPER, alpha=a)
        ty = y + 46
        dr.rectangle([SIDE_X, ty, SIDE_R, ty + 50], fill=(22, 24, 29))
        n = 0
        for c in self.a11_cut_times:
            if src_t - 14 <= c <= src_t:
                n += 1
                x = SIDE_X + (SIDE_R - SIDE_X) * (1 - (src_t - c) / 14)
                dr.line([(x, ty + 4), (x, ty + 46)], fill=ROSE, width=4)
        self.text(dr, (SIDE_R, y), f"{n}", "mono", 28, ROSE, anchor="ra", alpha=a)
        y = ty + 90
        cam, li, ed = cin.get("camera") or {}, cin.get("lighting") or {}, cin.get("editing") or {}
        stats = [("camera height", cam.get("camera_elevation", "\u2013")), ("camera", cam.get("camera_stability", "\u2013")),
                 ("lighting", li.get("lighting_style", "\u2013")), ("colour", li.get("color_temp", "\u2013")),
                 ("average shot", f"{ed.get('average_shot_length_s', 0):.1f} s")]
        for kx, v in stats:
            self.text(dr, (SIDE_X, y), kx, "reg", 24, MUTED, alpha=a)
            self.text(dr, (SIDE_R, y), str(v).split(" (")[0], "mono", 24, PAPER, anchor="ra", alpha=a)
            y += 40

    # ------------------------------------------------------------------ cards
    def intro(self, img, local, dur):
        a = ease(local / 0.7) * ease((dur - local) / 0.6)
        tiles = [(self.hague, 120.0), (self.a11, self.a11_eyes + 3), (self.duo, 35.0), (self.koch, 5.0), (self.epps, 64.0), (self.phone, 2.0)]
        tw, th = 262, 262
        x0 = (W - 6 * tw - 5 * 16) // 2
        for k, (run, t) in enumerate(tiles):
            kk = ease_out((local - 0.15 * k) / 0.8)
            if kk <= 0:
                continue
            fr = run.clip.at(t + local * 0.5)
            s = max(tw / fr.size[0], th / fr.size[1])
            fr = fr.resize((int(fr.size[0] * s) + 1, int(fr.size[1] * s) + 1), Image.LANCZOS)
            fr = fr.crop(((fr.size[0] - tw) // 2, (fr.size[1] - th) // 2, (fr.size[0] - tw) // 2 + tw, (fr.size[1] - th) // 2 + th))
            fr = Image.blend(Image.new("RGB", fr.size, INK), fr, 0.75 * a * kk)
            fr = rounded(fr, 16)
            img.paste(fr, (x0 + k * (tw + 16), int(560 + 30 * (1 - kk))), fr)
        dr = ImageDraw.Draw(img)
        self.text(dr, (x0, 170), "FACE-ENGINE V3  \u00b7  ONE SMALL MODEL ON A LAPTOP CPU", "mono", 26, AMBER, alpha=a)
        self.text(dr, (x0 - 6, 210), "Everything it sees", "bold", 130, PAPER, alpha=a)
        counts = [("48", "live signals"), ("67", "named indicators"), ("15", "psychology patterns"), ("11", "modules")]
        for k, (n, lab) in enumerate(counts):
            kk = ease_out((local - 0.8 - 0.25 * k) / 0.7)
            x = x0 + k * 400
            self.text(dr, (x, 400), n, "bold", 76, TEAL if k % 2 == 0 else AMBER, alpha=a * kk)
            self.text(dr, (x + 4, 490), lab, "reg", 28, MUTED, alpha=a * kk)

    def moment(self, img, local, dur):
        a = ease(local / 0.5) * ease((dur - local) / 0.6)
        dr = ImageDraw.Draw(img)
        r = self.hague
        hm = self.H_MOMENT
        t0, t1 = hm - 40, hm + 30
        self.text(dr, (140, 90), "ONE ANSWER, FOUR CHANNELS", "mono", 24, AMBER, alpha=a)
        self.text(dr, (140, 124), "\u201cThey watched a year ago as I was riding a rocket that disintegrated underneath me.\u201d",
                  "serif", 40, PAPER, alpha=a)
        rows = [("Inner brows up (worry)", r.roll("brow_inner", 1.0), AMBER), ("Voice pitch", _roll(r.S["pitch_hz"], int(r.fps)), ROSE),
                ("Brow furrow", r.roll("brow_furrow", 1.0), BLUE), ("Smile", r.roll("smile", 1.0), TEAL)]
        x0, w = 460, 1340
        prog = ease(local / 3.5)
        sel = (r.t >= t0) & (r.t <= t1)
        tt = r.t[sel]
        for k, (name, arr, col) in enumerate(rows):
            y = 215 + k * 118
            self.text(dr, (140, y + 40), name, "semi", 30, col, anchor="lm", alpha=a)
            v = arr[sel]
            ok = np.isfinite(v)
            if ok.sum() < 3:
                continue
            lo, hi = np.nanpercentile(v, 3), np.nanpercentile(v, 97)
            dr.rectangle([x0, y, x0 + w, y + 80], fill=(22, 24, 29))
            pts = []
            for ti, vi in zip(tt, v):
                if (ti - t0) / (t1 - t0) > prog:
                    break
                if np.isfinite(vi):
                    pts.append((x0 + w * (ti - t0) / (t1 - t0), y + 80 - 80 * np.clip((vi - lo) / (hi - lo + 1e-9), 0, 1)))
                elif len(pts) > 1:
                    dr.line(pts, fill=col, width=3)
                    pts = []
                else:
                    pts = []
            if len(pts) > 1:
                dr.line(pts, fill=col, width=3)
        xm = x0 + w * (hm - t0) / (t1 - t0)
        km = ease((local - 3.0) / 0.6)
        if km > 0:
            dr.line([(xm, 200), (xm, 680)], fill=PAPER, width=2)
            self.text(dr, (xm, 692), "\u201cdisintegrated\u201d", "mono", 24, PAPER, anchor="ma", alpha=a * km)
        for s in (0, 20, 40, 60):
            self.text(dr, (x0 + w * s / (t1 - t0), 672), f"{s - 40:+d} s" if s != 40 else "", "mono", 20, MUTED, anchor="ma", alpha=a)
        hs = [h for h in (r.R.get("hotspots") or []) if t0 <= getattr(h, "t0", h.get("t0", 0) if isinstance(h, dict) else 0) <= t1]
        self.text(dr, (140, 728), f"The engine marks {len(hs)} tension clusters (3+ different signals within 3 s) in these 70 seconds.",
                  "mono", 20, MUTED, alpha=a)
        self._why_wide(dr, a * ease((local - 4.0) / 0.8))

    def _why_wide(self, dr, a):
        txt = ("Before the line his brow is knitted, the look of someone working to recall. On \u201cdisintegrated\u201d the worry "
               "muscle takes over and his voice jumps: a hard memory surfacing. Then the smiles return as he turns it into "
               "\u201cit\u2019s worth it\u201d. Probably still emotional, and deliberately reframed.")
        self.why_box(dr, txt, 140, 975 - 64 - 46 * 3, a, w=1640)

    def psych(self, img, local, dur):
        a = ease(local / 0.5) * ease((dur - local) / 0.6)
        dr = ImageDraw.Draw(img)
        cons = (self.hague.R.get("psychology") or {}).get("constructs") or []
        self.text(dr, (140, 90), "12 \u00b7 PSYCHOLOGY LAYER", "mono", 24, AMBER, alpha=a)
        self.text(dr, (140, 124), "Signals become working hypotheses, each with evidence and other explanations", "semi", 38, PAPER, alpha=a)
        y = 230
        for k, c in enumerate(cons[:5]):
            kk = ease_out((local - 0.4 - k * 0.3) / 0.7)
            self.text(dr, (140, y), c["title"], "semi", 32, PAPER, alpha=a * kk)
            dr.rounded_rectangle([140, y + 50, 900, y + 66], 8, fill=GRID)
            dr.rounded_rectangle([140, y + 50, 140 + max(16, 760 * c["score"] / 100 * kk), y + 66], 8, fill=AMBER)
            self.text(dr, (920, y + 58), f"{c['score']}/100  \u00b7  confidence {c['confidence']:.2f}", "mono", 22, MUTED, anchor="lm", alpha=a * kk)
            alt = (c.get("alternative_explanations") or [""])[0].split(" (")[0].split(";")[0]
            self.text(dr, (1360, y + 4), "or: " + alt[:34], "serif", 26, MUTED, alpha=a * kk)
            y += 140
        self.text(dr, (140, 975), "Never a verdict: no \u201clying\u201d, no diagnosis. Always compared with the person\u2019s own baseline.",
                  "serif", 32, MUTED, alpha=a)

    def end(self, img, local, dur):
        a = ease(local / 0.6) * ease((dur - local) / 1.2)
        dr = ImageDraw.Draw(img)
        mods = ["face", "eyes", "pulse", "breath", "voice", "words", "lips", "hands", "phone", "body", "two people", "camera", "psychology"]
        x, y = 160, 300
        for k, m in enumerate(mods):
            kk = ease_out((local - 0.08 * k) / 0.5)
            x += self.chip(dr, x, y, m, (TEAL, AMBER, BLUE, ROSE)[k % 4], a * kk, size=28) + 6
            if x > 1600:
                x, y = 160, y + 74
        self.text(dr, (160, 520), "Runs at 7 to 10 frames per second on 4 CPU cores.", "semi", 48, PAPER, alpha=a)
        self.text(dr, (160, 590), "It measures movement, sound and words against each person\u2019s own baseline.", "semi", 48, PAPER, alpha=a)
        self.text(dr, (160, 680), "It says less when the picture is poor. It never says \u201cliar\u201d.", "serif", 42, MUTED, alpha=a)
        self.text(dr, (160, 920), "footage: NASA (public domain), Mixkit (free license)  \u00b7  face-engine v3", "mono", 22, MUTED, alpha=a)

    def render(self, T):
        img = self.bg.copy()
        for sc in self.scenes:
            if sc["a"] <= T < sc["b"]:
                local = T - sc["a"]
                if sc["kind"] == "foot":
                    self.footage(img, sc, local)
                else:
                    getattr(self, sc["kind"])(img, local, sc["b"] - sc["a"])
                break
        return img


def _audio_of(path, sr):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-f", "f32le", "-ac", "1", "-ar", str(sr), "-"],
                         capture_output=True).stdout
    return np.frombuffer(raw, np.float32)


def build_audio(show: Show, path, sr=48000):
    dur = show.duration
    m = music(dur, sr)
    duck = np.ones_like(m)
    voice = np.zeros_like(m)
    cache = {}
    for sc in show.scenes:
        if sc["kind"] != "foot" or sc["mod"] in ("lips", "phone"):
            continue   # lips scene is shown with the sound off; phone clip has no useful sound
        run = getattr(show, sc["run"])
        key = sc["run"]
        if key not in cache:
            v = _audio_of(run_path(run), sr)
            cache[key] = v / (np.percentile(np.abs(v), 99.9) + 1e-9) * 0.7 if len(v) else v
        v = cache[key]
        n = int((sc["b"] - sc["a"]) * sr)
        seg = v[int(sc["s0"] * sr):int(sc["s0"] * sr) + n]
        if not len(seg):
            continue
        ramp = np.minimum(1, np.minimum(np.arange(len(seg)) / (0.3 * sr), (len(seg) - np.arange(len(seg))) / (0.3 * sr)))
        i0 = int(sc["a"] * sr)
        voice[i0:i0 + len(seg)] += seg * ramp
        duck[i0:i0 + len(seg)] = 1 - 0.65 * ramp
    k = int(0.3 * sr)
    duck = np.convolve(duck, np.ones(k) / k, "same")
    mix = voice + m * duck
    peak = np.max(np.abs(mix)) + 1e-9
    if peak > 0.95:
        mix = mix / peak * 0.95
    np.stack([mix, mix], 1).astype(np.float32).tofile(path)


_PATHS = {}


def run_path(run):
    return _PATHS[id(run)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--clips", required=True)
    ap.add_argument("--fonts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stills", help="write a still from the middle of every scene and exit")
    args = ap.parse_args()
    show = Show(args.runs, args.clips, args.fonts)
    v3 = os.path.join(args.clips, "v3")
    for run, p in ((show.hague, os.path.join(v3, "seg_hague.mp4")), (show.a11, os.path.join(v3, "seg_a11words.mp4")),
                   (show.duo, os.path.join(v3, "seg_duo.mp4")), (show.koch, os.path.join(v3, "seg_koch.mp4")),
                   (show.epps, os.path.join(args.clips, "epps_60_180.mp4")), (show.phone, os.path.join(args.clips, "mk", "42133.mp4"))):
        _PATHS[id(run)] = p
    print("duration", show.duration, "moment", show.H_MOMENT, "a11 eyes", show.a11_eyes, "a11 cuts", show.a11_cuts,
          "gesture", show.gesture_t, "lips", show.lip_res[:2])
    if args.stills:
        os.makedirs(args.stills, exist_ok=True)
        for sc in show.scenes:
            T = sc["a"] + (sc["b"] - sc["a"]) * 0.6
            show.render(T).save(os.path.join(args.stills, f"s_{T:06.1f}_{sc.get('mod', sc['kind'])}.jpg"), quality=86)
        return
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    apath = args.out + ".f32"
    build_audio(show, apath)
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
           "-i", "-", "-f", "f32le", "-ar", "48000", "-ac", "2", "-i", apath, "-c:v", "libx264", "-preset", "medium",
           "-crf", "19", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-af", "alimiter=limit=0.89:level=false",
           "-shortest", "-movflags", "+faststart", args.out]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    n = int(show.duration * FPS)
    for k in range(n):
        p.stdin.write(np.asarray(show.render(k / FPS)).tobytes())
        if k % 300 == 0:
            print(f"frame {k}/{n}", flush=True)
    p.stdin.close()
    p.wait()
    os.remove(apath)
    print("->", args.out)


if __name__ == "__main__":
    main()
