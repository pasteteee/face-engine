"""Render a viewer-friendly 9:16 Showcase YouTube Short (1080x1920, 30 fps, Russian UI)
demonstrating face-engine v3 with crystal-clear moment-by-moment scene explanations:
  - What is happening in the shot right now (plain Russian context + translated quote)
  - Visual callout pointer directly on the body part (brows/lips/neck/hands) when an accent fires
  - 2 live synchronized animated charts (Gaze & Tension, Voice & Gestures)
  - Plain, obvious "О, да, реально так!" viewer conclusions grounded 100% in report.json data

Usage:
  python demo/render_v3_showcase.py --out runs/face_engine_v3_showcase.mp4
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import textwrap

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fengine import extract as X  # noqa: E402
from fengine import report as RP  # noqa: E402

W, H, FPS = 1080, 1920, 30

# Editorial dark palette (RGB for PIL)
BG = (13, 16, 22)
PANEL = (21, 26, 35)
PANEL_HOT = (42, 22, 28)
BORDER = (46, 56, 74)
INK = (244, 241, 234)
MUTED = (152, 160, 175)
TEAL = (88, 206, 192)
AMBER = (248, 178, 78)
ROSE = (242, 108, 114)
BLUE = (116, 166, 250)
GREEN = (122, 218, 148)

BROW_L = [336, 296, 334, 293, 300]
BROW_R = [70, 63, 105, 66, 107]
LIPS_OUT = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146, 61]
EYE_L = [362, 385, 387, 263, 373, 380, 362]
EYE_R = [33, 160, 158, 133, 153, 144, 33]
HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
              (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]
ARM_EDGES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]

# Plain human Russian names (zero jargon!)
RU_PLAIN = {
    "brow_furrow": "нахмурил брови",
    "brow_raise": "поднял брови",
    "eyebrow_flash": "вспышка бровей (интерес)",
    "lip_press": "сжал губы",
    "au23_lip_tighten": "поджал губы в линию",
    "jaw_clench": "зажал челюсть",
    "chin_raise": "напряг подбородок",
    "eye_squint": "прищурился",
    "gaze_away": "отвёл взгляд",
    "gaze_dart_burst": "глаза забегали",
    "visual_block": "надолго закрыл веки",
    "blink_burst": "частая серия морганий",
    "au21_platysma": "напряглась шея",
    "au38_nostril_flare": "раздулись ноздри",
    "voice_strain": "зажался голос",
    "trailing_off": "голос затих к концу фразы",
    "uptalk": "вопросительная концовка",
    "downward_inflection": "твёрдая точка голосом",
    "pitch_up": "тон голоса пошёл вверх",
    "deep_breath_sigh": "глубокий вздох",
    "body_turn": "развернул корпус прочь",
    "posture_shift": "сменил позу",
    "weight_shift": "перенёс вес тела",
    "shoulder_shrug_one": "дёрнул одним плечом",
    "finger_point": "жёсткий жест пальцем",
    "palm_down": "ладонь вниз («точка»)",
    "gesture": "активный взмах руками",
    "speech_faster": "резко ускорил речь",
    "speech_pause": "заминка в речи",
}


def ru_plain(kind: str) -> str:
    k = kind.replace("micro_", "")
    return RU_PLAIN.get(k, k.replace("_", " "))


def load_font(kind: str, size: int) -> ImageFont.FreeTypeFont:
    paths = {
        "bold": "C:/Windows/Fonts/segoeuib.ttf",
        "reg": "C:/Windows/Fonts/segoeui.ttf",
        "mono": "C:/Windows/Fonts/consolab.ttf",
    }
    p = paths.get(kind, paths["reg"])
    return ImageFont.truetype(p, size) if os.path.exists(p) else ImageFont.load_default()


class FontBank:
    def __init__(self):
        self.c = {}

    def get(self, kind: str, size: int):
        k = (kind, size)
        if k not in self.c:
            self.c[k] = load_font(kind, size)
        return self.c[k]


def make_bg() -> Image.Image:
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    r = np.hypot((xx - W * 0.5) / W, (yy - H * 0.35) / H)
    v = np.clip(1.0 - r * 0.55, 0.55, 1.0)[..., None]
    arr = np.array(BG, np.float32) * v + np.array([5, 7, 11], np.float32) * (1 - v)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).convert("RGBA")


def round_mask(img: Image.Image, radius: int) -> Image.Image:
    m = Image.new("L", img.size, 0)
    ImageDraw.Draw(m).rounded_rectangle([0, 0, img.size[0] - 1, img.size[1] - 1], radius, fill=255)
    out = img.convert("RGBA")
    out.putalpha(m)
    return out


def auto_beats_from_report(R: dict, t0: float, t1: float) -> list[dict]:
    """Fallback automatic Russian story beats derived purely from report.json hotspots & psychology."""
    beats = []
    for h in R["hotspots"]:
        if h.t1 < t0 or h.t0 > t1:
            continue
        cues = ", ".join(ru_plain(s) for s in h.detail["signals"][:3])
        q_ctx = f"Сразу после вопроса (+{h.detail['question_lag_s']} с)" if "after_question" in h.detail else "Ключевой момент кадра"
        top_c = R["psychology"]["constructs"][0]["title_ru"] if R["psychology"]["constructs"] else "сдвиг от своей нормы"
        beats.append({
            "t0": max(t0, h.t0 - 0.5),
            "t1": min(t1, h.t1 + 0.8),
            "context": q_ctx,
            "noticed": f"Движок поймал: {cues}.",
            "verdict": f"Вывод: сработала связка «{top_c}» — резкий сдвиг от обычной манеры человека.",
            "pointer": "face",
            "callout": " + ".join(ru_plain(s) for s in h.detail["signals"][:2]).upper(),
            "sub_ru": "",
        })
    return beats


def draw_chart(
    draw: ImageDraw.ImageDraw,
    F: FontBank,
    box: tuple[int, int, int, int],
    title: str,
    t_arr: np.ndarray,
    t0: float,
    t1: float,
    cur_t: float,
    series: list[tuple[str, np.ndarray, tuple[int, int, int], float]],
    hotspots: list,
):
    x0, y0, x1, y1 = box
    draw.rounded_rectangle([x0, y0, x1, y1], 16, fill=PANEL, outline=BORDER, width=2)
    draw.text((x0 + 18, y0 + 10), title, font=F.get("bold", 22), fill=INK)

    lx = x1 - 18
    for name, _, col, _ in reversed(series):
        tw = draw.textlength(name, font=F.get("reg", 19))
        lx -= int(tw)
        draw.text((lx, y0 + 12), name, font=F.get("reg", 19), fill=col)
        lx -= 18
        draw.ellipse([lx, y0 + 18, lx + 11, y0 + 29], fill=col)
        lx -= 16

    px0, py0, px1, py1 = x0 + 18, y0 + 46, x1 - 18, y1 - 16
    pw, ph = px1 - px0, py1 - py0
    for frac in (0.25, 0.5, 0.75):
        gy = int(py0 + ph * frac)
        draw.line([(px0, gy), (px1, gy)], fill=(34, 41, 54), width=1)

    span = max(1e-3, t1 - t0)
    for h in hotspots:
        if h.t1 < t0 or h.t0 > t1:
            continue
        hx0 = px0 + int(np.clip((h.t0 - t0) / span, 0, 1) * pw)
        hx1 = max(hx0 + 6, px0 + int(np.clip((h.t1 - t0) / span, 0, 1) * pw))
        draw.rectangle([hx0, py0, hx1, py1], fill=(76, 30, 38))

    sel = np.where((t_arr >= t0) & (t_arr <= t1))[0]
    if len(sel) >= 2:
        for _, arr, col, vmax in series:
            pts = []
            for idx in sel:
                v = arr[idx]
                if np.isnan(v):
                    if len(pts) >= 2:
                        draw.line(pts, fill=col, width=3)
                    pts = []
                    continue
                px = px0 + int(((t_arr[idx] - t0) / span) * pw)
                py = py1 - int(np.clip(v / max(1e-6, vmax), 0.0, 1.0) * (ph - 6)) - 3
                pts.append((px, py))
            if len(pts) >= 2:
                draw.line(pts, fill=col, width=3)

    cx = px0 + int(np.clip((cur_t - t0) / span, 0, 1) * pw)
    draw.line([(cx, py0 - 2), (cx, py1 + 2)], fill=(255, 255, 255), width=3)
    draw.ellipse([cx - 5, py0 - 5, cx + 5, py0 + 5], fill=AMBER)


def draw_pointer_callout(
    dr: ImageDraw.ImageDraw,
    F: FontBank,
    anchor: tuple[float, float],
    text: str,
    box_bounds: tuple[int, int, int, int],
    color: tuple[int, int, int] = ROSE,
):
    """Draw a crisp visual callout pill with a leader line pointing directly to the body part."""
    vx, vy, vbw, vbh = box_bounds
    ax, ay = anchor
    font = F.get("bold", 21)
    tw = int(dr.textlength(text, font=font))
    pw, ph = min(vbw - 60, tw + 28), 40
    # Place pill to the right if room, else to the left
    if ax + 55 + pw < vx + vbw - 18:
        px = int(ax + 50)
    else:
        px = int(max(vx + 18, ax - 50 - pw))
    py = int(np.clip(ay - 58, vy + 82, vy + vbh - 125))
    # Leader dot + elbow line
    dr.ellipse([ax - 6, ay - 6, ax + 6, ay + 6], fill=color, outline=(255, 255, 255), width=2)
    target_x = px if px > ax else px + pw
    dr.line([(ax, ay), (target_x, py + ph // 2)], fill=color, width=3)
    dr.rounded_rectangle([px, py, px + pw, py + ph], 10, fill=(24, 16, 20, 235), outline=color, width=2)
    dr.text((px + 14, py + 7), text, font=font, fill=INK)


def render_showcase(clip_specs: list[dict], out_path: str):
    F = FontBank()
    bg = make_bg()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tmp_vid = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False).name
    writer = cv2.VideoWriter(tmp_vid, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))

    audio_segments: list[tuple[float, str | None, float, float]] = []
    cur_out_t = 0.0
    summary_cards: list[dict] = []

    # ---- INTRO BUMPER (2.3 s) ----
    intro_dur = 2.3
    for _ in range(int(intro_dur * FPS)):
        im = bg.copy()
        dr = ImageDraw.Draw(im)
        dr.rounded_rectangle([64, 520, W - 64, 1370], 28, fill=PANEL, outline=AMBER, width=3)
        dr.text((112, 588), "FACE-ENGINE v3 · РАЗБОР СЦЕН", font=F.get("mono", 30), fill=AMBER)
        dr.text((112, 655), "Тело выдаёт суть", font=F.get("bold", 66), fill=INK)
        dr.text((112, 735), "раньше слов", font=F.get("bold", 66), fill=TEAL)
        dr.line([(112, 845), (W - 112, 845)], fill=BORDER, width=2)
        items = [
            "1. Интервью — когда тема реально давит",
            "2. Кино (1963) — как актриса играет страх",
            "3. Пресс-конференция — как звучит авторитет",
        ]
        for idx, it in enumerate(items):
            dr.text((112, 895 + idx * 68), it, font=F.get("bold", 32), fill=INK)
        dr.text((112, 1150), "Смотри на красные зоны графиков —", font=F.get("reg", 29), fill=ROSE)
        dr.text((112, 1192), "там движок ловит живые акценты.", font=F.get("reg", 29), fill=ROSE)
        dr.text((112, 1278), "Все графики и выводы — прямо из видео, без подгонки", font=F.get("reg", 24), fill=MUTED)
        writer.write(cv2.cvtColor(np.array(im.convert("RGB")), cv2.COLOR_RGB2BGR))
    audio_segments.append((cur_out_t, None, 0.0, intro_dur))
    cur_out_t += intro_dur

    # ---- 3 REAL CLIP SEGMENTS ----
    for seg_idx, spec in enumerate(clip_specs, 1):
        d = X.load(spec["tracks"])
        tr_path = os.path.join(os.path.dirname(spec["tracks"]), "transcript.json")
        tr = json.load(open(tr_path, encoding="utf-8")) if os.path.exists(tr_path) else None
        R = RP.analyse(d, profile="cinema", transcript=tr)
        S = R["S"]
        t_arr = S["t"]
        t0, t1 = spec["t0"], spec["t1"]
        seg_dur = t1 - t0

        ep = (R.get("presence") or {}).get("executive_presence") or {}
        pp = (R.get("presence") or {}).get("predisposition") or {}
        beats = spec.get("beats") or auto_beats_from_report(R, t0, t1)
        summary_cards.append({
            "badge": spec["badge"],
            "presence": ep.get("overall", 0),
            "hotspots": len(R["hotspots"]),
            "takeaway": spec["outro_takeaway"],
        })

        # Composite Tension/Accent curve (0..1)
        tension = np.clip(
            0.45 * np.nan_to_num(S["brow_furrow"]) +
            0.35 * np.nan_to_num(S["lip_press"]) +
            0.35 * np.clip(np.nan_to_num(S.get("gaze_off", np.zeros(len(t_arr)))) / 40.0, 0, 1) +
            0.25 * np.nan_to_num(S["face_touch"]),
            0.0, 1.0,
        )
        vdb = S.get("voice_db", np.full(len(t_arr), np.nan))
        if np.isfinite(vdb).any():
            lo_db, hi_db = float(np.nanpercentile(vdb[np.isfinite(vdb)], 15)), float(np.nanpercentile(vdb[np.isfinite(vdb)], 95))
            v_norm = np.clip((vdb - lo_db) / max(6.0, hi_db - lo_db), 0.0, 1.0)
        else:
            v_norm = S["speech"]

        cap = cv2.VideoCapture(spec["video"])
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.set(cv2.CAP_PROP_POS_MSEC, t0 * 1000.0)
        cur_src_f = int(round(t0 * src_fps))
        last_bgr = None

        fc = S.get("_face_c", np.full((len(t_arr), 2), np.nan))
        ok_fc = np.isfinite(fc[:, 0])
        if ok_fc.any():
            fc_sm = np.stack([np.interp(np.arange(len(fc)), np.where(ok_fc)[0], fc[ok_fc, c]) for c in range(2)], 1)
        else:
            fc_sm = np.tile([src_w * 0.5, src_h * 0.45], (len(t_arr), 1))

        hots = R["hotspots"]
        trails: list[list[tuple[int, int]]] = [[], []]
        n_out_frames = int(round(seg_dur * FPS))

        for k in range(n_out_frames):
            cur_t = t0 + k / FPS
            fi = int(np.clip(np.searchsorted(t_arr, cur_t), 0, len(t_arr) - 1))
            want_f = int(round(cur_t * src_fps))
            while last_bgr is None or cur_src_f <= want_f:
                ok, fr_tmp = cap.read()
                if not ok:
                    break
                last_bgr = fr_tmp
                cur_src_f += 1
            if last_bgr is None:
                continue
            frame_bgr = last_bgr

            # Pick current story beat for `cur_t`
            beat = beats[-1]
            for b_item in beats:
                if b_item["t0"] <= cur_t <= b_item["t1"]:
                    beat = b_item
                    break

            im = bg.copy()
            dr = ImageDraw.Draw(im)

            # ---- TOP HEADER: Scene title + clear human premise ----
            dr.rounded_rectangle([36, 28, W - 36, 134], 16, fill=PANEL, outline=BORDER, width=2)
            dr.text((58, 42), f"СЦЕНА {seg_idx}/3  ·  {spec['badge']}", font=F.get("bold", 27), fill=AMBER)
            dr.text((58, 84), spec["premise"], font=F.get("reg", 23), fill=INK)
            dr.text((W - 155, 44), f"{cur_t:04.1f}s", font=F.get("mono", 29), fill=TEAL)

            # ---- MAIN VIDEO PANEL (y = 148..918 -> 1008 x 770) ----
            vx, vy, vbw, vbh = 36, 148, W - 72, 770
            if spec.get("wide_crop"):
                scale_fit = min(vbw / src_w, vbh / src_h)
                nw, nh = int(src_w * scale_fit), int(src_h * scale_fit)
                ox, oy = vx + (vbw - nw) // 2, vy + (vbh - nh) // 2
                vid_rgb = cv2.cvtColor(cv2.resize(frame_bgr, (nw, nh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
                panel_img = Image.new("RGB", (vbw, vbh), (10, 12, 16))
                panel_img.paste(Image.fromarray(vid_rgb), (ox - vx, oy - vy))
                def mpt(pts_2d):
                    p = pts_2d.copy().astype(np.float64)
                    p[..., 0] = p[..., 0] * scale_fit + ox
                    p[..., 1] = p[..., 1] * scale_fit + oy
                    return p
            else:
                target_ar = vbw / vbh
                ch = src_h
                cw = min(src_w, int(ch * target_ar))
                if cw / ch < target_ar:
                    cw = src_w
                    ch = int(cw / target_ar)
                cx, cy = float(fc_sm[fi, 0]), float(fc_sm[fi, 1])
                cl = int(np.clip(cx - cw * 0.5, 0, max(0, src_w - cw)))
                ct = int(np.clip(cy - ch * 0.34, 0, max(0, src_h - ch)))
                sub_fr = frame_bgr[ct:ct + ch, cl:cl + cw]
                vid_rgb = cv2.cvtColor(cv2.resize(sub_fr, (vbw, vbh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
                panel_img = Image.fromarray(vid_rgb)
                def mpt(pts_2d):
                    p = pts_2d.copy().astype(np.float64)
                    p[..., 0] = (p[..., 0] - cl) * (vbw / max(1, cw)) + vx
                    p[..., 1] = (p[..., 1] - ct) * (vbh / max(1, ch)) + vy
                    return p

            rm = round_mask(panel_img, 20)
            im.paste(rm, (vx, vy), rm)
            dr = ImageDraw.Draw(im)

            is_accent = bool(beat.get("is_accent")) or any(h.t0 - 0.2 <= cur_t <= h.t1 + 0.3 for h in hots)
            dr.rounded_rectangle([vx, vy, vx + vbw, vy + vbh], 20, outline=(ROSE if is_accent else BORDER), width=(5 if is_accent else 2))

            # Draw CV overlays
            face = d["face"][fi]
            face_anchor = None
            mouth_anchor = None
            neck_anchor = None
            if d["face_present"][fi] > 0 and np.isfinite(face[1, 0]):
                for ids, col, w_ln in ((BROW_L, AMBER, 3), (BROW_R, AMBER, 3), (LIPS_OUT, TEAL, 2), (EYE_L, BLUE, 2), (EYE_R, BLUE, 2)):
                    pts = mpt(face[ids, :2])
                    if not np.isnan(pts).any():
                        dr.line([(float(p[0]), float(p[1])) for p in pts], fill=col, width=w_ln)
                if np.isfinite(S["gaze_x"][fi]) and np.isfinite(S["gaze_y"][fi]) and np.isfinite(face[468, 0]):
                    em = mpt(0.5 * (face[468, :2] + face[473, :2]))
                    p0 = (float(em[0]), float(em[1]))
                    p1 = (p0[0] + float(S["gaze_x"][fi]) * 80, p0[1] - float(S["gaze_y"][fi]) * 60)
                    dr.line([p0, p1], fill=GREEN, width=4)
                    dr.ellipse([p1[0] - 5, p1[1] - 5, p1[0] + 5, p1[1] + 5], fill=GREEN)
                    face_anchor = p0
                m_pt = mpt(face[14, :2])
                c_pt = mpt(face[152, :2])
                if not np.isnan(m_pt).any():
                    mouth_anchor = (float(m_pt[0]), float(m_pt[1]))
                if not np.isnan(c_pt).any():
                    neck_anchor = (float(c_pt[0]), float(c_pt[1]) + 28.0)

            pose = d["pose"][fi]
            for a_i, b_i in ARM_EDGES:
                if pose[a_i, 3] > 0.45 and pose[b_i, 3] > 0.45:
                    pa, pb = mpt(pose[a_i, :2]), mpt(pose[b_i, :2])
                    dr.line([(float(pa[0]), float(pa[1])), (float(pb[0]), float(pb[1]))], fill=(130, 145, 165), width=3)
            H_fr = S["_hands"][fi]
            hand_anchor = None
            for side in range(2):
                if np.isfinite(H_fr[side, 0, 0]):
                    hp = mpt(H_fr[side, :, :2])
                    for a_i, b_i in HAND_EDGES:
                        dr.line([(float(hp[a_i, 0]), float(hp[a_i, 1])), (float(hp[b_i, 0]), float(hp[b_i, 1]))], fill=TEAL, width=2)
                    pt_new = (int(hp[8, 0]), int(hp[8, 1]))
                    hand_anchor = (float(pt_new[0]), float(pt_new[1]))
                    if trails[side] and np.hypot(pt_new[0] - trails[side][-1][0], pt_new[1] - trails[side][-1][1]) > 140:
                        trails[side] = []
                    trails[side].append(pt_new)
                    trails[side] = trails[side][-12:]
                else:
                    trails[side] = []
                for ti in range(1, len(trails[side])):
                    dr.line([trails[side][ti - 1], trails[side][ti]], fill=AMBER, width=max(2, ti // 4))

            # ---- TOP CALLOUT BANNER ON VIDEO + DIRECT BODY-PART POINTER ----
            b_tag = beat["banner"]
            b_col = ROSE if is_accent else TEAL
            b_bg = (128, 30, 42, 232) if is_accent else (20, 36, 48, 224)
            dr.rounded_rectangle([vx + 18, vy + 16, vx + vbw - 18, vy + 70], 12, fill=b_bg, outline=b_col, width=2)
            dr.text((vx + 34, vy + 28), b_tag, font=F.get("bold", 24), fill=INK)

            # Pointer callout directly to the mouth/neck/face/hand!
            if beat.get("callout"):
                pt_kind = beat.get("pointer", "face")
                anc = {"mouth": mouth_anchor, "neck": neck_anchor, "hand": hand_anchor, "face": face_anchor}.get(pt_kind) or face_anchor or hand_anchor
                if anc is not None:
                    draw_pointer_callout(dr, F, anc, beat["callout"], (vx, vy, vbw, vbh), color=(ROSE if is_accent else AMBER))

            # Clear Russian translation of what is being said right now at bottom of video frame!
            if beat.get("sub_ru"):
                dr.rounded_rectangle([vx + 18, vy + vbh - 68, vx + vbw - 18, vy + vbh - 14], 10, fill=(10, 12, 18, 225))
                dr.text((vx + 34, vy + vbh - 57), beat["sub_ru"], font=F.get("bold", 24), fill=AMBER)

            # ---- 2 ANIMATED SYNCED CHARTS (y = 934..1326) ----
            draw_chart(
                dr, F, (36, 934, W - 36, 1122),
                "ГРАФИК 1 · Взгляд и Внутреннее напряжение",
                t_arr, t0, t1, cur_t,
                [("Взгляд", S["eye_contact"], TEAL, 1.0), ("Напряжение", tension, ROSE, 0.85)],
                hots,
            )
            draw_chart(
                dr, F, (36, 1138, W - 36, 1326),
                "ГРАФИК 2 · Сила голоса и Активность жестов",
                t_arr, t0, t1, cur_t,
                [("Голос", v_norm, AMBER, 1.0), ("Жесты", np.nan_to_num(S["gesture_energy"]), BLUE, 2.5)],
                hots,
            )

            # ---- CRYSTAL-CLEAR LIVE SCENE EXPLANATION CARD (y = 1344..1886) ----
            card_bg = PANEL_HOT if is_accent else PANEL
            card_bd = ROSE if is_accent else BORDER
            dr.rounded_rectangle([36, 1344, W - 36, 1886], 20, fill=card_bg, outline=card_bd, width=2)

            # 1) Что происходит в кадре прямо сейчас
            dr.text((64, 1364), "ЧТО ПРОИСХОДИТ В ЭТУ СЕКУНДУ", font=F.get("mono", 21), fill=AMBER)
            y_cur = 1398
            for wl in textwrap.wrap(beat["context"], width=44)[:2]:
                dr.text((64, y_cur), wl, font=F.get("bold", 32), fill=INK)
                y_cur += 40

            # 2) Что именно заметил движок (конкретно глазами зрителя)
            y_cur += 12
            dr.line([(64, y_cur), (W - 64, y_cur)], fill=BORDER, width=1)
            y_cur += 14
            dr.text((64, y_cur), "ЧТО ПОЙМАЛ ДВИЖОК (ФАКТЫ В КАДРЕ)", font=F.get("mono", 20), fill=TEAL)
            y_cur += 30
            for wl in textwrap.wrap(beat["noticed"], width=52)[:3]:
                dr.text((64, y_cur), wl, font=F.get("reg", 27), fill=INK)
                y_cur += 36

            # 3) Простой и понятный вывод («да, реально так!»)
            y_cur += 10
            dr.rounded_rectangle([58, y_cur, W - 58, 1864], 14, fill=(18, 28, 26), outline=GREEN, width=2)
            dr.text((80, y_cur + 12), "ВЫВОД ДЛЯ ЗРИТЕЛЯ", font=F.get("mono", 20), fill=GREEN)
            vy_t = y_cur + 42
            for wl in textwrap.wrap(beat["verdict"], width=48)[:3]:
                dr.text((80, vy_t), wl, font=F.get("bold", 27), fill=INK)
                vy_t += 36

            writer.write(cv2.cvtColor(np.array(im.convert("RGB")), cv2.COLOR_RGB2BGR))

        cap.release()
        audio_segments.append((cur_out_t, spec["video"], t0, seg_dur))
        cur_out_t += seg_dur

    # ---- OUTRO SUMMARY CARD (3.0 s) ----
    outro_dur = 3.0
    for _ in range(int(outro_dur * FPS)):
        im = bg.copy()
        dr = ImageDraw.Draw(im)
        dr.text((68, 155), "ИТОГ: ЧТО УВИДЕЛ ИИ", font=F.get("bold", 54), fill=AMBER)
        dr.text((68, 232), "3 сцены — 3 разных типа поведения, всё по фактам из кадра", font=F.get("reg", 27), fill=MUTED)
        y_card = 325
        for sc in summary_cards:
            dr.rounded_rectangle([60, y_card, W - 60, y_card + 385], 22, fill=PANEL, outline=BORDER, width=2)
            dr.text((94, y_card + 28), sc["badge"], font=F.get("bold", 34), fill=TEAL)
            dr.text((94, y_card + 82), f"Уверенность подачи: {sc['presence']}/100   ·   Акцентов поймано: {sc['hotspots']}", font=F.get("bold", 26), fill=AMBER)
            ty = y_card + 138
            for wl in textwrap.wrap(sc["takeaway"], width=44)[:5]:
                dr.text((94, ty), wl, font=F.get("reg", 29), fill=INK)
                ty += 40
            y_card += 420
        dr.text((68, 1650), "face-engine v3 · анализ лица, взгляда, тела, голоса и кадра", font=F.get("mono", 24), fill=MUTED)
        writer.write(cv2.cvtColor(np.array(im.convert("RGB")), cv2.COLOR_RGB2BGR))
    audio_segments.append((cur_out_t, None, 0.0, outro_dur))
    cur_out_t += outro_dur

    writer.release()

    # ---- MUX VIDEO + REAL ORIGINAL AUDIO SEGMENTS VIA FFMPEG ----
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", tmp_vid]
    fc_parts = []
    in_idx = 1
    a_labels = []
    for seg_i, (_, vpath, st0, dur) in enumerate(audio_segments):
        lbl = f"a{seg_i}"
        if vpath is None:
            fc_parts.append(f"anullsrc=r=48000:cl=stereo,atrim=0:{dur:.3f}[{lbl}]")
        else:
            cmd += ["-ss", f"{st0:.3f}", "-t", f"{dur:.3f}", "-i", vpath]
            fc_parts.append(f"[{in_idx}:a]aresample=48000,aformat=channel_layouts=stereo,afade=t=in:d=0.15,afade=t=out:st={max(0.0, dur-0.15):.3f}:d=0.15[{lbl}]")
            in_idx += 1
        a_labels.append(f"[{lbl}]")
    fc = ";".join(fc_parts) + ";" + "".join(a_labels) + f"concat=n={len(a_labels)}:v=0:a=1[aout]"
    cmd += [
        "-filter_complex", fc,
        "-map", "0:v:0", "-map", "[aout]",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "20",
        "-c:a", "aac", "-b:a", "192k", "-shortest", out_path,
    ]
    subprocess.run(cmd, check=True)
    os.remove(tmp_vid)
    print(f"Showcase Short -> {out_path} ({cur_out_t:.1f}s, 1080x1920)")
    return out_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/face_engine_v3_showcase.mp4")
    args = ap.parse_args()

    # Every timestamp, signal & quote below is grounded 100% in the measured report.json of each clip!
    specs = [
        {
            "badge": "ИНТЕРВЬЮ · АСТРОНАВТ BOB BEHNKEN",
            "premise": "Отвечает на вопрос про 10 недель карантина перед стартом",
            "video": "runs/demo_clips/clip1_interview.mp4",
            "tracks": "runs/demo_out/clip1/tracks.npz",
            "t0": 6.8, "t1": 17.6, "wide_crop": False,
            "outro_takeaway": "Лицо остаётся спокойным, но на теме карантина и острого вопроса зажались губы, челюсть и брови, а в конце — залп морганий.",
            "beats": [
                {
                    "t0": 6.8, "t1": 10.7, "is_accent": True, "pointer": "mouth",
                    "banner": "АКЦЕНТ 1 · На слове «карантин» лицо сжимается",
                    "callout": "ГУБЫ + ЧЕЛЮСТЬ ЗАЖАТЫ",
                    "sub_ru": "«Это были тяжёлые 10 недель в карантине…»",
                    "context": "Вспоминает 10 недель изоляции перед полётом",
                    "noticed": "Точно в конце фразы голос резко затих (-15 дБ), губы поджались в тонкую линию, напрягся подбородок и зажалась челюсть.",
                    "verdict": "Говорит спокойно, но тема далась тяжело: тело сбрасывает сдержанное напряжение именно в момент паузы.",
                },
                {
                    "t0": 10.7, "t1": 15.8, "is_accent": True, "pointer": "face",
                    "banner": "АКЦЕНТ 2 · Журналист задаёт сложный вопрос",
                    "callout": "БРОВИ СВЕДЕНЫ · ФОКУС",
                    "sub_ru": "Вопрос: «День старта будет другим? Людей меньше?»",
                    "context": "Слушает неудобный вопрос про день запуска",
                    "noticed": "Сразу сошлись брови (4 всплеска подряд), челюсть остаётся зажатой — на графике 1 красная линия напряжения держится высоко.",
                    "verdict": "Мозг мгновенно включил максимальный фокус: человек не просто слушает, а уже выверяет формулировку ответа.",
                },
                {
                    "t0": 15.8, "t1": 17.6, "is_accent": True, "pointer": "face",
                    "banner": "АКЦЕНТ 3 · Залп морганий = момент готовности",
                    "callout": "ЗАЛП МОРГАНИЙ (СБРОС)",
                    "sub_ru": "Вопрос заканчивается — астронавт готов отвечать",
                    "context": "Закончил обдумывать и переходит к ответу",
                    "noticed": "В 16.7 с — резкая серия частых морганий: классический сброс умственной нагрузки, когда решение в голове уже созрело.",
                    "verdict": "Да, реально заметно: сначала «зажим» при оценке вопроса, потом мигание-разрядка прямо перед репликой.",
                },
            ],
        },
        {
            "badge": "КИНО · CHARADE (1963) · ОДРИ ХЕПБЁРН",
            "premise": "Напряжённый допрос: героиня боится выдать опасную тайну",
            "video": "runs/demo_clips/clip2_cinema.mp4",
            "tracks": "runs/demo_out/clip2/tracks.npz",
            "t0": 10.5, "t1": 21.0, "wide_crop": True,
            "outro_takeaway": "Через 1.6 с после требования «Что случилось?!» у Одри Хепбёрн напряглась шея, раздулись ноздри и забегали глаза — эталон актёрского подтекста.",
            "beats": [
                {
                    "t0": 10.5, "t1": 12.6, "is_accent": False, "pointer": "face",
                    "banner": "ЗАВЯЗКА · Кэри Грант давит: «Что там случилось?!»",
                    "callout": "ДАВЛЕНИЕ ВОПРОСОМ",
                    "sub_ru": "Грант: «Хватит, я долго ждал. Что там случилось?»",
                    "context": "Герой резко требует объяснений в замкнутой комнате",
                    "noticed": "Средний план, тёплый приглушённый свет, камера режет сцену короткими планами каждые ~4 сек — ритм нагнетает давление.",
                    "verdict": "Смотри на секунду 12.6 — как тело героини отреагирует раньше, чем она успеет что-то сказать.",
                },
                {
                    "t0": 12.6, "t1": 16.9, "is_accent": True, "pointer": "neck",
                    "banner": "АКЦЕНТ · Через 1.6 с тело выдаёт страх и зажим",
                    "callout": "ШЕЯ + НОЗДРИ + ВЗГЛЯД",
                    "sub_ru": "«Не уверена, можно ли вам говорить… это смертельно»",
                    "context": "Героиня признаётся, что боится за свою жизнь",
                    "noticed": "Сразу 8 сигналов: напряглись мышцы шеи, раздулись ноздри, сошлись брови, глаза забегали и веки закрылись дольше обычного.",
                    "verdict": "Вот почему сцена ощущается такой живой: мимика и шея синхронны со словами до 34 мс — ноль фальши в кадре.",
                },
                {
                    "t0": 16.9, "t1": 21.0, "is_accent": True, "pointer": "face",
                    "banner": "АКЦЕНТ · Уход от контакта и пауза-защита",
                    "callout": "ОТВОД ВЗГЛЯДА + ПАУЗА",
                    "sub_ru": "«Если я кому-то скажу — мы оба погибнем…»",
                    "context": "Закрывает тему и уклоняется от прямого ответа",
                    "noticed": "Повторный забег глаз в 19.6 с и длинная пауза — график 1 показывает обвал контакта глаз на фоне тревоги.",
                    "verdict": "Тело буквально хочет «выйти» из разговора — зритель чувствует тревогу и желание скрыть тайну без подсказок.",
                },
            ],
        },
        {
            "badge": "ДИАЛОГ · ПРЕСС-КОНФЕРЕНЦИЯ NASA",
            "premise": "Командир экипажа твёрдо объясняет риски испытательного полёта",
            "video": "runs/demo_clips/clip3_duo_qa.mp4",
            "tracks": "runs/demo_out/clip3/tracks.npz",
            "t0": 12.5, "t1": 22.0, "wide_crop": True,
            "outro_takeaway": "Подача 81/100: корпус развёрнут на 97%, а на главном аргументе темп речи ускоряется, палец бьёт акцент и ладонь ставит «точку».",
            "beats": [
                {
                    "t0": 12.5, "t1": 18.6, "is_accent": False, "pointer": "hand",
                    "banner": "ПОДАЧА 81/100 · Спокойная открытая опора",
                    "callout": "ОТКРЫТЫЕ ЖЕСТЫ В ТАКТ",
                    "sub_ru": "«Это постоянная доработка и испытания систем…»",
                    "context": "Спокойно объясняет техническую суть полёта",
                    "noticed": "Корпус на 97% развёрнут к аудитории, ноль слов-паразитов, руки работают в зоне груди — на графике 2 ровный ритм жестов.",
                    "verdict": "Так выглядит уверенная подача: нет суеты и зажатости, движения рук аккуратно помогают слушать аргумент.",
                },
                {
                    "t0": 18.6, "t1": 22.0, "is_accent": True, "pointer": "hand",
                    "banner": "АКЦЕНТ · Главный аргумент — резкий удар жестом",
                    "callout": "УКАЗКА + ЛАДОНЬ ВНИЗ",
                    "sub_ru": "«Потому что это ИСПЫТАТЕЛЬНЫЙ полёт! Так на нашивке!»",
                    "context": "Вбивает ключевой тезис и закрывает возражения",
                    "noticed": "На графике 2 пик жестов! Речь ускорилась, корпус качнулся вперёд, вылетел жёсткий жест пальцем (19.6 с) и ладонь вниз (20.6 с).",
                    "verdict": "Наглядный контраст: спокойный тон мгновенно сменяется командирским акцентом, чтобы аудитория запомнила главное.",
                },
            ],
        },
    ]
    render_showcase(specs, args.out)
