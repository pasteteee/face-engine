"""Universal parameterized HUD video renderer (`fengine render`).

Works on ANY video + `tracks.npz` (no hardcoded clips or font paths):
  --layout 16:9 | 9:16
  --style  hud | coaching | short

Draws live facial contours, iris gaze vector, hand/arm skeleton with fingertip trails,
real-time presence/signal meters, hotspot callouts, and self-checked prediction badges,
muxed with the original clip's audio via ffmpeg.
"""
from __future__ import annotations

import os
import subprocess
import tempfile

import cv2
import numpy as np

from . import extract as X
from . import report as RP

BROW_L = [336, 296, 334, 293, 300]
BROW_R = [70, 63, 105, 66, 107]
LIPS_OUT = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146, 61]
EYE_L = [362, 385, 387, 263, 373, 380, 362]
EYE_R = [33, 160, 158, 133, 153, 144, 33]
HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
              (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]
ARM_EDGES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]

# BGR palette
C_BG = (22, 18, 16)
C_PANEL = (34, 28, 24)
C_INK = (220, 232, 238)
C_MUTED = (138, 146, 150)
C_TEAL = (182, 196, 88)
C_AMBER = (76, 170, 242)
C_ROSE = (112, 112, 232)
C_GREEN = (140, 210, 120)
C_BLUE = (245, 160, 120)


def _draw_poly(img, pts, color, thickness=1, closed=False):
    if np.isnan(pts).any():
        return
    arr = np.round(pts).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(img, [arr], closed, color, thickness, cv2.LINE_AA)


def _draw_meter(img, x, y, w, h, label, val, color):
    cv2.putText(img, label, (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.44, C_INK, 1, cv2.LINE_AA)
    cv2.rectangle(img, (x, y), (x + w, y + h), (52, 47, 44), -1)
    v = 0.0 if (val is None or np.isnan(val)) else float(np.clip(val, 0.0, 1.0))
    fw = int(round(w * v))
    if fw > 0:
        cv2.rectangle(img, (x, y), (x + fw, y + h), color, -1)
    cv2.putText(img, f"{int(round(v * 100)):3d}%", (x + w + 8, y + h), cv2.FONT_HERSHEY_SIMPLEX, 0.42, C_MUTED, 1, cv2.LINE_AA)


def render_video(
    tracks_path: str,
    out_path: str,
    video_path: str | None = None,
    layout: str = "16:9",
    style: str = "hud",
    start: float | None = None,
    end: float | None = None,
    profile: str = "coaching",
    log=print,
) -> str:
    d = X.load(tracks_path)
    video = video_path or d["video"]
    if not os.path.exists(video):
        raise FileNotFoundError(f"Source video not found: {video}")
    asr_cache = os.path.join(os.path.dirname(os.path.abspath(tracks_path)), "transcript.json")
    R = RP.analyse(d, profile=profile, asr_cache=asr_cache)
    S = R["S"]
    t_arr = S["t"]
    fps = float(d["fps"])
    t0 = float(t_arr[0]) if start is None else max(float(t_arr[0]), start)
    t1 = float(t_arr[-1]) if end is None else min(float(t_arr[-1]), end)

    W_out, H_out = (1080, 1920) if layout == "9:16" else (1280, 720)
    cap = cv2.VideoCapture(video)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or fps
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Pre-index events & predictions
    evs = [e for e in R["events"] if e.kind != "blink"]
    hots = R["hotspots"]
    preds = (R.get("predictions") or {}).get("events", [])
    pres = (R.get("presence") or {}).get("executive_presence") or {}
    pred_prof = (R.get("presence") or {}).get("predisposition") or {}

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tmp_vid = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False).name
    writer = cv2.VideoWriter(tmp_vid, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W_out, H_out))

    # Smoothed face center for stable 9:16 tracking crop
    fc = S.get("_face_c", np.full((len(t_arr), 2), np.nan))
    ok_fc = np.isfinite(fc[:, 0])
    if ok_fc.any():
        fc_sm = np.stack([np.interp(np.arange(len(fc)), np.where(ok_fc)[0], fc[ok_fc, c]) for c in range(2)], 1)
    else:
        fc_sm = np.tile([src_w / 2.0, src_h / 2.0], (len(t_arr), 1))

    idxs = np.where((t_arr >= t0) & (t_arr <= t1))[0]
    trail: list[tuple[int, int]] = []

    for fi in idxs:
        ts = float(t_arr[fi])
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(ts * src_fps)))
        ok, frame = cap.read()
        if not ok:
            break
        canvas = np.full((H_out, W_out, 3), C_BG, np.uint8)

        # Compute crop & map source coordinates -> canvas coordinates
        if layout == "9:16":
            vid_box = (40, 140, W_out - 80, 1080)  # x, y, bw, bh
            crop_h = min(src_h, max(int(src_h * 0.85), 480))
            crop_w = int(crop_h * (vid_box[2] / vid_box[3]))
            if crop_w > src_w:
                crop_w = src_w
                crop_h = int(crop_w * (vid_box[3] / vid_box[2]))
            cx, cy = float(fc_sm[fi, 0]), float(fc_sm[fi, 1])
            cl = int(np.clip(cx - crop_w / 2, 0, max(0, src_w - crop_w)))
            ct = int(np.clip(cy - crop_h * 0.42, 0, max(0, src_h - crop_h)))
        else:
            vid_box = (24, 56, 860, 560)
            cl, ct, crop_w, crop_h = 0, 0, src_w, src_h

        vx, vy, vbw, vbh = vid_box
        sub = frame[ct:ct + crop_h, cl:cl + crop_w]
        if sub.size == 0:
            sub = frame
            cl, ct, crop_w, crop_h = 0, 0, src_w, src_h
        resized = cv2.resize(sub, (vbw, vbh), interpolation=cv2.INTER_AREA)
        canvas[vy:vy + vbh, vx:vx + vbw] = resized

        def mpt(pts_2d):
            p = pts_2d.copy().astype(np.float64)
            p[..., 0] = (p[..., 0] - cl) * (vbw / max(1, crop_w)) + vx
            p[..., 1] = (p[..., 1] - ct) * (vbh / max(1, crop_h)) + vy
            return p

        # Overlay facial contours & iris gaze vector
        face = d["face"][fi]
        if d["face_present"][fi] > 0 and np.isfinite(face[1, 0]):
            _draw_poly(canvas, mpt(face[BROW_L, :2]), C_AMBER, 2)
            _draw_poly(canvas, mpt(face[BROW_R, :2]), C_AMBER, 2)
            _draw_poly(canvas, mpt(face[LIPS_OUT, :2]), C_TEAL, 1)
            _draw_poly(canvas, mpt(face[EYE_L, :2]), C_BLUE, 1)
            _draw_poly(canvas, mpt(face[EYE_R, :2]), C_BLUE, 1)
            # Iris gaze ray from nose bridge/eyes
            if np.isfinite(S["gaze_x"][fi]) and np.isfinite(S["gaze_y"][fi]):
                e_mid = mpt(0.5 * (face[468, :2] + face[473, :2]))
                gx, gy = float(S["gaze_x"][fi]), float(S["gaze_y"][fi])
                p0 = (int(e_mid[0]), int(e_mid[1]))
                p1 = (int(e_mid[0] + gx * 55), int(e_mid[1] - gy * 45))
                cv2.arrowedLine(canvas, p0, p1, C_GREEN, 2, cv2.LINE_AA, tipLength=0.25)

        # Overlay arms & hands + fingertip trail
        pose = d["pose"][fi]
        for a, b in ARM_EDGES:
            if pose[a, 3] > 0.4 and pose[b, 3] > 0.4:
                pa, pb = mpt(pose[a, :2]), mpt(pose[b, :2])
                cv2.line(canvas, (int(pa[0]), int(pa[1])), (int(pb[0]), int(pb[1])), (120, 130, 140), 2, cv2.LINE_AA)
        H_fr = S["_hands"][fi]
        for side in range(2):
            if np.isfinite(H_fr[side, 0, 0]):
                hp = mpt(H_fr[side, :, :2])
                for a, b in HAND_EDGES:
                    cv2.line(canvas, (int(hp[a, 0]), int(hp[a, 1])), (int(hp[b, 0]), int(hp[b, 1])), C_TEAL, 1, cv2.LINE_AA)
                tip = (int(hp[8, 0]), int(hp[8, 1]))
                trail.append(tip)
        trail = trail[-18:]
        for ti in range(1, len(trail)):
            cv2.line(canvas, trail[ti - 1], trail[ti], C_AMBER, max(1, ti // 6), cv2.LINE_AA)

        # Header & live HUD panel
        cv2.putText(canvas, f"FACE-ENGINE v2  |  {style.upper()}  |  {ts:05.1f}s", (24, 34),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.62, C_INK, 2, cv2.LINE_AA)
        if pres:
            cv2.putText(canvas, f"PRESENCE {pres.get('overall', '-')}/100  |  OPENNESS {pred_prof.get('openness_receptivity', '-')}/100",
                        (W_out - 460, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.56, C_TEAL, 1, cv2.LINE_AA)

        # Meters box
        if layout == "9:16":
            mx, my, mw = 56, 1265, W_out - 180
        else:
            mx, my, mw = 908, 76, 280
        cv2.rectangle(canvas, (mx - 14, my - 24), (mx + mw + 62, my + 275), C_PANEL, -1)
        _draw_meter(canvas, mx, my + 12, mw, 12, "Eye Contact", S["eye_contact"][fi], C_TEAL)
        _draw_meter(canvas, mx, my + 56, mw, 12, "Smile (AU12)", S["smile"][fi], C_AMBER)
        _draw_meter(canvas, mx, my + 100, mw, 12, "Brow Tension (AU4)", S["brow_furrow"][fi], C_ROSE)
        _draw_meter(canvas, mx, my + 144, mw, 12, "Ventral Fronting", S["ventral_fronting"][fi] if "ventral_fronting" in S else np.nan, C_GREEN)
        _draw_meter(canvas, mx, my + 188, mw, 12, "Lip Speech Activity", S["speech"][fi], C_BLUE)
        ge_n = (S["gesture_energy"][fi] / 2.5) if np.isfinite(S["gesture_energy"][fi]) else 0.0
        _draw_meter(canvas, mx, my + 232, mw, 12, "Gesture Energy", ge_n, C_AMBER)

        # Active events & hotspot banner
        active_hot = [h for h in hots if h.t0 - 0.3 <= ts <= h.t1 + 0.5]
        if active_hot:
            cv2.rectangle(canvas, (vx, vy), (vx + vbw, vy + 36), (40, 35, 130), -1)
            sigs = ", ".join(active_hot[0].detail["signals"][:4])
            cv2.putText(canvas, f"HOTSPOT: {sigs}", (vx + 12, vy + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.54, C_INK, 1, cv2.LINE_AA)

        active_preds = [p for p in preds if p.t0 <= ts <= p.t1]
        if active_preds:
            p = active_preds[0]
            tag = f"{p.kind.upper()} -> {'HIT ' + str(p.detail['lead_s']) + 's' if p.detail.get('hit') else 'CHECK'}"
            cv2.rectangle(canvas, (vx, vy + vbh - 36), (vx + vbw, vy + vbh), (35, 85, 65), -1)
            cv2.putText(canvas, tag, (vx + 12, vy + vbh - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.54, C_GREEN, 1, cv2.LINE_AA)

        # Recent events feed below meters
        recent = [e for e in evs if ts - 2.2 <= e.t0 <= ts][-6:]
        ey = my + 305
        cv2.putText(canvas, "LIVE CUES", (mx, ey), cv2.FONT_HERSHEY_SIMPLEX, 0.48, C_MUTED, 1, cv2.LINE_AA)
        for idx_e, e in enumerate(recent):
            cv2.putText(canvas, f"{e.t0:5.1f}s  {RP.EVENT_TEXT.get(e.kind, e.kind)}",
                        (mx, ey + 24 + idx_e * 22), cv2.FONT_HERSHEY_SIMPLEX, 0.46, C_INK, 1, cv2.LINE_AA)

        writer.write(canvas)

    cap.release()
    writer.release()

    # Mux with original clip audio segment via ffmpeg (falls back to video-only if ffmpeg fails)
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-i", tmp_vid,
        "-ss", f"{t0:.3f}", "-t", f"{max(0.1, t1 - t0):.3f}", "-i", video,
        "-map", "0:v:0", "-map", "1:a:0?",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "22",
        "-c:a", "aac", "-shortest", out_path,
    ]
    try:
        subprocess.run(cmd, check=True)
        os.remove(tmp_vid)
    except Exception:
        os.replace(tmp_vid, out_path)
    log(f"rendered -> {out_path} ({len(idxs)} frames, {layout}, {style})")
    return out_path
