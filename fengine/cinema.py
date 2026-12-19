"""Domains 10, 11 & 12: Cinematography & Directorial Psychology (Camera Angle, Dutch Tilt, Shot Scale,
Dolly Push-In, Short-Siding, Chiaroscuro/Split Lighting, Editing Rhythm, Audio Vacuum), Sub-Visual
Swallow/Carotid/Sheen/Pallor/HRV, Appearance Concealment, and Real Eulerian Video Magnification (EVM).
"""
from __future__ import annotations

import os
import warnings

import cv2
import numpy as np
from scipy.signal import butter, filtfilt, find_peaks

from .events import Event, runs, smooth
from .physiology import pos_rppg


def analyse_cinematography_and_subvisuals(d: dict, S: dict, base=None) -> tuple[list[Event], dict]:
    """Compute film/director metrics + sub-visual neck swallow, carotid pulse, pallor, sheen, and HRV."""
    t = S["t"]
    N = len(t)
    ev: list[Event] = []
    if N < 10:
        return ev, {}
    fps = 1.0 / max(1e-6, float(np.median(np.diff(t))))
    W = int(d.get("W", 1280))
    H = int(d.get("H", 720))
    cut = S.get("_cut", np.zeros(N, bool))

    # ==================== 1. CINEMATOGRAPHY & FRAMING ====================
    fpx = S.get("face_px", np.full(N, np.nan))
    fc = S.get("_face_c", np.full((N, 2), np.nan))
    ok_f = np.isfinite(fpx) & (fpx > 10)
    shot_scale = "unknown"
    screen_share = None
    short_siding_share = None
    if ok_f.any():
        ratio = float(np.nanmedian(fpx[ok_f])) / max(1, H)
        screen_share = round(min(1.0, (ratio ** 2) * 0.8), 3)
        if ratio >= 0.55:
            shot_scale = "ECU (Extreme Close-Up)"
        elif ratio >= 0.32:
            shot_scale = "CU (Close-Up)"
        elif ratio >= 0.17:
            shot_scale = "MS (Medium Shot)"
        elif ratio >= 0.09:
            shot_scale = "FS (Full Shot)"
        else:
            shot_scale = "WS (Wide Shot)"

        # Short-siding: face positioned on left half looking left (toward nearer frame edge), or right half looking right
        hy = S.get("head_yaw", np.zeros(N))
        rel_x = fc[:, 0] / max(1, W)  # 0=left edge, 1=right edge
        # yaw > 0 = looking image-right; yaw < 0 = looking image-left
        trapped = ok_f & (
            ((rel_x < 0.42) & (hy < -12.0)) |
            ((rel_x > 0.58) & (hy > 12.0))
        )
        short_siding_share = round(float(trapped[ok_f].mean()), 2)
        for a, b in runs(trapped & ~cut):
            if t[b - 1] - t[a] >= 2.0:
                ev.append(Event("short_siding_framing", float(t[a]), float(t[b - 1]), 1.0,
                                {"note": "character looking into nearer frame edge (trapped/isolated framing)"}))

    # Camera elevation proxy from face vertical placement + pitch
    cam_elev = "eye-level"
    if ok_f.any() and np.isfinite(S.get("head_pitch", np.nan)).any():
        mp = float(np.nanmedian(S["head_pitch"][ok_f]))
        if mp > 10.0:
            cam_elev = "high-angle (looking down at subject -> vulnerability)"
        elif mp < -10.0:
            cam_elev = "low-angle (looking up at subject -> power/authority)"

    # Scene metrics: [luma, contrast_std, warmth_rb, dutch_tilt_deg, cam_flow, cam_zoom_div]
    sm = d.get("scene_metrics")
    lighting: dict = {}
    cam_info: dict = {"shot_scale": shot_scale, "camera_elevation": cam_elev,
                      "screen_occupancy_share": screen_share, "short_siding_share": short_siding_share}
    if sm is not None and sm.ndim == 2 and sm.shape[1] >= 6 and np.isfinite(sm[:, 0]).any():
        luma, contr, warm, tilt, cflow, czoom = [sm[:, k].astype(float) for k in range(6)]
        med_c = float(np.nanmedian(contr))
        med_w = float(np.nanmedian(warm))
        med_t = float(np.nanmedian(tilt))
        med_fl = float(np.nanmedian(cflow))
        lighting["frame_luma"] = round(float(np.nanmedian(luma)), 1)
        lighting["contrast_std"] = round(med_c, 1)
        lighting["lighting_style"] = "high-contrast / chiaroscuro" if med_c > 62 else ("low-contrast / flat" if med_c < 32 else "balanced")
        lighting["color_temp"] = "warm" if med_w > 12 else ("cool" if med_w < -12 else "neutral")
        lighting["warmth_rb"] = round(med_w, 1)

        cam_info["dutch_tilt_median_deg"] = round(med_t, 1)
        cam_info["camera_stability"] = "handheld / dynamic" if med_fl > 1.2 else "locked / steady"
        if abs(med_t) >= 5.0:
            ev.append(Event("dutch_tilt", float(t[0]), float(t[-1]), round(abs(med_t), 1),
                            {"deg": round(med_t, 1), "note": "tilted horizon (psychological unease/instability)"}))

        # Dolly push-in / pull-out
        zs = smooth(czoom, max(3, int(fps * 0.6)))
        zs[cut] = np.nan
        for kind, mask in (("dolly_push_in", np.nan_to_num(zs) > 0.35), ("dolly_pull_out", np.nan_to_num(zs) < -0.35)):
            for a, b in runs(mask):
                if t[b - 1] - t[a] >= 1.2:
                    ev.append(Event(kind, float(t[a]), float(t[b - 1]), round(float(np.nanmax(np.abs(zs[a:b]))), 2)))

    # Split-lighting chiaroscuro on the face (left vs right cheek luma from skin_extra)
    sex = d.get("skin_extra")
    if sex is not None and sex.ndim == 2 and sex.shape[1] >= 4:
        sheen, cl, cr, nose_a = [sex[:, k].astype(float) for k in range(4)]
        ok_lr = np.isfinite(cl) & np.isfinite(cr)
        if ok_lr.sum() >= 10:
            split_ratio = float(np.nanmedian(np.abs(cl[ok_lr] - cr[ok_lr]) / (0.5 * (cl[ok_lr] + cr[ok_lr]) + 1e-6)))
            lighting["split_face_lighting_ratio"] = round(split_ratio, 2)
            if split_ratio >= 0.28:
                lighting["split_lighting_detected"] = True

        # Perspiration / specular forehead sheen rise under steady lighting
        ok_sh = np.isfinite(sheen) & ~cut
        if ok_sh.sum() >= 30:
            sh_m = float(np.nanmedian(sheen[ok_sh]))
            sh_s = max(0.025, float(np.nanmedian(np.abs(sheen[ok_sh] - sh_m)) * 1.4826))
            z_sh = smooth((sheen - sh_m) / sh_s, max(3, int(fps * 1.5)))
            for a, b in runs((np.nan_to_num(z_sh) > 3.2) & (np.nan_to_num(sheen) > 0.10)):
                if t[b - 1] - t[a] >= 4.0:
                    ev.append(Event("perspiration_sheen", float(t[a]), float(t[b - 1]),
                                    round(float(np.nanmax(z_sh[a:b])), 2)))

        # Nose-tip vs cheek perfusion shift
        if "face_redness" in S:
            diff_nc = nose_a - S["face_redness"]
            if np.isfinite(diff_nc).sum() >= 20:
                S["nose_perfusion_diff"] = diff_nc

    # Editing rhythm: shot-cut count, average shot length (ASL), cut acceleration
    cut_idx = np.where(cut)[0]
    # Cluster adjacent cut flags within 0.35 s
    cut_times = []
    for ci in cut_idx:
        if not cut_times or t[ci] - cut_times[-1] > 0.35:
            cut_times.append(float(t[ci]))
    dur = float(t[-1] - t[0])
    asl = round(dur / max(1, len(cut_times) + 1), 2)
    half_t = float(t[0] + dur * 0.5)
    c_first = sum(1 for x in cut_times if x < half_t)
    c_second = sum(1 for x in cut_times if x >= half_t)
    editing = {
        "cut_count": len(cut_times),
        "average_shot_length_s": asl,
        "cut_acceleration": bool(c_second >= max(2, c_first * 1.6)),
    }

    # Soundscape drop (ambient audio vacuum right before dramatic impact)
    if S.get("_has_audio") and "voice_db" in S and "sound" in S:
        db = S.get("voice_db")
        ok_d = np.isfinite(db)
        if ok_d.sum() >= 30:
            med_db = float(np.nanmedian(db[ok_d]))
            vac = ok_d & (db < med_db - 14.0) & (S["sound"] < 0.05)
            for a, b in runs(vac):
                gd = float(t[b - 1] - t[a])
                if 1.0 <= gd <= 4.0:
                    ev.append(Event("soundscape_drop", float(t[a]), float(t[b - 1]), round(gd, 1),
                                    {"note": "sudden silence / audio vacuum"}))

    # ==================== 2. SUB-VISUAL SWALLOW, CAROTID PULSE, PALLOR, HRV ====================
    subvis: dict = {"swallows_detected": 0, "carotid_bpm": None, "rppg_hrv_rmssd_ms": None, "visual_concealment": 0.0}
    neck_m = d.get("neck_metrics")
    if neck_m is not None and neck_m.ndim == 2 and neck_m.shape[1] >= 4:
        larynx_vy = neck_m[:, 0].astype(float)
        hspd = S.get("head_speed", np.zeros(N))
        # Swallow = vertical throat motion spike while head itself is steady (< 14 deg/s) and not speaking
        still_head = np.isfinite(larynx_vy) & (np.nan_to_num(hspd) < 14.0) & (S.get("speech", np.zeros(N)) < 0.25) & ~cut
        if still_head.sum() >= 25:
            vy = smooth(larynx_vy, max(2, int(fps * 0.12)))
            med_v = float(np.nanmedian(vy[still_head]))
            mad_v = max(0.18, float(np.nanmedian(np.abs(vy[still_head] - med_v)) * 1.4826))
            zv = np.abs(vy - med_v) / mad_v
            for a, b in runs((np.nan_to_num(zv) > 3.6) & still_head):
                sdur = float(t[b - 1] - t[a])
                if 0.25 <= sdur <= 1.4:
                    subvis["swallows_detected"] += 1
                    ev.append(Event("laryngeal_swallow", float(t[a]), float(t[b - 1]),
                                    round(float(np.nanmax(zv[a:b])), 2),
                                    {"note": "vertical larynx/throat swallow motion"}))

        # Carotid rPPG pulse from lateral neck RGB (strictly quality gated)
        crgb = neck_m[:, 1:4].astype(float)
        ok_c = np.isfinite(crgb).all(axis=1) & ~cut
        if fps >= 15.0 and dur >= 8.0 and ok_c.mean() >= 0.7 and float(np.nanmedian(fpx)) >= 110:
            c_fill = np.stack([np.interp(np.arange(N), np.where(ok_c)[0], crgb[ok_c, ch]) for ch in range(3)], 1)
            raw_c = pos_rppg(c_fill, fps)
            nyq = 0.5 * fps
            if nyq > 3.2:
                bf_c, af_c = butter(3, [0.75 / nyq, 2.8 / nyq], btype="band")
                try:
                    pc = filtfilt(bf_c, af_c, raw_c)
                    nfft = 1 << int(np.ceil(np.log2(max(len(pc) * 2, 512))))
                    sp = np.abs(np.fft.rfft(pc * np.hanning(len(pc)), nfft)) ** 2
                    fr = np.fft.rfftfreq(nfft, 1.0 / fps)
                    bnd = (fr >= 0.75) & (fr <= 2.8)
                    pk = int(np.argmax(sp[bnd]))
                    f_pk = float(fr[bnd][pk])
                    snr = float(sp[bnd][np.abs(fr[bnd] - f_pk) <= 0.15].sum() / (sp[bnd].sum() + 1e-12))
                    if snr >= 0.38:
                        subvis["carotid_bpm"] = round(f_pk * 60.0, 1)
                except Exception:
                    pass

    # Facial pallor (sustained drop in CIELAB a* under stable lighting)
    if "face_redness" in S and base is not None and "face_redness" in base.med:
        luma_bg = S.get("_bg_luma")
        luma_ok = True
        if luma_bg is not None and np.isfinite(luma_bg).sum() > 10:
            luma_ok = float(np.nanstd(luma_bg) / (np.nanmean(luma_bg) + 1e-6)) <= 0.12
        if luma_ok:
            red = smooth(S["face_redness"], max(3, int(fps * 1.0)))
            zr = base.z("face_redness", red)
            zr[cut] = np.nan
            for a, b in runs((np.nan_to_num(zr) < -3.0) & (red - base.med["face_redness"] < -2.5)):
                if t[b - 1] - t[a] >= 3.0:
                    ev.append(Event("facial_pallor", float(t[a]), float(t[b - 1]),
                                    round(float(np.nanmax(np.abs(zr[a:b]))), 2),
                                    {"note": "sustained drop in facial redness (blood-flow drop / shock)"}))

    # rPPG HRV (RMSSD in ms) on clean long clips (>= 25 s)
    if "_face_rgb" in S and fps >= 18.0 and dur >= 25.0 and float(np.nanmedian(fpx)) >= 110:
        rgb = S["_face_rgb"]
        ok_r = np.isfinite(rgb).all(axis=1)
        if ok_r.mean() >= 0.8:
            rf = np.stack([np.interp(np.arange(N), np.where(ok_r)[0], rgb[ok_r, ch]) for ch in range(3)], 1)
            raw_p = pos_rppg(rf, fps)
            nyq = 0.5 * fps
            bf_h, af_h = butter(3, [0.75 / nyq, 2.5 / nyq], btype="band")
            try:
                p_sig = filtfilt(bf_h, af_h, raw_p)
                pks, _ = find_peaks(p_sig, distance=max(2, int(fps * 0.42)))
                if len(pks) >= 12:
                    ibis_ms = np.diff(t[pks]) * 1000.0
                    ibis_ms = ibis_ms[(ibis_ms >= 420) & (ibis_ms <= 1350)]
                    if len(ibis_ms) >= 10:
                        rmssd = float(np.sqrt(np.mean(np.diff(ibis_ms) ** 2)))
                        if 8.0 <= rmssd <= 180.0:
                            subvis["rppg_hrv_rmssd_ms"] = round(rmssd, 1)
            except Exception:
                pass

    # Visual concealment proxy (low eye visibility / sunglasses / occlusion while head is visible)
    eye_m = d.get("eye_metrics")
    if eye_m is not None and ok_f.sum() >= 10:
        dark_eyes = np.isfinite(eye_m[:, 1]) & (eye_m[:, 1] < 28.0)
        subvis["visual_concealment"] = round(float(dark_eyes[ok_f].mean()), 2)

    return ev, {"camera": cam_info, "lighting": lighting, "editing": editing, "subvisual": subvis}


def eulerian_magnify_clip(
    video_path: str,
    out_path: str,
    t0: float = 0.0,
    duration: float = 6.0,
    alpha: float = 18.0,
    lo_hz: float = 0.75,
    hi_hz: float = 2.6,
    pyramid_level: int = 3,
) -> str:
    """Real Eulerian Video Magnification (Wu et al. MIT 2012) via Gaussian pyramid + temporal bandpass.

    Amplifies subtle skin pulse (carotid/forehead blood flow) or micro-motion by `alpha`x and writes MP4.
    """
    cap = cv2.VideoCapture(video_path)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    cap.set(cv2.CAP_PROP_POS_MSEC, t0 * 1000.0)
    frames = []
    max_fr = int(round(duration * fps))
    while len(frames) < max_fr:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    cap.release()
    if len(frames) < max(15, int(fps * 1.5)):
        raise ValueError("Clip too short for Eulerian magnification")

    H, W = frames[0].shape[:2]
    # Downsample through Gaussian pyramid to `pyramid_level`
    low_stack = []
    for fr in frames:
        g = fr.astype(np.float32) / 255.0
        for _ in range(pyramid_level):
            g = cv2.pyrDown(g)
        low_stack.append(g)
    stack = np.stack(low_stack, axis=0)  # (T, h, w, 3)

    # Temporal bandpass (0.75 - 2.6 Hz = 45-156 BPM)
    nyq = 0.5 * fps
    b, a = butter(2, [lo_hz / nyq, min(0.95, hi_hz / nyq)], btype="band")
    filtered = filtfilt(b, a, stack, axis=0) * alpha

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    for i, fr in enumerate(frames):
        amp = filtered[i]
        for _ in range(pyramid_level):
            amp = cv2.pyrUp(amp)
        amp = cv2.resize(amp, (W, H), interpolation=cv2.INTER_LINEAR)
        out_fr = np.clip(fr.astype(np.float32) / 255.0 + amp, 0.0, 1.0)
        writer.write((out_fr * 255.0).astype(np.uint8))
    writer.release()
    return out_path
