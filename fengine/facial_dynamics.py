"""Domains 1 & 2: Extended FACS Action Units, Temporal Expression Dynamics (Onset/Apex/Offset),
Hemiface Asymmetry, Emotional Volatility, Pupillometry, Blink Kinematics & Scanpath Oculomics.
"""
from __future__ import annotations

import warnings

import numpy as np

from .events import Event, runs, smooth, talking_mask
from .extract import BS


def _avg(b: np.ndarray, *names: str) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(np.stack([b[:, BS[n]] for n in names], 1), 1)


def analyse_facial_dynamics(d: dict, S: dict, base=None) -> tuple[list[Event], dict]:
    """Compute extended FACS AUs, expression onset/apex/offset, hemiface dominance,
    luminance-corrected pupillometry, blink kinematics, and scanpath oculomics."""
    t = S["t"]
    N = len(t)
    if N < 10 or "blend" not in d:
        return [], {}
    fps = 1.0 / max(1e-6, float(np.median(np.diff(t))))
    b = d["blend"]
    face = d["face"]
    cut = S.get("_cut", np.zeros(N, bool))
    ev: list[Event] = []

    # ---- 1. Extended FACS Action Units ----
    au10 = _avg(b, "mouthUpperUpLeft", "mouthUpperUpRight")
    au18 = np.fmax(b[:, BS["mouthPucker"]], b[:, BS["mouthFunnel"]])
    au23 = np.clip(_avg(b, "mouthPressLeft", "mouthPressRight") - 0.5 * _avg(b, "mouthRollLower", "mouthRollUpper"), 0, 1)
    au36 = b[:, BS["cheekPuff"]]
    brow_unilat = np.abs(b[:, BS["browOuterUpLeft"]] - b[:, BS["browOuterUpRight"]])

    # AU38 Nostril flare: alar width (98 <-> 327) normalized by inter-ocular distance (33 <-> 263)
    with np.errstate(all="ignore"):
        iod = np.linalg.norm(face[:, 263, :2] - face[:, 33, :2], axis=1)
        nostril_w = np.linalg.norm(face[:, 327, :2] - face[:, 98, :2], axis=1) / (iod + 1e-6)
    S["au10_upper_lip"] = au10
    S["au18_pucker"] = au18
    S["au23_lip_tighten"] = au23
    S["au36_cheek_puff"] = au36
    S["au38_nostril_flare"] = nostril_w
    S["brow_asym_unilateral"] = brow_unilat

    # AU21 Platysma neck cord tension from neck_metrics[:, 4]
    neck_m = d.get("neck_metrics")
    if neck_m is not None and neck_m.ndim == 2 and neck_m.shape[1] >= 5:
        plat = neck_m[:, 4].astype(float)
        S["au21_platysma"] = plat
        ok_p = np.isfinite(plat) & ~cut
        if ok_p.sum() > 20:
            pm = float(np.nanmedian(plat[ok_p]))
            ps = max(0.08, float(np.nanmedian(np.abs(plat[ok_p] - pm)) * 1.4826))
            zp = smooth((plat - pm) / ps, max(2, int(fps * 0.25)))
            zp[cut] = np.nan
            for a, b_i in runs(np.nan_to_num(zp) > 3.2):
                if t[b_i - 1] - t[a] >= 0.35:
                    ev.append(Event("au21_platysma", float(t[a]), float(t[b_i - 1]),
                                    round(float(np.nanmax(zp[a:b_i])), 2),
                                    {"note": "neck platysma cord tension"}))

    # Detect events on extended FACS AUs vs clip median/MAD
    for kind, arr, floor, absmin in (
        ("au10_disgust_lip", au10, 0.04, 0.28),
        ("au23_lip_tighten", au23, 0.04, 0.26),
        ("au36_tongue_cheek", au36, 0.04, 0.28),
        ("brow_unilateral", brow_unilat, 0.04, 0.24),
        ("au38_nostril_flare", nostril_w, 0.015, 0.0),
    ):
        ok = np.isfinite(arr) & ~cut
        if ok.sum() < 20:
            continue
        med = float(np.nanmedian(arr[ok]))
        mad = max(floor, float(np.nanmedian(np.abs(arr[ok] - med)) * 1.4826))
        z = smooth((arr - med) / mad, max(2, int(fps * 0.15)))
        z[cut] = np.nan
        # mouth AUs move with every syllable: while talking demand a much stronger, longer change
        talk = talking_mask(S) if kind in ("au10_disgust_lip", "au23_lip_tighten", "au36_tongue_cheek") else np.zeros(len(t), bool)
        zthr = np.where(talk, 5.0, 3.2)
        hot = (np.nan_to_num(z) > zthr) & (np.nan_to_num(arr) > absmin)
        if kind == "au10_disgust_lip" and "smile" in S:
            hot &= ~(np.nan_to_num(S["smile"]) > 0.35)   # a broad smile lifts the upper lip too
        for a, b_i in runs(hot):
            if t[b_i - 1] - t[a] >= (0.45 if talk[a:b_i].mean() > 0.5 else 0.25):
                ev.append(Event(kind, float(t[a]), float(t[b_i - 1]), round(float(np.nanmax(z[a:b_i])), 2)))

    # ---- 2. Temporal Expression Architecture (Onset / Apex / Offset) ----
    dynamics_samples = []
    for name in ("smile", "brow_furrow", "brow_raise"):
        if name not in S:
            continue
        arr = smooth(S[name], max(2, int(fps * 0.1)))
        ok = np.isfinite(arr)
        if ok.sum() < 20:
            continue
        base_v = float(np.nanpercentile(arr[ok], 25))
        hi = max(base_v + 0.22, 0.30)
        for a, b_i in runs(np.nan_to_num(arr) > hi):
            dur = float(t[b_i - 1] - t[a])
            if dur < 0.35:
                continue
            seg = arr[a:b_i]
            pk_rel = int(np.nanargmax(seg))
            pk_val = float(seg[pk_rel])
            # Onset: time from 20% to 85% of peak above baseline
            lo_thr = base_v + 0.2 * (pk_val - base_v)
            hi_thr = base_v + 0.85 * (pk_val - base_v)
            apex_idx = np.where(seg >= hi_thr)[0]
            if len(apex_idx) == 0:
                continue
            onset_s = float(t[a + apex_idx[0]] - t[a])
            apex_s = float(t[a + apex_idx[-1]] - t[a + apex_idx[0]])
            offset_s = float(t[b_i - 1] - t[a + apex_idx[-1]])
            dynamics_samples.append({
                "signal": name, "t0": round(float(t[a]), 2), "t1": round(float(t[b_i - 1]), 2),
                "onset_ms": int(onset_s * 1000), "apex_ms": int(apex_s * 1000), "offset_ms": int(offset_s * 1000),
            })
            if name == "smile" and apex_s >= 4.0:
                ev.append(Event("prolonged_apex_smile", float(t[a]), float(t[b_i - 1]), round(apex_s, 1),
                                {"apex_s": round(apex_s, 1), "note": "smile held at peak >= 4 s (posed/social hold)"}))

    # ---- 3. Hemiface Asymmetry (Left vs Right Dominance) ----
    l_expr = 0.5 * b[:, BS["mouthSmileLeft"]] + 0.3 * b[:, BS["browOuterUpLeft"]] + 0.2 * b[:, BS["cheekSquintLeft"]]
    r_expr = 0.5 * b[:, BS["mouthSmileRight"]] + 0.3 * b[:, BS["browOuterUpRight"]] + 0.2 * b[:, BS["cheekSquintRight"]]
    hemi_ok = np.isfinite(l_expr) & np.isfinite(r_expr) & ((l_expr + r_expr) > 0.25)
    hemi_bias = None
    hemi_label = "insufficient_data"
    if hemi_ok.sum() >= 15:
        diff = float(np.nanmean(l_expr[hemi_ok] - r_expr[hemi_ok]))
        hemi_bias = round(diff, 3)
        hemi_label = "left_hemiface_dominant" if diff > 0.04 else ("right_hemiface_dominant" if diff < -0.04 else "balanced")

    # ---- 4. Affective Flattening & Emotional Volatility ----
    au_mat = np.stack([S["smile"], S["brow_furrow"], S["brow_raise"], S["lip_press"], S["lip_corner_down"]], 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        au_std = float(np.nanmean(np.nanstd(au_mat, axis=0))) if np.isfinite(au_mat).any() else float("nan")
        au_vel = float(np.nanmean(np.abs(np.diff(au_mat, axis=0))) * fps) if np.isfinite(au_mat).any() else float("nan")
    flattening = bool(np.isfinite(au_std) and au_std < 0.028 and float(S["face_present"].mean()) > 0.5)

    # ---- 5. Oculomics: Pupillometry, Blink Kinematics, Scanpath, Wetness, Sclera ----
    oculo: dict = {"pupillometry_available": False, "catchlight_share": None, "scanpath_entropy": None,
                   "fixation_median_ms": None, "half_blinks": 0, "eye_fatigue_ptosis": False}
    eye_m = d.get("eye_metrics")
    if eye_m is not None and eye_m.ndim == 2 and eye_m.shape[1] >= 4:
        pupil = eye_m[:, 0].astype(float)
        eluma = eye_m[:, 1].astype(float)
        wet = eye_m[:, 2].astype(float)
        catch = eye_m[:, 3].astype(float)
        S["pupil_ratio"] = pupil
        S["ocular_wetness"] = wet
        S["eye_catchlight"] = catch
        ok_c = np.isfinite(catch)
        if ok_c.sum() >= 10:
            oculo["catchlight_share"] = round(float(np.nanmean(catch[ok_c])), 2)
        # Luminance-corrected pupillometry (regress out light-reflex from pupil size)
        ok_p = np.isfinite(pupil) & np.isfinite(eluma) & (S.get("blink", np.zeros(N)) < 0.25) & ~cut
        if ok_p.sum() >= 30 and float(np.nanmedian(S["face_px"])) >= 140:
            x_l, y_p = eluma[ok_p], pupil[ok_p]
            slope, intercept = np.polyfit(x_l, y_p, 1) if np.std(x_l) > 1.0 else (0.0, float(np.mean(y_p)))
            resid = np.full(N, np.nan)
            resid[ok_p] = pupil[ok_p] - (slope * eluma[ok_p] + intercept)
            r_sm = smooth(resid, max(3, int(fps * 0.4)))
            r_mad = max(0.025, float(np.nanmedian(np.abs(r_sm[ok_p])) * 1.4826))
            zp = r_sm / r_mad
            S["pupil_resid_z"] = zp
            oculo["pupillometry_available"] = True
            for a, b_i in runs(np.nan_to_num(zp) > 2.8):
                if t[b_i - 1] - t[a] >= 0.6:
                    ev.append(Event("pupil_dilation", float(t[a]), float(t[b_i - 1]),
                                    round(float(np.nanmax(zp[a:b_i])), 2),
                                    {"note": "luminance-corrected pupil dilation (arousal/load/interest)"}))
        # Ocular wetness rise (welling tears)
        ok_w = np.isfinite(wet) & ~cut
        if ok_w.sum() >= 30:
            wm = float(np.nanmedian(wet[ok_w]))
            ws = max(0.03, float(np.nanmedian(np.abs(wet[ok_w] - wm)) * 1.4826))
            zw = smooth((wet - wm) / ws, max(3, int(fps * 0.8)))
            for a, b_i in runs((np.nan_to_num(zw) > 3.2) & (np.nan_to_num(wet) > 0.14)):
                if t[b_i - 1] - t[a] >= 2.0:
                    ev.append(Event("ocular_wetness_rise", float(t[a]), float(t[b_i - 1]),
                                    round(float(np.nanmax(zw[a:b_i])), 2),
                                    {"note": "lower-lid specular sheen rise (watery eyes)"}))

    # Half-blinks / eyelid flutter (incomplete dips 0.22..0.48 without full closure)
    bl = S.get("blink", np.full(N, np.nan))
    hb = np.isfinite(bl) & (bl >= 0.24) & (bl <= 0.48) & ~cut
    hb_times = [float(t[a]) for a, b_i in runs(hb) if 0.04 <= (t[b_i - 1] - t[a]) <= 0.22]
    oculo["half_blinks"] = len(hb_times)
    i = 0
    while i < len(hb_times):
        j = i
        while j + 1 < len(hb_times) and hb_times[j + 1] - hb_times[i] <= 2.0:
            j += 1
        if j - i + 1 >= 3:
            ev.append(Event("eyelid_flutter", hb_times[i], hb_times[j], float(j - i + 1),
                            {"count": j - i + 1, "note": "rapid incomplete half-blinks / flutter"}))
            i = j + 1
        else:
            i += 1

    # Sclera exposure (wide alert/shocked eyes: high eye_wide + high EAR)
    ew = S.get("eye_wide", np.zeros(N))
    for a, b_i in runs((np.nan_to_num(ew) > 0.48) & ~cut):
        if t[b_i - 1] - t[a] >= 0.3:
            ev.append(Event("sclera_exposure", float(t[a]), float(t[b_i - 1]),
                            round(float(np.nanmax(ew[a:b_i])), 2), {"note": "wide eyelid opening"}))

    # Eye fatigue / ptosis proxy (resting EAR drops significantly in second half vs first half)
    ear = S.get("ear", np.full(N, np.nan))
    ok_e = np.isfinite(ear) & (np.nan_to_num(bl) < 0.25)
    if ok_e.sum() >= 60:
        half = N // 2
        e1 = ear[:half][ok_e[:half]]
        e2 = ear[half:][ok_e[half:]]
        if len(e1) >= 20 and len(e2) >= 20 and float(np.median(e2)) < float(np.median(e1)) * 0.85:
            oculo["eye_fatigue_ptosis"] = True

    # Scanpath entropy & fixation duration from gaze_x/gaze_y + gaze_vel
    gx, gy = S.get("gaze_x"), S.get("gaze_y")
    gv = S.get("gaze_vel")
    if gx is not None and gy is not None:
        ok_g = np.isfinite(gx) & np.isfinite(gy)
        if ok_g.sum() >= 25:
            H2, _, _ = np.histogram2d(np.clip(gx[ok_g], -1, 1), np.clip(gy[ok_g], -1, 1), bins=5, range=[[-1, 1], [-1, 1]])
            p = H2.flatten()
            p = p[p > 0] / p.sum()
            oculo["scanpath_entropy"] = round(float(-np.sum(p * np.log2(p)) / np.log2(25)), 2)  # 0..1 normalized
        if gv is not None:
            fix = np.isfinite(gv) & (gv < 22.0) & ~cut
            fdurs = [(t[b_i - 1] - t[a]) * 1000.0 for a, b_i in runs(fix) if (t[b_i - 1] - t[a]) >= 0.12]
            if fdurs:
                oculo["fixation_median_ms"] = int(round(float(np.median(fdurs))))

    metrics = {
        "hemiface_bias": hemi_bias,
        "hemiface_label": hemi_label,
        "emotional_volatility": None if np.isnan(au_vel) else round(au_vel, 3),
        "affective_flattening": flattening,
        "expression_dynamics": dynamics_samples[:20],
        "oculomics": oculo,
    }
    return ev, metrics
