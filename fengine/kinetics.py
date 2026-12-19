"""Domains 3, 4, 5 & 6: Lower-Body Kinetics, Feet & 3-Plane Body Torque, Gait, Fine Hand/Object
Adaptors & Barriers, Proxemics (Hall zones), F-Formations (Kendon) & Interpersonal Haptics (Touch).
"""
from __future__ import annotations

import warnings

import numpy as np
from scipy.signal import butter, filtfilt, find_peaks

from .events import Event, runs, smooth
from .extract import OBJECT_CLASSES


def _bandpass(x: np.ndarray, fps: float, lo: float, hi: float) -> np.ndarray | None:
    if fps <= hi * 2.2 or len(x) < max(20, int(fps * 2)):
        return None
    b, a = butter(2, [lo / (0.5 * fps), hi / (0.5 * fps)], btype="band")
    try:
        return filtfilt(b, a, x)
    except Exception:
        return None


def analyse_lower_body_and_gait(d: dict, S: dict) -> tuple[list[Event], dict]:
    """Feet pointing, 3-plane body torque (head vs torso vs hips/feet), leg crossing, ankle lock,
    foot bounce, stance width, gait cadence/bounce/hesitation, and standing postural sway."""
    t = S["t"]
    N = len(t)
    P = d.get("pose")
    if P is None or N < 15:
        return [], {"lower_body_visible": False}
    fps = 1.0 / max(1e-6, float(np.median(np.diff(t))))
    cut = S.get("_cut", np.zeros(N, bool))
    vis = P[:, :, 3]
    sw = S.get("shoulder_w", np.full(N, np.nan))
    ev: list[Event] = []

    hip_ok = (vis[:, 23] > 0.45) & (vis[:, 24] > 0.45)
    knee_ok = (vis[:, 25] > 0.4) & (vis[:, 26] > 0.4)
    ank_ok = (vis[:, 27] > 0.4) & (vis[:, 28] > 0.4)
    foot_ok = (vis[:, 29] > 0.35) & (vis[:, 30] > 0.35) & (vis[:, 31] > 0.35) & (vis[:, 32] > 0.35)

    out: dict = {
        "lower_body_visible": bool(hip_ok.mean() > 0.15),
        "feet_visible_share": round(float(foot_ok.mean()), 2),
        "body_torque_median_deg": None,
        "foot_direction": None,
        "stance_width_ratio": None,
        "gait_cadence_spm": None,
        "postural_sway": None,
    }
    if not out["lower_body_visible"]:
        return ev, out

    # 1. Pelvis yaw & 3-plane Body Torque (head_yaw vs pelvis_yaw)
    with np.errstate(all="ignore"):
        dz_h = P[:, 23, 2] - P[:, 24, 2]
        dx_h = np.abs(P[:, 23, 0] - P[:, 24, 0])
        pelvis_yaw = np.where(hip_ok, np.degrees(np.arctan2(dz_h, dx_h + 1e-6)), np.nan)
        S["pelvis_yaw"] = pelvis_yaw
        hy = S.get("head_yaw", np.full(N, np.nan))
        torque = np.abs(hy - pelvis_yaw)
        S["body_torque"] = torque
    if np.isfinite(torque).sum() > 15:
        out["body_torque_median_deg"] = round(float(np.nanmedian(torque)), 1)
        tq = smooth(torque, max(2, int(fps * 0.4)))
        tq[cut] = np.nan
        for a, b in runs(np.nan_to_num(tq) > 28.0):
            if t[b - 1] - t[a] >= 1.2:
                ev.append(Event("body_torque", float(t[a]), float(t[b - 1]),
                                round(float(np.nanmax(tq[a:b])), 1),
                                {"note": "head & hips/feet oriented in conflicting directions"}))

    # 2. Foot pointing direction (heel 29/30 -> toe 31/32 horizontal shift)
    if foot_ok.sum() >= 15:
        lf_dx = P[:, 31, 0] - P[:, 29, 0]
        rf_dx = P[:, 32, 0] - P[:, 30, 0]
        foot_dx = np.where(foot_ok, 0.5 * (lf_dx + rf_dx) / (sw + 1e-6), np.nan)
        med_f = float(np.nanmedian(foot_dx[foot_ok]))
        out["foot_direction"] = "pointing_right" if med_f > 0.14 else ("pointing_left" if med_f < -0.14 else "facing_camera")
        S["foot_pointing_x"] = foot_dx

    # 3. Leg crossing, ankle lock, figure-four & stance width
    if ank_ok.sum() >= 15 and hip_ok.sum() >= 15:
        la, ra = P[:, 27, :2], P[:, 28, :2]
        lk, rk = P[:, 25, :2], P[:, 26, :2]
        hip_w = np.linalg.norm(P[:, 23, :2] - P[:, 24, :2], axis=1) + 1e-6
        ank_dist = np.linalg.norm(la - ra, axis=1) / (sw + 1e-6)
        out["stance_width_ratio"] = round(float(np.nanmedian(ank_dist[ank_ok])), 2)

        # Subject's left ankle (27) normally sits to image-right of right ankle (28)
        crossed = ank_ok & (la[:, 0] < ra[:, 0] - 0.08 * hip_w)
        for a, b in runs(crossed & ~cut):
            if t[b - 1] - t[a] >= 1.2:
                ev.append(Event("leg_crossed", float(t[a]), float(t[b - 1]), 1.0))

        # Figure-four: one ankle lifted close to opposite knee
        if knee_ok.sum() >= 15:
            d_lr = np.linalg.norm(la - rk, axis=1) / hip_w
            d_rl = np.linalg.norm(ra - lk, axis=1) / hip_w
            fig4 = ank_ok & knee_ok & ((d_lr < 0.55) | (d_rl < 0.55))
            for a, b in runs(fig4 & ~cut):
                if t[b - 1] - t[a] >= 1.2:
                    ev.append(Event("figure_four_legs", float(t[a]), float(t[b - 1]), 1.0,
                                    {"note": "competitive/confident figure-4 leg cross"}))

        # Ankle lock: ankles tightly together (<0.28 hip_w) while vertical speed near zero
        lock = ank_ok & (np.linalg.norm(la - ra, axis=1) < 0.28 * hip_w)
        for a, b in runs(lock & ~cut):
            if t[b - 1] - t[a] >= 2.5:
                ev.append(Event("ankle_lock", float(t[a]), float(t[b - 1]), 1.0,
                                {"note": "ankles locked tightly (restrained tension)"}))

        # Foot bounce / nervous heel tap: rhythmic 1.5-5 Hz ankle y oscillation
        for nm, aid in (("left", 27), ("right", 28)):
            ay = P[:, aid, 1] / (sw + 1e-6)
            ok_a = vis[:, aid] > 0.4
            if ok_a.sum() >= max(30, int(fps * 2)):
                ay_f = np.interp(np.arange(N), np.where(ok_a)[0], ay[ok_a])
                bp = _bandpass(ay_f, fps, 1.5, 5.0)
                if bp is not None:
                    env = smooth(np.abs(bp), max(3, int(fps * 0.5)))
                    for a, b in runs((env > 0.025) & ok_a & ~cut):
                        if t[b - 1] - t[a] >= 1.2:
                            ev.append(Event("foot_bounce", float(t[a]), float(t[b - 1]),
                                            round(float(np.max(env[a:b]) * 100), 2), {"foot": nm}))

        # Gait cadence (walking): alternating ankle y-difference peaks when horizontal hip velocity > 0.15 sw/s
        hip_mid = 0.5 * (P[:, 23, :2] + P[:, 24, :2])
        h_vel = np.linalg.norm(np.gradient(hip_mid, axis=0), axis=1) * fps / (sw + 1e-6)
        walking = hip_ok & ank_ok & (smooth(h_vel, max(2, int(fps * 0.4))) > 0.18) & ~cut
        if walking.sum() >= max(30, int(fps * 2.0)):
            diff_y = (P[:, 27, 1] - P[:, 28, 1]) / (sw + 1e-6)
            dy_f = np.nan_to_num(diff_y, nan=0.0)
            pks, _ = find_peaks(np.abs(dy_f), distance=max(2, int(fps * 0.3)), prominence=0.06)
            pks = [p for p in pks if walking[p]]
            if len(pks) >= 4:
                out["gait_cadence_spm"] = round(float(60.0 / np.median(np.diff(t[pks]))), 1)
            # Hesitation step: walking suddenly halts for 0.4-1.5 s then resumes
            w_runs = runs(walking)
            for (a0, a1), (b0, b1) in zip(w_runs, w_runs[1:]):
                gap = float(t[b0] - t[a1 - 1])
                if 0.35 <= gap <= 1.6 and (t[a1 - 1] - t[a0]) >= 0.6 and (t[b1 - 1] - t[b0]) >= 0.6:
                    ev.append(Event("hesitation_step", float(t[a1 - 1]), float(t[b0]), round(gap, 2),
                                    {"note": "brief pause mid-walk"}))

    # 4. Standing postural sway & weight shifts (hip lateral motion 0.2-2.0 Hz)
    if hip_ok.sum() >= max(30, int(fps * 2)):
        hx = 0.5 * (P[:, 23, 0] + P[:, 24, 0]) / (sw + 1e-6)
        hx_f = np.interp(np.arange(N), np.where(hip_ok)[0], hx[hip_ok])
        sway = _bandpass(hx_f, fps, 0.2, 2.0)
        if sway is not None:
            out["postural_sway"] = round(float(np.std(sway[hip_ok]) * 100), 2)
        dhx = np.abs(np.gradient(smooth(hx_f, max(2, int(fps * 0.4))))) * fps
        for a, b in runs((dhx > 0.28) & hip_ok & ~cut):
            if 0.25 <= (t[b - 1] - t[a]) <= 1.5:
                ev.append(Event("weight_shift", float(t[a]), float(t[b - 1]), round(float(np.max(dhx[a:b])), 2)))

    return ev, out


def analyse_fine_hands_and_objects(d: dict, S: dict, act: np.ndarray | None = None) -> tuple[list[Event], dict]:
    """Palm down, finger pointing, fist clench, hand tremor (4-12 Hz), kinematic jerk,
    preening/grooming, object barriers & object adaptors."""
    t = S["t"]
    N = len(t)
    ev: list[Event] = []
    if N < 10 or "_hands" not in S:
        return ev, {}
    fps = 1.0 / max(1e-6, float(np.median(np.diff(t))))
    H = S["_hands"]
    cut = S.get("_cut", np.zeros(N, bool))
    metrics: dict = {"hand_jerk_median": None, "hand_tremor_detected": False, "objects_seen": []}

    # 1. Palm down (commanding/calming) from -palm_up > 0.65
    if "palm_up" in S:
        pd = smooth(-S["palm_up"], 3)
        for a, b in runs((np.nan_to_num(pd) > 0.65) & (S["hands_visible"] > 0) & ~cut):
            if t[b - 1] - t[a] >= 0.35:
                ev.append(Event("palm_down", float(t[a]), float(t[b - 1]), round(float(np.nanmax(pd[a:b])), 2)))

    # 2. Finger point (index extended, middle/ring/pinky curled), Fist clench, Tremor (4-12 Hz) & Jerk
    jerks = []
    for j, nm in ((0, "left"), (1, "right")):
        h = H[:, j]
        vis = ~np.isnan(h[:, 0, 0])
        if vis.sum() < 10:
            continue
        hs = np.linalg.norm(h[:, 0, :2] - h[:, 9, :2], axis=1) + 1e-6
        idx_ext = np.linalg.norm(h[:, 8, :2] - h[:, 0, :2], axis=1) / hs
        oth_ext = np.mean([np.linalg.norm(h[:, tip, :2] - h[:, 0, :2], axis=1) for tip in (12, 16, 20)], axis=0) / hs

        pointing = vis & (idx_ext > 1.75) & (oth_ext < 1.25) & ~cut
        for a, b in runs(pointing):
            if t[b - 1] - t[a] >= 0.35:
                ev.append(Event("finger_point", float(t[a]), float(t[b - 1]), round(float(np.nanmax(idx_ext[a:b])), 2),
                                {"hand": nm, "note": "accusatory/directive finger pointing"}))

        fist = vis & (idx_ext < 1.15) & (oth_ext < 1.10) & ~cut
        for a, b in runs(fist):
            if t[b - 1] - t[a] >= 0.6:
                ev.append(Event("fist_clench", float(t[a]), float(t[b - 1]), 1.0, {"hand": nm}))

        # Kinematic jerk (smoothness vs spastic nervousness)
        wx = h[:, 0, 0] / hs
        wy = h[:, 0, 1] / hs
        if vis.sum() >= 15:
            vx, vy = np.gradient(np.nan_to_num(wx)) * fps, np.gradient(np.nan_to_num(wy)) * fps
            ax, ay = np.gradient(vx) * fps, np.gradient(vy) * fps
            jx, jy = np.gradient(ax) * fps, np.gradient(ay) * fps
            jmag = np.hypot(jx, jy)[vis]
            if len(jmag) > 10:
                jerks.append(float(np.median(jmag)))

        # Hand tremor (4-12 Hz fingertip micro-oscillation, requires fps >= 24)
        if fps >= 24.0 and vis.sum() >= max(30, int(fps * 1.5)):
            tip_y = (h[:, 8, 1] - h[:, 0, 1]) / hs
            ok_t = np.isfinite(tip_y)
            ty_f = np.interp(np.arange(N), np.where(ok_t)[0], tip_y[ok_t])
            tr = _bandpass(ty_f, fps, 4.0, 11.0)
            if tr is not None:
                tenv = smooth(np.abs(tr), max(3, int(fps * 0.4)))
                for a, b in runs((tenv > 0.045) & ok_t & ~cut):
                    if t[b - 1] - t[a] >= 0.8:
                        metrics["hand_tremor_detected"] = True
                        ev.append(Event("hand_tremor", float(t[a]), float(t[b - 1]),
                                        round(float(np.max(tenv[a:b]) * 100), 2), {"hand": nm}))

    if jerks:
        metrics["hand_jerk_median"] = round(float(np.mean(jerks)), 1)

    # 3. Object barriers & object adaptors (cup, bottle, laptop, bag, book, tie)
    objs = d.get("objects")
    P = d.get("pose")
    if objs is not None and objs.ndim == 3 and P is not None:
        seen_names = set()
        barrier_mask = np.zeros(N, bool)
        adaptor_mask = np.zeros(N, bool)
        for i in range(N):
            sh_ok = P[i, 11, 3] > 0.4 and P[i, 12, 3] > 0.4
            mid_x = 0.5 * (P[i, 11, 0] + P[i, 12, 0]) if sh_ok else np.nan
            sh_y = 0.5 * (P[i, 11, 1] + P[i, 12, 1]) if sh_ok else np.nan
            sh_w = float(np.linalg.norm(P[i, 11, :2] - P[i, 12, :2])) if sh_ok else np.nan
            for oi in range(objs.shape[1]):
                if np.isnan(objs[i, oi, 0]):
                    continue
                x0, y0, x1, y1, sc, cid = objs[i, oi]
                cname = OBJECT_CLASSES[int(cid)] if 0 <= int(cid) < len(OBJECT_CLASSES) else "object"
                seen_names.add(cname)
                cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
                if sh_ok and abs(cx - mid_x) < 0.75 * sh_w and sh_y < cy < sh_y + 1.6 * sh_w:
                    barrier_mask[i] = True
                for j in range(2):
                    if not np.isnan(H[i, j, 0, 0]):
                        hx, hy = H[i, j, 9, 0], H[i, j, 9, 1]
                        if x0 - 30 <= hx <= x1 + 30 and y0 - 30 <= hy <= y1 + 30 and cname != "cell phone":
                            adaptor_mask[i] = True
        metrics["objects_seen"] = sorted(seen_names)
        for a, b in runs(barrier_mask & ~cut):
            if t[b - 1] - t[a] >= 2.0:
                ev.append(Event("object_barrier", float(t[a]), float(t[b - 1]), 1.0,
                                {"objects": sorted(seen_names), "note": "object placed on torso centerline"}))
        for a, b in runs(adaptor_mask & ~cut):
            if t[b - 1] - t[a] >= 1.5:
                ev.append(Event("object_adaptor", float(t[a]), float(t[b - 1]), 1.0,
                                {"objects": sorted(seen_names), "note": "hand manipulating prop/object"}))

    return ev, metrics


def analyse_proxemics_and_haptics(d: dict, S: dict) -> tuple[list[Event], dict]:
    """Multi-person spatial distance (Hall proxemic zones), approach/retreat, vertical dominance,
    F-formation geometry, and interpersonal touch / recoil (haptics)."""
    t = S["t"]
    N = len(t)
    pt = S.get("_people_tracks")
    ev: list[Event] = []
    if pt is None or pt.ndim != 3 or pt.shape[1] < 2:
        return ev, {"available": False}
    fps = 1.0 / max(1e-6, float(np.median(np.diff(t))))
    cut = S.get("_cut", np.zeros(N, bool))

    p0, p1 = pt[:, 0], pt[:, 1]
    both = np.isfinite(p0[:, 0]) & np.isfinite(p1[:, 0])
    if both.sum() < max(10, int(fps * 1.5)):
        return ev, {"available": False}

    # Estimate physical distance in meters using ~0.22 m mean human head height
    mean_fh = 0.5 * (p0[:, 2] + p1[:, 2])
    px_dist = np.hypot(p0[:, 0] - p1[:, 0], p0[:, 1] - p1[:, 1])
    dist_m = np.where(both & (mean_fh > 20), (px_dist / mean_fh) * 0.22, np.nan)
    med_m = float(np.nanmedian(dist_m[both])) if np.isfinite(dist_m[both]).any() else None
    zone = None
    if med_m is not None:
        zone = "intimate" if med_m < 0.45 else ("personal" if med_m < 1.2 else ("social" if med_m < 3.6 else "public"))

    # Approach / retreat episodes
    if np.isfinite(dist_m).sum() >= 20:
        dm_sm = smooth(dist_m, max(3, int(fps * 0.5)))
        vel_m = np.gradient(dm_sm) * fps
        vel_m[cut] = np.nan
        for kind, mask in (("proxemic_approach", np.nan_to_num(vel_m) < -0.25),
                           ("proxemic_retreat", np.nan_to_num(vel_m) > 0.25)):
            for a, b in runs(mask & both):
                if t[b - 1] - t[a] >= 0.6:
                    ev.append(Event(kind, float(t[a]), float(t[b - 1]),
                                    round(float(abs(dm_sm[b - 1] - dm_sm[a])), 2)))

    # Vertical dominance (eye-line height diff in head heights; positive = person 0 higher than person 1)
    vdiff = np.where(both & (mean_fh > 20), (p1[:, 1] - p0[:, 1]) / mean_fh, np.nan)
    vdom = round(float(np.nanmedian(vdiff[both])), 2) if np.isfinite(vdiff[both]).any() else 0.0

    # F-formation estimate from mutual yaw angles
    y0, y1 = float(np.nanmedian(p0[both, 3])), float(np.nanmedian(p1[both, 3]))
    if abs(y0) > 15 and abs(y1) > 15 and np.sign(y0) != np.sign(y1):
        formation = "vis-a-vis (face-to-face)"
    elif abs(y0 - y1) < 20:
        formation = "side-by-side"
    else:
        formation = "L-shape / angled"

    # Interpersonal touch (haptics) from all_poses (N, P, 33, 4)
    touches = 0
    all_p = d.get("all_poses")
    if all_p is not None and all_p.ndim == 4 and all_p.shape[1] >= 2:
        touch_m = np.zeros(N, bool)
        for i in range(N):
            pa, pb = all_p[i, 0], all_p[i, 1]
            if np.isnan(pa[11, 0]) or np.isnan(pb[11, 0]):
                continue
            # Check if person A's wrists enter person B's upper-body box (or vice versa)
            for src, dst in ((pa, pb), (pb, pa)):
                sh_w = float(np.linalg.norm(dst[11, :2] - dst[12, :2]))
                if not np.isfinite(sh_w) or sh_w < 20:
                    continue
                bx0 = min(dst[11, 0], dst[12, 0]) - 0.15 * sh_w
                bx1 = max(dst[11, 0], dst[12, 0]) + 0.15 * sh_w
                by0 = min(dst[11, 1], dst[12, 1]) - 0.25 * sh_w
                by1 = max(dst[11, 1], dst[12, 1]) + 1.1 * sh_w
                for wid in (15, 16):
                    if src[wid, 3] > 0.5 and bx0 <= src[wid, 0] <= bx1 and by0 <= src[wid, 1] <= by1:
                        touch_m[i] = True
        for a, b in runs(touch_m & ~cut):
            if t[b - 1] - t[a] >= 0.35:
                touches += 1
                ev.append(Event("interpersonal_touch", float(t[a]), float(t[b - 1]), 1.0,
                                {"note": "physical contact between tracked people"}))

    return ev, {
        "available": True,
        "median_distance_m": None if med_m is None else round(med_m, 2),
        "proxemic_zone": zone,
        "vertical_dominance_heads": vdom,
        "f_formation": formation,
        "interpersonal_touches": touches,
    }
