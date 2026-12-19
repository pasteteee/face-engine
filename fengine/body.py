"""Body and hand signals beyond the face: torso lean, body turn, ventral fronting,
postural expansion, posture shifts, micro-recoil, shrugs, head tilts, palm orientation.

All measures are built to survive camera moves:
  - lean uses the face size *relative to the shoulder width*: leaning toward the camera brings the head
    forward of the shoulders, a zoom scales both equally;
  - posture shifts, recoils and shrugs are ignored around shot cuts (sudden jumps of the whole face).
"""
from __future__ import annotations

import warnings

import numpy as np

from .events import Event, runs, smooth

WRIST, INDEX_MCP, PINKY_MCP = 0, 5, 17


def shot_cuts(S: dict, scene: np.ndarray | None = None) -> np.ndarray:
    """Bool per frame: a camera cut happened at this frame.

    Face jumps alone over-count on multi-person footage (the tracked face can hop between people in
    a wide shot), so when per-frame scene metrics exist the cut is read from a whole-frame jump in
    brightness / contrast / colour instead; face jumps are the fallback. Cuts closer than 0.5 s merge."""
    fh = S["face_h"]
    t = S["t"]
    cut = np.zeros(len(t), bool)
    if len(t) < 3:
        return cut
    with np.errstate(all="ignore"):
        ratio = np.abs(np.log(fh[1:] / fh[:-1]))
    face_c = S.get("_face_c")
    jump = np.zeros(len(t) - 1)
    if face_c is not None:
        with np.errstate(all="ignore"):
            jump = np.linalg.norm(np.diff(face_c, axis=0), axis=1) / fh[1:]
    # Also flag sudden disappearance -> reappearance of face (cut to B-roll or another person)
    pres = S.get("face_present", np.ones(len(t))) > 0
    reappear = np.zeros(len(t), bool)
    gap = 0
    for i in range(len(t)):
        if not pres[i]:
            gap += 1
        else:
            if gap >= 3:
                reappear[i] = True
            gap = 0
    cut[1:] = np.nan_to_num(ratio) > 0.18
    cut[1:] |= np.nan_to_num(jump) > 0.45
    cut |= reappear
    if scene is not None and len(scene) == len(t) and np.isfinite(scene[:, :3]).all() and np.std(scene[:, 0]) > 0:
        # whole-frame brightness / contrast / colour jump: far more reliable than face jumps
        sig = scene[:, :3].astype(np.float64)
        dif = np.abs(np.diff(sig, axis=0))
        z = dif / (np.median(dif, axis=0) + 0.25)
        cut = np.zeros(len(t), bool)
        cut[1:] = (z.max(axis=1) > 25.0) | (dif[:, 0] > 10.0)
    # merge cuts closer than 0.5 s (one edit can touch two sampled frames)
    last = -1e9
    for i in np.where(cut)[0]:
        if t[i] - last < 0.5:
            cut[i] = False
        else:
            last = t[i]
    return cut


def near(mask: np.ndarray, t: np.ndarray, pad: float) -> np.ndarray:
    """Dilate a frame mask by +-pad seconds."""
    out = np.zeros(len(t), bool)
    for i in np.where(mask)[0]:
        out |= (t >= t[i] - pad) & (t <= t[i] + pad)
    return out


def palm_normal(h: np.ndarray, side: int) -> np.ndarray:
    """(N,3) unit vector out of the palm, image axes (x right, y down, z away from camera).

    cross(index_mcp - wrist, pinky_mcp - wrist) points out of the palm for the subject's right hand
    on normal (non-mirrored) footage and out of the back for the left hand, so the left one is flipped."""
    a = h[:, INDEX_MCP] - h[:, WRIST]
    b = h[:, PINKY_MCP] - h[:, WRIST]
    n = np.cross(a, b) * (1.0 if side == 1 else -1.0)
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-9)


def compute_body(d: dict, S: dict) -> dict:
    """Add body signals to S (in place) and return S."""
    t = S["t"]
    N = len(t)
    P = d["pose"]
    face = d["face"]
    vis = P[:, :, 3]
    sh_ok = (vis[:, 11] > 0.5) & (vis[:, 12] > 0.5)
    el_ok = (vis[:, 13] > 0.4) & (vis[:, 14] > 0.4)
    sw = S["shoulder_w"]
    fh = S["face_h"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        S["_face_c"] = np.nanmean(face[:, :, :2], axis=1) if face.ndim == 3 else np.full((N, 2), np.nan)

    with np.errstate(all="ignore"):
        # lean: head size relative to shoulders (log ratio); + = toward camera
        S["lean"] = np.where(sh_ok, np.log(fh / sw), np.nan)
        # body turn: depth difference of shoulders as an angle; + = left shoulder back
        dz = P[:, 11, 2] - P[:, 12, 2]
        dx = np.abs(P[:, 11, 0] - P[:, 12, 0])
        S["torso_yaw"] = np.where(sh_ok, np.degrees(np.arctan2(dz, dx + 1e-6)), np.nan)

        # ventral fronting: 1.0 = torso + head squared toward camera/interlocutor; drops when "blading" away
        ty_rad = np.radians(np.clip(np.nan_to_num(S["torso_yaw"], nan=0.0), -80, 80))
        hy_rad = np.radians(np.clip(np.nan_to_num(S["head_yaw"], nan=0.0), -80, 80))
        vf = np.cos(ty_rad) * (0.7 + 0.3 * np.cos(hy_rad))
        S["ventral_fronting"] = np.where(sh_ok, np.clip(vf, 0.0, 1.0), np.nan)

        # postural expansion: elbow span relative to shoulders + upright ear-to-shoulder height - crossed penalty
        el_w = np.linalg.norm(P[:, 13, :2] - P[:, 14, :2], axis=1) / sw
        upright = -S["shoulder_raise"]  # larger gap between ears and shoulders = shoulders relaxed & down
        arm_pen = np.nan_to_num(S["arms_crossed"], nan=0.0) * 0.4
        exp_el = np.where(el_ok, np.clip(el_w, 0.7, 2.2), 1.15)
        S["posture_expansion"] = np.where(sh_ok, 0.65 * exp_el + 0.35 * np.clip(upright, 0.1, 1.2) - arm_pen, np.nan)

        # shoulder asymmetry: left minus right shoulder height relative to ears
        ly = (P[:, 7, 1] - P[:, 11, 1]) / sw
        ry = (P[:, 8, 1] - P[:, 12, 1]) / sw
        S["shoulder_asym"] = np.where(sh_ok, -(ly - ry), np.nan)   # + = left shoulder higher
        mid = (P[:, 11, :2] + P[:, 12, :2]) / 2
        S["_shoulder_mid"] = np.where(sh_ok[:, None], mid, np.nan)

    # palms: share of visible hands with palm turned up / toward camera
    H = S["_hands"]
    up = np.full((N, 2), np.nan)
    toward = np.full((N, 2), np.nan)
    for j in range(2):
        n = palm_normal(H[:, j], j)
        ok = ~np.isnan(H[:, j, 0, 0])
        up[ok, j] = -n[ok, 1]          # +1 = palm faces straight up
        toward[ok, j] = -n[ok, 2]      # +1 = palm faces camera
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        S["palm_up"] = np.nanmax(up, 1)
        S["_palm_up_both"] = np.nanmin(up, 1)
        S["palm_toward"] = np.nanmax(toward, 1)

    # hand-to-face distance (closest fingertip/knuckle to face centre, in face heights)
    fc = S["_face_c"]
    dist = np.full((N, 2), np.nan)
    for j in range(2):
        pts = H[:, j, [4, 8, 12, 0, 5, 9], :2]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            dist[:, j] = np.nanmin(np.linalg.norm(pts - fc[:, None], axis=2), axis=1) / fh
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        S["hand_face_dist"] = np.nanmin(dist, 1)
    S["_cut"] = shot_cuts(S, d.get("scene_metrics"))
    return S


def detect_body_events(S: dict, base, z_thr: float = 3.0) -> list[Event]:
    t = S["t"]
    if len(t) < 10:
        return []
    fps = 1.0 / max(1e-6, float(np.median(np.diff(t))))
    cut_zone = near(S["_cut"], t, 0.6)
    ev: list[Event] = []

    # lean in / lean back: sustained head-forward change vs baseline
    z = smooth(base.z("lean", S["lean"]), max(1, int(fps * 0.4)))
    z[cut_zone] = np.nan
    for kind, mask in (("lean_in", z > z_thr), ("lean_back", z < -z_thr)):
        for a, b in runs(np.nan_to_num(mask)):
            if t[b - 1] - t[a] >= 0.5:
                ev.append(Event(kind, float(t[a]), float(t[b - 1]), float(np.nanmax(np.abs(z[a:b])))))

    # micro-recoil: sharp sudden pull-back (lean drops quickly within ~0.35s) = surprise/resistance
    lean_sm = smooth(S["lean"], max(1, int(fps * 0.15)))
    k_rec = max(2, int(fps * 0.35))
    if len(t) > k_rec + 2:
        dlean = np.full(len(t), np.nan)
        dlean[k_rec:] = lean_sm[k_rec:] - lean_sm[:-k_rec]
        dlean[near(S["_cut"], t, 0.7)] = np.nan
        for a, b in runs(np.nan_to_num(dlean) < -0.09):
            dur = t[b - 1] - t[a]
            if 0.1 <= dur <= 0.9:
                ev.append(Event("micro_recoil", float(t[a]), float(t[b - 1]),
                                float(np.nanmax(np.abs(dlean[a:b])) * 10)))

    # body turned away / ventral blading (> 1 s)
    ty = smooth(S["torso_yaw"], max(1, int(fps * 0.4)))
    dev = ty - base.med["torso_yaw"]
    dev[cut_zone] = np.nan
    for a, b in runs(np.nan_to_num(np.abs(dev) > max(15.0, 3 * base.mad["torso_yaw"]))):
        if t[b - 1] - t[a] >= 1.0:
            ev.append(Event("body_turn", float(t[a]), float(t[b - 1]), float(np.nanmax(np.abs(dev[a:b]))),
                            {"direction": "left shoulder back" if np.nanmean(dev[a:b]) > 0 else "right shoulder back"}))

    # postural expansion / collapse vs baseline
    if "posture_expansion" in S and "posture_expansion" in base.med:
        zp = smooth(base.z("posture_expansion", S["posture_expansion"]), max(1, int(fps * 0.5)))
        zp[cut_zone] = np.nan
        for kind, mask in (("posture_expand", zp > z_thr), ("posture_collapse", zp < -z_thr)):
            for a, b in runs(np.nan_to_num(mask)):
                if t[b - 1] - t[a] >= 1.0:
                    ev.append(Event(kind, float(t[a]), float(t[b - 1]), float(np.nanmax(np.abs(zp[a:b])))))

    # posture shift: shoulders move >= 0.25 shoulder widths within ~0.7 s (not a camera cut)
    mid = S["_shoulder_mid"]
    sw = S["shoulder_w"]
    k = max(1, int(fps * 0.7))
    disp = np.full(len(t), np.nan)
    disp[k:] = np.linalg.norm(mid[k:] - mid[:-k], axis=1) / sw[k:]
    disp[near(S["_cut"], t, 0.8)] = np.nan
    i = 0
    while i < len(t):
        if np.nan_to_num(disp[i]) > 0.25:
            j = i
            while j + 1 < len(t) and np.nan_to_num(disp[j + 1]) > 0.15:
                j += 1
            ev.append(Event("posture_shift", float(t[max(0, i - k)]), float(t[j]), float(np.nanmax(disp[i:j + 1]))))
            i = j + int(fps)
        else:
            i += 1

    # one-shoulder shrug: short (0.15-1.2 s) raise of one shoulder only (classic low-commitment cue)
    asym = S["shoulder_asym"] - base.med["shoulder_asym"]
    za = asym / max(base.mad["shoulder_asym"], 0.02)
    za[cut_zone] = np.nan
    for a, b in runs(np.nan_to_num(np.abs(smooth(za, 3)) > z_thr + 1)):
        dur = t[b - 1] - t[a]
        if 0.15 <= dur <= 1.2:
            ev.append(Event("shoulder_shrug_one", float(t[a]), float(t[b - 1]), float(np.nanmax(np.abs(za[a:b]))),
                            {"side": "left" if np.nanmean(asym[a:b]) > 0 else "right"}))

    # both-shoulder shrug
    zs = smooth(base.z("shoulder_raise", S["shoulder_raise"]), 3)
    zs[cut_zone] = np.nan
    for a, b in runs(np.nan_to_num(zs > z_thr)):
        dur = t[b - 1] - t[a]
        if 0.15 <= dur <= 1.2:
            ev.append(Event("shrug", float(t[a]), float(t[b - 1]), float(np.nanmax(zs[a:b]))))

    # sustained empathetic/receptive head tilt (lateral roll 6..22 deg relative to baseline for >= 1 s)
    roll_dev = smooth(S["head_roll"] - base.med["head_roll"], max(1, int(fps * 0.3)))
    roll_dev[cut_zone] = np.nan
    for a, b in runs(np.nan_to_num((np.abs(roll_dev) >= 6.0) & (np.abs(roll_dev) <= 25.0))):
        if t[b - 1] - t[a] >= 1.0:
            ev.append(Event("head_tilt", float(t[a]), float(t[b - 1]), float(np.nanmax(np.abs(roll_dev[a:b]))),
                            {"side": "left" if np.nanmean(roll_dev[a:b]) > 0 else "right"}))

    # palms up (open-hands gesture)
    pu = smooth(S["palm_up"], 3)
    for a, b in runs(np.nan_to_num(pu > 0.6)):
        if t[b - 1] - t[a] >= 0.3:
            both = bool(np.nanmean(np.nan_to_num(S["_palm_up_both"][a:b], nan=-1) > 0.5) > 0.5)
            ev.append(Event("palms_up", float(t[a]), float(t[b - 1]), float(np.nanmax(pu[a:b])), {"both_hands": both}))

    # pacifying neck / collar touch (high-value self-soothing adaptor)
    if "neck_touch" in S:
        for a, b in runs(S["neck_touch"] >= 0.5):
            if t[b - 1] - t[a] >= 0.25:
                ev.append(Event("pacifying_neck", float(t[a]), float(t[b - 1]), 1.0, {"region": "neck/collar"}))

    # chin tuck (pitch down while holding gaze up = guardedness/scrutiny) & chin lift (pitch up + steady gaze = status/assertiveness)
    if "head_pitch" in S and "eye_contact" in S:
        dp = smooth(S["head_pitch"] - base.med["head_pitch"], max(2, int(fps * 0.3)))
        dp[cut_zone] = np.nan
        ec = np.nan_to_num(S["eye_contact"], nan=0.0)
        for a, b in runs(np.nan_to_num(dp < -8.0) & (np.nan_to_num(dp) > -30.0) & (ec >= 0.45)):
            if t[b - 1] - t[a] >= 1.0:
                ev.append(Event("chin_tuck", float(t[a]), float(t[b - 1]), round(float(np.nanmax(np.abs(dp[a:b]))), 1),
                                {"note": "chin lowered while watching interlocutor"}))
        for a, b in runs(np.nan_to_num(dp > 8.0) & (np.nan_to_num(dp) < 28.0) & (ec >= 0.45)):
            if t[b - 1] - t[a] >= 1.0:
                ev.append(Event("chin_lift", float(t[a]), float(t[b - 1]), round(float(np.nanmax(dp[a:b])), 1),
                                {"note": "chin elevated with steady gaze"}))

    # postural freeze (rigidity): both torso & head velocity drop near zero for >= 3.5 s while visible
    # (only flag when the person is NOT completely static for the whole clip)
    if "_shoulder_mid" in S and "head_speed" in S:
        mid = S["_shoulder_mid"]
        sw = S["shoulder_w"]
        sh_vel = np.linalg.norm(np.gradient(mid, axis=0), axis=1) * fps / (sw + 1e-6)
        hs = smooth(S["head_speed"], max(2, int(fps * 0.4)))
        rigid = np.isfinite(sh_vel) & np.isfinite(hs) & (sh_vel < 0.04) & (hs < 4.0) & ~cut_zone
        if 0.0 < float(rigid.mean()) < 0.85:
            for a, b in runs(rigid):
                dur = float(t[b - 1] - t[a])
                if dur >= 3.5:
                    ev.append(Event("postural_freeze", float(t[a]), float(t[b - 1]), round(dur, 1),
                                    {"dur_s": round(dur, 1), "note": "sustained upper-body & head rigidity"}))
    return ev
