"""Stage 2: raw tracks -> per-frame behaviour signals (one number per signal per frame).

All signals are normalised by the person's own size (face height / shoulder width) so the
numbers mean the same thing on a close-up and a wide shot. NaN means "not measurable here".

v2 additions:
- Iris-landmark gaze estimation (468..477) fused with blendshapes + eye_contact & gaze_vel
- Calibrated FACS proxies + optional certified AU override (au_extra from py-feat/libreface)
- Expanded self-soothing/pacifying adaptor detection (neck/collar/suprasternal notch + ear)
- Executive presence kinematics: head_jitter, hand_openness, gesture_box, contempt_asym, jaw_clench
"""
from __future__ import annotations

import warnings

import numpy as np

from .extract import BS

# Face mesh landmark ids (MediaPipe 478-point mesh)
LIP_UP_IN, LIP_LO_IN = 13, 14
MOUTH_L, MOUTH_R = 61, 291
CHIN, FOREHEAD = 152, 10
NOSE_TIP = 1
EYE_L = [362, 385, 387, 263, 373, 380]   # subject's left eye (image right): 362=inner, 263=outer
EYE_R = [33, 160, 158, 133, 153, 144]    # subject's right eye (image left): 33=outer, 133=inner
IRIS_R, IRIS_L = 468, 473                # MediaPipe iris centers (468=image left/subj right, 473=image right/subj left)
EYE_L_VERT = (386, 374)                  # top, bottom lid of subject's left eye
EYE_R_VERT = (159, 145)                  # top, bottom lid of subject's right eye

FACE_REGIONS = {  # landmark sets used to tell which part of the face a hand touches
    "mouth": [0, 17, 61, 291, 13, 14, 78, 308],
    "nose": [1, 4, 5, 195, 98, 327],
    "eyes": [33, 133, 362, 263, 159, 386],
    "chin": [152, 148, 377, 175],
    "cheek": [234, 454, 50, 280, 205, 425],
    "forehead": [10, 109, 338, 151],
    "ear": [127, 234, 93, 356, 454, 323],
}
FINGERTIPS = [4, 8, 12, 16, 20]


def _avg(b, *names):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(np.stack([b[:, BS[n]] for n in names], 1), 1)


def _ear(face, ids):
    p = face[:, ids, :2]
    v = np.linalg.norm(p[:, 1] - p[:, 5], axis=1) + np.linalg.norm(p[:, 2] - p[:, 4], axis=1)
    h = np.linalg.norm(p[:, 0] - p[:, 3], axis=1)
    return v / (2 * h + 1e-6)


def iris_gaze(face: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Estimate normalized horizontal & vertical iris offset (-1..1) from landmarks 468 & 473.
    +x = subject's left (image right), +y = up."""
    N = len(face)
    if face.ndim != 3 or face.shape[1] < 478:
        nan = np.full(N, np.nan, np.float32)
        return nan, nan
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        # Subject's left eye (image right): inner=362 (smaller x), outer=263 (larger x)
        l_in, l_out = face[:, 362, :2], face[:, 263, :2]
        l_top, l_bot = face[:, EYE_L_VERT[0], :2], face[:, EYE_L_VERT[1], :2]
        l_iris = face[:, IRIS_L, :2]
        l_mid = 0.5 * (l_in + l_out)
        l_w = np.linalg.norm(l_out - l_in, axis=1) + 1e-6
        l_h = np.linalg.norm(l_bot - l_top, axis=1) + 1e-6
        lx = (l_iris[:, 0] - l_mid[:, 0]) / (0.35 * l_w)
        ly = -(l_iris[:, 1] - 0.5 * (l_top[:, 1] + l_bot[:, 1])) / (0.45 * l_h)

        # Subject's right eye (image left): outer=33 (smaller x), inner=133 (larger x)
        r_out, r_in = face[:, 33, :2], face[:, 133, :2]
        r_top, r_bot = face[:, EYE_R_VERT[0], :2], face[:, EYE_R_VERT[1], :2]
        r_iris = face[:, IRIS_R, :2]
        r_mid = 0.5 * (r_in + r_out)
        r_w = np.linalg.norm(r_in - r_out, axis=1) + 1e-6
        r_h = np.linalg.norm(r_bot - r_top, axis=1) + 1e-6
        rx = (r_iris[:, 0] - r_mid[:, 0]) / (0.35 * r_w)
        ry = -(r_iris[:, 1] - 0.5 * (r_top[:, 1] + r_bot[:, 1])) / (0.45 * r_h)

        ix = np.clip(np.nanmean(np.stack([lx, rx], 1), 1), -1.5, 1.5)
        iy = np.clip(np.nanmean(np.stack([ly, ry], 1), 1), -1.5, 1.5)
    return ix, iy


def head_angles(mat: np.ndarray) -> np.ndarray:
    """Yaw, pitch, roll in degrees from MediaPipe's facial transformation matrices (N,4,4).
    yaw > 0 = subject turns to their left, pitch > 0 = head up."""
    R = mat[:, :3, :3]
    sy = np.sqrt(R[:, 0, 0] ** 2 + R[:, 1, 0] ** 2)
    pitch = np.degrees(np.arctan2(R[:, 2, 1], R[:, 2, 2]))
    yaw = np.degrees(np.arctan2(-R[:, 2, 0], sy))
    roll = np.degrees(np.arctan2(R[:, 1, 0], R[:, 0, 0]))
    return np.stack([yaw, pitch, roll], 1)


def drop_phantom_hands(d: dict) -> int:
    """Remove hand detections that are really the face itself.

    On low-res / broadcast footage the palm detector sometimes fires on a face (skin blob with
    nose/mouth "knuckles"), which fakes face-touch and self-soothing events. A detection is a
    phantom when (almost all of its 21 landmarks sit inside the face box, or it is a tiny blob
    next to the face such as an ear) AND no pose wrist is near it (a real hand on the face has a wrist/forearm below or beside the face).
    Modifies d["hands"] in place (idempotent); returns how many detections were dropped.
    """
    if d.get("_phantom_hands_checked"):
        return 0
    hands, face, pose = d["hands"], d["face"], d.get("pose")
    dropped = 0
    for i in range(len(hands)):
        f = face[i]
        if np.isnan(f[0, 0]):
            continue
        x0, y0 = np.nanmin(f[:, 0]), np.nanmin(f[:, 1])
        x1, y1 = np.nanmax(f[:, 0]), np.nanmax(f[:, 1])
        fh = max(1.0, y1 - y0)
        mx, my = 0.05 * (x1 - x0), 0.05 * fh
        for j in range(hands.shape[1]):
            h = hands[i, j]
            if np.isnan(h[0, 0]):
                continue
            inside = ((h[:, 0] >= x0 - mx) & (h[:, 0] <= x1 + mx) & (h[:, 1] >= y0 - my) & (h[:, 1] <= y1 + my)).mean()
            # an ear, collar or hair blob: far too small for a real hand at this face size
            span = max(np.ptp(h[:, 0]), np.ptp(h[:, 1]))
            near = np.linalg.norm(h[:, :2].mean(0) - [(x0 + x1) / 2, (y0 + y1) / 2]) < 1.0 * fh
            if inside < 0.85 and not (near and span < 0.45 * fh):
                continue
            wrist_near = False
            if pose is not None:
                for wi in (15, 16):
                    w = pose[i, wi]
                    if not np.isnan(w[0]) and w[3] > 0.3 and np.linalg.norm(h[0, :2] - w[:2]) < 0.8 * fh:
                        wrist_near = True
            if not wrist_near:
                hands[i, j] = np.nan
                dropped += 1
    d["_phantom_hands_checked"] = True
    d["_phantom_hands_dropped"] = dropped
    return dropped


def assign_hand_sides(d: dict) -> np.ndarray:
    """Return hands as (N,2,21,3) with index 0 = subject's left hand, 1 = right, using pose wrists
    (more reliable than the handedness classifier on non-selfie footage)."""
    hands, pose, side = d["hands"], d["pose"], d["hand_side"]
    out = np.full_like(hands, np.nan)
    for i in range(len(hands)):
        lw, rw = pose[i, 15, :2], pose[i, 16, :2]
        for j in range(2):
            h = hands[i, j]
            if np.isnan(h[0, 0]):
                continue
            s = int(side[i, j])
            if not np.isnan(lw[0]) and not np.isnan(rw[0]):
                dl, dr = np.linalg.norm(h[0, :2] - lw), np.linalg.norm(h[0, :2] - rw)
                s = 0 if dl < dr else 1
            if s not in (0, 1):
                s = j
            if np.isnan(out[i, s, 0, 0]):
                out[i, s] = h
            else:
                out[i, 1 - s] = h
    return out


def _apply_optional_certified_aus(d: dict, S: dict) -> None:
    """If extract.py saved certified AU predictions (py-feat / libreface), blend/expose them."""
    if "au_extra" not in d or "au_extra_names" not in d:
        return
    vals = d["au_extra"]
    names = [str(n).upper() for n in d["au_extra_names"]]
    amap = {n: vals[:, i] for i, n in enumerate(names)}
    # Blend certified FACS AU intensities (scaled 0..1) where available
    mapping = {
        "AU01": "brow_inner", "AU1": "brow_inner",
        "AU04": "brow_furrow", "AU4": "brow_furrow",
        "AU06": "cheek_raise", "AU6": "cheek_raise",
        "AU09": "nose_wrinkle", "AU9": "nose_wrinkle",
        "AU12": "smile", "AU15": "lip_corner_down",
        "AU17": "chin_raise", "AU20": "lip_stretch",
        "AU24": "lip_press",
    }
    used = []
    for au_key, sig_name in mapping.items():
        if au_key in amap and sig_name in S:
            v = amap[au_key].astype(float)
            if np.nanmax(v) > 1.5:
                v = np.clip(v / 5.0, 0.0, 1.0)
            S[sig_name] = 0.7 * v + 0.3 * np.nan_to_num(S[sig_name], nan=0.0)
            used.append(au_key)
    if used:
        S["_au_backend"] = "certified"


def compute(d: dict) -> dict:
    """Return dict of name -> (N,) float array, plus helper arrays."""
    t = d["t"]
    N = len(t)
    face, b = d["face"], d["blend"]
    fpx = d["face_px"]
    dt = np.gradient(t) if N > 1 else np.ones(N)
    dt = np.where(np.abs(dt) < 1e-6, 1.0 / 30.0, dt)
    S: dict[str, np.ndarray] = {"t": t}

    # --- data quality ---
    S["face_px"] = fpx
    S["face_present"] = (d["face_present"] > 0).astype(float)
    if "n_faces_frame" in d:
        S["n_faces_frame"] = d["n_faces_frame"].astype(float)
    if "people_tracks" in d:
        S["_people_tracks"] = d["people_tracks"]
        S["_people_ids"] = d.get("people_ids", np.array([0]))
    if "face_rgb" in d:
        S["_face_rgb"] = d["face_rgb"]
    if "face_lab_a" in d:
        S["face_redness"] = d["face_lab_a"].astype(float)
    if "bg_luma" in d:
        S["_bg_luma"] = d["bg_luma"].astype(float)

    # --- head & steadiness ---
    ang = head_angles(d["mat"])
    S["head_yaw"], S["head_pitch"], S["head_roll"] = ang[:, 0], ang[:, 1], ang[:, 2]
    # High-frequency head jitter (angular velocity magnitude in deg/s)
    dyaw = np.gradient(S["head_yaw"]) / dt
    dpitch = np.gradient(S["head_pitch"]) / dt
    droll = np.gradient(S["head_roll"]) / dt
    S["head_speed"] = np.sqrt(dyaw ** 2 + dpitch ** 2 + droll ** 2)
    # Jitter = deviation from slow smoothed head trajectory (distinguishes smooth turn from nervous bobbing)
    win_j = max(3, int(round(0.35 / float(np.median(dt)))))
    k_j = np.ones(win_j) / win_j
    def _hi_pass(arr):
        ok = ~np.isnan(arr)
        if ok.sum() < win_j:
            return np.full_like(arr, np.nan)
        fill = np.interp(np.arange(N), np.where(ok)[0], arr[ok])
        low = np.convolve(np.pad(fill, (win_j // 2, win_j - 1 - win_j // 2), mode="edge"), k_j, mode="valid")
        out = np.abs(fill - low)
        out[~ok] = np.nan
        return out
    S["head_jitter"] = np.hypot(_hi_pass(S["head_yaw"]), _hi_pass(S["head_pitch"]))

    # --- eyes & iris gaze ---
    S["blink"] = _avg(b, "eyeBlinkLeft", "eyeBlinkRight")
    S["ear"] = (_ear(face, EYE_L) + _ear(face, EYE_R)) / 2
    gx_bs = (b[:, BS["eyeLookOutLeft"]] + b[:, BS["eyeLookInRight"]]
             - b[:, BS["eyeLookInLeft"]] - b[:, BS["eyeLookOutRight"]]) / 2
    gy_bs = _avg(b, "eyeLookUpLeft", "eyeLookUpRight") - _avg(b, "eyeLookDownLeft", "eyeLookDownRight")
    ix, iy = iris_gaze(face)
    S["iris_x"], S["iris_y"] = ix, iy
    # Fuse iris geometry (stronger on clear faces) with blendshapes
    use_iris = np.isfinite(ix) & np.isfinite(iy) & (np.nan_to_num(fpx) >= 85)
    S["gaze_x"] = np.where(use_iris, 0.55 * np.clip(ix, -1, 1) + 0.45 * gx_bs, gx_bs)
    S["gaze_y"] = np.where(use_iris, 0.50 * np.clip(iy, -1, 1) + 0.50 * gy_bs, gy_bs)
    # Absolute gaze angle relative to camera/lens (degrees) -> eye_contact (0..1)
    gaze_deg_x = S["gaze_x"] * 28.0 + S["head_yaw"]
    gaze_deg_y = S["gaze_y"] * 22.0 + S["head_pitch"]
    S["gaze_cam_deg"] = np.hypot(gaze_deg_x, gaze_deg_y)
    S["eye_contact"] = np.clip(1.0 - (S["gaze_cam_deg"] - 8.0) / 18.0, 0.0, 1.0)
    S["gaze_vel"] = np.hypot(np.gradient(gaze_deg_x) / dt, np.gradient(gaze_deg_y) / dt)
    S["eye_wide"] = _avg(b, "eyeWideLeft", "eyeWideRight")
    S["eye_squint"] = _avg(b, "eyeSquintLeft", "eyeSquintRight")

    # --- calibrated expressions (blendshape groups mapped to FACS action units) ---
    S["smile"] = _avg(b, "mouthSmileLeft", "mouthSmileRight")                       # AU12
    # AU6: MediaPipe cheekSquint is under-scaled; fuse with eyeSquint
    S["cheek_raise"] = np.fmax(_avg(b, "cheekSquintLeft", "cheekSquintRight") * 1.4,
                               _avg(b, "eyeSquintLeft", "eyeSquintRight"))
    S["duchenne"] = np.sqrt(np.clip(S["smile"], 0, 1) * np.clip(S["cheek_raise"], 0, 1))
    S["smile_asym"] = np.abs(b[:, BS["mouthSmileLeft"]] - b[:, BS["mouthSmileRight"]])
    # AU14 unilateral dimpler + unilateral smile = contempt / skepticism / ambivalence marker
    dimple_asym = np.abs(b[:, BS["mouthDimpleLeft"]] - b[:, BS["mouthDimpleRight"]])
    S["contempt_asym"] = np.clip(0.65 * S["smile_asym"] + 0.85 * dimple_asym, 0, 1)

    outer_up = _avg(b, "browOuterUpLeft", "browOuterUpRight")
    S["brow_raise"] = (b[:, BS["browInnerUp"]] + outer_up) / 2                      # AU1+2
    # AU1 alone (inner up, outer not) = worry/sadness brow; subtract a fraction of brow_raise to reduce speech emphasis noise
    S["brow_inner"] = np.clip(b[:, BS["browInnerUp"]] - 1.15 * outer_up, 0, 1)
    S["brow_furrow"] = _avg(b, "browDownLeft", "browDownRight")                     # AU4
    S["lip_press"] = (_avg(b, "mouthPressLeft", "mouthPressRight") +
                      _avg(b, "mouthRollLower", "mouthRollUpper")) / 2              # AU24/28
    S["lip_suck"] = _avg(b, "mouthRollLower", "mouthRollUpper")                     # AU28 inward roll
    S["lip_corner_down"] = _avg(b, "mouthFrownLeft", "mouthFrownRight")             # AU15
    S["chin_raise"] = b[:, BS["mouthShrugLower"]]                                   # AU17
    S["nose_wrinkle"] = _avg(b, "noseSneerLeft", "noseSneerRight")                  # AU9
    S["lip_stretch"] = _avg(b, "mouthStretchLeft", "mouthStretchRight")             # AU20
    S["jaw_open"] = b[:, BS["jawOpen"]]
    # Jaw clench proxy: mouth closed + lip press + chin tension + low jawOpen
    S["jaw_clench"] = np.clip(
        (1.0 - S["jaw_open"] * 2.5) * (0.5 * S["lip_press"] + 0.5 * S["chin_raise"]) * 1.4, 0, 1
    )

    _apply_optional_certified_aus(d, S)

    # --- mouth geometry (for lips module) ---
    fh = np.linalg.norm(face[:, CHIN, :2] - face[:, FOREHEAD, :2], axis=1)
    S["face_h"] = fh
    S["mouth_gap"] = np.linalg.norm(face[:, LIP_UP_IN, :2] - face[:, LIP_LO_IN, :2], axis=1) / fh
    S["mouth_width"] = np.linalg.norm(face[:, MOUTH_L, :2] - face[:, MOUTH_R, :2], axis=1) / fh

    # --- body (pose) ---
    P = d["pose"]
    vis = P[:, :, 3]
    sh_w = np.linalg.norm(P[:, 11, :2] - P[:, 12, :2], axis=1)
    sh_ok = (vis[:, 11] > 0.5) & (vis[:, 12] > 0.5)
    sh_w = np.where(sh_ok, sh_w, np.nan)
    S["shoulder_w"] = sh_w
    sh_y = (P[:, 11, 1] + P[:, 12, 1]) / 2
    ear_y = (P[:, 7, 1] + P[:, 8, 1]) / 2
    S["shoulder_raise"] = -((sh_y - ear_y) / sh_w)        # higher value = shoulders closer to ears
    wr_ok = (vis[:, 15] > 0.5) & (vis[:, 16] > 0.5)
    lw, rw = P[:, 15, :2], P[:, 16, :2]
    mid_x = (P[:, 11, 0] + P[:, 12, 0]) / 2
    chest = (lw[:, 1] > sh_y) & (rw[:, 1] > sh_y) & (lw[:, 1] < sh_y + 1.6 * sh_w) & (rw[:, 1] < sh_y + 1.6 * sh_w)
    crossed = (lw[:, 0] < rw[:, 0] - 0.1 * sh_w) & chest & wr_ok & sh_ok
    near_mid = (np.abs(lw[:, 0] - mid_x) < sh_w) & (np.abs(rw[:, 0] - mid_x) < sh_w)
    S["arms_crossed"] = np.where(wr_ok & sh_ok, (crossed & near_mid).astype(float), np.nan)

    # --- hands ---
    H = assign_hand_sides(d)
    S["_hands"] = H
    hand_vis = ~np.isnan(H[:, :, 0, 0])
    S["hands_visible"] = hand_vis.sum(1).astype(float)
    scale = np.where(np.isnan(sh_w), fh * 1.6, sh_w)
    for j, nm in ((0, "l"), (1, "r")):
        wrist = H[:, j, 0, :2]
        v = np.linalg.norm(np.gradient(wrist, axis=0), axis=1) / dt / scale
        S[f"hand_{nm}_speed"] = v
        tips = H[:, j, FINGERTIPS, :2]
        rel = tips - wrist[:, None]
        fv = np.linalg.norm(np.gradient(rel, axis=0), axis=2).mean(1) / dt / scale
        S[f"finger_{nm}_speed"] = fv
    S["gesture_energy"] = np.nansum(np.stack([S["hand_l_speed"], S["hand_r_speed"]], 1), 1)
    S["gesture_energy"][~hand_vis.any(1)] = np.nan

    # Hand openness (0 = clenched fist, 1 = open fingers) & authoritative gesture box (waist-to-chest truth plane)
    open_arr = np.full((N, 2), np.nan)
    in_box = np.full((N, 2), np.nan)
    for j in range(2):
        h = H[:, j]
        hs = np.linalg.norm(h[:, 0, :2] - h[:, 9, :2], axis=1)
        tips4 = h[:, [8, 12, 16, 20], :2]
        dd = np.linalg.norm(tips4 - h[:, None, 0, :2], axis=2).mean(1) / (hs + 1e-6)
        open_arr[:, j] = np.where(hand_vis[:, j], np.clip((dd - 1.0) / 1.0, 0, 1), np.nan)
        wx, wy = h[:, 0, 0], h[:, 0, 1]
        box_ok = (hand_vis[:, j] & sh_ok &
                  (wy > sh_y - 0.15 * sh_w) & (wy < sh_y + 1.55 * sh_w) &
                  (np.abs(wx - mid_x) < 1.25 * sh_w))
        in_box[:, j] = np.where(hand_vis[:, j] & sh_ok, box_ok.astype(float), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        S["hand_openness"] = np.nanmean(open_arr, 1)
        S["gesture_box"] = np.nanmean(in_box, 1)

    # fidget = fingers moving while the wrist stays put
    fid = []
    for j, nm in ((0, "l"), (1, "r")):
        f, w = S[f"finger_{nm}_speed"], S[f"hand_{nm}_speed"]
        steady = np.zeros(N, bool)
        m = np.concatenate([[False], hand_vis[:, j], [False]]).astype(int)
        st, en = np.where(np.diff(m) == 1)[0], np.where(np.diff(m) == -1)[0]
        for a_, b_ in zip(st, en):
            if t[b_ - 1] - t[a_] >= 0.5:
                steady[a_ + 2:b_ - 2] = True
        fid.append(np.where((w < 0.6) & steady, np.clip(f, 0, 5), 0.0))
    S["fidget"] = np.nanmax(np.stack(fid, 1), 1)

    # --- self-touch (hand to face + pacifying neck/collar/suprasternal notch) ---
    touch = np.zeros(N)
    neck_touch = np.zeros(N)
    region = np.array([""] * N, dtype=object)
    have_face = d["face_present"] > 0
    for i in range(N):
        if not have_face[i] or not hand_vis[i].any():
            continue
        best, breg = 9.0, ""
        # Compute dynamic neck/collar anchor between chin and shoulder midpoint
        neck_pt = None
        if sh_ok[i] and np.isfinite(face[i, CHIN, 0]):
            sh_mid = 0.5 * (P[i, 11, :2] + P[i, 12, :2])
            neck_pt = np.stack([
                0.5 * (face[i, CHIN, :2] + sh_mid),
                sh_mid,
            ], axis=0)
        for j in range(2):
            if not hand_vis[i, j]:
                continue
            pts = H[i, j, FINGERTIPS + [0, 5, 9], :2]
            for reg, ids in FACE_REGIONS.items():
                rp = face[i, ids, :2]
                dd = np.min(np.linalg.norm(pts[:, None] - rp[None], axis=2)) / fh[i]
                if dd < best:
                    best, breg = dd, reg
            if neck_pt is not None:
                nd = np.min(np.linalg.norm(pts[:, None] - neck_pt[None], axis=2)) / fh[i]
                if nd < 0.28:
                    neck_touch[i] = 1.0
                if nd < best and nd < 0.22:
                    best, breg = nd, "neck"
        if best < 0.14 or (breg == "neck" and best < 0.22):
            touch[i], region[i] = 1.0, breg
        elif best < 0.26:
            touch[i] = 0.5 * (0.26 - best) / 0.12
    S["face_touch"] = touch
    S["neck_touch"] = neck_touch
    S["_touch_region"] = region

    # --- phone ---
    ph = d["phone"].copy()
    last = np.full(5, np.nan)
    age = 99
    for i in range(N):
        if not np.isnan(ph[i, 0]):
            last, age = ph[i].copy(), 0
        else:
            age += 1
            if age <= 6:
                ph[i] = last
    S["_phone"] = ph
    if "phone_flow" in d:
        S["_phone_flow"] = d["phone_flow"]
    S["phone_visible"] = (~np.isnan(ph[:, 0])).astype(float)
    return S


SIGNAL_INFO = {
    "blink": ("Blink", "eyelid closure 0..1 (blendshape)", "0-1"),
    "ear": ("Eye openness (EAR)", "geometric eye aspect ratio", "ratio"),
    "gaze_x": ("Gaze left/right", "iris+blendshape eye direction, + = subject's left", "-1..1"),
    "gaze_y": ("Gaze up/down", "iris+blendshape eye direction, + = up", "-1..1"),
    "eye_contact": ("Eye contact", "alignment of head+iris gaze toward camera/interlocutor", "0-1"),
    "gaze_vel": ("Gaze speed", "angular gaze velocity (eye darts / saccades)", "deg/s"),
    "head_yaw": ("Head turn", "degrees, + = subject's left", "deg"),
    "head_pitch": ("Head tilt up/down", "degrees, + = up", "deg"),
    "head_roll": ("Head lean / tilt", "degrees", "deg"),
    "head_jitter": ("Head micro-jitter", "high-frequency head instability vs calm stillness", "deg"),
    "smile": ("Smile (AU12)", "lip corners pulled up", "0-1"),
    "duchenne": ("Eye-smile (AU6+12)", "smile together with cheek raise", "0-1"),
    "smile_asym": ("One-sided smile", "left-right smile difference", "0-1"),
    "contempt_asym": ("Unilateral smirk (AU14)", "one-sided lip dimple/pull: skepticism or ambivalence", "0-1"),
    "brow_raise": ("Brow raise (AU1+2)", "surprise, emphasis, eyebrow flash", "0-1"),
    "brow_inner": ("Inner brow up (AU1)", "worry/sadness marker", "0-1"),
    "brow_furrow": ("Brow furrow (AU4)", "effort, concentration, displeasure", "0-1"),
    "lip_press": ("Lip press (AU24/28)", "lips pressed or rolled in: holding back", "0-1"),
    "lip_suck": ("Lip roll/suck (AU28)", "lips pulled inward: restraint or stress", "0-1"),
    "lip_corner_down": ("Lip corners down (AU15)", "sadness/disapproval marker", "0-1"),
    "chin_raise": ("Chin raise (AU17)", "doubt, pout", "0-1"),
    "nose_wrinkle": ("Nose wrinkle (AU9)", "disgust marker", "0-1"),
    "lip_stretch": ("Lip stretch (AU20)", "tension/fear marker", "0-1"),
    "jaw_open": ("Jaw open", "speech/surprise", "0-1"),
    "jaw_clench": ("Jaw tension", "pressed closed jaw tension while silent", "0-1"),
    "eye_wide": ("Eyes widen (AU5)", "alertness, surprise", "0-1"),
    "eye_squint": ("Eye squint (AU7)", "scrutiny, doubt", "0-1"),
    "face_touch": ("Self-touch", "1 = hand on face or neck", "0-1"),
    "neck_touch": ("Neck/collar touch", "pacifying self-soothing touch to neck/throat", "0/1"),
    "arms_crossed": ("Arms crossed", "1 = crossed", "0/1"),
    "gesture_energy": ("Hand movement", "wrist speed, shoulder-widths per s", "sw/s"),
    "hand_openness": ("Hand openness", "1 = open palm, 0 = clenched fist", "0-1"),
    "gesture_box": ("Gesture box", "hands inside authoritative waist-to-chest zone", "0-1"),
    "fidget": ("Finger fidget", "finger motion while wrist is still", "sw/s"),
    "shoulder_raise": ("Shoulders up", "ear-shoulder gap (higher = raised)", "rel"),
    "lean": ("Lean toward camera", "log(face height / shoulder width); + = head forward", "log"),
    "torso_yaw": ("Body turn", "shoulder depth difference as an angle", "deg"),
    "ventral_fronting": ("Ventral fronting", "torso + head squared toward interlocutor (1=open, 0=bladed)", "0-1"),
    "posture_expansion": ("Postural expansion", "elbow/shoulder openness and upright alignment", "rel"),
    "shoulder_asym": ("Shoulder tilt", "left minus right shoulder height, + = left higher", "sw"),
    "palm_up": ("Palm up", "+1 = a palm faces straight up", "-1..1"),
    "palm_toward": ("Palm to camera", "+1 = a palm faces the camera", "-1..1"),
    "hand_face_dist": ("Hand-face distance", "closest hand point to face centre", "face heights"),
    "pitch_hz": ("Voice pitch", "fundamental frequency while the subject talks", "Hz"),
    "voice_db": ("Voice loudness", "frame level while the subject talks", "dBFS"),
    "voice_hnr": ("Voice clarity (HNR)", "harmonics-to-noise ratio (lower = breathy/strained)", "dB"),
    "face_redness": ("Facial flushing (a*)", "CIELAB redness on cheeks/forehead", "a*"),
    "breath_signal": ("Breathing wave", "bandpass chest/shoulder oscillation (0.12-0.5 Hz)", "rel"),
}
