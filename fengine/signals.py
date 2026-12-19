"""Stage 2: raw tracks -> per-frame behaviour signals (one number per signal per frame).

All signals are normalised by the person's own size (face height / shoulder width) so the
numbers mean the same thing on a close-up and a wide shot. NaN means "not measurable here".
"""
from __future__ import annotations

import numpy as np

from .extract import BS

# Face mesh landmark ids
LIP_UP_IN, LIP_LO_IN = 13, 14
MOUTH_L, MOUTH_R = 61, 291
CHIN, FOREHEAD = 152, 10
NOSE_TIP = 1
EYE_L = [362, 385, 387, 263, 373, 380]   # subject's left eye (image right)
EYE_R = [33, 160, 158, 133, 153, 144]
FACE_REGIONS = {  # landmark sets used to tell which part of the face a hand touches
    "mouth": [0, 17, 61, 291, 13, 14, 78, 308],
    "nose": [1, 4, 5, 195, 98, 327],
    "eyes": [33, 133, 362, 263, 159, 386],
    "chin": [152, 148, 377, 175],
    "cheek": [234, 454, 50, 280, 205, 425],
    "forehead": [10, 109, 338, 151],
}
FINGERTIPS = [4, 8, 12, 16, 20]


def _avg(b, *names):
    return np.nanmean(np.stack([b[:, BS[n]] for n in names], 1), 1)


def _ear(face, ids):
    p = face[:, ids, :2]
    v = np.linalg.norm(p[:, 1] - p[:, 5], axis=1) + np.linalg.norm(p[:, 2] - p[:, 4], axis=1)
    h = np.linalg.norm(p[:, 0] - p[:, 3], axis=1)
    return v / (2 * h + 1e-6)


def head_angles(mat: np.ndarray) -> np.ndarray:
    """Yaw, pitch, roll in degrees from MediaPipe's facial transformation matrices (N,4,4).
    yaw > 0 = subject turns to their left, pitch > 0 = head up."""
    R = mat[:, :3, :3]
    sy = np.sqrt(R[:, 0, 0] ** 2 + R[:, 1, 0] ** 2)
    pitch = np.degrees(np.arctan2(R[:, 2, 1], R[:, 2, 2]))
    yaw = np.degrees(np.arctan2(-R[:, 2, 0], sy))
    roll = np.degrees(np.arctan2(R[:, 1, 0], R[:, 0, 0]))
    return np.stack([yaw, pitch, roll], 1)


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
            if np.isnan(out[i, s, 0, 0]):
                out[i, s] = h
            else:
                out[i, 1 - s] = h
    return out


def compute(d: dict) -> dict:
    """Return dict of name -> (N,) float array, plus a few helper arrays."""
    t = d["t"]
    N = len(t)
    face, b = d["face"], d["blend"]
    fpx = d["face_px"]
    S: dict[str, np.ndarray] = {"t": t}

    # --- data quality ---
    S["face_px"] = fpx
    S["face_present"] = (d["face_present"] > 0).astype(float)

    # --- head ---
    ang = head_angles(d["mat"])
    S["head_yaw"], S["head_pitch"], S["head_roll"] = ang[:, 0], ang[:, 1], ang[:, 2]

    # --- eyes ---
    S["blink"] = _avg(b, "eyeBlinkLeft", "eyeBlinkRight")
    S["ear"] = (_ear(face, EYE_L) + _ear(face, EYE_R)) / 2
    gx = (b[:, BS["eyeLookOutLeft"]] + b[:, BS["eyeLookInRight"]]
          - b[:, BS["eyeLookInLeft"]] - b[:, BS["eyeLookOutRight"]]) / 2
    gy = _avg(b, "eyeLookUpLeft", "eyeLookUpRight") - _avg(b, "eyeLookDownLeft", "eyeLookDownRight")
    S["gaze_x"], S["gaze_y"] = gx, gy
    S["eye_wide"] = _avg(b, "eyeWideLeft", "eyeWideRight")
    S["eye_squint"] = _avg(b, "eyeSquintLeft", "eyeSquintRight")

    # --- expressions (blendshape groups that map to FACS action units) ---
    S["smile"] = _avg(b, "mouthSmileLeft", "mouthSmileRight")                       # AU12
    # AU6: MediaPipe's cheekSquint stays near 0 in practice; eyeSquint tracks the cheek raise better
    S["cheek_raise"] = np.fmax(_avg(b, "cheekSquintLeft", "cheekSquintRight"), _avg(b, "eyeSquintLeft", "eyeSquintRight"))
    S["duchenne"] = np.sqrt(np.clip(S["smile"], 0, 1) * np.clip(S["cheek_raise"], 0, 1))
    S["smile_asym"] = np.abs(b[:, BS["mouthSmileLeft"]] - b[:, BS["mouthSmileRight"]])
    S["brow_raise"] = (b[:, BS["browInnerUp"]] + _avg(b, "browOuterUpLeft", "browOuterUpRight")) / 2  # AU1+2
    # AU1 alone (inner up, outer not) = the "worry" brow; plain brow raise is mostly speech emphasis
    S["brow_inner"] = np.clip(b[:, BS["browInnerUp"]] - _avg(b, "browOuterUpLeft", "browOuterUpRight"), 0, 1)
    S["brow_furrow"] = _avg(b, "browDownLeft", "browDownRight")                     # AU4
    S["lip_press"] = (_avg(b, "mouthPressLeft", "mouthPressRight") +
                      _avg(b, "mouthRollLower", "mouthRollUpper")) / 2               # AU24/28
    S["lip_corner_down"] = _avg(b, "mouthFrownLeft", "mouthFrownRight")             # AU15
    S["chin_raise"] = b[:, BS["mouthShrugLower"]]                                    # AU17
    S["nose_wrinkle"] = _avg(b, "noseSneerLeft", "noseSneerRight")                  # AU9
    S["lip_stretch"] = _avg(b, "mouthStretchLeft", "mouthStretchRight")             # AU20 (fear/tension)
    S["jaw_open"] = b[:, BS["jawOpen"]]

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
    # subject's left wrist normally sits on the image right of the right wrist; crossed = reversed
    crossed = (lw[:, 0] < rw[:, 0] - 0.1 * sh_w) & chest & wr_ok & sh_ok
    near_mid = (np.abs(lw[:, 0] - mid_x) < sh_w) & (np.abs(rw[:, 0] - mid_x) < sh_w)
    S["arms_crossed"] = np.where(wr_ok & sh_ok, (crossed & near_mid).astype(float), np.nan)

    # --- hands ---
    H = assign_hand_sides(d)
    S["_hands"] = H
    hand_vis = ~np.isnan(H[:, :, 0, 0])
    S["hands_visible"] = hand_vis.sum(1).astype(float)
    scale = np.where(np.isnan(sh_w), fh * 1.6, sh_w)
    dt = np.gradient(t) if N > 1 else np.ones(N)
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
    # fidget = fingers moving while the wrist stays put
    fid = []
    for j, nm in ((0, "l"), (1, "r")):
        f, w = S[f"finger_{nm}_speed"], S[f"hand_{nm}_speed"]
        # only count hands tracked steadily (>= 0.5 s), flickering detections fake finger motion
        steady = np.zeros(N, bool)
        m = np.concatenate([[False], hand_vis[:, j], [False]]).astype(int)
        st, en = np.where(np.diff(m) == 1)[0], np.where(np.diff(m) == -1)[0]
        for a_, b_ in zip(st, en):
            if t[b_ - 1] - t[a_] >= 0.5:
                steady[a_ + 2:b_ - 2] = True
        fid.append(np.where((w < 0.6) & steady, np.clip(f, 0, 5), 0.0))
    S["fidget"] = np.nanmax(np.stack(fid, 1), 1)

    # --- self-touch (hand to face) ---
    touch = np.zeros(N)
    region = np.array([""] * N, dtype=object)
    have_face = d["face_present"] > 0
    for i in range(N):
        if not have_face[i] or not hand_vis[i].any():
            continue
        best, breg = 9.0, ""
        for j in range(2):
            if not hand_vis[i, j]:
                continue
            pts = H[i, j, FINGERTIPS + [0, 5, 9], :2]
            for reg, ids in FACE_REGIONS.items():
                rp = face[i, ids, :2]
                dd = np.min(np.linalg.norm(pts[:, None] - rp[None], axis=2)) / fh[i]
                if dd < best:
                    best, breg = dd, reg
        if best < 0.12:
            touch[i], region[i] = 1.0, breg
        elif best < 0.25:
            touch[i] = 0.5 * (0.25 - best) / 0.13
    S["face_touch"] = touch
    S["_touch_region"] = region

    # --- phone ---
    ph = d["phone"].copy()
    # hold phone boxes between detector runs (detector runs every few frames)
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
    # name: (label, what it measures, unit/scale)
    "blink": ("Blink", "eyelid closure 0..1 (blendshape)", "0-1"),
    "gaze_x": ("Gaze left/right", "eye direction, + = subject's left", "-1..1"),
    "gaze_y": ("Gaze up/down", "eye direction, + = up", "-1..1"),
    "head_yaw": ("Head turn", "degrees, + = subject's left", "deg"),
    "head_pitch": ("Head tilt up/down", "degrees, + = up", "deg"),
    "head_roll": ("Head lean", "degrees", "deg"),
    "smile": ("Smile (AU12)", "lip corners pulled up", "0-1"),
    "duchenne": ("Eye-smile (AU6+12)", "smile together with cheek raise", "0-1"),
    "smile_asym": ("One-sided smile", "left-right smile difference", "0-1"),
    "brow_raise": ("Brow raise (AU1+2)", "surprise, emphasis, questions", "0-1"),
    "brow_inner": ("Inner brow up (AU1)", "worry/sadness marker", "0-1"),
    "brow_furrow": ("Brow furrow (AU4)", "effort, concentration, displeasure", "0-1"),
    "lip_press": ("Lip press (AU24/28)", "lips pressed or rolled in: holding back", "0-1"),
    "lip_corner_down": ("Lip corners down (AU15)", "sadness/disapproval marker", "0-1"),
    "chin_raise": ("Chin raise (AU17)", "doubt, pout", "0-1"),
    "nose_wrinkle": ("Nose wrinkle (AU9)", "disgust marker", "0-1"),
    "lip_stretch": ("Lip stretch (AU20)", "tension/fear marker", "0-1"),
    "eye_wide": ("Eyes widen (AU5)", "alertness, surprise", "0-1"),
    "eye_squint": ("Eye squint (AU7)", "scrutiny, doubt", "0-1"),
    "jaw_open": ("Jaw open", "speech/surprise", "0-1"),
    "face_touch": ("Hand to face", "1 = hand on/at face", "0-1"),
    "arms_crossed": ("Arms crossed", "1 = crossed", "0/1"),
    "gesture_energy": ("Hand movement", "wrist speed, shoulder-widths per s", "sw/s"),
    "fidget": ("Finger fidget", "finger motion while wrist is still", "sw/s"),
    "shoulder_raise": ("Shoulders up", "ear-shoulder gap (higher = raised)", "rel"),
    "lean": ("Lean toward camera", "log(face height / shoulder width); + = head forward of shoulders", "log"),
    "torso_yaw": ("Body turn", "shoulder depth difference as an angle", "deg"),
    "shoulder_asym": ("Shoulder tilt", "left minus right shoulder height, + = left higher", "sw"),
    "palm_up": ("Palm up", "+1 = a palm faces straight up", "-1..1"),
    "palm_toward": ("Palm to camera", "+1 = a palm faces the camera", "-1..1"),
    "hand_face_dist": ("Hand-face distance", "closest hand point to face centre", "face heights"),
    "pitch_hz": ("Voice pitch", "fundamental frequency while the subject talks", "Hz"),
    "voice_db": ("Voice loudness", "frame level while the subject talks", "dBFS"),
}
