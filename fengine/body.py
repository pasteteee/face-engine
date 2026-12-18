"""Body and hand signals beyond the face: torso lean, body turn, posture shifts, shrugs, palm orientation.

All measures are built to survive camera moves:
  - lean uses the face size *relative to the shoulder width*: leaning toward the camera brings the head
    forward of the shoulders, a zoom scales both equally;
  - posture shifts and shrugs are ignored around shot cuts (sudden jumps of the whole face).
"""
from __future__ import annotations

import warnings

import numpy as np

from .events import Event, runs, smooth

WRIST, INDEX_MCP, PINKY_MCP = 0, 5, 17


def shot_cuts(S: dict) -> np.ndarray:
    """Bool per frame: a camera cut or jump happened at this frame (face jumps in size or place)."""
    fh = S["face_h"]
    t = S["t"]
    cut = np.zeros(len(t), bool)
    if len(t) < 3:
        return cut
    ratio = np.abs(np.log(fh[1:] / fh[:-1]))
    face_c = S.get("_face_c")
    jump = np.zeros(len(t) - 1)
    if face_c is not None:
        jump = np.linalg.norm(np.diff(face_c, axis=0), axis=1) / fh[1:]
    cut[1:] = np.nan_to_num(ratio) > 0.18
    cut[1:] |= np.nan_to_num(jump) > 0.45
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
    sw = S["shoulder_w"]
    fh = S["face_h"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        S["_face_c"] = np.nanmean(face[:, :, :2], axis=1) if face.ndim == 3 else np.full((N, 2), np.nan)

    # lean: head size relative to shoulders (log ratio); + = toward camera
    with np.errstate(all="ignore"):
        S["lean"] = np.where(sh_ok, np.log(fh / sw), np.nan)
        # body turn: depth difference of the shoulders, as an angle; + = subject turns their left shoulder away
        dz = P[:, 11, 2] - P[:, 12, 2]
        dx = np.abs(P[:, 11, 0] - P[:, 12, 0])
        S["torso_yaw"] = np.where(sh_ok, np.degrees(np.arctan2(dz, dx + 1e-6)), np.nan)
        # shoulder asymmetry: left shoulder height minus right shoulder height, each relative to its ear
        ly = (P[:, 7, 1] - P[:, 11, 1]) / sw
        ry = (P[:, 8, 1] - P[:, 12, 1]) / sw
        S["shoulder_asym"] = np.where(sh_ok, -(ly - ry), np.nan)   # + = left shoulder higher
        mid = (P[:, 11, :2] + P[:, 12, :2]) / 2
        S["_shoulder_mid"] = np.where(sh_ok[:, None], mid, np.nan)

    # palms: share of visible hands with the palm turned up (normal points up in the image)
    H = S["_hands"]
    up = np.full((N, 2), np.nan)
    toward = np.full((N, 2), np.nan)
    for j in range(2):
        n = palm_normal(H[:, j], j)
        ok = ~np.isnan(H[:, j, 0, 0])
        up[ok, j] = -n[ok, 1]          # +1 = palm faces straight up
        toward[ok, j] = -n[ok, 2]      # +1 = palm faces the camera
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        S["palm_up"] = np.nanmax(up, 1)
        S["_palm_up_both"] = np.nanmin(up, 1)
        S["palm_toward"] = np.nanmax(toward, 1)

    # hand-to-face distance (closest fingertip/knuckle to the face centre, in face heights)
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
    S["_cut"] = shot_cuts(S)
    return S


def detect_body_events(S: dict, base, z_thr: float = 3.0) -> list[Event]:
    t = S["t"]
    if len(t) < 10:
        return []
    fps = 1.0 / float(np.median(np.diff(t)))
    cut_zone = near(S["_cut"], t, 0.6)
    ev: list[Event] = []

    # lean in / lean back: sustained head-forward change vs baseline
    z = smooth(base.z("lean", S["lean"]), int(fps * 0.4))
    z[cut_zone] = np.nan
    for kind, mask in (("lean_in", z > z_thr), ("lean_back", z < -z_thr)):
        for a, b in runs(np.nan_to_num(mask)):
            if t[b - 1] - t[a] >= 0.5:
                ev.append(Event(kind, float(t[a]), float(t[b - 1]), float(np.nanmax(np.abs(z[a:b])))))

    # body turned away from the usual direction for > 1 s
    ty = smooth(S["torso_yaw"], int(fps * 0.4))
    dev = ty - base.med["torso_yaw"]
    dev[cut_zone] = np.nan
    for a, b in runs(np.nan_to_num(np.abs(dev) > max(15.0, 3 * base.mad["torso_yaw"]))):
        if t[b - 1] - t[a] >= 1.0:
            ev.append(Event("body_turn", float(t[a]), float(t[b - 1]), float(np.nanmax(np.abs(dev[a:b]))),
                            {"direction": "left shoulder back" if np.nanmean(dev[a:b]) > 0 else "right shoulder back"}))

    # posture shift: shoulders move >= 0.25 shoulder widths within ~0.7 s (not a camera cut)
    mid = S["_shoulder_mid"]
    sw = S["shoulder_w"]
    k = max(1, int(fps * 0.7))
    disp = np.full(len(t), np.nan)
    disp[k:] = np.linalg.norm(mid[k:] - mid[:-k], axis=1) / sw[k:]
    disp[near(S["_cut"], t, 0.8)] = np.nan    # the window spans 0.7 s, so mask past the cut too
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

    # one-shoulder shrug: short (0.15-1.2 s) raise of one shoulder only
    asym = S["shoulder_asym"] - base.med["shoulder_asym"]
    za = asym / max(base.mad["shoulder_asym"], 0.02)
    za[cut_zone] = np.nan
    for a, b in runs(np.nan_to_num(np.abs(smooth(za, 3)) > z_thr + 1)):
        dur = t[b - 1] - t[a]
        if 0.15 <= dur <= 1.2:
            ev.append(Event("shoulder_shrug_one", float(t[a]), float(t[b - 1]), float(np.nanmax(np.abs(za[a:b]))),
                            {"side": "left" if np.nanmean(asym[a:b]) > 0 else "right"}))

    # both-shoulder shrug: quick raise and drop (< 1.2 s) above baseline
    zs = smooth(base.z("shoulder_raise", S["shoulder_raise"]), 3)
    zs[cut_zone] = np.nan
    for a, b in runs(np.nan_to_num(zs > z_thr)):
        dur = t[b - 1] - t[a]
        if 0.15 <= dur <= 1.2:
            ev.append(Event("shrug", float(t[a]), float(t[b - 1]), float(np.nanmax(zs[a:b]))))

    # palms up (open-hands gesture, "I don't know" / offering): palm faces up for >= 0.3 s
    pu = smooth(S["palm_up"], 3)
    for a, b in runs(np.nan_to_num(pu > 0.6)):
        if t[b - 1] - t[a] >= 0.3:
            both = bool(np.nanmean(np.nan_to_num(S["_palm_up_both"][a:b], nan=-1) > 0.5) > 0.5)
            ev.append(Event("palms_up", float(t[a]), float(t[b - 1]), float(np.nanmax(pu[a:b])), {"both_hands": both}))
    return ev
