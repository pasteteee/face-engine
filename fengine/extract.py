"""Stage 1 (v3): video -> raw tracks across all 12 behavioral & cinematic domains.

Extracts in a single pass:
- Multi-person FaceMesh (478 pts + 52 blendshapes + 4x4 head matrix) with Re-ID PersonTracker (up to 6 faces)
- Multi-person Pose (33 pts including lower body/feet, up to 4 people) + Hands (21 pts x 2)
- Sub-visual biometrics: forehead+cheek skin RGB/LAB a*, nose-tip a*, split-cheek luma, forehead sheen,
  iris pupil/wetness/catchlight metrics, neck/larynx vertical optical flow + carotid RGB + platysma gradient
- Scene cinematography metrics: frame luminance, contrast, warm/cool balance, Dutch tilt, camera motion/zoom
- Optional object/prop detector (phone, cup, bottle, wine glass, laptop, book, handbag, tie) & screen optical flow
- Optional certified FACS AU backend (py-feat / libreface)
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass

import cv2
import numpy as np

MODEL_DIR = os.environ.get("FENGINE_MODELS", os.path.join(os.path.dirname(__file__), "..", "models"))
MODEL_URLS = {
    "face_landmarker.task": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
    "hand_landmarker.task": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
    "pose_landmarker_full.task": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task",
    "efficientdet_lite0.tflite": "https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/float16/1/efficientdet_lite0.tflite",
}
BLENDSHAPES = [
    "_neutral", "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight",
    "cheekPuff", "cheekSquintLeft", "cheekSquintRight", "eyeBlinkLeft", "eyeBlinkRight", "eyeLookDownLeft",
    "eyeLookDownRight", "eyeLookInLeft", "eyeLookInRight", "eyeLookOutLeft", "eyeLookOutRight", "eyeLookUpLeft",
    "eyeLookUpRight", "eyeSquintLeft", "eyeSquintRight", "eyeWideLeft", "eyeWideRight", "jawForward", "jawLeft",
    "jawOpen", "jawRight", "mouthClose", "mouthDimpleLeft", "mouthDimpleRight", "mouthFrownLeft",
    "mouthFrownRight", "mouthFunnel", "mouthLeft", "mouthLowerDownLeft", "mouthLowerDownRight",
    "mouthPressLeft", "mouthPressRight", "mouthPucker", "mouthRight", "mouthRollLower", "mouthRollUpper",
    "mouthShrugLower", "mouthShrugUpper", "mouthSmileLeft", "mouthSmileRight", "mouthStretchLeft",
    "mouthStretchRight", "mouthUpperUpLeft", "mouthUpperUpRight", "noseSneerLeft", "noseSneerRight",
]
BS = {n: i for i, n in enumerate(BLENDSHAPES)}
FLOW_ROWS, FLOW_COLS = 6, 3

OBJECT_CLASSES = ["cell phone", "cup", "bottle", "wine glass", "laptop", "book", "handbag", "tie"]
OBJ_ID = {n: i for i, n in enumerate(OBJECT_CLASSES)}

# Skin / perfusion ROIs
ROI_FOREHEAD = [10, 67, 103, 109, 338, 297, 332, 151]
ROI_CHEEK_L = [330, 347, 346, 352, 411, 425, 266]
ROI_CHEEK_R = [101, 118, 117, 123, 187, 205, 36]
ROI_NOSE_TIP = [1, 4, 5, 45, 275, 195]


def ensure_models(model_dir: str = MODEL_DIR, need_phone: bool = False,
                  need_hands: bool = True, need_pose: bool = True) -> str:
    import urllib.request

    os.makedirs(model_dir, exist_ok=True)
    needed = ["face_landmarker.task"]
    if need_hands:
        needed.append("hand_landmarker.task")
    if need_pose:
        needed.append("pose_landmarker_full.task")
    if need_phone:
        needed.append("efficientdet_lite0.tflite")
    for name in needed:
        p = os.path.join(model_dir, name)
        if not os.path.exists(p):
            print(f"downloading {name}")
            urllib.request.urlretrieve(MODEL_URLS[name], p)
    return model_dir


@dataclass
class ExtractConfig:
    max_fps: float = 30.0
    start: float = 0.0
    end: float | None = None
    face_crop: bool = True
    crop_target_px: int = 360
    phone_every: int = 3
    num_hands: int = 2
    max_faces: int = 4
    max_poses: int = 2
    target_person: int | None = None
    enable_phone: bool = False
    enable_objects: bool = False
    enable_hands: bool = True
    enable_pose: bool = True
    enable_rppg_roi: bool = True
    enable_cinema_roi: bool = True
    delegate: str = "cpu"
    au_backend: str = "mediapipe"


def _bbox(pts: np.ndarray) -> tuple[float, float, float, float]:
    return float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max())


def _iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    if inter <= 0:
        return 0.0
    area_a = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (area_a + area_b - inter + 1e-6)


def _face_signature(rgb: np.ndarray, pts: np.ndarray) -> np.ndarray:
    H, W = rgb.shape[:2]
    fh = float(np.linalg.norm(pts[152, :2] - pts[10, :2])) + 1e-6
    fw = float(np.linalg.norm(pts[454, :2] - pts[234, :2])) + 1e-6
    iod = float(np.linalg.norm(pts[263, :2] - pts[33, :2])) + 1e-6
    nose = float(np.linalg.norm(pts[1, :2] - pts[168, :2])) + 1e-6
    mouth = float(np.linalg.norm(pts[291, :2] - pts[61, :2])) + 1e-6
    jaw = float(np.linalg.norm(pts[377, :2] - pts[148, :2])) + 1e-6
    geom = np.array([fw / fh, iod / fh, nose / fh, mouth / fh, jaw / fh, iod / fw], np.float32)

    x0, y0, x1, y1 = _bbox(pts)
    pad_x, pad_y = 0.2 * (x1 - x0), 0.25 * (y1 - y0)
    cx0, cy0 = int(max(0, x0 - pad_x)), int(max(0, y0 - pad_y))
    cx1, cy1 = int(min(W, x1 + pad_x)), int(min(H, y1 + pad_y))
    if cx1 - cx0 > 8 and cy1 - cy0 > 8:
        crop = cv2.resize(rgb[cy0:cy1, cx0:cx1], (48, 48))
        hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
        h_hist = cv2.calcHist([hsv], [0], None, [12], [0, 180]).flatten()
        s_hist = cv2.calcHist([hsv], [1], None, [6], [0, 256]).flatten()
        v_hist = cv2.calcHist([hsv], [2], None, [6], [0, 256]).flatten()
        col = np.concatenate([h_hist, s_hist, v_hist]).astype(np.float32)
        col = col / (np.linalg.norm(col) + 1e-6)
    else:
        col = np.zeros(24, np.float32)
    vec = np.concatenate([geom * 0.4, col * 0.8])
    return vec / (np.linalg.norm(vec) + 1e-6)


class PersonTracker:
    """Assigns persistent integer person IDs across frames and camera cuts."""

    def __init__(self, sim_threshold: float = 0.72):
        self.sim_threshold = sim_threshold
        self.gallery: dict[int, np.ndarray] = {}
        self.last_box: dict[int, tuple[float, float, float, float]] = {}
        self.last_frame: dict[int, int] = {}
        self.counts: dict[int, int] = {}
        self.next_id = 0

    def assign(self, frame_idx: int, boxes: list[tuple[float, float, float, float]],
               sigs: list[np.ndarray]) -> list[int]:
        if not boxes:
            return []
        assigned = [-1] * len(boxes)
        used_ids: set[int] = set()
        pids = list(self.gallery.keys())
        if pids:
            pairs = []
            for di, (bx, sg) in enumerate(zip(boxes, sigs)):
                for pid in pids:
                    sim = float(np.dot(sg, self.gallery[pid]))
                    dt_f = frame_idx - self.last_frame[pid]
                    iou = _iou(bx, self.last_box[pid]) if dt_f <= 5 else 0.0
                    score = sim * 0.75 + iou * 0.35
                    if iou > 0.35 or sim >= self.sim_threshold:
                        pairs.append((score, di, pid))
            pairs.sort(reverse=True)
            for score, di, pid in pairs:
                if assigned[di] != -1 or pid in used_ids:
                    continue
                assigned[di] = pid
                used_ids.add(pid)
        for di, (bx, sg) in enumerate(zip(boxes, sigs)):
            pid = assigned[di]
            if pid == -1:
                pid = self.next_id
                self.next_id += 1
                assigned[di] = pid
                self.gallery[pid] = sg.copy()
                self.counts[pid] = 0
            else:
                g = 0.92 * self.gallery[pid] + 0.08 * sg
                self.gallery[pid] = g / (np.linalg.norm(g) + 1e-6)
            self.last_box[pid] = bx
            self.last_frame[pid] = frame_idx
            self.counts[pid] += 1
        return assigned


def _poly_pixels(rgb: np.ndarray, pts: np.ndarray, ids: list[int]) -> np.ndarray | None:
    H, W = rgb.shape[:2]
    poly = pts[ids, :2]
    x0, y0 = int(max(0, np.floor(poly[:, 0].min()))), int(max(0, np.floor(poly[:, 1].min())))
    x1, y1 = int(min(W, np.ceil(poly[:, 0].max()))), int(min(H, np.ceil(poly[:, 1].max())))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    patch = rgb[y0:y1, x0:x1]
    mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
    rel = np.round(poly - np.array([[x0, y0]])).astype(np.int32)
    cv2.fillConvexPoly(mask, cv2.convexHull(rel), 1)
    pix = patch[mask == 1]
    return pix if len(pix) >= 8 else None


def _sample_skin_and_extra(rgb: np.ndarray, pts: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    """Returns (skin_rgb[3], skin_lab_a, skin_extra[4]=[forehead_sheen, cheek_l_luma, cheek_r_luma, nose_lab_a])."""
    rgb_vals = []
    lab_a_vals = []
    fh_sheen = float("nan")
    cl_luma = float("nan")
    cr_luma = float("nan")
    nose_a = float("nan")

    for name, ids in (("fh", ROI_FOREHEAD), ("cl", ROI_CHEEK_L), ("cr", ROI_CHEEK_R)):
        pix = _poly_pixels(rgb, pts, ids)
        if pix is None:
            continue
        rgb_vals.append(pix.mean(axis=0))
        lab = cv2.cvtColor(pix.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2LAB)
        lab_a_vals.append(float(lab[:, 0, 1].mean()))
        luma = 0.299 * pix[:, 0] + 0.587 * pix[:, 1] + 0.114 * pix[:, 2]
        if name == "fh":
            # Specular perspiration sheen: fraction of forehead pixels significantly brighter than median
            med_l = float(np.median(luma))
            fh_sheen = float((luma > min(245.0, med_l + 32.0)).mean())
        elif name == "cl":
            cl_luma = float(luma.mean())
        elif name == "cr":
            cr_luma = float(luma.mean())

    npix = _poly_pixels(rgb, pts, ROI_NOSE_TIP)
    if npix is not None:
        nlab = cv2.cvtColor(npix.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2LAB)
        nose_a = float(nlab[:, 0, 1].mean())

    srgb = np.mean(rgb_vals, axis=0).astype(np.float32) if rgb_vals else np.full(3, np.nan, np.float32)
    sa = float(np.mean(lab_a_vals)) if lab_a_vals else float("nan")
    extra = np.array([fh_sheen, cl_luma, cr_luma, nose_a], np.float32)
    return srgb, sa, extra


def _sample_eye_biometrics(rgb: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """[pupil_ratio, eye_luma, ocular_wetness, eye_catchlight] from iris landmarks 468..477."""
    H, W = rgb.shape[:2]
    if pts.shape[0] < 478:
        return np.full(4, np.nan, np.float32)
    fh = float(np.linalg.norm(pts[152, :2] - pts[10, :2]))
    if fh < 95:
        return np.full(4, np.nan, np.float32)

    p_ratios, lumas, wets, catches = [], [], [], []
    # Right eye iris (468 center, 469..472 ring); Left eye iris (473 center, 474..477 ring)
    for center_id, ring_ids, lid_bot in ((468, [469, 470, 471, 472], 145), (473, [474, 475, 476, 477], 374)):
        c = pts[center_id, :2]
        rad = float(np.mean(np.linalg.norm(pts[ring_ids, :2] - c[None, :], axis=1)))
        if not np.isfinite(rad) or rad < 3.5:
            continue
        r_int = int(max(4, round(rad * 1.15)))
        x0, y0 = int(max(0, c[0] - r_int)), int(max(0, c[1] - r_int))
        x1, y1 = int(min(W, c[0] + r_int)), int(min(H, c[1] + r_int))
        if x1 - x0 < 6 or y1 - y0 < 6:
            continue
        gray = cv2.cvtColor(rgb[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY).astype(np.float32)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        in_iris = ((xx - c[0]) ** 2 + (yy - c[1]) ** 2) <= (rad * 0.92) ** 2
        pix = gray[in_iris]
        if len(pix) < 12:
            continue
        mean_l = float(pix.mean())
        # Dark core (pupil) relative to iris intensity
        p_thr = float(np.percentile(pix, 35))
        dark_share = float((pix <= min(65.0, p_thr * 0.85 + 18.0)).mean())
        pupil_diam_ratio = float(np.sqrt(max(0.0, dark_share)))  # approx pupil/iris diameter ratio
        catchlight = 1.0 if float(pix.max()) > max(185.0, mean_l + 65.0) else 0.0
        # Lower-lid specular wetness strip
        lb = pts[lid_bot, :2]
        wy0, wy1 = int(max(0, lb[1] - 4)), int(min(H, lb[1] + 4))
        wx0, wx1 = int(max(0, lb[0] - r_int)), int(min(W, lb[0] + r_int))
        wet = 0.0
        if wy1 - wy0 >= 2 and wx1 - wx0 >= 4:
            lg = cv2.cvtColor(rgb[wy0:wy1, wx0:wx1], cv2.COLOR_RGB2GRAY)
            wet = float((lg > min(245, float(np.median(lg)) + 45)).mean())
        p_ratios.append(pupil_diam_ratio)
        lumas.append(mean_l)
        wets.append(wet)
        catches.append(catchlight)
    if not p_ratios:
        return np.full(4, np.nan, np.float32)
    return np.array([np.mean(p_ratios), np.mean(lumas), np.mean(wets), np.max(catches)], np.float32)


def _sample_neck_roi(rgb: np.ndarray, pts: np.ndarray, prev_neck_gray: np.ndarray | None) -> tuple[np.ndarray, np.ndarray | None]:
    """[larynx_flow_y, carotid_r, carotid_g, carotid_b, platysma_grad] below chin."""
    H, W = rgb.shape[:2]
    fh = float(np.linalg.norm(pts[152, :2] - pts[10, :2]))
    if not np.isfinite(fh) or fh < 65:
        return np.full(5, np.nan, np.float32), None
    chin = pts[152, :2]
    nx0 = int(max(0, chin[0] - 0.35 * fh))
    nx1 = int(min(W, chin[0] + 0.35 * fh))
    ny0 = int(max(0, chin[1] + 0.04 * fh))
    ny1 = int(min(H, chin[1] + 0.58 * fh))
    if nx1 - nx0 < 16 or ny1 - ny0 < 16:
        return np.full(5, np.nan, np.float32), None
    patch = rgb[ny0:ny1, nx0:nx1]
    crgb = patch.reshape(-1, 3).mean(axis=0)
    gray = cv2.resize(cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY), (48, 48))
    # Vertical edge energy (platysma cords create strong vertical ridges on neck!)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    platysma = float(np.mean(np.abs(gx)) / (np.mean(np.abs(gy)) + 8.0))
    flow_y = 0.0
    if prev_neck_gray is not None:
        fl = cv2.calcOpticalFlowFarneback(prev_neck_gray, gray, None, 0.5, 2, 7, 2, 5, 1.1, 0)
        flow_y = float(np.median(fl[:, :, 1]))
    return np.array([flow_y, crgb[0], crgb[1], crgb[2], platysma], np.float32), gray


def _sample_scene_cinematography(frame_bgr: np.ndarray, prev_small: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """Fast scene metrics on 160x90 frame: [luma, contrast_std, warmth_rb, dutch_tilt_deg, cam_flow, cam_zoom_div]."""
    small = cv2.resize(frame_bgr, (160, 90), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    luma = float(gray.mean())
    contrast = float(gray.std())
    # Warmth = mean(R) - mean(B) in BGR
    warmth = float(small[:, :, 2].mean() - small[:, :, 0].mean())

    # Estimate Dutch tilt from strong straight-line orientations near horizontal/vertical
    edges = cv2.Canny(gray, 60, 140)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=28, minLineLength=24, maxLineGap=6)
    tilt = 0.0
    if lines is not None and len(lines) >= 2:
        angs = []
        for ln in lines.reshape(-1, 4)[:24]:
            x1, y1, x2, y2 = int(ln[0]), int(ln[1]), int(ln[2]), int(ln[3])
            a = float(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
            # Fold to [-45, 45] deviation from nearest cardinal (0 or +-90)
            dev = ((a + 45.0) % 90.0) - 45.0
            if abs(dev) <= 32.0:
                angs.append(dev)
        if angs:
            tilt = float(np.median(angs))

    cam_flow, cam_zoom = 0.0, 0.0
    if prev_small is not None:
        fl = cv2.calcOpticalFlowFarneback(prev_small, gray, None, 0.5, 2, 9, 2, 5, 1.1, 0)
        cam_flow = float(np.median(np.linalg.norm(fl, axis=2)))
        # Radial divergence from frame center (>0 = dolly push-in / zoom in, <0 = pull-out)
        hh, ww = fl.shape[:2]
        yy, xx = np.mgrid[0:hh, 0:ww].astype(np.float32)
        rx = (xx - ww * 0.5) / (ww * 0.5)
        ry = (yy - hh * 0.5) / (hh * 0.5)
        rnorm = np.hypot(rx, ry) + 1e-4
        radial = (fl[:, :, 0] * rx + fl[:, :, 1] * ry) / rnorm
        cam_zoom = float(np.median(radial[rnorm > 0.25]))
    return np.array([luma, contrast, warmth, tilt, cam_flow, cam_zoom], np.float32), gray


def _make_base_options(model_path: str, delegate: str = "cpu"):
    from mediapipe.tasks.python.core.base_options import BaseOptions

    if delegate == "gpu":
        try:
            return BaseOptions(model_asset_path=model_path, delegate=BaseOptions.Delegate.GPU)
        except Exception:
            pass
    return BaseOptions(model_asset_path=model_path)


def _match_pose_to_face(poses: list[np.ndarray], face_pts: np.ndarray | None) -> np.ndarray:
    if not poses:
        return np.full((33, 4), np.nan, np.float32)
    if face_pts is None or np.isnan(face_pts[1, 0]) or len(poses) == 1:
        return poses[0]
    fc = face_pts[1, :2]
    best_i, best_d = 0, 1e18
    for idx, p in enumerate(poses):
        d = float(np.linalg.norm(p[0, :2] - fc))
        if d < best_d:
            best_i, best_d = idx, d
    return poses[best_i]


def _extract_summary_for_person(pts: np.ndarray, bs: np.ndarray, mat: np.ndarray) -> np.ndarray:
    """14-D per-frame behavioral summary per tracked person:
    [cx, cy, face_h, yaw, pitch, roll, smile, brow_raise, jaw_open, gaze_x, gaze_y, blink, ear, mouth_open]."""
    R = mat[:3, :3]
    sy = float(np.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2))
    pitch = float(np.degrees(np.arctan2(R[2, 1], R[2, 2])))
    yaw = float(np.degrees(np.arctan2(-R[2, 0], sy)))
    roll = float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))
    cx, cy = float(np.nanmean(pts[:, 0])), float(np.nanmean(pts[:, 1]))
    fh = float(np.linalg.norm(pts[152, :2] - pts[10, :2]))
    smile = 0.5 * float(bs[BS["mouthSmileLeft"]] + bs[BS["mouthSmileRight"]])
    brow = 0.5 * float(bs[BS["browInnerUp"]] + 0.5 * (bs[BS["browOuterUpLeft"]] + bs[BS["browOuterUpRight"]]))
    jaw = float(bs[BS["jawOpen"]])
    gx = 0.5 * float(bs[BS["eyeLookOutLeft"]] + bs[BS["eyeLookInRight"]] - bs[BS["eyeLookInLeft"]] - bs[BS["eyeLookOutRight"]])
    gy = 0.5 * float(bs[BS["eyeLookUpLeft"]] + bs[BS["eyeLookUpRight"]] - bs[BS["eyeLookDownLeft"]] - bs[BS["eyeLookDownRight"]])
    blink = 0.5 * float(bs[BS["eyeBlinkLeft"]] + bs[BS["eyeBlinkRight"]])
    # Quick EAR
    def _ear1(ids):
        p = pts[ids, :2]
        return float((np.linalg.norm(p[1] - p[5]) + np.linalg.norm(p[2] - p[4])) / (2 * np.linalg.norm(p[0] - p[3]) + 1e-6))
    ear = 0.5 * (_ear1([362, 385, 387, 263, 373, 380]) + _ear1([33, 160, 158, 133, 153, 144]))
    mgap = float(np.linalg.norm(pts[13, :2] - pts[14, :2]) / (fh + 1e-6))
    return np.array([cx, cy, fh, yaw, pitch, roll, smile, brow, jaw, gx, gy, blink, ear, mgap], np.float32)


def extract(video: str, out: str, cfg: ExtractConfig | None = None, model_dir: str = MODEL_DIR, log=print) -> str:
    import mediapipe as mp
    from mediapipe.tasks.python import vision

    cfg = cfg or ExtractConfig()
    os.environ.setdefault("GLOG_minloglevel", "2")
    need_obj = cfg.enable_phone or cfg.enable_objects
    ensure_models(model_dir, need_phone=need_obj, need_hands=cfg.enable_hands, need_pose=cfg.enable_pose)
    VM = vision.RunningMode.VIDEO

    def opts_face(n_faces: int):
        return vision.FaceLandmarkerOptions(
            base_options=_make_base_options(os.path.join(model_dir, "face_landmarker.task"), cfg.delegate),
            running_mode=VM, num_faces=n_faces, output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
            min_face_detection_confidence=0.4, min_tracking_confidence=0.4)

    face_full = vision.FaceLandmarker.create_from_options(opts_face(max(1, cfg.max_faces)))
    face_crop = vision.FaceLandmarker.create_from_options(opts_face(1))
    face_extra = [vision.FaceLandmarker.create_from_options(opts_face(1))
                  for _ in range(max(0, min(2, cfg.max_faces - 1)))] if cfg.face_crop else []
    hands = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=_make_base_options(os.path.join(model_dir, "hand_landmarker.task"), cfg.delegate),
        running_mode=VM, num_hands=cfg.num_hands, min_hand_detection_confidence=0.3,
        min_hand_presence_confidence=0.3, min_tracking_confidence=0.3)) if cfg.enable_hands else None
    pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=_make_base_options(os.path.join(model_dir, "pose_landmarker_full.task"), cfg.delegate),
        running_mode=VM, num_poses=max(1, cfg.max_poses))) if cfg.enable_pose else None
    objdet = vision.ObjectDetector.create_from_options(vision.ObjectDetectorOptions(
        base_options=_make_base_options(os.path.join(model_dir, "efficientdet_lite0.tflite"), cfg.delegate),
        running_mode=VM, score_threshold=0.25,
        category_allowlist=(OBJECT_CLASSES if cfg.enable_objects else ["cell phone"]),
        max_results=6)) if need_obj else None

    cap = cv2.VideoCapture(video)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    nframes = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    # floor, not round: the achieved rate must not drop below max_fps (59.94/15 rounded to 4 gave
    # 14.98 fps and silently disabled every >=15 fps analysis such as rPPG)
    step = max(1, int(src_fps // cfg.max_fps))
    if cfg.start:
        cap.set(cv2.CAP_PROP_POS_MSEC, cfg.start * 1000)

    tracker = PersonTracker()
    T = []
    # Each entry: (pts, bs, mat, pres, srgb, sa, sex, eye_m, neck_m)
    per_frame_faces: list[dict[int, tuple]] = []
    per_frame_poses: list[list[np.ndarray]] = []
    HAND, HSIDE, HSCORE, PHONE, PFLOW, OBJS, BGLUMA, SCENE = [], [], [], [], [], [], [], []

    prev_crop, held_box, held_age = None, None, 99
    prev_small = None
    prev_neck_by_pid: dict[int, np.ndarray | None] = {}
    i = int(round(cfg.start * src_fps))
    k = 0
    last_ts = -1
    t0 = time.time()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = i / src_fps
        i += 1
        if cfg.end is not None and t > cfg.end:
            break
        if (i - 1) % step:
            continue
        ts = int(round(t * 1000))
        if ts <= last_ts:
            ts = last_ts + 1
        last_ts = ts
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        BGLUMA.append(float(frame.mean()))

        if cfg.enable_cinema_roi:
            sm, prev_small = _sample_scene_cinematography(frame, prev_small)
        else:
            sm = np.full(6, np.nan, np.float32)
        SCENE.append(sm)

        # ---- poses (run before face fallback so wide-shot small faces can use pose head boxes) ----
        frame_poses: list[np.ndarray] = []
        if pose is not None:
            pr = pose.detect_for_video(img, ts)
            for p_lm in (pr.pose_landmarks or []):
                frame_poses.append(np.array([[p.x * W, p.y * H, p.z * W, p.visibility] for p in p_lm], np.float32))
        per_frame_poses.append(frame_poses)

        # ---- faces ----
        r = face_full.detect_for_video(img, ts)
        det_pts, det_bs, det_mat, det_boxes, det_sigs = [], [], [], [], []
        det_from_crop: list[bool] = []
        if r.face_landmarks:
            for fi in range(len(r.face_landmarks)):
                pts = np.array([[p.x * W, p.y * H, p.z * W] for p in r.face_landmarks[fi]], np.float32)
                bs = np.array([c.score for c in r.face_blendshapes[fi]], np.float32)
                mat = np.array(r.facial_transformation_matrixes[fi], np.float32)
                det_pts.append(pts); det_bs.append(bs); det_mat.append(mat)
                det_boxes.append(_bbox(pts)); det_sigs.append(_face_signature(rgb, pts))
                det_from_crop.append(False)
        elif cfg.face_crop and frame_poses:
            # Wide-shot fallback: use pose head landmarks (nose/ears) to crop & detect small faces
            crop_called = False
            for p_arr in frame_poses[:2]:
                if p_arr[0, 3] > 0.5 and p_arr[7, 3] > 0.4 and p_arr[8, 3] > 0.4:
                    hw = float(np.linalg.norm(p_arr[7, :2] - p_arr[8, :2]))
                    if hw > 10:
                        cx, cy = float(p_arr[0, 0]), float(p_arr[0, 1])
                        half = hw * 1.45
                        ax0, ay0 = int(max(0, cx - half)), int(max(0, cy - half))
                        ax1, ay1 = int(min(W, cx + half)), int(min(H, cy + half))
                        if ax1 - ax0 > 16 and ay1 - ay0 > 16:
                            scale = (cfg.crop_target_px * 2.0) / max(ax1 - ax0, ay1 - ay0)
                            crop = cv2.resize(rgb[ay0:ay1, ax0:ax1], None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
                            cimg = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(crop))
                            rc = face_crop.detect_for_video(cimg, ts)
                            crop_called = True
                            if rc.face_landmarks:
                                cw = crop.shape[1]
                                pts = np.array([[ax0 + p.x * crop.shape[1] / scale, ay0 + p.y * crop.shape[0] / scale,
                                                 p.z * cw / scale] for p in rc.face_landmarks[0]], np.float32)
                                bs = np.array([c.score for c in rc.face_blendshapes[0]], np.float32)
                                mat = np.array(rc.facial_transformation_matrixes[0], np.float32)
                                det_pts.append(pts); det_bs.append(bs); det_mat.append(mat)
                                det_boxes.append(_bbox(pts)); det_sigs.append(_face_signature(rgb, pts))
                                det_from_crop.append(True)
                if crop_called:
                    break  # face_crop runs in VIDEO mode: one call per timestamp

        # Second person: the full-frame detector often finds only the biggest face in a two-shot.
        # Look for a face at every other pose head that no detected face covers (own landmarker
        # per extra person: VIDEO mode needs strictly increasing timestamps per instance).
        if cfg.face_crop and det_boxes and frame_poses and face_extra:
            used = 0
            for p_arr in frame_poses:
                if used >= len(face_extra) or len(det_boxes) >= cfg.max_faces:
                    break
                if not (p_arr[0, 3] > 0.5 and p_arr[7, 3] > 0.3 and p_arr[8, 3] > 0.3):
                    continue
                nx, ny = float(p_arr[0, 0]), float(p_arr[0, 1])
                if any(b[0] - 0.3 * (b[2] - b[0]) <= nx <= b[2] + 0.3 * (b[2] - b[0]) and
                       b[1] - 0.3 * (b[3] - b[1]) <= ny <= b[3] + 0.3 * (b[3] - b[1]) for b in det_boxes):
                    continue
                hw = float(np.linalg.norm(p_arr[7, :2] - p_arr[8, :2]))
                if hw <= 10:
                    continue
                half = hw * 1.45
                ax0, ay0 = int(max(0, nx - half)), int(max(0, ny - half))
                ax1, ay1 = int(min(W, nx + half)), int(min(H, ny + half))
                if ax1 - ax0 <= 16 or ay1 - ay0 <= 16:
                    continue
                scale = (cfg.crop_target_px * 2.0) / max(ax1 - ax0, ay1 - ay0)
                crop = cv2.resize(rgb[ay0:ay1, ax0:ax1], None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
                rc = face_extra[used].detect_for_video(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(crop)), ts)
                used += 1
                if rc.face_landmarks:
                    pts = np.array([[ax0 + p.x * crop.shape[1] / scale, ay0 + p.y * crop.shape[0] / scale,
                                     p.z * crop.shape[1] / scale] for p in rc.face_landmarks[0]], np.float32)
                    det_pts.append(pts)
                    det_bs.append(np.array([c.score for c in rc.face_blendshapes[0]], np.float32))
                    det_mat.append(np.array(rc.facial_transformation_matrixes[0], np.float32))
                    det_boxes.append(_bbox(pts)); det_sigs.append(_face_signature(rgb, pts))
                    det_from_crop.append(True)

        pids = tracker.assign(k, det_boxes, det_sigs)
        fmap: dict[int, tuple] = {}
        refine_pid = pids[int(np.argmax([(b[3] - b[1]) for b in det_boxes]))] if det_boxes else None

        for di, pid in enumerate(pids):
            pts, bs, mat, pres = det_pts[di], det_bs[di], det_mat[di], (2 if det_from_crop[di] else 1)
            x0, y0, x1, y1 = det_boxes[di]
            fh = y1 - y0
            # a face found by the pose-crop fallback is already high-res; a second face_crop
            # call with the same timestamp would break MediaPipe's monotonic-timestamp rule
            if cfg.face_crop and pid == refine_pid and fh < cfg.crop_target_px * 0.8 and not det_from_crop[di]:
                cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
                half = max(fh, x1 - x0) * 1.1
                ax0, ay0 = int(max(0, cx - half)), int(max(0, cy - half))
                ax1, ay1 = int(min(W, cx + half)), int(min(H, cy + half))
                if ax1 - ax0 > 16 and ay1 - ay0 > 16:
                    scale = (cfg.crop_target_px * 2.2) / max(ax1 - ax0, ay1 - ay0)
                    crop = cv2.resize(rgb[ay0:ay1, ax0:ax1], None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
                    cimg = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(crop))
                    rc = face_crop.detect_for_video(cimg, ts)
                    if rc.face_landmarks:
                        cw = crop.shape[1]
                        pts = np.array([[ax0 + p.x * crop.shape[1] / scale, ay0 + p.y * crop.shape[0] / scale,
                                         p.z * cw / scale] for p in rc.face_landmarks[0]], np.float32)
                        bs = np.array([c.score for c in rc.face_blendshapes[0]], np.float32)
                        mat = np.array(rc.facial_transformation_matrixes[0], np.float32)
                        pres = 2
            if cfg.enable_rppg_roi:
                srgb, sa, sex = _sample_skin_and_extra(rgb, pts)
                eye_m = _sample_eye_biometrics(rgb, pts)
                neck_m, prev_neck_by_pid[pid] = _sample_neck_roi(rgb, pts, prev_neck_by_pid.get(pid))
            else:
                srgb, sa = np.full(3, np.nan, np.float32), float("nan")
                sex = np.full(4, np.nan, np.float32)
                eye_m = np.full(4, np.nan, np.float32)
                neck_m = np.full(5, np.nan, np.float32)
            fmap[pid] = (pts, bs, mat, pres, srgb, sa, sex, eye_m, neck_m)
        per_frame_faces.append(fmap)

        # ---- hands ----
        hl = np.full((2, 21, 3), np.nan, np.float32)
        hside = np.full(2, -1, np.int8)
        hsc = np.zeros(2, np.float32)
        if hands is not None:
            hr = hands.detect_for_video(img, ts)
            for j, h in enumerate(hr.hand_landmarks[:2]):
                hl[j] = [[p.x * W, p.y * H, p.z * W] for p in h]
                cat = hr.handedness[j][0]
                hside[j] = 0 if cat.category_name == "Right" else 1
                hsc[j] = cat.score
        HAND.append(hl); HSIDE.append(hside); HSCORE.append(hsc)

        # ---- phone & scene objects ----
        ph = np.full(5, np.nan, np.float32)
        fl = np.full((FLOW_ROWS, FLOW_COLS, 3), np.nan, np.float32)
        ob = np.full((4, 6), np.nan, np.float32)
        if objdet is not None:
            if k % cfg.phone_every == 0:
                dr = objdet.detect_for_video(img, ts)
                if dr.detections:
                    phones = [d_ for d_ in dr.detections if d_.categories[0].category_name == "cell phone"]
                    if phones:
                        d_best = max(phones, key=lambda d_: d_.categories[0].score)
                        b = d_best.bounding_box
                        ph = np.array([b.origin_x, b.origin_y, b.origin_x + b.width, b.origin_y + b.height,
                                       d_best.categories[0].score], np.float32)
                    for oi, det in enumerate(dr.detections[:4]):
                        b = det.bounding_box
                        cname = det.categories[0].category_name
                        ob[oi] = [b.origin_x, b.origin_y, b.origin_x + b.width, b.origin_y + b.height,
                                  det.categories[0].score, OBJ_ID.get(cname, -1)]
            if cfg.enable_phone:
                if not np.isnan(ph[0]):
                    nb = ph[:4].astype(np.float64)
                    if held_box is None or held_age > 6 or np.abs(nb - held_box).max() > 0.08 * (nb[3] - nb[1]):
                        held_box, prev_crop = nb, None
                    held_age = 0
                else:
                    held_age += 1
                if held_box is not None and held_age <= 6:
                    x0, y0, x1, y1 = [int(v) for v in held_box]
                    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
                    if x1 - x0 > 20 and y1 - y0 > 20:
                        g = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
                        portrait = (y1 - y0) >= (x1 - x0)
                        g = cv2.resize(g, (96, 160) if portrait else (160, 96))
                        if not portrait:
                            g = cv2.rotate(g, cv2.ROTATE_90_CLOCKWISE)
                        if prev_crop is not None:
                            f = cv2.calcOpticalFlowFarneback(prev_crop, g, None, 0.5, 2, 9, 2, 5, 1.1, 0)
                            hh, ww = f.shape[:2]
                            for ry in range(FLOW_ROWS):
                                for cx in range(FLOW_COLS):
                                    c = f[ry * hh // FLOW_ROWS:(ry + 1) * hh // FLOW_ROWS,
                                          cx * ww // FLOW_COLS:(cx + 1) * ww // FLOW_COLS]
                                    fl[ry, cx, :2] = c.reshape(-1, 2).mean(0) / hh
                                    fl[ry, cx, 2] = np.linalg.norm(c, axis=2).mean() / hh
                        prev_crop = g
                else:
                    prev_crop = None
        PHONE.append(ph); PFLOW.append(fl); OBJS.append(ob)
        T.append(t)
        k += 1
        if k % 150 == 0:
            log(f"  {t:6.1f}s  {k} frames  {k / max(1e-6, time.time() - t0):.1f} fps")

    cap.release()
    for m in (face_full, face_crop, hands, pose, objdet):
        if m is not None:
            m.close()

    N = len(T)
    all_pids = sorted(tracker.counts.keys())
    if all_pids:
        if cfg.target_person is not None and cfg.target_person in tracker.counts:
            target_pid = cfg.target_person
        else:
            pid_scores = {}
            for pid in all_pids:
                sizes = [float(np.nanmax(fm[pid][0][:, 1]) - np.nanmin(fm[pid][0][:, 1]))
                         for fm in per_frame_faces if pid in fm]
                pid_scores[pid] = len(sizes) * (float(np.median(sizes)) if sizes else 0.0)
            target_pid = max(pid_scores, key=pid_scores.get)
    else:
        target_pid = -1

    top_pids = sorted(all_pids, key=lambda p: -tracker.counts[p])[:6]
    if target_pid in top_pids:
        top_pids.remove(target_pid)
        top_pids.insert(0, target_pid)
    people_tracks = np.full((N, max(1, len(top_pids)), 14), np.nan, np.float32)

    FACE = np.full((N, 478, 3), np.nan, np.float32)
    BSH = np.full((N, 52), np.nan, np.float32)
    MAT = np.full((N, 4, 4), np.nan, np.float32)
    FPRES = np.zeros(N, np.int8)
    FPX = np.full(N, np.nan, np.float32)
    FRGB = np.full((N, 3), np.nan, np.float32)
    FLABA = np.full(N, np.nan, np.float32)
    SEXTRA = np.full((N, 4), np.nan, np.float32)
    EYEM = np.full((N, 4), np.nan, np.float32)
    NECKM = np.full((N, 5), np.nan, np.float32)
    POSE = np.full((N, 33, 4), np.nan, np.float32)
    ALL_POSES = np.full((N, max(1, cfg.max_poses), 33, 4), np.nan, np.float32)
    NFACES = np.zeros(N, np.int8)

    for fi in range(N):
        fm = per_frame_faces[fi]
        NFACES[fi] = len(fm)
        for pi, pid in enumerate(top_pids):
            if pid in fm:
                pts, bs, mat = fm[pid][:3]
                people_tracks[fi, pi] = _extract_summary_for_person(pts, bs, mat)
        target_pts = None
        if target_pid in fm:
            pts, bs, mat, pres, srgb, sa, sex, eye_m, neck_m = fm[target_pid]
            FACE[fi] = pts; BSH[fi] = bs; MAT[fi] = mat; FPRES[fi] = pres
            FPX[fi] = float(np.nanmax(pts[:, 1]) - np.nanmin(pts[:, 1]))
            FRGB[fi] = srgb; FLABA[fi] = sa; SEXTRA[fi] = sex
            EYEM[fi] = eye_m; NECKM[fi] = neck_m
            target_pts = pts
        POSE[fi] = _match_pose_to_face(per_frame_poses[fi], target_pts)
        for pi_p, p_arr in enumerate(per_frame_poses[fi][:cfg.max_poses]):
            ALL_POSES[fi, pi_p] = p_arr

    au_extra = _run_optional_au_backend(video, np.array(T, np.float32), cfg.au_backend, log=log)

    save_kwargs = dict(
        t=np.array(T, np.float32), face=FACE, blend=BSH, mat=MAT,
        face_present=FPRES, face_px=FPX, face_rgb=FRGB, face_lab_a=FLABA,
        skin_extra=SEXTRA, eye_metrics=EYEM, neck_metrics=NECKM,
        scene_metrics=np.array(SCENE, np.float32),
        bg_luma=np.array(BGLUMA, np.float32),
        hands=np.array(HAND), hand_side=np.array(HSIDE), hand_score=np.array(HSCORE),
        pose=POSE, all_poses=ALL_POSES,
        phone=np.array(PHONE), phone_flow=np.array(PFLOW),
        objects=np.array(OBJS, np.float32),
        people_tracks=people_tracks,
        people_ids=np.array(top_pids if top_pids else [-1], np.int32),
        n_faces_frame=NFACES,
        target_person=np.array(target_pid, np.int32),
        meta=np.array([W, H, src_fps, step, nframes], np.float32),
        video=np.array(os.path.abspath(video)),
    )
    if au_extra is not None:
        save_kwargs["au_extra"] = au_extra["values"]
        save_kwargs["au_extra_names"] = np.array(au_extra["names"])

    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    np.savez_compressed(out, **save_kwargs)
    log(f"tracks -> {out}  ({k} frames, people={len(all_pids)}, target_id={target_pid}, {time.time() - t0:.1f}s)")
    return out


def _run_optional_au_backend(video: str, t: np.ndarray, backend: str, log=print) -> dict | None:
    if backend in (None, "", "mediapipe"):
        return None
    if backend == "pyfeat":
        try:
            from feat import Detector
            det = Detector(device="auto")
            pred = det.detect_video(video, skip_frames=max(1, int(round(30 / max(1.0, len(t) / max(1e-3, float(t[-1] - t[0])))))))
            aus = pred.aus
            vals = aus.to_numpy(dtype=np.float32)
            idx = np.clip(np.round(np.linspace(0, len(vals) - 1, len(t))).astype(int), 0, len(vals) - 1)
            return {"names": list(aus.columns), "values": vals[idx]}
        except Exception as exc:
            log(f"  au_backend=pyfeat unavailable ({exc}); falling back to calibrated MediaPipe")
            return None
    if backend == "libreface":
        try:
            import libreface  # type: ignore
            df = libreface.get_facial_attributes(video)
            au_cols = [c for c in df.columns if c.startswith("au_")]
            if au_cols:
                vals = df[au_cols].to_numpy(dtype=np.float32)
                idx = np.clip(np.round(np.linspace(0, len(vals) - 1, len(t))).astype(int), 0, len(vals) - 1)
                return {"names": au_cols, "values": vals[idx]}
        except Exception as exc:
            log(f"  au_backend=libreface unavailable ({exc}); falling back to calibrated MediaPipe")
            return None
    return None


def extract_live(out: str, duration: float = 30.0, camera: int = 0,
                 cfg: ExtractConfig | None = None, model_dir: str = MODEL_DIR, log=print) -> str:
    cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera index {camera}")
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if fps <= 1 or fps > 120:
        fps = 30.0
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    vid_path = os.path.splitext(out)[0] + "_live.mp4"
    writer = cv2.VideoWriter(vid_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    log(f"recording camera {camera} for {duration:.1f}s -> {vid_path}")
    t0 = time.time()
    frames = 0
    while time.time() - t0 < duration:
        ok, frame = cap.read()
        if not ok:
            break
        writer.write(frame)
        frames += 1
    cap.release()
    writer.release()
    log(f"recorded {frames} frames ({time.time() - t0:.1f}s); running extraction...")
    return extract(vid_path, out, cfg=cfg, model_dir=model_dir, log=log)


def load(path: str) -> dict:
    z = np.load(path, allow_pickle=False)
    d = {k: z[k] for k in z.files}
    W, H, fps, step, n = d["meta"]
    d.update(W=int(W), H=int(H), src_fps=float(fps), fps=float(fps) / float(step))
    d["video"] = str(d["video"])
    return d
