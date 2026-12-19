"""Stage 1: video -> raw tracks (face mesh + blendshapes + head matrix, hands, pose, phone boxes).

Everything downstream works on the saved tracks file, so the expensive model pass runs once.
Small faces are re-detected on an upscaled crop that follows the face, which is what makes
blendshapes usable on wide shots and old footage.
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
FLOW_ROWS, FLOW_COLS = 6, 3   # grid over the phone screen, rows top->bottom


def ensure_models(model_dir: str = MODEL_DIR) -> str:
    import urllib.request

    os.makedirs(model_dir, exist_ok=True)
    for name, url in MODEL_URLS.items():
        p = os.path.join(model_dir, name)
        if not os.path.exists(p):
            print(f"downloading {name}")
            urllib.request.urlretrieve(url, p)
    return model_dir


@dataclass
class ExtractConfig:
    max_fps: float = 30.0          # analyse at most this many frames per second
    start: float = 0.0
    end: float | None = None
    face_crop: bool = True         # re-run face mesh on an upscaled crop when the face is small
    crop_target_px: int = 360      # face height the crop is scaled to
    phone_every: int = 3           # run the phone detector every N analysed frames
    num_hands: int = 2


def _bbox(pts: np.ndarray) -> tuple[float, float, float, float]:
    return float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max())


def extract(video: str, out: str, cfg: ExtractConfig | None = None, model_dir: str = MODEL_DIR, log=print) -> str:
    import mediapipe as mp
    from mediapipe.tasks.python import vision
    from mediapipe.tasks.python.core.base_options import BaseOptions

    cfg = cfg or ExtractConfig()
    os.environ.setdefault("GLOG_minloglevel", "2")
    ensure_models(model_dir)
    VM = vision.RunningMode.VIDEO

    def opts_face():
        return vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=os.path.join(model_dir, "face_landmarker.task")),
            running_mode=VM, num_faces=1, output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
            min_face_detection_confidence=0.4, min_tracking_confidence=0.4)

    face_full = vision.FaceLandmarker.create_from_options(opts_face())
    face_crop = vision.FaceLandmarker.create_from_options(opts_face())
    hands = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=os.path.join(model_dir, "hand_landmarker.task")),
        running_mode=VM, num_hands=cfg.num_hands, min_hand_detection_confidence=0.3,
        min_hand_presence_confidence=0.3, min_tracking_confidence=0.3))
    pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=os.path.join(model_dir, "pose_landmarker_full.task")),
        running_mode=VM, num_poses=1))
    objdet = vision.ObjectDetector.create_from_options(vision.ObjectDetectorOptions(
        base_options=BaseOptions(model_asset_path=os.path.join(model_dir, "efficientdet_lite0.tflite")),
        running_mode=VM, score_threshold=0.25, category_allowlist=["cell phone"], max_results=2))

    cap = cv2.VideoCapture(video)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    nframes = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, int(round(src_fps / cfg.max_fps)))
    if cfg.start:
        cap.set(cv2.CAP_PROP_POS_MSEC, cfg.start * 1000)

    T, FACE, BSH, MAT, FPRES, FPX = [], [], [], [], [], []
    HAND, HSIDE, HSCORE, POSE, PHONE, PFLOW = [], [], [], [], [], []
    prev_crop, held_box, held_age = None, None, 99
    crop_box = None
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

        # ---- face (full frame, then crop if small) ----
        lm = np.full((478, 3), np.nan, np.float32)
        bs = np.full(52, np.nan, np.float32)
        mat = np.full((4, 4), np.nan, np.float32)
        present = 0
        r = face_full.detect_for_video(img, ts)
        if r.face_landmarks:
            pts = np.array([[p.x * W, p.y * H, p.z * W] for p in r.face_landmarks[0]], np.float32)
            lm, present = pts, 1
            bs = np.array([c.score for c in r.face_blendshapes[0]], np.float32)
            mat = np.array(r.facial_transformation_matrixes[0], np.float32)
            x0, y0, x1, y1 = _bbox(pts)
            crop_box = (x0, y0, x1, y1)
        if cfg.face_crop and crop_box is not None:
            x0, y0, x1, y1 = crop_box
            fh = y1 - y0
            if fh < cfg.crop_target_px * 0.8:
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
                        lm, present = pts, 2  # 2 = refined on crop
                        bs = np.array([c.score for c in rc.face_blendshapes[0]], np.float32)
                        mat = np.array(rc.facial_transformation_matrixes[0], np.float32)
                        crop_box = _bbox(pts)
        if not present:
            crop_box = None if k % 15 == 0 else crop_box
        FACE.append(lm); BSH.append(bs); MAT.append(mat); FPRES.append(present)
        FPX.append(float(np.nanmax(lm[:, 1]) - np.nanmin(lm[:, 1])) if present else np.nan)

        # ---- hands ----
        hr = hands.detect_for_video(img, ts)
        hl = np.full((2, 21, 3), np.nan, np.float32)
        hside = np.full(2, -1, np.int8)     # 0 = subject's left hand, 1 = subject's right hand
        hsc = np.zeros(2, np.float32)
        for j, h in enumerate(hr.hand_landmarks[:2]):
            hl[j] = [[p.x * W, p.y * H, p.z * W] for p in h]
            cat = hr.handedness[j][0]
            # MediaPipe handedness assumes a mirrored (selfie) image; on normal footage it is flipped.
            hside[j] = 0 if cat.category_name == "Right" else 1
            hsc[j] = cat.score
        HAND.append(hl); HSIDE.append(hside); HSCORE.append(hsc)

        # ---- pose ----
        pr = pose.detect_for_video(img, ts)
        pl = np.full((33, 4), np.nan, np.float32)
        if pr.pose_landmarks:
            pl = np.array([[p.x * W, p.y * H, p.z * W, p.visibility] for p in pr.pose_landmarks[0]], np.float32)
        POSE.append(pl)

        # ---- phone ----
        ph = np.full(5, np.nan, np.float32)  # x0,y0,x1,y1,score
        if k % cfg.phone_every == 0:
            dr = objdet.detect_for_video(img, ts)
            if dr.detections:
                d = max(dr.detections, key=lambda d: d.categories[0].score)
                b = d.bounding_box
                ph = np.array([b.origin_x, b.origin_y, b.origin_x + b.width, b.origin_y + b.height,
                               d.categories[0].score], np.float32)
        PHONE.append(ph)
        # ---- motion inside the phone screen (works even when finger landmarks fail) ----
        if not np.isnan(ph[0]):
            nb = ph[:4].astype(np.float64)
            # keep the crop fixed unless the phone really moved: crop jumps would look like scrolling
            if held_box is None or held_age > 6 or np.abs(nb - held_box).max() > 0.08 * (nb[3] - nb[1]):
                held_box, prev_crop = nb, None
            held_age = 0
        else:
            held_age += 1
        fl = np.full((FLOW_ROWS, FLOW_COLS, 3), np.nan, np.float32)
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
                            c = f[ry * hh // FLOW_ROWS:(ry + 1) * hh // FLOW_ROWS, cx * ww // FLOW_COLS:(cx + 1) * ww // FLOW_COLS]
                            fl[ry, cx, :2] = c.reshape(-1, 2).mean(0) / hh
                            fl[ry, cx, 2] = np.linalg.norm(c, axis=2).mean() / hh
                prev_crop = g
        else:
            prev_crop = None
        PFLOW.append(fl)
        T.append(t)
        k += 1
        if k % 150 == 0:
            log(f"  {t:6.1f}s  {k} frames  {k / (time.time() - t0):.1f} fps")

    cap.release()
    for m in (face_full, face_crop, hands, pose, objdet):
        m.close()
    np.savez_compressed(
        out, t=np.array(T, np.float32), face=np.array(FACE), blend=np.array(BSH), mat=np.array(MAT),
        face_present=np.array(FPRES, np.int8), face_px=np.array(FPX, np.float32), hands=np.array(HAND),
        hand_side=np.array(HSIDE), hand_score=np.array(HSCORE), pose=np.array(POSE), phone=np.array(PHONE), phone_flow=np.array(PFLOW),
        meta=np.array([W, H, src_fps, step, nframes], np.float32), video=np.array(os.path.abspath(video)))
    log(f"tracks -> {out}  ({k} frames, {time.time() - t0:.0f}s)")
    return out


def load(path: str) -> dict:
    z = np.load(path, allow_pickle=False)
    d = {k: z[k] for k in z.files}
    W, H, fps, step, n = d["meta"]
    d.update(W=int(W), H=int(H), src_fps=float(fps), fps=float(fps) / float(step))
    d["video"] = str(d["video"])
    return d
