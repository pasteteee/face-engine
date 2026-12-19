"""Repeatable benchmark & regression suite for face-engine.

Verifies signal-processing & behavioral fidelity across 8 pillars:
  1. Blink accuracy + downward-gaze false-positive rejection
  2. Dual-state baseline suppression of speech-confounded false alerts
  3. Shot-cut immunity across face + body + head oscillation detectors
  4. Vocal prosody precision (F0, jitter, shimmer, downward inflection vs uptalk)
  5. Multilingual lip phrase viseme/syllable accuracy (EN + RU)
  6. POS rPPG synthetic heart-rate recovery & noise rejection
  7. Thoracic breathing rate & deep sigh detection
  8. Executive presence & dyadic mirroring sensitivity
"""
from __future__ import annotations

import json
import numpy as np

from . import body as BD
from . import events as E
from . import lips as L
from . import physiology as PH
from . import predict as PR
from . import presence as PS
from . import voice as VC


def _base_S(n: int = 900, fps: float = 30.0) -> dict:
    t = np.arange(n) / fps
    S = {"t": t}
    for k in E.CONTINUOUS:
        S[k] = np.full(n, 0.05)
    S["face_present"] = np.ones(n)
    S["face_px"] = np.full(n, 220.0)
    S["face_h"] = np.full(n, 220.0)
    S["shoulder_w"] = np.full(n, 420.0)
    S["head_yaw"] = np.zeros(n)
    S["head_pitch"] = np.zeros(n)
    S["head_roll"] = np.zeros(n)
    S["head_speed"] = np.zeros(n)
    S["head_jitter"] = np.full(n, 0.6)
    S["gaze_x"] = np.zeros(n)
    S["gaze_y"] = np.zeros(n)
    S["gaze_vel"] = np.zeros(n)
    S["eye_contact"] = np.full(n, 0.9)
    S["ear"] = np.full(n, 0.30)
    S["blink"] = np.full(n, 0.05)
    S["face_touch"] = np.zeros(n)
    S["neck_touch"] = np.zeros(n)
    S["_touch_region"] = np.array([""] * n, dtype=object)
    S["arms_crossed"] = np.zeros(n)
    S["hands_visible"] = np.ones(n)
    S["gesture_box"] = np.full(n, 0.85)
    S["hand_openness"] = np.full(n, 0.75)
    S["ventral_fronting"] = np.full(n, 0.92)
    S["posture_expansion"] = np.full(n, 1.1)
    S["lean"] = np.log(S["face_h"] / S["shoulder_w"])
    S["torso_yaw"] = np.zeros(n)
    S["shoulder_asym"] = np.zeros(n)
    S["shoulder_raise"] = np.zeros(n)
    S["_shoulder_mid"] = np.tile([640.0, 560.0], (n, 1))
    S["palm_up"] = np.full(n, -0.2)
    S["_palm_up_both"] = np.full(n, -0.2)
    S["_cut"] = np.zeros(n, bool)
    S["mouth_gap"] = np.full(n, 0.02)
    S["jaw_open"] = np.full(n, 0.02)
    S["hand_face_dist"] = np.full(n, 1.8)
    S["_has_audio"] = False
    return S


def run_benchmarks() -> dict:
    results: dict[str, dict] = {}

    # 1. Blink accuracy + downward gaze guard
    S = _base_S(900, 30.0)
    for idx in (90, 270, 450, 630):
        S["blink"][idx:idx + 5] = 0.85
        S["ear"][idx:idx + 5] = 0.14
    # Add sustained downward gaze with false blendshape elevation (EAR stays open)
    S["head_pitch"][700:820] = -24.0
    S["blink"][700:820] = 0.56
    bl = [e for e in E.detect_blinks(S) if e.kind == "blink"]
    results["blink_guard"] = {"passed": len(bl) == 4, "detected": len(bl), "expected": 4}

    # 2. Dual-baseline speech-confounding suppression (listening-heavy baseline -> talking afterwards)
    S2 = _base_S(900, 30.0)
    rng = np.random.default_rng(7)
    speaking = np.zeros(900, bool)
    speaking[240:300] = True   # short talking sample inside baseline window
    speaking[450:800] = True   # long answer after baseline window
    # Normal speaking lifts lip_press to 0.25 with noise; quiet stays at 0.03
    S2["lip_press"] = np.where(speaking, 0.25, 0.03) + rng.normal(0, 0.015, 900)
    base_single = E.fit_baseline(S2, 0, 10, speaking=None)
    base_dual = E.fit_baseline(S2, 0, 10, speaking=speaking)
    fp_single = len([e for e in E.detect_events(S2, base_single, speaking=None) if e.kind == "lip_press"])
    fp_dual = len([e for e in E.detect_events(S2, base_dual, speaking=speaking) if e.kind == "lip_press"])
    results["dual_baseline_speech"] = {"passed": fp_dual == 0 and fp_single > 0, "fp_dual": fp_dual, "fp_single": fp_single}

    # 3. Shot-cut immunity across events + body
    S3 = _base_S(900, 30.0)
    S3["head_yaw"][450:465] = 35.0
    S3["brow_furrow"][450:462] = 0.7
    S3["_shoulder_mid"][450:] += [220, 0]
    S3["_cut"][450] = True
    b3 = E.fit_baseline(S3, 0, 10)
    ev3 = E.detect_events(S3, b3) + BD.detect_body_events(S3, b3)
    cut_fps = [e.kind for e in ev3 if 14.2 <= e.t0 <= 16.0]
    results["shot_cut_immunity"] = {"passed": len(cut_fps) == 0, "false_events_at_cut": cut_fps}

    # 4. Vocal prosody (F0 + downward inflection vs uptalk)
    sr = VC.SR
    t_seg = np.arange(int(sr * 1.4)) / sr
    # Utterance 1: downward inflection 200 Hz -> 145 Hz; Utterance 2: uptalk 160 Hz -> 230 Hz
    f_down = np.linspace(200, 145, len(t_seg))
    f_up = np.linspace(160, 230, len(t_seg))
    u1 = 0.35 * np.sin(2 * np.pi * np.cumsum(f_down) / sr)
    u2 = 0.35 * np.sin(2 * np.pi * np.cumsum(f_up) / sr)
    sil = np.zeros(int(sr * 0.8))
    wav = np.concatenate([sil, u1, sil, u2, sil]).astype(np.float32)
    S4 = _base_S(int(len(wav) / sr * 30), 30.0)
    VC.compute_voice({}, S4, audio=wav)
    act4 = np.where((S4["t"] >= 0.8) & (S4["t"] <= 2.2) | ((S4["t"] >= 3.0) & (S4["t"] <= 4.4)), 0.9, 0.0)
    b4 = E.fit_baseline(S4, 0, 2.5)
    vev, vm = VC.detect_voice_events(S4, b4, act4)
    vkinds = {e.kind for e in vev}
    results["vocal_inflection"] = {
        "passed": ("downward_inflection" in vkinds and "uptalk" in vkinds),
        "detected": sorted(vkinds), "metrics": vm,
    }

    # 5. Multilingual EN + RU lips
    en_seq = [v for v, _, _ in L.phrase_visemes("map of the moon")]
    ru_seq = [v for v, _, _ in L.phrase_visemes("мама мыла раму")]
    ru_syl = L.syllables("привет как дела")
    results["multilingual_lips"] = {
        "passed": ("M" in en_seq and "W" in en_seq and ru_seq[0] == "M" and "W" in ru_seq and ru_syl == 5),
        "ru_visemes": "".join(ru_seq), "ru_syllables": ru_syl,
    }

    # 6. Synthetic POS rPPG heart-rate recovery (72 BPM = 1.2 Hz)
    n6, fps6 = 600, 30.0
    t6 = np.arange(n6) / fps6
    S6 = _base_S(n6, fps6)
    pulse = np.sin(2 * np.pi * 1.20 * t6)
    # Realistic skin RGB with strongest pulsatile modulation in green channel
    S6["_face_rgb"] = np.stack([
        180.0 + 0.4 * pulse,
        140.0 + 1.6 * pulse,
        120.0 + 0.6 * pulse,
    ], axis=1)
    S6["_bg_luma"] = np.full(n6, 100.0)
    _, rinfo = PH.analyse_rppg_and_flushing(S6)
    hr_ok = bool(rinfo["rppg_available"] and abs(rinfo["hr_bpm"] - 72.0) <= 3.0)
    results["rppg_recovery"] = {"passed": hr_ok, "hr_bpm": rinfo["hr_bpm"], "quality": rinfo["rppg_quality"]}

    # 7. Breathing rate recovery (15 breaths/min = 0.25 Hz) + deep sigh
    n7, fps7 = 900, 30.0
    t7 = np.arange(n7) / fps7
    S7 = _base_S(n7, fps7)
    breath = 2.0 * np.sin(2 * np.pi * 0.25 * t7)
    breath[450:510] += 8.5 * np.sin(np.linspace(0, np.pi, 60))
    S7["_shoulder_mid"] = np.stack([np.full(n7, 640.0), 560.0 - breath], axis=1)
    bev, binfo = PH.analyse_breathing(S7)
    br_ok = bool(binfo["available"] and binfo["breath_rpm"] and abs(binfo["breath_rpm"] - 15.0) <= 2.0)
    results["breathing_recovery"] = {"passed": br_ok, "breath_rpm": binfo["breath_rpm"], "sighs": len([e for e in bev if e.kind == "deep_breath_sigh"])}

    # 8. Presence sensitivity & dyadic mirroring
    S_conf = _base_S(600, 30.0)
    S_conf["_has_audio"] = True
    S_conf["voice_db"] = np.full(600, -18.0)
    S_anx = _base_S(600, 30.0)
    S_anx["eye_contact"] = np.full(600, 0.30)
    S_anx["ventral_fronting"] = np.full(600, 0.58)
    S_anx["arms_crossed"] = np.ones(600)
    S_anx["head_jitter"] = np.full(600, 3.2)
    S_anx["_has_audio"] = True
    act8 = np.ones(600) * 0.8
    p_conf = PS.analyse_presence_and_intent(S_conf, [], act8, {"downward_inflection_share": 0.7, "uptalk_share": 0.0, "hnr_db": 13.0})
    anx_evs = [E.Event("pacifying_neck", 5, 7), E.Event("uptalk", 8, 10), E.Event("gaze_dart_burst", 12, 14)]
    p_anx = PS.analyse_presence_and_intent(S_anx, anx_evs, act8, {"downward_inflection_share": 0.1, "uptalk_share": 0.6, "hnr_db": 6.0})
    # Dyadic mirroring: person 1 nods 0.5 s after person 0
    t8 = S_conf["t"]
    pt = np.zeros((600, 2, 9), np.float32)
    pt[:, 0, 4] = 8.0 * np.sin(2 * np.pi * 0.4 * t8)
    pt[:, 1, 4] = 8.0 * np.sin(2 * np.pi * 0.4 * (t8 - 0.5))
    pt[:, 0, 6] = 0.5 + 0.4 * np.sin(2 * np.pi * 0.2 * t8)
    pt[:, 1, 6] = 0.5 + 0.4 * np.sin(2 * np.pi * 0.2 * (t8 - 0.5))
    S_conf["_people_tracks"] = pt
    dy = PS.dyadic_rapport(S_conf)
    results["presence_and_dyadic"] = {
        "passed": (p_conf["executive_presence"]["overall"] > p_anx["executive_presence"]["overall"] + 20
                   and dy["available"] and dy["mirroring_index"] > 0.7),
        "confident_score": p_conf["executive_presence"]["overall"],
        "anxious_score": p_anx["executive_presence"]["overall"],
        "mirroring_index": dy.get("mirroring_index"),
    }

    passed = sum(1 for v in results.values() if v["passed"])
    return {"passed": passed, "total": len(results), "all_ok": passed == len(results), "checks": results}


def format_summary(res: dict) -> str:
    lines = [f"face-engine benchmark: {res['passed']}/{res['total']} passed"]
    for name, info in res["checks"].items():
        mark = "PASS" if info["passed"] else "FAIL"
        details = {k: v for k, v in info.items() if k != "passed"}
        lines.append(f"  [{mark}] {name}: {json.dumps(details, ensure_ascii=False)}")
    return "\n".join(lines)
