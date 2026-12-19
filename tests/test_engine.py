import numpy as np

from fengine import events as E
from fengine import lips as L


def fake_S(n=600, fps=30.0):
    t = np.arange(n) / fps
    S = {"t": t}
    for k in E.CONTINUOUS:
        S[k] = np.full(n, 0.05)
    S["head_yaw"] = np.zeros(n)
    S["head_pitch"] = np.zeros(n)
    S["gaze_x"] = np.zeros(n)
    S["gaze_y"] = np.zeros(n)
    S["blink"] = np.full(n, 0.05)
    S["face_touch"] = np.zeros(n)
    S["_touch_region"] = np.array([""] * n, dtype=object)
    S["arms_crossed"] = np.zeros(n)
    S["hands_visible"] = np.zeros(n)
    return S


def test_blinks_detected():
    S = fake_S()
    for s in (60, 200, 400):
        S["blink"][s:s + 5] = 0.8
    assert len(E.detect_blinks(S)) == 3


def test_event_vs_baseline():
    S = fake_S()
    S["lip_press"] = S["lip_press"] + np.random.default_rng(0).normal(0, 0.01, len(S["t"]))
    S["lip_press"][450:480] = 0.6          # 1 s strong lip press after the baseline window
    base = E.fit_baseline(S, 0, 10)
    ev = [e for e in E.detect_events(S, base) if e.kind == "lip_press"]
    assert ev and 14.5 < ev[0].t0 < 15.5


def test_hotspot_needs_three_kinds():
    ev = [E.Event("lip_press", 10, 11), E.Event("gaze_away", 10.5, 11.5), E.Event("face_touch", 11, 12)]
    assert len(E.hotspots(ev)) == 1
    assert len(E.hotspots(ev[:2])) == 0


def test_phrase_visemes_and_syllables():
    seq = [v for v, _, _ in L.phrase_visemes("map of the moon")]
    assert seq[0] == "M" and "F" in seq and "W" in seq
    assert L.syllables("first woman on the moon") == 6


# ---------------------------------------------------------------- body / voice / prediction
from fengine import body as BD  # noqa: E402
from fengine import predict as PR  # noqa: E402
from fengine import voice as VC  # noqa: E402


def test_palm_normal_sign():
    # subject's right hand, palm to camera, fingers up: index knuckle on image right of pinky knuckle
    h = np.zeros((1, 21, 3))
    h[0, 0] = [0, 0, 0]
    h[0, 5] = [1, -3, 0]
    h[0, 17] = [-1, -3, 0]
    n = BD.palm_normal(h, side=1)
    assert n[0, 2] < -0.9                      # points toward the camera
    # same geometry read as a left hand is the back of the hand
    assert BD.palm_normal(h, side=0)[0, 2] > 0.9
    # right hand reaching toward the camera palm up: thumb side is lateral, i.e. image left
    h2 = np.zeros((1, 21, 3))
    h2[0, 5] = [-1, 0, -3]
    h2[0, 17] = [1, 0, -3]
    assert BD.palm_normal(h2, side=1)[0, 1] < -0.9


def body_S(n=900, fps=30.0):
    S = fake_S(n, fps)
    S["face_h"] = np.full(n, 200.0)
    S["shoulder_w"] = np.full(n, 400.0)
    S["lean"] = np.log(S["face_h"] / S["shoulder_w"]) + np.random.default_rng(1).normal(0, 0.005, n)
    S["torso_yaw"] = np.zeros(n)
    S["shoulder_asym"] = np.random.default_rng(2).normal(0, 0.005, n)
    S["shoulder_raise"] = np.random.default_rng(3).normal(0, 0.005, n)
    S["_shoulder_mid"] = np.tile([640.0, 600.0], (n, 1))
    S["palm_up"] = np.full(n, -0.5)
    S["_palm_up_both"] = np.full(n, -0.5)
    S["_cut"] = np.zeros(n, bool)
    return S


def test_lean_in_and_cut_guard():
    S = body_S()
    S["lean"][600:660] += 0.15                 # head forward of the shoulders for 2 s
    base = E.fit_baseline(S, 0, 10)
    kinds = [e.kind for e in BD.detect_body_events(S, base)]
    assert "lean_in" in kinds
    S2 = body_S()
    S2["_shoulder_mid"][600:] += [200, 0]      # whole body jumps: a camera cut, not a posture shift
    S2["_cut"][600] = True
    base2 = E.fit_baseline(S2, 0, 10)
    assert "posture_shift" not in [e.kind for e in BD.detect_body_events(S2, base2)]
    S2["_cut"][600] = False
    assert "posture_shift" in [e.kind for e in BD.detect_body_events(S2, base2)]


def test_one_shoulder_shrug_and_palms():
    S = body_S()
    S["shoulder_asym"][500:515] = 0.2          # left shoulder up for 0.5 s
    S["palm_up"][700:730] = 0.9
    base = E.fit_baseline(S, 0, 10)
    ev = BD.detect_body_events(S, base)
    sh = [e for e in ev if e.kind == "shoulder_shrug_one"]
    assert sh and sh[0].detail["side"] == "left"
    assert any(e.kind == "palms_up" for e in ev)


def test_pitch_estimate():
    sr = VC.SR
    t = np.arange(sr) / sr
    x = (0.3 * np.sin(2 * np.pi * 180 * t)).astype(np.float32)
    A = VC.analyse_audio(np.concatenate([np.zeros(sr // 2, np.float32), x]))
    p = A["pitch"][A["voiced"]]
    assert len(p) > 50 and abs(np.median(p) - 180) < 6
    assert not A["voiced"][:30].any()


def test_predict_speak_scores_itself():
    n, fps = 900, 30.0
    S = fake_S(n, fps)
    S["mouth_gap"] = np.full(n, 0.01) + np.random.default_rng(4).normal(0, 0.001, n)
    S["jaw_open"] = np.full(n, 0.02)
    act = np.zeros(n)
    for start in (300, 600):
        S["mouth_gap"][start - 12:start] = 0.06    # lips part 0.4 s before talking
        act[start:start + 90] = 0.8
    preds, sc = PR.predict_speak(S, act)
    assert sc["hits"] == 2 and sc["recall"] == 1.0
    assert 0.3 <= sc["median_lead_s"] <= 0.45
    assert sc["chance_precision"] < 0.3
