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
