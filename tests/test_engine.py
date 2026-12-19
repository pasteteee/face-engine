import os
import tempfile

import numpy as np

from fengine import benchmark as BM
from fengine import body as BD
from fengine import cinema as CN
from fengine import events as E
from fengine import extract as X
from fengine import facial_dynamics as FD
from fengine import hands as HN
from fengine import html_report as HR
from fengine import interpret as IT
from fengine import kinetics as KN
from fengine import lips as L
from fengine import physiology as PH
from fengine import predict as PR
from fengine import presence as PS
from fengine import profiles as PF
from fengine import psychology as PSY
from fengine import psycholinguistics as PL
from fengine import signals as SG
from fengine import social as SC
from fengine import transcript as TR
from fengine import voice as VC


def fake_S(n=600, fps=30.0):
    t = np.arange(n) / fps
    S = {"t": t}
    for k in E.CONTINUOUS:
        S[k] = np.full(n, 0.05)
    S["face_present"] = np.ones(n)
    S["face_px"] = np.full(n, 220.0)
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
    S["hands_visible"] = np.zeros(n)
    S["_cut"] = np.zeros(n, bool)
    return S


def test_blinks_detected_and_downward_gaze_guarded():
    S = fake_S(900)
    for s in (60, 200, 400):
        S["blink"][s:s + 5] = 0.85
        S["ear"][s:s + 5] = 0.14
    # Looking down should NOT trigger false blinks when EAR stays open
    S["head_pitch"][600:750] = -25.0
    S["blink"][600:750] = 0.58
    bl = [e for e in E.detect_blinks(S) if e.kind == "blink"]
    assert len(bl) == 3


def test_visual_block_and_blink_suppression_release():
    S = fake_S(900, 30.0)
    # Normal blinks (~15/min early), then 10-second suppression freeze, then 4-blink release burst
    for idx in (30, 150, 480, 500, 520, 540):
        S["blink"][idx:idx + 4] = 0.88
        S["ear"][idx:idx + 4] = 0.13
    # Prolonged visual block (0.6 s)
    S["blink"][700:718] = 0.88
    S["ear"][700:718] = 0.12
    evs = E.detect_blinks(S)
    assert any(e.kind == "visual_block" for e in evs)
    base = E.fit_baseline(S, 0, 8)
    burst_evs = E.blink_bursts(S, base)
    kinds = {e.kind for e in burst_evs}
    assert "blink_suppression" in kinds
    assert "blink_load_release" in kinds


def test_event_vs_dual_baseline():
    S = fake_S(900)
    rng = np.random.default_rng(0)
    speaking = np.zeros(900, bool)
    speaking[150:400] = True
    speaking[500:800] = True
    # Talking lifts lip_press normally to 0.25; only a real spike to 0.70 should trigger
    S["lip_press"] = np.where(speaking, 0.25, 0.04) + rng.normal(0, 0.01, 900)
    S["lip_press"][600:630] = 0.70
    base = E.fit_baseline(S, 0, 12, speaking=speaking)
    ev = [e for e in E.detect_events(S, base, speaking=speaking) if e.kind == "lip_press"]
    assert len(ev) == 1 and 19.5 < ev[0].t0 < 20.5


def test_eyebrow_flash_and_upper_lower_mismatch():
    S = fake_S(600)
    S["brow_raise"][350:357] = 0.65  # ~230 ms flash
    S["smile"][420:460] = 0.60
    S["brow_furrow"][420:460] = 0.45
    base = E.fit_baseline(S, 0, 10)
    kinds = {e.kind for e in E.detect_events(S, base)}
    assert "eyebrow_flash" in kinds
    assert "upper_lower_mismatch" in kinds


def test_verbal_nonverbal_mismatch():
    evs = [E.Event("head_shake", 5.0, 6.0, 12.0), E.Event("nod", 10.0, 11.0, 8.0)]
    tr = [
        {"t0": 4.8, "t1": 6.2, "text": "Yes definitely", "words": [{"w": "Yes", "t0": 5.0, "t1": 5.3}, {"w": "definitely", "t0": 5.4, "t1": 6.0}]},
        {"t0": 9.8, "t1": 11.2, "text": "Нет никогда", "words": [{"w": "Нет", "t0": 10.0, "t1": 10.4}, {"w": "никогда", "t0": 10.5, "t1": 11.0}]},
    ]
    mm = E.detect_verbal_nonverbal_mismatches(evs, tr)
    assert len(mm) == 2


def test_hotspot_needs_three_kinds():
    ev = [E.Event("lip_press", 10, 11), E.Event("gaze_away", 10.5, 11.5), E.Event("face_touch", 11, 12)]
    assert len(E.hotspots(ev)) == 1
    assert len(E.hotspots(ev[:2])) == 0


def test_phrase_visemes_and_syllables_en_and_ru():
    seq_en = [v for v, _, _ in L.phrase_visemes("map of the moon")]
    assert seq_en[0] == "M" and "F" in seq_en and "W" in seq_en
    assert L.syllables("first woman on the moon") == 6
    seq_ru = [v for v, _, _ in L.phrase_visemes("мама мыла раму")]
    assert seq_ru[0] == "M" and "W" in seq_ru
    assert L.syllables("привет как дела") == 5


def test_palm_normal_sign():
    h = np.zeros((1, 21, 3))
    h[0, 0] = [0, 0, 0]
    h[0, 5] = [1, -3, 0]
    h[0, 17] = [-1, -3, 0]
    n = BD.palm_normal(h, side=1)
    assert n[0, 2] < -0.9
    assert BD.palm_normal(h, side=0)[0, 2] > 0.9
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
    S["posture_expansion"] = np.full(n, 1.1) + np.random.default_rng(5).normal(0, 0.01, n)
    S["shoulder_asym"] = np.random.default_rng(2).normal(0, 0.005, n)
    S["shoulder_raise"] = np.random.default_rng(3).normal(0, 0.005, n)
    S["_shoulder_mid"] = np.tile([640.0, 600.0], (n, 1))
    S["palm_up"] = np.full(n, -0.5)
    S["_palm_up_both"] = np.full(n, -0.5)
    S["_cut"] = np.zeros(n, bool)
    return S


def test_lean_in_micro_recoil_and_cut_guard():
    S = body_S()
    S["lean"][600:660] += 0.15
    S["lean"][720:740] -= 0.14  # sharp micro-recoil
    S["head_roll"][450:510] = 12.0  # receptive head tilt
    base = E.fit_baseline(S, 0, 10)
    kinds = {e.kind for e in BD.detect_body_events(S, base)}
    assert "lean_in" in kinds
    assert "micro_recoil" in kinds
    assert "head_tilt" in kinds

    S2 = body_S()
    S2["_shoulder_mid"][600:] += [200, 0]
    S2["_cut"][600] = True
    base2 = E.fit_baseline(S2, 0, 10)
    assert "posture_shift" not in [e.kind for e in BD.detect_body_events(S2, base2)]
    S2["_cut"][600] = False
    assert "posture_shift" in [e.kind for e in BD.detect_body_events(S2, base2)]


def test_one_shoulder_shrug_and_palms():
    S = body_S()
    S["shoulder_asym"][500:515] = 0.2
    S["palm_up"][700:730] = 0.9
    base = E.fit_baseline(S, 0, 10)
    ev = BD.detect_body_events(S, base)
    sh = [e for e in ev if e.kind == "shoulder_shrug_one"]
    assert sh and sh[0].detail["side"] == "left"
    assert any(e.kind == "palms_up" for e in ev)


def test_pitch_and_perturbation():
    sr = VC.SR
    t = np.arange(sr) / sr
    x = (0.3 * np.sin(2 * np.pi * 180 * t)).astype(np.float32)
    A = VC.analyse_audio(np.concatenate([np.zeros(sr // 2, np.float32), x]))
    p = A["pitch"][A["voiced"]]
    assert len(p) > 50 and abs(np.median(p) - 180) < 4
    assert not A["voiced"][:30].any()
    vp = VC.vocal_perturbation(A)
    assert vp["hnr_db"] is not None and vp["hnr_db"] > 10.0


def test_transcript_speaker_attribution_and_fillers():
    S = fake_S(600, 30.0)
    act = np.zeros(600)
    act[150:330] = 0.85  # subject speaks 5s-11s
    tr = [
        {"t0": 1.0, "t1": 4.0, "text": "Why did you leave early?", "words": []},
        {"t0": 5.0, "t1": 10.5, "text": "Um well like I I think we should go", "words": []},
    ]
    enr, evs, met = TR.analyse_transcript(tr, S, act)
    assert enr[0]["speaker"] == "other" and enr[0].get("is_question")
    assert enr[1]["speaker"] == "subject"
    assert met["questions_count"] == 1 and met["fillers_count"] >= 2
    assert any(e.kind == "filler_burst" for e in evs)


def test_person_tracker_reid_survives_cut():
    tr = X.PersonTracker(sim_threshold=0.7)
    sig_a = np.zeros(30, np.float32); sig_a[0] = 1.0
    sig_b = np.zeros(30, np.float32); sig_b[1] = 1.0
    ids1 = tr.assign(0, [(0, 0, 100, 100), (200, 0, 300, 100)], [sig_a, sig_b])
    assert ids1 == [0, 1]
    # After 20 frames (camera cut, swapped screen positions), IDs must stay consistent via signature
    ids2 = tr.assign(20, [(210, 10, 310, 110), (10, 10, 110, 110)], [sig_a, sig_b])
    assert ids2 == [0, 1]


def test_predict_speak_and_turn_take():
    n, fps = 900, 30.0
    S = fake_S(n, fps)
    S["mouth_gap"] = np.full(n, 0.01) + np.random.default_rng(4).normal(0, 0.001, n)
    S["jaw_open"] = np.full(n, 0.02)
    act = np.zeros(n)
    for start in (300, 600):
        S["mouth_gap"][start - 12:start] = 0.06
        act[start:start + 90] = 0.8
    preds, sc = PR.predict_speak(S, act)
    assert sc["hits"] == 2 and sc["recall"] == 1.0
    assert 0.3 <= sc["median_lead_s"] <= 0.45
    assert sc["chance_precision"] < 0.3


def test_profiles_html_and_interpret_dry_run():
    assert PF.get_profile("interview").enable_phone is False
    assert PF.get_profile("ux-phone").enable_phone is True
    with tempfile.TemporaryDirectory() as td:
        hpath = os.path.join(td, "report.html")
        HR.write_html({"profile": "coaching", "quality": {}, "baseline": {}, "events": [], "hotspots": [], "timeline": []}, hpath)
        assert os.path.exists(hpath) and os.path.getsize(hpath) > 1000
        with open(os.path.join(td, "report.md"), "w", encoding="utf-8") as f:
            f.write("# Test report\n")
        dry = IT.interpret_run(td, dry_run=True)
        assert "SYSTEM" in dry and "Test report" in dry


def test_full_benchmark_suite():
    res = BM.run_benchmarks()
    assert res["all_ok"], BM.format_summary(res)


def test_hand_steepling_clasp_baton_and_illustrator_drop():
    n, fps = 600, 30.0
    S = fake_S(n, fps)
    S["shoulder_w"] = np.full(n, 300.0)
    S["face_h"] = np.full(n, 180.0)
    S["gesture_box"] = np.ones(n)
    S["hands_visible"] = np.full(n, 2.0)
    H = np.full((n, 2, 21, 3), np.nan, np.float32)

    # Helper to populate a hand with wrist at (wx, wy) and fingertips at (tx, ty)
    def set_hand(sl, side, wx, wy, tx, ty):
        H[sl, side, 0, :2] = [wx, wy]
        H[sl, side, 5, :2] = [wx + (tx - wx) * 0.5, wy + (ty - wy) * 0.5]
        H[sl, side, 9, :2] = [wx + (tx - wx) * 0.55, wy + (ty - wy) * 0.55]
        H[sl, side, 17, :2] = [wx + (tx - wx) * 0.45, wy + (ty - wy) * 0.55]
        for tip in (4, 8, 12, 16, 20):
            H[sl, side, tip, :2] = [tx, ty]

    # 0..150: steepling (wrists apart 140px, fingertips together within 10px, hand_size ~60px)
    set_hand(slice(30, 120), 0, 500, 500, 430, 410)
    set_hand(slice(30, 120), 1, 360, 500, 425, 410)
    # 150..240: hand_clasp_wring (palms & wrists very close together with fidget)
    set_hand(slice(150, 240), 0, 430, 500, 435, 440)
    set_hand(slice(150, 240), 1, 420, 500, 425, 440)
    S["fidget"][150:240] = 0.6
    # 300..315: sharp downward baton beat
    set_hand(slice(280, 340), 1, 360, 400, 360, 320)
    H[300:310, 1, 0, 1] = np.linspace(400, 620, 10)
    # Illustrator drop during speaking: normal gesture_energy 0.9, drops to 0.05 for 3s
    act = np.ones(n) * 0.8
    S["gesture_energy"] = np.full(n, 0.9)
    S["gesture_energy"][400:500] = 0.04
    S["_hands"] = H

    evs = HN.detect_hand_behavior_events(S, act)
    kinds = {e.kind for e in evs}
    assert "steepling" in kinds
    assert "hand_clasp_wring" in kinds
    assert "baton_accent" in kinds
    assert "illustrator_drop" in kinds


def test_smile_drop_appeasement_rapid_nod_and_chin_freeze():
    S = body_S(900, 30.0)
    # Abrupt smile drop (off-switch)
    S["smile"][350:390] = 0.65
    S["smile"][390:400] = 0.05
    # Appeasement smile right after brow furrow
    S["brow_furrow"][430:450] = 0.65
    S["cheek_raise"] = np.full(900, 0.04)
    S["smile"][460:485] = 0.50
    # Rapid appeasement micro-nodding (4 fast swings inside ~1s)
    t_nod = np.linspace(0, 1.0, 30)
    S["head_pitch"][520:550] = 3.2 * np.sin(2 * np.pi * 2.5 * t_nod)
    # Chin tuck & postural freeze (normally moving head freezes during 700:830)
    S["head_pitch"][600:650] = -14.0
    S["eye_contact"][600:650] = 0.85
    S["head_speed"] = np.full(900, 12.0)
    S["head_speed"][700:830] = 1.0
    base = E.fit_baseline(S, 0, 10)
    evs = E.detect_events(S, base) + BD.detect_body_events(S, base)
    kinds = {e.kind for e in evs}
    assert "abrupt_smile_drop" in kinds
    assert "appeasement_smile" in kinds
    assert "rapid_nod_appease" in kinds
    assert "chin_tuck" in kinds
    assert "postural_freeze" in kinds


def test_vdr_and_psychology_layer_and_schema():
    S = fake_S(600, 30.0)
    S["_has_audio"] = True
    act = np.zeros(600)
    act[300:] = 0.85  # speaking second half
    S["eye_contact"][:300] = 0.80  # listening
    S["eye_contact"][300:] = 0.32  # drops while speaking -> VDR = 0.40 (low)
    evs = [
        E.Event("uptalk", 11.0, 13.0, 2.5),
        E.Event("appeasement_smile", 13.5, 14.5, 0.5),
        E.Event("pacifying_neck", 14.0, 15.0, 1.0),
        E.Event("blink_load_release", 15.0, 17.0, 3.0),
        E.Event("answer_delay", 10.0, 11.5, 1.5),
        E.Event("verbal_mismatch", 16.0, 17.0, 10.0),
        E.Event("shoulder_shrug_one", 16.2, 16.8, 4.5),
    ]
    pres = PS.analyse_presence_and_intent(S, evs, act, {"uptalk_share": 0.6, "downward_inflection_share": 0.1})
    vdr = pres["executive_presence"]["visual_dominance_ratio"]
    assert vdr is not None and 0.35 <= vdr <= 0.45

    R_mock = {
        "S": S, "events": evs, "predictions": {"events": []},
        "quality": {"face_reliability": 0.9}, "presence": pres, "physiology": {},
    }
    psy = PSY.synthesise_psychology(R_mock)
    cids = {c["id"] for c in psy["constructs"]}
    assert "deferential_pattern" in cids
    assert "cognitive_effort" in cids
    assert "channel_incongruence" in cids
    assert all(c["min_purpose"] and c["conclusions"] and c["practical_action"] for c in psy["constructs"])

    schema = PSY.export_knowledge_schema()
    assert len(schema["indicators"]) >= 50
    assert len(schema["psychological_constructs"]) == 15
    assert "scientific_rules" in schema


def test_v3_facial_dynamics_kinetics_social_liwc_and_cinema():
    n, fps = 600, 30.0
    t = np.arange(n) / fps
    S = body_S(n, fps)
    S["face_px"] = np.full(n, 220.0)
    S["_face_c"] = np.tile([300.0, 320.0], (n, 1))
    S["head_yaw"][300:450] = -25.0  # short-siding on left side looking left
    S["head_speed"] = np.full(n, 4.0)
    S["speech"] = np.zeros(n)

    # 1. Facial dynamics (prolonged smile + luminance-corrected pupil dilation + eyelid flutter)
    blend = np.full((n, 52), 0.04, np.float32)
    blend[100:260, X.BS["mouthSmileLeft"]] = 0.65
    blend[100:260, X.BS["mouthSmileRight"]] = 0.50
    blend[300:340, X.BS["cheekPuff"]] = 0.60
    S["smile"] = 0.5 * (blend[:, X.BS["mouthSmileLeft"]] + blend[:, X.BS["mouthSmileRight"]])
    face = np.zeros((n, 478, 3), np.float32)
    face[:, 33, :2] = [250, 300]; face[:, 263, :2] = [350, 300]
    face[:, 98, :2] = [285, 340]; face[:, 327, :2] = [315, 340]
    face[380:410, 327, 0] = 335  # nostril flare
    eye_m = np.tile([0.40, 120.0, 0.04, 1.0], (n, 1)).astype(np.float32)
    eye_m[420:480, 0] = 0.62  # pupil dilates at constant luma!
    neck_m = np.zeros((n, 5), np.float32)
    neck_m[200:220, 0] = 2.5  # swallow vertical flow
    neck_m[:, 4] = 0.5
    neck_m[460:490, 4] = 1.6  # platysma tension
    scene_m = np.tile([90.0, 72.0, 20.0, 8.5, 0.4, 0.0], (n, 1)).astype(np.float32)
    d_mock = {"t": t, "blend": blend, "face": face, "eye_metrics": eye_m, "neck_metrics": neck_m,
              "scene_metrics": scene_m, "W": 1280, "H": 720}

    fd_evs, fd_m = FD.analyse_facial_dynamics(d_mock, S)
    fd_kinds = {e.kind for e in fd_evs}
    assert "prolonged_apex_smile" in fd_kinds
    assert "pupil_dilation" in fd_kinds
    assert "au21_platysma" in fd_kinds
    assert fd_m["hemiface_label"] == "left_hemiface_dominant"

    # 2. Lower body torque + proxemics
    P = np.zeros((n, 33, 4), np.float32)
    P[:, :, 3] = 0.9
    P[:, 11, :2] = [340, 420]; P[:, 12, :2] = [260, 420]
    P[:, 23, :3] = [340, 620, 90]; P[:, 24, :3] = [260, 620, -90]  # pelvis turned strongly away!
    P[:, 27, :2] = [305, 840]; P[:, 28, :2] = [295, 840]  # ankle lock
    d_mock["pose"] = P
    lb_evs, lb_m = KN.analyse_lower_body_and_gait(d_mock, S)
    lb_kinds = {e.kind for e in lb_evs}
    assert "body_torque" in lb_kinds and "ankle_lock" in lb_kinds

    # 3. Social gaze network & alliance check (3 people)
    pt = np.zeros((n, 3, 14), np.float32)
    pt[:, 0, 0] = 250; pt[:, 1, 0] = 640; pt[:, 2, 0] = 1000
    pt[:, :, 2] = 180.0
    # Person 1 talks (oscillating mouth gap), Person 0 turns right (yaw > 20) toward Person 2!
    pt[:, 1, 13] = 0.05 + 0.04 * np.sin(2 * np.pi * 4.0 * t)
    pt[100:140, 0, 3] = 28.0
    S["_people_tracks"] = pt
    sc_evs, sc_m = SC.analyse_social_dynamics(S)
    assert sc_m["available"] and sc_m["alliance_checks"] >= 1

    # 4. LIWC psycholinguistics (EN + RU distancing, convincing marker, sentiment clash)
    tr = [
        {"t0": 1.0, "t1": 3.0, "speaker": "other", "is_question": True, "text": "Did you break the server yesterday?"},
        {"t0": 3.5, "t1": 6.5, "speaker": "subject", "text": "Honestly, mistakes were made and that person did not check it. Everything is great!", "words": []},
    ]
    S["brow_furrow"][105:195] = 0.55
    pl_evs, pl_m = PL.analyse_psycholinguistics(tr, S, [])
    pl_kinds = {e.kind for e in pl_evs}
    assert "convincing_marker" in pl_kinds
    assert "linguistic_distancing" in pl_kinds
    assert "non_contracted_denial" in pl_kinds
    assert "sentiment_modality_clash" in pl_kinds

    # 5. Cinematography + laryngeal swallow
    cn_evs, cn_m = CN.analyse_cinematography_and_subvisuals(d_mock, S)
    cn_kinds = {e.kind for e in cn_evs}
    assert "short_siding_framing" in cn_kinds
    assert "dutch_tilt" in cn_kinds
    assert "laryngeal_swallow" in cn_kinds
    assert cn_m["lighting"]["lighting_style"] == "high-contrast / chiaroscuro"




def _face_box_pts(x0, y0, x1, y1, n=478):
    rng = np.random.default_rng(0)
    pts = np.zeros((n, 3), np.float32)
    pts[:, 0] = rng.uniform(x0, x1, n)
    pts[:, 1] = rng.uniform(y0, y1, n)
    return pts


def test_phantom_hand_on_face_is_dropped_real_hand_kept():
    N = 3
    face = np.stack([_face_box_pts(100, 100, 200, 220)] * N)
    hands = np.full((N, 2, 21, 3), np.nan, np.float32)
    pose = np.full((N, 33, 4), np.nan, np.float32)
    rng = np.random.default_rng(1)
    # frame 0: "hand" entirely inside the face, no wrist near -> phantom
    hands[0, 0, :, 0] = rng.uniform(120, 180, 21); hands[0, 0, :, 1] = rng.uniform(140, 200, 21)
    # frame 1: tiny blob at the ear, no wrist -> phantom
    hands[1, 0, :, 0] = rng.uniform(200, 215, 21); hands[1, 0, :, 1] = rng.uniform(140, 160, 21)
    # frame 2: real hand on the mouth, wrist on the chest (pose wrist visible near it) -> kept
    hands[2, 0, :, 0] = rng.uniform(120, 180, 21); hands[2, 0, :, 1] = rng.uniform(170, 300, 21)
    hands[2, 0, 0] = [150, 300, 0]
    pose[2, 15] = [152, 305, 0, 0.9]
    d = {"hands": hands, "face": face, "pose": pose}
    assert SG.drop_phantom_hands(d) == 2
    assert np.isnan(d["hands"][0, 0, 0, 0]) and np.isnan(d["hands"][1, 0, 0, 0])
    assert np.isfinite(d["hands"][2, 0, 0, 0])
    assert SG.drop_phantom_hands(d) == 0  # idempotent


def test_whisper_falls_back_to_cached_english_model():
    tried = []

    class FakeModel:
        def __init__(self, name, **kw):
            tried.append(name)
            if name != "base.en":
                raise OSError("not cached")

    m = TR._load_whisper(FakeModel, "base", None, log=lambda *_: None)
    assert isinstance(m, FakeModel) and tried == ["base", "base.en"]
    tried.clear()
    TR._load_whisper(FakeModel, "base", "en", log=lambda *_: None)
    assert tried == ["base.en"]


def test_shot_cuts_use_frame_change_not_face_hops():
    n = 100
    t = np.arange(n) / 10.0
    fh = np.full(n, 100.0)
    fh[::7] = 40.0                      # tracked face hops between people: not cuts
    S = {"t": t, "face_h": fh, "face_present": np.ones(n), "_face_c": np.zeros((n, 2))}
    scene = np.zeros((n, 6), np.float32)
    scene[:, 0] = 100 + np.random.default_rng(0).normal(0, 0.3, n)
    scene[50:, 0] += 30                 # one real cut at frame 50
    scene[:, 1], scene[:, 2] = 40, 5
    cut = BD.shot_cuts(S, scene)
    assert list(np.where(cut)[0]) == [50]
