"""Stage 4: everything -> a structured evidence pack for humans & LLMs.

Outputs:
  report.json  full structured data (events, hotspots, presence scorecard, predisposition, physiology, voice, speech, timeline)
  report.md    compact ~1.5-4k token brief tailored for a small LLM + analyst.md
  report.html  self-contained interactive timeline dashboard with synced video playback
  frames/      hotspot keyframes for visual double-checking
"""
from __future__ import annotations

import json
import os

import numpy as np

from . import body as BD
from . import cinema as CN
from . import events as E
from . import facial_dynamics as FD
from . import hands as HN
from . import kinetics as KN
from . import lips as L
from . import physiology as PH
from . import predict as PR
from . import presence as PS
from . import profiles as PF
from . import psychology as PSY
from . import psycholinguistics as PL
from . import signals as SG
from . import social as SC
from . import transcript as TR
from . import voice as VC

TIMELINE_SIGNALS = [
    "blink_rate", "gaze_off", "eye_contact", "head_yaw", "head_pitch", "head_jitter",
    "smile", "duchenne", "contempt_asym", "brow_raise", "brow_furrow", "lip_press",
    "lip_corner_down", "face_touch", "gesture_energy", "fidget", "speech",
    "lean", "torso_yaw", "ventral_fronting", "posture_expansion", "palm_up",
    "pitch_hz", "voice_db", "voice_hnr", "face_redness", "breath_signal",
]


def quality(S: dict) -> dict:
    fpx = S["face_px"]
    pres = S["face_present"]
    yaw = np.abs(S["head_yaw"])
    med_px = float(np.nanmedian(fpx)) if np.isfinite(fpx).any() else 0.0
    q_face = float(np.clip((med_px - 60) / 140, 0, 1)) * float(pres.mean())
    frontal = float(np.nanmean(yaw < 30)) if np.isfinite(yaw).any() else 0.0
    hands = float((S["hands_visible"] > 0).mean())
    fps = 1.0 / max(1e-6, float(np.median(np.diff(S["t"])))) if len(S["t"]) > 1 else 30.0
    notes = []
    if med_px < 120:
        notes.append(f"face is small ({med_px:.0f}px high): micro-expressions and lip shapes are unreliable")
    if frontal < 0.7:
        notes.append("head often turned >30 deg: gaze and lip readings degrade")
    if fps < 20:
        notes.append(f"low frame rate ({fps:.0f} fps): blinks and taps may be missed")
    if hands < 0.2:
        notes.append("hands rarely visible: gesture/phone analysis limited")
    if "_au_backend" in S:
        notes.append(f"facial AU backend: {S['_au_backend']}")
    n_people = int(S["_people_tracks"].shape[1]) if "_people_tracks" in S else 1
    return {
        "face_px_median": round(med_px, 1),
        "face_found_share": round(float(pres.mean()), 3),
        "frontal_share": round(frontal, 3),
        "hands_visible_share": round(hands, 3),
        "fps": round(fps, 1),
        "people_tracked": n_people,
        "face_reliability": round(q_face * (0.5 + 0.5 * frontal), 2),
        "lip_reliability": round(float(np.clip((med_px - 100) / 200, 0, 1)) * frontal, 2),
        "notes": notes,
    }


def analyse(
    d: dict,
    baseline: tuple[float, float] | None = None,
    transcript: list | None = None,
    audio: bool = True,
    profile: str | PF.Profile | None = None,
    auto_asr: bool = False,
    asr_lang: str | None = None,
    asr_cache: str | None = None,
) -> dict:
    prof = profile if isinstance(profile, PF.Profile) else PF.get_profile(profile)
    SG.drop_phantom_hands(d)
    S = SG.compute(d)
    t = S["t"]
    BD.compute_body(d, S)
    act = L.speech_activity(S)
    S["speech"] = act
    own = act > 0.25

    if audio and prof.enable_voice:
        VC.compute_voice(d, S)
    else:
        _no_voice(S)

    # Built-in ASR when requested by CLI or profile and no external transcript supplied
    tr_raw = transcript
    if not tr_raw and (auto_asr or prof.enable_asr) and S.get("_has_audio") and d.get("video") and os.path.exists(d["video"]):
        tr_raw = TR.transcribe(d["video"], lang=asr_lang, cache_path=asr_cache)

    # Audio-visual speaker attribution, question detection, speech rate & fillers
    tr_enriched, tr_evs, tr_metrics = TR.analyse_transcript(tr_raw or [], S, act)

    # Keep pitch/loudness/HNR only while the subject's lips move (prevents interviewer spillover)
    for k in ("pitch_hz", "voice_db", "voice_hnr"):
        if k in S:
            S[k] = np.where(own, S[k], np.nan)

    base = E.fit_baseline(S, *(baseline or (None, None)), speaking=own)
    evs = E.detect_events(S, base, speaking=own)
    evs += E.blink_bursts(S, base)
    if prof.enable_body:
        evs += BD.detect_body_events(S, base)
    if prof.enable_hands:
        evs += HN.detect_hand_behavior_events(S, act)

    voice_metrics = {}
    if S.get("_has_audio"):
        v_evs, voice_metrics = VC.detect_voice_events(S, base, act, transcript=tr_enriched)
        evs += v_evs
    evs += tr_evs
    evs += E.detect_verbal_nonverbal_mismatches(evs, tr_enriched)

    # Subtle physiology: breathing, quality-gated rPPG, facial flushing
    phys_info = {}
    if prof.enable_physiology:
        p_evs, phys_info = PH.analyse_physiology(S, base)
        evs += p_evs

    # v3 Domain modules: extended FACS/oculomics, lower-body/gait/proxemics/haptics, social graph,
    # deep acoustics + LIWC psycholinguistics, cinematography & sub-visuals
    fd_info = {}
    if prof.enable_facial_dynamics:
        fd_evs, fd_info = FD.analyse_facial_dynamics(d, S, base)
        evs += fd_evs

    kin_info = {}
    if prof.enable_kinetics:
        lb_evs, lb_info = KN.analyse_lower_body_and_gait(d, S)
        fh_evs, fh_info = KN.analyse_fine_hands_and_objects(d, S, act)
        px_evs, px_info = KN.analyse_proxemics_and_haptics(d, S)
        evs += lb_evs + fh_evs + px_evs
        kin_info = {"lower_body": lb_info, "fine_hands_objects": fh_info, "proxemics_haptics": px_info}

    soc_info = {}
    if prof.enable_social:
        sc_evs, soc_info = SC.analyse_social_dynamics(S, tr_enriched)
        evs += sc_evs

    pl_info = {}
    if prof.enable_psycholinguistics:
        da_evs, da_info = PL.analyse_deep_acoustics(S, act)
        li_evs, li_info = PL.analyse_psycholinguistics(tr_enriched, S, evs)
        evs += da_evs + li_evs
        pl_info = {"deep_acoustics": da_info, "liwc": li_info}

    cin_info = {}
    if prof.enable_cinema or "scene_metrics" in d:
        cn_evs, cin_info = CN.analyse_cinematography_and_subvisuals(d, S, base)
        evs += cn_evs

    S["blink_rate"] = E.blink_rate_series(S)
    segs = L.speech_segments(S, act)
    ec = S.get("eye_contact")
    bf = S.get("brow_furrow")
    for (a0, a1), (b0, b1) in zip(segs, segs[1:]):
        gap = b0 - a1
        if 0.6 <= gap <= 4.0:
            sel_g = (t >= a1) & (t <= b0)
            steady_ec = bool(ec is not None and sel_g.any() and np.isfinite(ec[sel_g]).any() and float(np.nanmean(ec[sel_g])) >= 0.60)
            calm_brow = bool(bf is None or not sel_g.any() or not np.isfinite(bf[sel_g]).any() or float(np.nanmean(bf[sel_g])) < 0.22)
            if 0.6 <= gap <= 2.2 and steady_ec and calm_brow:
                evs.append(E.Event("power_pause", a1, b0, gap, {"note": "poised silent pause with steady eye contact"}))
            elif gap >= 0.8:
                evs.append(E.Event("speech_pause", a1, b0, gap))

    P = L.viseme_probs(d, S, act)
    speech = []
    for a, b in segs:
        sel = (t >= a) & (t <= b)
        track = L.viseme_track(P[sel], t[sel])
        speech.append({
            "t0": round(a, 2), "t1": round(b, 2),
            "syllables_seen": L.count_syllables(S, a, b),
            "visemes": "".join(v for v, _, _ in track if v != "_"),
        })

    # Phone summary only when profile enables phone OR tracks actually contain phone detections
    if prof.enable_phone or float(S["phone_visible"].mean()) >= 0.02:
        ph = HN.phone_summary(S)
        evs += ph["actions"] + ph["typing"]
    else:
        ph = {"actions": [], "typing": [], "phone_visible_share": 0.0,
              "looking_at_phone_share": 0.0, "hand_states": {}}

    evs.sort(key=lambda e: e.t0)
    hots = E.hotspots(evs)

    # Link hotspots to preceding questions (within 0..6 s after a question ended)
    q_list = tr_metrics.get("questions", [])
    for h in hots:
        for q in q_list:
            if 0.0 <= h.t0 - q["t1"] <= 6.0:
                h.detail["after_question"] = q["text"][:100]
                h.detail["question_lag_s"] = round(h.t0 - q["t1"], 1)
                break

    pred = PR.run(S, act)

    presence_pack = {}
    if prof.enable_presence:
        presence_pack = PS.analyse_presence_and_intent(S, evs, act, voice_metrics, tr_metrics)

    # 1-second timeline
    tl = []
    step = 1.0
    for s0 in np.arange(t[0], t[-1], step):
        sel = (t >= s0) & (t < s0 + step)
        if not sel.any():
            continue
        row = {"t": round(float(s0), 1)}
        for n in TIMELINE_SIGNALS:
            if n not in S:
                continue
            v = S[n][sel]
            row[n] = None if np.isnan(v).all() else round(float(np.nanmean(v)), 3)
        tl.append(row)

    out = {
        "S": S, "P": P, "base": base, "events": evs, "hotspots": hots, "speech": speech,
        "phone": ph, "timeline": tl, "quality": quality(S), "transcript": tr_enriched,
        "transcript_metrics": tr_metrics, "voice_metrics": voice_metrics,
        "physiology": phys_info, "presence": presence_pack, "predictions": pred,
        "facial_dynamics": fd_info, "kinetics": kin_info, "social": soc_info,
        "psycholinguistics": pl_info, "cinema": cin_info,
        "profile": prof.name,
    }
    out["psychology"] = PSY.synthesise_psychology(out)
    return out


def _no_voice(S: dict):
    n = len(S["t"])
    for k in ("voice_db", "pitch_hz", "voice_hnr"):
        S[k] = np.full(n, np.nan)
    for k in ("voice_hf", "voiced", "sound"):
        S[k] = np.zeros(n)
    S["_has_audio"] = False
    S["_audio_10ms"] = None


def _fmt_t(x):
    m, s = divmod(float(x), 60)
    return f"{int(m)}:{s:04.1f}"


EVENT_TEXT = {
    "smile": "smile", "duchenne": "eye-smile (genuine-type)", "smile_asym": "one-sided smile",
    "contempt_asym": "unilateral smirk (AU14)",
    "brow_raise": "brows up", "eyebrow_flash": "eyebrow flash (recognition/openness)",
    "brow_inner": "inner brows up (worry marker)", "brow_furrow": "brow furrow",
    "lip_press": "lips pressed", "lip_suck": "lips rolled in",
    "lip_corner_down": "lip corners down", "chin_raise": "chin raise",
    "nose_wrinkle": "nose wrinkle", "lip_stretch": "lips stretched sideways",
    "jaw_clench": "jaw tension", "eye_wide": "eyes widen", "eye_squint": "eyes narrow",
    "upper_lower_mismatch": "upper/lower face mismatch (forced smile)",
    "abrupt_smile_drop": "abrupt smile drop (off-switch mask)",
    "appeasement_smile": "appeasement smile (after tension)",
    "verbal_mismatch": "verbal/head mismatch",
    "fidget": "finger fidget", "shoulder_raise": "shoulders rise",
    "gaze_away": "looks away", "gaze_dart_burst": "rapid eye darts",
    "visual_block": "prolonged eye closure (visual block)",
    "nod": "nod", "rapid_nod_appease": "rapid micro-nodding (appeasement)",
    "head_shake": "head shake", "head_tilt": "receptive head tilt",
    "chin_tuck": "chin tuck (guarded scrutiny)", "chin_lift": "chin lift (status/assertive)",
    "postural_freeze": "postural freeze (rigidity)",
    "face_touch": "touches face", "pacifying_neck": "neck/collar soothing touch",
    "steepling": "steepling hands (calm authority)", "hand_clasp_wring": "hands clasped/wringing",
    "baton_accent": "baton accent (rhythmic emphasis)", "illustrator_drop": "gesture drop during speech (load)",
    "arms_crossed": "arms crossed", "hands_still": "hands freeze", "gesture": "gestures",
    "blink_burst": "blink burst", "blink_suppression": "blink suppression (high focus)",
    "blink_load_release": "blink suppression -> burst (load release)",
    "speech_pause": "pause in speech", "power_pause": "poised silent pause (power pause)",
    "answer_delay": "silence before talking",
    "filler_burst": "filler/disfluency burst", "speech_faster": "speech speeds up",
    "speech_slower": "speech slows down",
    "pre_speech_inhale": "sharp pre-speech inhale", "deep_breath_sigh": "deep breath / sigh",
    "breath_hold": "breath hold", "facial_flush": "facial flushing (redness rise)",
    "tap": "tap", "double_tap": "double tap", "long_press": "long press",
    "scroll": "scroll", "swipe": "swipe", "pinch": "pinch", "spread": "spread", "typing": "typing",
    "lean_in": "leans in", "lean_back": "leans back", "micro_recoil": "micro-recoil (pull back)",
    "body_turn": "turns body away (blading)", "posture_shift": "shifts posture",
    "posture_expand": "posture opens/expands", "posture_collapse": "posture contracts/slumps",
    "shoulder_shrug_one": "one-shoulder shrug (low commitment)", "shrug": "shrug",
    "palms_up": "palms up", "pitch_up": "voice pitch up", "voice_louder": "voice louder",
    "voice_quieter": "voice quieter", "voice_strain": "voice strain (HNR drop)",
    "vocal_fry": "vocal fry (creaky register)",
    "uptalk": "upward pitch ending (uptalk)", "downward_inflection": "downward pitch ending (authority)",
    "predict_speak": "predicted: about to speak", "predict_touch": "predicted: hand to face/neck",
    "predict_turn_take": "predicted: ready to take turn", "predict_disengage": "predicted: about to disengage",
    "au10_disgust_lip": "upper lip raise (AU10 disgust)", "au21_platysma": "neck platysma tension (AU21)",
    "au23_lip_tighten": "lip tighten (AU23)", "au36_tongue_cheek": "tongue-in-cheek / puff (AU36)",
    "au38_nostril_flare": "nostril flare (AU38)", "brow_unilateral": "single eyebrow raise (skepticism)",
    "prolonged_apex_smile": "prolonged held smile (>=4s mask)", "pupil_dilation": "pupil dilation (luminance-adjusted)",
    "ocular_wetness_rise": "watery eyes / tear sheen", "eyelid_flutter": "eyelid flutter (half-blinks)",
    "sclera_exposure": "wide eyes (sclera exposure)", "body_torque": "body torque (head vs hips/feet split)",
    "leg_crossed": "legs crossed", "figure_four_legs": "figure-4 leg pose (competitive)",
    "ankle_lock": "ankles locked (restrained tension)", "foot_bounce": "foot bounce / heel tap",
    "hesitation_step": "hesitation step mid-walk", "weight_shift": "weight shift",
    "palm_down": "palm down (commanding/calming)", "finger_point": "finger point (directive)",
    "fist_clench": "fist clench", "hand_tremor": "hand micro-tremor (4-11 Hz)",
    "object_barrier": "object barrier on chest line", "object_adaptor": "fiddling with object/prop",
    "proxemic_approach": "steps/leans closer", "proxemic_retreat": "pulls/steps away",
    "interpersonal_touch": "interpersonal touch", "competitive_interruption": "competitive interruption",
    "alliance_check": "alliance check (glanced at 3rd person)", "laugh_gaze_target": "looked at partner while laughing",
    "trailing_off": "voice trails off at ending", "vocal_tremor": "vocal tremor (4-11 Hz)",
    "laughter": "laughter", "throat_clear_or_click": "throat clear / dry-mouth click",
    "convincing_marker": "convincing marker ('honestly/believe me')",
    "linguistic_distancing": "linguistic distancing (passive/impersonal)",
    "non_contracted_denial": "non-contracted denial ('did NOT')", "question_echoing": "echoed question before answering",
    "sentiment_modality_clash": "words vs facial tension clash",
    "short_siding_framing": "short-siding framing (trapped edge)", "dutch_tilt": "Dutch tilt (angled horizon)",
    "dolly_push_in": "camera push-in", "dolly_pull_out": "camera pull-out",
    "perspiration_sheen": "forehead sheen rise", "soundscape_drop": "sudden audio silence/vacuum",
    "laryngeal_swallow": "throat swallow (larynx motion)", "facial_pallor": "facial pallor (redness drop)",
}


def to_markdown(R: dict, title: str = "") -> str:
    q, base = R["quality"], R["base"]
    S = R["S"]
    lines = [f"# Behaviour evidence{(': ' + title) if title else ''}", ""]
    dur = float(S["t"][-1] - S["t"][0])
    b_mode = "auto-selected cleanest window" if getattr(base, "auto_selected", False) else "manual window"
    dual = " + dual talk/listen baseline" if getattr(base, "med_talk", None) else ""
    lines.append(f"Clip: {dur:.1f} s | Profile: `{R.get('profile', 'interview')}` | People tracked: {q['people_tracked']}.")
    lines.append(f"Baseline: {_fmt_t(base.t0)}-{_fmt_t(base.t1)} ({b_mode}{dual}). "
                 f"Face reliability {q['face_reliability']}, lip reliability {q['lip_reliability']} (0-1).")
    for n in q["notes"]:
        lines.append(f"- quality: {n}")

    lines += ["", "## Baseline (how this person normally looks)",
              f"blink rate {base.blink_rate:.0f}/min; eye contact {base.med.get('eye_contact', 0)*100:.0f}%; "
              f"smile {base.med['smile']:.2f}; brow furrow {base.med['brow_furrow']:.2f}; "
              f"lip press {base.med['lip_press']:.2f}; head yaw {base.med['head_yaw']:+.0f} deg, "
              f"pitch {base.med['head_pitch']:+.0f} deg; hand movement {base.med['gesture_energy']:.2f} sw/s."]

    # Executive Presence & Predisposition sections
    pres = R.get("presence") or {}
    ep = pres.get("executive_presence")
    if ep:
        d = ep["dimensions"]
        dim_str = ", ".join(f"{k.replace('_', ' ')} {v}/100" for k, v in d.items() if v is not None)
        vdr_s = f" | Visual Dominance Ratio {ep['visual_dominance_ratio']}" if ep.get("visual_dominance_ratio") is not None else ""
        lines += ["", f"## Executive presence & composure ({ep['overall']}/100){vdr_s}", dim_str]
        if ep.get("coaching_tips"):
            for tip in ep["coaching_tips"]:
                lines.append(f"- coach: {tip}")

    pred_prof = pres.get("predisposition")
    if pred_prof:
        lines += ["", "## Predisposition & interpersonal state (probabilistic, baseline-relative)",
                  f"openness/receptivity {pred_prof['openness_receptivity']}/100; "
                  f"cognitive load {pred_prof['cognitive_load']}/100; "
                  f"channel congruence {pred_prof['channel_congruence']}/100."]
        dy = pred_prof.get("dyadic_rapport") or {}
        if dy.get("available"):
            lines.append(f"- dyadic rapport ({dy['co_visible_s']}s co-visible): mirroring {dy['mirroring_index']}, "
                         f"rhythm: {dy['rhythm_leader']} (lag {dy['sync_lag_s']:+.2f}s), channels {dy['channels']}")

    # Psychological interpretation layer
    psy = R.get("psychology") or {}
    if psy.get("constructs"):
        lines += ["", "## Psychological interpretation layer (working hypotheses, not verdicts)"]
        for c in psy["constructs"][:6]:
            ev_s = ", ".join(c["evidence"][:5])
            lines.append(f"- **{c['title']}** ({c['level']}, {c['score']}/100, conf {c['confidence']}): {c['conclusions'][0]}")
            lines.append(f"  purpose: {c['min_purpose']} | evidence: {ev_s}")
            lines.append(f"  alternatives: {'; '.join(c['alternative_explanations'][:2])} | action: {c['practical_action']}")

    # Voice & speech metrics
    vm = R.get("voice_metrics") or {}
    tm = R.get("transcript_metrics") or {}
    if S.get("_has_audio") and (vm or tm):
        parts = []
        if vm.get("pitch_mean_hz"):
            parts.append(f"pitch {vm['pitch_mean_hz']} Hz (CV {vm.get('pitch_cv')})")
        if vm.get("hnr_db") is not None:
            parts.append(f"clarity HNR {vm['hnr_db']} dB")
        if vm.get("jitter_pct") is not None:
            parts.append(f"jitter {vm['jitter_pct']}% / shimmer {vm.get('shimmer_pct')}%")
        if vm.get("downward_inflection_share") is not None:
            parts.append(f"downward endings {vm['downward_inflection_share']*100:.0f}% / uptalk {(vm.get('uptalk_share') or 0)*100:.0f}%")
        if tm.get("subject_wpm"):
            parts.append(f"pace {tm['subject_wpm']} WPM")
        if tm.get("disfluency_per_min") is not None:
            parts.append(f"fillers/repeats {tm['disfluency_per_min']}/min")
        if parts:
            lines += ["", "## Voice & speech rhythm (subject's own speech only)", "; ".join(parts)]

    # Physiology
    ph_info = R.get("physiology") or {}
    br = ph_info.get("breathing") or {}
    rp = ph_info.get("rppg") or {}
    if br.get("available") or rp.get("rppg_available"):
        p_parts = []
        if br.get("available") and br.get("breath_rpm"):
            p_parts.append(f"breathing ~{br['breath_rpm']} breaths/min (still share {br['still_share']})")
        if rp.get("rppg_available"):
            tr_txt = f", trend {rp['hr_trend']} ({rp.get('hr_delta_bpm', 0):+.1f} BPM)" if rp.get("hr_trend") else ""
            p_parts.append(f"rPPG pulse ~{rp['hr_bpm']} BPM (quality {rp['rppg_quality']}{tr_txt})")
        if p_parts:
            lines += ["", "## Subtle physiology (quality-gated)", "; ".join(p_parts)]

    # Cinema, LIWC & Social summary sections
    cin = R.get("cinema") or {}
    if cin.get("camera"):
        cam = cin["camera"]
        lgt = cin.get("lighting") or {}
        edt = cin.get("editing") or {}
        subv = cin.get("subvisual") or {}
        c_parts = [f"shot {cam.get('shot_scale')}", f"angle {cam.get('camera_elevation')}"]
        if lgt.get("lighting_style"):
            c_parts.append(f"lighting {lgt['lighting_style']} ({lgt.get('color_temp', 'neutral')})")
        if edt.get("cut_count"):
            c_parts.append(f"{edt['cut_count']} cuts (ASL {edt['average_shot_length_s']}s)")
        if subv.get("swallows_detected"):
            c_parts.append(f"throat swallows x{subv['swallows_detected']}")
        if subv.get("carotid_bpm"):
            c_parts.append(f"carotid pulse ~{subv['carotid_bpm']} BPM")
        if subv.get("rppg_hrv_rmssd_ms"):
            c_parts.append(f"HRV RMSSD {subv['rppg_hrv_rmssd_ms']} ms")
        lines += ["", "## Cinematography & sub-visuals", "; ".join(c_parts)]

    pl = R.get("psycholinguistics") or {}
    liwc = pl.get("liwc") or {}
    if liwc.get("available"):
        prn = liwc["pronouns_per_100w"]
        lag = f"; expr-word lag {liwc['expression_word_lag_ms']:+d}ms" if liwc.get("expression_word_lag_ms") is not None else ""
        lines += ["", "## Psycholinguistics (LIWC)",
                  f"pronouns/100w I={prn['I']} We={prn['We']} You={prn['You']}; distancing {liwc['distancing_score']}/100; "
                  f"TTR {liwc['lexical_diversity_ttr']}; certainty {liwc['certainty_count']} vs hedging {liwc['hedging_count']}{lag}"]

    soc = R.get("social") or {}
    if soc.get("available"):
        lines += ["", "## Group gaze network & social dynamics",
                  f"people {soc['people_tracked']}; attention center: person {soc['attention_center_person']}; "
                  f"mutual gaze {soc['mutual_gaze_share']}; alliance checks {soc['alliance_checks']}; "
                  f"blink synchrony {soc['blink_synchrony']}"]

    # Counts per kind (after baseline)
    evs = [e for e in R["events"] if e.kind != "blink"]
    after = [e for e in evs if e.t0 > base.t1]
    lines += ["", "## Counts after baseline (per minute)"]
    span = max(1e-6, (S["t"][-1] - base.t1) / 60)
    span_b = max(1e-6, (base.t1 - base.t0) / 60)
    kinds = sorted({e.kind for e in evs})
    rows = []
    for k in kinds:
        a = sum(1 for e in after if e.kind == k) / span
        b = sum(1 for e in evs if e.kind == k and e.t0 <= base.t1) / span_b
        rows.append(f"{EVENT_TEXT.get(k, k)} {a:.1f} (baseline {b:.1f})")
    blinks = [e for e in R["events"] if e.kind == "blink"]
    ba = sum(1 for e in blinks if e.t0 > base.t1) / span
    rows.insert(0, f"blinks {ba:.0f} (baseline {base.blink_rate:.0f})")
    lines.append("; ".join(rows))

    if R["hotspots"]:
        lines += ["", "## Hotspots (3+ different tension/load signals within 3 s)"]
        for h in R["hotspots"]:
            sig = ", ".join(EVENT_TEXT.get(s, s) for s in h.detail["signals"])
            said = _said(R, h.t0 - 1, h.t1 + 1)
            q_ctx = f' [after Q +{h.detail["question_lag_s"]}s: "{h.detail["after_question"]}"]' if "after_question" in h.detail else ""
            lines.append(f"- {_fmt_t(h.t0)}-{_fmt_t(h.t1)}: {sig}{q_ctx}" + (f' | said: "{said}"' if said else ""))

    lines += ["", "## Event log (time, event, strength)"]
    for e in evs[:120]:
        extra = ""
        if "region" in e.detail:
            extra = f" ({e.detail['region']})"
        elif "direction" in e.detail:
            extra = f" ({e.detail['direction']})"
        elif "side" in e.detail:
            extra = f" ({e.detail['side']})"
        elif "cue" in e.detail:
            extra = f" ({e.detail['cue']})"
        elif e.kind == "typing":
            extra = f" ({e.detail['taps']} taps, {e.detail['taps_per_s']}/s)"
        lines.append(f"{_fmt_t(e.t0)} {EVENT_TEXT.get(e.kind, e.kind)}{extra} {e.strength:.1f}")
    if len(evs) > 120:
        lines.append(f"... {len(evs) - 120} more in report.json")

    if R["speech"]:
        lines += ["", "## Lips (visible speech)",
                  "viseme letters: " + "; ".join(f"{k}={v}" for k, v in L.VISEME_INFO.items() if k != "_"),
                  "To test what was said (EN or RU), propose candidate phrases and run: "
                  "python -m fengine lips <tracks.npz> --t0 A --t1 B --cand \"...\" --cand \"...\""]
        for s in R["speech"][:60]:
            said = _said(R, s["t0"], s["t1"])
            lines.append(f"- {_fmt_t(s['t0'])}-{_fmt_t(s['t1'])}: ~{s['syllables_seen']} syllables, "
                         f"visemes {s['visemes'][:80]}" + (f' | audio: "{said}"' if said else ""))

    pr = R.get("predictions")
    if pr and pr["events"]:
        lines += ["", "## Short-term intention predictions (self-checked on this clip)"]
        for key, what in (
            ("speak", "starts talking within 1.5 s after lips part / inhale"),
            ("touch", "touches face/neck within 1.0 s after fast hand approach"),
            ("turn_take", "takes floor within 2.5 s after listening lean-in / hand lift"),
            ("disengage", "sustained look-away within 2.0 s after recoil / rapid gaze shift"),
        ):
            sc = pr.get(key) or {}
            if sc.get("n"):
                lines.append(f"- {what}: {sc['hits']}/{sc['n']} right (precision {sc['precision']}), "
                             f"caught {sc['caught']}/{sc['events']} (recall {sc['recall']}), "
                             f"median lead {sc['median_lead_s']} s; blind guess {sc['chance_precision']}")

    if not R["S"].get("_has_audio"):
        lines += ["", "Voice: no usable audio track."]
    else:
        lines += ["", "Voice: pitch/loudness/HNR counted only while the subject's lips move (audio may hold other voices)."]

    ph = R["phone"]
    if ph["phone_visible_share"] > 0.02 or ph["actions"]:
        lines += ["", "## Hands on phone",
                  f"phone visible {ph['phone_visible_share'] * 100:.0f}% of the time, looking at it "
                  f"{ph['looking_at_phone_share'] * 100:.0f}%."]
        c = {}
        for e in ph["actions"]:
            c[e.kind] = c.get(e.kind, 0) + 1
        lines.append("actions: " + ", ".join(f"{EVENT_TEXT.get(k, k)} x{v}" for k, v in sorted(c.items())))
        for e in ph["typing"]:
            lines.append(f"- typing {_fmt_t(e.t0)}-{_fmt_t(e.t1)}: {e.detail['taps']} taps, "
                         f"{ {True: 'two thumbs', False: 'one hand', None: 'from screen motion'}[e.detail['two_thumbs']] }, "
                         f"keyboard-zone share {e.detail['keyboard_zone_share']}")

    lines += ["", "## How to read this",
              "Compare with baseline, never with other people. One signal means nothing; look for clusters "
              "(hotspots) and for changes right after a question or topic shift. These are measurements of "
              "movement and acoustics, not of thoughts: describe what changed and offer possible reasons, "
              "never a verdict like 'lying'. Low reliability scores mean say less."]
    return "\n".join(lines) + "\n"


def _said(R, t0, t1):
    ws = [w["w"] for seg in R["transcript"] for w in seg.get("words", []) if t0 <= w["t0"] <= t1]
    if ws:
        return " ".join(ws).strip()
    txts = [seg.get("text", "") for seg in R["transcript"] if seg.get("t1", 0) >= t0 and seg.get("t0", 0) <= t1]
    return " ".join(txts).strip()


def to_json(R: dict) -> dict:
    base = R["base"]
    ph = R["phone"]
    return {
        "profile": R.get("profile", "interview"),
        "quality": R["quality"],
        "baseline": {
            "t0": base.t0, "t1": base.t1, "auto_selected": getattr(base, "auto_selected", False),
            "dual_state": bool(getattr(base, "med_talk", None)),
            "blink_rate_per_min": round(base.blink_rate, 1),
            "median": {k: round(v, 3) for k, v in base.med.items()},
            "spread": {k: round(v, 3) for k, v in base.mad.items()},
        },
        "presence": R.get("presence") or {},
        "psychology": R.get("psychology") or {},
        "facial_dynamics": R.get("facial_dynamics") or {},
        "kinetics": R.get("kinetics") or {},
        "social": R.get("social") or {},
        "psycholinguistics": R.get("psycholinguistics") or {},
        "cinema": R.get("cinema") or {},
        "voice_metrics": R.get("voice_metrics") or {},
        "transcript_metrics": R.get("transcript_metrics") or {},
        "physiology": R.get("physiology") or {},
        "events": [e.as_dict() for e in R["events"]],
        "hotspots": [e.as_dict() for e in R["hotspots"]],
        "speech": R["speech"],
        "transcript": R["transcript"],
        "phone": {
            "phone_visible_share": ph["phone_visible_share"],
            "looking_at_phone_share": ph["looking_at_phone_share"],
            "typing": [e.as_dict() for e in ph["typing"]],
        },
        "timeline": R["timeline"],
        "predictions": {k: (v if k != "events" else [e.as_dict() for e in v])
                        for k, v in (R.get("predictions") or {}).items()},
        "signal_info": {k: {"label": v[0], "meaning": v[1], "scale": v[2]} for k, v in SG.SIGNAL_INFO.items()},
        "active_indicator_guide": {
            k: PSY.INDICATOR_CATALOG[k]
            for k in sorted({e.kind.replace("micro_", "") for e in R["events"]})
            if k in PSY.INDICATOR_CATALOG
        },
        "viseme_info": L.VISEME_INFO,
    }


def save_frames(R: dict, video: str, outdir: str, max_n: int = 8):
    import cv2

    os.makedirs(outdir, exist_ok=True)
    cap = cv2.VideoCapture(video)
    paths = []
    for i, h in enumerate(R["hotspots"][:max_n]):
        tm = (h.t0 + h.t1) / 2
        cap.set(cv2.CAP_PROP_POS_MSEC, tm * 1000)
        ok, fr = cap.read()
        if ok:
            p = os.path.join(outdir, f"hotspot_{i + 1:02d}_{tm:06.1f}s.jpg")
            cv2.imwrite(p, fr, [cv2.IMWRITE_JPEG_QUALITY, 85])
            paths.append(p)
    cap.release()
    return paths


def write(R: dict, outdir: str, video: str | None = None, title: str = "", write_html: bool = True):
    os.makedirs(outdir, exist_ok=True)
    data = to_json(R)
    with open(os.path.join(outdir, "report.json"), "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1, ensure_ascii=False,
                  default=lambda o: o.item() if hasattr(o, "item") else str(o))
    md = to_markdown(R, title)
    with open(os.path.join(outdir, "report.md"), "w", encoding="utf-8") as f:
        f.write(md)
    if video and R["hotspots"]:
        save_frames(R, video, os.path.join(outdir, "frames"))
    if write_html:
        from . import html_report
        html_report.write_html(data, os.path.join(outdir, "report.html"), video=video, title=title)
    return md
