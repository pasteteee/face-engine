"""Executive presence, dignified composure coaching, predisposition & interpersonal rapport.

Translates raw kinematic, ocular, vocal and dyadic measurements into:
  1. Executive Presence & Composure Scorecard (0-100 across 5 evidence-backed dimensions)
     plus concrete, timestamped coaching advice ("how to appear calmer, clearer, more dignified").
  2. Predisposition & Relational State Profile (probabilistic, baseline-relative indices):
     - Openness / Receptivity vs Resistance
     - Cognitive Load & Effort
     - Channel Congruence (words vs head vs upper/lower face)
     - Dyadic Rapport & Mirroring (when 2+ people are tracked in the same clip)
"""
from __future__ import annotations

import warnings

import numpy as np

from .events import Event, runs, smooth


def _clip100(x: float) -> int:
    return int(round(float(np.clip(x, 0.0, 100.0))))


def _fmt_t(x: float) -> str:
    m, s = divmod(float(x), 60)
    return f"{int(m)}:{s:04.1f}"


def gesture_speech_synchrony(S: dict, act: np.ndarray) -> dict:
    """Measure how tightly hand gesture bursts align with vocal loudness peaks while speaking.
    Charismatic speakers time hand 'beats' with vocal emphasis (r ~ 0.25-0.60)."""
    if not S.get("_has_audio") or "gesture_energy" not in S or "voice_db" not in S:
        return {"available": False, "corr": None, "lag_s": None}
    t = S["t"]
    fps = 1.0 / max(1e-6, float(np.median(np.diff(t))))
    ge = S["gesture_energy"]
    db = S["voice_db"]
    ok = (act > 0.25) & np.isfinite(ge) & np.isfinite(db)
    if ok.sum() < max(20, int(fps * 2.0)):
        return {"available": False, "corr": None, "lag_s": None}

    g = smooth(np.nan_to_num(ge, nan=0.0), max(2, int(fps * 0.2)))[ok]
    v = smooth(np.nan_to_num(db, nan=-60.0), max(2, int(fps * 0.2)))[ok]
    if np.std(g) < 1e-4 or np.std(v) < 1e-4:
        return {"available": False, "corr": None, "lag_s": None}
    g = (g - g.mean()) / g.std()
    v = (v - v.mean()) / v.std()

    # Check lags within +-0.4 s (gestures naturally precede vocal stress by ~0.1-0.25 s)
    max_lag = min(int(fps * 0.4), len(g) // 4)
    best_r, best_lag = -1.0, 0
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            r = float(np.mean(g[:len(g) - lag] * v[lag:])) if lag > 0 else float(np.mean(g * v))
        else:
            r = float(np.mean(g[-lag:] * v[:len(v) + lag]))
        if r > best_r:
            best_r, best_lag = r, lag
    return {"available": True, "corr": round(best_r, 2), "lag_s": round(best_lag / fps, 2)}


def gaze_hold_at_endings(S: dict, act: np.ndarray) -> dict:
    """Check whether the speaker holds eye contact during the last 0.8 s of each statement
    (landing a point with steady gaze = conviction & dignity; looking down/away = undermining)."""
    t = S["t"]
    ec = S.get("eye_contact")
    if ec is None or not np.isfinite(ec).any():
        return {"utterances": 0, "held_share": None, "dropped_times": []}
    own = act > 0.25
    held = 0
    total = 0
    dropped = []
    for a, b in runs(own):
        if t[b - 1] - t[a] < 0.9:
            continue
        t_end = float(t[b - 1])
        tail = (t >= t_end - 0.8) & (t <= t_end)
        vals = ec[tail]
        vals = vals[np.isfinite(vals)]
        if len(vals) < 3:
            continue
        total += 1
        if float(np.mean(vals)) >= 0.55:
            held += 1
        else:
            dropped.append(round(t_end, 1))
    return {
        "utterances": total,
        "held_share": round(held / total, 2) if total else None,
        "dropped_times": dropped[:8],
    }


def dyadic_rapport(S: dict) -> dict:
    """When 2+ people are tracked simultaneously in `_people_tracks` (N, P, 9), compute lagged
    behavioral mirroring/synchrony across head pitch (nods), head yaw, and smiling."""
    pt = S.get("_people_tracks")
    if pt is None or pt.ndim != 3 or pt.shape[1] < 2:
        return {"available": False, "people_tracked": 1}
    t = S["t"]
    fps = 1.0 / max(1e-6, float(np.median(np.diff(t))))
    p0, p1 = pt[:, 0], pt[:, 1]
    both = np.isfinite(p0[:, 0]) & np.isfinite(p1[:, 0])
    overlap_s = float(both.sum() / fps)
    if overlap_s < 4.0:
        return {"available": False, "people_tracked": int(pt.shape[1]),
                "co_visible_s": round(overlap_s, 1), "reason": "less than 4 s with both faces visible together"}

    # Indices in summary: 3=yaw, 4=pitch, 6=smile, 7=brow
    max_lag = min(int(fps * 1.5), int(both.sum() // 4))
    corrs = {}
    lead_lags = []
    for name, idx in (("head_nod_sync", 4), ("head_turn_sync", 3), ("smile_contagion", 6)):
        x = p0[both, idx].astype(float)
        y = p1[both, idx].astype(float)
        # Use velocity for head pitch/yaw so static offsets don't inflate correlation
        if idx in (3, 4):
            x = np.gradient(x)
            y = np.gradient(y)
        if np.std(x) < 1e-4 or np.std(y) < 1e-4:
            continue
        x = (x - x.mean()) / x.std()
        y = (y - y.mean()) / y.std()
        best_r, best_l = -1.0, 0
        for lag in range(-max_lag, max_lag + 1):
            if lag > 0:
                r = float(np.mean(x[:-lag] * y[lag:]))
            elif lag < 0:
                r = float(np.mean(x[-lag:] * y[:lag]))
            else:
                r = float(np.mean(x * y))
            if r > best_r:
                best_r, best_l = r, lag
        corrs[name] = round(best_r, 2)
        if best_r > 0.2:
            lead_lags.append(best_l / fps)

    if not corrs:
        return {"available": False, "people_tracked": int(pt.shape[1]), "co_visible_s": round(overlap_s, 1)}
    mirror = round(float(np.clip(np.mean(list(corrs.values())), 0.0, 1.0)), 2)
    avg_lag = round(float(np.median(lead_lags)), 2) if lead_lags else 0.0
    leader = "subject leads" if avg_lag > 0.15 else ("interlocutor leads" if avg_lag < -0.15 else "mutual / simultaneous")
    return {
        "available": True,
        "people_tracked": int(pt.shape[1]),
        "co_visible_s": round(overlap_s, 1),
        "mirroring_index": mirror,
        "channels": corrs,
        "sync_lag_s": avg_lag,
        "rhythm_leader": leader,
    }


def analyse_presence_and_intent(
    S: dict,
    events: list[Event],
    act: np.ndarray,
    voice_metrics: dict | None = None,
    transcript_metrics: dict | None = None,
) -> dict:
    """Compute Executive Presence scorecard, coaching tips, and Predisposition/Intent indices."""
    t = S["t"]
    dur_min = max(1e-3, float(t[-1] - t[0]) / 60.0)
    voice_metrics = voice_metrics or {}
    transcript_metrics = transcript_metrics or {}

    def count(kind: str) -> int:
        return sum(1 for e in events if e.kind == kind)

    def times(kind: str, limit: int = 4) -> list[str]:
        return [_fmt_t(e.t0) for e in events if e.kind == kind][:limit]

    # ---------- 1. POSTURAL GRAVITAS & OPENNESS ----------
    vf = S.get("ventral_fronting")
    vf_mean = float(np.nanmean(vf)) if vf is not None and np.isfinite(vf).any() else None
    pe = S.get("posture_expansion")
    pe_mean = float(np.nanmean(pe)) if pe is not None and np.isfinite(pe).any() else None
    hj = S.get("head_jitter")
    hj_med = float(np.nanmedian(hj)) if hj is not None and np.isfinite(hj).any() else None
    arms_share = float(np.nanmean(S["arms_crossed"])) if "arms_crossed" in S and np.isfinite(S["arms_crossed"]).any() else 0.0

    posture_score = 78.0
    if vf_mean is not None:
        posture_score += (vf_mean - 0.80) * 55.0
    if pe_mean is not None:
        posture_score += (pe_mean - 0.95) * 28.0
    if hj_med is not None:
        posture_score -= max(0.0, hj_med - 1.2) * 10.0
    posture_score -= arms_share * 22.0
    posture_score -= (count("posture_collapse") + count("body_turn")) / dur_min * 6.0
    posture_score = _clip100(posture_score)

    # ---------- 2. GAZE COMMAND, EYE CONTACT & VISUAL DOMINANCE RATIO (VDR) ----------
    ec = S.get("eye_contact")
    ec_mean = float(np.nanmean(ec)) if ec is not None and np.isfinite(ec).any() else None
    # Visual Dominance Ratio (Dovidio & Ellyson 1982): eye contact while speaking / while listening
    vdr = None
    if ec is not None:
        own_spk = act > 0.25
        ec_s = ec[own_spk & np.isfinite(ec)]
        ec_l = ec[~own_spk & np.isfinite(ec)]
        if len(ec_s) >= 15 and len(ec_l) >= 15 and float(np.mean(ec_l)) > 0.05:
            vdr = round(float(np.mean(ec_s) / np.mean(ec_l)), 2)

    g_hold = gaze_hold_at_endings(S, act)
    gaze_score = 75.0
    if ec_mean is not None:
        gaze_score = 35.0 + ec_mean * 60.0
    if g_hold["held_share"] is not None:
        gaze_score = 0.6 * gaze_score + 0.4 * (25.0 + g_hold["held_share"] * 75.0)
    if vdr is not None:
        if 0.80 <= vdr <= 1.35:
            gaze_score += 6.0
        elif vdr < 0.55:
            gaze_score -= 8.0
    gaze_score -= (count("gaze_dart_burst") * 7.0 + count("visual_block") * 4.0) / max(1.0, dur_min)
    gaze_score = _clip100(gaze_score)

    # ---------- 3. VOCAL AUTHORITY & RHYTHM ----------
    vocal_score = None
    if S.get("_has_audio"):
        vs = 74.0
        down_sh = voice_metrics.get("downward_inflection_share")
        up_sh = voice_metrics.get("uptalk_share")
        if down_sh is not None:
            vs += (down_sh - 0.35) * 35.0
        if up_sh is not None:
            vs -= up_sh * 40.0
        hnr = voice_metrics.get("hnr_db")
        if hnr is not None:
            vs += np.clip((hnr - 9.0) * 2.5, -15.0, 12.0)
        wpm = transcript_metrics.get("subject_wpm")
        if wpm is not None:
            # Sweet spot for poised authoritative speech: 115-165 WPM
            if wpm > 175:
                vs -= min(20.0, (wpm - 175) * 0.4)
            elif wpm < 95:
                vs -= min(15.0, (95 - wpm) * 0.3)
        fill_pm = transcript_metrics.get("disfluency_per_min")
        if fill_pm is not None:
            vs -= min(25.0, fill_pm * 3.5)
        vs -= (count("voice_strain") * 4.0 + count("vocal_fry") * 3.0) / dur_min
        vs += min(8.0, count("power_pause") * 2.5)
        vocal_score = _clip100(vs)

    # ---------- 4. GESTURE QUALITY & SPEECH SYNCHRONY ----------
    gsync = gesture_speech_synchrony(S, act)
    h_vis = float((S["hands_visible"] > 0).mean()) if "hands_visible" in S else 0.0
    gbox = float(np.nanmean(S["gesture_box"])) if "gesture_box" in S and np.isfinite(S["gesture_box"]).any() else None
    hopen = float(np.nanmean(S["hand_openness"])) if "hand_openness" in S and np.isfinite(S["hand_openness"]).any() else None
    adaptors_pm = (count("face_touch") + count("pacifying_neck") + count("hand_clasp_wring") + count("fidget")) / dur_min

    gest_score = 72.0
    if h_vis >= 0.08:
        if gbox is not None:
            gest_score += (gbox - 0.65) * 28.0
        if hopen is not None:
            gest_score += (hopen - 0.5) * 20.0
        if gsync["available"] and gsync["corr"] is not None:
            gest_score += np.clip(gsync["corr"] * 35.0, -10.0, 22.0)
        gest_score += min(12.0, count("palms_up") * 3.0 + count("steepling") * 4.0 + count("baton_accent") * 1.5)
    gest_score -= min(35.0, adaptors_pm * 8.0)
    gest_score = _clip100(gest_score)

    # ---------- 5. EMOTIONAL COMPOSURE & CONGRUENCE ----------
    comp_score = 84.0
    comp_score -= count("upper_lower_mismatch") / dur_min * 10.0
    comp_score -= count("verbal_mismatch") / dur_min * 14.0
    comp_score -= (count("abrupt_smile_drop") + count("appeasement_smile") + count("rapid_nod_appease")) / dur_min * 7.0
    comp_score -= count("blink_burst") / dur_min * 5.0
    comp_score -= count("micro_recoil") / dur_min * 6.0
    comp_score -= count("shoulder_shrug_one") / dur_min * 6.0
    comp_score = _clip100(comp_score)

    dims = {
        "posture_gravitas": posture_score,
        "gaze_command": gaze_score,
        "vocal_authority": vocal_score,
        "gesture_synchrony": gest_score,
        "composure_congruence": comp_score,
    }
    valid_dims = [v for v in dims.values() if v is not None]
    overall = _clip100(float(np.mean(valid_dims))) if valid_dims else 0

    # ---------- ACTIONABLE COACHING TIPS (grounded in exact measured events) ----------
    tips: list[str] = []
    if g_hold["held_share"] is not None and g_hold["held_share"] < 0.65 and g_hold["dropped_times"]:
        ts = ", ".join(_fmt_t(x) for x in g_hold["dropped_times"][:4])
        tips.append(f"Hold eye contact through the end of key statements (gaze dropped on endings at {ts}).")
    if ec_mean is not None and ec_mean < 0.55:
        tips.append(f"Eye contact with camera/interlocutor averaged {ec_mean * 100:.0f}%; anchor gaze longer on main points.")
    if count("gaze_dart_burst"):
        tips.append(f"Slow down rapid eye darts ({count('gaze_dart_burst')} burst(s) at {', '.join(times('gaze_dart_burst'))}) — pause and fix gaze instead.")
    if voice_metrics.get("uptalk_share") and voice_metrics["uptalk_share"] >= 0.25:
        tips.append(f"Replace upward pitch endings ('uptalk' on {voice_metrics['uptalk_share'] * 100:.0f}% of statements, e.g. {', '.join(times('uptalk'))}) with a downward pitch drop for declarative authority.")
    if transcript_metrics.get("disfluency_per_min") and transcript_metrics["disfluency_per_min"] >= 3.0:
        tips.append(f"Swap filler words ({transcript_metrics['disfluency_per_min']}/min) for clean 0.5-1 s silent pauses.")
    if transcript_metrics.get("subject_wpm") and transcript_metrics["subject_wpm"] > 175:
        tips.append(f"Pace is brisk ({transcript_metrics['subject_wpm']} WPM); slowing toward 130-155 WPM increases perceived composure.")
    if count("pacifying_neck") or count("face_touch"):
        ts = ", ".join(times("pacifying_neck") + times("face_touch"))
        tips.append(f"Reduce self-soothing face/neck touches ({count('face_touch') + count('pacifying_neck')}x around {ts}); rest hands visibly or gesture purposefully.")
    if arms_share > 0.25:
        tips.append(f"Arms crossed {arms_share * 100:.0f}% of the clip — uncrossing opens the torso and projects receptivity.")
    if vf_mean is not None and vf_mean < 0.72:
        tips.append("Torso frequently angled away from the camera/interlocutor; squaring shoulders increases presence.")
    if count("upper_lower_mismatch"):
        tips.append(f"Upper/lower face tension mismatch detected ({count('upper_lower_mismatch')}x at {', '.join(times('upper_lower_mismatch'))}) — let smiles be natural and timed rather than held through tension.")
    if hj_med is not None and hj_med > 2.2:
        tips.append("Head micro-movement is elevated; keeping the head still while delivering key phrases projects calm gravitas.")
    if vdr is not None and vdr < 0.55:
        tips.append(f"Visual Dominance Ratio is low ({vdr}; eye contact drops sharply while speaking vs listening) — maintain steadier gaze while talking.")
    if count("rapid_nod_appease"):
        tips.append(f"Slow down rapid micro-nodding ({count('rapid_nod_appease')}x at {', '.join(times('rapid_nod_appease'))}) — a single deliberate nod projects higher composure.")
    if count("hand_clasp_wring"):
        tips.append(f"Notice hand clasping/wringing ({count('hand_clasp_wring')}x at {', '.join(times('hand_clasp_wring'))}); resting hands openly or steepling projects calm authority.")
    if count("steepling") or count("baton_accent") or count("power_pause"):
        tips.append(f"Strength: poised authority cues observed (steepling x{count('steepling')}, baton accents x{count('baton_accent')}, power pauses x{count('power_pause')}).")
    if gsync["available"] and gsync["corr"] is not None and gsync["corr"] >= 0.28:
        tips.append(f"Strength: hand gestures synchronize well with vocal emphasis (r={gsync['corr']}).")
    if not tips:
        tips.append("Baseline composure is solid across posture, gaze, and pacing; review individual hotspots for topic-specific shifts.")

    # ---------- PREDISPOSITION & RELATIONAL INDICES (probabilistic, never mind-reading) ----------
    # 1) Openness / Receptivity vs Resistance (0-100)
    open_pos = (count("eyebrow_flash") * 8 + count("lean_in") * 7 + count("head_tilt") * 6 +
                count("palms_up") * 5 + count("duchenne") * 4 + count("posture_expand") * 6) / max(1.0, dur_min)
    open_neg = (count("lean_back") * 8 + count("micro_recoil") * 10 + count("body_turn") * 8 +
                count("arms_crossed") * 7 + count("visual_block") * 7 + count("contempt_asym") * 9 +
                count("shoulder_shrug_one") * 8 + count("posture_collapse") * 7) / max(1.0, dur_min)
    vf_bonus = ((vf_mean - 0.75) * 40.0) if vf_mean is not None else 0.0
    openness = _clip100(55.0 + open_pos - open_neg + vf_bonus)

    # 2) Cognitive Load / Mental Effort (0-100)
    load_pts = (count("blink_suppression") * 10 + count("blink_load_release") * 14 +
                count("answer_delay") * 9 + count("speech_pause") * 3 +
                count("filler_burst") * 9 + count("speech_slower") * 7 +
                count("brow_furrow") * 4 + count("gaze_away") * 3) / max(1.0, dur_min)
    cog_load = _clip100(20.0 + load_pts)

    # 3) Channel Congruence (0-100)
    cong_pen = (count("verbal_mismatch") * 22 + count("upper_lower_mismatch") * 12 +
                count("shoulder_shrug_one") * 10 + count("contempt_asym") * 8) / max(1.0, dur_min)
    congruence = _clip100(95.0 - cong_pen)

    # 4) Dyadic Rapport & Mirroring (when 2+ people in frame)
    dyad = dyadic_rapport(S)

    return {
        "executive_presence": {
            "overall": overall,
            "dimensions": dims,
            "eye_contact_share": None if ec_mean is None else round(ec_mean, 2),
            "visual_dominance_ratio": vdr,
            "gaze_hold_endings": g_hold,
            "gesture_speech_sync": gsync,
            "ventral_fronting_mean": None if vf_mean is None else round(vf_mean, 2),
            "head_jitter_median_deg": None if hj_med is None else round(hj_med, 2),
            "coaching_tips": tips[:8],
        },
        "predisposition": {
            "openness_receptivity": openness,
            "cognitive_load": cog_load,
            "channel_congruence": congruence,
            "dyadic_rapport": dyad,
            "note": "Probabilistic behavioral tendencies relative to baseline; context-dependent, never proof of intent or truthfulness.",
        },
    }
