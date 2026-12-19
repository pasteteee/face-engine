"""Domains 8 & 9: Deep Paralinguistics (eGeMAPS-style acoustics, formants, smiling voice, vocal tremor,
trailing off, dry-mouth clicks, laughter) + Full EN/RU LIWC Psycholinguistics + Word-Cue Temporal Offset.
"""
from __future__ import annotations

import re

import numpy as np
from scipy.signal import butter, filtfilt

from .events import Event, runs, smooth

# EN + RU LIWC-style dictionaries
RE_I = re.compile(r"\b(i|me|my|mine|myself|i'm|i've|i'd|i'll|я|мне|меня|мой|моя|моё|мои|себе|себя)\b", re.I)
RE_WE = re.compile(r"\b(we|us|our|ours|ourselves|we're|we've|мы|нам|нас|наш|наша|наше|наши)\b", re.I)
RE_YOU = re.compile(r"\b(you|your|yours|yourself|you're|вы|вам|вас|ваш|ваша|ты|тебе|тебя|твой)\b", re.I)
RE_DISTAL = re.compile(r"\b(that person|that woman|that man|those people|someone|one does|it happens|этот человек|та женщина|тот мужчина|люди|кто-то|там|оно)\b", re.I)
RE_PASSIVE = re.compile(r"\b(was made|were made|was done|got broken|it happened|mistakes were|было сделано|получилось|так вышло|случилось|произошло|оказалось)\b", re.I)
RE_CERTAIN = re.compile(r"\b(always|never|definitely|absolutely|certainly|100%|completely|всегда|никогда|точно|абсолютно|безусловно|сто процентов)\b", re.I)
RE_HEDGE = re.compile(r"\b(maybe|perhaps|probably|sort of|kind of|i guess|i think|somewhat|possibly|наверное|возможно|вроде|как бы|пожалуй|может быть|скорее всего)\b", re.I)
RE_CONVINCE = re.compile(r"\b(honestly|to be honest|believe me|trust me|i swear|frankly|truthfully|честно говоря|поверьте|поверь мне|клянусь|если честно|откровенно говоря)\b", re.I)
RE_NONCONTRACT = re.compile(r"\b(did not|do not|does not|would not|could not|should not|cannot|will not|have not|has not|was not|were not)\b", re.I)
RE_COG = re.compile(r"\b(because|think|know|realize|understand|consider|reason|потому что|думаю|знаю|понимаю|осознаю|считаю|причина)\b", re.I)
RE_POS = re.compile(r"\b(great|love|happy|wonderful|glad|excited|good|fantastic|fine|excellent|отлично|рад|счастлив|прекрасно|люблю|хорошо|супер|замечательно)\b", re.I)
RE_NEG = re.compile(r"\b(hate|angry|terrible|bad|afraid|scared|worried|sad|horrible|wrong|ненавижу|злой|ужасно|плохо|боюсь|тревожно|грустно|страшно)\b", re.I)
WORD_RE = re.compile(r"[a-zA-Zа-яА-ЯёЁ']+")


def analyse_deep_acoustics(S: dict, act: np.ndarray) -> tuple[list[Event], dict]:
    """Extract eGeMAPS-aligned spectral balance (Alpha ratio, smiling-voice band), vocal tremor
    (4-11 Hz F0 modulation), trailing-off endings, dry-mouth clicks / throat-clearing, and laughter."""
    ev: list[Event] = []
    if not S.get("_has_audio") or S.get("_audio_10ms") is None:
        return ev, {"available": False}

    t = S["t"]
    fps = 1.0 / max(1e-6, float(np.median(np.diff(t)))) if len(t) > 1 else 30.0
    own = act > 0.25
    A = S["_audio_10ms"]
    ta = A["t"] + S.get("_audio_offset", float(t[0]))
    own_10ms = np.interp(ta, t, own.astype(float)) > 0.5

    # 1. Trailing off: loudness drops > 8 dB across last 0.4 s of an utterance
    trailing_n = 0
    db = S.get("voice_db", np.full(len(t), np.nan))
    for a, b in runs(own):
        if t[b - 1] - t[a] < 0.9:
            continue
        t_end = float(t[b - 1])
        tail = (t >= t_end - 0.4) & (t <= t_end)
        body = (t >= max(float(t[a]), t_end - 1.3)) & (t < t_end - 0.4)
        dtail, dbody = db[tail], db[body]
        dtail, dbody = dtail[np.isfinite(dtail)], dbody[np.isfinite(dbody)]
        if len(dtail) >= 2 and len(dbody) >= 3:
            drop = float(np.median(dbody) - np.median(dtail))
            if drop >= 8.0:
                trailing_n += 1
                ev.append(Event("trailing_off", float(t[a]), t_end, round(drop, 1),
                                {"db_drop": round(drop, 1), "note": "volume faded sharply at phrase end"}))

    # 2. Vocal tremor (4-11 Hz F0 oscillation during sustained voiced speech >= 0.8 s)
    p = A["pitch"]
    v = A["voiced"] & own_10ms & np.isfinite(p)
    tremor_detected = False
    for a, b in runs(v):
        if b - a >= 80:  # >= 0.8 s at 100 Hz (10 ms hop)
            seg = p[a:b]
            b_filt, a_filt = butter(2, [4.0 / 50.0, 11.0 / 50.0], btype="band")
            try:
                osc = filtfilt(b_filt, a_filt, seg)
                rel_amp = float(np.std(osc) / (np.mean(seg) + 1e-6))
                if rel_amp > 0.038:
                    tremor_detected = True
                    ev.append(Event("vocal_tremor", float(ta[a]), float(ta[b - 1]), round(rel_amp * 100, 2),
                                    {"note": "4-11 Hz pitch tremor (high emotional activation/nervousness)"}))
            except Exception:
                pass

    # 3. Laughter acoustics proxy: rhythmic RMS bursts (3.5-7 Hz) while smiling or audible
    rms = A["rms"]
    if len(rms) >= 120:
        b_l, a_l = butter(2, [3.5 / 50.0, 7.5 / 50.0], btype="band")
        try:
            r_osc = filtfilt(b_l, a_l, rms / (np.percentile(rms, 90) + 1e-6))
            env = smooth(np.abs(r_osc), 25)
            smile_10ms = np.interp(ta, t, np.nan_to_num(S.get("smile", np.zeros(len(t))), nan=0.0))
            laugh_m = (env > 0.14) & (A["loud"]) & (smile_10ms > 0.28)
            for a, b in runs(laugh_m):
                if ta[b - 1] - ta[a] >= 0.45:
                    ev.append(Event("laughter", float(ta[a]), float(ta[b - 1]), round(float(np.max(env[a:b])), 2)))
        except Exception:
            pass

    # 4. Dry-mouth clicks / throat-clearing right before speech starts (brief sharp high-freq unvoiced burst)
    hf = A.get("hf_ratio", np.zeros(len(ta)))
    loud = A["loud"]
    voiced = A["voiced"]
    unv_click = loud & ~voiced & (hf > 0.42)
    for a, b in runs(unv_click):
        dur = float(ta[b - 1] - ta[a])
        if 0.03 <= dur <= 0.22:
            # Check if own speech starts within 0.8 s after
            t_c = float(ta[a])
            sel_after = (t >= t_c) & (t <= t_c + 0.8)
            if sel_after.any() and own[sel_after].any() and not own[(t >= t_c - 0.3) & (t < t_c)].any():
                ev.append(Event("throat_clear_or_click", t_c, float(ta[b - 1]), round(float(np.max(hf[a:b])), 2),
                                {"note": "pre-speech dry-mouth click or throat clear"}))

    # 5. Alpha-ratio proxy & dynamic loudness range
    own_db = db[own & np.isfinite(db)]
    dyn_range = round(float(np.percentile(own_db, 90) - np.percentile(own_db, 10)), 1) if len(own_db) >= 10 else None
    hf_own = hf[own_10ms & A["loud"]]
    bright_share = round(float(np.mean(hf_own)), 3) if len(hf_own) >= 10 else None

    return ev, {
        "available": True,
        "loudness_dynamic_range_db": dyn_range,
        "high_freq_energy_ratio": bright_share,
        "trailing_off_count": trailing_n,
        "vocal_tremor_detected": tremor_detected,
    }


def analyse_psycholinguistics(transcript: list | None, S: dict, events: list[Event]) -> tuple[list[Event], dict]:
    """Full EN+RU LIWC-style psycholinguistics + sentiment-vs-modality clash + expression-word lag."""
    ev: list[Event] = []
    if not transcript:
        return ev, {"available": False}

    subj_segs = [s for s in transcript if s.get("speaker", "unknown") in ("subject", "unknown")]
    if not subj_segs:
        return ev, {"available": False}

    full_text = " ".join(str(s.get("text", "")) for s in subj_segs)
    words = WORD_RE.findall(full_text.lower())
    nw = max(1, len(words))

    n_i = len(RE_I.findall(full_text))
    n_we = len(RE_WE.findall(full_text))
    n_you = len(RE_YOU.findall(full_text))
    n_dist = len(RE_DISTAL.findall(full_text))
    n_pass = len(RE_PASSIVE.findall(full_text))
    n_cert = len(RE_CERTAIN.findall(full_text))
    n_hedge = len(RE_HEDGE.findall(full_text))
    n_conv = len(RE_CONVINCE.findall(full_text))
    n_nonc = len(RE_NONCONTRACT.findall(full_text))
    n_cog = len(RE_COG.findall(full_text))
    ttr = round(len(set(words)) / nw, 2)

    # Per-segment events: convincing markers, agency avoidance, non-contracted denials,
    # question echoing, we->you pronoun split, sentiment-modality clash
    t = S["t"]
    bf = S.get("brow_furrow", np.zeros(len(t)))
    lp = S.get("lip_press", np.zeros(len(t)))
    prev_q = ""
    prev_q_t1 = -99.0
    we_first_half = 0
    we_second_half = 0
    mid_idx = len(subj_segs) // 2

    for idx_s, seg in enumerate(transcript):
        txt = str(seg.get("text", "")).strip()
        t0, t1 = float(seg.get("t0", 0.0)), float(seg.get("t1", 0.0))
        spk = seg.get("speaker", "unknown")
        if seg.get("is_question") and spk == "other":
            prev_q = txt.lower()
            prev_q_t1 = t1
            continue
        if spk not in ("subject", "unknown"):
            continue

        if RE_CONVINCE.search(txt):
            ev.append(Event("convincing_marker", t0, t1, 1.0, {"text": txt[:80]}))
        if RE_PASSIVE.search(txt) or RE_DISTAL.search(txt):
            ev.append(Event("linguistic_distancing", t0, t1, 1.0, {"text": txt[:80]}))
        if RE_NONCONTRACT.search(txt):
            ev.append(Event("non_contracted_denial", t0, t1, 1.0, {"text": txt[:80]}))

        # Question echoing: repeats >= 3 content words of the question immediately before answering
        if prev_q and 0.0 <= t0 - prev_q_t1 <= 3.0:
            qw = {w for w in WORD_RE.findall(prev_q) if len(w) >= 4}
            aw = {w for w in WORD_RE.findall(txt.lower()) if len(w) >= 4}
            if len(qw & aw) >= 3:
                ev.append(Event("question_echoing", t0, t1, float(len(qw & aw)), {"text": txt[:80]}))

        # Sentiment vs facial tension clash (positive words while brow furrowed or lips pressed)
        if RE_POS.search(txt) and not RE_NEG.search(txt):
            sel = (t >= t0) & (t <= t1)
            if sel.any() and (float(np.nanmax(bf[sel])) > 0.35 or float(np.nanmax(lp[sel])) > 0.38):
                ev.append(Event("sentiment_modality_clash", t0, t1, 1.0,
                                {"note": "positive words paired with facial tension", "text": txt[:80]}))

    # Track we -> you shift across subject segments
    for idx_s, seg in enumerate(subj_segs):
        txt = str(seg.get("text", ""))
        if idx_s < mid_idx:
            we_first_half += len(RE_WE.findall(txt))
        else:
            we_second_half += len(RE_WE.findall(txt))

    # Expression <-> word onset lag (spontaneous expressions precede or coincide with words; >350ms lag = delayed/performed)
    word_starts = [float(w["t0"]) for seg in subj_segs for w in seg.get("words", [])]
    expr_evs = [e for e in events if e.kind in ("smile", "duchenne", "brow_furrow", "brow_raise", "nose_wrinkle")]
    lags_ms = []
    if word_starts and expr_evs:
        ws_arr = np.array(word_starts)
        for e in expr_evs:
            diffs = (e.t0 - ws_arr) * 1000.0
            nearest = diffs[int(np.argmin(np.abs(diffs)))]
            if -600.0 <= nearest <= 900.0:
                lags_ms.append(float(nearest))
    med_lag = int(round(float(np.median(lags_ms)))) if lags_ms else None

    # Distancing index (0..100): higher = more impersonal/distanced phrasing
    i_rate = n_i / nw * 100.0
    dist_score = int(round(np.clip((n_dist + n_pass + n_conv) / max(1.0, nw / 40.0) * 25.0 + max(0.0, 4.0 - i_rate) * 6.0, 0, 100)))

    return ev, {
        "available": True,
        "word_count": nw,
        "lexical_diversity_ttr": ttr,
        "pronouns_per_100w": {
            "I": round(n_i / nw * 100, 1),
            "We": round(n_we / nw * 100, 1),
            "You": round(n_you / nw * 100, 1),
        },
        "distancing_score": dist_score,
        "certainty_count": n_cert,
        "hedging_count": n_hedge,
        "convincing_markers": n_conv,
        "agency_avoidance_count": n_pass,
        "cognitive_words_per_100w": round(n_cog / nw * 100, 1),
        "we_shift_drop": bool(we_first_half >= 2 and we_second_half == 0),
        "expression_word_lag_ms": med_lag,
    }
