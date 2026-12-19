"""Built-in ASR transcription (faster-whisper), audio-visual speaker attribution,
question/topic detection, speech rate, and EN/RU disfluency/filler analysis.

Gracefully degrades if faster-whisper is unavailable or audio has no speech.
"""
from __future__ import annotations

import json
import os
import re

import numpy as np

from .events import Event

# Filled pauses / hesitation markers (EN + RU)
FILLER_RE = re.compile(
    r"\b(um+|uh+|er+|ah+|hmm+|like|you know|i mean|sort of|kind of|basically|"
    r"ээ+|эм+|мм+|ну|типа|как бы|короче|значит|вот|это самое)\b",
    re.I,
)
QUESTION_START_RE = re.compile(
    r"^\s*(what|why|how|when|where|who|which|did|do|does|are|is|was|were|have|has|had|can|could|would|will|"
    r"кто|что|почему|зачем|как|когда|где|куда|откуда|сколько|правда ли|вы |ты )",
    re.I,
)


def _load_whisper(WhisperModel, model_size: str, lang: str | None, log=print):
    """English speech: prefer the smaller-and-better `.en` model; otherwise fall back to whichever
    variant is already cached, so offline runs (HF_HUB_OFFLINE=1) do not silently lose the transcript."""
    names = [model_size]
    if not model_size.endswith(".en") and (lang or "en").lower().startswith("en"):
        names = [model_size + ".en", model_size] if lang else [model_size, model_size + ".en"]
    err = None
    for name in names:
        try:
            m = WhisperModel(name, device="cpu", compute_type="int8")
            if name != model_size:
                log(f"ASR: using cached whisper '{name}'")
            return m
        except Exception as exc:  # not cached / offline: try the next variant
            err = exc
    raise err


def transcribe(video: str, model_size: str = "base", lang: str | None = None,
               cache_path: str | None = None, log=print) -> list[dict]:
    """Run faster-whisper with word timestamps and return [{t0, t1, text, words:[{w,t0,t1}]}]."""
    if cache_path and os.path.exists(cache_path):
        with open(cache_path, encoding="utf-8") as f:
            return json.load(f)
    try:
        from faster_whisper import WhisperModel
        from . import voice as VC
    except Exception as exc:
        log(f"faster-whisper not available ({exc}); skipping built-in ASR")
        return []
    try:
        audio = VC.load_audio(video, sr=16000)
        if audio is None:
            log("No audio track found for ASR; continuing without transcript")
            return []
        model = _load_whisper(WhisperModel, model_size, lang, log)
        segs_iter, info = model.transcribe(audio, language=lang, word_timestamps=True, vad_filter=True)
        out = []
        for seg in segs_iter:
            words = []
            for w in (seg.words or []):
                tok = (w.word or "").strip()
                if tok:
                    words.append({"w": tok, "t0": round(float(w.start), 2), "t1": round(float(w.end), 2)})
            out.append({
                "t0": round(float(seg.start), 2),
                "t1": round(float(seg.end), 2),
                "text": (seg.text or "").strip(),
                "lang": getattr(info, "language", lang or ""),
                "words": words,
            })
        if cache_path:
            os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
            with open(cache_path, "w", encoding="utf-8") as f:
                json.dump(out, f, indent=1, ensure_ascii=False)
        return out
    except Exception as exc:
        log(f"ASR transcription failed ({exc}); continuing without transcript")
        return []


def attribute_speakers(transcript: list[dict], S: dict, act: np.ndarray) -> list[dict]:
    """Audio-visual speaker attribution: tag each segment as 'subject' or 'other' using lip movement."""
    if not transcript:
        return []
    t = S["t"]
    pres = S.get("face_present", np.ones(len(t))) > 0
    out = []
    for seg in transcript:
        s = dict(seg)
        t0, t1 = float(seg.get("t0", 0.0)), float(seg.get("t1", 0.0))
        sel = (t >= t0) & (t <= t1)
        if sel.any() and float(pres[sel].mean()) > 0.35:
            lip_share = float((act[sel] > 0.25).mean())
            if lip_share >= 0.35:
                s["speaker"] = "subject"
            elif lip_share <= 0.12:
                s["speaker"] = "other"
            else:
                s["speaker"] = "unclear"
            s["lip_active_share"] = round(lip_share, 2)
        else:
            s["speaker"] = seg.get("speaker", "unknown")
            s["lip_active_share"] = None
        out.append(s)
    return out


def analyse_transcript(transcript: list[dict], S: dict, act: np.ndarray) -> tuple[list[dict], list[Event], dict]:
    """Enrich transcript with speaker tags, questions, disfluencies, and speech-rate shifts.

    Returns (enriched_transcript, events, transcript_metrics).
    """
    if not transcript:
        return [], [], {}

    enriched = attribute_speakers(transcript, S, act)
    ev: list[Event] = []
    questions: list[dict] = []
    subj_rates: list[tuple[float, float, float, int]] = []  # (t0, t1, wps, n_words)
    total_subj_words = 0
    total_subj_dur = 0.0
    total_fillers = 0
    total_repeats = 0

    for seg in enriched:
        t0, t1 = float(seg.get("t0", 0.0)), float(seg.get("t1", 0.0))
        dur = max(0.1, t1 - t0)
        text = str(seg.get("text", "")).strip()
        spk = seg.get("speaker", "unknown")

        # Question / prompt detection
        is_q = ("?" in text) or (spk == "other" and bool(QUESTION_START_RE.search(text)))
        if is_q:
            questions.append({"t0": round(t0, 2), "t1": round(t1, 2), "speaker": spk, "text": text})
            seg["is_question"] = True

        # Only score speech rate & fillers for subject (or when speaker is unknown in solo videos)
        if spk in ("subject", "unknown"):
            words = seg.get("words") or [{"w": w, "t0": t0, "t1": t1} for w in re.findall(r"[a-zA-Zа-яА-ЯёЁ']+", text)]
            nw = len(words)
            if nw >= 3 and dur >= 0.6:
                wps = nw / dur
                subj_rates.append((t0, t1, wps, nw))
                total_subj_words += nw
                total_subj_dur += dur

            # Fillers & word repetitions
            fillers = FILLER_RE.findall(text)
            reps = 0
            prev_w = ""
            for w in words:
                cw = re.sub(r"[^a-zа-яё]", "", str(w.get("w", "")).lower())
                if cw and cw == prev_w and len(cw) >= 2:
                    reps += 1
                prev_w = cw
            n_dis = len(fillers) + reps
            total_fillers += len(fillers)
            total_repeats += reps
            if n_dis >= 2:
                ev.append(Event("filler_burst", t0, t1, float(n_dis),
                                {"fillers": len(fillers), "repetitions": reps, "text": text[:80]}))

    # Speech-rate shifts vs subject's own median rate
    med_wps = None
    if len(subj_rates) >= 3:
        rates = np.array([r[2] for r in subj_rates], float)
        med_wps = float(np.median(rates))
        mad_wps = max(0.35, float(np.median(np.abs(rates - med_wps)) * 1.4826))
        for t0, t1, wps, nw in subj_rates:
            if nw < 5:
                continue
            z = (wps - med_wps) / mad_wps
            if z > 2.3 and wps > med_wps * 1.28:
                ev.append(Event("speech_faster", t0, t1, round(float(z), 2),
                                {"wpm": int(round(wps * 60)), "baseline_wpm": int(round(med_wps * 60))}))
            elif z < -2.3 and wps < med_wps * 0.72:
                ev.append(Event("speech_slower", t0, t1, round(float(abs(z)), 2),
                                {"wpm": int(round(wps * 60)), "baseline_wpm": int(round(med_wps * 60))}))

    wpm = int(round((total_subj_words / total_subj_dur) * 60)) if total_subj_dur > 1.0 else None
    filler_per_min = round((total_fillers + total_repeats) / max(1e-6, total_subj_dur / 60.0), 1) if total_subj_dur > 2.0 else None
    metrics = {
        "subject_wpm": wpm,
        "median_wpm": int(round(med_wps * 60)) if med_wps else wpm,
        "fillers_count": total_fillers,
        "repetitions_count": total_repeats,
        "disfluency_per_min": filler_per_min,
        "questions_count": len(questions),
        "questions": questions[:30],
    }
    return enriched, ev, metrics
