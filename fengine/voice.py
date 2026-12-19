"""Voice & paralinguistics: pitch (with octave-jump smoothing), loudness, HNR, jitter, shimmer,
terminal inflection (downward authority vs uptalk), pre-speech inhales, and answer delays.

Audio may hold other voices (an interviewer, a host). Voice events are therefore only counted
while the subject's own lips are moving (lip speech activity), and the report states this clearly.
Optionally uses openSMILE (eGeMAPS) if installed, with full pure-NumPy/SciPy baseline support.
"""
from __future__ import annotations

import subprocess
import warnings

import numpy as np

from .events import Event, runs, smooth

SR = 16000
HOP = 0.01      # 10 ms analysis hop
WIN = 0.04      # 40 ms window


def load_audio(video: str, start: float = 0.0, end: float | None = None, sr: int = SR) -> np.ndarray | None:
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{start:.3f}"]
    if end is not None:
        cmd += ["-t", f"{max(0.0, end - start):.3f}"]
    cmd += ["-i", video, "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]
    try:
        raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None
    x = np.frombuffer(raw, np.float32)
    return x if len(x) > sr // 2 else None


def analyse_audio(x: np.ndarray, sr: int = SR) -> dict:
    """10 ms frame-level loudness (dBFS), parabolic-interpolated pitch (Hz), HNR (dB),
    high-frequency unvoiced energy (inhale/breath detector), and voicing mask."""
    hop, win = int(HOP * sr), int(WIN * sr)
    n = max(0, (len(x) - win) // hop)
    if n == 0:
        z = np.zeros(0)
        return {"t": z, "db": z, "pitch": z, "hnr": z, "hf_ratio": z,
                "voiced": np.zeros(0, bool), "loud": np.zeros(0, bool), "rms": z}
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    fr = x[idx] * np.hanning(win)[None, :]
    rms = np.sqrt(np.mean(fr ** 2, 1) + 1e-12)
    db = 20.0 * np.log10(rms + 1e-9)

    # Autocorrelation + spectrum via FFT, normalized by Hann window autocorrelation (Boersma 1993)
    win_fn = np.hanning(win)
    nfft = 1 << int(np.ceil(np.log2(2 * win)))
    Fw = np.fft.rfft(win_fn, nfft)
    ac_w = np.fft.irfft(np.abs(Fw) ** 2, nfft)[:win]
    ac_w = np.maximum(ac_w / (ac_w[0] + 1e-12), 0.15)
    F = np.fft.rfft(fr - fr.mean(1, keepdims=True), nfft)
    mag2 = np.abs(F) ** 2
    ac = np.fft.irfft(mag2, nfft)[:, :win]
    ac = (ac / (ac[:, :1] + 1e-12)) / ac_w[None, :]
    ac = np.clip(ac, -1.0, 0.998)

    lo, hi = int(sr / 420), int(sr / 70)
    seg = ac[:, lo:hi]
    rel_lag = np.argmax(seg, 1)
    lag = rel_lag + lo
    peak = seg[np.arange(n), rel_lag]

    # Parabolic interpolation around peak lag for sub-sample pitch precision
    lag_f = lag.astype(np.float64)
    inner = (rel_lag > 0) & (rel_lag < seg.shape[1] - 1)
    ii = np.where(inner)[0]
    if len(ii):
        y0 = seg[ii, rel_lag[ii] - 1]
        y1 = seg[ii, rel_lag[ii]]
        y2 = seg[ii, rel_lag[ii] + 1]
        denom = (y0 - 2.0 * y1 + y2)
        delta = np.where(np.abs(denom) > 1e-9, 0.5 * (y0 - y2) / denom, 0.0)
        lag_f[ii] += np.clip(delta, -0.5, 0.5)

    gate = db > max(-50.0, float(np.percentile(db, 30)) + 6.0)
    voiced = (peak > 0.45) & gate
    raw_pitch = np.where(voiced, sr / np.maximum(lag_f, 1.0), np.nan)

    # 3-frame median filter removes single-frame octave jumps without smearing contours
    pitch = raw_pitch.copy()
    for k in range(1, n - 1):
        w3 = raw_pitch[k - 1:k + 2]
        if np.isfinite(w3).sum() >= 2 and np.isfinite(raw_pitch[k]):
            med3 = float(np.nanmedian(w3))
            if abs(raw_pitch[k] - med3) > 0.35 * med3:
                pitch[k] = med3

    # HNR (dB) from autocorrelation peak r: HNR = 10*log10(r / (1 - r))
    p_clip = np.clip(peak, 0.05, 0.995)
    hnr = np.where(voiced, 10.0 * np.log10(p_clip / (1.0 - p_clip)), np.nan)

    # High-frequency ratio (2.0 - 6.0 kHz vs total energy): unvoiced sharp inhales / sighs spike here
    freqs = np.fft.rfftfreq(nfft, 1.0 / sr)
    hf_mask = (freqs >= 2000) & (freqs <= 6000)
    tot_e = mag2.sum(1) + 1e-12
    hf_ratio = mag2[:, hf_mask].sum(1) / tot_e

    t = (np.arange(n) * hop + win / 2) / sr
    return {"t": t, "db": db, "pitch": pitch, "hnr": hnr, "hf_ratio": hf_ratio,
            "voiced": voiced, "loud": gate, "rms": rms}


def vocal_perturbation(A: dict, mask_10ms: np.ndarray | None = None) -> dict:
    """Compute speech-level jitter (%), shimmer (%), mean HNR (dB), pitch mean/std/CV."""
    v = A["voiced"].copy()
    if mask_10ms is not None and len(mask_10ms) == len(v):
        v = v & mask_10ms
    p = A["pitch"]
    r = A["rms"]
    hnr = A["hnr"]
    # Contiguous voiced frame pairs
    both = v[:-1] & v[1:] & np.isfinite(p[:-1]) & np.isfinite(p[1:])
    if both.sum() < 10:
        return {"jitter_pct": None, "shimmer_pct": None, "hnr_db": None,
                "pitch_mean_hz": None, "pitch_cv": None}
    periods = 1.0 / p
    # Reject octave-jump edges when computing jitter
    p_ok = both & (np.abs(p[1:] - p[:-1]) < 0.25 * p[:-1])
    if p_ok.sum() < 8:
        jitter = None
    else:
        dp = np.abs(periods[1:][p_ok] - periods[:-1][p_ok])
        jitter = round(float(dp.mean() / (periods[:-1][p_ok].mean() + 1e-12) * 100.0), 2)
    dr = np.abs(r[1:][both] - r[:-1][both])
    shimmer = round(float(dr.mean() / (r[:-1][both].mean() + 1e-12) * 100.0), 2)
    vp = p[v & np.isfinite(p)]
    vh = hnr[v & np.isfinite(hnr)]
    return {
        "jitter_pct": jitter,
        "shimmer_pct": shimmer,
        "hnr_db": round(float(np.median(vh)), 1) if len(vh) else None,
        "pitch_mean_hz": round(float(np.median(vp)), 1) if len(vp) else None,
        "pitch_cv": round(float(np.std(vp) / (np.mean(vp) + 1e-6)), 3) if len(vp) else None,
    }


def to_frames(A: dict, t_video: np.ndarray, t_offset: float) -> dict:
    """Resample the 10 ms audio tracks onto the video frame times."""
    ta = A["t"] + t_offset
    if len(ta) == 0:
        nan = np.full(len(t_video), np.nan)
        z = np.zeros(len(t_video))
        return {"voice_db": nan, "pitch_hz": nan, "voice_hnr": nan,
                "voice_hf": z, "voiced": z, "sound": z}
    dt = float(np.median(np.diff(t_video))) if len(t_video) > 1 else 1.0 / 30.0
    edges = np.concatenate([t_video - dt / 2, [t_video[-1] + dt / 2]])
    b = np.clip(np.searchsorted(ta, edges), 0, len(ta))
    db, pitch, hnr, hf, voiced, loud = [], [], [], [], [], []
    for i in range(len(t_video)):
        s, e = b[i], b[i + 1]
        if e <= s:
            db.append(np.nan); pitch.append(np.nan); hnr.append(np.nan)
            hf.append(0.0); voiced.append(0.0); loud.append(0.0)
            continue
        db.append(float(np.max(A["db"][s:e])))
        p = A["pitch"][s:e]
        pitch.append(float(np.nanmedian(p)) if np.isfinite(p).any() else np.nan)
        h = A["hnr"][s:e]
        hnr.append(float(np.nanmedian(h)) if np.isfinite(h).any() else np.nan)
        hf.append(float(np.mean(A["hf_ratio"][s:e])))
        voiced.append(float(A["voiced"][s:e].mean()))
        loud.append(float(A["loud"][s:e].mean()))
    return {
        "voice_db": np.array(db),
        "pitch_hz": np.array(pitch),
        "voice_hnr": np.array(hnr),
        "voice_hf": np.array(hf),
        "voiced": np.array(voiced),
        "sound": np.array(loud),
    }


def compute_voice(d: dict, S: dict, audio: np.ndarray | None = None) -> bool:
    """Add voice_db, pitch_hz, voice_hnr, voice_hf, voiced, sound to S. Returns False if no audio."""
    t = S["t"]
    if audio is None:
        video = d.get("video", "")
        audio = load_audio(video, float(t[0]), float(t[-1]) + 0.1) if video else None
    if audio is None:
        for k in ("voice_db", "pitch_hz", "voice_hnr"):
            S[k] = np.full(len(t), np.nan)
        for k in ("voice_hf", "voiced", "sound"):
            S[k] = np.zeros(len(t))
        S["_has_audio"] = False
        S["_audio_10ms"] = None
        return False
    A = analyse_audio(audio)
    S.update(to_frames(A, t, float(t[0])))
    S["_has_audio"] = True
    S["_audio_10ms"] = A
    S["_audio_offset"] = float(t[0])
    return True


def detect_voice_events(S: dict, base, own_speech: np.ndarray, z_thr: float = 2.5,
                        transcript: list | None = None) -> tuple[list[Event], dict]:
    """Detect pitch/loudness/strain shifts, answer delays, pre-speech inhales, and terminal
    pitch inflections (downward declarative authority vs uptalk). Returns (events, voice_metrics)."""
    if not S.get("_has_audio"):
        return [], {}
    t = S["t"]
    fps = 1.0 / max(1e-6, float(np.median(np.diff(t))))
    own = own_speech > 0.25
    ev: list[Event] = []

    zp = smooth(base.z("pitch_hz", S["pitch_hz"]), max(1, int(fps * 0.2)))
    zd = smooth(base.z("voice_db", S["voice_db"]), max(1, int(fps * 0.2)))
    zh = smooth(base.z("voice_hnr", S["voice_hnr"]), max(1, int(fps * 0.25))) if "voice_hnr" in S else np.zeros(len(t))

    for kind, mask, zz in (
        ("pitch_up", (zp > z_thr) & own, zp),
        ("voice_louder", (zd > z_thr) & own, zd),
        ("voice_quieter", (zd < -z_thr) & own & (S["voiced"] > 0.2), zd),
        ("voice_strain", (zh < -z_thr) & own & (S["voiced"] > 0.25), zh),
    ):
        for a, b in runs(np.nan_to_num(mask)):
            if t[b - 1] - t[a] >= 0.25:
                ev.append(Event(kind, float(t[a]), float(t[b - 1]), float(np.nanmax(np.abs(zz[a:b])))))

    # Silence right before the subject starts talking ("pause before answering") + pre-speech inhale
    quiet = S["sound"] < 0.2
    hf = S.get("voice_hf", np.zeros(len(t)))
    voiced = S.get("voiced", np.zeros(len(t)))
    db = S.get("voice_db", np.full(len(t), -60.0))
    db_floor = float(np.nanpercentile(db[np.isfinite(db)], 25)) if np.isfinite(db).any() else -50.0
    starts = [a for a, b in runs(own) if a > 0 and (t[b - 1] - t[a]) >= 0.35]

    for a in starts:
        j = a - 1
        while j > 0 and quiet[j]:
            j -= 1
        gap = float(t[a] - t[j])
        if gap >= 1.0 and t[j] > t[0] + 0.2:
            ev.append(Event("answer_delay", float(t[j]), float(t[a]), gap))
        # Pre-speech sharp inhale: unvoiced high-freq burst 0.12-0.9 s before speech start
        pre = (t >= t[a] - 0.9) & (t < t[a] - 0.05) & (voiced < 0.15) & (hf > 0.28) & (np.nan_to_num(db, nan=-80) > db_floor + 4.0)
        if pre.sum() >= max(2, int(fps * 0.08)):
            pi = np.where(pre)[0]
            ev.append(Event("pre_speech_inhale", float(t[pi[0]]), float(t[pi[-1]]),
                            float(np.max(hf[pi])), {"lead_s": round(float(t[a] - t[pi[0]]), 2)}))

    # Terminal pitch inflection on own speech utterances (downward = authority/finality, upward = uptalk/uncertainty)
    q_times = []
    if transcript:
        for seg in transcript:
            if "?" in str(seg.get("text", "")):
                q_times.append((float(seg.get("t0", 0)), float(seg.get("t1", 0))))

    down_n = up_n = flat_n = 0
    for a, b in runs(own):
        dur = float(t[b - 1] - t[a])
        if dur < 0.8:
            continue
        t_end = float(t[b - 1])
        tail = (t >= t_end - 0.40) & (t <= t_end)
        body = (t >= max(float(t[a]), t_end - 1.2)) & (t < t_end - 0.40)
        pt = S["pitch_hz"][tail]
        pb = S["pitch_hz"][body]
        pt = pt[np.isfinite(pt)]
        pb = pb[np.isfinite(pb)]
        if len(pt) < 3 or len(pb) < 3:
            continue
        semitones = 12.0 * np.log2(float(np.median(pt)) / max(1e-6, float(np.median(pb))))
        is_q = any(qt0 - 0.3 <= t_end <= qt1 + 0.3 for qt0, qt1 in q_times)
        if semitones >= 1.8 and not is_q:
            up_n += 1
            ev.append(Event("uptalk", float(t[a]), t_end, round(float(semitones), 2),
                            {"semitones": round(float(semitones), 2), "note": "upward terminal pitch on statement"}))
        elif semitones <= -1.2:
            down_n += 1
            ev.append(Event("downward_inflection", float(t[a]), t_end, round(float(abs(semitones)), 2),
                            {"semitones": round(float(semitones), 2)}))
        else:
            flat_n += 1

    # Vocal fry / creaky voice (very low pitch < 88 Hz or sudden HNR drop < 4.5 dB while voiced)
    if "voice_hnr" in S:
        fry_mask = own & (S["voiced"] > 0.25) & (
            (np.nan_to_num(S["pitch_hz"], nan=200.0) < 88.0) |
            ((np.nan_to_num(S["voice_hnr"], nan=15.0) < 4.5) & (np.nan_to_num(S["pitch_hz"], nan=200.0) < 115.0))
        )
        for a, b in runs(fry_mask):
            if t[b - 1] - t[a] >= 0.30:
                ev.append(Event("vocal_fry", float(t[a]), float(t[b - 1]),
                                round(float(np.nanmin(S["pitch_hz"][a:b])), 1),
                                {"note": "creaky/low-register vocal fry"}))

    # Turn-taking latency from transcript (other -> subject transition gap)
    turn_lats = []
    if transcript and len(transcript) >= 2:
        for prev_s, cur_s in zip(transcript, transcript[1:]):
            if prev_s.get("speaker") == "other" and cur_s.get("speaker") == "subject":
                lat = float(cur_s.get("t0", 0.0)) - float(prev_s.get("t1", 0.0))
                if -0.5 <= lat <= 8.0:
                    turn_lats.append(lat)

    # Perturbation stats strictly on own-speech frames
    metrics = {}
    A = S.get("_audio_10ms")
    if A is not None and len(A["t"]):
        ta = A["t"] + S.get("_audio_offset", float(t[0]))
        own_10ms = np.interp(ta, t, own.astype(float)) > 0.5
        metrics = vocal_perturbation(A, own_10ms)
    tot_inf = down_n + up_n + flat_n
    metrics["utterances_scored"] = tot_inf
    metrics["downward_inflection_share"] = round(down_n / tot_inf, 2) if tot_inf else None
    metrics["uptalk_share"] = round(up_n / tot_inf, 2) if tot_inf else None
    metrics["turn_latency_median_s"] = round(float(np.median(turn_lats)), 2) if turn_lats else None
    return ev, metrics
