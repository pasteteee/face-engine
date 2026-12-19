"""Voice: loudness, pitch and silences from the clip's audio track, lined up with the video frames.

The audio may hold other voices (an interviewer, a host). Voice events are therefore only counted
while the subject's own lips are moving (lip speech activity), and the report says so.
Pitch is a plain autocorrelation estimate (75-400 Hz), good enough for "voice went up" vs baseline,
not for phonetics.
"""
from __future__ import annotations

import subprocess

import numpy as np

from .events import Event, runs, smooth

SR = 16000
HOP = 0.01      # 10 ms analysis hop
WIN = 0.04      # 40 ms window (covers 2 periods at 75 Hz... 1 at 50)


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
    """Frame-level loudness (dBFS), pitch (Hz, NaN when unvoiced) and voicing on a 10 ms grid."""
    hop, win = int(HOP * sr), int(WIN * sr)
    n = max(0, (len(x) - win) // hop)
    if n == 0:
        return {"t": np.zeros(0), "db": np.zeros(0), "pitch": np.zeros(0), "voiced": np.zeros(0, bool)}
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    fr = x[idx] * np.hanning(win)[None, :]
    rms = np.sqrt(np.mean(fr ** 2, 1) + 1e-12)
    db = 20 * np.log10(rms + 1e-9)
    # autocorrelation via FFT
    nfft = 1 << int(np.ceil(np.log2(2 * win)))
    F = np.fft.rfft(fr - fr.mean(1, keepdims=True), nfft)
    ac = np.fft.irfft(np.abs(F) ** 2, nfft)[:, :win]
    ac = ac / (ac[:, :1] + 1e-12)
    lo, hi = int(sr / 400), int(sr / 75)
    seg = ac[:, lo:hi]
    lag = np.argmax(seg, 1) + lo
    peak = seg[np.arange(n), lag - lo]
    gate = db > max(-50.0, np.percentile(db, 30) + 6)
    voiced = (peak > 0.45) & gate
    pitch = np.where(voiced, sr / lag, np.nan)
    t = (np.arange(n) * hop + win / 2) / sr
    return {"t": t, "db": db, "pitch": pitch, "voiced": voiced, "loud": gate}


def to_frames(A: dict, t_video: np.ndarray, t_offset: float) -> dict:
    """Resample the 10 ms audio tracks onto the video frame times."""
    ta = A["t"] + t_offset
    out = {}
    if len(ta) == 0:
        nan = np.full(len(t_video), np.nan)
        return {"voice_db": nan, "pitch_hz": nan, "voiced": np.zeros(len(t_video)), "sound": np.zeros(len(t_video))}
    dt = float(np.median(np.diff(t_video))) if len(t_video) > 1 else 1 / 30
    edges = np.concatenate([t_video - dt / 2, [t_video[-1] + dt / 2]])
    b = np.clip(np.searchsorted(ta, edges), 0, len(ta))
    db, pitch, voiced, loud = [], [], [], []
    for i in range(len(t_video)):
        s, e = b[i], b[i + 1]
        if e <= s:
            db.append(np.nan); pitch.append(np.nan); voiced.append(0.0); loud.append(0.0)
            continue
        db.append(float(np.max(A["db"][s:e])))
        p = A["pitch"][s:e]
        pitch.append(float(np.nanmedian(p)) if np.isfinite(p).any() else np.nan)
        voiced.append(float(A["voiced"][s:e].mean()))
        loud.append(float(A["loud"][s:e].mean()))
    out["voice_db"] = np.array(db)
    out["pitch_hz"] = np.array(pitch)
    out["voiced"] = np.array(voiced)
    out["sound"] = np.array(loud)
    return out


def compute_voice(d: dict, S: dict, audio: np.ndarray | None = None) -> bool:
    """Add voice_db, pitch_hz, voiced, sound to S. Returns False when the clip has no usable audio."""
    t = S["t"]
    if audio is None:
        video = d.get("video", "")
        audio = load_audio(video, float(t[0]), float(t[-1]) + 0.1) if video else None
    if audio is None:
        for k in ("voice_db", "pitch_hz"):
            S[k] = np.full(len(t), np.nan)
        S["voiced"] = np.zeros(len(t))
        S["sound"] = np.zeros(len(t))
        S["_has_audio"] = False
        return False
    A = analyse_audio(audio)
    S.update(to_frames(A, t, float(t[0])))
    S["_has_audio"] = True
    return True


def detect_voice_events(S: dict, base, own_speech: np.ndarray, z_thr: float = 2.5) -> list[Event]:
    """Pitch up / louder / quieter while the subject talks, and silent gaps before the subject starts."""
    if not S.get("_has_audio"):
        return []
    t = S["t"]
    fps = 1.0 / float(np.median(np.diff(t)))
    own = own_speech > 0.25
    ev: list[Event] = []
    zp = smooth(base.z("pitch_hz", S["pitch_hz"]), max(1, int(fps * 0.2)))
    zd = smooth(base.z("voice_db", S["voice_db"]), max(1, int(fps * 0.2)))
    for kind, mask in (("pitch_up", (zp > z_thr) & own), ("voice_louder", (zd > z_thr) & own),
                       ("voice_quieter", (zd < -z_thr) & own & (S["voiced"] > 0.2))):
        for a, b in runs(np.nan_to_num(mask)):
            if t[b - 1] - t[a] >= 0.25:
                zz = zp if kind == "pitch_up" else zd
                ev.append(Event(kind, float(t[a]), float(t[b - 1]), float(np.nanmax(np.abs(zz[a:b])))))
    # silence right before the subject starts talking ("pause before answering")
    quiet = S["sound"] < 0.2
    starts = [a for a, b in runs(own) if a > 0]
    for a in starts:
        j = a - 1
        while j > 0 and quiet[j]:
            j -= 1
        gap = t[a] - t[j]
        if gap >= 1.0 and t[j] > t[0] + 0.2:
            ev.append(Event("answer_delay", float(t[j]), float(t[a]), float(gap)))
    return ev
