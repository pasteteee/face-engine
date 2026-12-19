"""Subtle physiological & autonomic cues from standard RGB video + pose:
  1. Breathing rate, deep sighs and breath-holds (0.12-0.55 Hz shoulder/chest oscillation
     measured strictly during low-motion intervals).
  2. Remote Photoplethysmography (rPPG) heart-rate trend via POS (Plane-Orthogonal-to-Skin)
     on forehead/cheek skin ROIs — strictly quality-gated by face size, lighting stability,
     motion, and spectral SNR so noisy/compressed clips never produce fabricated BPM numbers.
  3. Facial flushing / erythema shift (CIELAB a* redness vs lighting-stable personal baseline).
"""
from __future__ import annotations

import warnings

import numpy as np
from scipy.signal import butter, filtfilt, find_peaks

from .events import Event, runs, smooth


def _bandpass(x: np.ndarray, fps: float, lo_hz: float, hi_hz: float, order: int = 3) -> np.ndarray | None:
    nyq = 0.5 * fps
    if nyq <= hi_hz * 1.15 or len(x) < max(15, int(fps * 3)):
        return None
    b, a = butter(order, [lo_hz / nyq, hi_hz / nyq], btype="band")
    try:
        return filtfilt(b, a, x)
    except Exception:
        return None


def analyse_breathing(S: dict) -> tuple[list[Event], dict]:
    """Estimate breathing rate (breaths/min) and detect deep sighs / breath-holds from pose shoulders."""
    t = S["t"]
    N = len(t)
    S["breath_signal"] = np.full(N, np.nan)
    if N < 40 or "_shoulder_mid" not in S or "shoulder_w" not in S:
        return [], {"available": False, "reason": "no pose shoulder track"}
    fps = 1.0 / max(1e-6, float(np.median(np.diff(t))))
    if fps < 6.0:
        return [], {"available": False, "reason": "fps too low for breathing"}

    mid_y = S["_shoulder_mid"][:, 1]
    sw = S["shoulder_w"]
    cuts = S.get("_cut", np.zeros(N, bool))
    ok = np.isfinite(mid_y) & np.isfinite(sw) & (sw > 40) & ~cuts
    if ok.mean() < 0.4 or float(t[-1] - t[0]) < 8.0:
        return [], {"available": False, "reason": "insufficient steady torso visibility"}

    # Normalized vertical chest elevation (upward = positive)
    y_norm = np.full(N, np.nan)
    y_norm[ok] = -(mid_y[ok] - np.nanmedian(mid_y[ok])) / np.nanmedian(sw[ok])
    # Mask gross body motion (posture shifts, shrugs)
    dy = np.abs(np.gradient(np.nan_to_num(y_norm, nan=0.0))) * fps
    still = ok & (dy < 0.12)
    if still.mean() < 0.35:
        return [], {"available": False, "reason": "too much upper-body movement"}

    # Interpolate short gaps, then bandpass 0.12-0.55 Hz (7.2 - 33 breaths/min)
    idx = np.arange(N)
    valid = np.where(ok)[0]
    y_fill = np.interp(idx, valid, y_norm[valid])
    wave = _bandpass(y_fill, fps, 0.12, 0.55, order=2)
    if wave is None:
        return [], {"available": False, "reason": "clip too short"}

    wave_out = wave.copy()
    wave_out[~still] = np.nan
    S["breath_signal"] = wave_out

    ev: list[Event] = []
    # Find inhalation peaks inside still windows
    w_clean = np.nan_to_num(wave_out, nan=0.0)
    amp_scale = float(np.nanstd(wave_out[still])) if still.sum() > 20 else 0.0
    if amp_scale < 1e-4:
        return [], {"available": False, "reason": "no measurable chest motion"}

    peaks, props = find_peaks(w_clean, distance=max(1, int(fps * 1.6)), prominence=amp_scale * 0.45)
    peaks = [p for p in peaks if still[p]]
    rpm = None
    if len(peaks) >= 3:
        ibis = np.diff(t[peaks])
        ibis = ibis[(ibis >= 1.6) & (ibis <= 9.0)]
        if len(ibis) >= 2:
            rpm = round(float(60.0 / np.median(ibis)), 1)

    # Deep breath / sigh: unusually large inhalation peak (> 2.4x median peak height)
    if len(peaks) >= 3:
        p_vals = np.array([wave_out[p] for p in peaks])
        med_p = float(np.median(p_vals))
        for p in peaks:
            if wave_out[p] > max(med_p * 2.4, amp_scale * 2.8):
                ev.append(Event("deep_breath_sigh", float(max(t[0], t[p] - 0.8)), float(min(t[-1], t[p] + 0.8)),
                                round(float(wave_out[p] / (med_p + 1e-6)), 2),
                                {"note": "large thoracic inhale/sigh"}))

    # Breath-hold / thoracic freeze: very low oscillation for >= 6 s while torso is steadily visible
    env = smooth(np.abs(w_clean), max(3, int(fps * 1.5)))
    flat = still & (env < amp_scale * 0.25)
    for a, b in runs(flat):
        dur = float(t[b - 1] - t[a])
        if dur >= 6.0:
            ev.append(Event("breath_hold", float(t[a]), float(t[b - 1]), round(dur, 1),
                            {"dur_s": round(dur, 1), "note": "reduced chest movement / possible breath hold"}))

    return ev, {"available": True, "breath_rpm": rpm, "still_share": round(float(still.mean()), 2)}


def pos_rppg(rgb: np.ndarray, fps: float, win_s: float = 1.6) -> np.ndarray:
    """Plane-Orthogonal-to-Skin (POS, Wang et al. 2017) pulse extraction from (N, 3) mean skin RGB."""
    N = len(rgb)
    L = max(8, int(round(win_s * fps)))
    H = np.zeros(N, np.float64)
    if N <= L:
        return H
    P = np.array([[0.0, 1.0, -1.0], [-2.0, 1.0, 1.0]], np.float64)
    for i in range(0, N - L + 1):
        C = rgb[i:i + L].astype(np.float64)
        mu = C.mean(axis=0, keepdims=True)
        if np.any(mu < 1.0):
            continue
        Cn = C / mu
        S_proj = Cn @ P.T  # (L, 2)
        s1, s2 = S_proj[:, 0], S_proj[:, 1]
        alpha = np.std(s1) / (np.std(s2) + 1e-9)
        h = s1 + alpha * s2
        h = h - h.mean()
        H[i:i + L] += h
    return H


def analyse_rppg_and_flushing(S: dict, base=None) -> tuple[list[Event], dict]:
    """Extract quality-gated rPPG heart-rate estimate (POS) and CIELAB a* facial flushing."""
    t = S["t"]
    N = len(t)
    ev: list[Event] = []
    out: dict = {"rppg_available": False, "rppg_quality": 0.0, "hr_bpm": None, "hr_trend": None,
                 "flushing_available": False}
    if N < 60 or "_face_rgb" not in S:
        out["reason"] = "no skin ROI track"
        return ev, out

    fps = 1.0 / max(1e-6, float(np.median(np.diff(t))))
    dur = float(t[-1] - t[0])
    rgb = S["_face_rgb"]
    fpx = S.get("face_px", np.full(N, np.nan))
    med_px = float(np.nanmedian(fpx)) if np.isfinite(fpx).any() else 0.0
    ok = np.isfinite(rgb).all(axis=1) & (S.get("face_present", np.ones(N)) > 0)

    # Lighting flicker check via background luma
    luma = S.get("_bg_luma")
    luma_stable = True
    if luma is not None and np.isfinite(luma).sum() > 10:
        luma_cv = float(np.nanstd(luma) / (np.nanmean(luma) + 1e-6))
        if luma_cv > 0.12:
            luma_stable = False

    # Facial flushing (CIELAB a* shift when lighting is stable)
    if "face_redness" in S and luma_stable and ok.mean() > 0.4 and med_px >= 90:
        red = smooth(S["face_redness"], max(3, int(fps * 1.0)))
        out["flushing_available"] = True
        if base is not None and "face_redness" in base.med:
            zr = base.z("face_redness", red)
            cuts = S.get("_cut", np.zeros(N, bool))
            zr[cuts] = np.nan
            for a, b in runs(np.nan_to_num(zr > 3.0) & (red - base.med["face_redness"] > 2.5)):
                if t[b - 1] - t[a] >= 3.0:
                    ev.append(Event("facial_flush", float(t[a]), float(t[b - 1]),
                                    round(float(np.nanmax(zr[a:b])), 2),
                                    {"delta_a": round(float(np.nanmax(red[a:b] - base.med["face_redness"])), 1)}))

    # Strict rPPG quality gating
    if fps < 14.5 or dur < 8.0 or med_px < 100 or ok.mean() < 0.7 or not luma_stable:
        out["reason"] = "requires >=15fps, >=8s, face>=100px, steady lighting"
        return ev, out

    # Motion check: reject if head is moving fast most of the time
    hspd = S.get("head_speed", np.zeros(N))
    med_hspd = float(np.nanmedian(hspd[ok])) if np.isfinite(hspd[ok]).any() else 0.0
    if med_hspd > 35.0:
        out["reason"] = "head motion too high for rPPG"
        return ev, out

    # Interpolate tiny gaps and run POS + bandpass (0.75-2.8 Hz = 45-168 BPM)
    rgb_fill = rgb.copy()
    idx = np.arange(N)
    valid = np.where(ok)[0]
    for ch in range(3):
        rgb_fill[:, ch] = np.interp(idx, valid, rgb[valid, ch])
    raw_pulse = pos_rppg(rgb_fill, fps)
    pulse = _bandpass(raw_pulse, fps, 0.75, 2.8, order=3)
    if pulse is None:
        out["reason"] = "bandpass failed"
        return ev, out
    if len(pulse) == N:
        S["pulse_wave"] = np.where(ok, pulse, np.nan)   # exposed for overlays / LLM tools

    # Spectral peak + SNR (signal power within +-0.15 Hz of peak vs total band power)
    w_hann = np.hanning(len(pulse))
    nfft = 1 << int(np.ceil(np.log2(max(len(pulse) * 2, 512))))
    spec = np.abs(np.fft.rfft(pulse * w_hann, nfft)) ** 2
    freqs = np.fft.rfftfreq(nfft, 1.0 / fps)
    band = (freqs >= 0.75) & (freqs <= 2.8)
    bf, bs = freqs[band], spec[band]
    if len(bs) == 0 or bs.sum() <= 0:
        return ev, out
    pk_i = int(np.argmax(bs))
    f_peak = float(bf[pk_i])
    sig_band = np.abs(bf - f_peak) <= 0.15
    snr_ratio = float(bs[sig_band].sum() / (bs.sum() + 1e-12))
    # Quality score 0..1 calibrated conservatively
    qual = round(float(np.clip((snr_ratio - 0.18) / 0.42, 0.0, 1.0)), 2)
    out["rppg_quality"] = qual
    if qual >= 0.35:
        bpm = round(f_peak * 60.0, 1)
        out["rppg_available"] = True
        out["hr_bpm"] = bpm
        # Compare first half vs second half HR trend on clips >= 18 s
        if dur >= 18.0:
            half = len(pulse) // 2
            bpms = []
            for seg in (pulse[:half], pulse[half:]):
                sp = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), nfft)) ** 2
                s_b = sp[band]
                bpms.append(float(bf[int(np.argmax(s_b))]) * 60.0)
            diff = round(bpms[1] - bpms[0], 1)
            out["hr_trend"] = "rising" if diff > 5 else ("falling" if diff < -5 else "steady")
            out["hr_delta_bpm"] = diff
    else:
        out["reason"] = f"rPPG spectral SNR too low (quality={qual}; likely compression or motion)"
    return ev, out


def analyse_physiology(S: dict, base=None) -> tuple[list[Event], dict]:
    ev_b, b_info = analyse_breathing(S)
    ev_r, r_info = analyse_rppg_and_flushing(S, base)
    return ev_b + ev_r, {"breathing": b_info, "rppg": r_info}
