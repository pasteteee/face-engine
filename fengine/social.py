"""Domain 7: Multi-Person Gaze Network, Social Referencing (Alliance Check), Laugh Gaze Target,
Mutual Gaze, Blink Synchrony, Turn-Taking / Interruption Dominance & Crowd Coherence.
"""
from __future__ import annotations

import numpy as np

from .events import Event, runs, smooth


def analyse_social_dynamics(S: dict, transcript: list | None = None) -> tuple[list[Event], dict]:
    """Build multi-person attention graph, alliance checks, mutual gaze, blink synchrony,
    conversational airtime/interruptions, and crowd coherence."""
    t = S["t"]
    N = len(t)
    ev: list[Event] = []
    pt = S.get("_people_tracks")
    fps = 1.0 / max(1e-6, float(np.median(np.diff(t)))) if N > 1 else 30.0

    # Conversational dominance from transcript (works even on single-camera / alternating cuts!)
    conv: dict = {"airtime_subject_share": None, "competitive_interruptions": 0, "cooperative_overlaps": 0}
    if transcript:
        subj_s = sum(max(0.0, float(s.get("t1", 0)) - float(s.get("t0", 0))) for s in transcript if s.get("speaker") == "subject")
        oth_s = sum(max(0.0, float(s.get("t1", 0)) - float(s.get("t0", 0))) for s in transcript if s.get("speaker") == "other")
        tot_s = subj_s + oth_s
        if tot_s > 0.5:
            conv["airtime_subject_share"] = round(subj_s / tot_s, 2)
        for a, b in zip(transcript, transcript[1:]):
            sa, sb = a.get("speaker"), b.get("speaker")
            if sa in ("subject", "other") and sb in ("subject", "other") and sa != sb:
                overlap = float(a.get("t1", 0)) - float(b.get("t0", 0))
                if overlap > 0.12:
                    bdur = float(b.get("t1", 0)) - float(b.get("t0", 0))
                    if bdur >= 1.2:
                        conv["competitive_interruptions"] += 1
                        ev.append(Event("competitive_interruption", float(b["t0"]), float(a["t1"]),
                                        round(overlap, 2), {"interrupter": sb}))
                    else:
                        conv["cooperative_overlaps"] += 1

    if pt is None or pt.ndim != 3 or pt.shape[1] < 2:
        return ev, {"available": False, "people_tracked": 1, "conversation": conv}

    P = pt.shape[1]
    has_gaze = pt.shape[2] >= 12
    # Summary indices: 0=cx, 1=cy, 2=fh, 3=yaw, 4=pitch, 6=smile, 9=gx, 11=blink, 13=mgap
    # Directed gaze matrix: person i looks toward person j if i's gaze/yaw points toward j's x position
    looks_mat = np.zeros((P, P), float)
    covis_mat = np.zeros((P, P), float)
    mutual_frames = 0
    covis_01 = 0

    for i in range(P):
        for j in range(P):
            if i == j:
                continue
            both = np.isfinite(pt[:, i, 0]) & np.isfinite(pt[:, j, 0])
            cnt = int(both.sum())
            covis_mat[i, j] = cnt
            if cnt < 5:
                continue
            dx = pt[both, j, 0] - pt[both, i, 0]  # + = j is to image-right (i's left)
            yaw_i = pt[both, i, 3] + (pt[both, i, 9] * 25.0 if has_gaze else 0.0)
            # In our convention yaw > 0 = subject turns to their left (image right)
            aligned = ((dx > 0) & (yaw_i > 10.0)) | ((dx < 0) & (yaw_i < -10.0))
            looks_mat[i, j] = float(aligned.mean())
            if i == 0 and j == 1:
                covis_01 = cnt
                dx_rev = -dx
                yaw_j = pt[both, j, 3] + (pt[both, j, 9] * 25.0 if has_gaze else 0.0)
                aligned_j = ((dx_rev > 0) & (yaw_j > 10.0)) | ((dx_rev < 0) & (yaw_j < -10.0))
                mutual_frames = int((aligned & aligned_j).sum())

    # Attention center (highest incoming gaze share)
    in_deg = looks_mat.sum(axis=0)
    attn_leader = int(np.argmax(in_deg)) if in_deg.max() > 0.1 else None

    # Social referencing / alliance check (3+ people: while B talks, A glances at C)
    alliance_checks = 0
    if P >= 3 and pt.shape[2] >= 14:
        for b_idx in range(P):
            # B speaking proxy from mouth gap velocity
            mg = pt[:, b_idx, 13]
            ok_b = np.isfinite(mg)
            if ok_b.sum() < 15:
                continue
            b_talk = ok_b & (np.abs(np.gradient(np.nan_to_num(mg))) * fps > 0.08)
            for a_idx in range(P):
                if a_idx == b_idx:
                    continue
                for c_idx in range(P):
                    if c_idx in (a_idx, b_idx):
                        continue
                    all3 = b_talk & np.isfinite(pt[:, a_idx, 0]) & np.isfinite(pt[:, c_idx, 0])
                    if all3.sum() < 8:
                        continue
                    dx_ac = pt[:, c_idx, 0] - pt[:, a_idx, 0]
                    yaw_a = pt[:, a_idx, 3] + (pt[:, a_idx, 9] * 25.0 if has_gaze else 0.0)
                    glance = all3 & (((dx_ac > 0) & (yaw_a > 14.0)) | ((dx_ac < 0) & (yaw_a < -14.0)))
                    for s0, s1 in runs(glance):
                        if 0.25 <= (t[s1 - 1] - t[s0]) <= 2.5:
                            alliance_checks += 1
                            ev.append(Event("alliance_check", float(t[s0]), float(t[s1 - 1]), 1.0,
                                            {"watcher": a_idx, "speaker": b_idx, "target": c_idx,
                                             "note": f"person {a_idx} checked person {c_idx} while person {b_idx} spoke"}))

    # Laugh gaze target (when 2+ people smile together > 0.35, who looks at whom)
    laugh_targets = []
    if P >= 2:
        smiles = np.nan_to_num(pt[:, :, 6], nan=0.0) > 0.35
        grp_laugh = smiles.sum(axis=1) >= 2
        for s0, s1 in runs(grp_laugh):
            if t[s1 - 1] - t[s0] >= 0.4:
                # Check if person 0 turned toward person 1 during group laugh
                dx01 = np.nanmean(pt[s0:s1, 1, 0] - pt[s0:s1, 0, 0])
                y0 = np.nanmean(pt[s0:s1, 0, 3])
                if np.isfinite(dx01) and np.isfinite(y0) and ((dx01 > 0 and y0 > 12) or (dx01 < 0 and y0 < -12)):
                    laugh_targets.append({"t0": round(float(t[s0]), 1), "from": 0, "to": 1})
                    ev.append(Event("laugh_gaze_target", float(t[s0]), float(t[s1 - 1]), 1.0,
                                    {"note": "turned toward partner during shared laugh (affinity check)"}))

    # Blink synchrony between person 0 and person 1
    blink_sync = None
    if has_gaze and covis_01 >= max(30, int(fps * 3)):
        b0 = np.where((pt[:-1, 0, 11] <= 0.5) & (pt[1:, 0, 11] > 0.5))[0]
        b1 = np.where((pt[:-1, 1, 11] <= 0.5) & (pt[1:, 1, 11] > 0.5))[0]
        if len(b0) >= 3 and len(b1) >= 3:
            t0_b, t1_b = t[b0], t[b1]
            hits = sum(1 for x in t0_b if np.any(np.abs(t1_b - x) <= 0.8))
            blink_sync = round(hits / len(t0_b), 2)

    # Crowd coherence (3+ people moving head in the same direction simultaneously)
    crowd_coh = None
    if P >= 3:
        yaws = pt[:, :, 3]
        ok_cnt = np.isfinite(yaws).sum(axis=1)
        if (ok_cnt >= 3).sum() >= 15:
            dy = np.gradient(np.nan_to_num(yaws, nan=0.0), axis=0) * fps
            signs = np.sign(dy) * (np.abs(dy) > 8.0)
            agree = np.abs(signs.sum(axis=1)) / np.maximum(1, ok_cnt)
            crowd_coh = round(float(np.mean(agree[ok_cnt >= 3])), 2)

    return ev, {
        "available": bool(covis_01 >= 10),
        "people_tracked": P,
        "gaze_network_matrix": np.round(looks_mat, 2).tolist(),
        "attention_center_person": attn_leader,
        "mutual_gaze_share": round(mutual_frames / max(1, covis_01), 2) if covis_01 else None,
        "alliance_checks": alliance_checks,
        "laugh_gaze_targets": laugh_targets[:8],
        "blink_synchrony": blink_sync,
        "crowd_coherence": crowd_coh,
        "conversation": conv,
    }
