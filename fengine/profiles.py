"""Execution profiles controlling which perception & analysis subsystems run.

Profiles keep routine runs fast and focused:
  interview : multi-person face/iris/body/hands/voice/physiology/presence/psychology; skips phone/object detector
  coaching  : self-coaching focus (executive presence, vocal authority, gesture synchrony, gaze hold, ASR)
  cinema    : movie scenes, debates & internet videos (full 12-domain analysis: cinematography, multi-person
              gaze network, lower-body/gait, object barriers/adaptors, LIWC psycholinguistics, EVM/swallow, ASR)
  ux-phone  : enables phone object detector + screen optical flow + finger tap/scroll/typing analysis
  full      : enables every single subsystem across all 12 domains
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Profile:
    name: str
    enable_phone: bool = False
    enable_objects: bool = False
    enable_body: bool = True
    enable_hands: bool = True
    enable_voice: bool = True
    enable_physiology: bool = True
    enable_presence: bool = True
    enable_facial_dynamics: bool = True
    enable_kinetics: bool = True
    enable_social: bool = True
    enable_psycholinguistics: bool = True
    enable_cinema: bool = False
    enable_asr: bool = False
    max_faces: int = 4
    max_poses: int = 2
    description: str = ""


PROFILES: dict[str, Profile] = {
    "interview": Profile(
        name="interview",
        enable_phone=False,
        enable_objects=False,
        enable_body=True,
        enable_hands=True,
        enable_voice=True,
        enable_physiology=True,
        enable_presence=True,
        enable_facial_dynamics=True,
        enable_kinetics=True,
        enable_social=True,
        enable_psycholinguistics=True,
        enable_cinema=False,
        enable_asr=False,
        max_faces=4,
        max_poses=2,
        description="Interviews, negotiations, documentaries: face, iris gaze, body, voice, physiology, presence, psychology & intent.",
    ),
    "coaching": Profile(
        name="coaching",
        enable_phone=False,
        enable_objects=False,
        enable_body=True,
        enable_hands=True,
        enable_voice=True,
        enable_physiology=True,
        enable_presence=True,
        enable_facial_dynamics=True,
        enable_kinetics=True,
        enable_social=False,
        enable_psycholinguistics=True,
        enable_cinema=False,
        enable_asr=True,
        max_faces=2,
        max_poses=1,
        description="Executive presence & self-coaching: posture gravitas, VDR, gaze hold, downward inflection, gesture sync, LIWC.",
    ),
    "cinema": Profile(
        name="cinema",
        enable_phone=False,
        enable_objects=True,
        enable_body=True,
        enable_hands=True,
        enable_voice=True,
        enable_physiology=True,
        enable_presence=True,
        enable_facial_dynamics=True,
        enable_kinetics=True,
        enable_social=True,
        enable_psycholinguistics=True,
        enable_cinema=True,
        enable_asr=True,
        max_faces=6,
        max_poses=4,
        description="Movie scenes, debates & viral videos: all 12 domains including cinematography, gaze network, gait/feet, props, LIWC & sub-visuals.",
    ),
    "ux-phone": Profile(
        name="ux-phone",
        enable_phone=True,
        enable_objects=True,
        enable_body=True,
        enable_hands=True,
        enable_voice=False,
        enable_physiology=False,
        enable_presence=False,
        enable_facial_dynamics=False,
        enable_kinetics=False,
        enable_social=False,
        enable_psycholinguistics=False,
        enable_cinema=False,
        enable_asr=False,
        max_faces=2,
        max_poses=1,
        description="Phone UX & finger interaction: phone detector, screen optical flow, taps, scrolls, typing bursts.",
    ),
    "full": Profile(
        name="full",
        enable_phone=True,
        enable_objects=True,
        enable_body=True,
        enable_hands=True,
        enable_voice=True,
        enable_physiology=True,
        enable_presence=True,
        enable_facial_dynamics=True,
        enable_kinetics=True,
        enable_social=True,
        enable_psycholinguistics=True,
        enable_cinema=True,
        enable_asr=True,
        max_faces=6,
        max_poses=4,
        description="Every subsystem enabled across all 12 behavioral & cinematic domains.",
    ),
}


def get_profile(name: str | None) -> Profile:
    key = (name or "interview").strip().lower()
    if key not in PROFILES:
        raise ValueError(f"Unknown profile {name!r}; expected one of {sorted(PROFILES)}")
    return PROFILES[key]
