# face-engine · Shorts (Dec 2026)

Three vertical Shorts (1080×1920, 30 fps, AAC) that show the engine working on real footage.
Every marker and number on screen comes from the engine run on that clip (`demo/render_shorts.py`).
On-screen text is English; there is no voice-over, the original interview audio plays under the graphics.

| File | Length | What it shows | Source clip |
|---|---|---|---|
| `face_engine_short_predict.mp4` | 28.8 s | Lips part while he listens, the engine calls "about to speak", he answers; 3 real hits, then the honest score for the whole 4-minute clip: 13 of 23 calls right, 11 of 17 answers seen coming, typical head start 0.4 s, blind guess 27% | Wiseman, 26:00–30:00 |
| `face_engine_short_muscles.mp4` | 33.5 s | Facial action units light up against his own baseline (8 meters), brow raise and smile caught, "his normal vs this moment", myth check on eye-crinkle smiles (60–83% of posed smiles have them) | Wiseman, 26:00–30:00 |
| `face_engine_short_hands.mp4` | 24.4 s | Arm and hand skeleton with fingertip trails on the ISS, big gestures and palms-up flagged vs his normal, totals for the 4-minute answer | Cassidy, 1:00–5:00 |

## Suggested titles
- predict: "This AI knew he'd speak before he did" · "His lips gave him away 0.4 s early"
- muscles: "What an AI sees in your face" · "Your face, measured 30 times a second"
- hands: "What an astronaut's hands say in zero-g"

## Sources and rights
- NASA, *Live Shots with NASA Astronaut Reid Wiseman*, 22 Aug 2019, images.nasa.gov id
  `iss060m262341131_Reid_Wiseman_Live_Shots_Baltimore_MD_Artemis_2019_0822`.
- NASA, *Expedition 63 In-Flight Event, Chris Cassidy with CNN*, 12 May 2020, images.nasa.gov id
  `iss063m261331634_EXP_63_InFlight_Cassidy_CNN_At_Home_200512`.
- NASA media is public domain. NASA insignia and the Artemis logo are visible in frame: NASA's media guidelines
  forbid implying endorsement, so keep titles and descriptions neutral and credit NASA as the footage source.
- Sound effects are synthesized in code.

## Limits shown honestly in the videos
- The "about to speak" call is a 1.5 s-horizon cue from lip/jaw opening. It is right 57% of the time on this clip
  vs 27% for a blind guess; the Short says so.
- Facial measurements are movements, not feelings. The Cassidy face is small in frame, so the hands Short uses only
  hand and body signals.
