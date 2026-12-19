# Keeping cool: face-engine v3 on Apollo 13 (1970)

`keeping_cool.mp4`: 1920x1080, 30 fps, 97 s. Made with `demo/render_apollo13.py`; every number on screen comes from the engine runs.

Source: NASA, "Apollo 13 Lunar Landing Abort Press Conference", April 14, 1970 (public domain), 720x486.
Two windows were analysed at 10 fps with `python -m fengine analyze <clip> --profile interview --auto-asr --lang en`:
the flight director's failure timeline (orig. 1:50-3:37) and the first Q&A (orig. 21:20-23:33).

| Close-up windows only | head movement | jaw tension | time with a hand at the face |
|---|---|---|---|
| Reading the timeline (baseline, 592 frames) | x1.0 | x1.0 | 0% |
| As questions open (93 frames) | x2.3 | x2.4 | 28% |
| "People keeping cool" (95 frames) | x0.9 | x0.8 | 0% |

Limits: blinks are not usable here (10 fps, eyes down on notes). In the wide shot the face is ~55 px and the
engine reports face reliability 0.0, so the video does not score the face there. Identity tracking in wide shots
can latch onto the wrong person at the table; the video only uses face data from close-ups.
Movement measured against his own baseline. Not a lie detector.
