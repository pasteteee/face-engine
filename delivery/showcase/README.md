# Everything it sees: face-engine v3 showcase

`everything_it_sees.mp4`: 1920x1080, 30 fps, 3:07. Every scene has a "what it probably means" box built from the measured numbers. Made with `demo/render_showcase.py`; every number on screen comes from engine runs (`python -m fengine analyze <clip> --profile full --auto-asr --lang en`).

| Scene | Module | Clip |
|---|---|---|
| 01 | Face: 52 muscle channels, micro-events | Nick Hague post-flight interview, NASA 2019 |
| 02 | Eyes: gaze, blinks, eye contact | Apollo 11 crew pre-launch press conference, NASA 1969 |
| 03 | Pulse from skin colour (rPPG, 97 bpm, quality 0.44), breathing 18/min | Hague |
| 04 | Voice: pitch, loudness, sentence endings | Hague |
| 05 | Words: I vs we, hedges, certainty | Hague |
| 06 | Lips: phrase check with the sound off (right 1st guess on this clip) | Jeanette Epps, NASA |
| 07 | Hands: open palms, beats, self-touch | Hague |
| 08 | Phone: scrolls and taps from screen motion | Mixkit (free license) |
| 09 | Body: 33-point skeleton in microgravity | Christina Koch on the ISS, NASA 2019 |
| 10 | Two people: gaze network, mutual gaze 37%, blink sync 0.62 | Jessica Meir with a NASA host, 2019 |
| 11 | Camera: shot size, angle, light, cuts | Apollo 11 press conference |
| chart | One answer, four channels around "a rocket that disintegrated underneath me" | Hague |
| 12 | Psychology layer: hypotheses with confidence and alternatives | Hague |

All footage is NASA (public domain) except the phone clip (Mixkit free license).
Measurements of movement, sound and words against each person's own baseline. Not a lie detector.
