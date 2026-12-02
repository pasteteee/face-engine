# Babe Ruth Day, 1947: "Nobody Told Him" (On the Record · Real Story, face-engine)

Status (2 Dec 2026): rendered. English video + Russian voiceover version. Waiting for the owner's review and publish decision.

## Files
- `babe-ruth-1947.mp4`: English, 16:9 1080p, 5:53.
- `babe-ruth-1947_RU.mp4`: same picture with the Russian voiceover (on-screen text stays English).
- `babe-ruth-1947_ru.wav`, `babe-ruth-1947_en.wav`: full audio mixes.
- `thumb_A.jpg` (main), `thumb_B.jpg`, `thumb_C.jpg`: 1280×720.
- `youtube.md`: titles, description, chapters, tags, settings.
- `script_two_track.md`: beat table (screen + voice, EN and RU).
- `analysis/`: face-engine JSON for the close-up, transcript (offline Whisper small.en), voice measurements, `psych.md` reading.
- `sources.csv`: every source, licence note and URL.

## Episode question and answer
Q: Did Babe Ruth's face show a man who knew he was saying goodbye?
A: The record supports physical strain (almost certainly), control (likely) and not visible grief (unlikely). It cannot show what he knew. He spent the speech on the kids.

## Compliance check (youtube-content-compliance)
| Item | Verdict | Note |
|---|---|---|
| Footage source | PASS, owner note | Universal Newsreel outtakes at NARA. The catalog's item field says "Restricted - Possibly" (copyright). NARA's own blog and series description say MCA/Universal deeded the collection to the US in 1974 without copyright restrictions; caveat: underlying rights in individual stories. No third-party material is visible in the frames used (a broadcaster's microphone flag is incidental). Risk: Getty and stock sellers resell this same footage and may have Content ID on it. If claimed, dispute with `sources.csv` (NARA URLs). |
| Person's likeness | PASS | Babe Ruth's name and likeness are used in a factual documentary/commentary, not in ads or merchandise. Do not use them in sponsor reads or merch. |
| Original contribution | PASS | Own measurements (face-engine, voice), own graphics, own narration; not a template clone. |
| Manipulated media | PASS | No words re-ordered; real-audio quotes play as recorded. Slow motion is used under narration on close-ups and labelled on screen "SLOW MOTION · ANALYSIS". |
| Wording | PASS | Never claims what he knew. "His family later said", "reportedly", probability words. Standing disclaimer in the description. |
| Facts | PASS | Each number traced: 58,339 (SABR); surgery Jan 1947 and artery ligated (SABR, hospital statement); ~80 lb (PBS); no prepared speech (SABR Journal); teropterin from 29 Jun 1947 and "from mice to Babe Ruth" (PopSci); "Joe, I'm gone" (SABR Journal); died 16 Aug 1948, 53. The 1948 reel is dated by reel number (5914), not by the catalog. |
| Labels | PASS | "AI voice narration. Original music." in the description; altered/synthetic toggle = No. |
| Music | PASS | Synthesized in code for this episode (no library track). |
| Made for kids | No | Illness and death; adult audience. |

## Measurements used on screen
- Voice (Praat, same microphones): voiced frames Cardinal 82.5%, Commissioner 82.5% / 78.5%, boy 77.7%, Ruth 44.1% (first 37 s 49.8%, last 57 s 39.4%). 20 pauses in 101 s, longest 2.7 s.
- Face (face-engine, 15 fps, close-up during the speech): gaze averted 15.3% (first 50 s) → 1.7% (last 50 s); head motion 3.7° → 2.9°; lips-apart AU25 0.19 → 0.35; sadness configuration mean 0.02 (0–1); 27 smiles, 0 with cheek raise (AU6).
- Dropped as unreliable: blinks (0 detected, film too soft), chin readings (microphone in front), hand-to-face events (the microphone was read as a hand).
