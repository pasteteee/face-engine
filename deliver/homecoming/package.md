# UO · The smile you can't fake — publishing package

## Files
- `UO_homecoming_EN.mp4` — main video, 16:9, English narration (2:30)
- `UO_homecoming_RU.mp4` — same video, Russian narration and Russian on-screen text
- `UO_homecoming_RU_voiceover.wav` — Russian narration only, as a separate track
- `UO_homecoming_short_EN.mp4`, `UO_homecoming_short_RU.mp4` — 9:16 Shorts
- `thumbs/thumb_A.png`, `thumb_B.png`, `thumb_C.png` — 1280×720
- `work/` — brief, scripts EN/RU, engine measurements, sources.csv

## Title options (EN)
1. The Smile You Can't Fake: What a Face Does When a Soldier Comes Home
2. We Measured Real Joy. It Isn't a Smile.
3. Posed vs Real: The Order Your Face Can't Fake

## Description (EN)
Can you fake the happiest face a person ever makes? The famous "eye crease" of a real smile (the Duchenne marker) can be posed: a 2009 study found it in posed smiles too. So we measured something harder to control: the order and timing of the face, and how often real joy even faces the camera.

We ran our face engine on public-domain DVIDS homecoming videos. A smile posed for a camera switched on at the mouth in half a second, with the cheeks following later and lower. A father greeting his son home showed the reverse order: cheeks and eyes first, the smile about two seconds later. And during one reunion our engine could read the girl's face in only 17% of frames, against 99.5% when she posed for a photo minutes later.

What we can't say: a fast smile is not proof of a fake one. These are a few families filmed on the move; this is a pattern, not proof.

00:00 Not a smile
00:14 The rule everyone knows
00:34 Chapter 1 · The posed smile
00:58 Chapter 2 · The real one
01:47 Chapter 3 · The camera problem
02:04 What we can't say

Studies:
- Krumhuber, E. G., & Manstead, A. S. R. (2009). Can Duchenne smiles be feigned? New evidence on felt and false smiles. Emotion, 9(6), 807–820. https://doi.org/10.1037/a0017852
- Schmidt, K. L., Ambadar, Z., Cohn, J. F., & Reed, L. I. (2006). Movement differences between deliberate and spontaneous facial expressions: Zygomaticus major action in smiling. Journal of Nonverbal Behavior, 30, 37–52. https://sites.pitt.edu/~kschmidt/schmidt06DS.pdf
- Aragón, O. R., Clark, M. S., Dyer, R. L., & Bargh, J. A. (2015). Dimorphous expressions of positive emotion. Psychological Science, 26(3), 259–273. https://doi.org/10.1177/0956797614561044

Footage (all U.S. Department of Defense, public domain, via DVIDS):
- Air Force son returns from deployment, surprises his Coast Guard father (2014) — https://www.dvidshub.net/video/338685
- SURPRISE!: Signal Leader Gives Daughter Unbelievable Gift (2012) — https://www.dvidshub.net/video/194159
- An emotional homecoming for US soldiers (2024) — https://www.dvidshub.net/video/949591
- Deployed mom surprises kids with early return (2020) — https://www.dvidshub.net/video/746401

The appearance of U.S. Department of Defense (DoD) visual information does not imply or constitute DoD endorsement.

Commentary and opinion. Facial readings are our interpretation of measured movement, not a claim about what anyone thought or felt; nonverbal behaviour is not a reliable lie detector (Bond & DePaulo, 2006). Slow motion and zoom are labelled on screen as analysis aids. AI voice. Original music made in code.

## Tags
military homecoming, surprise reunion, soldier comes home, duchenne smile, real vs fake smile, body language, micro expressions, facial expressions, psychology, emotion science, tears of joy, on the record, under oath

## Pinned comment
Which face surprised you most: the father who shouted before he smiled, or the girl whose face the camera couldn't even catch? Next on On the Record: the same test on faces that have every reason to perform.

## Russian title / description (for the RU upload)
**Улыбка, которую не подделать: что делает лицо, когда солдат возвращается домой**
Складку у глаз (маркер Дюшена) можно подделать: исследование 2009 года нашло её и в позированных улыбках. Поэтому мы измерили то, чем управлять труднее: порядок и время движений лица. Улыбка на камеру включилась ртом за полсекунды, щёки догнали позже и ниже. У отца, встретившего сына, всё наоборот: сначала щёки и глаза, улыбка через две секунды. А во время встречи движок смог прочитать лицо девушки только в 17% кадров, против 99,5% на фото. Это закономерность, а не доказательство. (Те же источники, оговорка DoD и дисклеймер, что и в EN.)

## TikTok / Instagram caption
Real joy doesn't face the camera. We measured it. Full story on our YouTube: On the Record

## Labels and settings
- Altered or synthetic content: **No** (real footage; slow-mo/zoom labelled as analysis). "AI voice" in the description.
- Made for kids: **No** (psychology commentary for general audiences; children appear only as filmed by DoD).
- Music: original, synthesized in code. No licensed tracks.
- Children and families: no names on screen or in text; DVIDS on-screen name lower-thirds were not used.

## Compliance check (youtube-content-compliance) — verdict: PASS, with two notes
| Item | Status |
|---|---|
| Sources | 4 DVIDS videos, U.S. DoD, public domain; page URLs in `work/sources.csv` (downloaded 2 Dec 2026) |
| Forbidden material | None: no C-SPAN, network or pool footage, no third-party music. Clip 844970 (family phone videos) was not used |
| Original contribution | Own measurements, graphs, narration, structure; not a compilation |
| Wording | Describes, never accuses; "what we can't say" block; claims tied to measured timecodes |
| Disclosures | DoD non-endorsement line, standing disclaimer, "AI voice", original music; altered/synthetic = No |
| Made for kids | No |
| Note 1 | Children appear as filmed by DoD. No names are used anywhere; keep it that way in comments and replies |
| Note 2 | Clip 949591 contains burned-in DVIDS subtitles and a corner watermark; the used span (57.3–62.5 s) is cropped to avoid both |
| Before publishing | Run YouTube Checks; keep `work/sources.csv` for any Content ID dispute (5-day window) |

## Accuracy notes
- The father's measured moment (DVIDS 338685, 17–20 s) is ~12 s after the son walks in; the first sight (2–5 s) is in profile and was not measurable. The narration says "seconds after the hug" so the edit does not change what happened.
- Engine numbers are single-face measurements on low-resolution footage (see `work/script_final.md`), presented as observations, not population statistics.
