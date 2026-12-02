# UO · The Sweat Was Scripted (Twenty-One 1956 → House hearing 1959)

Series: UNDER OATH (On the Record). Format: Short 9:16, EN narration + separate RU voiceover version.
Status (2 Dec 2026): EN and RU renders in `out/`. Planner: videos/fe-quiz.

## Files
- `out/UO_quiz_en.mp4`, `out/UO_quiz_ru.mp4` — final renders (1080×1920, 30 fps).
- `work/facts.csv`, `work/sources.csv`, `work/script_beats.md` — facts (all verified), sources, beat table.
- `vo/en`, `vo/ru` — voiceover lines (.txt) and audio (.wav); `vo/vo_lines_*.txt`.
- `footage/clips/` — public-domain You Bet Your Life 1954 clips; `footage/rights_log.csv`, `footage/findings.csv` (why no 1959 hearing footage).
- `footage/engine/` — face-engine reports for the contestant (baseline vs thinking, `--neutral` = calm close-up).
- `render.py` + `text.json` + `footage/clips.json` — rebuild: `python3 render.py en|ru`.

## Face-engine results (1954 contestant, crops upscaled 3×, faces are small → body signals only on screen)
| Moment | Face touch | Arms crossed |
|---|---|---|
| Chatting with host (baseline, 20 s) | 0% | 0% |
| First questions (round_a 0–6 s) | 0% | 46% |
| Jackpot question (12–20 s) | 42% | 0% |
| Conferring (round_b 18–30 s) | 33% | 3% |
AU-level face numbers were not used on screen: face height ≈ 40 px in the source, reliability 0.5–0.9.

## Compliance check (youtube-content-compliance)
| Item | Verdict | Note |
|---|---|---|
| Footage | PASS (verify) | Only You Bet Your Life 1954 (archive.org GrouchoChair, PD mark; 1950s film episodes widely documented as non-renewed). US Copyright Office renewal not checked → log says verify. No Twenty-One/NBC kinescopes, no C-SPAN/network/newsreel copies. Host not shown; sponsor (DeSoto) frames excluded. |
| Hearing | PASS | Drawn RECONSTRUCTION, labelled on screen. Quotes verbatim from the 1959 House hearing record (US gov, PD), via historymatters.gmu.edu. Enright's AC quote from PBS American Experience is quoted in narration only (short, attributed). |
| Wording | PASS | No "liar"; Van Doren's own words ("deeply involved, in a deception"); 54% vs 50% beat (Bond & DePaulo 2006). Private 1954 contestant is unnamed and described neutrally. |
| Original contribution | PASS | Own measurement, own graphics, own story structure. |
| Labels | TODO at upload | "AI voice" in description; slow-mo labelled ANALYSIS AID on screen; altered/synthetic toggle = No (reconstruction is clearly drawn). |
| Music | PASS | Synth drone + ticks generated in code. |
| Made for kids | No | |

## Package (EN)
Title: The sweat was scripted: TV's rigged quiz, explained by a 1954 face
Alt: They taught him how to look nervous (1950s quiz scandal)
Description:
In 1956, a TV producer taught a quiz contestant how to look under pressure: bite the lip, pat the brow, pause five seconds. Three years later, both champions told Congress. We put a real, uncoached 1954 quiz contestant through our face engine to see what genuine pressure looks like.
Full story on our YouTube: On the Record.

Sources: House Committee on Interstate and Foreign Commerce, Investigation of Television Quiz Shows, 86th Cong. (1959): https://historymatters.gmu.edu/d/6565 · https://historymatters.gmu.edu/d/6566 · PBS American Experience, Quiz Show Scandal: https://www.pbs.org/wgbh/americanexperience/films/quizshow/ · 47 U.S.C. §509: https://www.law.cornell.edu/uscode/text/47/509 · Footage: You Bet Your Life (1954), public domain, https://archive.org/details/GrouchoChair · Bond & DePaulo (2006).
Commentary and opinion. Facial and body readings are our interpretation of measured movement, not a claim about what anyone thought or felt; nonverbal behaviour is not a reliable lie detector (Bond & DePaulo, 2006). Booth and hearing scenes are drawn reconstructions. AI voice.
Tags: quiz show scandal, Twenty-One, Charles Van Doren, Herbert Stempel, body language, 1950s TV, You Bet Your Life
