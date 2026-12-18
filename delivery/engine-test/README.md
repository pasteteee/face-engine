# face-engine · test run (Dec 2026)

`face_engine_test.mp4` — 1920×1080, 86 s. Internal test, not for upload as-is (NASA insignia in frame; Mixkit
licence allows use in videos, but check before publishing).

Sections: face while talking → listening → "same person, three moments" chart → lips (mouth close-up, mouth-shape
ribbon) → lip-check chart → scrolling and typing on a phone → what the reading model gets.

Every number on screen comes from the engine (`demo/render_test.py` recomputes them).

## Sources
- NASA, *Artemis Interviews with NASA Astronaut Jeanette Epps*, 4 Oct 2019, images.nasa.gov id
  `iss061m2627771232_Live_Interviews_Jeanette_Epps_191004`, segment 1:00–3:00. NASA media: public domain
  (no endorsement implied; NASA insignia rules apply to publishing).
- Mixkit free stock: 42133 "A man's hand scrolling on a sales page", 41173 "Man texting on WhatsApp",
  41174 "Happy man texting on his smartphone" (Mixkit free licence).
- Transcript for checking lips: faster-whisper base.en (audio only used as ground truth, never by the lip check).

## Reports
`reports/` holds the evidence packs the engine wrote for each clip (what a small model reads).
