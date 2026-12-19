"""Psychological interpretation layer & machine-readable behavioral knowledge catalog.

Gives any human or AI/LLM working with face-engine:
  1. `INDICATOR_CATALOG`: structured definitions of every continuous signal & discrete event —
     its minimal purpose (`min_purpose`), what it measures, standalone limits, cluster conclusions,
     confounders, coaching advice, and scientific evidence tier (`high` | `medium` | `exploratory`).
  2. `CONSTRUCT_SPECS`: 10 multi-cue psychological constructs (cognitive effort, self-soothing,
     guardedness, channel incongruence, receptivity/interest, dignified authority, deferential
     pattern, imminent turn intent, imminent withdrawal, autonomic arousal).
  3. `synthesise_psychology(R)`: turns measured events, hotspots, presence metrics, voice &
     physiology into reliability-gated, hedged psychological observations with benign alternatives
     and practical takeaways — never mind-reading or lie-detection verdicts.
  4. `export_knowledge_schema()`: full JSON specification consumed by `fengine schema` and LLM tools.
"""
from __future__ import annotations

import math

from typing import Any


def _fmt_t(x: float) -> str:
    m, s = divmod(float(x), 60)
    return f"{int(m)}:{s:04.1f}"


# ---------------------------------------------------------------------------------------------
# 1. Machine-readable catalog of events & behavioral indicators
# Each entry documents minimal purpose, standalone vs cluster meaning, confounders & evidence tier.
INDICATOR_CATALOG: dict[str, dict[str, Any]] = {
    # --- FACE & MICRO-EXPRESSIONS ---
    "eyebrow_flash": {
        "category": "face", "tier": "high",
        "what": "Rapid bilateral brow raise (AU1+2) lasting 100-420 ms.",
        "min_purpose": "Detect subconscious greeting, recognition, interest, or social openness.",
        "standalone": "Brief surprise, emphasis on a word, or acknowledgment.",
        "in_cluster": "With lean-in, head tilt, or Duchenne smile -> strong receptivity and positive predisposition.",
        "confounders": "Speaking emphasis habits, reading from a teleprompter.",
        "coaching": "Natural eyebrow flashes when greeting someone immediately boost perceived warmth.",
    },
    "brow_furrow": {
        "category": "face", "tier": "high",
        "what": "Brows pulled down and together (AU4) above dual-state baseline.",
        "min_purpose": "Track mental effort, concentration, skepticism, or displeasure.",
        "standalone": "Deep focus, trying to recall a detail, or squinting against glare.",
        "in_cluster": "With answer delay, lip press, or lean-back -> cognitive friction or disagreement.",
        "confounders": "Bright lighting, eyesight strain, habitual thinking face.",
        "coaching": "Notice chronic brow tension while listening; softening the forehead reduces unintended hostility.",
    },
    "brow_inner": {
        "category": "face", "tier": "medium",
        "what": "Inner brow corners raised without outer brows (AU1 isolated).",
        "min_purpose": "Detect worry, concern, distress, or empathetic sadness.",
        "standalone": "Weak alone; some speakers raise inner brows for verbal emphasis.",
        "in_cluster": "With lip corners down, softer voice, or sigh -> genuine concern or emotional vulnerability.",
        "confounders": "Individual facial anatomy, expressive speaking style.",
        "coaching": "Keep inner brows neutral during neutral topics unless intentionally expressing empathy.",
    },
    "duchenne": {
        "category": "face", "tier": "medium",
        "what": "Smile (AU12) paired with cheek raise / eye crinkle (AU6).",
        "min_purpose": "Distinguish fuller, eye-involving warmth from mouth-only polite smiles.",
        "standalone": "Note: 60-83% of people can pose eye crinkles voluntarily, so it is not infallible proof.",
        "in_cluster": "With delayed onset, open posture, and voice warmth -> authentic rapport.",
        "confounders": "Posed social smiles, squinting in bright light.",
        "coaching": "A slightly delayed smile that reaches the eyes reads as far more genuine than a fixed grin.",
    },
    "contempt_asym": {
        "category": "face", "tier": "medium",
        "what": "One-sided lip corner pull / unilateral dimpler (AU14 + asymmetric AU12).",
        "min_purpose": "Spot skepticism, ambivalence, wry amusement, or subtle dismissal.",
        "standalone": "Could be natural facial asymmetry or playful irony.",
        "in_cluster": "Right after a claim or paired with chin lift / visual block -> skepticism or quiet disagreement.",
        "confounders": "Baseline facial asymmetry, chewing, unilateral speech habit.",
        "coaching": "Avoid unilateral smirks during high-stakes disagreements; they strongly erode trust.",
    },
    "lip_press": {
        "category": "face", "tier": "medium",
        "what": "Lips pressed tightly together (AU24) above dual-state baseline.",
        "min_purpose": "Detect self-restraint, holding back an opinion, or determination.",
        "standalone": "Normal pause between sentences or dry lips.",
        "in_cluster": "Right after a tough question + gaze aversion -> withholding or formulating a careful answer.",
        "confounders": "Bilabial speech sounds (m/b/p) — mitigated by dual talking/listening baseline.",
        "coaching": "Relax the jaw and lips while listening to avoid looking tense or resentful.",
    },
    "lip_suck": {
        "category": "face", "tier": "medium",
        "what": "Lips rolled inward (AU28).",
        "min_purpose": "Detect acute restraint, self-monitoring, or mild anxiety.",
        "standalone": "Habitual lip moistening or pausing before speaking.",
        "in_cluster": "With neck touch, blink burst, or answer delay -> elevated internal tension.",
        "confounders": "Dry lips, lipstick/lip-balm habit.",
        "coaching": "Replace inward lip biting/sucking with a calm closed mouth and slow exhale.",
    },
    "jaw_clench": {
        "category": "face", "tier": "medium",
        "what": "Closed, compressed jaw/chin tension while silent.",
        "min_purpose": "Detect suppressed frustration, resolve, or physical stress.",
        "standalone": "Concentrating or biting down habitually.",
        "in_cluster": "With brow furrow, postural freeze, or sharp inhale -> suppressed irritation or pressure.",
        "confounders": "Chewing, dental tension.",
        "coaching": "Unclench teeth slightly with tongue resting gently to keep the lower face composed.",
    },
    "upper_lower_mismatch": {
        "category": "face", "tier": "high",
        "what": "Mouth smiling while brows furrow or eyes remain tense without cheek lift.",
        "min_purpose": "Detect a 'social mask' — politeness or nervousness overlaying internal tension.",
        "standalone": "Polite smile during an awkward moment.",
        "in_cluster": "Right after criticism or paired with verbal mismatch -> masking discomfort.",
        "confounders": "Sun glare causing simultaneous squint/furrow and smile.",
        "coaching": "Drop forced smiles on serious points; calm neutrality projects far higher dignity.",
    },
    "abrupt_smile_drop": {
        "category": "face", "tier": "medium",
        "what": "Smile snaps off within <= 0.25 s ('off-switch smile').",
        "min_purpose": "Detect performative / courtesy smiling rather than lingering amusement.",
        "standalone": "Quickly transitioning back to serious business.",
        "in_cluster": "With upper_lower_mismatch or chin_tuck -> guarded politeness.",
        "confounders": "Camera cut (guarded), abrupt start of speaking.",
        "coaching": "Let genuine smiles fade naturally over 0.5-1 s instead of snapping to a flat face.",
    },
    "appeasement_smile": {
        "category": "face", "tier": "medium",
        "what": "Non-Duchenne smile appearing right after a tension cue (furrow/lip press).",
        "min_purpose": "Detect nervous tension-diffusing or deferential smiling.",
        "standalone": "Socially polite softening of a serious point.",
        "in_cluster": "With uptalk, rapid micro-nods, or low VDR -> status-lowering appeasement habit.",
        "confounders": "Self-deprecating humor.",
        "coaching": "Resist smiling reflexively to soften firm boundaries; deliver serious points with a calm face.",
    },

    # --- EYES & GAZE ---
    "eye_contact": {
        "category": "gaze", "tier": "high",
        "what": "Iris + head alignment toward the camera/interlocutor cone (0..1).",
        "min_purpose": "Measure direct visual engagement and attentional anchoring.",
        "standalone": "Depends on camera placement relative to the actual interviewer/screen.",
        "in_cluster": "High eye contact on key endings + high VDR -> strong command and conviction.",
        "confounders": "Off-axis webcam, dual monitors, reading notes.",
        "coaching": "Look directly into the lens/interlocutor during the final 3-4 words of every key statement.",
    },
    "visual_dominance_ratio": {
        "category": "gaze", "tier": "high",
        "what": "Ratio of eye contact while speaking divided by eye contact while listening (Dovidio & Ellyson 1982).",
        "min_purpose": "Quantify perceived social confidence/status vs deferential gaze dynamics.",
        "standalone": "0.80-1.25 = confident/balanced; <0.55 = deferential or reading notes heavily.",
        "in_cluster": "High VDR + downward pitch + steady head -> strong executive authority.",
        "confounders": "Looking at slides/notes only while speaking.",
        "coaching": "If VDR < 0.6, practice holding eye contact while delivering points rather than only while listening.",
    },
    "gaze_away": {
        "category": "gaze", "tier": "high",
        "what": "Combined iris + head angle >14 deg off personal baseline for >= 0.6 s.",
        "min_purpose": "Detect cognitive retrieval (breaking visual input to think) or social disengagement.",
        "standalone": "Completely normal during complex memory recall (cognitive load reduction).",
        "in_cluster": "With lean-back, blading, and visual block -> disengagement or avoidance.",
        "confounders": "Interviewer sitting off-camera, checking notes or slides.",
        "coaching": "Break gaze intentionally while thinking, then re-anchor eyes BEFORE delivering your conclusion.",
    },
    "gaze_dart_burst": {
        "category": "gaze", "tier": "high",
        "what": ">= 3 rapid high-velocity gaze shifts (>95 deg/s) within 2.5 s.",
        "min_purpose": "Detect anxious scanning, uncertainty, or reading rapidly across a screen.",
        "standalone": "Scanning an audience or reading notes.",
        "in_cluster": "With fillers, fidgeting, or elevated head jitter -> acute nervousness.",
        "confounders": "Multi-person panel or live chat monitoring.",
        "coaching": "Slow eye transitions down; move gaze deliberately from point to point and hold 2-3 s.",
    },
    "visual_block": {
        "category": "gaze", "tier": "high",
        "what": "Prolonged eyelid closure lasting 380-1500 ms.",
        "min_purpose": "Detect micro visual blocking — fatigue, disbelief, frustration, or shutting out input.",
        "standalone": "Eye fatigue, dry eyes, or savoring/recalling something.",
        "in_cluster": "Right after a remark + head shake or sigh -> strong internal resistance or disbelief.",
        "confounders": "Sleepiness, dry contact lenses.",
        "coaching": "Avoid long slow eye-closes during negotiations; they visibly signal dismissal or exasperation.",
    },
    "blink_suppression": {
        "category": "gaze", "tier": "high",
        "what": "Abnormally long blink-free stretch (>= 2.6x personal median interval, >= 6 s).",
        "min_purpose": "Detect intense focus, high cognitive load, or vigilant monitoring.",
        "standalone": "Concentrating closely on a screen or complex thought.",
        "in_cluster": "Followed by blink_load_release -> strong confirmation of a cognitive-load spike.",
        "confounders": "Staring at bright screens lowers blink rate.",
        "coaching": "Informative diagnostic of mental effort; not negative unless paired with stiff facial tension.",
    },
    "blink_load_release": {
        "category": "gaze", "tier": "high",
        "what": "Blink suppression immediately followed (<= 2.5 s) by a 3+ blink burst.",
        "min_purpose": "Catch the exact moment a heavy cognitive load or high-stakes evaluation releases.",
        "standalone": "One of the most reliable involuntary ocular signatures of effort release.",
        "in_cluster": "Right after finishing an answer or hearing a key number -> marks high mental stakes.",
        "confounders": "Eye irritation after staring.",
        "coaching": "Helps pinpoint which exact question or topic demanded the most mental energy.",
    },

    # --- BODY, POSTURE & HEAD ---
    "ventral_fronting": {
        "category": "body", "tier": "high",
        "what": "Alignment of chest/shoulders and head toward the interlocutor (0..1).",
        "min_purpose": "Measure psychological openness and commitment to staying in the interaction.",
        "standalone": "Chair angle or desk layout can bias static angle.",
        "in_cluster": "Sustained drop (blading / body_turn) after a topic shift -> desire to distance or exit.",
        "confounders": "Side-angled studio seating.",
        "coaching": "Square your shoulders toward the person or camera to project openness and solid presence.",
    },
    "posture_expansion": {
        "category": "body", "tier": "high",
        "what": "Elbow span + relaxed upright shoulder alignment minus arm-crossing contraction.",
        "min_purpose": "Measure calm territorial comfort and executive gravitas vs shrinking/collapsing.",
        "standalone": "Tight chair armrests can constrain elbow width.",
        "in_cluster": "High expansion + low head jitter + downward pitch -> dignified authority.",
        "confounders": "Small seating space, cold room.",
        "coaching": "Drop shoulders down and back, keep elbows slightly off the ribs, and claim calm space.",
    },
    "micro_recoil": {
        "category": "body", "tier": "high",
        "what": "Sharp rapid head/torso pull-back (zoom-proof lean drop within 0.35 s).",
        "min_purpose": "Detect involuntary startle, resistance, or rejection right after a stimulus.",
        "standalone": "Sudden noise or physical repositioning.",
        "in_cluster": "Within 1-2 s of a question/offer + brow furrow -> immediate internal pushback.",
        "confounders": "Sneezing, adjusting chair.",
        "coaching": "Notice reflexive pull-backs on tough questions; stay physically grounded while thinking.",
    },
    "lean_in": {
        "category": "body", "tier": "medium",
        "what": "Sustained zoom-proof forward head/torso lean relative to baseline.",
        "min_purpose": "Detect heightened engagement, curiosity, intimacy, or readiness to speak.",
        "standalone": "Trying to hear better or read something closer.",
        "in_cluster": "With eyebrow flash, head tilt, or eye contact -> strong positive interest.",
        "confounders": "Poor audio or small screen text.",
        "coaching": "A slight deliberate lean-in during an interlocutor's key point builds instant rapport.",
    },
    "head_tilt": {
        "category": "body", "tier": "medium",
        "what": "Sustained lateral head roll (6-25 deg) for >= 1 s.",
        "min_purpose": "Detect empathetic listening, curiosity, and warmth (exposes neck = low-threat cue).",
        "standalone": "Habitual posture or balancing glasses.",
        "in_cluster": "While listening + steady eye contact -> high receptivity and warmth.",
        "confounders": "Camera tilt, neck stiffness.",
        "coaching": "Use subtle head tilt while listening for warmth, then level the head when stating decisions.",
    },
    "chin_tuck": {
        "category": "body", "tier": "medium",
        "what": "Chin lowered (-8..-30 deg) while keeping eyes locked on interlocutor.",
        "min_purpose": "Detect guarded scrutiny, skepticism, or protective posture.",
        "standalone": "Camera mounted high above eye level.",
        "in_cluster": "With brow furrow or lip press -> cautious evaluation or skepticism.",
        "confounders": "High webcam placement.",
        "coaching": "Keep camera at eye level and chin parallel to the floor for neutral dignity.",
    },
    "chin_lift": {
        "category": "body", "tier": "medium",
        "what": "Chin elevated (+8..+28 deg) with steady gaze.",
        "min_purpose": "Detect status display, assertiveness, pride, or defiance.",
        "standalone": "Low camera placement.",
        "in_cluster": "With contempt_asym -> arrogance/dismissal; with warm voice -> confident poise.",
        "confounders": "Laptop webcam positioned below chin.",
        "coaching": "Avoid excessive chin elevation — slight neutrality reads as calm strength rather than arrogance.",
    },
    "postural_freeze": {
        "category": "body", "tier": "medium",
        "what": "Both torso and head velocity drop near zero for >= 3.5 s.",
        "min_purpose": "Detect autonomic rigidity under heavy cognitive load or sudden discomfort.",
        "standalone": "Calm attentive stillness (positive when relaxed!).",
        "in_cluster": "With blink suppression, lip press, or breath hold -> tense freeze/load.",
        "confounders": "Intense reading or listening.",
        "coaching": "Distinguish relaxed stillness (soft shoulders/jaw) from rigid freezing (raised shoulders/clenched jaw).",
    },
    "shoulder_shrug_one": {
        "category": "body", "tier": "medium",
        "what": "Brief (0.15-1.2 s) asymmetric lift of a single shoulder.",
        "min_purpose": "Classic behavioral cue of partial commitment, hesitation, or doubt in one's own words.",
        "standalone": "Adjusting clothing strap or posture.",
        "in_cluster": "During a declarative promise or firm claim -> incongruence / low internal certainty.",
        "confounders": "Habitual tic, backpack/jacket strap.",
        "coaching": "Eliminate one-shoulder shrugs when making commitments; keep both shoulders level.",
    },
    "rapid_nod_appease": {
        "category": "body", "tier": "medium",
        "what": "Fast low-amplitude head bobbing (>= 3 swings inside ~1.2 s).",
        "min_purpose": "Detect anxious over-agreement, rushing the speaker, or deferential appeasement.",
        "standalone": "Enthusiastic fast agreement.",
        "in_cluster": "With appeasement smile or uptalk -> low-status signaling.",
        "confounders": "Nodding along to upbeat rhythm.",
        "coaching": "Replace rapid bobbing with 1-2 slow, deliberate nods to convey thoughtful authority.",
    },
    "verbal_mismatch": {
        "category": "body", "tier": "high",
        "what": "Head shake overlapping explicit affirmation ('yes/да') or nod overlapping negation ('no/нет').",
        "min_purpose": "Flag direct verbal-nonverbal channel contradiction worth closer review.",
        "standalone": "Can occur during emphatic statements ('no, really, yes!') or sarcasm.",
        "in_cluster": "With answer delay, lip press, or unilateral shrug -> internal conflict or hesitation.",
        "confounders": "Rhetorical emphasis, cultural head-movement differences (e.g. Bulgarian/Indian head gestures).",
        "coaching": "Ensure head motion reinforces rather than contradicts your spoken commitment.",
    },

    # --- HANDS & GESTURES ---
    "steepling": {
        "category": "hands", "tier": "medium",
        "what": "Fingertips of both hands touching lightly while palms/wrists remain separated (>= 0.8 s).",
        "min_purpose": "Detect classic calm authority, deliberation, and self-assured composure.",
        "standalone": "Comfortable resting hand position while thinking.",
        "in_cluster": "With steady eye contact and measured pauses -> high executive presence.",
        "confounders": "Overdoing it rigidly can look rehearsed.",
        "coaching": "Light, relaxed steepling at waist/chest level is a reliable poise anchor while listening.",
    },
    "hand_clasp_wring": {
        "category": "hands", "tier": "medium",
        "what": "Hands tightly clasped or fingers rubbing/wringing together (>= 1.0 s).",
        "min_purpose": "Detect self-soothing nervous energy channeled through the hands.",
        "standalone": "Cold hands or resting habit.",
        "in_cluster": "With fillers, gaze darts, or elevated pitch -> visible anxiety.",
        "confounders": "Cold room.",
        "coaching": "Separate clasped hands and open palms occasionally when explaining key points.",
    },
    "pacifying_neck": {
        "category": "hands", "tier": "high",
        "what": "Hand touching neck, throat, collar, or suprasternal notch (>= 0.25 s).",
        "min_purpose": "Detect a primary autonomic self-soothing adaptor (calming vagus/carotid zone).",
        "standalone": "Adjusting a tie, necklace, or itch.",
        "in_cluster": "Right after a challenging question + answer delay -> clear discomfort/stress relief.",
        "confounders": "Collar discomfort, jewelry habit, itch.",
        "coaching": "Keep hands away from neck/collar during tough questions; use a quiet exhale instead.",
    },
    "baton_accent": {
        "category": "hands", "tier": "high",
        "what": "Crisp downward vertical hand beat timed with active speech inside the gesture box.",
        "min_purpose": "Detect structured, authoritative rhetorical emphasis.",
        "standalone": "Marks key structural points in an argument.",
        "in_cluster": "With high gesture-speech synchrony and downward pitch -> strong persuasive clarity.",
        "confounders": "Table tapping.",
        "coaching": "Use bounded downward beats on 1-2 core words per sentence to anchor listener attention.",
    },
    "illustrator_drop": {
        "category": "hands", "tier": "high",
        "what": "Normally active gesturer's hands drop below 22% of talking energy for >= 2 s while speaking.",
        "min_purpose": "Detect heavy cognitive load (motor cortex reallocates bandwidth to verbal formulation).",
        "standalone": "Intentionally pausing gestures for emphasis.",
        "in_cluster": "With speech slowdown, blink suppression, or gaze away -> strong cognitive effort marker.",
        "confounders": "Hands moving briefly off-frame.",
        "coaching": "When thinking through hard questions, take a 1 s silent pause first so speech and gestures stay fluid.",
    },
    "palms_up": {
        "category": "hands", "tier": "medium",
        "what": "One or both palms oriented upward (>= 0.3 s).",
        "min_purpose": "Detect openness, offering, honesty framing, or 'I don't know' vulnerability.",
        "standalone": "Common conversational illustrator.",
        "in_cluster": "With open posture and warm smile -> invites collaboration and lowers defensiveness.",
        "confounders": "Holding an object.",
        "coaching": "Open palms build trust when inviting collaboration; pair with downward beats when deciding.",
    },

    # --- VOICE & SPEECH ---
    "downward_inflection": {
        "category": "voice", "tier": "high",
        "what": "Pitch drops >= 1.2 semitones over the last 0.4 s of a statement.",
        "min_purpose": "Measure declarative finality, certainty, and vocal authority.",
        "standalone": "Standard assertive cadence.",
        "in_cluster": "With gaze hold on endings and clean pauses -> high vocal credibility.",
        "confounders": "Fatigue if paired with heavy vocal fry.",
        "coaching": "Land declarative sentences cleanly on a slightly lower pitch without trailing off in volume.",
    },
    "uptalk": {
        "category": "voice", "tier": "high",
        "what": "Pitch rises >= 1.8 semitones at the end of a non-question statement.",
        "min_purpose": "Detect unconscious validation-seeking, tentativeness, or unfinished phrasing.",
        "standalone": "Regional dialect feature (e.g. Australian/Californian English) or listing items.",
        "in_cluster": "With appeasement smile, fillers, or low VDR -> undermines perceived authority.",
        "confounders": "Mid-sentence continuation rise or dialect baseline.",
        "coaching": "Practice ending factual statements and proposals with a gentle downward pitch.",
    },
    "voice_strain": {
        "category": "voice", "tier": "high",
        "what": "Significant drop in Harmonics-to-Noise Ratio (HNR) vs personal vocal baseline.",
        "min_purpose": "Detect laryngeal tension, breathiness, or vocal stress under pressure.",
        "standalone": "Clearing throat, mild cold, or trailing off softly.",
        "in_cluster": "With pitch_up, higher jitter/shimmer, or neck touch -> acute vocal stress.",
        "confounders": "Room noise, microphone clipping, hoarseness.",
        "coaching": "Support the voice with a full low breath before speaking to keep resonance clear.",
    },
    "vocal_fry": {
        "category": "voice", "tier": "medium",
        "what": "Creaky low-register glottal pulsing (<88 Hz or very low HNR at low pitch).",
        "min_purpose": "Detect running out of breath at phrase ends, fatigue, or casual low-energy register.",
        "standalone": "Common stylistic habit in conversational speech.",
        "in_cluster": "With voice_quieter and slumped posture -> low energy or fading conviction.",
        "confounders": "Naturally deep bass voice.",
        "coaching": "Keep steady airflow through the final two words of each sentence.",
    },
    "power_pause": {
        "category": "speech", "tier": "high",
        "what": "Clean silent pause (0.6-2.2 s) inside speech while holding steady eye contact (>= 0.6).",
        "min_purpose": "Distinguish deliberate, high-status rhetorical pauses from anxious hesitations.",
        "standalone": "Projects comfort with silence and cognitive control.",
        "in_cluster": "With downward inflection and steady head -> signature of charismatic delivery.",
        "confounders": "Waiting for audio latency on video calls.",
        "coaching": "Use 1-second silent pauses before and after key numbers or decisions.",
    },
    "answer_delay": {
        "category": "speech", "tier": "high",
        "what": "Silence >= 1.0 s immediately before the subject begins speaking.",
        "min_purpose": "Measure response latency (deliberation, caution, or cognitive load).",
        "standalone": "Thoughtful reflection before answering a substantive question (often positive!).",
        "in_cluster": "With gaze aversion, lip press, and fillers -> high mental effort or caution.",
        "confounders": "Video-call lag, waiting for interviewer to finish.",
        "coaching": "A calm 0.5-1.0 s pause with steady eye contact reads as poised; avoid filling it with 'um'.",
    },
    "filler_burst": {
        "category": "speech", "tier": "high",
        "what": ">= 2 filled pauses ('um/uh/like/ээ/ну/типа') or word repetitions in one segment.",
        "min_purpose": "Track verbal formulation bottlenecks and conversational nervousness.",
        "standalone": "Searching for exact phrasing on an improvised topic.",
        "in_cluster": "With speech slowdown and gaze darts -> cognitive load or unpreparedness.",
        "confounders": "Casual storytelling style.",
        "coaching": "Replace every filler word with a quiet breath and brief silence.",
    },
    "pre_speech_inhale": {
        "category": "voice", "tier": "high",
        "what": "Unvoiced high-frequency (2-6 kHz) breath intake 0.1-0.9 s before speech starts.",
        "min_purpose": "Detect physical speech preparation (strong short-horizon predictor of speaking/interrupting).",
        "standalone": "Normal physiological prep before a longer utterance.",
        "in_cluster": "With lean-in while someone else talks -> clear intention to take the floor.",
        "confounders": "Close-mic sibilance or background hiss.",
        "coaching": "Silent nasal inhales before speaking sound calmer than sharp audible gasps.",
    },

    # --- PHYSIOLOGY ---
    "deep_breath_sigh": {
        "category": "physiology", "tier": "medium",
        "what": "Thoracic inhalation amplitude > 2.4x personal median breath cycle.",
        "min_purpose": "Detect autonomic reset — relief, resignation, bracing before a hard topic, or stress release.",
        "standalone": "Natural physiological deep breath every few minutes.",
        "in_cluster": "Right before answering a sensitive question -> bracing or emotional load.",
        "confounders": "Stretching or shifting in chair.",
        "coaching": "Take a quiet breath through the nose rather than a visible heavy sigh during tense talks.",
    },
    "breath_hold": {
        "category": "physiology", "tier": "exploratory",
        "what": "Flat thoracic breathing wave for >= 6 s while torso is still.",
        "min_purpose": "Detect momentary bracing or acute concentration freeze.",
        "standalone": "Listening intently or holding posture.",
        "in_cluster": "With postural_freeze and blink_suppression -> heightened vigilance/tension.",
        "confounders": "Thick loose clothing hiding chest movement.",
        "coaching": "Maintain slow, steady diaphragmatic breathing to keep voice and posture grounded.",
    },
    "facial_flush": {
        "category": "physiology", "tier": "exploratory",
        "what": "Sustained rise in CIELAB skin redness (a*) under stable room lighting (>= 3 s).",
        "min_purpose": "Detect autonomic vasodilation (embarrassment, heat, anger, or high arousal).",
        "standalone": "Room temperature change or physical exertion.",
        "in_cluster": "With pitch_up, rising rPPG pulse, or neck touch -> genuine sympathetic arousal.",
        "confounders": "Screen glow changing on face, auto white-balance shift.",
        "coaching": "Purely involuntary; recognizing triggers helps manage arousal through slower breathing.",
    },
    # --- v3 EXTENDED FACS, OCULOMICS, LOWER BODY, SOCIAL, LIWC, CINEMA & SUB-VISUALS ---
    "au21_platysma": {
        "category": "face", "tier": "medium",
        "what": "Vertical neck cord tension (platysma contraction) measured via neck edge gradients.",
        "min_purpose": "Detect acute physical tension, fear, anger, or forceful restraint.",
        "standalone": "Heavy effort, shouting, or tight posture.",
        "in_cluster": "With jaw_clench, brow_furrow, or laryngeal_swallow -> intense suppressed pressure.",
        "confounders": "Neck scarves/collars, extreme side lighting.",
        "coaching": "Drop shoulders and relax the jaw/neck before answering high-stakes questions.",
    },
    "au38_nostril_flare": {
        "category": "face", "tier": "medium",
        "what": "Widening of nostril wings normalized by inter-ocular distance.",
        "min_purpose": "Detect sympathetic adrenaline surge, sharp inhale, anger, or excitement.",
        "standalone": "Deep breath or physical exertion.",
        "in_cluster": "With brow_furrow, vocal_strain, or lean_in -> rising anger or intense mobilization.",
        "confounders": "Sniffing, nasal congestion.",
        "coaching": "Slow nasal breathing keeps facial composure steady under provocation.",
    },
    "au36_tongue_cheek": {
        "category": "face", "tier": "medium",
        "what": "Cheek puff / tongue pressed inside cheek.",
        "min_purpose": "Spot irony, smugness, doubt, or suppressing a remark.",
        "standalone": "Thinking or clearing mouth.",
        "in_cluster": "With contempt_asym or brow_unilateral -> quiet skepticism or amusement.",
        "confounders": "Chewing, drinking.",
        "coaching": "Keep cheeks relaxed during serious discussions.",
    },
    "pupil_dilation": {
        "category": "gaze", "tier": "exploratory",
        "what": "Luminance-corrected pupil diameter expansion on HD close-ups.",
        "min_purpose": "Detect autonomic arousal, cognitive workload, surprise, or strong interest/attraction.",
        "standalone": "Requires constant lighting and close-up resolution (>=140 px face).",
        "in_cluster": "With eyebrow_flash/lean_in -> strong interest; with blink_suppression -> heavy cognitive load.",
        "confounders": "Dark iris contrast, auto-exposure, sudden ambient light drop.",
        "coaching": "Involuntary biometric signal; useful for scene & audience-reaction analysis.",
    },
    "eyelid_flutter": {
        "category": "gaze", "tier": "medium",
        "what": ">= 3 rapid incomplete half-blinks within 2 s.",
        "min_purpose": "Detect acute micro-stress, overwhelm, or processing shock.",
        "standalone": "Dry eyes or bright light.",
        "in_cluster": "Right after an unexpected question -> cognitive/emotional turbulence.",
        "confounders": "Contact lenses, screen glare.",
        "coaching": "Take one full calm blink and steady gaze.",
    },
    "body_torque": {
        "category": "body", "tier": "high",
        "what": "Angular divergence (>28 deg) between head orientation and pelvis/feet orientation.",
        "min_purpose": "Catch 'face says stay, lower body says leave' — split commitment or exit readiness.",
        "standalone": "Chair angled away from camera.",
        "in_cluster": "With foot_bounce, gaze_away, or time_check -> strong desire to wrap up and exit.",
        "confounders": "Fixed studio seating angle.",
        "coaching": "Align hips and feet toward the person you want to honor with full presence.",
    },
    "foot_bounce": {
        "category": "body", "tier": "high",
        "what": "Rhythmic 1.5-5 Hz vertical oscillation of ankle/foot.",
        "min_purpose": "Detect leaked autonomic energy (nervousness, impatience, or hidden excitement) when the upper body stays composed.",
        "standalone": "Habitual restlessness or music rhythm.",
        "in_cluster": "With ankle_lock, fidget, or fillers -> pent-up anxiety or urgency.",
        "confounders": "Sitting on a high stool, listening to music.",
        "coaching": "Plant both feet flat on the floor to instantly ground nervous energy.",
    },
    "ankle_lock": {
        "category": "body", "tier": "medium",
        "what": "Ankles locked tightly together beneath the body (>= 2.5 s).",
        "min_purpose": "Detect physical 'biting back' of tension, apprehension, or guardedness.",
        "standalone": "Habitual seated posture.",
        "in_cluster": "With lip_press, arms_crossed, or answer_delay -> holding back concern.",
        "confounders": "Narrow chair space.",
        "coaching": "Uncross ankles and rest feet shoulder-width apart for grounded composure.",
    },
    "object_barrier": {
        "category": "hands", "tier": "medium",
        "what": "Cup, bag, laptop, book, or phone positioned across the torso centerline.",
        "min_purpose": "Detect physical shield/buffer creation between oneself and the interlocutor.",
        "standalone": "Limited table space or active laptop work.",
        "in_cluster": "Right after disagreement + lean_back -> creating psychological distance.",
        "confounders": "Small cafe table.",
        "coaching": "Keep the central chest line open when building trust.",
    },
    "finger_point": {
        "category": "hands", "tier": "high",
        "what": "Extended index finger with remaining fingers curled.",
        "min_purpose": "Detect directive, accusatory, or aggressive emphasis.",
        "standalone": "Pointing at a slide or object.",
        "in_cluster": "With loud voice or brow_furrow -> confrontational dominance.",
        "confounders": "Pointing at a screen/prop.",
        "coaching": "Replace finger-pointing with an open-palm gesture to stay firm without triggering defensiveness.",
    },
    "hand_tremor": {
        "category": "hands", "tier": "medium",
        "what": "4-11 Hz micro-oscillation of visible fingertips.",
        "min_purpose": "Detect acute adrenaline surge, nervousness, or physiological strain.",
        "standalone": "Caffeine, cold, or essential tremor.",
        "in_cluster": "With vocal_tremor or pitch_up -> high sympathetic arousal.",
        "confounders": "Low fps tracking jitter (gated to >=24 fps).",
        "coaching": "Anchor hands lightly on table/steepling and exhale slowly.",
    },
    "alliance_check": {
        "category": "social", "tier": "high",
        "what": "In a 3+ person scene, person A glances at person C while person B is speaking.",
        "min_purpose": "Reveal hidden social hierarchy, alignment, or seeking validation/backup from a third party.",
        "standalone": "Checking everyone's reaction in a group.",
        "in_cluster": "Repeated checks toward the same person -> identifies the true decision-maker or ally in the room.",
        "confounders": "Noise coming from person C.",
        "coaching": "In group talks, notice who people glance at right after a bold claim — that reveals real authority.",
    },
    "laugh_gaze_target": {
        "category": "social", "tier": "high",
        "what": "Direction a person turns to look during shared group laughter.",
        "min_purpose": "Identify interpersonal affinity, closeness, or approval-seeking inside a group.",
        "standalone": "Looking at the person who told the joke.",
        "in_cluster": "Repeated glances toward one partner across laughs -> strong social bond.",
        "confounders": "Seating layout.",
        "coaching": "Useful diagnostic of natural alliances in podcasts, panels, and movie scenes.",
    },
    "linguistic_distancing": {
        "category": "speech", "tier": "high",
        "what": "Drop in personal pronouns ('I/we') paired with passive voice or distal phrasing ('that person', 'mistakes were made').",
        "min_purpose": "Detect psychological distancing or agency avoidance in spoken words (Pennebaker LIWC).",
        "standalone": "Formal academic or corporate tone.",
        "in_cluster": "With lean_back, answer_delay, or shoulder_shrug_one -> emotional or responsibility distancing.",
        "confounders": "Legal/bureaucratic speech habits.",
        "coaching": "Use direct active voice ('I decided', 'We will fix') to project ownership and leadership.",
    },
    "convincing_marker": {
        "category": "speech", "tier": "medium",
        "what": "Meta-persuasion phrases ('honestly', 'to be honest', 'believe me', 'честно говоря', 'клянусь').",
        "min_purpose": "Flag rhetorical over-padding where the speaker feels their claim needs extra verbal reinforcement.",
        "standalone": "Common conversational filler habit.",
        "in_cluster": "With uptalk, shoulder_shrug_one, or gaze aversion -> low perceived certainty.",
        "confounders": "Personal catchphrase.",
        "coaching": "State facts cleanly without 'honestly/believe me' — plain statements sound far more credible.",
    },
    "sentiment_modality_clash": {
        "category": "speech", "tier": "high",
        "what": "Positive spoken words overlapping brow furrow, lip press, or vocal strain.",
        "min_purpose": "Catch sarcasm, passive aggression, or polite verbal masking over negative affect.",
        "standalone": "Dry humor or tough optimism.",
        "in_cluster": "With abrupt_smile_drop or verbal_mismatch -> clear hidden friction.",
        "confounders": "Playful irony.",
        "coaching": "Align facial tone with verbal message so listeners don't sense mixed signals.",
    },
    "vocal_tremor": {
        "category": "voice", "tier": "high",
        "what": "4-11 Hz pitch tremor during sustained voiced speech.",
        "min_purpose": "Detect high emotional overwhelm (fear, grief, anger, or stage fright).",
        "standalone": "Vocal vibrato or elderly voice baseline.",
        "in_cluster": "With ocular_wetness_rise, swallow, or hand_tremor -> intense emotional vulnerability.",
        "confounders": "Singing vibrato.",
        "coaching": "Pause, take a low breath, and lower pitch slightly to stabilize vocal folds.",
    },
    "trailing_off": {
        "category": "voice", "tier": "high",
        "what": "Loudness drops >= 8 dB over the final 0.4 s of a statement.",
        "min_purpose": "Detect fading conviction or breath exhaustion at sentence endings.",
        "standalone": "Soft conversational style.",
        "in_cluster": "With uptalk or gaze drop on endings -> weak rhetorical landing.",
        "confounders": "Turning head away from microphone.",
        "coaching": "Sustain vocal projection all the way through the last word of every sentence.",
    },
    "laryngeal_swallow": {
        "category": "physiology", "tier": "medium",
        "what": "Vertical optical-flow pulse over throat/larynx while head is steady and silent.",
        "min_purpose": "Detect 'swallowing hard' — autonomic dry throat or emotional gulp under pressure.",
        "standalone": "Normal periodic swallowing (~1/min).",
        "in_cluster": "Right after a tough question + answer_delay -> bracing or acute stress.",
        "confounders": "Drinking water, head pitch motion.",
        "coaching": "Stay hydrated before high-stakes interviews; a subtle gulp on camera amplifies perceived nerves.",
    },
    "short_siding_framing": {
        "category": "cinema", "tier": "high",
        "what": "Subject looks toward the nearer vertical frame edge (no 'lead room').",
        "min_purpose": "Identify directorial framing that visually traps, isolates, or pressures a character.",
        "standalone": "Deliberate cinematic composition choice.",
        "in_cluster": "With split chiaroscuro lighting, Dutch tilt, or dolly push-in -> peak narrative pressure.",
        "confounders": "Casual off-center webcam framing.",
        "coaching": "For confident self-framing, leave open space in the direction you are looking.",
    },
    "dutch_tilt": {
        "category": "cinema", "tier": "high",
        "what": "Camera horizon tilted >= 5 deg off horizontal.",
        "min_purpose": "Detect visual cinematography signaling psychological unease, danger, or moral imbalance.",
        "standalone": "Crooked handheld phone recording.",
        "in_cluster": "With fast cut acceleration and high-contrast lighting -> intentional directorial tension.",
        "confounders": "Slanted architecture in background.",
        "coaching": "Keep camera horizon level for trustworthy, authoritative video presentation.",
    },
}


# ---------------------------------------------------------------------------------------------
# 2. Psychological Constructs synthesized from multi-cue clusters
CONSTRUCT_SPECS: list[dict[str, Any]] = [
    {
        "id": "cognitive_effort",
        "title": "Cognitive Load & Mental Effort",
        "title_ru": "Когнитивная нагрузка и поиск ответа",
        "cues": {"blink_suppression", "blink_load_release", "answer_delay", "speech_pause",
                 "illustrator_drop", "filler_burst", "speech_slower", "gaze_away", "brow_furrow"},
        "min_purpose": "Identify moments where the speaker is working hard mentally to recall, calculate, or phrase carefully.",
        "conclusions": [
            "Mental bandwidth is heavily engaged in memory retrieval or careful verbal formulation.",
            "This reflects task difficulty or high perceived stakes — NOT dishonesty on its own.",
        ],
        "alternatives": ["Complex or unexpected question", "Speaking in a non-native language", "Fatigue or reading dense notes"],
        "practical_action": "Allow 1-2 s of calm silence rather than rushing; for self-coaching, slow down and structure answers in 2-3 clear points.",
    },
    {
        "id": "self_soothing_stress",
        "title": "Self-Soothing & Internal Tension Relief",
        "title_ru": "Снятие внутреннего напряжения (адапторы)",
        "cues": {"pacifying_neck", "face_touch", "hand_clasp_wring", "lip_press", "lip_suck",
                 "jaw_clench", "fidget", "deep_breath_sigh", "voice_strain", "blink_burst"},
        "min_purpose": "Spot involuntary calming behaviors that signal discomfort, pressure, or emotional friction.",
        "conclusions": [
            "The person is deploying physical adaptors to down-regulate internal tension or discomfort.",
            "Check which exact topic or question immediately preceded the cluster to locate the friction point.",
        ],
        "alternatives": ["Physical discomfort (cold room, tight collar, dry lips)", "Habitual self-touching baseline"],
        "practical_action": "In dialogue: lower pressure and ask an open clarifying question. For self-coaching: rest hands visibly/openly and replace touches with a quiet exhale.",
    },
    {
        "id": "guardedness_resistance",
        "title": "Guardedness, Distancing & Resistance",
        "title_ru": "Осторожность, дистанцирование и сопротивление",
        "cues": {"micro_recoil", "lean_back", "body_turn", "arms_crossed", "visual_block",
                 "chin_tuck", "posture_collapse", "postural_freeze"},
        "min_purpose": "Detect physical withdrawal, skepticism, or protective closure toward a topic or proposal.",
        "conclusions": [
            "Multiple distancing/blocking cues suggest cautious evaluation, low comfort, or quiet pushback.",
            "The person may not yet feel persuaded or psychologically safe to agree openly.",
        ],
        "alternatives": ["Cold temperature or chair ergonomics", "Eye fatigue", "Natural analytical listening posture"],
        "practical_action": "Avoid pushing harder; acknowledge potential concerns openly ('What part of this feels risky?') to invite honest objections.",
    },
    {
        "id": "channel_incongruence",
        "title": "Cross-Channel Incongruence (Mixed Signals)",
        "title_ru": "Расхождение каналов (смешанные сигналы)",
        "cues": {"verbal_mismatch", "upper_lower_mismatch", "abrupt_smile_drop",
                 "shoulder_shrug_one", "contempt_asym"},
        "min_purpose": "Highlight moments where words, facial muscles, and body posture point in opposite directions.",
        "conclusions": [
            "Observable misalignment between verbal/polite display and underlying tension or reservation.",
            "Often indicates partial commitment, polite masking, irony, or unvoiced caveats — never proof of lying.",
        ],
        "alternatives": ["Polite social buffering", "Dry humor or sarcasm", "Cultural gesture norms"],
        "practical_action": "Probe gently with a neutral follow-up ('How confident are you in that timeline?') rather than taking a quick 'yes' at face value.",
    },
    {
        "id": "receptivity_interest",
        "title": "Receptivity, Warmth & Positive Predisposition",
        "title_ru": "Открытость, интерес и предрасположенность",
        "cues": {"eyebrow_flash", "lean_in", "head_tilt", "palms_up", "duchenne", "posture_expand", "nod"},
        "min_purpose": "Measure observable social warmth, curiosity, and openness toward the interlocutor or idea.",
        "conclusions": [
            "Open posture, facial responsiveness, and immediacy cues point toward active interest and receptivity.",
            "Combined with dyadic mirroring (when 2+ people appear), this is the strongest visual correlate of rapport.",
        ],
        "alternatives": ["High natural expressiveness", "Polite professional engagement"],
        "practical_action": "Good moment to deepen the topic, co-create next steps, or ask for commitment.",
    },
    {
        "id": "dignified_authority",
        "title": "Dignified Composure & Executive Authority",
        "title_ru": "Спокойное достоинство и авторитетная подача",
        "cues": {"downward_inflection", "steepling", "baton_accent", "power_pause", "chin_lift", "posture_expand"},
        "min_purpose": "Quantify concrete behavioral habits that project calm strength, credibility, and poise.",
        "conclusions": [
            "Grounded posture, controlled pacing/pauses, and decisive vocal endings convey calm authority without aggression.",
            "Steady eye contact and synchronized gestures reinforce clarity and leadership presence.",
        ],
        "alternatives": ["Rehearsed delivery / media training"],
        "practical_action": "Keep these exact anchors (gaze hold on endings, downward cadence, bounded gestures) during high-pressure moments.",
    },
    {
        "id": "deferential_pattern",
        "title": "Deferential / Status-Lowering Delivery",
        "title_ru": "Неуверенная / просительная подача",
        "cues": {"uptalk", "appeasement_smile", "rapid_nod_appease", "gaze_dart_burst",
                 "posture_collapse", "voice_quieter", "vocal_fry"},
        "min_purpose": "Surface subtle self-undermining habits so a speaker can deliberately replace them with dignified poise.",
        "conclusions": [
            "Upward pitch endings, tension-diffusing smiles, or rapid nodding can make strong ideas sound tentative.",
            "These are trainable motor/vocal habits, not fixed personality traits.",
        ],
        "alternatives": ["Regional uptalk accent", "Deliberate polite deference in a hierarchical setting"],
        "practical_action": "Practice 3 levers: (1) drop pitch at sentence ends, (2) hold eye contact through the final word, (3) swap rapid nods/fillers for 1 calm nod and silence.",
    },
    {
        "id": "imminent_turn_intent",
        "title": "Turn-Taking Readiness (Intent to Speak / Interject)",
        "title_ru": "Намерение взять слово / возразить",
        "cues": {"predict_speak", "predict_turn_take", "pre_speech_inhale"},
        "min_purpose": "Spot physical preparation 0.3-2.5 s before someone starts talking or wants to jump in.",
        "conclusions": [
            "Preparatory lip parting, breath intake, or forward lean shows the listener has a formulated thought ready.",
            "Noticing this lets a skilled communicator yield gracefully or finish cleanly before being interrupted.",
        ],
        "alternatives": ["Deep breath or posture adjustment without intending to speak"],
        "practical_action": "If you see these cues while speaking, pause at the end of your sentence and invite their reaction ('You look like you want to add something?').",
    },
    {
        "id": "imminent_withdrawal",
        "title": "Disengagement / Exit Tendency",
        "title_ru": "Тенденция к выходу из контакта",
        "cues": {"predict_disengage", "body_turn", "gaze_away", "visual_block"},
        "min_purpose": "Detect early loss of attention or desire to wrap up the conversation.",
        "conclusions": [
            "Repeated gaze breaks paired with torso angling away often precede mental checkout or desire to end the exchange.",
        ],
        "alternatives": ["Time pressure / checking clock", "External distraction off-camera"],
        "practical_action": "Tighten your point, shift to an interactive question, or check timing ('Want me to jump straight to the bottom line?').",
    },
    {
        "id": "autonomic_arousal",
        "title": "Autonomic Arousal (Physiological Activation)",
        "title_ru": "Вегетативная активация (дыхание / пульс / румянец)",
        "cues": {"facial_flush", "facial_pallor", "deep_breath_sigh", "breath_hold", "pitch_up",
                 "blink_burst", "laryngeal_swallow", "perspiration_sheen", "pupil_dilation",
                 "au38_nostril_flare", "vocal_tremor", "hand_tremor", "au21_platysma"},
        "min_purpose": "Track involuntary nervous-system activation (excitement, pressure, urgency, or stress).",
        "conclusions": [
            "Physiological arousal rises in both positive excitement and stressful pressure — context decides valence.",
            "Only interpret rPPG/pupillometry/flushing when quality gates pass.",
        ],
        "alternatives": ["Warm room", "Physical movement", "Enthusiasm/passion for the topic"],
        "practical_action": "Cross-check valence with facial/verbal cues (warm smile = excitement; tension/recoil = stress).",
    },
    {
        "id": "lower_body_exit_intent",
        "title": "Lower-Body Exit Readiness & Restlessness",
        "title_ru": "Сигналы ног и таза: готовность уйти / скрытое нетерпение",
        "cues": {"body_torque", "foot_bounce", "ankle_lock", "leg_crossed", "hesitation_step", "weight_shift", "proxemic_retreat"},
        "min_purpose": "Catch lower-body tension and exit orientation that people rarely self-censor compared to their face.",
        "conclusions": [
            "Hips, legs, or feet diverging from upper-body politeness point toward restlessness or desire to conclude the exchange.",
        ],
        "alternatives": ["Fixed chair orientation", "Habitual foot tapping", "Physical discomfort"],
        "practical_action": "In dialogue: check if the other person is short on time. For self-coaching: plant feet flat and align hips forward.",
    },
    {
        "id": "linguistic_distancing_pattern",
        "title": "Verbal Distancing & Agency Avoidance (LIWC)",
        "title_ru": "Речевое дистанцирование и уход от субъектности (LIWC)",
        "cues": {"linguistic_distancing", "convincing_marker", "non_contracted_denial", "question_echoing", "sentiment_modality_clash"},
        "min_purpose": "Spot subtle word-choice shifts (impersonal pronouns, passive voice, meta-persuaders) that create psychological buffer zones.",
        "conclusions": [
            "Language structure suggests cautious framing, emotional distancing, or avoiding direct personal agency.",
        ],
        "alternatives": ["Formal corporate/legal register", "Habitual verbal tics", "Careful diplomatic phrasing"],
        "practical_action": "Ask concrete, direct active-voice follow-ups; for leadership speaking, switch from passive to 'I/We' ownership.",
    },
    {
        "id": "social_hierarchy_alliance",
        "title": "Group Power, Alliances & Attention Hierarchy",
        "title_ru": "Групповая иерархия, альянсы и центр внимания",
        "cues": {"alliance_check", "laugh_gaze_target", "competitive_interruption", "interpersonal_touch", "proxemic_approach"},
        "min_purpose": "Map who holds real informal authority, who checks whom for validation, and how alliances operate in multi-person scenes.",
        "conclusions": [
            "Gaze networks, interruption outcomes, and social referencing reveal unspoken status hierarchies beyond who talks most.",
        ],
        "alternatives": ["Seating arrangement forcing specific gaze angles", "Informal friendly banter"],
        "practical_action": "Watch who receives glances immediately after controversial statements — that person is the scene's social anchor.",
    },
    {
        "id": "performed_vs_spontaneous",
        "title": "Performed / Masked Expression Dynamics",
        "title_ru": "Признаки контролируемой / «надетой» реакции",
        "cues": {"prolonged_apex_smile", "abrupt_smile_drop", "upper_lower_mismatch", "appeasement_smile", "sentiment_modality_clash"},
        "min_purpose": "Distinguish naturally unfolding spontaneous reactions from socially managed, delayed, or held expressions.",
        "conclusions": [
            "Timing asymmetries (long held peaks, abrupt off-switch drops, or face-vs-word lags) point to active self-presentation.",
        ],
        "alternatives": ["Polite professional composure", "Camera self-consciousness", "Acting performance"],
        "practical_action": "Normal in interviews and cinema; note which topics trigger the strongest shift from spontaneous to managed.",
    },
    {
        "id": "cinematic_pressure",
        "title": "Cinematographic Pressure & Directorial Framing",
        "title_ru": "Режиссёрское давление кадра (свет, ракурс, монтаж)",
        "cues": {"short_siding_framing", "dutch_tilt", "dolly_push_in", "soundscape_drop", "object_barrier"},
        "min_purpose": "Separate what the actor/person is doing from how the camera, lighting, and editing amplify tension for viewers.",
        "conclusions": [
            "Visual framing (short-siding, tilted horizon, push-in, silence drop) actively heightens perceived tension and isolation.",
        ],
        "alternatives": ["Accidental amateur camera framing or room lighting"],
        "practical_action": "When analyzing film or media clips, always credit BOTH human kinetics and camera/editing craft.",
    },
]


def synthesise_psychology(R: dict) -> dict:
    """Synthesize reliability-gated psychological observations & conclusions from an analysed report `R`."""
    events = R.get("events") or []
    preds = (R.get("predictions") or {}).get("events") or []
    all_ev = list(events) + list(preds)
    q = R.get("quality") or {}
    pres = R.get("presence") or {}
    ep = pres.get("executive_presence") or {}
    pp = pres.get("predisposition") or {}
    phys = R.get("physiology") or {}
    t = R["S"]["t"]
    dur_min = max(0.25, float(t[-1] - t[0]) / 60.0)
    face_rel = float(q.get("face_reliability", 0.5))
    has_audio = bool(R["S"].get("_has_audio", False))
    base = R.get("base")
    b_t0 = float(getattr(base, "t0", 0.0) or 0.0)
    b_t1 = float(getattr(base, "t1", 0.0) or 0.0)
    b_len_min = max(0.0, b_t1 - b_t0) / 60.0

    constructs_out = []
    for spec in CONSTRUCT_SPECS:
        matched = [e for e in all_ev if e.kind.replace("micro_", "") in spec["cues"] or e.kind in spec["cues"]]
        distinct_kinds = sorted({e.kind for e in matched})
        n_distinct = len(distinct_kinds)
        rate = len(matched) / dur_min
        # Baseline-relative: a cue that is just as frequent in the person's own baseline window
        # is their habit, not a change. Score the excess rate outside the baseline.
        if b_len_min > 0.1 and dur_min - b_len_min > 0.1:
            in_b = sum(1 for e in matched if b_t0 <= e.t0 < b_t1)
            rate_b = in_b / b_len_min
            rate_out = (len(matched) - in_b) / (dur_min - b_len_min)
            rate = max(0.0, rate_out - rate_b)

        # Augment score with continuous domain indices where directly relevant
        bonus = 0.0
        extra_evidence: list[str] = []
        cid = spec["id"]
        if cid == "dignified_authority":
            if ep.get("overall", 0) >= 72:
                bonus += 25.0
                extra_evidence.append(f"presence overall {ep['overall']}/100")
            vdr = ep.get("visual_dominance_ratio")
            if vdr is not None and 0.80 <= vdr <= 1.35:
                bonus += 15.0
                extra_evidence.append(f"VDR {vdr}")
            gs = (ep.get("gesture_speech_sync") or {}).get("corr")
            if gs is not None and gs >= 0.25:
                bonus += 12.0
                extra_evidence.append(f"gesture-speech sync r={gs}")
        elif cid == "deferential_pattern":
            vdr = ep.get("visual_dominance_ratio")
            if vdr is not None and vdr < 0.55:
                bonus += 22.0
                extra_evidence.append(f"low VDR {vdr}")
            if ep.get("eye_contact_share") is not None and ep["eye_contact_share"] < 0.45:
                bonus += 12.0
                extra_evidence.append(f"eye contact {ep['eye_contact_share']*100:.0f}%")
        elif cid == "receptivity_interest":
            dy = (pp.get("dyadic_rapport") or {})
            if dy.get("available") and (dy.get("mirroring_index") or 0) >= 0.35:
                bonus += 22.0
                extra_evidence.append(f"dyadic mirroring {dy['mirroring_index']} ({dy['rhythm_leader']})")
            if ep.get("ventral_fronting_mean") is not None and ep["ventral_fronting_mean"] >= 0.85:
                bonus += 12.0
                extra_evidence.append(f"ventral fronting {ep['ventral_fronting_mean']}")
        elif cid == "autonomic_arousal":
            rp = (phys.get("rppg") or {})
            if rp.get("rppg_available") and rp.get("hr_trend") == "rising":
                bonus += 25.0
                extra_evidence.append(f"rPPG pulse rising ({rp.get('hr_delta_bpm', 0):+.1f} BPM)")

        evidence = n_distinct * 18.0 + min(30.0, rate * 3.5) + bonus
        if evidence < 22.0 and n_distinct < 2 and not extra_evidence:
            continue
        mod_rel = max(face_rel, 0.65 if has_audio else 0.0)
        # Saturating curve (never a flat 100) scaled by how much the perception can be trusted:
        # 36 -> ~40, 70 -> ~63, 140 -> ~86 before the reliability factor.
        raw_score = 100.0 * (1.0 - math.exp(-evidence / 70.0)) * (0.55 + 0.45 * mod_rel)

        level = "elevated" if raw_score >= 60.0 else ("moderate" if raw_score >= 35.0 else "low")
        # Confidence scales with multi-cue diversity and underlying perception reliability
        conf = round(float(min(0.92, (0.28 + 0.14 * n_distinct + (0.12 if extra_evidence else 0.0)) * (0.35 + 0.65 * mod_rel))), 2)

        sample_ev = [f"{e.kind}@{_fmt_t(e.t0)}" for e in matched[:6]] + extra_evidence
        constructs_out.append({
            "id": cid,
            "title": spec["title"],
            "title_ru": spec["title_ru"],
            "level": level,
            "score": int(round(raw_score)),
            "confidence": conf,
            "distinct_cues": distinct_kinds,
            "evidence": sample_ev,
            "min_purpose": spec["min_purpose"],
            "conclusions": spec["conclusions"],
            "alternative_explanations": spec["alternatives"],
            "practical_action": spec["practical_action"],
        })

    constructs_out.sort(key=lambda c: (-c["score"], -c["confidence"]))

    # Build concise summary bullets for LLM & human readers
    summary_bullets = []
    for c in constructs_out[:4]:
        ev_txt = ", ".join(c["evidence"][:4])
        summary_bullets.append(
            f"{c['title']} [{c['level']}, score {c['score']}/100, conf {c['confidence']}]: "
            f"{c['conclusions'][0]} (evidence: {ev_txt}). Action: {c['practical_action']}"
        )
    if not summary_bullets:
        summary_bullets.append("No strong multi-cue psychological clusters crossed threshold; behavior stayed close to personal baseline.")

    return {
        "constructs": constructs_out,
        "summary_bullets": summary_bullets,
        "guardrail": (
            "Psychological layer maps observable baseline-relative clusters to probabilistic working hypotheses "
            "(effort, comfort, congruence, presence, readiness). Always verify with context and verbal content; "
            "never treat any construct as proof of deception or clinical diagnosis."
        ),
    }


def export_knowledge_schema(section: str | None = None) -> dict:
    """Export complete machine-readable catalog of face-engine metrics, events, constructs, and rules."""
    from . import profiles as PF
    from . import signals as SG

    full = {
        "engine": "face-engine",
        "version": "2.1.0",
        "scientific_rules": [
            "Always compare a person strictly against their own dual-state baseline (talking vs listening).",
            "Single isolated cues are weak; base conclusions on 3+ cue clusters (hotspots) or cross-channel patterns.",
            "Context (especially the question or topic shift immediately preceding a cluster) outweighs raw signal amplitude.",
            "Respect reliability & quality gates (face_reliability, lip_reliability, rppg_quality, breathing still_share).",
            "Never output deception verdicts ('lying/guilty') or medical/clinical diagnoses (Bond & DePaulo 2006).",
        ],
        "profiles": {
            k: {
                "description": v.description,
                "enable_phone": v.enable_phone,
                "enable_body": v.enable_body,
                "enable_hands": v.enable_hands,
                "enable_voice": v.enable_voice,
                "enable_physiology": v.enable_physiology,
                "enable_presence": v.enable_presence,
                "enable_asr": v.enable_asr,
                "max_faces": v.max_faces,
            }
            for k, v in PF.PROFILES.items()
        },
        "continuous_signals": {
            k: {"label": v[0], "measures": v[1], "unit": v[2]}
            for k, v in SG.SIGNAL_INFO.items()
        },
        "indicators": INDICATOR_CATALOG,
        "psychological_constructs": [
            {
                "id": c["id"],
                "title": c["title"],
                "title_ru": c["title_ru"],
                "cues": sorted(c["cues"]),
                "min_purpose": c["min_purpose"],
                "conclusions": c["conclusions"],
                "alternative_explanations": c["alternatives"],
                "practical_action": c["practical_action"],
            }
            for c in CONSTRUCT_SPECS
        ],
    }
    if section and section in full:
        return {section: full[section]}
    return full
