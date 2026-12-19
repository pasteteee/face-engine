"""face-engine v2 CLI.

  python -m fengine analyze VIDEO --out DIR [--profile interview|coaching|ux-phone|full] [--auto-asr]
  python -m fengine report TRACKS.npz --out DIR [--profile ...] [--baseline 0 15] [--transcript words.json]
  python -m fengine lips TRACKS.npz --t0 A --t1 B --cand "phrase one" --cand "phrase two" [--lang auto|en|ru]
  python -m fengine live --out DIR [--duration 30] [--camera 0] [--profile coaching]
  python -m fengine render TRACKS.npz --out OUT.mp4 [--layout 16:9|9:16] [--style hud|coaching|short]
  python -m fengine interpret RUN_DIR [--model gpt-4o-mini] [--base-url ...] [--dry-run]
  python -m fengine schema [--section indicators|psychological_constructs|continuous_signals|profiles]
  python -m fengine benchmark
"""
from __future__ import annotations

import argparse
import json
import os
import sys

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")


def main(argv=None):
    from . import benchmark as BM
    from . import cinema as CN
    from . import extract as X
    from . import interpret as IT
    from . import lips as L
    from . import profiles as PF
    from . import psychology as PSY
    from . import render as RN
    from . import report as RP
    from . import signals as SG

    ap = argparse.ArgumentParser(prog="fengine")
    sub = ap.add_subparsers(dest="cmd", required=True)

    # analyze
    a = sub.add_parser("analyze", help="Extract tracks + run full behavioral analysis")
    a.add_argument("video")
    a.add_argument("--out", required=True)
    a.add_argument("--profile", default="interview", choices=sorted(PF.PROFILES))
    a.add_argument("--baseline", nargs=2, type=float)
    a.add_argument("--transcript", help="words json: [{t0,t1,text,words:[{w,t0,t1}]}]")
    a.add_argument("--auto-asr", action="store_true", help="Run built-in faster-whisper transcription")
    a.add_argument("--lang", default=None, help="ASR language hint (e.g. en, ru)")
    a.add_argument("--person", type=int, default=None, help="Target person ID (default: auto)")
    a.add_argument("--au-backend", default="mediapipe", choices=["mediapipe", "pyfeat", "libreface"])
    a.add_argument("--delegate", default="cpu", choices=["cpu", "gpu"])
    a.add_argument("--start", type=float, default=0)
    a.add_argument("--end", type=float)
    a.add_argument("--max-fps", type=float, default=30)
    a.add_argument("--models", default=X.MODEL_DIR)
    a.add_argument("--title", default="")
    a.add_argument("--no-html", action="store_true")

    # report
    r = sub.add_parser("report", help="Re-run analysis & reporting from saved tracks.npz")
    r.add_argument("tracks")
    r.add_argument("--out", required=True)
    r.add_argument("--profile", default="interview", choices=sorted(PF.PROFILES))
    r.add_argument("--baseline", nargs=2, type=float)
    r.add_argument("--transcript")
    r.add_argument("--auto-asr", action="store_true")
    r.add_argument("--lang", default=None)
    r.add_argument("--title", default="")
    r.add_argument("--no-html", action="store_true")

    # lips
    lp = sub.add_parser("lips", help="Rank candidate spoken phrases (EN/RU) against mouth articulation")
    lp.add_argument("tracks")
    lp.add_argument("--t0", type=float, required=True)
    lp.add_argument("--t1", type=float, required=True)
    lp.add_argument("--cand", action="append", required=True)
    lp.add_argument("--lang", default="auto", choices=["auto", "en", "ru"])

    # live webcam coaching
    lv = sub.add_parser("live", help="Record webcam clip and run instant coaching analysis")
    lv.add_argument("--out", required=True)
    lv.add_argument("--duration", type=float, default=30.0)
    lv.add_argument("--camera", type=int, default=0)
    lv.add_argument("--profile", default="coaching", choices=sorted(PF.PROFILES))
    lv.add_argument("--models", default=X.MODEL_DIR)
    lv.add_argument("--title", default="Live coaching session")

    # render HUD video
    rn = sub.add_parser("render", help="Render parameterized HUD/coaching/Shorts overlay video")
    rn.add_argument("tracks")
    rn.add_argument("--out", required=True)
    rn.add_argument("--video", default=None)
    rn.add_argument("--layout", default="16:9", choices=["16:9", "9:16"])
    rn.add_argument("--style", default="hud", choices=["hud", "coaching", "short"])
    rn.add_argument("--profile", default="coaching", choices=sorted(PF.PROFILES))
    rn.add_argument("--start", type=float, default=None)
    rn.add_argument("--end", type=float, default=None)

    # interpret via LLM
    it = sub.add_parser("interpret", help="Run LLM analyst on a completed run directory (with check_lips tool)")
    it.add_argument("run_dir")
    it.add_argument("--model", default=None)
    it.add_argument("--base-url", default=None)
    it.add_argument("--question", default=None)
    it.add_argument("--frames", type=int, default=4)
    it.add_argument("--dry-run", action="store_true")

    # schema (machine-readable ontology for LLMs & agents)
    sc = sub.add_parser("schema", help="Print complete JSON catalog of signals, events, psychological constructs & rules")
    sc.add_argument("--section", default=None,
                    choices=["scientific_rules", "profiles", "continuous_signals", "indicators", "psychological_constructs"])

    # evm (Eulerian Video Magnification clip)
    evp = sub.add_parser("evm", help="Render Eulerian Video Magnified clip (pulse / micro-motion)")
    evp.add_argument("video")
    evp.add_argument("--out", required=True)
    evp.add_argument("--t0", type=float, default=0.0)
    evp.add_argument("--duration", type=float, default=6.0)
    evp.add_argument("--alpha", type=float, default=18.0)

    # benchmark
    sub.add_parser("benchmark", help="Run repeatable accuracy & regression benchmarks")

    args = ap.parse_args(argv)

    if args.cmd == "analyze":
        prof = PF.get_profile(args.profile)
        os.makedirs(args.out, exist_ok=True)
        tracks = os.path.join(args.out, "tracks.npz")
        cfg = X.ExtractConfig(
            max_fps=args.max_fps, start=args.start, end=args.end,
            max_faces=prof.max_faces, max_poses=prof.max_poses,
            target_person=args.person,
            enable_phone=prof.enable_phone, enable_objects=prof.enable_objects,
            enable_hands=prof.enable_hands,
            enable_pose=prof.enable_body, enable_rppg_roi=prof.enable_physiology,
            enable_cinema_roi=True,
            delegate=args.delegate, au_backend=args.au_backend,
        )
        X.extract(args.video, tracks, cfg, model_dir=args.models)
        args.tracks = tracks

    if args.cmd == "live":
        prof = PF.get_profile(args.profile)
        os.makedirs(args.out, exist_ok=True)
        tracks = os.path.join(args.out, "tracks.npz")
        cfg = X.ExtractConfig(
            max_faces=prof.max_faces, max_poses=prof.max_poses,
            enable_phone=prof.enable_phone, enable_hands=prof.enable_hands,
            enable_pose=prof.enable_body, enable_rppg_roi=prof.enable_physiology,
        )
        X.extract_live(tracks, duration=args.duration, camera=args.camera, cfg=cfg, model_dir=args.models)
        d = X.load(tracks)
        R = RP.analyse(d, profile=prof, asr_cache=os.path.join(args.out, "transcript.json"))
        md = RP.write(R, args.out, d["video"] if os.path.exists(d["video"]) else None, args.title)
        print(md)
        return 0

    if args.cmd in ("analyze", "report"):
        d = X.load(args.tracks)
        tr = json.load(open(args.transcript, encoding="utf-8")) if args.transcript else None
        R = RP.analyse(
            d, tuple(args.baseline) if args.baseline else None, tr,
            profile=args.profile, auto_asr=args.auto_asr, asr_lang=args.lang,
            asr_cache=os.path.join(args.out, "transcript.json"),
        )
        md = RP.write(R, args.out, d["video"] if os.path.exists(d["video"]) else None,
                      args.title, write_html=not args.no_html)
        print(md)
        return 0

    if args.cmd == "lips":
        d = X.load(args.tracks)
        S = SG.compute(d)
        res = L.score_phrases(d, S, args.t0, args.t1, args.cand, lang=args.lang)
        print(json.dumps(res, indent=1, ensure_ascii=False))
        return 0

    if args.cmd == "render":
        RN.render_video(
            args.tracks, args.out, video_path=args.video, layout=args.layout,
            style=args.style, start=args.start, end=args.end, profile=args.profile,
        )
        return 0

    if args.cmd == "interpret":
        txt = IT.interpret_run(
            args.run_dir, model=args.model, base_url=args.base_url,
            question=args.question, attach_frames=args.frames, dry_run=args.dry_run,
        )
        print(txt)
        return 0

    if args.cmd == "schema":
        print(json.dumps(PSY.export_knowledge_schema(args.section), indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "evm":
        out = CN.eulerian_magnify_clip(args.video, args.out, t0=args.t0, duration=args.duration, alpha=args.alpha)
        print(f"EVM clip -> {out}")
        return 0

    if args.cmd == "benchmark":
        res = BM.run_benchmarks()
        print(BM.format_summary(res))
        return 0 if res["all_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
