"""face-engine CLI.

  python -m fengine analyze VIDEO --out DIR [--baseline 0 15] [--transcript words.json]
  python -m fengine lips TRACKS.npz --t0 A --t1 B --cand "phrase one" --cand "phrase two"
  python -m fengine report TRACKS.npz --out DIR      (re-run analysis without the model pass)
"""
from __future__ import annotations

import argparse
import json
import os
import sys

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")


def main(argv=None):
    from . import extract as X
    from . import lips as L
    from . import report as RP
    from . import signals as SG

    ap = argparse.ArgumentParser(prog="fengine")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("analyze")
    a.add_argument("video")
    a.add_argument("--out", required=True)
    a.add_argument("--baseline", nargs=2, type=float)
    a.add_argument("--transcript", help="words json: [{t0,t1,text,words:[{w,t0,t1}]}]")
    a.add_argument("--start", type=float, default=0)
    a.add_argument("--end", type=float)
    a.add_argument("--max-fps", type=float, default=30)
    a.add_argument("--models", default=X.MODEL_DIR)
    a.add_argument("--title", default="")
    r = sub.add_parser("report")
    r.add_argument("tracks")
    r.add_argument("--out", required=True)
    r.add_argument("--baseline", nargs=2, type=float)
    r.add_argument("--transcript")
    r.add_argument("--title", default="")
    lp = sub.add_parser("lips")
    lp.add_argument("tracks")
    lp.add_argument("--t0", type=float, required=True)
    lp.add_argument("--t1", type=float, required=True)
    lp.add_argument("--cand", action="append", required=True)
    args = ap.parse_args(argv)

    if args.cmd == "analyze":
        os.makedirs(args.out, exist_ok=True)
        tracks = os.path.join(args.out, "tracks.npz")
        X.extract(args.video, tracks, X.ExtractConfig(max_fps=args.max_fps, start=args.start, end=args.end),
                  model_dir=args.models)
        args.tracks = tracks
    if args.cmd in ("analyze", "report"):
        d = X.load(args.tracks)
        tr = json.load(open(args.transcript)) if args.transcript else None
        R = RP.analyse(d, tuple(args.baseline) if args.baseline else None, tr)
        md = RP.write(R, args.out, d["video"] if os.path.exists(d["video"]) else None, args.title)
        print(md)
        return 0
    if args.cmd == "lips":
        d = X.load(args.tracks)
        S = SG.compute(d)
        res = L.score_phrases(d, S, args.t0, args.t1, args.cand)
        print(json.dumps(res, indent=1))
        return 0


if __name__ == "__main__":
    sys.exit(main())
