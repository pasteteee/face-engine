"""End-to-end LLM analyst runner with automatic lip-check tool-calling and keyframe attachment.

Reads a run directory (`report.md`, `tracks.npz`, `frames/hotspot_*.jpg`) + `prompts/analyst.md`,
and sends it to any OpenAI-compatible endpoint (OpenAI, OpenRouter, Ollama, LM Studio, vLLM)
via pure standard-library `urllib` — zero extra SDK dependencies required.
"""
from __future__ import annotations

import base64
import glob
import json
import os
import urllib.request

from . import extract as X
from . import lips as L
from . import signals as SG

DEFAULT_PROMPT_PATH = os.path.join(os.path.dirname(__file__), "..", "prompts", "analyst.md")

LIP_TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "check_lips",
        "description": "Score candidate spoken phrases (EN or RU) against measured mouth articulation via DTW.",
        "parameters": {
            "type": "object",
            "properties": {
                "t0": {"type": "number", "description": "Segment start time in seconds"},
                "t1": {"type": "number", "description": "Segment end time in seconds"},
                "candidates": {"type": "array", "items": {"type": "string"}, "description": "3-6 candidate phrases"},
                "lang": {"type": "string", "enum": ["auto", "en", "ru"], "default": "auto"},
            },
            "required": ["t0", "t1", "candidates"],
        },
    },
}


def load_system_prompt(path: str = DEFAULT_PROMPT_PATH) -> str:
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return f.read()
    return (
        "You read a behavioural evidence pack from face-engine. Compare the person only with their own "
        "baseline, focus on 3+ cue clusters (hotspots), hedge interpretations, and never claim deception."
    )


def _encode_image(path: str) -> str:
    with open(path, "rb") as f:
        return "data:image/jpeg;base64," + base64.b64encode(f.read()).decode("ascii")


def build_messages(run_dir: str, prompt_path: str = DEFAULT_PROMPT_PATH,
                   question: str | None = None, attach_frames: int = 4) -> list[dict]:
    md_path = os.path.join(run_dir, "report.md")
    if not os.path.exists(md_path):
        raise FileNotFoundError(f"report.md not found in {run_dir}")
    with open(md_path, encoding="utf-8") as f:
        report_md = f.read()

    sys_prompt = load_system_prompt(prompt_path)
    user_text = report_md
    if question:
        user_text += f"\n\nUser focus question: {question}\n"

    frames = sorted(glob.glob(os.path.join(run_dir, "frames", "hotspot_*.jpg")))[:attach_frames]
    if frames:
        content: list[dict] = [{"type": "text", "text": user_text}]
        for fp in frames:
            content.append({"type": "text", "text": f"Keyframe: {os.path.basename(fp)}"})
            content.append({"type": "image_url", "image_url": {"url": _encode_image(fp)}})
        user_msg = {"role": "user", "content": content}
    else:
        user_msg = {"role": "user", "content": user_text}
    return [{"role": "system", "content": sys_prompt}, user_msg]


def _post_chat(base_url: str, api_key: str, payload: dict) -> dict:
    url = base_url.rstrip("/") + "/chat/completions"
    data = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode("utf-8"))


def interpret_run(
    run_dir: str,
    model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    question: str | None = None,
    attach_frames: int = 4,
    dry_run: bool = False,
    max_tool_turns: int = 3,
) -> str:
    """Send evidence pack to an LLM, automatically executing `check_lips` tool calls if requested."""
    messages = build_messages(run_dir, question=question, attach_frames=attach_frames if not dry_run else 0)
    if dry_run:
        out = f"=== SYSTEM ===\n{messages[0]['content']}\n\n=== USER ===\n{messages[1]['content']}"
        return out

    base_url = base_url or os.environ.get("FENGINE_LLM_BASE_URL") or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1"
    api_key = api_key or os.environ.get("FENGINE_LLM_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""
    model = model or os.environ.get("FENGINE_LLM_MODEL") or "gpt-4o-mini"

    tracks_path = os.path.join(run_dir, "tracks.npz")
    cached_tracks = None
    tools = [LIP_TOOL_SCHEMA] if os.path.exists(tracks_path) else None

    for _ in range(max_tool_turns + 1):
        payload: dict = {"model": model, "messages": messages, "temperature": 0.2}
        if tools:
            payload["tools"] = tools
        resp = _post_chat(base_url, api_key, payload)
        msg = resp["choices"][0]["message"]
        tcalls = msg.get("tool_calls") or []
        if not tcalls:
            text = msg.get("content") or ""
            with open(os.path.join(run_dir, "interpretation.md"), "w", encoding="utf-8") as f:
                f.write(text)
            return text

        messages.append(msg)
        if cached_tracks is None:
            d = X.load(tracks_path)
            cached_tracks = (d, SG.compute(d))
        d, S = cached_tracks
        for tc in tcalls:
            fn = tc["function"]["name"]
            args = json.loads(tc["function"].get("arguments") or "{}")
            if fn == "check_lips":
                res = L.score_phrases(d, S, float(args["t0"]), float(args["t1"]),
                                      list(args["candidates"]), lang=args.get("lang", "auto"))
            else:
                res = {"error": f"unknown tool {fn}"}
            messages.append({
                "role": "tool",
                "tool_call_id": tc["id"],
                "content": json.dumps(res, ensure_ascii=False),
            })

    return "Max tool turns reached without final answer."
