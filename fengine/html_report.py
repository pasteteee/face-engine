"""Generate a self-contained interactive HTML behavioral dashboard (`report.html`).

Zero external CDN dependencies: embeds the report JSON directly and provides a dark-mode
synced video player, clickable multi-track timeline canvas, Executive Presence scorecard,
Predisposition & Dyadic Rapport meters, Physiology badges, searchable event log, and transcript.
"""
from __future__ import annotations

import html
import json
import os


def _video_src(video: str | None, out_html: str) -> str:
    if not video or not os.path.exists(video):
        return ""
    try:
        rel = os.path.relpath(os.path.abspath(video), os.path.dirname(os.path.abspath(out_html)))
        return rel.replace("\\", "/")
    except ValueError:
        return "file:///" + os.path.abspath(video).replace("\\", "/")


def render_html(data: dict, video_src: str = "", title: str = "") -> str:
    safe_title = html.escape(title or "face-engine · Behavioural Evidence Pack")
    payload = json.dumps(data, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    payload = payload.replace("</", "<\\/")
    v_block = (
        f'<video id="vid" controls preload="metadata" src="{html.escape(video_src)}"></video>'
        if video_src else
        '<div class="no-vid">No local video attached — timeline &amp; events remain interactive.</div>'
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>{safe_title}</title>
<style>
:root {{
  --bg:#0f1116; --panel:#171a22; --border:#272c38; --ink:#ece7dc; --muted:#959aa8;
  --amber:#f2aa4c; --teal:#58c4b6; --rose:#e87070; --blue:#78a0f5; --green:#78d28c;
}}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--bg); color:var(--ink); font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; }}
header {{ padding:16px 24px; border-bottom:1px solid var(--border); display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px; }}
header h1 {{ margin:0; font-size:18px; letter-spacing:.02em; }}
.meta {{ color:var(--muted); font-size:12px; }}
.grid {{ display:grid; grid-template-columns:1.15fr 1fr; gap:16px; padding:16px 24px; max-width:1520px; margin:0 auto; }}
@media (max-width:980px) {{ .grid {{ grid-template-columns:1fr; }} }}
.card {{ background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:14px 16px; }}
.card h2 {{ margin:0 0 10px; font-size:13px; text-transform:uppercase; letter-spacing:.08em; color:var(--muted); }}
video {{ width:100%; max-height:380px; border-radius:8px; background:#000; display:block; }}
.no-vid {{ padding:32px; text-align:center; color:var(--muted); border:1px dashed var(--border); border-radius:8px; }}
.kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(130px,1fr)); gap:10px; margin-bottom:12px; }}
.kpi {{ background:#12151c; border:1px solid var(--border); border-radius:8px; padding:10px 12px; }}
.kpi .v {{ font-size:22px; font-weight:700; color:var(--amber); }}
.kpi .l {{ font-size:11px; color:var(--muted); margin-top:2px; }}
.bar-row {{ display:flex; align-items:center; gap:10px; margin:6px 0; font-size:13px; }}
.bar-row .lbl {{ width:165px; color:var(--muted); }}
.bar-track {{ flex:1; height:8px; background:#0d0f14; border-radius:4px; overflow:hidden; }}
.bar-fill {{ height:100%; border-radius:4px; }}
.bar-val {{ width:38px; text-align:right; font-variant-numeric:tabular-nums; }}
.tips {{ margin:10px 0 0; padding-left:18px; color:#d7d2c6; }}
.tips li {{ margin:5px 0; }}
canvas {{ width:100%; height:220px; display:block; cursor:pointer; background:#11141b; border-radius:8px; border:1px solid var(--border); }}
.legend {{ display:flex; flex-wrap:wrap; gap:12px; margin-top:8px; font-size:12px; color:var(--muted); }}
.dot {{ display:inline-block; width:9px; height:9px; border-radius:50%; margin-right:5px; }}
.list {{ max-height:320px; overflow-y:auto; padding-right:4px; }}
.item {{ padding:7px 9px; border-bottom:1px solid #202430; cursor:pointer; display:flex; gap:10px; align-items:baseline; }}
.item:hover {{ background:#1f2430; }}
.ts {{ font-family:ui-monospace,Consolas,monospace; color:var(--teal); font-size:12px; min-width:54px; }}
.tag {{ font-size:11px; padding:1px 6px; border-radius:4px; background:#252a36; color:var(--ink); }}
.tag.hot {{ background:rgba(232,112,112,.22); color:var(--rose); }}
.tag.subj {{ background:rgba(88,196,182,.2); color:var(--teal); }}
.tag.other {{ background:rgba(120,160,245,.2); color:var(--blue); }}
input.search {{ width:100%; padding:7px 10px; margin-bottom:8px; background:#0f1117; border:1px solid var(--border); color:var(--ink); border-radius:6px; }}
.disclaimer {{ padding:12px 24px 28px; max-width:1520px; margin:0 auto; font-size:12px; color:var(--muted); }}
</style>
</head>
<body>
<header>
  <h1>{safe_title}</h1>
  <div class="meta" id="hdr-meta"></div>
</header>
<div class="grid">
  <div style="display:flex;flex-direction:column;gap:16px;">
    <div class="card">
      <h2>Video &amp; Synced Signal Timeline (click chart to jump)</h2>
      {v_block}
      <div style="margin-top:12px;">
        <canvas id="tl" width="900" height="220"></canvas>
        <div class="legend">
          <span><i class="dot" style="background:var(--teal)"></i>Eye Contact</span>
          <span><i class="dot" style="background:var(--amber)"></i>Smile</span>
          <span><i class="dot" style="background:var(--rose)"></i>Brow Furrow / Tension</span>
          <span><i class="dot" style="background:var(--blue)"></i>Gesture Energy</span>
          <span><i class="dot" style="background:rgba(232,112,112,0.5)"></i>Hotspots</span>
        </div>
      </div>
    </div>
    <div class="card">
      <h2>Hotspots (3+ Tension/Load Signals in 3s)</h2>
      <div class="list" id="hotspots"></div>
    </div>
    <div class="card">
      <h2>Transcript &amp; Speaker Attribution</h2>
      <div class="list" id="transcript"></div>
    </div>
  </div>
  <div style="display:flex;flex-direction:column;gap:16px;">
    <div class="card">
      <h2>Executive Presence &amp; Dignified Composure</h2>
      <div class="kpis" id="kpis"></div>
      <div id="presence-bars"></div>
      <ul class="tips" id="tips"></ul>
    </div>
    <div class="card">
      <h2>Predisposition, Physiology &amp; Self-Checked Predictions</h2>
      <div id="pred-bars"></div>
      <div id="extra-stats" style="margin-top:10px;font-size:13px;color:var(--muted);"></div>
    </div>
    <div class="card">
      <h2>Psychological Interpretation Layer (Hypotheses &amp; Actions)</h2>
      <div class="list" id="psychology"></div>
    </div>
    <div class="card">
      <h2>Event Log</h2>
      <input class="search" id="ev-filter" placeholder="Filter events (e.g. gaze, uptalk, blink, shrug, recoil)..."/>
      <div class="list" id="events"></div>
    </div>
  </div>
</div>
<div class="disclaimer">
  Note: Measurements compare this person strictly with their own baseline. Nonverbal and acoustic cues are probabilistic indicators of effort, comfort, or composure — never proof of deception or intent.
</div>
<script>
const DATA = {payload};
const vid = document.getElementById('vid');
function fmt(s) {{ const m = Math.floor(s/60), r = (s%60).toFixed(1).padStart(4,'0'); return `${{m}}:${{r}}`; }}
function seek(t) {{ if (vid) {{ vid.currentTime = Math.max(0, t); vid.play().catch(()=>{{}}); }} drawTimeline(t); }}

// Header
const q = DATA.quality || {{}};
const b = DATA.baseline || {{}};
document.getElementById('hdr-meta').textContent =
  `Profile: ${{DATA.profile}} · Baseline ${{fmt(b.t0||0)}}–${{fmt(b.t1||0)}} · Face rel ${{q.face_reliability}} · Lip rel ${{q.lip_reliability}} · People: ${{q.people_tracked||1}}`;

// KPIs + Executive Presence
const ep = (DATA.presence||{{}}).executive_presence;
const pp = (DATA.presence||{{}}).predisposition;
const kpis = document.getElementById('kpis');
function addKpi(v, l) {{ kpis.innerHTML += `<div class="kpi"><div class="v">${{v}}</div><div class="l">${{l}}</div></div>`; }}
if (ep) addKpi(`${{ep.overall}}/100`, 'Presence Score');
if (ep && ep.visual_dominance_ratio != null) addKpi(`${{ep.visual_dominance_ratio}}`, 'Visual Dom. Ratio');
if (pp) addKpi(`${{pp.openness_receptivity}}/100`, 'Openness');
if (pp) addKpi(`${{pp.cognitive_load}}/100`, 'Cognitive Load');
addKpi(`${{b.blink_rate_per_min ?? '-'}}/m`, 'Baseline Blinks');

function barHTML(label, val, color) {{
  if (val == null) return '';
  return `<div class="bar-row"><div class="lbl">${{label}}</div><div class="bar-track"><div class="bar-fill" style="width:${{Math.min(100,Math.max(0,val))}}%;background:${{color}}"></div></div><div class="bar-val">${{val}}</div></div>`;
}}
if (ep && ep.dimensions) {{
  const el = document.getElementById('presence-bars');
  const d = ep.dimensions;
  el.innerHTML =
    barHTML('Posture Gravitas', d.posture_gravitas, 'var(--teal)') +
    barHTML('Gaze Command', d.gaze_command, 'var(--blue)') +
    barHTML('Vocal Authority', d.vocal_authority, 'var(--amber)') +
    barHTML('Gesture Synchrony', d.gesture_synchrony, 'var(--green)') +
    barHTML('Composure & Congruence', d.composure_congruence, 'var(--teal)');
  const tips = document.getElementById('tips');
  (ep.coaching_tips||[]).forEach(t => {{ const li = document.createElement('li'); li.textContent = t; tips.appendChild(li); }});
}}
if (pp) {{
  document.getElementById('pred-bars').innerHTML =
    barHTML('Openness / Receptivity', pp.openness_receptivity, 'var(--green)') +
    barHTML('Cognitive Load', pp.cognitive_load, 'var(--amber)') +
    barHTML('Channel Congruence', pp.channel_congruence, 'var(--teal)');
}}

// Physiology + Voice + Predictions + Dyadic
const ex = [];
const vm = DATA.voice_metrics||{{}};
if (vm.pitch_mean_hz) ex.push(`<b>Voice:</b> ${{vm.pitch_mean_hz}} Hz, HNR ${{vm.hnr_db??'-'}} dB, jitter ${{vm.jitter_pct??'-'}}%, downward endings ${{vm.downward_inflection_share!=null?Math.round(vm.downward_inflection_share*100)+'%':'-'}}`);
const tm = DATA.transcript_metrics||{{}};
if (tm.subject_wpm) ex.push(`<b>Speech:</b> ${{tm.subject_wpm}} WPM, fillers ${{tm.disfluency_per_min??0}}/min, questions detected: ${{tm.questions_count||0}}`);
const phys = DATA.physiology||{{}};
if (phys.breathing && phys.breathing.available) ex.push(`<b>Breathing:</b> ~${{phys.breathing.breath_rpm??'-'}} breaths/min`);
if (phys.rppg && phys.rppg.rppg_available) ex.push(`<b>rPPG Pulse:</b> ~${{phys.rppg.hr_bpm}} BPM (qual ${{phys.rppg.rppg_quality}}, ${{phys.rppg.hr_trend||'steady'}})`);
if (pp && pp.dyadic_rapport && pp.dyadic_rapport.available) {{
  const dy = pp.dyadic_rapport;
  ex.push(`<b>Dyadic Mirroring:</b> ${{dy.mirroring_index}} (${{dy.rhythm_leader}}, ${{dy.co_visible_s}}s co-visible)`);
}}
const pr = DATA.predictions||{{}};
['speak','touch','turn_take','disengage'].forEach(k => {{
  const s = pr[k];
  if (s && s.n) ex.push(`<b>Predict (${{k}}):</b> ${{s.hits}}/${{s.n}} hits (prec ${{s.precision}} vs chance ${{s.chance_precision}}, lead ${{s.median_lead_s}}s)`);
}});
document.getElementById('extra-stats').innerHTML = ex.join('<br/>') || 'No additional physiology/prediction alerts on this clip.';

// Psychological Interpretation Layer
const psyEl = document.getElementById('psychology');
const psy = DATA.psychology || {{}};
(psy.constructs||[]).forEach(c => {{
  const div = document.createElement('div');
  div.className = 'item';
  div.style.flexDirection = 'column';
  div.style.gap = '4px';
  const cls = c.level === 'elevated' ? 'hot' : (c.level === 'moderate' ? 'subj' : '');
  div.innerHTML =
    `<div><span class="tag ${{cls}}">${{c.level}} ${{c.score}}/100</span> <b>${{c.title}}</b> <span style="color:var(--muted);font-size:12px;">(conf ${{c.confidence}})</span></div>` +
    `<div style="font-size:12px;color:#d7d2c6;">${{c.conclusions[0]}}</div>` +
    `<div style="font-size:11px;color:var(--muted);"><i>Purpose:</i> ${{c.min_purpose}} · <i>Evidence:</i> ${{(c.evidence||[]).slice(0,4).join(', ')}}</div>` +
    `<div style="font-size:11px;color:var(--teal);"><i>Action:</i> ${{c.practical_action}}</div>`;
  psyEl.appendChild(div);
}});
if (!(psy.constructs||[]).length) psyEl.innerHTML = '<div class="item" style="color:var(--muted)">No multi-cue psychological clusters crossed threshold.</div>';

// Hotspots
const hEl = document.getElementById('hotspots');
(DATA.hotspots||[]).forEach(h => {{
  const div = document.createElement('div');
  div.className = 'item';
  div.onclick = () => seek(h.t0);
  const qNote = h.after_question ? ` <i>(after Q +${{h.question_lag_s}}s)</i>` : '';
  div.innerHTML = `<span class="ts">${{fmt(h.t0)}}</span><span class="tag hot">${{h.signals.length}} cues</span><span>${{h.signals.join(', ')}}${{qNote}}</span>`;
  hEl.appendChild(div);
}});
if (!(DATA.hotspots||[]).length) hEl.innerHTML = '<div class="item" style="color:var(--muted)">No 3-signal hotspots triggered.</div>';

// Transcript
const tEl = document.getElementById('transcript');
(DATA.transcript||[]).forEach(s => {{
  const div = document.createElement('div');
  div.className = 'item';
  div.onclick = () => seek(s.t0);
  const cls = s.speaker === 'subject' ? 'subj' : (s.speaker === 'other' ? 'other' : '');
  const qTag = s.is_question ? ' <span class="tag hot">Q</span>' : '';
  div.innerHTML = `<span class="ts">${{fmt(s.t0)}}</span><span class="tag ${{cls}}">${{s.speaker||'spk'}}</span>${{qTag}}<span>${{s.text}}</span>`;
  tEl.appendChild(div);
}});
if (!(DATA.transcript||[]).length) tEl.innerHTML = '<div class="item" style="color:var(--muted)">No transcript attached (run with --auto-asr or --transcript).</div>';

// Events
const eEl = document.getElementById('events');
const evs = (DATA.events||[]).filter(e => e.kind !== 'blink');
function renderEvs(qStr='') {{
  eEl.innerHTML = '';
  const ql = qStr.toLowerCase();
  evs.filter(e => !ql || e.kind.toLowerCase().includes(ql) || JSON.stringify(e).toLowerCase().includes(ql)).slice(0,250).forEach(e => {{
    const div = document.createElement('div');
    div.className = 'item';
    div.onclick = () => seek(e.t0);
    div.innerHTML = `<span class="ts">${{fmt(e.t0)}}</span><span class="tag">${{e.kind}}</span><span style="color:var(--muted)">str ${{e.strength}}</span>`;
    eEl.appendChild(div);
  }});
}}
document.getElementById('ev-filter').addEventListener('input', e => renderEvs(e.target.value));
renderEvs();

// Timeline Canvas
const canvas = document.getElementById('tl');
const ctx = canvas.getContext('2d');
const tl = DATA.timeline || [];
const tMin = tl.length ? tl[0].t : 0;
const tMax = tl.length ? tl[tl.length-1].t + 1 : 1;

function drawTimeline(curT=null) {{
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0,0,W,H);
  // Grid
  ctx.strokeStyle = '#222633'; ctx.lineWidth = 1;
  for (let i=1;i<4;i++) {{ const y=H*i/4; ctx.beginPath(); ctx.moveTo(0,y); ctx.lineTo(W,y); ctx.stroke(); }}
  // Hotspots band
  (DATA.hotspots||[]).forEach(h => {{
    const x0 = ((h.t0 - tMin)/(tMax - tMin))*W, x1 = Math.max(x0+4, ((h.t1 - tMin)/(tMax - tMin))*W);
    ctx.fillStyle = 'rgba(232,112,112,0.22)';
    ctx.fillRect(x0, 0, x1-x0, H);
  }});
  // Baseline band
  if (b.t1 > b.t0) {{
    const bx0 = ((b.t0 - tMin)/(tMax - tMin))*W, bx1 = ((b.t1 - tMin)/(tMax - tMin))*W;
    ctx.fillStyle = 'rgba(88,196,182,0.08)';
    ctx.fillRect(bx0, 0, bx1-bx0, H);
  }}
  function plot(key, color, maxV) {{
    ctx.strokeStyle = color; ctx.lineWidth = 2; ctx.beginPath();
    let started = false;
    tl.forEach(r => {{
      if (r[key] == null) {{ started = false; return; }}
      const x = ((r.t - tMin)/(tMax - tMin))*W;
      const y = H - 14 - Math.min(1, Math.max(0, r[key]/maxV))*(H - 28);
      if (!started) {{ ctx.moveTo(x,y); started = true; }} else ctx.lineTo(x,y);
    }});
    ctx.stroke();
  }}
  plot('eye_contact', '#58c4b6', 1.0);
  plot('smile', '#f2aa4c', 1.0);
  plot('brow_furrow', '#e87070', 1.0);
  plot('gesture_energy', '#78a0f5', 2.5);
  if (curT != null) {{
    const cx = ((curT - tMin)/(tMax - tMin))*W;
    ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.moveTo(cx,0); ctx.lineTo(cx,H); ctx.stroke();
  }}
}}
canvas.addEventListener('click', e => {{
  const rect = canvas.getBoundingClientRect();
  const frac = (e.clientX - rect.left) / rect.width;
  seek(tMin + frac * (tMax - tMin));
}});
if (vid) vid.addEventListener('timeupdate', () => drawTimeline(vid.currentTime));
drawTimeline();
</script>
</body>
</html>
"""


def write_html(data: dict, out_path: str, video: str | None = None, title: str = "") -> str:
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    src = _video_src(video, out_path)
    doc = render_html(data, video_src=src, title=title)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(doc)
    return out_path
