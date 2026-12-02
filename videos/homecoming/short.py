#!/usr/bin/env python3
"""9:16 Short cut from the 16:9 master. usage: short.py en|ru"""
import sys, json, subprocess, os
import soundfile as sf
from PIL import Image, ImageDraw, ImageFont
L = sys.argv[1]; WK = '/home/claude/work'; B = f'{WK}/build_{L}'; O = f'{B}/short'; os.makedirs(O, exist_ok=True)
tl = json.load(open(f'{B}/timeline.json')); vo = {k: t for k, t in tl['vo']}
dur = lambda k: (lambda x: len(x[0]) / x[1])(sf.read(f'{WK}/vo/{L}/{k}.wav'))
text = dict(l.rstrip('\n').split('|', 1) for l in open(f'{WK}/vo/lines_{L}.txt', encoding='utf-8') if l.strip())
pick = [['L1', 'L2'], ['L5'], ['L7'], ['L10'], ['L11'], ['L12'], ['L16', 'L17'], ['L20']]
HEAD = {'en': ['REAL JOY', "ISN'T A SMILE"], 'ru': ['НАСТОЯЩАЯ РАДОСТЬ', 'ЭТО НЕ УЛЫБКА']}[L]
FD = '/usr/share/fonts/opentype/inter/InterDisplay-Black.otf'; FB = '/usr/share/fonts/opentype/inter/InterDisplay-Bold.otf'
FM = '/usr/share/fonts/truetype/jetbrains-mono/JetBrainsMono-Bold.ttf'
INK = (14, 15, 18); PAPER = (242, 237, 228); RED = (232, 50, 43); AMBER = (242, 179, 61)

def wrap(s, f, w, d):
    out, cur = [], ''
    for word in s.split():
        t = (cur + ' ' + word).strip()
        if d.textlength(t, font=f) > w and cur: out.append(cur); cur = word
        else: cur = t
    return out + [cur]

parts = []
for gi, grp in enumerate(pick):
    a = vo[grp[0]] - 0.25; b = vo[grp[-1]] + dur(grp[-1]) + 0.35
    seg = f'{O}/p{gi}.mp4'
    # subtitle frames: one PNG per line, timed
    subs = []; t0 = 0
    for k in grp:
        st = vo[k] - a; sents = [s.strip() for s in text[k].replace('? ', '?|').replace('. ', '.|').replace(': ', ':|').split('|') if s.strip()]
        tot = sum(len(s) for s in sents); d = dur(k); c = st
        for s in sents:
            sd = d * len(s) / tot; subs.append((s, c, c + sd)); c += sd
    inputs = ['-ss', f'{a:.3f}', '-t', f'{b - a:.3f}', '-i', f'{B}/final.mp4']
    fc = ['[0:v]scale=1080:608[v0]', f'color=c=0x0E0F12:s=1080x1920:d={b - a:.3f}[bg]', '[bg][v0]overlay=0:540[c0]']
    # header
    hd = Image.new('RGBA', (1080, 1920), (0, 0, 0, 0)); d = ImageDraw.Draw(hd)
    d.rectangle((60, 150, 60 + 300, 150 + 52), outline=RED, width=3); d.ellipse((78, 168, 94, 184), fill=RED)
    d.text((106, 160), 'UNDER OATH', font=ImageFont.truetype(FM, 28), fill=PAPER)
    d.text((60, 240), HEAD[0], font=ImageFont.truetype(FD, 84), fill=PAPER)
    d.text((60, 335), HEAD[1], font=ImageFont.truetype(FD, 84), fill=AMBER)
    hd.save(f'{O}/head.png'); inputs += ['-i', f'{O}/head.png']; fc.append('[c0][1:v]overlay=0:0[c1]'); last = 'c1'
    for si, (s, x0, x1) in enumerate(subs):
        im = Image.new('RGBA', (1080, 1920), (0, 0, 0, 0)); d = ImageDraw.Draw(im); f = ImageFont.truetype(FB, 58)
        y = 1250
        for ln in wrap(s, f, 960, d):
            d.text((540, y), ln, font=f, fill=PAPER, anchor='ma', stroke_width=6, stroke_fill=INK); y += 74
        p = f'{O}/s{gi}_{si}.png'; im.save(p); inputs += ['-i', p]; idx = 2 + si
        fc.append(f"[{last}][{idx}:v]overlay=0:0:enable='between(t,{x0:.2f},{x1:.2f})'[c{si + 2}]"); last = f'c{si + 2}'
    fc.append(f'[0:a]afade=t=in:d=0.08,afade=t=out:st={b - a - 0.12:.3f}:d=0.12[a]')
    subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-y'] + inputs + ['-filter_complex', ';'.join(fc), '-map', f'[{last}]', '-map', '[a]',
                    '-r', '30', '-c:v', 'libx264', '-crf', '19', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '192k', '-ar', '48000', seg], check=True)
    parts.append(seg)
open(f'{O}/list.txt', 'w').write(''.join(f"file '{p}'\n" for p in parts))
subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', f'{O}/list.txt', '-c', 'copy', '-movflags', '+faststart', f'{B}/short.mp4'], check=True)
print('short', subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', f'{B}/short.mp4'], capture_output=True, text=True).stdout)
