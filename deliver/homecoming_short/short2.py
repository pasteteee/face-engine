#!/usr/bin/env python3
"""Homecoming Short v2: 1080x1920, bold kinetic type. usage: short2.py en|ru VO_DIR [sheet]"""
import sys, os, json, subprocess, math, re
import numpy as np, soundfile as sf
from PIL import Image, ImageDraw, ImageFont, ImageFilter

LANG, VOD = sys.argv[1], sys.argv[2]
ONLY = sys.argv[3] if len(sys.argv) > 3 else None
W, H, FPS = 1080, 1920, 30
WK = '/home/claude/work'; CL = f'{WK}/clips'; S2 = f'{WK}/s2'
OUT = f'{S2}/build_{LANG}'; os.makedirs(OUT, exist_ok=True)
INK = (14, 15, 18); PAPER = (246, 242, 234); RED = (232, 50, 43); AMBER = (255, 190, 50); GREY = (150, 155, 165)
FD = '/usr/share/fonts/opentype/inter/InterDisplay-Black.otf'
FM = '/usr/share/fonts/truetype/jetbrains-mono/JetBrainsMono-Bold.ttf'
_fc = {}
def font(p, s):
    s = int(s)
    if (p, s) not in _fc: _fc[(p, s)] = ImageFont.truetype(p, s)
    return _fc[(p, s)]
def ease(x): x = max(0., min(1., x)); return 1 - (1 - x) ** 3
def back(x):  # overshoot ease
    x = max(0., min(1., x)); c = 2.2; return 1 + (c + 1) * (x - 1) ** 3 + c * (x - 1) ** 2

TX = {
 'en': dict(hook=['THIS ISN\'T', 'A SMILE'], sec={'real': 'REAL JOY', 'posed': 'POSED SMILE', 'cam': 'THE CAMERA PROBLEM'},
   badge='UNDER OATH', src='DVIDS · PUBLIC DOMAIN · FACE-ENGINE ANALYSIS', slow='SLOW MOTION',
   st_last=('+2 s', 'SMILE ARRIVES LAST'), st_half=('0.5 s', 'MOUTH TO FULL SMILE'), st_17=('17%', 'FACE VISIBLE · REUNION'),
   st_99=('99%', 'FACE VISIBLE · PHOTO'), order=[('POSED', 'MOUTH → EYES', GREY), ('REAL', 'EYES → MOUTH', AMBER)],
   end=['WATCH', 'THE EYES'], lab={'cheek': 'CHEEKS', 'eye': 'EYES', 'mouth': 'MOUTH'},
   key=r'^(eyes?|cheeks|smile|smiling|last|seconds?|half|polite|real|joy|first|seventeen|ninety-nine|shut|mouth|camera|not|shouts|slow|fast|craziest)\b'),
 'ru': dict(hook=['ЭТО НЕ', 'УЛЫБКА'], sec={'real': 'НАСТОЯЩАЯ РАДОСТЬ', 'posed': 'УЛЫБКА НА КАМЕРУ', 'cam': 'ПРОБЛЕМА КАМЕРЫ'},
   badge='UNDER OATH', src='DVIDS · PUBLIC DOMAIN · АНАЛИЗ FACE-ENGINE', slow='ЗАМЕДЛЕНИЕ',
   st_last=('+2 с', 'УЛЫБКА ПОСЛЕДНЕЙ'), st_half=('0,5 с', 'РОТ ДО ПОЛНОЙ УЛЫБКИ'), st_17=('17%', 'ЛИЦО ВИДНО · ВСТРЕЧА'),
   st_99=('99%', 'ЛИЦО ВИДНО · ФОТО'), order=[('ПОЗА', 'РОТ → ГЛАЗА', GREY), ('НАСТОЯЩАЯ', 'ГЛАЗА → РОТ', AMBER)],
   end=['СМОТРИ', 'НА ГЛАЗА'], lab={'cheek': 'ЩЁКИ', 'eye': 'ГЛАЗА', 'mouth': 'РОТ'},
   key=r'^(глаз|щёки|улыб|последн|секунд|полсекунды|наполовину|вежлив|настоящ|радост|сначала|семнадцати|девяноста|зажмур|рот|камер|не$|кричит|быстр|медленн|неожидан)'),
}[LANG]
KEY = re.compile(TX['key'], re.I)

# ---------------- engine tracks (from the long-form analysis) ----------------
SEGCFG = {'A1': ('dvids_338685', 1.0, 300, 0, 720 / 406), 'B2': ('dvids_194159', 278.0, 320, 0, 720 / 406),
          'D': ('dvids_949591', 57.0, 0, 0, 1.0)}
def smooth(x, s=4):
    x = x.copy(); ok = np.isfinite(x)
    if ok.sum() < 2: return x
    x[~ok] = np.interp(np.flatnonzero(~ok), np.flatnonzero(ok), x[ok])
    k = np.exp(-.5 * (np.arange(-3 * s, 3 * s + 1) / s) ** 2); k /= k.sum()
    return np.convolve(np.pad(x, 3 * s, mode='edge'), k, 'valid')
ENG = {}
for sid, (clip, ss, cx0, cy0, sc) in SEGCFG.items():
    z = np.load(f'{WK}/eng/{sid}.npz'); F = z['face'].copy(); F[..., 1] *= -1
    F[..., 0] = F[..., 0] / sc + cx0; F[..., 1] = F[..., 1] / sc + cy0
    eye = np.nanmean(F[:, 0:4, :2], 1); mouth = np.nanmean(F[:, [23, 26, 27, 28], :2], 1)
    iod = np.linalg.norm(np.nanmean(F[:, 0:2, :2], 1) - np.nanmean(F[:, 2:4, :2], 1), axis=1)
    cheek = np.nanmean(F[:, [5, 7, 9, 11], :2], 1); cheek = cheek + (mouth - eye) * 0.25
    sm = lambda a: np.stack([smooth(a[:, 0]), smooth(a[:, 1])], 1)
    ENG[sid] = dict(t=z['time_s'] + ss, eye=sm(eye), mouth=sm(mouth), cheek=sm(cheek), iod=smooth(iod))
def track(sid, zone, st):
    e = ENG[sid]; i = int(np.clip(np.searchsorted(e['t'], st), 0, len(e['t']) - 1)); p = e[zone][i]
    return (float(p[0]), float(p[1]), float(e['iod'][i])) if np.isfinite(p).all() else None

_dec = {}
DIM = {'dvids_338685': (720, 406), 'dvids_194159': (720, 406), 'dvids_949591': (1280, 720), 'dvids_746401': (1024, 576)}
def frames(clip, a, b):
    key = (clip, round(a, 2), round(b, 2))
    if key not in _dec:
        raw = subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-ss', f'{max(0, a):.3f}', '-t', f'{b - a + 0.3:.3f}', '-i', f'{CL}/{clip}.mp4',
                              '-vf', 'fps=30', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], capture_output=True).stdout
        w, h = DIM[clip]; arr = np.frombuffer(raw, np.uint8); n = len(arr) // (w * h * 3)
        _dec[key] = (arr[:n * w * h * 3].reshape(n, h, w, 3), a)
    return _dec[key]

# ---------------- voice + word timing ----------------
ids = [f'S{i}' for i in range(1, 9)]
TEXT = dict(l.rstrip('\n').split('|', 1) for l in open(f'{S2}/lines_{LANG}.txt', encoding='utf-8') if l.strip())
VO = {}; WORDS = {}
for k in ids:
    x, sr = sf.read(f'{VOD}/{k}.wav', dtype='float32')
    if x.ndim > 1: x = x.mean(1)
    # trim silence
    nz = np.flatnonzero(np.abs(x) > 0.01); lead = 0
    if len(nz): lead = max(0, nz[0] - int(0.03 * sr)); x = x[lead:nz[-1] + int(0.08 * sr)]
    VO[k] = (x, sr); dur = len(x) / sr
    wj = f'{VOD}/{k}.words.json'
    if os.path.exists(wj):  # [[word, start, end], ...] seconds from the start of the untrimmed file
        raw = json.load(open(wj, encoding='utf-8')); low = TEXT[k].lower(); cur = 0; ws_ = []
        for w, s, e in raw:  # restore punctuation from the script text
            j = low.find(w.lower(), cur)
            if j >= 0:
                cur = j + len(w); m = re.match(r'[.,?!…:;]+', TEXT[k][cur:])
                if m: w = w + m.group(0); cur += len(m.group(0))
            ws_.append((w, s - lead / sr, e - lead / sr))
        WORDS[k] = ws_
    else:  # estimate from letters + punctuation pauses
        ws = TEXT[k].split(); wt = [len(re.sub(r'\W', '', w)) + 1.5 + (5 if re.search(r'[.?!]$', w) else 2.5 if re.search(r'[,…]$|\.\.\.$', w) else 0) for w in ws]
        sc = dur / sum(wt); t = 0; out = []
        for w, q in zip(ws, wt):
            sp = (len(re.sub(r'\W', '', w)) + 1.5) * sc; out.append((w, t, t + sp)); t += q * sc
        WORDS[k] = out
def wtime(k, pat, which=0):
    hits = [s for w, s, e in WORDS[k] if re.search(pat, w, re.I)]
    return hits[min(which, len(hits) - 1)] if hits else 0.

# caption chunks: <=3 words, <=18 chars, break after punctuation
def chunks(k):
    out, cur = [], []
    for w, s, e in WORDS[k]:
        cur.append((w, s, e)); txt = ' '.join(x[0] for x in cur)
        if len(cur) >= 3 or len(txt) >= 15 or re.search(r'[.?!,…]$', w): out.append(cur); cur = []
    if cur: out.append(cur)
    return out

# ---------------- timeline ----------------
GAP = 0.22
shots, vo_at, srcaud, caps, stats, secs = [], [], [], [], [], []
TT = 0.
def vlen(k): return len(VO[k][0]) / VO[k][1]
def say(k, pad=GAP):
    global TT
    at = TT; vo_at.append((k, at))
    for ch in chunks(k): caps.append((at + ch[0][1], at + ch[-1][2] + 0.05, [(w, at + s, at + e) for w, s, e in ch]))
    TT = at + vlen(k) + pad; return at
def shot(a, b, **kw): kw['start'] = a; kw['dur'] = b - a; shots.append(kw)
def sa(clip, src, at, dur, g): srcaud.append((clip, src, at, dur, g))

# S1 hook: father, extreme slow motion on the eyes
a = say('S1', 0.15); L = TT - a
shot(a, TT, clip='dvids_338685', src=17.25, speed=0.33, zoom=2.6, follow='A1', dy=0.55,
     glows=[('eye', wtime('S1', 'eye|глаз'), L)], labels=[('eye', wtime('S1', 'eye|глаз') + 0.1, L)])
secs.append((a, TT, 'hook'))
# S2: the sequence cheeks -> eyes -> shout, video speed chosen so the cheek peak lands on the word
a = say('S2'); L = TT - a; tc = wtime('S2', 'cheek|щёки'); te = wtime('S2', 'eyes|зажмур'); tm = wtime('S2', 'shout|кричит')
sp = (18.15 - 17.42) / max(0.5, tm - tc); src0 = 17.42 - sp * tc
shot(a, TT, clip='dvids_338685', src=max(1.0, src0), speed=sp, zoom=2.1, follow='A1', dy=0.75,
     glows=[('cheek', tc, te), ('eye', te, tm), ('mouth', tm, L)], labels=[('cheek', tc, te), ('eye', te, tm), ('mouth', tm, L)])
secs.append((a, TT, 'real'))
# S3: real speed, smile peak lands on "last"
a = say('S3'); L = TT - a; tl = wtime('S3', 'last|последн')
shot(a, TT, clip='dvids_338685', src=19.48 - tl, speed=1.0, zoom=1.7, follow='A1', dy=0.9, flash=True,
     glows=[('mouth', tl, L)])
sa('dvids_338685', 19.48 - tl, a, L, 1.0)
stats.append((a + tl, TT, *TX['st_last'])); secs.append((a, TT, 'real'))
# S4: the posed smile
a = say('S4'); L = TT - a; th = wtime('S4', 'half|полсекунды')
shot(a, TT, clip='dvids_194159', src=280.08 - 0.6 * th + 0.15, speed=0.6, zoom=1.5, follow='B2', dy=0.6, flash=True,
     glows=[('mouth', th, th + 1.6), ('cheek', th + 1.8, L)], labels=[('mouth', th, th + 1.6), ('cheek', th + 1.8, L)])
stats.append((a + th, a + th + 2.2, *TX['st_half'])); secs.append((a, TT, 'posed'))
# S5: polite vs real (order chips)
a = say('S5'); L = TT - a; tr = wtime('S5', '^real|^настоящ')
shot(a, a + tr - 0.1, clip='dvids_194159', src=283.0, speed=0.8, zoom=1.6, follow='B2', dy=0.7, order=0)
shot(a + tr - 0.1, TT, clip='dvids_338685', src=17.2, speed=0.4, zoom=2.4, follow='A1', dy=0.6, flash=True,
     glows=[('eye', 0.3, 99)], order=1)
secs.append((a, a + tr - 0.1, 'posed')); secs.append((a + tr - 0.1, TT, 'real'))
# S6: soldier hugging his son
a = say('S6'); L = TT - a
shot(a, TT, clip='dvids_949591', src=58.4, speed=0.55, zoom=1.9, c=(560, 300), flash=True,
     glows=[((560, 280, 70), wtime('S6', 'eyes|глаза'), L)])
secs.append((a, TT, 'real'))
# S7: the camera problem
a = say('S7'); L = TT - a; t17 = wtime('S7', 'seventeen|семнадцати'); tph = wtime('S7', 'photo|фото') - 0.5; t99 = wtime('S7', 'ninety|девяноста')
shot(a, a + tph, clip='dvids_194159', src=162.5, speed=1.0, zoom=1.15, c=(420, 200), flash=True, meter=('reunion', 17))
sa('dvids_194159', 162.5, a, tph, 0.8)
shot(a + tph, TT, clip='dvids_194159', src=279.4, speed=1.0, zoom=1.5, follow='B2', dy=0.8, flash=True, meter=('photo', 99))
stats.append((a + t17, a + tph, *TX['st_17'])); stats.append((a + t99, TT, *TX['st_99'])); secs.append((a, TT, 'cam'))
# S8: montage -> back to the father's eyes (loops into the hook)
a = say('S8', 0.9); L = TT - a; q = min(1.3, L / 5)
shot(a, a + q, clip='dvids_338685', src=6.0, speed=1.0, zoom=1.4, c=(400, 190), flash=True)
shot(a + q, a + 2 * q, clip='dvids_949591', src=57.3, speed=1.0, zoom=1.6, c=(560, 300), flash=True)
shot(a + 2 * q, a + 3 * q, clip='dvids_194159', src=177.5, speed=1.0, zoom=1.3, c=(400, 190), flash=True)
shot(a + 3 * q, TT, clip='dvids_338685', src=17.3, speed=0.3, zoom=2.6, follow='A1', dy=0.55, flash=True,
     glows=[('eye', 0.2, 99)], endtitle=True)
secs.append((a, TT, 'cam'))
TOTAL = TT
print('total', round(TOTAL, 2), file=sys.stderr)

# ---------------- drawing ----------------
VX, VY, VW, VH = 0, 330, 1080, 1350   # foreground video window (4:5)
def glow(arr, x, y, r, a):
    if a <= 0: return
    R = int(r); x0, y0 = int(x) - R, int(y) - R
    xs, ys, xe, ye = max(0, x0), max(0, y0), min(arr.shape[1], x0 + 2 * R), min(arr.shape[0], y0 + 2 * R)
    if xe <= xs or ye <= ys: return
    yy, xx = np.mgrid[ys - y0:ye - y0, xs - x0:xe - x0] - R
    g = (np.clip(1 - np.sqrt(xx ** 2 + yy ** 2) / R, 0, 1) ** 1.2 * a)[..., None]
    reg = arr[ys:ye, xs:xe]; am = np.array(AMBER, np.float32)
    scr = 255 - (255 - reg) * (255 - am * 0.9) / 255
    arr[ys:ye, xs:xe] = np.clip(reg * (1 - g * 0.75) + scr * g * 0.75 + reg * g * 0.2, 0, 255)
def ring(d, x, y, r, a, c=AMBER):
    if a <= 0: return
    rr = r * (1.25 - 0.25 * ease(a))
    d.ellipse((x - rr, y - rr * 0.75, x + rr, y + rr * 0.75), outline=c + (int(255 * a),), width=8)

def pill(d, x, y, s, f, fg, bg, pad=(22, 10), anchor='l'):
    w = d.textlength(s, font=f); bb = f.getbbox(s); h = bb[3] - bb[1]
    if anchor == 'c': x -= (w + 2 * pad[0]) / 2
    if anchor == 'r': x -= w + 2 * pad[0]
    d.rounded_rectangle((x, y, x + w + 2 * pad[0], y + h + 2 * pad[1] + 4), 12, fill=bg)
    d.text((x + pad[0], y + pad[1] - bb[1] + 2), s, font=f, fill=fg)
    return x + w + 2 * pad[0]

def fade(lt, a, b, f=0.15):
    if lt < a or lt > b: return 0.
    return min(1., (lt - a) / f, (b - lt) / f)

def clip_layer(sh, lt):
    clip = sh['clip']; sp = sh.get('speed', 1.); st = sh['src'] + lt * sp
    arr, a0 = frames(clip, sh['src'], sh['src'] + sh['dur'] * sp + 0.1)
    im = arr[int(np.clip(round((st - a0) * 30), 0, len(arr) - 1))]; sh_, sw_ = im.shape[:2]
    z = sh.get('zoom', 1.0) * (1 + 0.04 * lt / max(1, sh['dur']))   # slow push-in
    cx, cy = sh.get('c', (sw_ / 2, sh_ / 2))
    if sh.get('follow'):
        p = track(sh['follow'], 'eye', st) or sh.get('_last')
        if p:
            sh['_last'] = p; tx, ty = p[0], p[1] + sh.get('dy', 0.6) * p[2]
            if '_cam' not in sh: sh['_cam'] = [tx, ty]
            sh['_cam'][0] += (tx - sh['_cam'][0]) * 0.1; sh['_cam'][1] += (ty - sh['_cam'][1]) * 0.1
            cx, cy = sh['_cam']
    # crop at 4:5 for the window
    ch = sh_ / z; cw = ch * VW / VH
    if cw > sw_: cw = sw_; ch = cw * VH / VW
    x0 = float(np.clip(cx - cw / 2, 0, sw_ - cw)); y0 = float(np.clip(cy - ch / 2, 0, sh_ - ch))
    fg = Image.fromarray(im).crop((int(x0), int(y0), int(x0 + cw), int(y0 + ch))).resize((VW, VH), Image.LANCZOS)
    fg = fg.filter(ImageFilter.UnsharpMask(2.2, 70, 2))
    s = VW / cw; mp = lambda x, y: ((x - x0) * s, (y - y0) * s)
    a = np.asarray(fg).astype(np.float32)
    a = np.clip((a - 128) * 1.12 + 128 + 4, 0, 255)                                         # contrast
    g = a.mean(2, keepdims=True); a = np.clip(g + (a - g) * 1.15, 0, 255)                  # saturation
    a[..., 0] *= 1.03; a[..., 2] *= 0.95                                                    # warm grade
    zones = {}
    if sh.get('follow'):
        for zn in ('eye', 'mouth', 'cheek'):
            p = track(sh['follow'], zn, st)
            if p: X, Y = mp(p[0], p[1] - (0.3 * p[2] if zn == 'eye' else 0)); zones[zn] = (X, Y, p[2] * s)
    for zn, ta, tb in sh.get('glows', []):
        al = fade(lt, ta, tb, 0.2)
        if isinstance(zn, tuple): X, Y = mp(zn[0], zn[1]); glow(a, X, Y, zn[2] * s, al)
        elif zn in zones: X, Y, io = zones[zn]; glow(a, X, Y, io * (0.75 if zn != 'mouth' else 0.6), al * 0.7)
    # vignette
    yy, xx = np.mgrid[0:VH, 0:VW]; v = ((xx - VW / 2) / (VW * 0.75)) ** 2 + ((yy - VH / 2) / (VH * 0.7)) ** 2
    a *= np.clip(1.15 - v * 0.55, 0.45, 1)[..., None]
    fg = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    # background: same frame, blurred and dark
    bg = Image.fromarray(im).resize((int(sw_ * H / sh_), H), Image.BILINEAR)
    bx = int((bg.width - W) / 2); bg = bg.crop((bx, 0, bx + W, H)).filter(ImageFilter.GaussianBlur(28))
    bg = Image.fromarray((np.asarray(bg).astype(np.float32) * 0.35).astype(np.uint8))
    return fg, bg, zones, st, sp

def text_img(s, f, fill, stroke=10, sfill=INK, shadow=True):
    bb = f.getbbox(s, stroke_width=stroke); w, h = bb[2] - bb[0] + 40, bb[3] - bb[1] + 40
    im = Image.new('RGBA', (w, h), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    if shadow:
        sh = Image.new('RGBA', (w, h), (0, 0, 0, 0)); ImageDraw.Draw(sh).text((20 - bb[0] + 6, 20 - bb[1] + 8), s, font=f, fill=(0, 0, 0, 170), stroke_width=stroke, stroke_fill=(0, 0, 0, 170))
        im = Image.alpha_composite(im, sh.filter(ImageFilter.GaussianBlur(8))); d = ImageDraw.Draw(im)
    d.text((20 - bb[0], 20 - bb[1]), s, font=f, fill=fill, stroke_width=stroke, stroke_fill=sfill)
    return im

def paste_scaled(base, im, cx, cy, sc, rot=0):
    if sc <= 0.01: return
    if abs(sc - 1) > 0.01: im = im.resize((max(1, int(im.width * sc)), max(1, int(im.height * sc))), Image.BICUBIC)
    if rot: im = im.rotate(rot, expand=True, resample=Image.BICUBIC)
    base.alpha_composite(im, (int(cx - im.width / 2), int(cy - im.height / 2)))

def draw_caption(L, t):
    cur = [c for c in caps if c[0] - 0.02 <= t < c[1] + 0.25]
    for a, b, ws in cur[-1:]:
        lt = t - a; pop = 1.0 + 0.14 * (1 - ease(lt / 0.13))
        f = font(FD, 104 if LANG == 'en' else 96)
        words = [w.upper() for w, _, _ in ws]
        # layout: up to 2 lines, max width 960
        lines = [[]]; dd = ImageDraw.Draw(L)
        for i, w in enumerate(words):
            test = ' '.join(words[j] for j in lines[-1] + [i])
            if lines[-1] and dd.textlength(test, font=f) > 960: lines.append([i])
            else: lines[-1].append(i)
        y = 1365 - (len(lines) - 1) * 58
        for ln in lines:
            ims = []
            for i in ln:
                w, s, e = ws[i]; active = s - 0.03 <= t < max(e, s + 0.18) or (i == len(ws) - 1 and t >= s)
                hot = bool(KEY.search(re.sub(r'^\W+', '', w)))
                c = AMBER if hot else PAPER
                if active and not hot: c = (255, 255, 255)
                ims.append(text_img(words[i], f, c, 11))
            tw = sum(im.width for im in ims) - 18 * (len(ims) - 1); x = W / 2 - tw * pop / 2
            for i, im in zip(ln, ims):
                w, s, e = ws[i]; act = s - 0.03 <= t
                sc = pop * (1.0 if act else 0.97); op = 1.0 if act else 0.55
                if op < 1: im = Image.fromarray((np.asarray(im).astype(np.float32) * np.array([1, 1, 1, op])).astype(np.uint8))
                paste_scaled(L, im, x + im.width * sc / 2, y, sc); x += (im.width - 18) * sc
            y += 116

def draw_stat(L, t):
    for a, b, big, sub in stats:
        if not (a <= t < b): continue
        lt = t - a; out = 1 - ease((t - (b - 0.18)) / 0.18) if t > b - 0.18 else 1
        sc = (0.4 + 0.6 * back(lt / 0.28)) * out
        shake = math.sin(lt * 70) * 10 * max(0, 1 - lt / 0.25)
        f = font(FD, 250); bw = ImageDraw.Draw(L).textlength(big, font=f) + 110
        card = Image.new('RGBA', (int(bw), 400), (0, 0, 0, 0)); d = ImageDraw.Draw(card)
        d.rounded_rectangle((0, 0, bw - 1, 300), 26, fill=RED + (255,))
        d.text((bw / 2, 150), big, font=f, fill=(255, 255, 255), anchor='mm')
        fs = font(FM, 38); sw = d.textlength(sub, font=fs) + 44
        d.rounded_rectangle(((bw - sw) / 2, 318, (bw + sw) / 2, 386), 10, fill=INK + (235,))
        d.text((bw / 2, 352), sub, font=fs, fill=AMBER, anchor='mm')
        paste_scaled(L, card, W / 2 + shake, 1050, sc, -3)

def draw_top(L, t):
    d = ImageDraw.Draw(L)
    pill(d, 48, 52, '● ' + TX['badge'], font(FM, 30), (255, 255, 255), RED + (255,), (18, 10))
    for a, b, key in secs:
        if not (a <= t < b) or t >= shots[-1]['start']: continue
        lt = t - a
        if key == 'hook':
            for i, s in enumerate(TX['hook']):
                p = back((lt - 0.08 * i) / 0.3)
                im = text_img(s, font(FD, 150 if i else 118), AMBER if i else PAPER, 12)
                paste_scaled(L, im, W / 2, 190 + i * 150 + (1 - min(1, p)) * 40, max(0.01, p))
        else:
            s = TX['sec'][key]; c = AMBER if key == 'real' else (PAPER if key == 'posed' else RED)
            p = ease(lt / 0.25)
            im = text_img(s, font(FD, 92 if len(s) < 14 else 76), c, 9)
            paste_scaled(L, im, W / 2, 205 + (1 - p) * 30, max(0.01, 0.9 + 0.1 * p))

def draw_shot_overlays(L, sh, lt, zones, st, sp):
    d = ImageDraw.Draw(L)
    for zn, ta, tb in sh.get('labels', []):
        al = fade(lt, ta, tb, 0.15)
        if al <= 0 or zn not in zones: continue
        X, Y, io = zones[zn]; X += VX; Y += VY
        ring(d, X, Y, io * 0.8, al)
        f = font(FD, 54); s = TX['lab'][zn]; w = d.textlength(s, font=f) + 40
        x = X + io * 0.95 if X < W / 2 else X - io * 0.95 - w
        x = float(np.clip(x, 30, W - 30 - w)); y = float(np.clip(Y - 40, VY + 40, VY + VH - 300))
        d.rounded_rectangle((x, y, x + w, y + 76), 12, fill=AMBER + (int(255 * al),))
        d.text((x + 20, y + 38), s, font=f, fill=INK + (int(255 * al),), anchor='lm')
    if sp < 0.95: pill(d, W - 48, 60, TX['slow'] + ' ×' + f'{sp:.1f}'.replace('.', ',' if LANG == 'ru' else '.'), font(FM, 26), INK, (255, 255, 255, 235), (14, 9), 'r')
    if 'order' in sh:
        for i, (name, seq, c) in enumerate(TX['order']):
            on = i <= sh['order']
            al = 1.0 if on else 0.0
            if not al: continue
            y = 330 + 40 + i * 104
            x = pill(d, 48, y, name, font(FD, 50), INK, c + (255,), (20, 12))
            pill(d, x + 14, y, seq, font(FD, 50), c, INK + (225,), (20, 12))
    if 'meter' in sh:
        kind, final = sh['meter']; e = ENG.get('B2')
        f = font(FM, 30); dot = AMBER if kind == 'photo' else RED
        pill(d, 48, 370, ('● ' + ('FACE FOUND' if kind == 'photo' else 'FACE LOST')) if LANG == 'en' else ('● ' + ('ЛИЦО НАЙДЕНО' if kind == 'photo' else 'ЛИЦА НЕТ')), f, dot, INK + (225,), (16, 10))
    if sh.get('endtitle'):
        for i, s in enumerate(TX['end']):
            p = back((lt - 0.35 - 0.1 * i) / 0.3)
            if p > 0: paste_scaled(L, text_img(s, font(FD, 150 if i else 118), AMBER if i else PAPER, 12), W / 2, 190 + i * 150, p)

def render(fi):
    t = fi / FPS
    sh = next((s for s in shots if s['start'] <= t < s['start'] + s['dur']), shots[-1]); lt = t - sh['start']
    fg, bg, zones, st, sp = clip_layer(sh, lt)
    base = bg.convert('RGBA')
    # foreground with soft top/bottom fade into the background
    m = np.ones((VH, VW), np.float32); r = np.arange(160) / 160
    m[:160] *= r[:, None]; m[-200:] *= r[::-1][:200, None] if False else np.linspace(1, 0, 200)[:, None]
    fgA = fg.convert('RGBA'); fgA.putalpha(Image.fromarray((m * 255).astype(np.uint8)))
    base.alpha_composite(fgA, (VX, VY))
    L = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    draw_shot_overlays(L, sh, lt, zones, st, sp)
    draw_top(L, t); draw_stat(L, t); draw_caption(L, t)
    d = ImageDraw.Draw(L)
    d.text((W / 2, 1762), TX['src'], font=font(FM, 22), fill=(200, 200, 205, 200), anchor='mm')
    d.rectangle((0, H - 14, W * t / TOTAL, H), fill=AMBER + (255,))
    base.alpha_composite(L)
    img = base.convert('RGB')
    if sh.get('flash') and lt < 0.1:
        k = 1 - lt / 0.1; img = Image.blend(img, Image.new('RGB', (W, H), (255, 255, 255)), 0.55 * k)
    return img

if ONLY == 'sheet':
    ts = [float(x) for x in sys.argv[4].split(',')] if len(sys.argv) > 4 else [s['start'] + s['dur'] * 0.6 for s in shots]
    ims = [render(int(t * FPS)).resize((360, 640)) for t in ts]
    cols = 6; rows = (len(ims) + cols - 1) // cols; S = Image.new('RGB', (cols * 360, rows * 640))
    for i, im in enumerate(ims): S.paste(im, ((i % cols) * 360, (i // cols) * 640))
    S.save(f'{OUT}/sheet.jpg'); print('sheet', [round(t, 2) for t in ts]); sys.exit()

# ---------------- picture ----------------
N = int(round(TOTAL * FPS))
p = subprocess.Popen(['ffmpeg', '-nostdin', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
                      '-c:v', 'libx264', '-preset', 'medium', '-crf', '17', '-pix_fmt', 'yuv420p', f'{OUT}/base.mp4'], stdin=subprocess.PIPE)
for fi in range(N):
    p.stdin.write(np.asarray(render(fi), np.uint8).tobytes())
    if fi % 300 == 0: print(fi, N, file=sys.stderr)
p.stdin.close(); p.wait()

# ---------------- audio: voice on top, source always well under it ----------------
SR = 48000; n = int((TOTAL + 0.5) * SR)
voice = np.zeros(n, np.float32); src = np.zeros(n, np.float32)
def res(x, sr): return np.interp(np.arange(0, len(x), sr / SR), np.arange(len(x)), x).astype(np.float32)
def rms(x): return float(np.sqrt(np.mean(x ** 2) + 1e-12))
for k, at in vo_at:
    x, sr = VO[k]; x = res(x, sr); x = x / rms(x[np.abs(x) > 0.01]) * 0.12   # equal loudness per line
    i = int(at * SR); x = x[:n - i]; voice[i:i + len(x)] += x
for clip, s0, at, dur, g in srcaud:
    raw = subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-ss', str(s0), '-t', str(dur), '-i', f'{CL}/{clip}.mp4', '-ac', '1', '-ar', str(SR), '-f', 'f32le', '-'], capture_output=True).stdout
    x = np.frombuffer(raw, np.float32).copy()
    if not len(x): continue
    x = x / max(1e-6, rms(x)) * 0.022 * g                    # source sits ~15 dB under the voice
    r_ = np.minimum(1, np.minimum(np.arange(len(x)), len(x) - np.arange(len(x))) / (0.1 * SR)); x *= r_
    i = int(at * SR); x = x[:n - i]; src[i:i + len(x)] += x
tt = np.arange(n) / SR
# music: low pulse + pad (original, synthesized)
music = np.zeros(n, np.float32); prog = [(110.0, 164.81, 220.0, 261.63), (87.31, 130.81, 174.61, 220.0), (65.41, 130.81, 196.0, 261.63), (98.0, 146.83, 196.0, 246.94)]
bar = 4.0
for bi in range(int(TOTAL / bar) + 2):
    ch = prog[bi % 4]; a = bi * bar; m = (tt >= a) & (tt < a + bar + 1.0); lt = tt[m] - a
    env = np.minimum(1, lt / 0.6) * np.clip((bar + 1.0 - lt) / 1.0, 0, 1)
    for f in ch: music[m] += (np.sin(2 * np.pi * f * tt[m]) + 0.25 * np.sin(2 * np.pi * f * 2.004 * tt[m])) * env * 0.03
    for j in range(4):  # soft heartbeat pulse
        pa = a + j; mm = (tt >= pa) & (tt < pa + 0.35); pl = tt[mm] - pa
        music[mm] += np.sin(2 * np.pi * (55 + 40 * np.exp(-pl * 25)) * pl) * np.exp(-pl * 9) * 0.22
music = np.convolve(music, np.ones(6) / 6, 'same')
venv = np.convolve((np.abs(voice) > 0.015).astype(np.float32), np.ones(int(0.3 * SR)) / (0.3 * SR), 'same')
duck = 1 - 0.7 * np.clip(venv * 2.5, 0, 1)
fade_end = np.clip((TOTAL - tt) / 1.5, 0, 1)
out = voice + (src * duck + music * 0.55 * duck) * fade_end
sf.write(f'{OUT}/audio.wav', out, SR)
# check: per 0.5 s window, background never louder than voice where voice is present
win = int(0.5 * SR); bad = 0
for i in range(0, n - win, win):
    v = rms(voice[i:i + win]); b = rms((src * duck + music * 0.55 * duck)[i:i + win])
    if v > 0.03 and b > v * 0.5: bad += 1
print('windows where background > -6 dB under voice:', bad, file=sys.stderr)
subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-y', '-i', f'{OUT}/base.mp4', '-i', f'{OUT}/audio.wav',
                '-af', 'loudnorm=I=-14:TP=-1.5:LRA=9', '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k', '-ar', '48000',
                '-movflags', '+faststart', '-shortest', f'{OUT}/final.mp4'], check=True)
json.dump(dict(total=TOTAL, vo=vo_at, caps=[(a, b, [w for w, _, _ in ws]) for a, b, ws in caps]), open(f'{OUT}/timeline.json', 'w'), indent=1, ensure_ascii=False)
print('done', OUT, round(TOTAL, 2), file=sys.stderr)
