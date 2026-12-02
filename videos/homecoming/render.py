#!/usr/bin/env python3
"""UO homecoming: 'The smile you can't fake'. 1920x1080 30fps. usage: render.py en|ru"""
import sys, os, json, subprocess, math
import numpy as np, soundfile as sf
from PIL import Image, ImageDraw, ImageFont, ImageFilter

LANG = sys.argv[1]
ONLY = sys.argv[2] if len(sys.argv) > 2 else None   # 'sheet' = only still check frames
W_, H_, FPS = 1920, 1080, 30
WK = '/home/claude/work'
CL = f'{WK}/clips'; MOT = '/mnt/project-files/branding/on-the-record/motion'
OUT = f'{WK}/build_{LANG}'; os.makedirs(OUT, exist_ok=True)
INK = (14, 15, 18); PAPER = (242, 237, 228); RED = (232, 50, 43); AMBER = (242, 179, 61); GREY = (138, 143, 152)
FD = '/usr/share/fonts/opentype/inter/InterDisplay-Black.otf'
FB = '/usr/share/fonts/opentype/inter/InterDisplay-Bold.otf'
FM = '/usr/share/fonts/truetype/jetbrains-mono/JetBrainsMono-Bold.ttf'
FMR = '/usr/share/fonts/truetype/jetbrains-mono/JetBrainsMono-Regular.ttf'
_fc = {}
def font(p, s):
    if (p, s) not in _fc: _fc[(p, s)] = ImageFont.truetype(p, s)
    return _fc[(p, s)]

T = {  # on-screen text per language
 'en': dict(rec='SOURCE · DVIDSHUB.NET · PUBLIC DOMAIN', analysis='ANALYSIS · SLOW MOTION', real='REAL SPEED · SOUND ON',
   eyes='EYES', mouth='MOUTH', cheeks='CHEEKS', shut='EYES SHUT', smile='SMILE', crease='EYE CREASE · AU6',
   posed='POSED FOR CAMERA', fast='MOUTH: 0.5 s TO FULL', lag='CHEEKS: +1.6 s · HALF HEIGHT',
   order_posed='POSED', order_real='REAL', first='1ST', last='LAST', g_mouth='MOUTH (AU12)', g_cheek='CHEEKS (AU6)', g_shut='EYES SHUT',
   cheek0='CHEEKS  0.0 s', smile2='SMILE  +2.1 s', tears='SMILE + TEARS', faceread='FACE READ', noface='NO FACE',
   vis_reunion='REUNION', vis_photo='PHOTO', limits='WHAT WE CAN\'T SAY', lim1='A fast smile is not proof of a fake one.',
   lim2='A few families, filmed on the move.', lim3='A pattern, not proof.', when='WHEN', what='NOT WHAT.',
   q='CAN YOU FAKE IT?', a1='THE CREASE: YES', a2='THE ORDER: HARDLY', next='NEXT: FACES THAT PERFORM',
   same='SAME GIRL · SAME DAY', pct='OF FRAMES READABLE', title='THE SMILE YOU CAN\'T FAKE'),
 'ru': dict(rec='ИСТОЧНИК · DVIDSHUB.NET · PUBLIC DOMAIN', analysis='АНАЛИЗ · ЗАМЕДЛЕНИЕ', real='РЕАЛЬНАЯ СКОРОСТЬ · ЗВУК',
   eyes='ГЛАЗА', mouth='РОТ', cheeks='ЩЁКИ', shut='ГЛАЗА ЗАКРЫТЫ', smile='УЛЫБКА', crease='СКЛАДКА У ГЛАЗ · AU6',
   posed='ПОЗИРУЕТ НА КАМЕРУ', fast='РОТ: 0,5 с ДО ПИКА', lag='ЩЁКИ: +1,6 с · ВПОЛОВИНУ',
   order_posed='ПОЗА', order_real='НАСТОЯЩАЯ', first='1-Е', last='ПОСЛЕДНЕЕ', g_mouth='РОТ (AU12)', g_cheek='ЩЁКИ (AU6)', g_shut='ГЛАЗА ЗАКРЫТЫ',
   cheek0='ЩЁКИ  0,0 с', smile2='УЛЫБКА  +2,1 с', tears='УЛЫБКА + СЛЁЗЫ', faceread='ЛИЦО ВИДНО', noface='ЛИЦА НЕТ',
   vis_reunion='ВСТРЕЧА', vis_photo='ФОТО', limits='ЧЕГО МЫ СКАЗАТЬ НЕ МОЖЕМ', lim1='Быстрая улыбка не доказывает фальшь.',
   lim2='Несколько семей, снятых на ходу.', lim3='Закономерность, а не доказательство.', when='КОГДА', what='НЕ ЧТО.',
   q='МОЖНО ЛИ ПОДДЕЛАТЬ?', a1='СКЛАДКУ: ДА', a2='ПОРЯДОК: ВРЯД ЛИ', next='ДАЛЕЕ: ЛИЦА, КОТОРЫЕ ИГРАЮТ',
   same='ТА ЖЕ ДЕВУШКА · ТОТ ЖЕ ДЕНЬ', pct='КАДРОВ С ЧИТАЕМЫМ ЛИЦОМ', title='УЛЫБКА, КОТОРУЮ НЕ ПОДДЕЛАТЬ'),
}[LANG]

# ---------------- engine data ----------------
SEGCFG = {  # seg id -> (clip, ss, crop_x, crop_y, scale)
 'A1': ('dvids_338685', 1.0, 300, 0, 720 / 406), 'B2': ('dvids_194159', 278.0, 320, 0, 720 / 406),
 'B1': ('dvids_194159', 150.0, 0, 0, 720 / 406), 'D': ('dvids_949591', 57.0, 0, 0, 1.0)}
def smooth(x, s=3):
    x = x.copy(); ok = np.isfinite(x)
    if ok.sum() < 2: return x
    x[~ok] = np.interp(np.flatnonzero(~ok), np.flatnonzero(ok), x[ok])
    k = np.exp(-.5 * (np.arange(-3 * s, 3 * s + 1) / s) ** 2); k /= k.sum()
    return np.convolve(np.pad(x, 3 * s, mode='edge'), k, 'valid')
ENG = {}
for sid, (clip, ss, cx0, cy0, sc) in SEGCFG.items():
    d = json.load(open(f'{WK}/eng/{sid}.json')); fr = d['frames']
    t = np.array([r['t'] for r in fr])
    g = lambda k: np.array([r.get(k) if r.get(k) is not None else np.nan for r in fr], float)
    z = np.load(f'{WK}/eng/{sid}.npz'); F = z['face'].copy(); F[..., 1] *= -1
    F[..., 0] = F[..., 0] / sc + cx0; F[..., 1] = F[..., 1] / sc + cy0
    eye = np.nanmean(F[:, 0:4, :2], 1); mouth = np.nanmean(F[:, [23, 26, 27, 28], :2], 1)
    iod = np.linalg.norm(np.nanmean(F[:, 0:2, :2], 1) - np.nanmean(F[:, 2:4, :2], 1), axis=1)
    cheek = np.nanmean(F[:, [5, 7, 9, 11], :2], 1); cheek = cheek + (mouth - eye) * 0.25
    ENG[sid] = dict(clip=clip, ss=ss, t=z['time_s'] + ss, present=g('face.present'),
        tt=t + ss, au12=smooth(g('au.AU12')), au06=smooth(g('au.AU06')), shut=smooth(g('eye.closure')),
        eye=np.stack([smooth(eye[:, 0], 4), smooth(eye[:, 1], 4)], 1),
        mouth=np.stack([smooth(mouth[:, 0], 4), smooth(mouth[:, 1], 4)], 1),
        cheek=np.stack([smooth(cheek[:, 0], 4), smooth(cheek[:, 1], 4)], 1), iod=smooth(iod, 4),
        ok=np.isfinite(F[:, 0, 0]))
def track(sid, zone, st):
    e = ENG[sid]; t = e['t']; i = int(np.clip(np.searchsorted(t, st), 0, len(t) - 1))
    p = e[zone][i]; return (float(p[0]), float(p[1]), float(e['iod'][i])) if np.isfinite(p).all() else None

# ---------------- video decode ----------------
_dec = {}
def frames(clip, a, b):
    key = (clip, round(a, 2), round(b, 2))
    if key in _dec: return _dec[key]
    raw = subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-ss', f'{max(0,a):.3f}', '-t', f'{b - a + 0.2:.3f}', '-i', f'{CL}/{clip}.mp4',
                          '-vf', 'fps=30', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], capture_output=True).stdout
    w, h = {'dvids_338685': (720, 406), 'dvids_194159': (720, 406), 'dvids_949591': (1280, 720), 'dvids_746401': (1024, 576)}[clip]
    arr = np.frombuffer(raw, np.uint8); n = len(arr) // (w * h * 3); arr = arr[:n * w * h * 3].reshape(n, h, w, 3)
    _dec[key] = (arr, a); return _dec[key]

def ease(x): x = max(0., min(1., x)); return 1 - (1 - x) ** 3
def fade(lt, a, b, f=0.2):
    if lt < a or lt > b: return 0.
    return min(1., (lt - a) / f, (b - lt) / f)

def glow(arr, x, y, r, a):
    if a <= 0: return
    R = int(r); x0, y0 = int(x) - R, int(y) - R
    xs, ys, xe, ye = max(0, x0), max(0, y0), min(W_, x0 + 2 * R), min(H_, y0 + 2 * R)
    if xe <= xs or ye <= ys: return
    yy, xx = np.mgrid[ys - y0:ye - y0, xs - x0:xe - x0] - R
    g = (np.clip(1 - np.sqrt(xx ** 2 + yy ** 2) / R, 0, 1) ** 1.3 * a)[..., None]
    reg = arr[ys:ye, xs:xe]; am = np.array(AMBER, np.float32)
    scr = 255 - (255 - reg) * (255 - am * 0.85) / 255
    arr[ys:ye, xs:xe] = np.clip(reg * (1 - g * 0.7) + scr * g * 0.7 + reg * g * 0.25, 0, 255)

def darken(arr, x, y, r, a):  # spotlight: darken all except circle
    if a <= 0: return
    yy, xx = np.mgrid[0:H_, 0:W_]; d = np.sqrt((xx - x) ** 2 + (yy - y) ** 2)
    m = np.clip((d - r) / (r * 0.8), 0, 1)[..., None] * 0.55 * a
    arr[:] = arr * (1 - m) + np.array(INK, np.float32) * m

def rgba_layer(): return Image.new('RGBA', (W_, H_), (0, 0, 0, 0))
def col(c, a): return tuple(c) + (int(255 * max(0, min(1, a))),)

def rec_caption(d, clock, a=1.):
    if a <= 0: return
    x, y = 64, 948
    w = 40 + font(FMR, 24).getlength(T['rec']) + 40
    d.rectangle((x, y, x + w, y + 84), fill=col(INK, .78 * a)); d.rectangle((x, y, x + 6, y + 84), fill=col(RED, a))
    d.ellipse((x + 26, y + 16, x + 42, y + 32), fill=col(RED, a)); d.text((x + 54, y + 10), 'REC', font=font(FM, 24), fill=col(RED, a))
    d.text((x + 120, y + 10), clock, font=font(FMR, 24), fill=col(PAPER, a))
    d.text((x + 26, y + 46), T['rec'], font=font(FMR, 24), fill=col(GREY, a))

def tag(d, x, y, s, a=1., c=AMBER, size=30, anchor='la', bg=True):
    if a <= 0: return
    f = font(FM, size); w = f.getlength(s)
    if anchor == 'ra': x -= w + 28
    if bg: d.rectangle((x, y, x + w + 28, y + size + 22), fill=col(INK, .8 * a)); d.rectangle((x, y, x + 5, y + size + 22), fill=col(c, a))
    d.text((x + 16, y + 9), s, font=f, fill=col(c, a))

def corner_tag(d, s, a=1., c=GREY):
    if a > 0: tag(d, W_ - 64, 64, s, a, c, 24, 'ra')

# ---------------- clip shot ----------------
def clip_frame(sh, lt):
    clip = sh['clip']; sp = sh.get('speed', 1.); st = sh['src'] + lt * sp
    arr, a0 = frames(clip, sh['src'], sh['src'] + sh['dur'] * sp + 0.1)
    i = int(np.clip(round((st - a0) * 30), 0, len(arr) - 1)); im = arr[i]
    sh_, sw_ = im.shape[:2]
    # camera: follow face track if given, else static
    z = sh.get('zoom', 1.0)
    if 'zoom1' in sh: z = z + (sh['zoom1'] - z) * ease(lt / sh['dur'])
    cx, cy = sh.get('c', (sw_ / 2, sh_ / 2))
    if sh.get('follow'):
        p = track(sh['follow'], 'eye', st)
        if p is None: p = sh.get('_last')
        if p is not None:
            sh['_last'] = p; tx, ty = p[0], p[1] + sh.get('dy', 0.6) * p[2]
            if '_cam' not in sh: sh['_cam'] = [tx, ty]
            sh['_cam'][0] += (tx - sh['_cam'][0]) * 0.12; sh['_cam'][1] += (ty - sh['_cam'][1]) * 0.12
            cx, cy = sh['_cam']
    cw, ch = sw_ / z, sh_ / z
    x0 = float(np.clip(cx - cw / 2, 0, sw_ - cw)); y0 = float(np.clip(cy - ch / 2, 0, sh_ - ch))
    pil = Image.fromarray(im).crop((int(x0), int(y0), int(x0 + cw), int(y0 + ch))).resize((W_, H_), Image.BICUBIC)
    if z > 1.3: pil = pil.filter(ImageFilter.UnsharpMask(radius=2.5, percent=60, threshold=2))
    s = W_ / cw; mp = lambda x, y: ((x - x0) * s, (y - y0) * s)
    arr = np.asarray(pil).astype(np.float32).copy()
    zones = {}
    if sh.get('follow'):
        for zn in ('eye', 'mouth', 'cheek'):
            p = track(sh['follow'], zn, st)
            if p is not None: X, Y = mp(p[0], p[1]); zones[zn] = (X, Y, p[2] * s)
    for zn, a, b in sh.get('glows', []):
        al = fade(lt, a, b, 0.2)
        if zn in zones: X, Y, io = zones[zn]; glow(arr, X, Y, io * (0.9 if zn != 'mouth' else 0.75), al)
        elif isinstance(zn, tuple): X, Y = mp(zn[0], zn[1]); glow(arr, X, Y, zn[2] * s, al)
    if sh.get('spot') and 'eye' in zones:
        X, Y, io = zones['eye']; darken(arr, X, Y + io * 0.4, io * 2.0, sh['spot'])
    img = Image.fromarray(arr.astype(np.uint8)); L = rgba_layer(); d = ImageDraw.Draw(L)
    for lab in sh.get('labels', []):
        s_, a, b, zn = lab[:4]; side = lab[4] if len(lab) > 4 else 'r'
        al = fade(lt, a, b, 0.15)
        if isinstance(zn, str) and zn in zones:
            X, Y, io = zones[zn]; tw = font(FM, 32).getlength(s_) + 40
            if side == 'r' and X + io * 1.6 + tw > W_ - 60: side = 'l'
            if side == 'l' and X - io * 1.6 - tw < 60: side = 'r'
            x = X + io * 1.6 if side == 'r' else X - io * 1.6
            x = min(x, W_ - 60 - tw) if side == 'r' else max(x, 60 + tw)
            tag(d, int(x), int(np.clip(Y - 30, 120, 860)), s_, al, AMBER, 32, 'la' if side == 'r' else 'ra')
        elif not isinstance(zn, str):
            tag(d, zn[0], zn[1], s_, al, AMBER if len(lab) < 5 else lab[4], 32)
    rec_caption(d, '%02d:%02d:%02d' % (int(st // 3600), int(st % 3600 // 60), int(st % 60)), sh.get('rec', 1.))
    if sp < 0.95: corner_tag(d, T['analysis'])
    if sh.get('corner'): corner_tag(d, sh['corner'], 1., AMBER)
    for fn in sh.get('extra', []): fn(d, lt, st)
    img.paste(Image.alpha_composite(img.convert('RGBA'), L).convert('RGB')); return img

# ---------------- other shot types ----------------
def bg_ink(): return Image.new('RGB', (W_, H_), INK)
def card_frame(sh, lt):
    img = bg_ink(); d = ImageDraw.Draw(img)
    p = ease(lt / 0.35); y = int(140 + (1 - p) * 80)
    x0, x1 = 300, 1620
    d.rectangle((x0 - 10, y - 10, x1 + 10, y + 700), outline=RED, width=6)
    d.rectangle((x0, y, x1, y + 690), fill=PAPER)
    d.text((x0 + 60, y + 50), sh['kicker'], font=font(FM, 26), fill=GREY)
    yy = y + 110
    for line in sh['title']:
        d.text((x0 + 60, yy), line, font=font(FD, 54), fill=INK); yy += 68
    yy += 30
    d.text((x0 + 60, yy), sh['authors'], font=font(FB, 34), fill=(60, 60, 66)); yy += 54
    d.text((x0 + 60, yy), sh['journal'], font=font(FMR, 28), fill=(90, 90, 96)); yy += 90
    # finding line with red underline drawn on
    fl = sh['finding']; f = font(FB, 40); d.text((x0 + 60, yy), fl, font=f, fill=INK)
    u = ease((lt - sh.get('ul', 1.2)) / 0.5); wl = f.getlength(fl)
    if u > 0: d.rectangle((x0 + 60, yy + 52, x0 + 60 + wl * u, yy + 60), fill=RED)
    d.text((W_ // 2, 1000), sh['src'], font=font(FMR, 22), fill=GREY, anchor='ma')
    return img

def graph_frame(sh, lt):
    img = bg_ink(); d = ImageDraw.Draw(img)
    e = ENG[sh['seg']]; a, b = sh['range']; m = (e['tt'] >= a) & (e['tt'] <= b); t = e['tt'][m]
    gx0, gx1, gy0, gy1 = 140, 1180, 860, 300
    prog = min(1., lt / (sh['dur'] * 0.7)); tc = a + (b - a) * prog
    d.line((gx0, gy0, gx1, gy0), fill=GREY, width=2); d.line((gx0, gy0, gx0, gy1 - 20), fill=GREY, width=2)
    for k in range(int(math.ceil(b - a)) + 1):
        X = gx0 + (gx1 - gx0) * k / (b - a)
        if X <= gx1: d.text((X, gy0 + 14), f'{k}s', font=font(FMR, 22), fill=GREY, anchor='ma')
    yl = 30
    for key, c, lab in sh['series']:
        v = e[key][m]; pts = [(gx0 + (gx1 - gx0) * (tt - a) / (b - a), gy0 - (gy0 - gy1) * min(1, max(0, vv)) / sh.get('ymax', 1.)) for tt, vv in zip(t, v) if tt <= tc]
        if len(pts) > 1: d.line(pts, fill=c, width=7, joint='curve')
        if pts: d.ellipse((pts[-1][0] - 9, pts[-1][1] - 9, pts[-1][0] + 9, pts[-1][1] + 9), fill=c)
        d.rectangle((gx0, 150 + yl - 30, gx0 + 26, 150 + yl - 4), fill=c); d.text((gx0 + 40, 150 + yl - 36), lab, font=font(FM, 30), fill=c); yl += 50
    for (tm, key, txt, c) in sh.get('marks', []):
        if tm <= tc:
            i = np.argmin(abs(e['tt'] - tm)); X = gx0 + (gx1 - gx0) * (tm - a) / (b - a); Y = gy0 - (gy0 - gy1) * min(1, e[key][i]) / sh.get('ymax', 1.)
            d.line((X, Y - 20, X, Y - 90), fill=c, width=3); tag(d, int(X - 10), int(Y - 150), txt, 1., c, 28)
    # inset video
    ins = sh['inset']; st = a + (b - a) * prog
    arr, a0 = frames(ins['clip'], a, b + 0.1); i = int(np.clip(round((st - a0) * 30), 0, len(arr) - 1))
    p = track(sh['seg'], 'eye', st) or ins['c']; ih, iw = arr.shape[1:3]; z = ins['zoom']; cw, ch = iw / z, ih / z
    cx = np.clip(p[0] - cw / 2, 0, iw - cw); cy = np.clip(p[1] + 0.5 * (p[2] if len(p) > 2 else 0) - ch / 2, 0, ih - ch)
    if '_c' not in sh: sh['_c'] = [cx, cy]
    sh['_c'][0] += (cx - sh['_c'][0]) * .15; sh['_c'][1] += (cy - sh['_c'][1]) * .15
    pil = Image.fromarray(arr[i]).crop((int(sh['_c'][0]), int(sh['_c'][1]), int(sh['_c'][0] + cw), int(sh['_c'][1] + ch))).resize((600, 338), Image.BICUBIC)
    img.paste(pil, (1260, 300)); d.rectangle((1258, 298, 1862, 640), outline=GREY, width=2)
    d.text((1260, 652), '%s  %.1fs' % (sh['inset_lab'], st - a), font=font(FMR, 22), fill=GREY)
    d.text((140, 80), sh['head'], font=font(FD, 56), fill=PAPER)
    return img

def order_frame(sh, lt):
    img = bg_ink(); d = ImageDraw.Draw(img)
    rows = [(T['order_posed'], [T['mouth'], T['eyes']], GREY), (T['order_real'], [T['eyes'], T['mouth']], AMBER)]
    for r, (name, seq, c) in enumerate(rows):
        a = ease((lt - r * 0.9) / 0.4); y = 300 + r * 300
        if a <= 0: continue
        d.text((200, y), name, font=font(FD, 72), fill=col(c, a)[:3])
        for k, s in enumerate(seq):
            b = ease((lt - r * 0.9 - 0.3 - k * 0.35) / 0.3)
            if b <= 0: continue
            x = 760 + k * 520; d.rectangle((x, y - 6, x + 440, y + 96), outline=c, width=4)
            d.text((x + 220, y + 45), s, font=font(FD, 56), fill=c, anchor='mm')
            d.text((x + 220, y + 120), [T['first'], T['last']][k], font=font(FMR, 26), fill=GREY, anchor='mm')
            if k == 0: d.line((x + 455, y + 45, x + 505, y + 45), fill=c, width=6); d.polygon([(x + 505, y + 30), (x + 505, y + 60), (x + 520, y + 45)], fill=c)
    return img

def text_frame(sh, lt):
    img = bg_ink(); d = ImageDraw.Draw(img)
    for k, (s, f, c, y) in enumerate(sh['lines']):
        a = ease((lt - sh.get('stagger', 0.45) * k) / 0.3)
        if a > 0: d.text((W_ // 2, y + (1 - a) * 30), s, font=font(*f), fill=tuple(int(cc * a + INK[j] * (1 - a)) for j, cc in enumerate(c)), anchor='mm')
    return img

def vis_extra(sid, final, name, hold=1e9):
    def fn(d, lt, st):
        e = ENG[sid]; t = e['t']; i = int(np.clip(np.searchsorted(t, st), 0, len(t) - 1))
        seen = bool(e['ok'][i]); pct = 100 * e['ok'][:i + 1].mean() if i > 0 else 0
        if lt > hold: pct = final
        x, y = 1180, 120
        d.rectangle((x, y, x + 680, y + 250), fill=col(INK, .85))
        d.ellipse((x + 30, y + 34, x + 58, y + 62), fill=col(AMBER if seen else RED, 1))
        d.text((x + 76, y + 28), T['faceread'] if seen else T['noface'], font=font(FM, 32), fill=col(AMBER if seen else RED, 1))
        d.text((x + 30, y + 90), f'{name}', font=font(FMR, 24), fill=col(GREY, 1))
        d.text((x + 650, y + 80), f'{pct:.0f}%' if final < 99 else f'{pct:.1f}%', font=font(FD, 110), fill=col(PAPER, 1), anchor='ra')
        d.text((x + 30, y + 206), T['pct'], font=font(FMR, 22), fill=col(GREY, 1))
    return fn

# ---------------- timeline ----------------
VO = {k: sf.read(f'{WK}/vo/{LANG}/{k}.wav') for k in [f'L{i}' for i in range(1, 22)]}
def vl(k): return len(VO[k][0]) / VO[k][1]
shots, vo_at, motion, srcaud = [], [], [], []
TT = 0.
def add(dur, vo=None, vo_off=0.25, **k):
    global TT
    k['start'] = TT; k['dur'] = dur; shots.append(k)
    if vo: vo_at.append((vo, TT + vo_off))
    TT += dur
def ov(name, at): motion.append((name, at))
def sa(clip, src, at, dur, gain): srcaud.append((clip, src, at, dur, gain))

# HOOK: father, slow
d1 = vl('L1') + vl('L2') + 0.9
add(d1, 'L1', kind='clip', clip='dvids_338685', src=16.4, speed=0.22, zoom=2.4, follow='A1', dy=0.7, c=(470, 170),
    glows=[('eye', 6.3, d1 - 0.2)], labels=[(T['shut'], 6.8, d1 - 0.2, 'eye', 'r')])
vo_at.append(('L2', shots[-1]['start'] + 0.25 + vl('L1') + 0.35))
INTRO = TT; ov('intro', INTRO)
add(2.6, kind='clip', clip='dvids_338685', src=1.6, speed=1.0, zoom=1.0, rec=0.)
sa('dvids_338685', 1.6, INTRO + 1.0, 1.6, 0.35)
# rule
add(vl('L3') + 0.5, 'L3', kind='clip', clip='dvids_194159', src=279.6, speed=0.6, zoom=2.2, follow='B2', dy=0.4,
    glows=[('cheek', vl('L3') * 0.55, vl('L3') + 0.5)], labels=[(T['crease'], vl('L3') * 0.55, vl('L3') + 0.5, 'cheek', 'r')])
add(vl('L4') + 0.6, 'L4', kind='card', kicker='EMOTION · 2009 · VOL. 9(6) · 807–820',
    title=['Can Duchenne smiles be feigned?', 'New evidence on felt and false smiles'], authors='Krumhuber, E. G. & Manstead, A. S. R.',
    journal='Emotion (American Psychological Association)', finding={'en': 'Posed smiles showed the eye crease too.', 'ru': 'Позированные улыбки тоже давали складку у глаз.'}[LANG],
    src='doi:10.1037/a0017852', ul=vl('L4') * 0.5)
add(vl('L5') + 0.5, 'L5', kind='text', lines=[(T['what'], (FD, 90), GREY, 430), (T['when'] + '.', (FD, 200), AMBER, 620)], stagger=vl('L5') * 0.5)
# CH1
C1 = TT; ov('ch1', C1); add(0.65, kind='text', lines=[])
add(vl('L6') + 0.4, 'L6', kind='clip', clip='dvids_194159', src=278.6, speed=1.0, zoom=1.3, follow='B2', dy=0.8,
    labels=[(T['posed'], 1.0, vl('L6') + 0.4, (80, 120))])
add(vl('L7') + 1.4, 'L7', kind='graph', seg='B2', range=(279.6, 283.6), head={'en': 'POSED SMILE', 'ru': 'ПОЗИРОВАННАЯ УЛЫБКА'}[LANG],
    series=[('au12', AMBER, T['g_mouth']), ('au06', RED, T['g_cheek'])], ymax=0.8,
    marks=[(280.58, 'au12', T['fast'], AMBER), (282.17, 'au06', T['lag'], RED)],
    inset=dict(clip='dvids_194159', zoom=2.0, c=(520, 180)), inset_lab='DVIDS 194159')
add(vl('L8') + 0.5, 'L8', kind='clip', clip='dvids_194159', src=285.2, speed=0.5, zoom=1.7, follow='B2', dy=0.5,
    glows=[('mouth', 0.3, 2.4), ('cheek', 2.6, vl('L8') + 0.4)],
    labels=[(T['mouth'] + ' 1', 0.3, 2.4, 'mouth', 'r'), (T['eyes'] + ' 2', 2.6, vl('L8') + 0.4, 'cheek', 'r')])
# CH2
C2 = TT; ov('ch2', C2); add(0.65, kind='text', lines=[])
add(vl('L9') + 1.2, 'L9', kind='clip', clip='dvids_338685', src=1.9, speed=1.0, zoom=1.15, c=(430, 200))
sa('dvids_338685', 1.9, shots[-1]['start'], vl('L9') + 1.2, 0.3)
d10 = vl('L10') + 1.0
add(d10, 'L10', kind='clip', clip='dvids_338685', src=16.0, speed=0.42, zoom=2.4, follow='A1', dy=0.7, c=(470, 170),
    glows=[('cheek', 2.6, 4.4), ('eye', 4.4, 5.3), ('mouth', 5.3, d10)],
    labels=[(T['cheeks'], 2.6, 4.4, 'cheek', 'r'), (T['shut'], 4.4, 5.3, 'eye', 'r'), (T['mouth'], 5.3, d10, 'mouth', 'r')])
REAL = TT
add(3.2, kind='clip', clip='dvids_338685', src=17.0, speed=1.0, zoom=1.8, follow='A1', dy=0.9, corner=T['real'])
sa('dvids_338685', 17.0, REAL, 3.2, 1.0)
add(vl('L11') + 1.6, 'L11', kind='graph', seg='A1', range=(16.9, 20.4), head={'en': 'THE FATHER', 'ru': 'ОТЕЦ'}[LANG],
    series=[('au06', RED, T['g_cheek']), ('shut', GREY, T['g_shut']), ('au12', AMBER, T['g_mouth'])], ymax=0.8,
    marks=[(17.42, 'au06', T['cheek0'], RED), (19.48, 'au12', T['smile2'], AMBER)],
    inset=dict(clip='dvids_338685', zoom=2.2, c=(520, 150)), inset_lab='DVIDS 338685')
add(vl('L12') + 0.8, 'L12', kind='order')
SH1 = TT; ov('shutter', SH1 - 0.2)
d13 = vl('L13') + 0.6
add(d13, 'L13', kind='clip', clip='dvids_949591', src=58.4, speed=0.55, zoom=1.5, c=(560, 330),
    glows=[((560, 225, 70), 0.6, d13 * 0.55), ((560, 300, 60), d13 * 0.62, d13)],
    labels=[(T['shut'], 0.8, d13 * 0.55, (1100, 300)), (T['mouth'] + ' ~', d13 * 0.62, d13, (1100, 300))])
d14 = vl('L14') + 0.9
add(d14, 'L14', kind='clip', clip='dvids_194159', src=163.6, speed=0.6, zoom=1.35, c=(470, 170),
    labels=[(T['tears'], 1.6, d14, (80, 120)), (T['same'], 0.2, 1.6, (80, 120), GREY)])
sa('dvids_194159', 163.6, shots[-1]['start'], 1.0, 0.0)
add(vl('L15') + 0.6, 'L15', kind='card', kicker='PSYCHOLOGICAL SCIENCE · 2015 · VOL. 26(3) · 259–273',
    title=['Dimorphous expressions of positive emotion'], authors='Aragón, O. R., Clark, M. S., Dyer, R. L. & Bargh, J. A.',
    journal='Psychological Science (Association for Psychological Science)',
    finding={'en': 'Tears of joy may help restore emotional balance.', 'ru': 'Слёзы радости, возможно, возвращают равновесие.'}[LANG],
    src='doi:10.1177/0956797614561044', ul=vl('L15') * 0.4)
# CH3
C3 = TT; ov('ch3', C3); add(0.65, kind='text', lines=[])
d16 = vl('L16') + 0.6
add(d16, 'L16', kind='clip', clip='dvids_194159', src=152.0, speed=(186 - 152) / d16, zoom=1.0, extra=[vis_extra('B1', 17, T['vis_reunion'], d16 - 1.5)])
add(vl('L17') + 1.0, 'L17', kind='clip', clip='dvids_194159', src=279.4, speed=1.0, zoom=1.3, follow='B2', dy=0.8, extra=[vis_extra('B2', 99.5, T['vis_photo'], 0.8)])
d18 = vl('L18') + 0.5; q = d18 / 3
add(q, 'L18', kind='clip', clip='dvids_338685', src=6.0, speed=1.0, zoom=1.2, c=(400, 200))
add(q, kind='clip', clip='dvids_949591', src=57.3, speed=1.0, zoom=1.4, c=(560, 330))
add(d18 - 2 * q, kind='clip', clip='dvids_194159', src=177.5, speed=1.0, zoom=1.2, c=(400, 200))
add(vl('L19') + 0.8, 'L19', kind='text', lines=[(T['limits'], (FD, 76), RED, 300), (T['lim1'], (FB, 50), PAPER, 480), (T['lim2'], (FB, 50), PAPER, 570), (T['lim3'], (FB, 50), AMBER, 700)], stagger=1.3)
d20 = vl('L20') + 0.8; q = d20 / 4
add(q, 'L20', kind='clip', clip='dvids_338685', src=19.0, speed=0.8, zoom=2.2, follow='A1', dy=0.8, labels=[(T['q'], 0.1, q, (80, 120))])
add(q, kind='clip', clip='dvids_746401', src=39.1, speed=0.8, zoom=2.6, c=(430, 270), labels=[(T['a1'], 0.1, q, (80, 120))])
add(q, kind='clip', clip='dvids_949591', src=59.2, speed=0.8, zoom=1.5, c=(560, 330), labels=[(T['a2'], 0.1, q, (80, 120))])
add(d20 - 3 * q, kind='clip', clip='dvids_194159', src=165.0, speed=0.8, zoom=1.35, c=(470, 170), labels=[(T['a2'], 0.0, d20 - 3 * q, (80, 120))])
add(vl('L21') + 0.6, 'L21', kind='text', lines=[(T['next'], (FD, 70), PAPER, 480), ('ON THE RECORD', (FM, 40), RED, 600)], stagger=1.2)
END = TT; ov('endcard', END); add(3.0, kind='text', lines=[])
TOTAL = TT
print('total', round(TOTAL, 2), file=sys.stderr)

def render_frame(fi):
    t = fi / FPS
    for sh in shots:
        if sh['start'] <= t < sh['start'] + sh['dur']:
            lt = t - sh['start']; k = sh['kind']
            return {'clip': clip_frame, 'card': card_frame, 'graph': graph_frame, 'order': order_frame, 'text': text_frame}[k](sh, lt)
    return bg_ink()

if ONLY == 'sheet':
    ims = []
    for sh in shots:
        fi = int((sh['start'] + sh['dur'] * 0.6) * FPS); ims.append(render_frame(fi).resize((480, 270)))
    cols = 6; rows = (len(ims) + cols - 1) // cols; S = Image.new('RGB', (cols * 480, rows * 270))
    for i, im in enumerate(ims): S.paste(im, ((i % cols) * 480, (i // cols) * 270))
    S.save(f'{OUT}/sheet.jpg'); sys.exit()

# ---------------- pass 1: picture ----------------
N = int(round(TOTAL * FPS))
p = subprocess.Popen(['ffmpeg', '-nostdin', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W_}x{H_}', '-r', str(FPS), '-i', '-',
                      '-c:v', 'libx264', '-preset', 'medium', '-crf', '18', '-pix_fmt', 'yuv420p', f'{OUT}/base.mp4'], stdin=subprocess.PIPE)
for fi in range(N):
    p.stdin.write(np.asarray(render_frame(fi), np.uint8).tobytes())
    if fi % 300 == 0: print(fi, N, file=sys.stderr)
p.stdin.close(); p.wait()

# ---------------- audio ----------------
SR = 48000; mix = np.zeros(int((TOTAL + 1) * SR), np.float32); voice = np.zeros_like(mix)
def place(buf, x, at, g=1.):
    i = int(at * SR); x = x[:max(0, len(buf) - i)]; buf[i:i + len(x)] += x * g
def res(x, sr):
    if x.ndim > 1: x = x.mean(1)
    return np.interp(np.arange(0, len(x), sr / SR), np.arange(len(x)), x).astype(np.float32)
for k, at in vo_at: x, sr = VO[k]; place(voice, res(x, sr), at, 0.95)
for clip, src, at, dur, g in srcaud:
    if g <= 0: continue
    raw = subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-ss', str(src), '-t', str(dur), '-i', f'{CL}/{clip}.mp4', '-ac', '1', '-ar', str(SR), '-f', 'f32le', '-'], capture_output=True).stdout
    x = np.frombuffer(raw, np.float32).copy(); n = len(x); ramp = np.minimum(1, np.minimum(np.arange(n), n - np.arange(n)) / (0.08 * SR)); place(mix, x * ramp, at, g)
# music: warm pad, A minor -> F -> C -> G, slow
tt = np.arange(len(mix)) / SR; music = np.zeros_like(mix)
prog = [(220.0, 261.63, 329.63), (174.61, 220.0, 261.63), (130.81, 196.0, 261.63), (196.0, 246.94, 293.66)]
bar = 6.0
for bi in range(int(TOTAL / bar) + 2):
    ch = prog[bi % 4]; a = bi * bar; m = (tt >= a) & (tt < a + bar + 1.5); lt = tt[m] - a
    env = np.minimum(1, lt / 1.2) * np.clip((bar + 1.5 - lt) / 1.5, 0, 1)
    for f in ch: music[m] += (np.sin(2 * np.pi * f * tt[m]) * 0.5 + np.sin(2 * np.pi * f * 2.003 * tt[m]) * 0.12) * env * 0.05
    # soft pluck
    for j, f in enumerate([ch[2] * 2, ch[1] * 2, ch[0] * 2]):
        pa = a + j * 1.5; mm = (tt >= pa) & (tt < pa + 2.5); pl = tt[mm] - pa
        music[mm] += np.sin(2 * np.pi * f * tt[mm]) * np.exp(-pl * 2.5) * 0.035
music = np.convolve(music, np.ones(8) / 8, 'same')
vEnv = np.convolve((np.abs(voice) > 0.02).astype(np.float32), np.ones(int(0.4 * SR)) / (0.4 * SR), 'same')
duck = 1 - 0.55 * np.clip(vEnv * 3, 0, 1)
for _, at, dur, *__ in [(0, REAL, 3.2)]: duck[int(at * SR):int((at + dur) * SR)] *= 0.25
fade_end = np.clip((TOTAL - tt) / 2.5, 0, 1)
out = (voice + mix + music * duck * fade_end)
out = out / max(1e-6, np.abs(out).max()) * 0.89
sf.write(f'{OUT}/audio.wav', out, SR)

# ---------------- pass 2: motion overlays ----------------
movs = {'intro': f'{MOT}/intro_16x9.mov', 'shutter': f'{MOT}/shutter_16x9.mov', 'endcard': f'{MOT}/endcard_16x9.mov',
        'ch1': f'{WK}/motion/ch_{LANG}1.mov', 'ch2': f'{WK}/motion/ch_{LANG}2.mov', 'ch3': f'{WK}/motion/ch_{LANG}3.mov'}
args = ['ffmpeg', '-nostdin', '-v', 'error', '-y', '-i', f'{OUT}/base.mp4', '-i', f'{OUT}/audio.wav']
fc = []; last = '0:v'; amix = ['[1:a]']
for k, (name, at) in enumerate(motion):
    args += ['-itsoffset', f'{at:.3f}', '-i', movs[name]]; idx = k + 2
    fc.append(f'[{last}][{idx}:v]overlay=eof_action=pass:format=auto[v{k}]'); last = f'v{k}'
    fc.append(f'[{idx}:a]adelay={int(at*1000)}|{int(at*1000)},volume=0.8[a{k}]'); amix.append(f'[a{k}]')
fc.append(''.join(amix) + f'amix=inputs={len(amix)}:normalize=0:duration=first[aout]')
args += ['-filter_complex', ';'.join(fc), '-map', f'[{last}]', '-map', '[aout]', '-c:v', 'libx264', '-preset', 'medium', '-crf', '18',
         '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '192k', '-t', f'{TOTAL:.3f}', '-movflags', '+faststart', f'{OUT}/final.mp4']
subprocess.run(args, check=True)
json.dump(dict(total=TOTAL, vo=vo_at, motion=motion), open(f'{OUT}/timeline.json', 'w'), indent=1)
print('done', OUT, file=sys.stderr)
