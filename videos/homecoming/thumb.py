from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageEnhance, ImageOps
import numpy as np
W, H = 1280, 720
FD = '/usr/share/fonts/opentype/inter/InterDisplay-Black.otf'
FM = '/usr/share/fonts/truetype/jetbrains-mono/JetBrainsMono-Bold.ttf'
RED = (232, 50, 43)
D = '/home/claude/work/thumb/'

def base(path, cx, cy, zoom, flip=False):
    im = Image.open(path).convert('RGB')
    if flip: im = ImageOps.mirror(im); cx = im.width - cx
    w, h = im.width / zoom, im.height / zoom
    x0 = max(0, min(im.width - w, cx - w / 2)); y0 = max(0, min(im.height - h, cy - h / 2))
    im = im.crop((int(x0), int(y0), int(x0 + w), int(y0 + h))).resize((W, H), Image.LANCZOS)
    im = im.filter(ImageFilter.UnsharpMask(3, 80, 2))
    im = ImageEnhance.Contrast(im).enhance(1.15); im = ImageEnhance.Color(im).enhance(1.2)
    # left darkening for text
    a = np.asarray(im).astype(np.float32); g = np.clip(1 - np.arange(W) / (W * 0.62), 0, 1) ** 1.2 * 0.72
    a = a * (1 - g[None, :, None]) + np.array((18, 16, 20)) * g[None, :, None]
    return Image.fromarray(a.astype(np.uint8)), (x0, y0, W / w)

def text_block(im, lines, x, y, light, dark, punch):
    d = ImageDraw.Draw(im)
    for s, size, is_punch in lines:
        f = ImageFont.truetype(FD, size)
        bb = d.textbbox((x, y), s, font=f)
        mask = Image.new('L', (W, H)); ImageDraw.Draw(mask).text((x, y), s, font=f, fill=255)
        # glow
        gl = Image.new('RGB', (W, H), punch if is_punch else light)
        im.paste(gl, (0, 0), mask.filter(ImageFilter.GaussianBlur(14)).point(lambda v: v * 0.55))
        d.text((x, y), s, font=f, fill=dark, stroke_width=10, stroke_fill=dark)
        top, bot = (punch, tuple(min(255, int(c * 1.0)) for c in punch)) if is_punch else ((255, 255, 250), light)
        grad = Image.new('RGB', (W, H)); ga = np.zeros((H, W, 3), np.float32)
        tt = np.clip((np.arange(H) - bb[1]) / max(1, bb[3] - bb[1]), 0, 1)[:, None, None]
        ga[:] = np.array(top) * (1 - tt) + np.array(bot) * tt
        im.paste(Image.fromarray(ga.astype(np.uint8)), (0, 0), mask)
        y = bb[3] + 14
    return y

def circle(im, cx, cy, r):
    d = ImageDraw.Draw(im)
    for k in range(3): d.ellipse((cx - r - k, cy - r * 0.8 - k, cx + r + k, cy + r * 0.8 + k), outline=RED, width=9)

def evidence(im, path, box, x, y, w, cap):
    ev = Image.open(path).convert('RGB').crop(box); ev = ev.resize((w, int(w * ev.height / ev.width)), Image.LANCZOS)
    d = ImageDraw.Draw(im); h = ev.height
    d.rectangle((x - 8, y - 8, x + w + 8, y + h + 46), fill=RED); im.paste(ev, (x, y))
    d.rectangle((x, y + h, x + w, y + h + 38), fill=(14, 15, 18)); d.text((x + 10, y + h + 7), cap, font=ImageFont.truetype(FM, 20), fill=(242, 237, 228))

def sticker(im, s, x, y, rot=-6):
    f = ImageFont.truetype(FD, 40); tw = int(f.getlength(s)) + 40
    st = Image.new('RGBA', (tw, 70), (0, 0, 0, 0)); d = ImageDraw.Draw(st)
    d.rounded_rectangle((0, 0, tw - 1, 69), 10, fill=RED + (255,)); d.text((20, 10), s, font=f, fill=(255, 255, 255))
    st = st.rotate(rot, expand=True, resample=Image.BICUBIC); im.paste(st, (x, y), st)

# graph evidence crop from rendered video still (made separately)
# V1: father, "THIS ISN'T A SMILE"
im, (x0, y0, s) = base(D + 'f_17.9.png', 411, 140, 1.9)
fx, fy = (479 - x0) * s, (139 - y0) * s
circle(im, fx, fy, 130)
text_block(im, [("THIS ISN'T", 118, False), ('A SMILE', 150, True)], 60, 150, (255, 214, 150), (60, 30, 18), (255, 196, 60))
sticker(im, 'MEASURED', 70, 50)
evidence(im, D + 'graph_father.png', (100, 230, 1240, 900), 60, 470, 330, 'EYES 1ST · SMILE +2.1 s')
im.save(D + 'thumb_A.png')

# V2: same girl, posed vs real (split)
L, _ = base(D + 'posed.png', 540, 200, 1.9)
R, _ = base(D + 'cry_175.5.png', 520, 170, 1.75)
im = Image.new('RGB', (W, H)); im.paste(Image.open(D + 'posed.png').convert('RGB').crop((380, 20, 700, 380)).resize((640, 720), Image.LANCZOS), (0, 0))
im.paste(Image.open(D + 'cry_175.5.png').convert('RGB').crop((370, 20, 690, 380)).resize((640, 720), Image.LANCZOS), (640, 0))
im = ImageEnhance.Contrast(im).enhance(1.12); d = ImageDraw.Draw(im); d.rectangle((636, 0, 644, H), fill=RED)
a = np.asarray(im).astype(np.float32); g = np.clip((np.arange(H) - 360) / 360, 0, 1)[:, None, None] * 0.75
im = Image.fromarray((a * (1 - g) + np.array((18, 16, 20)) * g).astype(np.uint8))
f = ImageFont.truetype(FD, 64)
for x, s, c in [(40, 'POSED', (242, 237, 228)), (680, 'REAL', (255, 196, 60))]:
    ImageDraw.Draw(im).text((x, 560), s, font=f, fill=c, stroke_width=8, stroke_fill=(40, 20, 14))
ImageDraw.Draw(im).text((40, 640), 'SAME GIRL · SAME DAY', font=ImageFont.truetype(FM, 30), fill=(242, 237, 228), stroke_width=4, stroke_fill=(14, 15, 18))
sticker(im, '?', 600, 40, 0)
im.save(D + 'thumb_B.png')

# V3: father, WATCH HIS EYES
im, (x0, y0, s) = base(D + 'f_17.9.png', 411, 140, 1.9)
fx, fy = (479 - x0) * s, (139 - y0) * s
text_block(im, [('WATCH', 120, False), ('HIS EYES', 140, True)], 60, 170, (255, 214, 150), (60, 30, 18), (255, 196, 60))
d = ImageDraw.Draw(im); ax, ay = 640, 300
d.line((ax, ay, fx - 120, fy + 20), fill=RED, width=16); d.polygon([(fx - 90, fy + 18), (fx - 135, fy - 10), (fx - 128, fy + 50)], fill=RED)
sticker(im, 'REAL REUNION', 70, 60)
im.save(D + 'thumb_C.png')
