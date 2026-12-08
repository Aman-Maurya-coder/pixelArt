"""
Dot-mosaic reel generator (starter).
Top panel : AI-generated scene rendered as a 216x228 dot grid, animated in Python
Bottom    : fake code editor typing + terminal + pixel robot
Needs     : pip install numpy opencv-python pillow ; ffmpeg on PATH
Assets    : put these in ./assets (only day.png is required)
  day.png      scene, daytime, NO train                (required)
  sunset.png   same scene, golden hour (img-to-img)    (optional, else auto warm grade)
  train.png    train sprite, transparent PNG           (optional)
  poles.png    white-on-black mask of things that sit IN FRONT of the train (optional)
  robot.png    pixel-art robot, transparent PNG        (optional)
"""
import os, re, subprocess, numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont

W, H, FPS, SECS = 720, 1280, 30, 15
GW, GH = 216, 228                      # dot grid
SCENE_H = round(W * GH / GW)           # 760 px
A = "assets"
rng = np.random.default_rng(7)

def load(name, mode="RGB"):
    p = os.path.join(A, name)
    return Image.open(p).convert(mode) if os.path.exists(p) else None

def fit(im, size, resample=Image.LANCZOS):
    return np.asarray(im.resize(size, resample))

day = load("day.png"); assert day is not None, "put assets/day.png first"
day = fit(day, (W, SCENE_H)).astype(np.float32)
sun_im = load("sunset.png")
if sun_im is not None:
    sunset = fit(sun_im, (W, SCENE_H)).astype(np.float32)
else:  # fallback: warm grade
    g = np.linspace(0, 1, SCENE_H, dtype=np.float32)[:, None, None]
    sunset = day * np.array([1.15, 0.85, 0.65]) + g * np.array([60, 25, -10])
    sunset = np.clip(sunset, 0, 255)
train = load("train.png", "RGBA"); poles = load("poles.png", "L")
TRAIN_W_FRAC = 0.7    # train length as a fraction of the screen width (try 0.7 - 1.3)
TRAIN_Y_FRAC = 0.89   # where the train's BOTTOM edge sits (0 = top of scene, 1 = bottom)
if train is not None:
    bbox = train.getchannel("A").getbbox()            # crop transparent padding
    if bbox: train = train.crop(bbox)
    tw = int(W * TRAIN_W_FRAC)
    train = train.resize((tw, max(1, int(train.height * tw / train.width))), Image.LANCZOS)
    train_rgb, train_a = train.convert("RGB"), train.getchannel("A")
    train_np = np.asarray(train_rgb).astype(np.float32)
BAND = slice(int(SCENE_H * 0.35), int(SCENE_H * 0.75))   # rows the train drives through
SUN_GAIN = sunset[BAND].mean(axis=(0, 1)) / day[BAND].mean(axis=(0, 1))
SUN_GAIN = 1 + (SUN_GAIN - 1) * 1.5      # warm tint strength (1.0 = exact, 2.0 = strong)
HAZE_DAY, HAZE_SUN = 0.10, 0.30          # how much background colour bleeds into the train
CONTRAST = 0.90                          # below 1 = softer train
robot = load("robot.png", "RGBA")
if poles is not None: poles = fit(poles, (W, SCENE_H)).astype(np.float32)[..., None] / 255

# ---- dot mosaic -----------------------------------------------------------
yy, xx = np.mgrid[0:SCENE_H, 0:W]
fx = (xx * GW / W) % 1.0; fy = (yy * GH / SCENE_H) % 1.0
d = np.maximum(abs(fx - .5), abs(fy - .5))
DOT = np.clip((0.43 - d) / 0.08, 0, 1)[..., None]       # soft-edged square dot
GAP = np.array([18, 22, 28], np.float32)                  # colour between dots

def mosaic(img):
    small = cv2.resize(img, (GW, GH), interpolation=cv2.INTER_AREA)
    big = cv2.resize(small, (W, SCENE_H), interpolation=cv2.INTER_NEAREST)
    return big * DOT + GAP * (1 - DOT)

# ---- animation helpers ----------------------------------------------------
def smooth(x): x = np.clip(x, 0, 1); return x * x * (3 - 2 * x)

def sunset_amount(t):       # day -> golden hour (5-11s), hold, back to day (14-20s)
    return smooth((t - 5) / 6) * (1 - smooth((t - 14) / 6))

petals = [dict(x=rng.uniform(0, W), y=rng.uniform(0, SCENE_H), v=rng.uniform(15, 45),
               s=rng.uniform(.6, 1.6), ph=rng.uniform(0, 6.28)) for _ in range(60)]

def scene_frame(t):
    a = sunset_amount(t)
    img = day * (1 - a) + sunset * a
    if train is not None and 7.0 < t < 14.0:           # train crosses left -> right
        x = int(-train.width + (t - 7.0) / 7.0 * (W + train.width))
        y = int(SCENE_H * TRAIN_Y_FRAC - train.height)
        layer = Image.fromarray(img.astype(np.uint8))
        tr = train_np * (1 + (SUN_GAIN - 1) * a)                      # warm up as the sky warms
        haze = HAZE_DAY + (HAZE_SUN - HAZE_DAY) * a
        tr = tr * (1 - haze) + img[BAND].mean(axis=(0, 1)) * haze    # blend toward background colour
        tr = (tr - 128) * CONTRAST + 128                             # lower contrast
        layer.paste(Image.fromarray(np.clip(tr, 0, 255).astype(np.uint8)), (x, y), train_a)
        comp = np.asarray(layer).astype(np.float32)
        if poles is not None: comp = comp * (1 - poles) + img * poles   # poles in front
        img = comp
    # out = mosaic(img)
    out = img
    for p in petals:                                    # drifting sakura petals
        px = (p["x"] + 25 * np.sin(t * 1.3 + p["ph"]) + t * 12) % W
        py = (p["y"] + t * p["v"]) % SCENE_H
        cv2.circle(out, (int(px), int(py)), int(2 * p["s"]), (255, 225, 235), -1)
    return out

# ---- code editor ----------------------------------------------------------
CODE = ["def sakura_crossing(img, t, gold):",
        '    """sea, train, sakura & dust"""',
        "    img = sky_and_sunset(img, t, gold)",
        "    img = ocean_and_surf(img, t, gold)",
        "    img = pass_train(img, t, gold)",
        "    return sakura_and_glow(img, t, gold)"]
FONT = next((ImageFont.truetype(p, 19) for p in
    ["/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
     "/System/Library/Fonts/Menlo.ttc", "C:/Windows/Fonts/consola.ttf"] if os.path.exists(p)),
    ImageFont.load_default())
CW = FONT.getlength("M")
KW = re.compile(r"\b(def|return)\b"); FN = re.compile(r"(\w+)(?=\()")
EDIT_H = H - SCENE_H

def draw_line(d, x, y, s, col_default=(205, 214, 224)):
    d.text((x, y), s, font=FONT, fill=col_default)
    for m in FN.finditer(s): d.text((x + m.start() * CW, y), m.group(), font=FONT, fill=(110, 170, 255))
    for m in KW.finditer(s): d.text((x + m.start() * CW, y), m.group(), font=FONT, fill=(200, 140, 230))

def editor_frame(t, f):
    im = Image.new("RGB", (W, EDIT_H), (10, 13, 18)); d = ImageDraw.Draw(im)
    d.rectangle([0, 0, W, 34], fill=(14, 20, 28))
    d.text((12, 8), "sakura_crossing.py", font=FONT, fill=(220, 225, 235))
    d.ellipse([W - 250, 14, W - 242, 22], fill=(80, 220, 140))
    d.text((W - 232, 8), f"running · {FPS} fps", font=FONT, fill=(170, 180, 195))
    chars = int(t * 14)                                 # typing speed
    total = 0
    for i, line in enumerate(CODE):
        shown = line[:max(0, chars - total)]; total += len(line) + 1
        y = 50 + i * 28
        d.text((12, y), str(1276 + i), font=FONT, fill=(90, 100, 115))
        draw_line(d, 70, y, shown)
        if len(shown) < len(line) or i == len(CODE) - 1:
            if shown != "" and (f // 15) % 2 == 0 and len(shown) <= len(line):
                if len(shown) < len(line) or chars - total + len(line) + 1 < 9999:
                    d.rectangle([70 + len(shown) * CW, y, 72 + len(shown) * CW, y + 22], fill=(220, 225, 235))
        if len(shown) < len(line): break
    d.line([0, 250, W, 250], fill=(30, 38, 48))
    d.text((16, 262), "TERMINAL", font=FONT, fill=(110, 120, 135))
    d.text((16, 296), "$ python sakura_crossing.py", font=FONT, fill=(215, 220, 230))
    d.text((16, 324), f"drawing {GW}x{GH} dots at {FPS} fps", font=FONT, fill=(150, 160, 175))
    if robot is not None:
        r = robot.resize((120, int(120 * robot.height / robot.width)))
        im.paste(r, (W - 200, int(60 + 6 * np.sin(t * 4))), r)
    return np.asarray(im).astype(np.float32)

# ---- render ---------------------------------------------------------------
os.makedirs("out", exist_ok=True)
ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
    "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
    "-crf", "18", "out/silent.mp4"], stdin=subprocess.PIPE)
for f in range(FPS * SECS):
    t = f / FPS
    frame = np.vstack([scene_frame(t), editor_frame(t, f)])
    ff.stdin.write(np.clip(frame, 0, 255).astype(np.uint8).tobytes())
ff.stdin.close(); ff.wait()
print("done -> out/silent.mp4   (add music: ffmpeg -i out/silent.mp4 -i music.mp3 -shortest -c:v copy -c:a aac out/final.mp4)")