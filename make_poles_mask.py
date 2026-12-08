"""
Build assets/poles.png (white = in front of the train) with Segment Anything.

Setup (once):
  pip install torch torchvision opencv-python numpy
  pip install git+https://github.com/facebookresearch/segment-anything.git
  Download the vit_b checkpoint (smallest, fine on CPU) from the segment-anything
  GitHub README -> save as sam_vit_b_01ec64.pth next to this script.

Use:
  python make_poles_mask.py
  - LEFT click  = add this object (a pole, signal, gate arm, tree trunk...)
  - RIGHT click = tell SAM "not this" (fixes leaks into sky/background)
  - Press  n    = finish the current object and start the next one
  - Press  z    = undo last object
  - Press  s    = save poles.png and quit      (q = quit without saving)
Tip: only objects that overlap the train's path matter (the horizontal band
where the tram drives). Skip everything above/below it.
"""
import cv2, numpy as np
from segment_anything import sam_model_registry, SamPredictor

IMG, CKPT, OUT = "assets/day.png", "sam_vit_b_01ec64.pth", "assets/poles.png"
GROW_PX, FEATHER = 2, 3          # expand mask slightly, soften edge

bgr = cv2.imread(IMG); assert bgr is not None, f"missing {IMG}"
rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
H, W = rgb.shape[:2]
scale = min(1.0, 900 / max(H, W))                      # display scale only

sam = sam_model_registry["vit_b"](checkpoint=CKPT)     # add .to("cuda") if you have a GPU
pred = SamPredictor(sam); pred.set_image(rgb)

objects = []            # finished masks (bool HxW)
pts, lbl = [], []       # clicks for the current object
cur = None

def predict():
    global cur
    if not pts: cur = None; return
    m, s, _ = pred.predict(point_coords=np.array(pts), point_labels=np.array(lbl),
                           multimask_output=len(pts) == 1)
    cur = m[int(np.argmax(s))]

def on_mouse(ev, x, y, *_):
    if ev in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN):
        pts.append([x / scale, y / scale]); lbl.append(1 if ev == cv2.EVENT_LBUTTONDOWN else 0)
        predict()

def show():
    v = bgr.copy()
    done = np.zeros((H, W), bool)
    for m in objects: done |= m
    v[done] = (0.5 * v[done] + 0.5 * np.array([0, 255, 0])).astype(np.uint8)       # green = saved
    if cur is not None: v[cur] = (0.5 * v[cur] + 0.5 * np.array([0, 0, 255])).astype(np.uint8)  # red = current
    for (x, y), l in zip(pts, lbl):
        cv2.circle(v, (int(x), int(y)), 5, (0, 255, 255) if l else (255, 0, 255), -1)
    return cv2.resize(v, None, fx=scale, fy=scale)

cv2.namedWindow("SAM"); cv2.setMouseCallback("SAM", on_mouse)
while True:
    cv2.imshow("SAM", show()); k = cv2.waitKey(30) & 0xFF
    if k == ord("n") and cur is not None: objects.append(cur); pts.clear(); lbl.clear(); cur = None
    elif k == ord("z") and objects: objects.pop()
    elif k == ord("q"): break
    elif k == ord("s"):
        if cur is not None: objects.append(cur)
        mask = np.zeros((H, W), np.uint8)
        for m in objects: mask[m] = 255
        if GROW_PX: mask = cv2.dilate(mask, np.ones((2 * GROW_PX + 1,) * 2, np.uint8))
        if FEATHER: mask = cv2.GaussianBlur(mask, (0, 0), FEATHER)
        cv2.imwrite(OUT, mask); print("saved", OUT); break
cv2.destroyAllWindows()
