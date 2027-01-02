"""
person_cutout.py  (portable version - onnxruntime only, no PyTorch)
-------------------------------------------------------------------
Watches a big folder tree using instant OS change notifications (no scanning of
the existing files, so it is fast even on 12 TB). For every NEW image:
  * one person in it          -> cut him out, white background, crop around him,
    and replace the image in the SAME path.
  * several people            -> the CLOSEST and CLEAREST one is cut out (see pick_main_person).
  * no person but a FACE      -> (ID card, badge, photographed printed photo) the main face's
                                 head-and-shoulders is cut out at its ORIGINAL pixel size (no resizing)
                                 and centred on a white SQUARE canvas.
  * nothing                   -> image is left untouched.
The original is copied to a backup folder first.

Needs the folder  models/  (yolov8n.onnx + u2net_human_seg.onnx) next to the program.

Usage:
    PersonCutout.exe "Z:\\BigFolder" --backup "D:\\cutout_backup"
    (or just double-click it and answer the two questions)
"""
import argparse
import logging
import os
import queue
import shutil
import sqlite3
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps, UnidentifiedImageError
from watchdog.events import FileSystemEventHandler
from watchdog.observers import Observer

EXTS = {".jpg", ".jpeg", ".png", ".webp"}
MIN_PERSON_AREA = 0.01      # a person smaller than 1% of the image is not counted
PERSON_CONF = 0.5
NMS_IOU = 0.5
SEG_SIZE = 320              # input size of u2net
CROP_MARGIN = 0.15          # margin around the detected person before segmentation
MASK_LOW, MASK_HIGH = 90, 190   # mask levels (higher LOW = more aggressive background removal)
W_AREA, W_SHARP, W_CONF = 0.50, 0.35, 0.15   # how the main person is chosen when there are several
OVERLAP_KEEP = 0.25          # another person overlapping the chosen one by more than 25% of his own box is kept
CLIP_PAD = 0.04             # when several people: keep the mask only inside the chosen person box (+4%)
PAD_RATIO = 0.05            # white margin around the person after cropping
FACE_FALLBACK = True        # no person found -> look for a FACE (ID cards, badges, photographed printed photos)
FACE_CONF = 0.45
FACE_MIN_SIDE = 0.008       # a face narrower than 0.8% of the image's longer side is ignored
SQUARE_OUTPUT = "cards"     # white SQUARE canvas: "cards" = ID cards/badges/printed photos (found by face), "all" = every image, "off" = none
MIN_MASK_FRACTION = 0.05    # the cut-out must cover at least 5% of the person box, otherwise the image is left untouched
SHOULDER_CROP = True        # normal photos of people: keep only head + shoulders (ID cards / printed photos are NOT affected)
SHOULDER_SIDE = 2.0         # half-width of the kept area = 2.0 x face width (around the face centre)
SHOULDER_DOWN = 1.7         # kept below the chin = 1.7 x face height (neck + shoulders + a bit of chest)
SHOULDER_FALLBACK = 0.32    # no face found (back view, mask...): keep the top 32% of the person box
FACE_TILING = True          # big photo with tiny faces (small card in a wide shot): also search it tile by tile (slower)
FACE_TILE = 800
TMP_PREFIX = ".~cutout_"
# folders that are never touched, wherever they appear in the path
EXCLUDE_PARTS = {"windows", "program files", "program files (x86)", "programdata", "appdata",
                 "$recycle.bin", "system volume information", "cbstemp", "winsxs", ".git", "@eadir"}

log = logging.getLogger("cutout")


def app_dir():
    if getattr(sys, "frozen", False):
        return Path(sys.executable).parent
    return Path(__file__).resolve().parent


# --------------------------------------------------------------------------- DB
class DB:
    """Remembers processed files (stored locally, next to the program)."""

    def __init__(self, path):
        self.conn = sqlite3.connect(str(path), check_same_thread=False)
        self.lock = threading.Lock()
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS done (path TEXT PRIMARY KEY, mtime_ns INTEGER, size INTEGER, status TEXT)"
        )
        self.conn.commit()

    def is_done(self, path):
        try:
            st = os.stat(path)
        except OSError:
            return True
        with self.lock:
            row = self.conn.execute("SELECT mtime_ns, size FROM done WHERE path=?", (path,)).fetchone()
        return bool(row) and row[0] == st.st_mtime_ns and row[1] == st.st_size

    def mark(self, path, status):
        st = os.stat(path)
        with self.lock:
            self.conn.execute(
                "INSERT OR REPLACE INTO done VALUES (?,?,?,?)", (path, st.st_mtime_ns, st.st_size, status)
            )
            self.conn.commit()


# ------------------------------------------------------------------- the models
def nms(boxes, scores, iou_thr):
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        a_i = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        a_r = (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1])
        iou = inter / (a_i + a_r - inter + 1e-9)
        order = rest[iou < iou_thr]
    return keep


class Models:
    def __init__(self):
        mdir = app_dir() / "models"
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, min(4, os.cpu_count() or 2))
        prov = ["CPUExecutionProvider"]
        self.yolo = ort.InferenceSession(str(mdir / "yolov8n.onnx"), opts, providers=prov)
        self.seg = ort.InferenceSession(str(mdir / "u2net_human_seg.onnx"), opts, providers=prov)
        self.yolo_in = self.yolo.get_inputs()[0].name
        self.seg_in = self.seg.get_inputs()[0].name
        self.face = None
        fpath = next((q for q in (mdir / "yolov8n-face.onnx", mdir / "yolov8n-face-lindevs.onnx") if q.exists()), None)
        if FACE_FALLBACK and fpath:
            self.face = ort.InferenceSession(str(fpath), opts, providers=prov)
            self.face_in = self.face.get_inputs()[0].name
        elif FACE_FALLBACK:
            log.warning("Face model not found in models/ -> ID card / printed photo detection is OFF")

    def detect_people(self, img):
        """Returns people as (x1,y1,x2,y2,confidence) in ORIGINAL image pixels."""
        w, h = img.size
        r = min(640 / w, 640 / h)
        nw, nh = int(round(w * r)), int(round(h * r))
        ox, oy = (640 - nw) // 2, (640 - nh) // 2
        canvas = Image.new("RGB", (640, 640), (114, 114, 114))
        canvas.paste(img.resize((nw, nh), Image.BILINEAR), (ox, oy))
        x = (np.asarray(canvas, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None]

        out = self.yolo.run(None, {self.yolo_in: x})[0][0]      # (84, 8400)
        scores = out[4]                                         # class 0 = person
        keep = scores >= PERSON_CONF
        if not keep.any():
            return []
        b, s = out[:4, keep].T, scores[keep]
        xyxy = np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2,
                         b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], axis=1)
        result = []
        for i in nms(xyxy, s, NMS_IOU):
            x1, y1, x2, y2 = xyxy[i]
            if ((x2 - x1) * (y2 - y1)) / (nw * nh) < MIN_PERSON_AREA:
                continue
            result.append((max(0, (x1 - ox) / r), max(0, (y1 - oy) / r),
                           min(w, (x2 - ox) / r), min(h, (y2 - oy) / r), float(s[i])))
        return result

    def _faces_at(self, img, size, min_side):
        w, h = img.size
        r = min(size / w, size / h)
        nw, nh = int(round(w * r)), int(round(h * r))
        ox, oy = (size - nw) // 2, (size - nh) // 2
        canvas = Image.new("RGB", (size, size), (114, 114, 114))
        canvas.paste(img.resize((nw, nh), Image.BILINEAR), (ox, oy))
        x = (np.asarray(canvas, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None]
        out = self.face.run(None, {self.face_in: x})[0][0]        # (rows, anchors)
        scores = out[4]
        keep = scores >= FACE_CONF
        if not keep.any():
            return []
        b, sc = out[:4, keep].T, scores[keep]
        xyxy = np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2,
                         b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], axis=1)
        res = []
        for i in nms(xyxy, sc, NMS_IOU):
            x1, y1, x2, y2 = xyxy[i]
            fx1, fy1 = max(0.0, (x1 - ox) / r), max(0.0, (y1 - oy) / r)
            fx2, fy2 = min(float(w), (x2 - ox) / r), min(float(h), (y2 - oy) / r)
            if min(fx2 - fx1, fy2 - fy1) < min_side:
                continue
            res.append((fx1, fy1, fx2, fy2, float(sc[i])))
        return res

    def _faces_tiled(self, img, min_side):
        W, H = img.size
        t = FACE_TILE
        def starts(n):
            if n <= t:
                return [0]
            xs = list(range(0, n - t + 1, int(t * 0.8)))
            if xs[-1] + t < n:
                xs.append(n - t)
            return xs
        boxes, scores = [], []
        for y0 in starts(H):
            for x0 in starts(W):
                tile = img.crop((x0, y0, min(W, x0 + t), min(H, y0 + t)))
                for fx1, fy1, fx2, fy2, c in self._faces_at(tile, 640, min_side):
                    boxes.append([fx1 + x0, fy1 + y0, fx2 + x0, fy2 + y0]); scores.append(c)
        if not boxes:
            return []
        boxes, scores = np.array(boxes), np.array(scores)
        return [(*boxes[i].tolist(), float(scores[i])) for i in nms(boxes, scores, NMS_IOU)]

    def detect_faces(self, img):
        """Faces as (x1,y1,x2,y2,conf): normal pass, then a finer pass, then tiles for big images."""
        if self.face is None:
            return []
        W, H = img.size
        min_side = FACE_MIN_SIDE * max(W, H)
        res = self._faces_at(img, 640, min_side)
        if not res and max(W, H) > 1200:
            try:
                res = self._faces_at(img, 1280, min_side)
            except Exception:           # the model only accepts 640x640 -> keep going with tiles
                res = []
        if not res and FACE_TILING and max(W, H) > 1600:
            res = self._faces_tiled(img, min_side)
        return res

    def person_mask(self, img, box):
        """Segment the person inside `box` (+margin) -> full-size 'L' mask."""
        w, h = img.size
        x1, y1, x2, y2 = box
        mx, my = (x2 - x1) * CROP_MARGIN, (y2 - y1) * CROP_MARGIN
        cx1, cy1 = int(max(0, x1 - mx)), int(max(0, y1 - my))
        cx2, cy2 = int(min(w, x2 + mx)), int(min(h, y2 + my))
        crop = img.crop((cx1, cy1, cx2, cy2))
        cw, ch = crop.size

        # letterbox to a square so tall/narrow people are not squashed
        side = max(cw, ch)
        fill = tuple(int(v) for v in np.asarray(crop).reshape(-1, 3).mean(axis=0))
        sq = Image.new("RGB", (side, side), fill)
        px, py = (side - cw) // 2, (side - ch) // 2
        sq.paste(crop, (px, py))

        a = np.asarray(sq.resize((SEG_SIZE, SEG_SIZE), Image.LANCZOS), dtype=np.float32)
        a = a / max(float(a.max()), 1e-6)
        a = (a - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
        x = a.transpose(2, 0, 1)[None].astype(np.float32)
        pred = self.seg.run(None, {self.seg_in: x})[0][0, 0]
        pred = (pred - pred.min()) / (pred.max() - pred.min() + 1e-8)
        small = Image.fromarray((pred * 255).astype(np.uint8))
        sq_mask = small.resize((side, side), Image.LANCZOS)
        crop_mask = sq_mask.crop((px, py, px + cw, py + ch))
        # levels: drop faint leftovers of the background, keep soft edges
        lut = [int(min(255, max(0, (v - MASK_LOW) * 255.0 / (MASK_HIGH - MASK_LOW)))) for v in range(256)]
        crop_mask = crop_mask.point(lut)

        full = Image.new("L", img.size, 0)
        full.paste(crop_mask, (cx1, cy1))
        return full


def _sharpness(img, box):
    """Variance of the Laplacian inside the person box (higher = sharper)."""
    x1, y1, x2, y2 = (int(v) for v in box)
    crop = img.crop((x1, y1, max(x2, x1 + 2), max(y2, y1 + 2))).convert("L")
    crop.thumbnail((160, 160))                       # same scale for everybody
    a = np.asarray(crop, dtype=np.float32)
    if a.shape[0] < 3 or a.shape[1] < 3:
        return 0.0
    lap = -4 * a[1:-1, 1:-1] + a[:-2, 1:-1] + a[2:, 1:-1] + a[1:-1, :-2] + a[1:-1, 2:]
    return float(lap.var())


def grabcut_head_mask(img, face):
    """Fallback for faded / low-contrast printed portraits that the segmentation model cannot see.
    Needs OpenCV (optional). Returns a full-size 'L' mask of head + hair, or None."""
    try:
        import cv2
    except ImportError:
        return None
    W, H = img.size
    fx1, fy1, fx2, fy2 = face[:4]
    fw, fh = fx2 - fx1, fy2 - fy1
    cx = (fx1 + fx2) / 2
    rx1, ry1 = int(max(0, cx - fw * 1.6)), int(max(0, fy1 - fh * 0.7))
    rx2, ry2 = int(min(W, cx + fw * 1.6)), int(min(H, fy2 + fh * 1.6))
    mx = int(fw * 0.4)
    bx1, by1, bx2, by2 = max(0, rx1 - mx), max(0, ry1 - mx), min(W, rx2 + mx), min(H, ry2 + mx)
    crop = np.asarray(img.crop((bx1, by1, bx2, by2)).convert("RGB"))
    f = min(1.0, 700.0 / max(crop.shape[:2]))
    if f < 1.0:
        crop = cv2.resize(crop, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    crop = cv2.cvtColor(crop, cv2.COLOR_RGB2BGR)
    gm = np.full(crop.shape[:2], cv2.GC_BGD, np.uint8)
    gm[int((ry1 - by1) * f):int((ry2 - by1) * f), int((rx1 - bx1) * f):int((rx2 - bx1) * f)] = cv2.GC_PR_BGD
    c = (int((cx - bx1) * f), int(((fy1 + fy2) / 2 - by1) * f))
    cv2.ellipse(gm, c, (max(1, int(fw * 0.75 * f)), max(1, int(fh * 0.95 * f))), 0, 0, 360, cv2.GC_PR_FGD, -1)
    cv2.ellipse(gm, c, (max(1, int(fw * 0.35 * f)), max(1, int(fh * 0.45 * f))), 0, 0, 360, cv2.GC_FGD, -1)
    try:
        cv2.grabCut(crop, gm, None, np.zeros((1, 65)), np.zeros((1, 65)), 8, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return None
    fg = ((gm == cv2.GC_FGD) | (gm == cv2.GC_PR_FGD)).astype(np.float32)
    if f < 1.0:
        fg = cv2.resize(fg, (bx2 - bx1, by2 - by1), interpolation=cv2.INTER_LINEAR)
    b = (fg > 0.5).astype(np.uint8)
    k = max(3, int(fw * 0.08)) | 1                     # remove thin lines (card edges) and keep only the blob that holds the face
    b = cv2.morphologyEx(b, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    _, lab = cv2.connectedComponents(b)
    fy, fx = int((fy1 + fy2) / 2 - by1), int(cx - bx1)
    if not (0 <= fy < lab.shape[0] and 0 <= fx < lab.shape[1]) or lab[fy, fx] == 0:
        return None
    fg = (lab == lab[fy, fx]).astype(np.float32)
    if float(fg.sum()) < fw * fh:                      # smaller than the face itself -> failed
        return None
    fg = cv2.GaussianBlur(fg, (0, 0), 0.8)
    full = Image.new("L", (W, H), 0)
    full.paste(Image.fromarray((np.clip(fg, 0, 1) * 255).astype(np.uint8)), (bx1, by1))
    return full


def bust_from_face(face, W, H):
    """Head-and-shoulders box estimated from a face box (what a passport/ID portrait shows)."""
    x1, y1, x2, y2, c = face
    fw, fh = x2 - x1, y2 - y1
    cx = (x1 + x2) / 2
    return (max(0.0, cx - 1.7 * fw), max(0.0, y1 - 0.7 * fh),
            min(float(W), cx + 1.7 * fw), min(float(H), y2 + 2.2 * fh), c)


def pick_main_person(img, people):
    """Closest (biggest in frame) + clearest (sharpest, most confident) person."""
    W, H = img.size
    area = [((x2 - x1) * (y2 - y1)) / (W * H) for x1, y1, x2, y2, _ in people]
    sharp = [_sharpness(img, p[:4]) for p in people]
    conf = [p[4] for p in people]
    am, sm, cm = max(area) or 1, max(sharp) or 1, max(conf) or 1
    score = [W_AREA * a / am + W_SHARP * sh / sm + W_CONF * c / cm for a, sh, c in zip(area, sharp, conf)]
    return people[int(np.argmax(score))]


def isolate_target(mask, target, people):
    """Several people: keep the chosen person and erase the others.
    Someone who overlaps the chosen person a lot cannot be separated by this model,
    so he is kept as he is (cutting him with a straight line would look worse)."""
    tx1, ty1, tx2, ty2 = target[:4]
    keep = [(tx1, ty1, tx2, ty2)]
    erase = []
    for o in people:
        if o is target:
            continue
        ix = max(0, min(tx2, o[2]) - max(tx1, o[0]))
        iy = max(0, min(ty2, o[3]) - max(ty1, o[1]))
        o_area = max(1e-9, (o[2] - o[0]) * (o[3] - o[1]))
        (keep if ix * iy / o_area > OVERLAP_KEEP else erase).append(tuple(o[:4]))
    x1 = min(k[0] for k in keep); y1 = min(k[1] for k in keep)
    x2 = max(k[2] for k in keep); y2 = max(k[3] for k in keep)
    px, py = (x2 - x1) * CLIP_PAD, (y2 - y1) * CLIP_PAD
    W, H = mask.size
    region = (int(max(0, x1 - px)), int(max(0, y1 - py)), int(min(W, x2 + px)), int(min(H, y2 + py)))
    out = Image.new("L", mask.size, 0)
    out.paste(mask.crop(region), region[:2])
    tight = tuple(int(v) for v in (tx1, ty1, tx2, ty2))
    tight_mask = mask.crop(tight)
    for e in erase:
        out.paste(0, tuple(int(v) for v in e))
    out.paste(tight_mask, tight[:2])
    return out


def shoulder_clip(models, img, mask, target):
    """Keep only head + shoulders of the chosen person (mask outside the region is erased)."""
    W, H = img.size
    tx1, ty1, tx2, ty2 = [float(v) for v in target[:4]]
    bw, bh = tx2 - tx1, ty2 - ty1
    pad = 0.05
    cb = (int(max(0, tx1 - bw * pad)), int(max(0, ty1 - bh * pad)), int(min(W, tx2 + bw * pad)), int(min(H, ty2 + bh * pad)))
    faces = []
    try:
        for f in models.detect_faces(img.crop(cb)):
            fx, fy = (f[0] + f[2]) / 2 + cb[0], (f[1] + f[3]) / 2 + cb[1]
            if tx1 <= fx <= tx2 and ty1 <= fy <= ty2:
                faces.append((f[0] + cb[0], f[1] + cb[1], f[2] + cb[0], f[3] + cb[1], f[4]))
    except Exception:
        faces = []
    if faces:
        x1, y1, x2, y2, _ = max(faces, key=lambda f: (f[2] - f[0]) * (f[3] - f[1]))
        fw, fh = x2 - x1, y2 - y1
        cx = (x1 + x2) / 2
        box = (cx - SHOULDER_SIDE * fw, y1 - 1.0 * fh, cx + SHOULDER_SIDE * fw, y2 + SHOULDER_DOWN * fh)
    else:
        box = (tx1, ty1, tx2, ty1 + SHOULDER_FALLBACK * bh)
    region = (int(max(0, box[0])), int(max(0, box[1])), int(min(W, box[2])), int(min(H, box[3])))
    if region[2] <= region[0] or region[3] <= region[1]:
        return mask
    out = Image.new("L", mask.size, 0)
    out.paste(mask.crop(region), region[:2])
    return out


class Processor:
    def __init__(self, root, backup, db):
        self.root, self.backup, self.db = Path(root), Path(backup), db
        self.models = None

    @staticmethod
    def _inplace(out, path, ext, tmp):
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except OSError:
            pass
        import io
        buf = io.BytesIO()
        kw = {"quality": 95, "subsampling": 0} if ext in (".jpg", ".jpeg") else {"quality": 95} if ext == ".webp" else {}
        out.save(buf, {".jpg": "JPEG", ".jpeg": "JPEG", ".webp": "WEBP"}.get(ext, "PNG"), **kw)
        with open(path, "r+b") as f:
            f.seek(0)
            f.write(buf.getvalue())
            f.truncate()

    def process(self, path):
        if self.db.is_done(path):
            return
        if self.models is None:
            log.info("Loading models...")
            self.models = Models()

        ext = Path(path).suffix.lower()
        with Image.open(path) as im:
            img = ImageOps.exif_transpose(im).convert("RGB")

        people = self.models.detect_people(img)
        from_face = False
        main_face = None
        if not people and FACE_FALLBACK:
            faces = self.models.detect_faces(img)
            if faces:
                main_face = pick_main_person(img, faces) if len(faces) > 1 else faces[0]
                people = [bust_from_face(main_face, *img.size)]
                from_face = True
                log.info("No full person, but %d face(s) -> using the main face (ID card / printed photo): %s",
                         len(faces), path)
        if not people:
            log.info("SKIP (no person or face): %s", path)
            self.db.mark(path, "skipped_no_person")
            return

        target = pick_main_person(img, people) if len(people) > 1 else people[0]
        if len(people) > 1:
            log.info("%d people -> picked the closest/clearest: %s", len(people), path)

        mask = self.models.person_mask(img, target[:4])
        if len(people) > 1 or from_face:
            mask = isolate_target(mask, target, people)

        tx1, ty1, tx2, ty2 = target[:4]
        if int((np.asarray(mask) > 20).sum()) < MIN_MASK_FRACTION * max(1.0, (tx2 - tx1) * (ty2 - ty1)):
            gc = grabcut_head_mask(img, main_face) if from_face else None
            if gc is None:
                log.info("SKIP (could not separate the person - image left untouched): %s", path)
                self.db.mark(path, "skipped_bad_mask")
                return
            log.info("The model could not see the person; used the head fallback (GrabCut): %s", path)
            mask = gc

        if SHOULDER_CROP and not from_face:
            clipped = shoulder_clip(self.models, img, mask, target)
            if int((np.asarray(clipped) > 20).sum()) > 0:
                mask = clipped
        m = np.asarray(mask)
        ys, xs = np.where(m > 20)
        if len(xs) == 0:
            log.info("SKIP (empty mask): %s", path)
            self.db.mark(path, "skipped_empty_mask")
            return

        W, H = img.size
        padx = int((xs.max() - xs.min()) * PAD_RATIO) + 4
        pady = int((ys.max() - ys.min()) * PAD_RATIO) + 4
        box = (max(0, int(xs.min()) - padx), max(0, int(ys.min()) - pady),
               min(W, int(xs.max()) + padx + 1), min(H, int(ys.max()) + pady + 1))

        person, pmask = img.crop(box), mask.crop(box)
        out = Image.new("RGB", person.size, (255, 255, 255))
        out.paste(person, mask=pmask)
        if SQUARE_OUTPUT == "all" or (SQUARE_OUTPUT == "cards" and from_face):
            side = max(out.size)                      # the cut-out keeps its exact pixel size; only the canvas grows
            square = Image.new("RGB", (side, side), (255, 255, 255))
            square.paste(out, ((side - out.width) // 2, (side - out.height) // 2))
            out = square

        # 1) backup the original
        try:
            rel = Path(path).relative_to(self.root)
        except ValueError:
            rel = Path(Path(path).name)
        bpath = self.backup / rel
        bpath.parent.mkdir(parents=True, exist_ok=True)
        if not bpath.exists():
            shutil.copy2(path, bpath)

        # 2) temp file in same folder, then atomic replace
        def _save(target):
            if ext in (".jpg", ".jpeg"):
                out.save(target, "JPEG", quality=95, subsampling=0)
            elif ext == ".webp":
                out.save(target, "WEBP", quality=95)
            else:
                out.save(target, "PNG")

        tmp = str(Path(path).with_name(TMP_PREFIX + Path(path).name))
        try:
            _save(tmp)
            os.replace(tmp, path)
        except PermissionError:
            # We may not delete/overwrite the original. Preferred fallback: keep the original next to the new image
            # under a new name (name_.jpg) and give the edited image the original name.
            done_kept = False
            if os.path.exists(tmp):
                p0 = Path(path)
                kept = p0.with_name(p0.stem + "_" + p0.suffix)
                n = 1
                while kept.exists():
                    kept = p0.with_name(f"{p0.stem}_{n}{p0.suffix}")
                    n += 1
                try:
                    os.rename(path, kept)
                    try:
                        self.db.mark(str(kept), "original_kept")      # so it is never processed itself
                        os.rename(tmp, path)
                        done_kept = True
                        log.warning("Cannot delete the original here -> it was renamed to '%s' and the edited image "
                                    "took its name: %s", kept.name, path)
                    except OSError:
                        try:
                            os.rename(kept, path)                     # put everything back
                        except OSError:
                            log.error("Could not put the original back! It is saved as %s", kept)
                except OSError:
                    pass
            if not done_kept:
                log.warning("Cannot rename/delete either - overwriting in place (needs only 'modify'): %s", path)
                self._inplace(out, path, ext, tmp)

        self.db.mark(path, "done")
        log.info("DONE: %s", path)


# ======================================================================
#  FILES, ERRORS AND DIAGNOSTICS
# ======================================================================
RETRY_DELAYS = (10, 30, 60, 120, 300)     # seconds between attempts when a file is locked / network hiccups
NETWORK_WINERRORS = {53: "network path not found", 64: "network name no longer available",
                     67: "network name cannot be found", 59: "unexpected network error",
                     121: "semaphore timeout (network too slow / dropped)", 1219: "credentials conflict with an existing connection",
                     1231: "network location cannot be reached", 1225: "remote computer refused the connection",
                     1326: "wrong user name or password for the share"}


class Fatal(Exception):
    """A problem that stops the program. Always carries what / why / how to fix."""

    def __init__(self, what, cause, fix):
        super().__init__(what)
        self.what, self.cause, self.fix = what, cause, fix


def block(title, lines):
    bar = "=" * 70
    return "\n".join([bar, title] + ["  " + l for l in lines] + [bar])


def show_fatal(f):
    msg = block("PROGRAM STOPPED: " + f.what, [f"Cause: {f.cause}", f"Fix  : {f.fix}"])
    print("\n" + msg + "\n")
    try:
        log.error("PROGRAM STOPPED: %s | cause: %s | fix: %s", f.what, f.cause, f.fix)
    except Exception:
        pass


def explain(ex):
    """Plain-language cause for an exception."""
    we = getattr(ex, "winerror", None)
    en = getattr(ex, "errno", None)
    if we in NETWORK_WINERRORS:
        return f"The network location was lost: {NETWORK_WINERRORS[we]} (WinError {we}). Check the server / VPN / VM network."
    if isinstance(ex, PermissionError) or we in (5, 32, 33):
        return ("Access denied or the file is still open by another program (the capture device may still be "
                "writing it, or you have no WRITE permission on this share).")
    if isinstance(ex, FileNotFoundError):
        return "The file disappeared (deleted/moved by someone else) before it could be processed."
    if en == 28 or we == 112:
        return "The disk is FULL (backup disk or the share). Free some space."
    if en == 30:
        return "The share is READ-ONLY for this user. Ask for write permission, the program must replace images."
    if isinstance(ex, (Image.DecompressionBombError, UnidentifiedImageError)):
        return "The file is not a readable image (corrupted or still incomplete)."
    if isinstance(ex, MemoryError):
        return "Out of memory (image is huge). Close other programs or add RAM to the VM."
    if isinstance(ex, OSError):
        return f"System/IO error: {ex}"
    return f"Internal error ({type(ex).__name__}): {ex}"


def is_retryable(ex):
    if isinstance(ex, FileNotFoundError):
        return False
    if isinstance(ex, (PermissionError, TimeoutError)):
        return True
    if isinstance(ex, OSError):
        we, en = getattr(ex, "winerror", None), ex.errno
        return we in NETWORK_WINERRORS or we in (5, 32, 33) or en in (16, 5, 110, 104, 11)
    return False


def is_admin():
    try:
        import ctypes
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        return None


def pause():
    if sys.stdin and sys.stdin.isatty() and not os.environ.get("PC_NO_PAUSE"):
        try:
            input("\nPress Enter to close this window...")
        except (EOFError, KeyboardInterrupt):
            pass


def is_excluded(p):
    return any(part.lower() in EXCLUDE_PARTS for part in Path(p).parts)


def excluded_part(p):
    return next((part for part in Path(p).parts if part.lower() in EXCLUDE_PARTS), None)


def is_image(p):
    return Path(p).suffix.lower() in EXTS and not os.path.basename(p).startswith(TMP_PREFIX)


def wait_until_stable(path, timeout=300):
    """True when the size stopped changing and the file can be opened."""
    end, last = time.time() + timeout, -1
    while time.time() < end:
        try:
            size = os.path.getsize(path)
            if size == last and size > 0:
                with open(path, "rb"):
                    return True
            last = size
        except FileNotFoundError:
            raise
        except OSError:
            last = -1
        time.sleep(2)
    return False


def visible_drives():
    import string
    return [c + ":" for c in string.ascii_uppercase if os.path.exists(c + ":\\")]


def explain_missing_root(root):
    lines = [f"Path: {root}"]
    if os.name == "nt":
        d = os.path.splitdrive(root)[0]
        if d and not d.startswith("\\\\") and not os.path.exists(d + "\\"):
            lines.append(f"Drive {d} is NOT visible to this program. Drives that ARE visible: {', '.join(visible_drives()) or 'none'}")
            lines.append("Most common reasons:")
            lines.append(" 1) The program runs 'as Administrator'. Mapped network drives belong to your normal session -> close it and run it normally (NOT as admin).")
            lines.append(" 2) The network drive is disconnected (red X in This PC). Open it in Explorer once, then run again.")
            lines.append(" 3) Use the full network path instead of the letter, e.g. \\\\SERVER\\Share\\Folder")
        else:
            lines.append("The drive exists but the folder is missing or mistyped. Check spelling, and remove any trailing \\ or quote.")
    else:
        lines.append("The folder does not exist or you cannot enter it.")
    return lines


class Report:
    """Collects the check results, prints them and saves cutout_diagnostics.txt."""

    def __init__(self):
        self.lines, self.fails, self.warns = [], 0, 0

    def add(self, level, text):
        if level == "FAIL":
            self.fails += 1
        if level == "WARN":
            self.warns += 1
        line = f"[{level:<4}] {text}"
        self.lines.append(line)
        print(line, flush=True)

    def note(self, text):
        self.lines.append("       " + text)
        print("       " + text, flush=True)

    def save(self):
        try:
            p = app_dir() / "cutout_diagnostics.txt"
            p.write_text(time.strftime("%Y-%m-%d %H:%M:%S") + "\n" + "\n".join(self.lines) + "\n", encoding="utf-8")
            print(f"\n(Saved to {p})")
        except OSError:
            pass


class ProbeHandler(FileSystemEventHandler):
    def __init__(self, names):
        self.names, self.seen = names, set()

    def _hit(self, path):
        for n in self.names:
            if n in str(path):
                self.seen.add(n)

    def on_created(self, e):
        self._hit(e.src_path)

    def on_moved(self, e):
        self._hit(e.dest_path)

    def on_modified(self, e):
        self._hit(e.src_path)


def doctor(root, backup, load_models=True, test_notify=True):
    """Checks everything that can go wrong. Returns (report, notifications_work, clock_offset_seconds)."""
    r = Report()
    r.add("INFO", f"Python {sys.version.split()[0]} on {sys.platform}; program folder: {app_dir()}")
    adm = is_admin()
    if adm:
        r.add("WARN", "Running as ADMINISTRATOR. Mapped network drives (Z:) are usually invisible to an admin program. "
                      "If the folder is not found, run normally (not as admin).")
    r.add("INFO", f"Watched folder: {root}")
    r.add("INFO", f"Backup folder : {backup}")

    # --- root
    if not os.path.isdir(root):
        r.add("FAIL", "Watched folder not found / not reachable.")
        for l in explain_missing_root(root):
            r.note(l)
        return r, False, 0.0
    r.add("OK", "Watched folder exists.")
    if Path(root).parent == Path(root):
        r.add("FAIL", "This is a whole drive. Choose the big folder itself, not the drive root.")
        return r, False, 0.0
    ex = excluded_part(root)
    if ex:
        r.add("FAIL", f"The path contains the protected name '{ex}'. Paths containing {sorted(EXCLUDE_PARTS)} are refused on purpose.")
        r.note("Rename that folder or choose another one.")
        return r, False, 0.0
    if backup == root or root.startswith(backup.rstrip("\\/") + os.sep):
        r.add("FAIL", "The backup folder is the same as, or above, the watched folder.")
        return r, False, 0.0
    if backup.startswith(root.rstrip("\\/") + os.sep):
        r.add("WARN", "The backup folder is INSIDE the watched folder (it will be ignored, but a LOCAL disk is safer).")

    # --- listing speed
    t = time.time()
    try:
        with os.scandir(root) as it:
            n = sum(1 for _ in zip(range(200), it))
        r.add("OK", f"Can list the folder ({n}+ entries, {time.time() - t:.2f} s).")
        if time.time() - t > 5:
            r.add("WARN", "Listing is very slow - the network/server is slow. Polling will be slow; events are preferable.")
    except OSError as e:
        r.add("FAIL", f"Cannot list the folder: {explain(e)}")
        return r, False, 0.0

    # --- write probe + clock offset
    tag = f"{os.getpid()}_{int(time.time())}"
    probe = os.path.join(root, f"{TMP_PREFIX}probe_{tag}.tmp")
    sub = os.path.join(root, f"{TMP_PREFIX}probedir_{tag}")
    offset, can_write = 0.0, False
    names = [f"probe_{tag}", f"probedir_{tag}"]
    ph = ProbeHandler(names)
    obs = None
    notif_note = None
    try:
        if not test_notify:
            raise RuntimeError("skipped")
        obs = Observer()
        obs.schedule(ph, root, recursive=True)
        obs.start()
        time.sleep(1.0)
    except Exception as e:
        obs = None
        notif_note = f"{type(e).__name__}: {e}"
    try:
        before = time.time()
        with open(probe, "wb") as f:
            f.write(b"x")
        can_write = True
        mt = os.stat(probe).st_mtime
        offset = mt - (before + time.time()) / 2
        r.add("OK", "Can create files in the watched folder (needed to replace images).")
        if abs(offset) > 3:
            r.add("WARN", f"The server clock differs from this PC by {offset:+.0f} s. The program compensates automatically.")
        else:
            r.add("OK", f"Clock difference with the server is small ({offset:+.1f} s).")
            offset = 0.0
        os.mkdir(sub)
        with open(os.path.join(sub, "inner.tmp"), "wb") as f:
            f.write(b"x")
        try:
            p2 = probe + ".2"
            with open(p2, "wb") as f:
                f.write(b"y")
            os.replace(p2, probe)
            r.add("OK", "Can replace/delete files (images will be replaced safely).")
        except OSError as e:
            r.add("WARN", f"Cannot replace/delete files here ({explain(e)}). The program will overwrite images IN PLACE "
                          "(works with 'modify' permission only; temporary files may need manual cleanup).")
            try:
                os.remove(p2)
            except OSError:
                pass
    except OSError as e:
        r.add("FAIL", f"Cannot WRITE in the watched folder: {explain(e)}")
        r.note("The program must replace images, so it needs permission to create/delete files here "
               "(check the share's permissions for the Windows user running this program).")
    # --- notifications
    if obs:
        end = time.time() + 8
        while time.time() < end and len(ph.seen) < 2:
            time.sleep(0.25)
        try:
            obs.stop()
            obs.join(timeout=3)
        except Exception:
            pass
    notif = bool(obs) and len(ph.seen) >= 2 and can_write
    if can_write and not test_notify:
        r.add("OK", "Polling mode: change notifications are not used (nothing to test).")
    elif can_write:
        if notif:
            r.add("OK", "Change notifications work for changes made from THIS PC. Files written by OTHER devices (the capture "
                        "device) may still not be announced by the server, so a safety poll runs too.")
        elif obs and ph.seen:
            r.add("WARN", "Change notifications work only PARTLY (top folder yes, sub-folders no). Using polling as the main method.")
        elif obs:
            r.add("WARN", "The share does NOT deliver change notifications (typical for some servers / VM shared folders). "
                          "The program will use POLLING instead (checks every ~30 s, only listing folders that changed).")
        else:
            r.add("WARN", f"Could not start the notification watcher ({notif_note}). Polling will be used.")
    for p in (os.path.join(sub, "inner.tmp"), probe):
        try:
            os.remove(p)
        except OSError:
            pass
    try:
        os.rmdir(sub)
    except OSError:
        pass

    # --- backup
    try:
        os.makedirs(backup, exist_ok=True)
        tp = os.path.join(backup, f"{TMP_PREFIX}probe_{tag}.tmp")
        with open(tp, "wb") as f:
            f.write(b"x")
        os.remove(tp)
        free = shutil.disk_usage(backup).free / 2 ** 30
        r.add("OK", f"Backup folder is writable, {free:.1f} GB free.")
        if free < 5:
            r.add("WARN", "Less than 5 GB free on the backup disk.")
    except OSError as e:
        r.add("FAIL", f"Backup folder problem: {explain(e)}")
        r.note("Choose a folder you can write to, preferably on a local disk (e.g. D:\\cutout_backup).")

    # --- models
    if load_models:
        t = time.time()
        try:
            m = Models()
            r.add("OK", f"The 3 AI models loaded in {time.time() - t:.1f} s" + ("" if m.face else " (face model missing: ID-card mode off)"))
            if not m.face and FACE_FALLBACK:
                r.add("WARN", "models\\yolov8n-face-lindevs.onnx not found: ID cards / printed photos will not be handled.")
        except Exception as e:
            miss = [n for n in ("yolov8n.onnx", "u2net_human_seg.onnx") if not (app_dir() / "models" / n).exists()]
            if miss:
                r.add("FAIL", f"Model file(s) missing in the 'models' folder: {', '.join(miss)}")
                r.note("Run run_python.bat once (it downloads u2net_human_seg.onnx), or copy the file into models\\")
            else:
                r.add("FAIL", f"Could not load the models: {type(e).__name__}: {e}")
                r.note("If it mentions DLL / VCRUNTIME / MSVCP: install 'Microsoft Visual C++ Redistributable 2015-2022 (x64)'. "
                       "If the file is smaller than expected it is a broken download: delete it and run run_python.bat again.")
    return r, notif, offset


# ======================================================================
#  WATCHING
# ======================================================================
class Handler(FileSystemEventHandler):
    """Reacts ONLY to files/folders that appear (created or moved in).
    Edits of existing files are ignored on purpose: old images are never touched."""

    def __init__(self, enqueue, enqueue_dir, stats):
        self.enqueue, self.enqueue_dir, self.stats = enqueue, enqueue_dir, stats

    def _go(self, path, is_dir):
        self.stats["events"] += 1
        if is_dir:
            self.enqueue_dir(path)
        else:
            self.stats["ev_seen"][path] = time.time()
            self.enqueue(path, "event")

    def on_created(self, e):
        self._go(e.src_path, e.is_directory)

    def on_moved(self, e):
        self._go(e.dest_path, e.is_directory)


def scan_recent(root, since, enqueue, skip_dir=None, src="dir"):
    """Metadata-only walk of ONE (new) folder. Used when a folder is copied in."""
    stack = [str(root)]
    while stack:
        d = stack.pop()
        try:
            with os.scandir(d) as it:
                for e in it:
                    try:
                        if e.is_dir(follow_symlinks=False):
                            if skip_dir and os.path.abspath(e.path) == skip_dir:
                                continue
                            stack.append(e.path)
                        elif is_image(e.path):
                            st = e.stat()
                            if max(st.st_mtime, st.st_ctime) >= since:
                                enqueue(e.path, src)
                    except OSError:
                        pass
        except OSError:
            pass


class Poller:
    """Finds NEW images without notifications. Remembers every folder's modification time, so after the first
    full walk only folders that changed are listed (a leaf folder whose time did not change is skipped)."""

    def __init__(self, root, backup, enqueue, db, t0, stats, margin=15, threads=16):
        self.threads = threads
        self.root, self.backup, self.enqueue, self.db, self.stats = root, backup, enqueue, db, stats
        self.t0 = t0 - margin          # files created before this moment are OLD and never touched
        self.mt, self.leaf, self.cycles = {}, set(), 0

    def _list_one(self, d, full):
        """List ONE folder (runs in a worker thread). Returns (subfolders_to_visit, new_images, has_subfolders, skipped)
        or the OSError."""
        try:
            with os.scandir(d) as it:
                entries = list(it)
        except OSError as ex:
            return ex
        subs, files, has_sub, skipped = [], [], False, 0
        for e in entries:
            try:
                if e.is_dir(follow_symlinks=False):
                    has_sub = True
                    p = e.path
                    if is_excluded(p) or os.path.abspath(p) == self.backup or e.name.startswith(TMP_PREFIX):
                        continue
                    m = e.stat().st_mtime_ns
                    if not full and p in self.leaf and self.mt.get(p) == m:
                        skipped += 1
                        continue
                    subs.append((p, m))
                elif is_image(e.path):
                    st = e.stat()
                    birth = getattr(st, "st_birthtime", None) or st.st_ctime
                    if birth >= self.t0 and not self.db.is_done(e.path):
                        files.append(e.path)
            except OSError:
                pass
        return subs, files, has_sub, skipped

    def cycle(self, full=False):
        """One pass. Folders of the same depth are listed IN PARALLEL (network latency dominates, so this is much faster)."""
        self.cycles += 1
        first = self.cycles == 1
        t = time.time()
        level, dirs, skipped, found = [self.root], 0, 0, 0
        with ThreadPoolExecutor(max_workers=self.threads) as ex:
            while level:
                nxt = []
                for d, res in zip(level, ex.map(lambda x: self._list_one(x, full), level)):
                    if isinstance(res, OSError):
                        if d == self.root:
                            raise res
                        continue
                    subs, files, has_sub, sk = res
                    dirs += 1
                    skipped += sk
                    if first and dirs % 2000 == 0:
                        log.info("First walk of the folder tree: %d folders listed so far (%.0f s)...", dirs, time.time() - t)
                    for p, m in subs:
                        self.mt[p] = m
                        nxt.append(p)
                    if d != self.root:
                        (self.leaf.discard if has_sub else self.leaf.add)(d)
                    for f in files:
                        found += 1
                        self.enqueue(f, "poll")
                level = nxt
        self.stats["poll_cycles"] = self.cycles
        if first or found:
            log.info("Poll #%d: %d folders listed, %d skipped (unchanged), %d new image(s) found, %.1f s",
                     self.cycles, dirs, skipped, found, time.time() - t)
        return found


SETTINGS = "cutout_settings.json"


def load_settings():
    try:
        import json
        return json.loads((app_dir() / SETTINGS).read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_settings(d):
    try:
        import json
        cur = load_settings()
        cur.update(d)
        (app_dir() / SETTINGS).write_text(json.dumps(cur, indent=1), encoding="utf-8")
    except Exception:
        pass


def clean_path(s):
    s = (s or "").strip().strip('"').strip("'").strip()
    s = s.rstrip('"')                                  # C:\folder\"  typed inside quotes
    s = os.path.expandvars(os.path.expanduser(s))
    if len(s) > 3:
        s = s.rstrip("\\/")
    return s


def ask_path(label, last, example):
    while True:
        hint = f" [Enter = {last}]" if last else f" (e.g. {example})"
        try:
            s = clean_path(input(f"{label}{hint}: "))
        except EOFError:
            raise Fatal("no folder given", "The program has no keyboard input (started from a scheduler/service?).",
                        "Give the folders as arguments:  person_cutout.py \"Z:\\Folder\" --backup \"D:\\bk\"")
        if s:
            return s
        if last:
            return last
        print("   Nothing typed. Please type the folder path.")


# ======================================================================
#  MAIN
# ======================================================================
def run(argv=None, stop=None):
    stop = stop or threading.Event()
    ap = argparse.ArgumentParser(description="Cut out the main person from every NEW image in a folder tree.")
    ap.add_argument("root", nargs="?", help="the big folder to watch")
    ap.add_argument("--backup", help="where originals are saved before replacing (use a LOCAL disk)")
    ap.add_argument("--check", action="store_true", help="only run the diagnostics, write cutout_diagnostics.txt, and exit")
    ap.add_argument("--mode", choices=["auto", "events", "poll"], default="poll",
                    help="poll (default): look for new images every --poll-interval seconds, no notifications used; "
                         "events/auto: also use the server's change notifications")
    ap.add_argument("--poll-interval", type=int, default=15, help="seconds between polls in polling mode (default 15)")
    ap.add_argument("--threads", type=int, default=16, help="folders listed in parallel while polling (default 16)")
    ap.add_argument("--safety-poll", type=int, default=60,
                    help="in events mode also poll every N seconds to catch events the server never sent "
                         "(a NAS often notifies only for changes made by THIS PC); 0 = off (default 60)")
    ap.add_argument("--full-rescan-hours", type=float, default=12, help="full re-walk of the tree every N hours; 0 = never")
    ap.add_argument("--initial-scan", action="store_true", help="ALSO process images that already exist (default: only new ones)")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(app_dir() / "cutout.log", encoding="utf-8")])
    try:                                   # never crash on strange characters in Windows consoles
        sys.stdout.reconfigure(errors="replace")
        sys.stderr.reconfigure(errors="replace")
    except Exception:
        pass

    st = load_settings()
    if not args.root:
        args.root = ask_path("Folder to watch", st.get("root"), "Z:\\BigFolder  or  \\\\SERVER\\Share\\BigFolder")
    if not args.backup:
        args.backup = ask_path("Backup folder for originals (local disk)", st.get("backup"), "D:\\cutout_backup")
    root, backup = os.path.abspath(clean_path(args.root)), os.path.abspath(clean_path(args.backup))
    if args.root and not clean_path(args.root):
        raise Fatal("empty folder", "No folder path was given.", "Type the folder to watch.")

    report, notif, offset = doctor(root, backup, test_notify=(args.mode != "poll"))
    report.save()
    if report.fails:
        i = next(k for k, l in enumerate(report.lines) if l.startswith("[FAIL]"))
        notes = []
        for l in report.lines[i + 1:]:
            if l.startswith("       "):
                notes.append(l.strip())
            else:
                break
        raise Fatal("a required check failed", report.lines[i][7:],
                    "\n         ".join(notes) or "See cutout_diagnostics.txt")
    if args.check:
        print("\nCheck finished: " + ("all good." if not report.warns else f"{report.warns} warning(s) - read them above."))
        return
    save_settings({"root": root, "backup": backup})

    mode = args.mode
    if mode == "auto":
        mode = "events" if notif else "poll"
    elif mode == "events" and not notif:
        log.warning("You forced --mode events but the notification test FAILED: new images may never be detected.")
    log.info("Mode: %s", "instant notifications" + (f" + safety poll every {args.safety_poll}s" if args.safety_poll else "")
             if mode == "events" else f"polling every {args.poll_interval}s (only polling is used, no notifications)")

    db = DB(app_dir() / "cutout_state.sqlite")
    proc = Processor(root, backup, db)
    proc.models = Models()
    stats = {"events": 0, "ev_seen": {}, "poll_found": 0, "missed": 0, "done": 0, "errors": 0, "retries": 0,
             "poll_cycles": 0, "share_ok": True}
    q, pending, plock = queue.Queue(), set(), threading.Lock()
    attempts, gave_up = {}, {}

    def enqueue(p, src="event"):
        if not is_image(p) or is_excluded(p) or os.path.abspath(p).startswith(backup + os.sep):
            return
        if time.time() - gave_up.get(p, 0) < 3600:
            return
        if src == "poll":
            stats["poll_found"] += 1
            if mode == "events" and p not in stats["ev_seen"]:
                stats["missed"] += 1
                if stats["missed"] in (1, 5, 20):
                    log.warning("Polling found a new image that NO notification announced (%d so far): this share loses "
                                "events. Polling keeps working as a safety net.", stats["missed"])
        with plock:
            if p in pending:
                return
            pending.add(p)
        q.put(p)

    def schedule_retry(p, ex):
        n = attempts.get(p, 0)
        if n >= len(RETRY_DELAYS):
            attempts.pop(p, None)
            gave_up[p] = time.time()
            stats["errors"] += 1
            log.error("GAVE UP on %s | cause: %s", p, explain(ex))
            return
        attempts[p] = n + 1
        stats["retries"] += 1
        log.warning("Cannot process yet (%s) - retry %d/%d in %ds: %s", explain(ex), n + 1, len(RETRY_DELAYS), RETRY_DELAYS[n], p)
        tm = threading.Timer(RETRY_DELAYS[n], enqueue, (p, "retry"))
        tm.daemon = True
        tm.start()

    def worker():
        while not stop.is_set():
            try:
                p = q.get(timeout=1)
            except queue.Empty:
                continue
            try:
                if not wait_until_stable(p):
                    raise TimeoutError("file kept changing or stayed locked for 5 minutes")
                proc.process(p)
                attempts.pop(p, None)
                stats["done"] += 1
            except (UnidentifiedImageError, Image.DecompressionBombError):
                log.warning("Not a readable image (corrupted / incomplete), skipped: %s", p)
                try:
                    db.mark(p, "error_unreadable")
                except OSError:
                    pass
            except FileNotFoundError:
                log.info("File vanished before processing (deleted or moved): %s", p)
            except Exception as ex:
                if is_retryable(ex):
                    schedule_retry(p, ex)
                else:
                    stats["errors"] += 1
                    log.error("ERROR on %s | cause: %s", p, explain(ex))
                    if not isinstance(ex, OSError):
                        log.debug("traceback", exc_info=True)
                        log.exception("details")
            finally:
                with plock:
                    pending.discard(p)

    threading.Thread(target=worker, daemon=True).start()

    def enqueue_dir(d):
        """A whole folder appeared (copied/moved in): look inside THAT folder only."""
        if is_excluded(d) or os.path.abspath(d).startswith(backup + os.sep) or os.path.abspath(d) == backup:
            return
        threading.Thread(target=lambda: (time.sleep(2), scan_recent(d, 0, enqueue, backup)), daemon=True).start()

    t0 = 0 if args.initial_scan else time.time() + offset
    poller = Poller(root, backup, enqueue, db, t0, stats, threads=args.threads)

    # ---- notifications
    obs_box = {"obs": None}

    def start_observer():
        try:
            import watchdog.observers.winapi as _w
            _w.BUFFER_SIZE = 1024 * 1024
        except Exception:
            pass
        o = Observer()
        o.schedule(Handler(enqueue, enqueue_dir, stats), root, recursive=True)
        o.start()
        obs_box["obs"] = o

    if mode == "events":
        start_observer()

    # ---- polling thread
    poll_wake = threading.Event()

    def poll_loop():
        interval = args.poll_interval if mode == "poll" else args.safety_poll
        if not interval:
            return
        next_full = time.time() + args.full_rescan_hours * 3600 if args.full_rescan_hours else None
        while not stop.is_set():
            try:
                full = bool(next_full and time.time() >= next_full)
                if full:
                    next_full = time.time() + args.full_rescan_hours * 3600
                    log.info("Periodic full re-walk of the tree (safety net)...")
                poller.cycle(full=full)
            except OSError as ex:
                log.warning("Poll failed: %s", explain(ex))
            poll_wake.wait(interval)
            poll_wake.clear()

    threading.Thread(target=poll_loop, daemon=True).start()

    log.info("Watching %s  (backup: %s)  - press Ctrl+C to stop", root, backup)
    if not args.initial_scan:
        log.info("Only images created from now on are processed; existing ones are never touched.")

    # ---- supervisor + heartbeat (main thread)
    last_beat, outage_since = time.time(), None
    while not stop.is_set():
        stop.wait(5)
        if stop.is_set():
            break
        ok = True
        try:
            ok = os.path.isdir(root)
        except OSError:
            ok = False
        if ok != stats["share_ok"]:
            stats["share_ok"] = ok
            if not ok:
                outage_since = time.time()
                log.error("SHARE UNREACHABLE: %s - server down, network/VPN lost, or the VM lost its connection. Waiting for it to come back...", root)
            else:
                log.warning("Share is back after %.0f s. Re-checking for images that arrived meanwhile.", time.time() - (outage_since or time.time()))
                poll_wake.set()
                if mode == "poll":
                    pass
                else:
                    threading.Thread(target=lambda: poller.cycle(), daemon=True).start()
        if mode == "events" and ok:
            o = obs_box["obs"]
            if o is None or not o.is_alive():
                log.warning("The notification watcher stopped - restarting it.")
                try:
                    start_observer()
                except Exception as ex:
                    log.error("Could not restart notifications (%s). Switching to polling.", explain(ex))
                    mode = "poll"
                    threading.Thread(target=poll_loop, daemon=True).start()
        if time.time() - last_beat >= 300:
            last_beat = time.time()
            log.info("[alive] mode=%s share=%s events=%d poll_found=%d missed_by_events=%d done=%d retries=%d errors=%d queue=%d",
                     mode, "ok" if ok else "DOWN", stats["events"], stats["poll_found"], stats["missed"],
                     stats["done"], stats["retries"], stats["errors"], q.qsize())
            cut = time.time() - 3600
            for k in [k for k, v in stats["ev_seen"].items() if v < cut]:
                stats["ev_seen"].pop(k, None)
    # stopped from the window
    poll_wake.set()
    o = obs_box["obs"]
    if o is not None:
        try:
            o.stop()
        except Exception:
            pass
    log.info("Stopped.")


# ======================================================================
#  SIMPLE WINDOW (used when the program is started without arguments)
# ======================================================================
def hide_own_console():
    """When the exe was double-clicked, hide its black console window (the GUI has its own log box)."""
    try:
        import ctypes
        k = ctypes.windll.kernel32
        hwnd = k.GetConsoleWindow()
        procs = (ctypes.c_uint * 4)()
        if hwnd and k.GetConsoleProcessList(procs, 4) <= 1:      # only we use this console
            ctypes.windll.user32.ShowWindow(hwnd, 0)
    except Exception:
        pass


def gui():
    global SHOULDER_CROP, SQUARE_OUTPUT
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox

    os.environ["PC_NO_PAUSE"] = "1"
    hide_own_console()
    msgs = queue.Queue()

    class QHandler(logging.Handler):
        def emit(self, rec):
            try:
                msgs.put(self.format(rec))
            except Exception:
                pass

    class Writer:
        def write(self, t):
            for line in str(t).splitlines():
                if line.strip():
                    msgs.put(line)
            return len(t)

        def flush(self):
            pass

        def isatty(self):
            return False

    rl = logging.getLogger()
    rl.handlers.clear()
    rl.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(message)s")
    for h in (QHandler(), logging.FileHandler(app_dir() / "cutout.log", encoding="utf-8")):
        h.setFormatter(fmt)
        rl.addHandler(h)
    sys.stdout = sys.stderr = Writer()

    st = load_settings()
    w = tk.Tk()
    w.title("Person Cutout")
    w.minsize(820, 620)
    pad = {"padx": 8, "pady": 4}

    v_root = tk.StringVar(value=st.get("root", ""))
    v_bk = tk.StringVar(value=st.get("backup", ""))
    v_int = tk.IntVar(value=int(st.get("interval", 15)))
    v_shoulder = tk.BooleanVar(value=st.get("shoulder", True))
    sq_names = {"ID cards / printed photos only": "cards", "Every image": "all", "None": "off"}
    v_sq = tk.StringVar(value=next((k for k, v in sq_names.items() if v == st.get("square", "cards")), "ID cards / printed photos only"))
    v_init = tk.BooleanVar(value=False)
    v_full = tk.IntVar(value=int(st.get("full_hours", 12)))
    v_thr = tk.IntVar(value=int(st.get("threads", 16)))
    v_notif = tk.BooleanVar(value=st.get("notif", False))
    v_status = tk.StringVar(value="Stopped")

    f = ttk.Frame(w, padding=8)
    f.pack(fill="x")
    f.columnconfigure(1, weight=1)

    def row_path(r, label, var):
        ttk.Label(f, text=label).grid(row=r, column=0, sticky="w", **pad)
        ttk.Entry(f, textvariable=var).grid(row=r, column=1, sticky="ew", **pad)
        ttk.Button(f, text="Browse...", command=lambda: var.set(filedialog.askdirectory(initialdir=var.get() or None) or var.get())
                   ).grid(row=r, column=2, **pad)

    row_path(0, "Folder to watch (new images only):", v_root)
    row_path(1, "Backup folder (originals are copied here):", v_bk)
    ttk.Label(f, text="Look for new images every (seconds):").grid(row=2, column=0, sticky="w", **pad)
    ttk.Spinbox(f, from_=3, to=3600, textvariable=v_int, width=8).grid(row=2, column=1, sticky="w", **pad)

    o = ttk.LabelFrame(w, text="Options", padding=8)
    o.pack(fill="x", padx=8, pady=4)
    ttk.Checkbutton(o, text="Normal photos of people: keep only head and shoulders", variable=v_shoulder).grid(row=0, column=0, columnspan=3, sticky="w")
    ttk.Label(o, text="White SQUARE background for:").grid(row=1, column=0, sticky="w", pady=4)
    ttk.Combobox(o, textvariable=v_sq, values=list(sq_names), state="readonly", width=32).grid(row=1, column=1, sticky="w", padx=8)
    ttk.Label(o, text="Folders listed in parallel:").grid(row=2, column=0, sticky="w", pady=4)
    ttk.Spinbox(o, from_=1, to=64, textvariable=v_thr, width=8).grid(row=2, column=1, sticky="w", padx=8)
    ttk.Label(o, text="Full re-walk of the tree every (hours, 0 = never):").grid(row=3, column=0, sticky="w", pady=4)
    ttk.Spinbox(o, from_=0, to=168, textvariable=v_full, width=8).grid(row=3, column=1, sticky="w", padx=8)
    ttk.Checkbutton(o, text="Also use the server's change notifications (not recommended on a NAS)", variable=v_notif).grid(row=4, column=0, columnspan=3, sticky="w")
    ttk.Checkbutton(o, text="ALSO process images that already exist (changes ALL old images - test on a small folder first!)",
                    variable=v_init).grid(row=5, column=0, columnspan=3, sticky="w")

    bar = ttk.Frame(w, padding=(8, 4))
    bar.pack(fill="x")
    b_start = ttk.Button(bar, text="Start")
    b_stop = ttk.Button(bar, text="Stop", state="disabled")
    b_check = ttk.Button(bar, text="Check only")
    for b in (b_start, b_stop, b_check):
        b.pack(side="left", padx=4)
    ttk.Label(bar, textvariable=v_status, font=("Segoe UI", 10, "bold")).pack(side="right", padx=8)

    box = ttk.Frame(w, padding=(8, 0, 8, 8))
    box.pack(fill="both", expand=True)
    txt = tk.Text(box, height=18, wrap="word", state="disabled", font=("Consolas", 9), background="#111", foreground="#ddd")
    sb = ttk.Scrollbar(box, command=txt.yview)
    txt.configure(yscrollcommand=sb.set)
    sb.pack(side="right", fill="y")
    txt.pack(side="left", fill="both", expand=True)

    state = {"thread": None, "stop": None}

    def put(line):
        txt.configure(state="normal")
        txt.insert("end", line + "\n")
        if int(txt.index("end-1c").split(".")[0]) > 3000:
            txt.delete("1.0", "500.0")
        txt.see("end")
        txt.configure(state="disabled")

    def pump():
        try:
            for _ in range(200):
                put(msgs.get_nowait())
        except queue.Empty:
            pass
        t = state["thread"]
        if t is not None and not t.is_alive():
            state["thread"] = None
            b_start.configure(state="normal")
            b_check.configure(state="normal")
            b_stop.configure(state="disabled")
            v_status.set("Stopped")
        w.after(200, pump)

    def build_argv(check):
        root, bk = clean_path(v_root.get()), clean_path(v_bk.get())
        if not root or not bk:
            messagebox.showwarning("Person Cutout", "Please choose both the folder to watch and the backup folder.")
            return None
        try:
            iv, th, fh = int(v_int.get()), int(v_thr.get()), int(v_full.get())
        except (tk.TclError, ValueError):
            messagebox.showwarning("Person Cutout", "The numbers must be whole numbers.")
            return None
        if v_init.get() and not check and not messagebox.askyesno(
                "Person Cutout", "This will CHANGE EVERY existing image in the watched folder (originals go to the backup).\n\nContinue?"):
            return None
        global SHOULDER_CROP, SQUARE_OUTPUT
        SHOULDER_CROP, SQUARE_OUTPUT = bool(v_shoulder.get()), sq_names[v_sq.get()]
        save_settings({"root": root, "backup": bk, "interval": iv, "shoulder": bool(v_shoulder.get()), "square": SQUARE_OUTPUT,
                       "full_hours": fh, "threads": th, "notif": bool(v_notif.get())})
        a = [root, "--backup", bk, "--poll-interval", str(iv), "--threads", str(th), "--full-rescan-hours", str(fh),
             "--mode", "auto" if v_notif.get() else "poll"]
        if v_init.get() and not check:
            a.append("--initial-scan")
        if check:
            a.append("--check")
        return a

    def launch(check):
        argv = build_argv(check)
        if argv is None:
            return
        stop = threading.Event()
        state["stop"] = stop

        def target():
            try:
                run(argv, stop)
            except Fatal as fx:
                show_fatal(fx)
            except BaseException as ex:
                import traceback
                print(block("PROGRAM CRASHED", [f"Cause: {explain(ex)}"]))
                print(traceback.format_exc())

        t = threading.Thread(target=target, daemon=True)
        state["thread"] = t
        b_start.configure(state="disabled")
        b_check.configure(state="disabled")
        b_stop.configure(state="normal" if not check else "disabled")
        v_status.set("Checking..." if check else "Running - watching for new images")
        t.start()

    def do_stop():
        if state["stop"] is not None:
            state["stop"].set()
            v_status.set("Stopping...")
            b_stop.configure(state="disabled")

    def on_close():
        if state["thread"] is not None and not messagebox.askyesno("Person Cutout", "The program is running. Stop and close?"):
            return
        do_stop()
        w.destroy()

    b_start.configure(command=lambda: launch(False))
    b_check.configure(command=lambda: launch(True))
    b_stop.configure(command=do_stop)
    w.protocol("WM_DELETE_WINDOW", on_close)
    put("Choose the two folders, press Check only first (it tests permissions, the backup folder and the models), then Start.")
    pump()
    w.mainloop()


def main():
    try:
        if len(sys.argv) == 1 and os.environ.get("PC_NOGUI") != "1":
            try:
                import tkinter  # noqa: F401
            except Exception:
                tkinter = None
            if tkinter is not None:
                gui()
                return
        argv = [a for a in sys.argv[1:] if a != "--nogui"]
        run(argv)
        pause()
    except KeyboardInterrupt:
        print("\nStopped by you (Ctrl+C).")
        log.info("Program stopped by the user.")
    except Fatal as f:
        show_fatal(f)
        pause()
        sys.exit(1)
    except SystemExit:
        raise
    except BaseException as ex:
        import traceback
        tb = traceback.format_exc()
        print("\n" + block("PROGRAM CRASHED", [f"Cause: {explain(ex)}", "Technical details are saved in cutout.log and below:"]))
        print(tb)
        try:
            log.error("PROGRAM CRASHED: %s\n%s", explain(ex), tb)
        except Exception:
            pass
        pause()
        sys.exit(2)


if __name__ == "__main__":
    main()
