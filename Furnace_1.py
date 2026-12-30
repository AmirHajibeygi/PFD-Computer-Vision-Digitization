from __future__ import annotations
import os
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('MKL_NUM_THREADS','2')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import csv
import math
import re
from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np

INPUT_FOLDER = Path(r'C:\Users\User\Desktop\New folder (2)')

PFD_IMAGE = ''

ENABLE_EASYOCR = True
MAX_OCR_CROPS = 4
MAX_OCR_HEADER_CROPS = 2
OCR_MAX_IMAGE_SIDE = 1100
OCR_MIN_CONFIDENCE = 0.16
OCR_VERIFY_CONFIDENCE = 0.40
MIN_ACCEPT_GEOMETRY_SCORE = 0.58
MIN_NEAR_TAG_GAP_PX = 24.0
MAX_NEAR_TAG_GAP_PX = 65.0
NEAR_TAG_GAP_SHAPE_RATIO = 0.28
HEADER_TAG_Y_FRACTION = 0.085
MAX_WORK_WIDTH = 1500
MAX_WORK_HEIGHT = 1200
DRAWING_RIGHT = .78
DRAWING_BOTTOM = .75
GEOMETRY_MIN_CONFIDENCE = .40
LIKELY_THRESHOLD = .72
MAX_GEOMETRY_CANDIDATES = 25
OUTPUT_SUBFOLDER = 'Furnace_Quick_Check_Results'

@dataclass
class Geometry:
    box: tuple[int,int,int,int]
    confidence: float
    family: str
    evidence: str
    tag: str = ''
    matched_confidence: float = 0.0
    tag_distance: float = -1.0
    tag_source: str = ""
    verification: str = "REJECTED_NO_NEAR_TAG"

    @property
    def center(self):
        x1,y1,x2,y2 = self.box
        return (0.5*(x1+x2),0.5*(y1+y2))

def choose_one_pfd() -> Path:
    if PFD_IMAGE.strip():
        path = Path(PFD_IMAGE.strip().strip('"'))
        path = path if path.is_absolute() else INPUT_FOLDER / path
        if not path.is_file():
            raise FileNotFoundError(f'PFD image not found: {path}')
        return path
    if not INPUT_FOLDER.is_dir():
        raise FileNotFoundError(f'Folder does not exist: {INPUT_FOLDER}')
    from tkinter import Tk, filedialog
    window = Tk()
    window.withdraw()
    window.attributes('-topmost', True)
    try:
        chosen = filedialog.askopenfilename(
            parent=window, title='Choose exactly ONE PFD image',
            initialdir=str(INPUT_FOLDER),
            filetypes=[('Images','*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp'),
                       ('All files','*.*')])
    finally:
        window.destroy()
    if not chosen:
        raise SystemExit('Cancelled: no PFD selected.')
    return Path(chosen)

def read_image(path:Path) -> np.ndarray:
    bytes_=np.fromfile(str(path),dtype=np.uint8)
    image=cv2.imdecode(bytes_,cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f'Cannot read image: {path}')
    return image

def write_png(path:Path,image:np.ndarray):
    path.parent.mkdir(parents=True,exist_ok=True)
    okay,encoded=cv2.imencode('.png',image)
    if not okay:
        raise OSError(f'Cannot encode image: {path}')
    encoded.tofile(str(path))

def overlap_ratio(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    iw = max(0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    aa = max(1, (ax2 - ax1) * (ay2 - ay1))
    bb = max(1, (bx2 - bx1) * (by2 - by1))
    return inter / min(aa, bb)

def clipped_box(box, w, h):
    x1, y1, x2, y2 = box
    return (max(0, int(x1)), max(0, int(y1)),
            min(w, int(x2)), min(h, int(y2)))

def dark_ink(image):

    dark = (image.max(axis=2) < 190).astype(np.uint8) * 255
    return dark

def get_segments(ink, relaxed=False):
    h, w = ink.shape
    lmin = max(9, round(min(h, w) * (0.005 if relaxed else 0.008)))
    lines = cv2.HoughLinesP(ink, rho=1, theta=np.pi/180,
                            threshold=11 if relaxed else 15,
                            minLineLength=lmin, maxLineGap=9 if relaxed else 7)
    return [] if lines is None else [tuple(map(int, l[0])) for l in lines]

def pair_roof_segments(segs, image_shape):

    h, w = image_shape[:2]
    ascending, descending = [], []
    for x1, y1, x2, y2 in segs:
        if x1 > x2:
            x1, x2, y1, y2 = x2, x1, y2, y1
        dx, dy = x2 - x1, y2 - y1
        if dx < 11 or abs(dy) < 8 or not (0.20 < abs(dy / dx) < 2.8):
            continue
        length = math.hypot(dx, dy)
        if dy < 0:
            ascending.append(((x2, y2), (x1, y1), length))
        else:
            descending.append(((x1, y1), (x2, y2), length))

    roofs = []
    for lt, lb, llen in ascending:
        for rt, rb, rlen in descending:
            if rt[0] < lt[0] - 8:
                continue
            ht = (lb[1] - lt[1] + rb[1] - rt[1]) / 2
            if ht < 8:
                continue
            if abs(lt[1] - rt[1]) > max(9, ht * .35):
                continue
            if abs(lb[1] - rb[1]) > max(10, ht * .29):
                continue
            if rt[0] - lt[0] > max(llen, rlen) * 1.1:
                continue
            if min(llen, rlen) < max(llen, rlen) * .39:
                continue
            left, right = lb[0], rb[0]
            if right - left < 28 or right - left > 0.72 * w:
                continue
            ytop, yshoulder = min(lt[1], rt[1]), max(lb[1], rb[1])
            roofs.append((left, right, ytop, yshoulder,
                          (llen + rlen) / 2, max(0, rt[0] - lt[0])))
    return roofs

def vertical_support(vertical, x, y1, y2, band=5):
    h, w = vertical.shape
    xa, xb = max(0, x - band), min(w, x + band + 1)
    ya, yb = max(0, y1), min(h, y2)
    if xa >= xb or ya >= yb:
        return 0
    return int(np.count_nonzero(np.max(vertical[ya:yb, xa:xb], axis=1)))

def score_roof(roof, ink, vertical, horizontal, relaxed=False):
    h, w = ink.shape
    xl, xr, yt, ys, roof_len, top_gap = roof
    span = xr - xl
    if span < 28 or ys + 25 >= h:
        return None
    depth = min(h - ys - 1, int(span * 0.94 + 36))
    if depth < 20:
        return None
    vleft = vertical_support(vertical, xl, ys, ys + depth, band=max(3, span // 75))
    vright = vertical_support(vertical, xr, ys, ys + depth, band=max(3, span // 75))
    vscore = min(1., (vleft + vright) / max(20., span * .55))

    low = ys + max(15, round(.18 * span))

    wall_reach = max(vleft, vright)
    high = min(h, ys + depth, ys + round(1.18 * wall_reach) + 12)
    low = min(low, high)
    scores = []
    for y in range(low, high):
        xmin = max(0, xl - round(.08 * span))
        xmax = min(w, xr + round(.08 * span))
        if xmax <= xmin:
            continue
        amount = int(np.count_nonzero(horizontal[y, xmin:xmax]))
        frac = amount / max(1., span)
        if frac > .22:
            scores.append((y, frac))
    if scores:

        far_y = max(y for y, f in scores)
        best_bottom = max(f for y, f in scores if y >= far_y - 7)
    else:
        far_y = min(h - 1, ys + max(30, round(.45 * span)))
        best_bottom = 0.
    if not relaxed and (vleft < 12 or vright < 12):
        return None
    if vscore < (.24 if relaxed else .42):
        return None
    if (far_y - ys) < max(22, .19 * span):
        return None

    pad = max(3, round(.013 * span))
    top = max(0, yt - max(5, round(.10 * span)))

    bottom = min(h, far_y + 5,
                 ys + max(vleft, vright) + max(9, round(.03 * span)))
    bbox = clipped_box((xl - pad, top, xr + pad, bottom), w, h)
    s = .36 + .30 * min(1, vscore) + .23 * min(1, best_bottom) + .11 * min(1, roof_len / max(1, span * .45))
    if span > 220:
        kind = "multi-cell furnace / fired heater"
    else:
        kind = "single fired heater"
    return Geometry(bbox, min(0.98, s), kind,
                    f"roof+sidewalls; V={vleft}/{vright}; floor={best_bottom:.2f}")

def rectangular_candidates(ink, relaxed=False):

    H, W = ink.shape
    joined = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(joined, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    result = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if w < 34 or h < 32 or w > W * .45 or h > H * .65:
            continue
        aspect = w / max(1, h)
        if not .35 < aspect < 3.0:
            continue
        if len(contour) < 5:
            continue
        perimeter = cv2.arcLength(contour, True)
        poly = cv2.approxPolyDP(contour, 0.025 * perimeter, True)
        if not (4 <= len(poly) <= 12):
            continue
        region = ink[y:y+h, x:x+w]
        border_top = np.mean(region[:3, :] > 0)
        border_bottom = np.mean(region[-3:, :] > 0)
        border_left = np.mean(region[:, :3] > 0)
        border_right = np.mean(region[:, -3:] > 0)
        border = (border_top + border_bottom + border_left + border_right) / 4
        if border < (.26 if relaxed else .34):
            continue

        work = region[max(3,h//12):h-max(3,h//12), max(3,w//12):w-max(3,w//12)]
        segs = get_segments(work, True) if min(work.shape) > 10 else []
        inner_diags = sum(1 for a,b,c,d in segs if abs(c-a) > 9 and abs(d-b) > 9)
        inner_ink = np.mean(work > 0) if work.size else 0
        if inner_diags == 0 and not (.04 < inner_ink < .24):
            continue
        confidence = .24 + .30 * min(1., border) + .15 * min(1., inner_diags / 2) + .12 * min(1., inner_ink / .06)
        result.append(Geometry((x, y, x+w, y+h), min(.74,confidence),
                               "rectangular fired heater", f"rectangular; internal_diagonals={inner_diags}"))
    return result

def deduplicate_geometry(candidates):

    candidates.sort(key=lambda o: (o.confidence + .20 * math.log10(max(1.0,
        (o.box[2]-o.box[0]) * (o.box[3]-o.box[1]) / 1200.0))), reverse=True)
    final = []
    for g in candidates:
        if any(overlap_ratio(g.box, p.box) > .77 for p in final):
            continue
        final.append(g)
    return final

def extract_geometry(image, relaxed=False, region=None):
    H,W = image.shape[:2]
    if region is None:
        x1, y1, x2, y2 = (0, 0, int(W*DRAWING_RIGHT), int(H*DRAWING_BOTTOM))
    else:
        x1,y1,x2,y2 = clipped_box(region, W, H)
    if x2 - x1 < 40 or y2 - y1 < 45:
        return []
    cut = image[y1:y2, x1:x2]
    ink = dark_ink(cut)

    if region is None:
        ink[:max(4,int(.066*H)-y1)] = 0
    segs = get_segments(ink, relaxed=relaxed)
    vsize = max(11, round(.023 * min(cut.shape[:2])))
    hsize = max(11, round(.016 * min(cut.shape[:2])))
    vert = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((vsize,1),np.uint8))
    hor = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1,hsize),np.uint8))
    geometries = []
    for roof in pair_roof_segments(segs, cut.shape):
        obj = score_roof(roof, ink, vert, hor, relaxed=relaxed)
        if obj is not None and obj.confidence >= (.31 if relaxed else GEOMETRY_MIN_CONFIDENCE):
            geometries.append(obj)
    geometries.extend(rectangular_candidates(ink, relaxed=relaxed))
    for geo in geometries:
        bx = geo.box
        geo.box = (bx[0]+x1, bx[1]+y1, bx[2]+x1, bx[3]+y1)
    return deduplicate_geometry(geometries)

def likely_vertical_vessel_not_furnace(g: Geometry, image: np.ndarray) -> bool:

    if g.family == 'rectangular fired heater':
        return False
    x1,y1,x2,y2=g.box
    hh=y2-y1
    lo=max(0,y1-int(.70*hh)); hi=y1-10
    if hi-lo<25:
        return False
    ink=dark_ink(image[lo:hi,:])
    width=x2-x1
    side_w=max(20,min(30,int(.28*width)))
    def support(a,b):
        values=[]
        for x in range(max(2,a),min(ink.shape[1]-2,b),2):
            patch=ink[:,x-2:x+3]
            values.append(float(np.any(patch>0,axis=1).mean()))
        return max(values,default=0.)
    left=support(x1-5,x1+side_w)
    right=support(x2-side_w,x2+5)
    return left>.72 and right>.72

HEATER_TAG_RE = re.compile(
    r'(?<![A-Z0-9])(?:HTR|FH|FU|H)[- _:.]*\d[\d -]{3,7}'
    r'(?:\s*A\s*/\s*B|\s*[A-D])?(?![A-Z0-9])', re.I)

@dataclass
class TagHit:
    tag: str
    box: tuple[float,float,float,float]
    confidence: float
    source: str

    @property
    def center(self):
        x1,y1,x2,y2=self.box
        return ((x1+x2)/2.,(y1+y2)/2.)

def find_heater_tags(text:str) -> list[str]:
    text=str(text).upper().replace('—','-').replace('–','-')
    matches=[]
    for m in HEATER_TAG_RE.finditer(text):
        clean=re.sub(r'[- _:.]','',m.group().upper())
        clean=clean.replace(' ','')
        if clean not in matches:
            matches.append(clean)
    return matches

def distance_to_box(tag_box, equipment_box):

    tx1,ty1,tx2,ty2=tag_box
    x1,y1,x2,y2=equipment_box
    dx=max(x1-tx2,tx1-x2,0.)
    dy=max(y1-ty2,ty1-y2,0.)
    return math.hypot(dx,dy)

def create_ocr_windows(original, candidates, scale):

    H,W=original.shape[:2]
    choices=sorted(candidates,key=lambda g:g.confidence,reverse=True)

    chosen=[]
    for g in choices:
        if any(overlap_ratio(g.box,p.box)>.45 for p in chosen):
            continue
        chosen.append(g)
        if len(chosen)>=MAX_OCR_CROPS:
            break
    regions=[]
    for index,g in enumerate(chosen,1):
        x1,y1,x2,y2=[v/scale for v in g.box]
        span=max(x2-x1,y2-y1)
        pad=min(280,max(85,int(span*.50)))
        region=clipped_box((x1-pad,y1-pad,x2+pad,y2+pad),W,H)
        regions.append((f'near-candidate-{index}',region))

    header_choices=chosen[:MAX_OCR_HEADER_CROPS]
    header_h=min(H,max(85,int(H*.105)))
    for index,g in enumerate(header_choices,1):
        cx=g.center[0]/scale
        half_w=min(610,max(340,int((g.box[2]-g.box[0])/scale*.90)))
        regions.append((f'header-column-{index}',
                        clipped_box((cx-half_w,0,cx+half_w,header_h),W,H)))
    if not regions:

        regions=[('header-no-geometry',clipped_box(
            (0,0,int(W*DRAWING_RIGHT),header_h),W,H))]
    return regions

def local_words_with_pairs(ocr_results):

    words=[]
    for vertices,raw,prob in ocr_results:
        p=np.asarray(vertices,dtype=float)
        if p.shape != (4,2):
            continue
        box=(float(p[:,0].min()),float(p[:,1].min()),
             float(p[:,0].max()),float(p[:,1].max()))
        if not str(raw).strip():
            continue
        words.append((str(raw).strip(),box,float(prob)))
    parsed=[]
    for word,box,prob in words:
        for tag in find_heater_tags(word):
            parsed.append((tag,box,prob))

    for i,(word,box,prob) in enumerate(words):
        for next_word,next_box,next_prob in words:
            if next_box[0]<box[2]-2 or (word,box)==(next_word,next_box):
                continue
            height=max(8.,box[3]-box[1],next_box[3]-next_box[1])
            gap=next_box[0]-box[2]
            cy=(box[1]+box[3])/2
            ncy=(next_box[1]+next_box[3])/2
            if gap>max(14.,1.8*height) or abs(cy-ncy)>.72*height:
                continue
            combined=word+' '+next_word
            for tag in find_heater_tags(combined):
                merged=(min(box[0],next_box[0]),min(box[1],next_box[1]),
                        max(box[2],next_box[2]),max(box[3],next_box[3]))
                parsed.append((tag,merged,min(prob,next_prob)))
    return parsed

def scan_heater_tags(original, candidates, scale):

    try:
        import torch
        torch.set_num_threads(2)
        import easyocr
    except ImportError as exc:
        print('[OCR] EasyOCR unavailable:',exc)
        print('[OCR] Install with: pip install easyocr')
        return [],False
    try:
        reader=easyocr.Reader(['en'],gpu=False,verbose=False,
                              download_enabled=False)
    except Exception as exc:
        print('[OCR] OCR models unavailable or initialization failed:',exc)
        print('[OCR] Set ENABLE_EASYOCR=False to run geometry only.')
        return [],False

    windows=create_ocr_windows(original,candidates,scale)
    found=[]
    successful_regions=0
    for k,(source,(x1,y1,x2,y2)) in enumerate(windows,1):
        if x2-x1<25 or y2-y1<20:
            continue
        patch=original[y1:y2,x1:x2]
        shrink=min(1.,OCR_MAX_IMAGE_SIDE/max(patch.shape[:2]))
        if shrink<1:
            patch=cv2.resize(patch,(max(1,round(patch.shape[1]*shrink)),
                                         max(1,round(patch.shape[0]*shrink))),
                             interpolation=cv2.INTER_AREA)
        print(f'[OCR] Region {k}/{len(windows)}: {source} '
              f'({patch.shape[1]}x{patch.shape[0]})',flush=True)
        try:
            words=reader.readtext(patch,detail=1,paragraph=False,batch_size=1,
                                  workers=0,canvas_size=1280,mag_ratio=1.,
                                  decoder='greedy')
        except Exception as exc:
            print(f'[OCR] Failed on {source}: {exc}')
            continue
        successful_regions+=1
        for tag,box,confidence in local_words_with_pairs(words):
            if confidence<OCR_MIN_CONFIDENCE:
                continue

            a,b,c,d=box
            transformed=((x1+a/shrink)*scale,(y1+b/shrink)*scale,
                         (x1+c/shrink)*scale,(y1+d/shrink)*scale)
            found.append(TagHit(tag,transformed,round(confidence,3),source))

    dedup=[]
    for hit in sorted(found,key=lambda q:q.confidence,reverse=True):
        cx,cy=hit.center
        if any(q.tag==hit.tag and abs(cx-q.center[0])<18 and
               abs(cy-q.center[1])<13 for q in dedup):
            continue
        dedup.append(hit)
    return sorted(dedup,key=lambda q:(q.tag,q.center[1])),successful_regions>0

def max_tag_gap_for_geometry(g: Geometry) -> float:

    width = g.box[2] - g.box[0]
    height = g.box[3] - g.box[1]
    return min(MAX_NEAR_TAG_GAP_PX,
               max(MIN_NEAR_TAG_GAP_PX,
                   NEAR_TAG_GAP_SHAPE_RATIO * max(width, height)))

def verify_geometry_with_tags(candidates, tags, work_shape, ocr_attempted):

    H, W = work_shape[:2]
    header_cutoff = HEADER_TAG_Y_FRACTION * H
    for g in candidates:
        g.tag = ''
        g.matched_confidence = 0.0
        g.tag_distance = -1.0
        g.tag_source = ''
        g.verification = ('REJECTED_NO_NEAR_TAG' if ocr_attempted
                          else 'REJECTED_OCR_UNAVAILABLE')

    edges = []
    diagnostic_edges = []
    for gi, g in enumerate(candidates):
        max_gap = max_tag_gap_for_geometry(g)
        for ti, t in enumerate(tags):

            if t.center[1] < header_cutoff:
                continue
            gap = distance_to_box(t.box, g.box)
            if gap > max_gap:
                continue
            strength = 0.68 * (1 - gap / max(max_gap, 1)) + \
                       0.22 * t.confidence + 0.10 * g.confidence
            record = (-strength, gap, gi, ti)
            if (t.confidence >= OCR_VERIFY_CONFIDENCE
                    and g.confidence >= MIN_ACCEPT_GEOMETRY_SCORE):
                edges.append(record)
            else:
                diagnostic_edges.append(record)

    assigned_shapes = set()
    assigned_occurrences = set()
    assigned_tag_ids = set()

    for neg_strength, gap, gi, ti in sorted(edges):
        g, t = candidates[gi], tags[ti]
        if gi in assigned_shapes or ti in assigned_occurrences or t.tag in assigned_tag_ids:
            continue
        g.tag = t.tag
        g.matched_confidence = t.confidence
        g.tag_distance = round(float(gap), 1)
        g.tag_source = t.source
        g.verification = 'TAG_VERIFIED'
        assigned_shapes.add(gi)
        assigned_occurrences.add(ti)
        assigned_tag_ids.add(t.tag)

    for neg_strength, gap, gi, ti in sorted(diagnostic_edges):
        if gi in assigned_shapes:
            continue
        g, t = candidates[gi], tags[ti]
        if g.verification == 'REJECTED_NEAR_TAG_LOW_CONFIDENCE':
            continue
        g.tag = t.tag
        g.matched_confidence = t.confidence
        g.tag_distance = round(float(gap), 1)
        g.tag_source = t.source
        g.verification = 'REJECTED_NEAR_TAG_LOW_CONFIDENCE'

    return [t for i, t in enumerate(tags) if i not in assigned_occurrences]

def save_verified_results(pfd_path, original, candidates, tags, unmatched,
                          status, scale, ocr_attempted):
    folder = INPUT_FOLDER / OUTPUT_SUBFOLDER / pfd_path.stem
    folder.mkdir(parents=True, exist_ok=True)
    accepted_canvas = original.copy()
    review_canvas = original.copy()
    accepted_rows = []
    rejected_rows = []
    columns = ['index','family','geometry_score','verification','tag',
               'tag_confidence','distance_work_px','max_allowed_gap_work_px',
               'tag_source','x1','y1','x2','y2','evidence']

    for index, g in enumerate(candidates, 1):
        x1, y1, x2, y2 = g.box
        bb = (max(0, round(x1/scale)), max(0, round(y1/scale)),
              min(original.shape[1]-1, round(x2/scale)),
              min(original.shape[0]-1, round(y2/scale)))
        accepted = (g.verification == 'TAG_VERIFIED')
        color = (30, 155, 30) if accepted else (0, 165, 255)

        canvas = accepted_canvas if accepted else review_canvas
        cv2.rectangle(canvas, bb[:2], bb[2:], color, 2)
        label = f'{index} {g.family} {g.verification}'
        if g.tag:
            label += f' {g.tag}'
        cv2.putText(canvas, label, (bb[0], max(18, bb[1]-7)),
                    cv2.FONT_HERSHEY_SIMPLEX, .38, color, 1, cv2.LINE_AA)
        row = dict(index=index, family=g.family,
                   geometry_score=round(g.confidence,3),
                   verification=g.verification, tag=g.tag,
                   tag_confidence=g.matched_confidence,
                   distance_work_px=g.tag_distance,
                   max_allowed_gap_work_px=round(max_tag_gap_for_geometry(g),1),
                   tag_source=g.tag_source, x1=bb[0], y1=bb[1],
                   x2=bb[2], y2=bb[3], evidence=g.evidence)
        (accepted_rows if accepted else rejected_rows).append(row)

    png = folder/'furnace_check.png'
    write_png(png, accepted_canvas)
    write_png(folder/'rejected_geometry_review.png', review_canvas)

    for filename, rows in [('confirmed_furnaces.csv', accepted_rows),
                           ('rejected_geometry.csv', rejected_rows)]:
        with (folder/filename).open('w', newline='', encoding='utf-8-sig') as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)

    with (folder/'tags.csv').open('w', newline='', encoding='utf-8-sig') as f:
        wr = csv.writer(f)
        wr.writerow(['tag','x1','y1','x2','y2','confidence','source','local_or_header'])
        for t in tags:
            a,b,c,d = t.box
            where = ('HEADER' if t.center[1] <
                     HEADER_TAG_Y_FRACTION * original.shape[0] * scale
                     else 'LOCAL')
            wr.writerow([t.tag, round(a/scale),round(b/scale),
                         round(c/scale),round(d/scale),t.confidence,t.source,where])

    with (folder/'unmatched_tags.csv').open('w', newline='', encoding='utf-8-sig') as f:
        wr = csv.writer(f)
        wr.writerow(['tag','confidence','source','x','y'])
        for t in unmatched:
            cx,cy = t.center
            wr.writerow([t.tag,t.confidence,t.source,round(cx/scale),round(cy/scale)])

    (folder/'result.txt').write_text(
        f'PFD: {pfd_path}\nRESULT: {status}\n'
        f'Furnace detections with mandatory nearby tags: {len(accepted_rows)}\n'
        f'Rejected geometric candidates: {len(rejected_rows)}\n'
        f'OCR attempted successfully: {ocr_attempted}\n'
        f'Tag occurrences read: {len(tags)}\n'
        f'No tag verified = no accepted furnace detection; not proof of physical absence.\n',
        encoding='utf-8')
    return folder,png

def final_status(candidates, tags, ocr_attempted):
    if any(g.verification == 'TAG_VERIFIED' for g in candidates):
        return 'FURNACE DETECTED: GEOMETRY + MANDATORY NEARBY TAG'
    if not ocr_attempted:
        return 'NO ACCEPTED FURNACE: OCR UNAVAILABLE (INCONCLUSIVE)'
    return 'NO TAG-VERIFIED FURNACE DETECTED (NOT PROOF OF ABSENCE)'

def main():
    cv2.setNumThreads(2)
    path=choose_one_pfd()
    print('[PFD]',path,flush=True)
    original=read_image(path)
    h,w=original.shape[:2]
    scale=min(1.,MAX_WORK_WIDTH/w,MAX_WORK_HEIGHT/h)
    if scale<1:
        work=cv2.resize(original,(max(1,round(w*scale)),max(1,round(h*scale))),
                        interpolation=cv2.INTER_AREA)
    else:
        work=original
    print(f'[FAST GEOMETRY] {work.shape[1]}x{work.shape[0]}',flush=True)
    geom=extract_geometry(work)

    filtered=[g for g in geom if not likely_vertical_vessel_not_furnace(g,work)]
    print(f'[GEOMETRY] Found {len(filtered)} candidates; '
          f'filtered {len(geom)-len(filtered)} vessel-like shapes',flush=True)
    filtered=sorted(filtered,key=lambda g:g.confidence,reverse=True)[:MAX_GEOMETRY_CANDIDATES]
    tags,ocr_attempted=([],False)
    if ENABLE_EASYOCR:
        print('[OCR] Reading only bounded header/candidate crops ...',flush=True)
        tags,ocr_attempted=scan_heater_tags(original,filtered,scale)
    unmatched=verify_geometry_with_tags(filtered,tags,work.shape,ocr_attempted)
    result=final_status(filtered,tags,ocr_attempted)
    folder,png=save_verified_results(path,original,filtered,tags,unmatched,result,
                                      scale,ocr_attempted)
    print('\n===== SINGLE-PFD RESULT =====',flush=True)
    print(result,flush=True)
    print('Geometry candidates:',len(filtered))
    print('Recognized furnace-tag occurrences:',len(tags))
    print('Verified by nearby tags:',sum(g.verification=='TAG_VERIFIED' for g in filtered))
    print('Rejected shapes (not counted as furnaces):',sum(g.verification!='TAG_VERIFIED' for g in filtered))
    print('Unassigned OCR occurrences:',len(unmatched))
    print('Annotated PFD:',png)
    print('Confirmed CSV:',folder/'confirmed_furnaces.csv')
    print('Rejected geometry CSV:',folder/'rejected_geometry.csv')
    print('Rejected geometry image:',folder/'rejected_geometry_review.png')
    print('Tags CSV:',folder/'tags.csv')
    print('Unmatched tags CSV:',folder/'unmatched_tags.csv')

if __name__=='__main__':
    main()
