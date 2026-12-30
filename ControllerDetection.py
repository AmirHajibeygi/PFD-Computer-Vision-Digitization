from __future__ import annotations

import argparse
import PFD_Valve_1 as valve_detector
import csv
import json
import math
import re
import statistics
from collections import defaultdict, deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

DEFAULT_FOLDER = Path(r"C:\Users\User\Desktop\New folder (2)")
MAX_ANALYSIS_WIDTH = 2300
AUTO_EXCLUDE_BOTTOM_TABLE = False
MIN_RADIUS = 6
MAX_RADIUS = 23
HOUGH_ACCUMULATOR = 14
MIN_CIRCULAR_SUPPORT = 0.58
MAX_INNER_INK_FRACTION = 0.46
CIRCLE_MIN_CENTER_DISTANCE = 11
OCR_UPSCALE = 5
MIN_OCR_CONFIDENCE = 0.40

PROCESS_ROI = None

INSTRUMENT_EXACT = {
    'TC': ('temperature', 'controller'),
    'TDC': ('differential temperature', 'controller'),
    'LDC': ('differential level', 'controller'),
    'TDIC': ('differential temperature', 'indicating controller'),
    'LDIC': ('differential level', 'indicating controller'),
    'M': ('motor', 'motor terminal'),
    'HS': ('hand', 'switch'),
    'HC': ('hand', 'controller'),
    'HIC': ('hand', 'indicating controller'),
    'DC': ('density', 'controller'),
    'AI': ('analysis', 'indicator'),
    'AIT': ('analysis', 'indicating transmitter'),
    'AC': ('analysis', 'controller'),
    'PC': ('pressure', 'controller'),
    'FC': ('flow', 'controller'),
    'LC': ('level', 'controller'),
    'TIC': ('temperature', 'indicating controller'),
    'PIC': ('pressure', 'indicating controller'),
    'FIC': ('flow', 'indicating controller'),
    'LIC': ('level', 'indicating controller'),
    'TS': ('temperature', 'switch'),
    'PS': ('pressure', 'switch'),
    'FS': ('flow', 'switch'),
    'LS': ('level', 'switch'),
    'PDS': ('differential pressure', 'switch'),
    'PDC': ('differential pressure', 'controller'),
    'PDI': ('differential pressure', 'indicator'),
    'PDT': ('differential pressure', 'transmitter'),
    'TT': ('temperature', 'transmitter'),
    'PT': ('pressure', 'transmitter'),
    'FT': ('flow', 'transmitter'),
    'LT': ('level', 'transmitter'),
    'TI': ('temperature', 'indicator'),
    'PI': ('pressure', 'indicator'),
    'FI': ('flow', 'indicator'),
    'LI': ('level', 'indicator'),
    'TAL': ('temperature', 'low alarm'),
    'TAH': ('temperature', 'high alarm'),
    'PAL': ('pressure', 'low alarm'),
    'PAH': ('pressure', 'high alarm'),
}
FIRST_LETTER = {'T': 'temperature', 'P': 'pressure', 'F': 'flow',
                'L': 'level', 'A': 'analysis', 'D': 'density', 'S': 'speed',
                'V': 'vibration', 'H': 'hand', 'Z': 'position'}
EXCLUDED_BUBBLE_LABELS = {'N', 'A', 'B', 'C', 'FL', 'NNF', 'FV', 'MS'}

@dataclass
class Bubble:
    cx: float
    cy: float
    radius: float
    circle_score: float
    text: str = ''
    text_confidence: float = 0.0
    ocr_source: str = ''
    variable: str = ''
    function: str = ''
    status: str = 'REVIEW_UNREADABLE'
    bubble_id: str = ''
    signal_networks: list[str] = field(default_factory=list)
    signal_gaps_px: dict[str, int] = field(default_factory=dict)
    shape: str = 'circle'
    box: list[int] | None = None
    raw_ocr: list = field(default_factory=list)

def image_read(path: Path) -> np.ndarray:
    binary = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(binary, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f'Cannot read image: {path}')
    return img

def image_save(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()
    ok, data = cv2.imencode(suffix, img)
    if not ok:
        raise RuntimeError(f'Image encoding failed: {path}')
    data.tofile(str(path))

def image_norm(original: np.ndarray) -> tuple[np.ndarray, float]:
    height, width = original.shape[:2]
    factor = min(1., MAX_ANALYSIS_WIDTH / width)
    if factor == 1.:
        return original.copy(), factor
    resized = cv2.resize(original, (round(width*factor), round(height*factor)),
                         interpolation=cv2.INTER_AREA)
    return resized, factor

def region_bounds(shape: tuple[int, int]) -> tuple[int, int, int, int]:
    h, w = shape
    if PROCESS_ROI is None:
        return (0, 0, w, h)
    x1, y1, x2, y2 = PROCESS_ROI
    return (int(x1*w), int(y1*h), int(x2*w), int(y2*h))

def binary_ink(image: np.ndarray) -> np.ndarray:

    b, g, r = cv2.split(image)
    bg = image.copy()
    strong_red = ((r.astype('int16')-g.astype('int16') > 40) &
                  (r.astype('int16')-b.astype('int16') > 40) & (r > 120))
    bg[strong_red] = 255
    gray = cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY)
    return (gray < 195).astype(np.uint8)

def ring_quality(ink: np.ndarray, x: int, y: int, radius: int) -> tuple[float,float]:
    h, w = ink.shape
    angles = np.linspace(0., 2*math.pi, 160, endpoint=False)
    ring_scores = []
    for rad in (radius-3, radius-2, radius-1, radius, radius+1, radius+2, radius+3):
        xx = np.clip(np.rint(x + rad*np.cos(angles)).astype(int), 0, w-1)
        yy = np.clip(np.rint(y + rad*np.sin(angles)).astype(int), 0, h-1)
        ring_scores.append(ink[yy, xx])
    rad = radius
    if y-rad < 0 or x-rad < 0 or y+rad >= h or x+rad >= w:
        return 0., 1.0
    patch = ink[y-rad:y+rad+1, x-rad:x+rad+1]
    yy, xx = np.ogrid[-rad:rad+1, -rad:rad+1]
    body = xx*xx + yy*yy < (.70*rad)**2
    interior_fraction = float(np.mean(patch[body]))
    ring_array=np.array(ring_scores)
    best_radius=float(ring_array.mean(axis=1).max())
    angle_tolerant=float(ring_array.max(axis=0).mean())
    return (.55*best_radius+.45*angle_tolerant), interior_fraction

def detect_circles(work: np.ndarray) -> list[Bubble]:
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5,5), 0.9)
    ink = binary_ink(work)
    candidates = []
    for acc in (HOUGH_ACCUMULATOR, HOUGH_ACCUMULATOR+4, max(9,HOUGH_ACCUMULATOR-4)):
        found = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1.1,
                                 minDist=CIRCLE_MIN_CENTER_DISTANCE,
                                 param1=145, param2=acc,
                                 minRadius=MIN_RADIUS, maxRadius=MAX_RADIUS)
        if found is None:
            continue
        for xx, yy, rr in found[0]:
            x, y, r = int(round(xx)), int(round(yy)), int(round(rr))
            support, inner = ring_quality(ink, x, y, r)
            if support < MIN_CIRCULAR_SUPPORT or inner > MAX_INNER_INK_FRACTION:
                continue
            if not (0 < x < work.shape[1]-1 and 0 < y < work.shape[0]-1):
                continue
            x0, y0, x1, y1 = region_bounds(ink.shape)
            if not (x0+r < x < x1-r and y0+r < y < y1-r):
                continue
            score = round(.73*support + .27*(1.-inner), 4)
            candidates.append(Bubble(x, y, r, score))

    contours,_=cv2.findContours(ink,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    x0,y0,x1,y1=region_bounds(ink.shape)
    for cnt in contours:
        if len(cnt)<5:continue
        x,y,w,h=cv2.boundingRect(cnt)
        if not 2*MIN_RADIUS-3<=min(w,h)<=2*MAX_RADIUS+3 or max(w,h)>2*MAX_RADIUS+5:continue
        if min(w,h)/max(w,h)<.78:continue
        area=abs(cv2.contourArea(cnt)); per=cv2.arcLength(cnt,True)
        if per<=0 or 4*math.pi*area/(per*per)<.65:continue
        (cx,cy),r=cv2.minEnclosingCircle(cnt);cx,cy,r=round(cx),round(cy),round(r)
        if not MIN_RADIUS<=r<=MAX_RADIUS or not(x0+r<cx<x1-r and y0+r<cy<y1-r):continue
        support,inner=ring_quality(ink,cx,cy,r)
        if support<MIN_CIRCULAR_SUPPORT or inner>MAX_INNER_INK_FRACTION:continue
        candidates.append(Bubble(cx,cy,r,round(.73*support+.27*(1-inner),4)))

    candidates.sort(key=lambda c: -c.circle_score)
    selected = []
    for c in candidates:
        if any(math.hypot(c.cx-d.cx, c.cy-d.cy) < max(9, .65*(c.radius+d.radius))
               for d in selected):
            continue
        selected.append(c)
    selected.sort(key=lambda c:(c.cy,c.cx))
    for idx, b in enumerate(selected, start=1):
        b.bubble_id = f'B{idx:03d}'
    return selected

def classify_label(label: str) -> tuple[str,str,str]:

    label = str(label).upper().strip()
    m = re.fullmatch(r'([A-Z]{1,5})(?:[- ]?\d{2,8}[A-Z]?)?', label)
    if not m: return '', '', 'NON_INSTRUMENT'
    code = m.group(1)
    if code in INSTRUMENT_EXACT:
        v, fn = INSTRUMENT_EXACT[code]
        return v, fn, 'READ'

    if re.fullmatch(r'[TPFLADSVHZ](?:D|I|R|Q)?(?:IC|C|T|I|S|A|AH|AL)',code):
        return FIRST_LETTER[code[0]], 'instrument (unmapped code)', 'REVIEW_CODE'
    return '', '', 'NON_INSTRUMENT'

def cleanup_ocr_text(text: str) -> str:
    return re.sub(r'[^A-Z0-9]', '', str(text).upper())

def make_ocr_crops(original: np.ndarray, b: Bubble, scale: float) -> list[np.ndarray]:
    x, y, r = b.cx/scale, b.cy/scale, b.radius/scale
    h, w = original.shape[:2]
    pad = max(4, int(round(r*1.12)))
    x1,y1=max(0,round(x-pad)),max(0,round(y-pad))
    x2,y2=min(w,round(x+pad+1)),min(h,round(y+pad+1))
    crop=original[y1:y2,x1:x2]
    if not crop.size: return []
    gray=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY)
    yy,xx=np.ogrid[y1:y2,x1:x2]
    masked=gray.copy()
    masked[(xx-x)**2+(yy-y)**2>(.83*r)**2]=255
    crops=[]
    for src in (masked,gray[max(0,int(.23*gray.shape[0])):max(1,int(.77*gray.shape[0])),max(0,int(.12*gray.shape[1])):max(1,int(.88*gray.shape[1]))]):
        if not src.size: continue
        out=cv2.resize(src,None,fx=OCR_UPSCALE,fy=OCR_UPSCALE,interpolation=cv2.INTER_CUBIC)
        _,thr=cv2.threshold(out,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
        crops.extend([out,thr])

    for frac in (.90,.98):
        src=gray.copy(); src[(xx-x)**2+(yy-y)**2>(frac*r)**2]=255
        dark=src<190
        if dark.any():
            ys,xs=np.where(dark)
            src=src[max(0,ys.min()-1):ys.max()+2,max(0,xs.min()-1):xs.max()+2]
            src=cv2.resize(src,None,fx=OCR_UPSCALE,fy=OCR_UPSCALE,interpolation=cv2.INTER_CUBIC)
            crops.append(cv2.copyMakeBorder(src,8,8,8,8,cv2.BORDER_CONSTANT,value=255))
    return crops

def run_easyocr(original: np.ndarray, bubbles: list[Bubble], scale: float,
                output: Path, gpu: bool = False) -> None:
    try:
        import easyocr
    except ImportError as exc:
        raise RuntimeError('EasyOCR not installed. Run pip install easyocr, '
                           'or use --skip-ocr for geometry-only diagnostics.') from exc

    global _READER_CACHE
    if '_READER_CACHE' not in globals():
        _READER_CACHE = {}
    cache_key = bool(gpu)
    if cache_key not in _READER_CACHE:
        _READER_CACHE[cache_key] = easyocr.Reader(['en'], gpu=gpu)
    reader = _READER_CACHE[cache_key]
    cropped_dir = output/'cropped_instruments'
    cropped_dir.mkdir(parents=True, exist_ok=True)
    allow = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.- '
    for k, b in enumerate(bubbles, start=1):
        preps = make_ocr_crops(original, b, scale)
        results = []
        for pidx, crop in enumerate(preps):
            if pidx == 0:
                image_save(cropped_dir/f'{b.bubble_id}.png', crop)
            hh, ww = crop.shape[:2]

            try:
                recognized = reader.recognize(crop,
                  horizontal_list=[[0, ww, 0, hh]], free_list=[],
                  detail=1, paragraph=False, allowlist=allow)
            except Exception as error:
                print(f'Warning: OCR crop {b.bubble_id} pass {pidx}: {error}')
                continue
            for obj in recognized:
                if len(obj) < 3:
                    continue
                raw, conf = str(obj[1]).upper().strip(), float(obj[2])
                b.raw_ocr.append({'text':raw,'confidence':round(conf,4),'pass':pidx})
                var, fn, status = classify_label(raw)
                if status == 'NON_INSTRUMENT':
                    continue
                results.append((conf, raw, var, fn, status, pidx))
        if not results:
            continue

        numeric = max((z['confidence'] for z in b.raw_ocr if re.fullmatch(r'[0-9. -]+',z['text'])),default=0.)
        results.sort(key=lambda x: (x[0] + (0.12 if x[4] == 'READ' else 0)), reverse=True)
        conf, raw, var, fn, status, pidx = results[0]
        if numeric >= .55 and numeric >= conf-.08:
            b.status='REJECT_NUMERIC'; continue
        b.text, b.text_confidence, b.variable, b.function = raw, round(conf,4), var, fn
        b.ocr_source = f'easyocr_crop_{pidx}'
        agreement=len({z[5] for z in results if z[1]==raw and z[0]>=.32})
        b.status = 'CONFIRMED_LABEL' if (status=='READ' and (conf>=.50 or (conf>=.40 and agreement>=2))) else 'REVIEW_OCR'
        if raw=='M':
            if conf>=.90 or (conf>=.65 and agreement>=2):b.status='CONFIRMED_LABEL'
            elif conf>=.55 and agreement>=2 and b.circle_score>=.70:b.status='MOTOR_TERMINAL_REVIEW'
            else:b.status='REVIEW_OCR'
        if k % 20 == 0:
            print(f'  OCR processed {k}/{len(bubbles)} bubbles')

def apply_manual_labels(bubbles: list[Bubble], scale: float, json_path: Path) -> None:

    entries = json.loads(json_path.read_text(encoding='utf-8'))
    if not isinstance(entries, list):
        raise ValueError('Manual labels must be a JSON array.')
    for entry in entries:
        x, y = float(entry['x'])*scale, float(entry['y'])*scale
        label = str(entry['label']).strip().upper()
        options = sorted(bubbles, key=lambda b:math.hypot(b.cx-x,b.cy-y))
        if not options or math.hypot(options[0].cx-x,options[0].cy-y) > max(15, 1.25*options[0].radius):
            print('WARNING manual label has no nearby detected circle:',entry)
            continue
        b = options[0]
        v, fn, status = classify_label(label)
        b.text, b.variable, b.function = label, v, fn
        b.text_confidence, b.ocr_source = 1., 'manual_annotation'
        b.status = 'MANUALLY_LABELED' if status=='READ' else 'REVIEW_MANUAL'

@dataclass
class Stroke:
    sid: int
    axis: str
    a: int
    b: int
    c: int
    width: int
    kind: str = 'SHORT'

    @property
    def length(self): return self.b-self.a+1
    def point(self,t): return (int(t),self.c) if self.axis=='H' else (self.c,int(t))
    def ends(self): return self.point(self.a),self.point(self.b)

@dataclass
class Track:
    tid: int
    axis: str
    a: int
    b: int
    c: int
    strokes: list[int]
    dash_length: float
    dash_gap: float
    kind: str = 'DASHED'
    def point(self,t): return (int(t),self.c) if self.axis=='H' else (self.c,int(t))
    def ends(self): return self.point(self.a),self.point(self.b)
    def distance(self,p):
        t,c=p if self.axis=='H' else p[::-1]
        return math.hypot(max(self.a-t,0,t-self.b),c-self.c)

class UnionFind:
    def __init__(self, keys): self.parent={k:k for k in keys}
    def find(self,k):
        while self.parent[k]!=k:
            self.parent[k]=self.parent[self.parent[k]]; k=self.parent[k]
        return k
    def union(self,a,b): self.parent[self.find(b)]=self.find(a)

def accepted_node(b):
    return bool(b.text and b.variable and (b.status in ('CONFIRMED_LABEL','MANUALLY_LABELED','CONFIRMED_BLOCK','CONFIRMED_SIGNAL_CONNECTOR') or (b.function=='motor terminal' and b.status=='MOTOR_TERMINAL_REVIEW')))

def node_box(b):
    return b.box if b.shape=='rectangle' and b.box else None

def node_contains(b,p,pad=0):
    box=node_box(b)
    if box:
        return box[0]-pad<=p[0]<=box[2]+pad and box[1]-pad<=p[1]<=box[3]+pad
    return xy_dist((b.cx,b.cy),p)<=b.radius+pad

def node_crosses(b,p,q):

    n=max(1,round(xy_dist(p,q)))
    return any(node_contains(b,(p[0]+(q[0]-p[0])*k/n,p[1]+(q[1]-p[1])*k/n),-1) for k in range(1,n))

@dataclass
class Settings:
    radius: float
    def __post_init__(self):
        r=self.radius
        self.min_stroke=max(3,round(.35*r))
        self.max_dash=max(self.min_stroke+2,round(2.2*r))
        self.max_gap=max(3,round(1.45*r))
        self.align=max(1,round(.12*r))
        self.near=max(3,round(.48*r))
        self.corner=max(4,round(.85*r))
        self.port_gap=max(4,round(1.15*r))
        self.max_solid=max(15,round(6*r))
        self.min_pipe=max(12,round(2.7*r))
        self.dot_radius=max(2,round(.24*r))

def ink_mask(image):
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    chroma=image.max(2).astype(np.int16)-image.min(2).astype(np.int16)

    threshold,_=cv2.threshold(gray,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    threshold=min(205,max(165,int(threshold)+18))
    return ((gray<threshold)&(chroma<42)).astype(np.uint8)

def mask_circles(ink,bubbles):
    out=ink.copy()
    for b in bubbles:
        if node_box(b):
            x,y,z,w=map(int,b.box);cv2.rectangle(out,(x,y),(z,w),0,-1)
        else: cv2.circle(out,(round(b.cx),round(b.cy)),max(1,round(b.radius+.3)),0,-1)
    return out

def xy_dist(a,b): return math.hypot(a[0]-b[0],a[1]-b[1])

def extract_strokes(ink,cfg):

    strokes=[]
    for axis in ('H','V'):
        src=ink if axis=='H' else np.ascontiguousarray(ink.T)
        opened=cv2.morphologyEx(src,cv2.MORPH_OPEN,np.ones((1,cfg.min_stroke),np.uint8))
        n,labels,stats,centroids=cv2.connectedComponentsWithStats(opened,8)
        for i in range(1,n):
            a,c,w,h,area=map(int,stats[i]); b=a+w-1
            if w<cfg.min_stroke or h>max(4,round(.40*cfg.radius)) or w<1.6*h: continue
            if area<.55*w*h: continue
            cc=int(round(centroids[i][1]))

            kind='SHORT' if w<=cfg.max_dash else 'SOLID'
            if kind=='SHORT' and w>=5:

                lo=max(0,cc-max(3,round(.55*cfg.radius)));hi=min(src.shape[0],cc+max(4,round(.55*cfg.radius))+1)
                u=max(a,a+w//5);v=min(b+1,b+1-w//5)
                if v>u:
                    patch=src[lo:hi,u:v].copy();patch[max(0,c-lo):min(hi-lo,c+h-lo),:]=0
                    if (patch.sum(axis=0)>=max(3,round(.35*cfg.radius))).mean()>.60:continue
            strokes.append(Stroke(len(strokes),axis,a,b,cc,h,kind))
        del labels,opened
    return strokes

def make_tracks(strokes,cfg):

    tracks=[]; used=set()
    for axis in ('H','V'):
        rows=defaultdict(list)
        for s in strokes:
            if s.axis==axis and s.kind=='SHORT': rows[s.c].append(s)

        seeds=sorted((s for r in rows.values() for s in r),key=lambda s:(-s.length,s.c,s.a))
        for seed in seeds:
            if seed.sid in used: continue
            pool=[s for c in range(seed.c-cfg.align,seed.c+cfg.align+1) for s in rows.get(c,[]) if s.sid not in used]
            chain=[seed]; in_chain={seed.sid}
            for sign in (-1,1):
                while True:
                    tail=chain[0] if sign<0 else chain[-1]
                    lengths=[s.length for s in chain]
                    gaps=[v.a-u.b-1 for u,v in zip(chain,chain[1:])]
                    ml=statistics.median(lengths); mg=statistics.median(gaps) if gaps else None
                    options=[]
                    for s in pool:
                        if s.sid in in_chain: continue
                        gap=tail.a-s.b-1 if sign<0 else s.a-tail.b-1
                        if not 1<=gap<=cfg.max_gap: continue
                        if abs(s.c-seed.c)>cfg.align: continue
                        if not .43*ml<=s.length<=2.25*ml: continue
                        if mg is not None and not max(1,.30*mg)<=gap<=max(3,2.4*mg): continue
                        if max(s.width,seed.width)>2*min(s.width,seed.width)+1: continue
                        score=abs(s.c-seed.c)*2+abs(s.length-ml)/max(ml,1)+abs(gap-(mg if mg is not None else .35*ml))/max(ml,1)+1.5*gap/max(ml,1)
                        options.append((score,s.sid,s))
                    if not options: break
                    s=min(options,key=lambda p:(p[0],p[1]))[2]
                    if sign<0: chain.insert(0,s)
                    else: chain.append(s)
                    in_chain.add(s.sid)
            if len(chain)<2: continue
            gaps=[v.a-u.b-1 for u,v in zip(chain,chain[1:])]
            lengths=[s.length for s in chain]
            ml=float(statistics.median(lengths)); mg=float(statistics.median(gaps))

            if sum(lengths)<max(6,.75*cfg.radius) or (len(chain)==2 and ml<cfg.min_stroke): continue
            if len(chain)>=3 and (statistics.pstdev(lengths)/max(ml,1)>.65 or statistics.pstdev(gaps)/max(mg,1)>.85): continue
            used.update(in_chain)
            tracks.append(Track(len(tracks),axis,chain[0].a,chain[-1].b,round(statistics.median(s.c for s in chain)),[s.sid for s in chain],ml,mg))

    changed=True
    while changed:
        changed=False
        for i,a in enumerate(tracks):
            for j in range(i+1,len(tracks)):
                b=tracks[j]
                if a.axis!=b.axis or a.c!=b.c or max(a.a,b.a)>min(a.b,b.b):continue
                marks=sorted((strokes[k] for k in a.strokes+b.strokes),key=lambda q:q.a)
                gaps=[v.a-u.b-1 for u,v in zip(marks,marks[1:])]
                lens=[q.length for q in marks]
                mg=statistics.median(gaps); ml=statistics.median(lens)
                if min(gaps)<1 or max(gaps)>cfg.max_gap or max(gaps)>max(3,2.3*mg):continue
                if statistics.pstdev(gaps)/max(1,mg)>.65 or statistics.pstdev(lens)/max(1,ml)>.55:continue
                if mg>=.9*min(a.dash_gap,b.dash_gap):continue
                tracks[i]=Track(i,a.axis,marks[0].a,marks[-1].b,a.c,[q.sid for q in marks],float(ml),float(mg))
                tracks.pop(j); changed=True;break
            if changed:break
    for i,t in enumerate(tracks):t.tid=i
    return tracks,used

def near_ink(ink,p,r=1):
    x,y=map(int,p); h,w=ink.shape
    return bool(ink[max(0,y-r):min(h,y+r+1),max(0,x-r):min(w,x+r+1)].any()) if 0<=x<w and 0<=y<h else False

def junction_dot(ink,p,cfg):
    x,y=map(int,p); r=cfg.dot_radius; h,w=ink.shape
    if not(r+1<=x<w-r-1 and r+1<=y<h-r-1): return False
    patch=ink[y-r:y+r+1,x-r:x+r+1]
    yy,xx=np.ogrid[-r:r+1,-r:r+1]
    disk=(xx*xx+yy*yy<=r*r)
    diag=(abs(xx)>=max(1,r//2))&(abs(yy)>=max(1,r//2))&disk
    if not diag.any(): return False

    axial=[]
    for d in (-1,1):
        step=2*r+1
        if 0<=x+d*step<w: axial.append(ink[y-r:y+r+1,x+d*step].sum())
        if 0<=y+d*step<h: axial.append(ink[y+d*step,x-r:x+r+1].sum())
    width=float(np.median(axial)) if axial else 1.
    return patch[disk].mean()>=.83 and patch[diag].mean()>=.70 and width<=max(1,2*r-2)

def line_pixels(ink,p,q):
    n=max(1,round(xy_dist(p,q)))
    xs=np.rint(np.linspace(p[0],q[0],n+1)).astype(int)
    ys=np.rint(np.linspace(p[1],q[1],n+1)).astype(int)
    valid=(xs>=0)&(xs<ink.shape[1])&(ys>=0)&(ys<ink.shape[0])
    return ink[ys[valid],xs[valid]]

def observed_near(track,p,strokes,tol):
    t=p[0] if track.axis=='H' else p[1]
    return any(strokes[i].a-tol<=t<=strokes[i].b+tol for i in track.strokes)

def same_pattern(a,b):
    return .48<=a.dash_length/max(b.dash_length,1)<=2.1 and .40<=a.dash_gap/max(b.dash_gap,1)<=2.5

def raw_crossing_bands(ink,axis,c,lo,hi,cfg):

    span=max(5,round(1.15*cfg.radius)); h,w=ink.shape
    if axis=='H':
        if c-span<0 or c+span>=h:return []
        lo=max(0,int(lo));hi=min(w-1,int(hi)); a=ink[c-span:c+span+1,lo:hi+1]
    else:
        if c-span<0 or c+span>=w:return []
        lo=max(0,int(lo));hi=min(h-1,int(hi)); a=ink[lo:hi+1,c-span:c+span+1].T
    if hi<lo or not a.size:return []
    hit=np.flatnonzero((a[span]>0)&(a[:span].mean(0)>=.88)&(a[span+1:].mean(0)>=.88))+lo
    return [int(round(np.mean(z))) for z in np.split(hit,np.where(np.diff(hit)>1)[0]+1) if len(z)]

def raw_pipe_contact(ink,s,start,end,cfg):
    a=start[0] if s.axis=='H' else start[1];z=end[0] if s.axis=='H' else end[1]
    hits=raw_crossing_bands(ink,s.axis,s.c,min(a,z),max(a,z),cfg)
    hits=[t for t in hits if abs(t-a)>=max(2,cfg.align+1)]
    return s.point(min(hits,key=lambda t:abs(t-a))) if hits else None

def track_graph(tracks,strokes,ink,cfg,used,bubbles=(),exclusion=None,equipment=()):

    graph=defaultdict(set); links=[]; crossings=[]; bridge_ids=set()
    def blocked(p,q):
        if any(node_crosses(b,p,q) for b in bubbles):return True
        if exclusion is not None and line_pixels(exclusion,p,q).any():return True
        return False
    def add(a,b,p,kind,review=False,via=None):
        if b.tid in graph[a.tid]: return
        graph[a.tid].add(b.tid);graph[b.tid].add(a.tid)
        links.append(dict(a=a.tid,b=b.tid,xy=list(p),kind=kind,review=review,bridge_stroke=via))
        if via is not None: bridge_ids.add(via)
    for i,a in enumerate(tracks):
        for b in tracks[i+1:]:
            if a.axis==b.axis:

                overlap=min(a.b,b.b)-max(a.a,b.a)
                if a.c==b.c and overlap>=max(5,.6*cfg.radius):
                    lo=max(a.a,b.a);hi=min(a.b,b.b)

                    pad=max(a.dash_length,b.dash_length)
                    marks=sorted([strokes[k] for k in set(a.strokes+b.strokes) if strokes[k].b>=lo-pad and strokes[k].a<=hi+pad],key=lambda q:q.a)
                    gaps=[v.a-u.b-1 for u,v in zip(marks,marks[1:])]
                    lens=[q.length for q in marks]
                    if len(marks)>=4 and min(gaps)>=1:
                        mg=statistics.median(gaps);ml=statistics.median(lens)
                        if (max(gaps)<=max(3,2.5*mg) and statistics.pstdev(gaps)/max(1,mg)<=.65
                            and statistics.pstdev(lens)/max(1,ml)<=.55 and not blocked(a.point(max(a.a,b.a)),a.point(min(a.b,b.b)))):
                            add(a,b,a.point(max(a.a,b.a)),'INTERLEAVED_COLLINEAR_REVIEW',True);continue
                if not same_pattern(a,b) or abs(a.c-b.c)>cfg.align: continue
                gap=max(a.a-b.b,b.a-a.b)-1

                ep,eq=min(((p,q) for p in a.ends() for q in b.ends()),key=lambda z:xy_dist(*z))
                if gap>max(cfg.max_gap,round(5*cfg.radius)) or blocked(ep,eq):continue
                normal=0<=gap<=min(cfg.max_gap,round(1.75*max(a.dash_gap,b.dash_gap)+1))
                period=(a.dash_length+b.dash_length+a.dash_gap+b.dash_gap)/2
                expected=(a.dash_gap+b.dash_gap)/2+period
                missing=(len(a.strokes)>=3 and len(b.strokes)>=3 and abs(gap-expected)<=max(2,.28*period) and gap<=2.8*cfg.radius and abs(a.c-b.c)<=max(1,cfg.align//2))

                cross_gap=False
                if min(len(a.strokes),len(b.strokes))>=2 and max(len(a.strokes),len(b.strokes))>=3 and abs(a.c-b.c)<=max(1,cfg.align//2):
                    lo,hi=sorted((ep[0],eq[0]) if a.axis=='H' else (ep[1],eq[1]))
                    phase2=(a.dash_gap+b.dash_gap)/2+2*period
                    pipe_coords=[q.c for q in strokes if q.axis!=a.axis and q.length>=cfg.min_pipe and lo<q.c<hi and q.a+cfg.align<a.c<q.b-cfg.align]

                    span=max(5,round(1.25*cfg.radius))
                    for u in range(lo+1,hi):
                        if u in pipe_coords:continue
                        x,y=(u,a.c) if a.axis=='H' else (a.c,u)
                        if a.axis=='H':
                            if y-span<0 or y+span>=ink.shape[0] or not 0<=x<ink.shape[1]:continue
                            seq=ink[y-span:y+span+1,x]
                        else:
                            if x-span<0 or x+span>=ink.shape[1] or not 0<=y<ink.shape[0]:continue
                            seq=ink[y,x-span:x+span+1]
                        if seq[span] and seq[:span].mean()>=.90 and seq[span+1:].mean()>=.90:
                            pipe_coords.append(u)

                    phase_ok=min(abs(gap-phase2),abs(gap-expected))<=max(2,.25*period) and gap<=4.5*cfg.radius
                    interrupted=(gap<=2.2*cfg.radius and gap<=3.4*period and
                        (min(len(a.strokes),len(b.strokes))>=3 or gap<=1.5*cfg.radius) and
                        .55<=a.dash_length/max(1,b.dash_length)<=1.82 and
                        any(max(u-lo,hi-u)<=max(1.5*period,1.25*cfg.radius) for u in pipe_coords))
                    bands=raw_crossing_bands(ink,a.axis,a.c,lo+1,hi-1,cfg)

                    multi=(len(bands)>=2 and min(len(a.strokes),len(b.strokes))>=3
                           and gap<=4.8*cfg.radius and gap<=6.7*period
                           and min(bands)-lo<=max(1.1*period,.85*cfg.radius)
                           and hi-max(bands)<=max(1.1*period,.85*cfg.radius)
                           and .72<=a.dash_length/max(1,b.dash_length)<=1.4)
                    cross_gap=bool(pipe_coords or bands) and (phase_ok or interrupted or multi)
                if normal or missing or cross_gap:

                    if any(u.tid not in (a.tid,b.tid) and u.axis==a.axis and abs(u.c-a.c)<=cfg.align and min(a.b,b.b)<u.a<max(a.a,b.a) for u in tracks):continue
                    add(a,b,ep,'COLLINEAR_DASH_PHASE' if normal else 'PROCESS_CROSSING_GAP_REVIEW' if cross_gap else 'MISSING_DASH_REVIEW',True)
                continue
            h,v=(a,b) if a.axis=='H' else (b,a)
            p=(v.c,h.c)
            if h.distance(p)>2*cfg.radius or v.distance(p)>2*cfg.radius: continue
            if any(node_contains(z,p,1) for z in bubbles) or (exclusion is not None and near_ink(exclusion,p,0)):continue
            if any(not o.get('automatic') and 'actuator' in o and xy_dist(p,o['actuator'])<=cfg.near for o in equipment):continue
            if junction_dot(ink,p,cfg):
                add(a,b,p,'FILLED_DOT',False)
                crossings.append(dict(a=a.tid,b=b.tid,x=p[0],y=p[1],kind='DOT_JOIN'))
                continue
            if h.distance(p)>cfg.corner or v.distance(p)>cfg.corner: continue

            if not observed_near(h,p,strokes,cfg.corner) or not observed_near(v,p,strokes,cfg.corner):
                continue
            eh=min(abs(p[0]-h.a),abs(p[0]-h.b)); ev=min(abs(p[1]-v.a),abs(p[1]-v.b))
            endh=eh<=cfg.corner; endv=ev<=cfg.corner
            proximity_join = (h.distance(p)<=max(1,cfg.align) and v.distance(p)<=max(1,cfg.align))

            if not same_pattern(a,b) and not near_ink(ink,p,cfg.align):

                if not (.7<=a.dash_length/max(1,b.dash_length)<=1.43 and
                        min(len(a.strokes),len(b.strokes))>=3 and
                        observed_near(h,p,strokes,cfg.align+1) and observed_near(v,p,strokes,cfg.align+1)):continue

            arms=set()
            for u in tracks:
                if u.distance(p)>cfg.corner: continue
                along=p[0] if u.axis=='H' else p[1]
                if abs(u.c-(p[1] if u.axis=='H' else p[0]))>cfg.align:continue
                if u.a<along-cfg.corner:arms.add((u.axis,-1))
                if u.b>along+cfg.corner:arms.add((u.axis,1))
            if len(arms)==4 and proximity_join:
                add(a,b,p,'CROSSING_PROXIMITY_REVIEW',True)
                crossings.append(dict(a=a.tid,b=b.tid,x=p[0],y=p[1],kind='CROSSING_JOINED'))
                continue
            if not endh and not endv and proximity_join:
                add(a,b,p,'CROSSING_PROXIMITY_REVIEW',True)
                crossings.append(dict(a=a.tid,b=b.tid,x=p[0],y=p[1],kind='CROSSING_JOINED'))
                continue
            hp=min(h.ends(),key=lambda q:xy_dist(q,p)) if endh else p
            vp=min(v.ends(),key=lambda q:xy_dist(q,p)) if endv else p
            if blocked(hp,p) or blocked(vp,p):continue
            if endh and endv:
                add(a,b,p,'L_ELBOW',not near_ink(ink,p,cfg.align))
            else:

                branch=h if endh else v
                far=max(branch.ends(),key=lambda q:xy_dist(q,p))
                if xy_dist(far,p)<=3.5*cfg.radius:
                    anchored=any(candidate_port(z,branch.axis,branch.a,branch.b,branch.c,ink,cfg) is not None and
                                 not node_contains(z,p,cfg.near) for z in bubbles)
                    anchored=anchored or any('actuator' in o and xy_dist(far,o['actuator'])<=cfg.near for o in equipment)

                    anchored=anchored or any(u.tid not in (a.tid,b.tid) and u.axis!=branch.axis and
                        u.distance(far)<=cfg.align and len(u.strokes)>=3 and
                        observed_near(u,far,strokes,cfg.align) for u in tracks)
                    if not anchored:continue
                add(a,b,p,'T_JUNCTION',True)

    end_index=defaultdict(list); cell=max(4,2*cfg.corner)
    for t in tracks:
        for p in t.ends(): end_index[(p[0]//cell,p[1]//cell)].append((t,p))
    def near_ends(p):
        x,y=p; out=[]
        for i in range(x//cell-1,x//cell+2):
            for j in range(y//cell-1,y//cell+2):
                out.extend((t,q) for t,q in end_index.get((i,j),[]) if xy_dist(p,q)<=cfg.corner)
        return out
    for s in strokes:
        if s.sid in used or not cfg.min_stroke<=s.length<=round(2*cfg.radius): continue
        p,q=s.ends(); aa=near_ends(p); bb=near_ends(q)
        opts=[]
        for a,ap in aa:
            for b,bp in bb:
                if a.tid==b.tid or a.axis==s.axis or b.axis==s.axis or not same_pattern(a,b): continue

                if any(node_contains(n,ap,2) or node_contains(n,bp,2) for n in bubbles):continue
                if abs(a.c-b.c)<max(2,cfg.align+1): continue

                ta=s.c
                if (a.a+a.b-2*ta)*(b.a+b.b-2*ta)>=0: continue
                opts.append((xy_dist(p,ap)+xy_dist(q,bp),a.tid,b.tid,a,b))
        if opts and not blocked(p,q):
            _,_,_,a,b=min(opts,key=lambda z:z[:3]); add(a,b,p,'SHORT_DOGLEG',True,s.sid)
    return graph,links,crossings,bridge_ids

def recover_supported_short_marks(tracks,strokes,used,graph,links,bridge_ids,
                                  bubbles,ink,cfg,equipment,offpage,exclusion=None):

    def clear(p,q):
        return not (any(node_crosses(b,p,q) for b in bubbles) or
                    (exclusion is not None and line_pixels(exclusion,p,q).any()))
    def along(s,p): return p[0] if s.axis=='H' else p[1]
    def transverse(s,p): return p[1] if s.axis=='H' else p[0]
    def long_cross(p,axis):
        return any(q.axis!=axis and q.length>=cfg.min_pipe and
                   abs(q.c-(p[0] if axis=='H' else p[1]))<=cfg.align and
                   q.a+cfg.align<(p[1] if axis=='H' else p[0])<q.b-cfg.align for q in strokes)
    def anchors(s,sign,base):
        p=s.ends()[0 if sign<0 else 1]; opts=[]

        for t in base:
            if len(t.strokes)<2:continue
            if not .35*t.dash_length<=s.length<=2.0*t.dash_length:continue
            if t.axis==s.axis:
                q=t.ends()[1 if sign<0 else 0]
                gap=sign*(along(s,q)-along(s,p))-1
                if not -1<=gap<=min(cfg.max_gap,max(3,round(1.65*t.dash_gap+1))):continue
                if abs(transverse(s,q)-s.c)>cfg.align or not clear(p,q):continue
                opts.append((xy_dist(p,q),'track',t.tid,q));continue
            q=(t.c,s.c) if s.axis=='H' else (s.c,t.c)
            advance=sign*(along(s,q)-along(s,p))
            if not -cfg.align<=advance<=min(cfg.corner,max(3,round(t.dash_gap+2))):continue
            if t.distance(q)>min(cfg.corner,max(3,round(t.dash_gap+2))):continue
            if not observed_near(t,q,strokes,max(2,round(t.dash_gap+1))) or not clear(p,q):continue

            continuation=any(u.sid!=s.sid and u.axis==s.axis and u.kind=='SHORT' and
                abs(u.c-s.c)<=cfg.align and .4*s.length<=u.length<=2.0*s.length and
                0<=sign*(along(s,u.ends()[0 if sign>0 else 1])-along(s,q))<=cfg.max_gap
                for u in strokes)
            if continuation and not junction_dot(ink,q,cfg):continue
            if long_cross(q,s.axis) and not junction_dot(ink,q,cfg):continue
            opts.append((xy_dist(p,q)+.5,'track',t.tid,q))
        for b in bubbles:
            hit=candidate_port(b,s.axis,s.a,s.b,s.c,ink,cfg)
            if hit is None:continue
            delta,rim,near,angle,rings,evidence=hit
            if near!=p or delta>max(2,cfg.near,round(.75*b.radius)):continue
            if sign*(along(s,rim)-along(s,p))<-cfg.align:continue
            opts.append((delta,'node',b.bubble_id,rim))
        for o in equipment:
            if 'actuator' not in o:continue
            q=tuple(o['actuator']);d=xy_dist(p,q)
            if d<=cfg.near and abs(transverse(s,q)-s.c)<=cfg.align+1 and sign*(along(s,q)-along(s,p))>=-cfg.align and clear(p,q):
                opts.append((d+1,'terminal',o.get('tag',''),q))
        opts.sort(key=lambda z:(z[0],str(z[2])))
        if not opts:return None
        if any(z[1:3]!=opts[0][1:3] and z[0]<=opts[0][0]+cfg.align for z in opts[1:]):return None
        return opts[0]
    base=list(tracks)
    for s in strokes:
        if s.sid in used or s.sid in bridge_ids or s.kind!='SHORT':continue
        if s.length<cfg.min_stroke or s.length>1.8*cfg.radius:continue
        a,b=anchors(s,-1,base),anchors(s,1,base)
        if not a or not b or a[1:3]==b[1:3]:continue
        if s.length<.48*cfg.radius and not ({a[1],b[1]} & {'node','terminal'}):continue
        if a[1]!='track' and b[1]!='track' and {a[1],b[1]}!={'node','terminal'}:continue
        if long_cross(s.point(round((s.a+s.b)/2)),s.axis):continue

        if any(node_crosses(n,*s.ends()) for n in bubbles):continue
        refs=[tracks[x[2]] for x in (a,b) if x[1]=='track']
        if len(refs)==2 and not same_pattern(*refs):continue
        t=Track(len(tracks),s.axis,s.a,s.b,s.c,[s.sid],float(s.length),
                float(statistics.median(z.dash_gap for z in refs)) if refs else max(1.,.5*s.length),'SHORT_RECOVERY_REVIEW')
        tracks.append(t);used.add(s.sid)
        for x in (a,b):
            if x[1]!='track':continue
            j=x[2];graph[t.tid].add(j);graph[j].add(t.tid)
            links.append(dict(a=t.tid,b=j,xy=list(x[3]),kind='SHORT_ANCHORED_MARK_REVIEW',review=True,bridge_stroke=None))

def recover_long_track_end_elbows(tracks,strokes,used,graph,links,bridge_ids,bubbles,ink,cfg,exclusion=None):

    base=[t for t in tracks if len(t.strokes)>=8 and t.b-t.a>=8*cfg.radius]
    for t in base:
        for pivot in t.ends():
            opts=[]
            for st in strokes:
                if st.sid in used or st.sid in bridge_ids or st.kind!='SHORT' or st.axis==t.axis or st.length>1.4*cfg.radius:continue
                start,end=sorted(st.ends(),key=lambda q:xy_dist(pivot,q))
                if xy_dist(pivot,start)>max(2,cfg.align+1):continue
                if any(u.tid!=t.tid and u.axis==t.axis and u.distance(pivot)<=cfg.align and u.a < (pivot[0] if t.axis=='H' else pivot[1]) < u.b for u in base):continue
                for b in bubbles:
                    if b.shape!='circle':continue
                    hit=candidate_port(b,st.axis,st.a,st.b,st.c,ink,cfg)
                    if not hit:continue
                    delta,rim,near,ang,rings,evidence=hit
                    if near!=end or delta>round(.80*b.radius):continue
                    if any(node_crosses(other,pivot,rim) for other in bubbles if other.bubble_id!=b.bubble_id):continue
                    if exclusion is not None and (line_pixels(exclusion,pivot,start).any() or line_pixels(exclusion,end,rim).any()):continue

                    lo,hi=sorted((end[0],rim[0]) if st.axis=='H' else (end[1],rim[1]))
                    if raw_crossing_bands(ink,st.axis,st.c,lo+1,hi-1,cfg):continue
                    opts.append((xy_dist(pivot,start)+delta,st,b))
            if not opts:continue
            opts.sort(key=lambda v:v[0]);score,st,b=opts[0]
            if any((q.sid!=st.sid or other.bubble_id!=b.bubble_id) and sc<=score+cfg.align for sc,q,other in opts[1:]):continue
            q=Track(len(tracks),st.axis,st.a,st.b,st.c,[st.sid],float(st.length),t.dash_gap,'SHORT_RECOVERY_REVIEW')
            tracks.append(q);used.add(st.sid);graph[t.tid].add(q.tid);graph[q.tid].add(t.tid)
            links.append(dict(a=t.tid,b=q.tid,xy=list(pivot),kind='LONG_TRUNK_END_ELBOW_REVIEW',review=True,bridge_stroke=None))

@dataclass
class PortHit:
    bubble_id: str
    track_id: int | None
    stroke_id: int | None
    rim: tuple[int,int]
    angle: float
    point: tuple[int,int]
    rings: list[int]
    evidence: str
    kind: str
    terminal: tuple[int,int] | None = None
    target_bubble: str = ''
    terminal_kind: str = ''
    group: str = ''
    inner_radius: float | None = None
    outer_radius: float | None = None
    annulus_ink: int = 0
    annulus_points: list = field(default_factory=list)
    ring_evidence: str = ''
    signal_side: str = ''

def controller_ring_radii(b, cfg):

    inner = b.radius + max(1., .10*b.radius)
    return inner, inner + max(5., 1.35*b.radius)

def controller_annulus(b, axis, rim, segments, ink, cfg):

    r1,r2=controller_ring_radii(b,cfg)
    center_t=b.cx if axis=='H' else b.cy
    rim_t=rim[0] if axis=='H' else rim[1]
    sign=1 if rim_t>=center_t else -1
    tolerance=max(0,min(1,cfg.align))
    pts=set(); axial=set(); rings=set()
    h,w=ink.shape
    for a,z,c in segments:
        lo=max(int(a),math.floor(center_t-r2-2)); hi=min(int(z),math.ceil(center_t+r2+2))
        for t in range(lo,hi+1):
            if sign*(t-rim_t)<0:continue
            for offset in range(-tolerance,tolerance+1):
                x,y=(t,c+offset) if axis=='H' else (c+offset,t)
                if not (0<=x<w and 0<=y<h and ink[y,x]):continue
                d=math.hypot(x-b.cx,y-b.cy)
                if not r1<=d<=r2:continue
                pts.add((int(x),int(y)));axial.add(t)
                if d-r1<=max(1,cfg.align):rings.add(1)
                if r2-d<=max(1,cfg.align):rings.add(2)
    return dict(inner_radius=r1,outer_radius=r2,annulus_ink=len(axial),
                annulus_points=[list(p) for p in sorted(pts)],rings=sorted(rings),
                signal_side=('E' if sign>0 else 'W') if axis=='H' else ('S' if sign>0 else 'N'))

def ring_check(b, axis, rim, segments, ink, cfg, evidence, short_supported=False):

    if node_box(b):
        sign=1 if (rim[0]>=b.cx if axis=='H' else rim[1]>=b.cy) else -1
        return dict(ring_evidence='RECTANGULAR_BOUNDARY',signal_side=('E' if sign>0 else 'W') if axis=='H' else ('S' if sign>0 else 'N'))
    d=controller_annulus(b,axis,rim,segments,ink,cfg)
    need=max(2,round(.18*b.radius))
    if d['annulus_ink']>=need:
        d['ring_evidence']='BOTH_RINGS_INK' if len(d['rings'])==2 else 'ANNULUS_INK_DASH_PHASE_REVIEW'
    elif evidence=='PORT_PROCESS_CROSSING_REVIEW':
        d['ring_evidence']='CROSSING_WITH_LOCAL_RIM_INK_REVIEW'
    elif short_supported:

        ct=b.cx if axis=='H' else b.cy; rt=rim[0] if axis=='H' else rim[1]
        sign=1 if rt>=ct else -1
        hits=set()
        for a,z,c in segments:
            for t in range(max(int(a),math.floor(ct-b.radius-3)),min(int(z),math.ceil(ct+b.radius+3))+1):
                if sign*(t-rt)<0:continue
                x,y=(t,c) if axis=='H' else (c,t)
                if 0<=x<ink.shape[1] and 0<=y<ink.shape[0] and ink[y,x] and math.hypot(x-b.cx,y-b.cy)>b.radius+.25:
                    hits.add(t)
        if not hits:return None
        d['ring_evidence']='SHORT_ANCHORED_RIM_INK_REVIEW'
    else:return None
    return d

def radial_evidence(b,p,ink,cfg):

    return round(math.degrees(math.atan2(p[1]-b.cy,p[0]-b.cx))%360,2),[]

def candidate_port(b,axis,a,z,c,ink,cfg,allow_crossing=False):

    t0,k0=(b.cx,b.cy) if axis=='H' else (b.cy,b.cx)
    d=c-k0
    box=node_box(b)
    if box:
        left,top,right,bottom=box
        along_lo,along_hi,trans_lo,trans_hi=(left,right,top,bottom) if axis=='H' else (top,bottom,left,right)
        if not trans_lo<=c<=trans_hi:return None
    else:
        if abs(d)>.85*b.radius: return None
        dt=math.sqrt(max(0,b.radius*b.radius-d*d))
    choices=[]
    for sign in (-1,1):
        rim=(along_hi if sign>0 else along_lo) if box else t0+sign*dt
        near,far=(a,z) if sign>0 else (z,a)
        delta=sign*(near-rim); extent=sign*(far-rim)
        if not -cfg.near<=delta<=(max(cfg.port_gap,round(2.5*cfg.radius)) if allow_crossing and not box else cfg.port_gap) or extent<max(3,.35*cfg.radius): continue
        rr=(round(rim),c) if axis=='H' else (c,round(rim))
        p=(near,c) if axis=='H' else (c,near)
        angle,rings=radial_evidence(b,rr,ink,cfg) if not box else (round(math.degrees(math.atan2(rr[1]-b.cy,rr[0]-b.cx))%360,2),[])

        axial=line_pixels(ink,rr,p)

        contact=delta<=max(2,cfg.align+1)
        evidence='RIM_ALIGNED' if contact else 'DASH_PHASE_REVIEW'
        if delta>cfg.port_gap:

            bands=raw_crossing_bands(ink,axis,c,math.ceil(min(rim,near))+1,math.floor(max(rim,near))-1,cfg)
            bands=[u for u in bands if sign*(u-rim)>=max(4,.35*b.radius) and sign*(near-u)<=1.4*cfg.radius]
            if not bands:continue
            first=min(bands,key=lambda u:abs(u-rim)); gap0=sign*(first-rim)
            lo=max(3,cfg.align+1);hi=min(round(gap0)-2,round(.8*b.radius))
            if hi<lo:continue
            def pt(t):return (round(rim+sign*t),c) if axis=='H' else (c,round(rim+sign*t))
            local=line_pixels(ink,pt(lo),pt(hi))
            if len(local)<2 or local.sum()<2:continue
            evidence='PORT_PROCESS_CROSSING_REVIEW'
        choices.append((abs(delta),rr,p,angle,rings,evidence))
    return min(choices,key=lambda x:x[0]) if choices else None

def load_equipment(path):
    if not path: return []
    if path.suffix.lower()=='.json':
        data=json.loads(path.read_text(encoding='utf-8'))
        if isinstance(data,dict): data=data.get('detections',data.get('equipment',[]))
    else:
        with path.open(encoding='utf-8-sig',newline='') as f: data=list(csv.DictReader(f))
    out=[]
    for d in data:
        try:
            box=[float(d[k]) for k in ('x1','y1','x2','y2')]
            if box[0]>=box[2] or box[1]>=box[3]: continue
        except (ValueError,TypeError,KeyError): continue
        o=dict(box=box,tag=str(d.get('tag') or d.get('equipment_id') or d.get('id') or ''),type=str(d.get('type') or d.get('family') or 'equipment'))
        try: o['actuator']=[float(d['actuator_x']),float(d['actuator_y'])]
        except (KeyError,ValueError,TypeError): pass
        out.append(o)
    return out

def offpage_candidates(ink,cfg):

    contours,_=cv2.findContours(ink,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    boxes=[]; r=cfg.radius
    for c in contours:
        x,y,w,h=cv2.boundingRect(c)
        if not 3*r<=w<=25*r or not .9*r<=h<=4*r or w/h<2.3: continue
        if abs(cv2.contourArea(c))<.4*w*h: continue
        p=cv2.approxPolyDP(c,.025*cv2.arcLength(c,True),True)
        if len(p) not in (5,6): continue
        pts=p.reshape(-1,2); mid=y+h/2
        if not any((abs(px-x)<=.15*w or abs(px-(x+w))<=.15*w) and abs(py-mid)<.25*h for px,py in pts): continue
        box=[int(x),int(y),int(x+w),int(y+h)]
        if not any(max(abs(a-b) for a,b in zip(box,z))<cfg.near for z in boxes): boxes.append(box)
    return boxes

def box_distance(p,box):
    x,y=p; a,b,c,d=box
    return math.hypot(max(a-x,0,x-c),max(b-y,0,y-d))

def actuator_candidates(ink,strokes,cfg):

    found=[]; r=cfg.radius
    for bar in strokes:
        if not .45*r<=bar.length<=1.7*r: continue
        t=round((bar.a+bar.b)/2)
        for sign in (-1,1):

            def xy(u,v):return (u,v) if bar.axis=='H' else (v,u)
            base=xy(t,bar.c)
            stem_end=xy(t,bar.c+sign*round(.95*r))
            stem=line_pixels(ink,base,stem_end)
            if len(stem)<3 or stem.mean()<.58:continue

            side=max(1,round(.22*r)); rise=max(2,round(.30*r))
            if not all(near_ink(ink,xy(t+k*side,bar.c-sign*rise),max(1,cfg.align)) for k in (-1,1)):continue
            candidates=[q for q in strokes if q.axis==bar.axis and q.length>=cfg.min_pipe and q.a<=t<=q.b and .65*r<=sign*(q.c-bar.c)<=2.2*r]
            if not candidates:

                support=False
                for shift in range(round(.65*r),round(2.2*r)+1):
                    q=xy(t,bar.c+sign*shift); half=max(5,round(1.6*r))
                    left=line_pixels(ink,xy(t-half,bar.c+sign*shift),q)
                    right=line_pixels(ink,q,xy(t+half,bar.c+sign*shift))
                    if len(left)>half and len(right)>half and min(left.mean(),right.mean())>=.78:
                        support=True;break
                if not support:continue
            tip=xy(t,bar.c-sign*rise)
            if all(xy_dist(tip,p)>cfg.near for p in found):found.append(tip)
    return found

def terminal_match(p,equipment,offpage,cfg):
    options=[]
    for o in equipment:
        if 'actuator' in o and xy_dist(p,o['actuator'])<=cfg.near:
            options.append((xy_dist(p,o['actuator']), 'ACTUATOR_GEOMETRY_REVIEW' if o.get('automatic') else 'ACTUATOR_COORDINATE_CONTACT',o['tag'] or o['type']))
        elif not o.get('automatic') and box_distance(p,o['box'])<=cfg.near:
            options.append((box_distance(p,o['box'])+cfg.near,'EQUIPMENT_BOX_REVIEW',o['tag'] or o['type']))
    for i,b in enumerate(offpage):
        x,y=p; x1,y1,x2,y2=b
        if box_distance(p,b)<=cfg.near and min(abs(x-x1),abs(x-x2),abs(y-y1),abs(y-y2))<=cfg.near:
            options.append((box_distance(p,b)+cfg.near,'OFFPAGE_CONNECTOR_REVIEW',f'OFFPAGE_{i+1}'))
    if not options: return 'UNRESOLVED_ENDPOINT',''
    options.sort()
    if len(options)>1 and options[0][1:]!=options[1][1:] and options[1][0]-options[0][0]<=cfg.align:
        return 'AMBIGUOUS_TERMINAL_REVIEW',''
    return options[0][1],options[0][2]

def clip_solid(s,start,bubbles,own,strokes,cfg,equipment,offpage,ink=None):

    a,z=s.ends(); far=z if xy_dist(start,a)<=xy_dist(start,z) else a
    sign=1 if (far[0] if s.axis=='H' else far[1])>(start[0] if s.axis=='H' else start[1]) else -1
    t0=start[0] if s.axis=='H' else start[1]
    length=abs((far[0] if s.axis=='H' else far[1])-t0)
    cap=min(length,cfg.max_solid); hits=[]
    for b in bubbles:
        if b.bubble_id==own: continue
        t,c=(b.cx,b.cy) if s.axis=='H' else (b.cy,b.cx)
        box=node_box(b)
        if box:
            lo,hi,cl,ch=(box[0],box[2],box[1],box[3]) if s.axis=='H' else (box[1],box[3],box[0],box[2])
            if not cl<=s.c<=ch:continue
            step=sign*((lo if sign>0 else hi)-t0)
        else:
            off=abs(c-s.c)
            if off>=b.radius: continue
            step=sign*(t-t0)-math.sqrt(b.radius*b.radius-off*off)
        if 0<=step<=cap+cfg.near: hits.append((max(0,min(cap,step)), 'INSTRUMENT_CONTACT_REVIEW',b.bubble_id))
    for q in strokes:
        if q.axis==s.axis or q.length<cfg.min_pipe: continue
        t=sign*(q.c-t0)
        if q.a+cfg.align<=s.c<=q.b-cfg.align and 1<=t<=cap:
            hits.append((t,'PROCESS_CONTACT_REVIEW',''))
    for o in equipment:
        if 'actuator' not in o: continue
        x,y=o['actuator']; t,c=(x,y) if s.axis=='H' else (y,x)
        step=sign*(t-t0)
        if 0<=step<=cap+cfg.near and abs(c-s.c)<=cfg.near:
            hits.append((min(step,cap),'ACTUATOR_GEOMETRY_REVIEW' if o.get('automatic') else 'ACTUATOR_COORDINATE_CONTACT',o['tag'] or o['type']))
    if ink is not None:
        raw=raw_pipe_contact(ink,s,start,s.point(t0+sign*cap),cfg)
        if raw is not None:
            hits.append((xy_dist(start,raw),'PROCESS_CONTACT_REVIEW',''))
    if hits:
        step,kind,target=min(hits,key=lambda p:p[0]); return s.point(t0+sign*round(step)),kind,target
    end=s.point(t0+sign*cap)
    kind,target=terminal_match(end,equipment,offpage,cfg)
    if length>cfg.max_solid and kind=='UNRESOLVED_ENDPOINT': kind='LONG_SOLID_TRUNCATED_REVIEW'
    return end,kind,target

def find_ports(bubbles,tracks,strokes,used,bridge_ids,ink,cfg,equipment,offpage,exclusion=None,graph=None):
    ports=[]
    for b in bubbles:
        possible=[]
        for t in tracks:
            if b.function=='external signal connector' and (t.axis!='H' or len(t.strokes)<5 or abs(t.c-b.cy)>.34*(b.box[3]-b.box[1])):continue
            hit=candidate_port(b,t.axis,t.a,t.b,t.c,ink,cfg,allow_crossing=True)
            if hit is None: continue
            delta,rim,p,ang,rings,evidence=hit
            if any(node_crosses(other,rim,p) for other in bubbles if other.bubble_id!=b.bubble_id):continue
            if exclusion is not None and line_pixels(exclusion,rim,p).any():continue
            if evidence=='PORT_PROCESS_CROSSING_REVIEW':
                if len(t.strokes)<3 or not b.text:continue
            elif evidence!='RIM_ALIGNED':
                limit=min(cfg.port_gap,max(3,round(1.6*t.dash_gap+1)))

                supported_two=(len(t.strokes)==2 and graph is not None and any(len(tracks[j].strokes)>=3 for j in graph.get(t.tid,())))
                if (len(t.strokes)>=3 or supported_two) and b.text:
                    limit=max(limit,min(cfg.port_gap,round(.85*b.radius),round(t.dash_length+t.dash_gap)))
                if t.kind=='SHORT_RECOVERY_REVIEW' and graph is not None and any(len(tracks[j].strokes)>=5 for j in graph.get(t.tid,())):

                    limit=max(limit,min(cfg.port_gap,round(.80*b.radius)))
                if b.function=='external signal connector':
                    limit=max(limit,min(cfg.port_gap,round(t.dash_length+t.dash_gap)))
                if delta>limit:continue

                if any(q.axis!=t.axis and q.length>=cfg.min_pipe and
                       min(rim[0 if t.axis=='H' else 1],p[0 if t.axis=='H' else 1])<q.c<max(rim[0 if t.axis=='H' else 1],p[0 if t.axis=='H' else 1]) and
                       q.a+cfg.align<t.c<q.b-cfg.align for q in strokes):continue
            if evidence=='DASH_PHASE_REVIEW' and not node_box(b):
                lo,hi=sorted((rim[0],p[0]) if t.axis=='H' else (rim[1],p[1]))
                if raw_crossing_bands(ink,t.axis,t.c,lo+2,hi-2,cfg):continue
            if not b.text and (len(t.strokes)<3 or b.circle_score<.76 or evidence!='RIM_ALIGNED'): continue

            segs=[(strokes[sid].a,strokes[sid].b,strokes[sid].c) for sid in t.strokes]
            ring=ring_check(b,t.axis,rim,segs,ink,cfg,evidence,
                            short_supported=t.kind=='SHORT_RECOVERY_REVIEW' and bool((graph or {}).get(t.tid)))
            if ring is None:continue
            rings=ring.pop('rings',[])
            possible.append((delta,PortHit(b.bubble_id,t.tid,None,rim,ang,p,rings,evidence,'DASHED',**ring)))
        for s in strokes:
            if b.function=='external signal connector':continue
            if s.sid in used or s.sid in bridge_ids: continue
            hit=candidate_port(b,s.axis,s.a,s.b,s.c,ink,cfg)
            if hit is None: continue
            delta,rim,p,ang,rings,evidence=hit
            if not b.text or evidence!='RIM_ALIGNED' or delta>cfg.near or s.length<max(3,.4*b.radius): continue
            end,kind,target=clip_solid(s,p,bubbles,b.bubble_id,strokes,cfg,equipment,offpage,ink)
            if xy_dist(p,end)<2: continue
            if kind in ('UNRESOLVED_ENDPOINT','LONG_SOLID_TRUNCATED_REVIEW','AMBIGUOUS_TERMINAL_REVIEW','EQUIPMENT_BOX_REVIEW'):continue
            lo,hi=sorted((p[0],end[0]) if s.axis=='H' else (p[1],end[1]))
            ring=ring_check(b,s.axis,rim,[(lo,hi,s.c)],ink,cfg,evidence,short_supported=True)
            if ring is None:continue
            rings=ring.pop('rings',[])
            possible.append((delta+cfg.near,PortHit(b.bubble_id,None,s.sid,rim,ang,p,rings,evidence,'SOLID_MEASUREMENT_REVIEW',end,target if kind=='INSTRUMENT_CONTACT_REVIEW' else '',kind,**ring)))

        chosen=[]
        for _,p in sorted(possible,key=lambda x:x[0]):
            if any(xy_dist(p.rim,q.rim)<=max(2,cfg.align+1) and (node_box(b) or min(abs(p.angle-q.angle),360-abs(p.angle-q.angle))<18) for q in chosen): continue
            chosen.append(p)
        ports.extend(chosen)
    return ports

def active_components(tracks,graph,ports):

    seen=set(); components=[]
    for p in ports:
        if p.track_id is None or p.track_id in seen: continue
        seed=p.track_id; queue=deque([seed]); seen.add(seed); component=[]
        while queue:
            i=queue.popleft(); component.append(i)
            for j in sorted(graph[i]):
                if j not in seen: seen.add(j); queue.append(j)
        components.append(sorted(component))
    return components

def short_terminal_path(p,t,strokes,used,bridge_ids,bubbles,cfg,equipment,offpage,ink=None):

    allowed=[s for s in strokes if s.sid not in used and s.sid not in bridge_ids and s.length<=max(5,round(2.3*cfg.radius))]
    terminal_types={'ACTUATOR_COORDINATE_CONTACT','ACTUATOR_GEOMETRY_REVIEW','INSTRUMENT_CONTACT_REVIEW','OFFPAGE_CONNECTOR_REVIEW'}
    along=lambda q:q[0] if t.axis=='H' else q[1]
    forward=1 if along(p)>(t.a+t.b)/2 else -1
    stack=[(p,[],0.,0,t.axis)];options=[]
    while stack:
        at,path,cost,turns,axis=stack.pop()
        if len(path)>=3:continue
        for s in allowed:
            if any(z['stroke']==s.sid for z in path):continue
            for start,end in (s.ends(),s.ends()[::-1]):
                dist=xy_dist(at,start)
                if dist>cfg.corner or cost+dist+s.length>5*cfg.radius:continue
                if any(node_crosses(b,at,start) for b in bubbles):continue
                if s.axis==axis:
                    transverse=abs(start[1]-at[1]) if axis=='H' else abs(start[0]-at[0])
                    if transverse>cfg.align:continue
                nt=turns+(s.axis!=axis)
                if nt>2:continue
                if not path and s.axis==t.axis and (along(end)-along(start))*forward<=0:continue
                if path:
                    prev=path[-1]['start'];v=(at[0]-prev[0],at[1]-prev[1]);u=(end[0]-start[0],end[1]-start[1])
                    if v[0]*u[0]+v[1]*u[1]<0:continue
                ep,k,target=clip_solid(s,start,bubbles,'',strokes,cfg,equipment,offpage,ink)
                if xy_dist(start,ep)<2:continue

                if k=='PROCESS_CONTACT_REVIEW':continue
                seg=dict(stroke=s.sid,start=list(start),endpoint=list(ep));new=path+[seg]
                score=cost+dist+s.length+.6*cfg.radius*(s.axis!=axis)
                if k in terminal_types:options.append((score,new,k,target,ep));continue
                if k in ('UNRESOLVED_ENDPOINT','LONG_SOLID_TRUNCATED_REVIEW') and xy_dist(ep,end)<=cfg.align:
                    stack.append((end,new,score,nt,s.axis))
    if not options:return None
    options.sort(key=lambda z:z[0]);best=options[0]
    if any(z[2:4]!=best[2:4] and z[0]-best[0]<cfg.near for z in options[1:]):return None
    _,path,k,target,ep=best
    return dict(endpoint=list(ep),kind=k,target=target,lead_segments=path,review='SHORT_TERMINAL_PATH_REVIEW')

def aligned_actuator_terminal(p,t,equipment,cfg):
    axis=t.axis; z=p[0] if axis=='H' else p[1]; sign=1 if z>(t.a+t.b)/2 else -1
    opts=[]
    for o in equipment:
        if 'actuator' not in o:continue
        q=tuple(o['actuator']); along,ac=(q[0],q[1]) if axis=='H' else (q[1],q[0])
        gap=sign*(along-z)
        if 0<=gap<=min(cfg.port_gap,max(cfg.near,round(1.35*t.dash_gap+2))) and abs(ac-t.c)<=cfg.align+1:
            opts.append((xy_dist(p,q),o))
    opts.sort(key=lambda v:v[0])
    if not opts or len(opts)>1 and opts[1][0]-opts[0][0]<=cfg.align:return None
    o=opts[0][1]
    return ('ACTUATOR_GEOMETRY_REVIEW' if o.get('automatic') else 'ACTUATOR_COORDINATE_CONTACT',o['tag'] or o['type'])

def recover_terminals(tracks,components,ports,strokes,used,bridge_ids,links,bubbles,cfg,equipment,offpage,ink=None):

    attached=defaultdict(list)
    for p in ports:
        if p.track_id is not None: attached[p.track_id].append(p.point)
    pivots=defaultdict(list)
    for l in links:
        if l['kind'] in ('COLLINEAR_DASH_PHASE','MISSING_DASH_REVIEW','PROCESS_CROSSING_GAP_REVIEW'):
            a,b=tracks[l['a']],tracks[l['b']]
            p,q=min(((p,q) for p in a.ends() for q in b.ends()),key=lambda z:xy_dist(*z))
            pivots[a.tid].append(p);pivots[b.tid].append(q)
        else:
            pivots[l['a']].append(l['xy']); pivots[l['b']].append(l['xy'])

    for l in links:
        if l['bridge_stroke'] is not None:
            for i in (l['a'],l['b']): pivots[i].extend(strokes[l['bridge_stroke']].ends())
    terminals=[]
    for ci,comp in enumerate(components):
        for i in comp:
            t=tracks[i]
            for p in t.ends():
                if any(xy_dist(p,q)<=cfg.corner for q in attached[i]+pivots[i]): continue
                kind,target=terminal_match(p,equipment,offpage,cfg)
                if kind=='UNRESOLVED_ENDPOINT':
                    extra=aligned_actuator_terminal(p,t,equipment,cfg)
                    if extra:kind,target=extra
                if kind!='UNRESOLVED_ENDPOINT':
                    terminals.append(dict(network=ci,track=i,endpoint=list(p),kind=kind,target=target)); continue
                opts=[]
                for s in strokes:
                    if s.sid in used or s.sid in bridge_ids or s.length>cfg.max_solid: continue
                    if s.axis==t.axis and abs(s.c-t.c)>cfg.align:continue
                    if s.axis!=t.axis and s.length>2*cfg.radius:continue
                    a,z=s.ends(); start=min((a,z),key=lambda q:xy_dist(p,q)); end=z if start==a else a
                    if xy_dist(start,p)>cfg.near: continue

                    along=lambda q:q[0] if t.axis=='H' else q[1]
                    if s.axis==t.axis and (along(end)-along(p))*(along(p)-(t.a+t.b)/2)<=0: continue
                    ep,k,tgt=clip_solid(s,start,bubbles,'',strokes,cfg,equipment,offpage,ink)
                    if s.axis!=t.axis and k not in ('ACTUATOR_COORDINATE_CONTACT','ACTUATOR_GEOMETRY_REVIEW','INSTRUMENT_CONTACT_REVIEW','OFFPAGE_CONNECTOR_REVIEW'):continue
                    if xy_dist(start,ep)<2 or k in ('UNRESOLVED_ENDPOINT','LONG_SOLID_TRUNCATED_REVIEW','AMBIGUOUS_TERMINAL_REVIEW'): continue
                    opts.append((xy_dist(start,p),s.sid,start,ep,k,tgt))
                if opts:
                    _,sid,start,end,k,tgt=min(opts,key=lambda q:q[:2]); terminals.append(dict(network=ci,track=i,endpoint=list(end),kind=k,target=tgt,stroke=sid,start=list(start)))
                else:
                    path=short_terminal_path(p,t,strokes,used,bridge_ids,bubbles,cfg,equipment,offpage,ink)
                    if path:terminals.append(dict(network=ci,track=i,**path))
                    else:terminals.append(dict(network=ci,track=i,endpoint=list(p),kind='UNRESOLVED_ENDPOINT',target=''))
    return terminals

def color_at(i):

    hsv=np.uint8([[[int((105+i*68.754)%180),220,210]]]); return tuple(int(v) for v in cv2.cvtColor(hsv,cv2.COLOR_HSV2BGR)[0,0])

def solve_geometry(ink,bubbles,equipment=None,offpage=None,radius=None,exclusion=None):
    equipment=equipment or []; offpage=offpage or []
    known=[b.radius for b in bubbles if b.text and b.shape=='circle' and b.function!='motor terminal']
    cfg=Settings(float(radius or (statistics.median(known) if known else statistics.median([b.radius for b in bubbles]) if bubbles else 10)))
    valve_exclusion=1-mask_valve_symbols(np.ones_like(ink),equipment)
    graph_exclusion=valve_exclusion if exclusion is None else np.maximum(exclusion,valve_exclusion)
    strokes=extract_strokes(mask_valve_symbols(mask_circles(ink,bubbles),equipment),cfg)
    auto_actuators=[p for p in actuator_candidates(ink,strokes,cfg) if not any(node_contains(b,p,cfg.align) for b in bubbles)]
    equipment=list(equipment)+[dict(box=[x-cfg.near,y-cfg.near,x+cfg.near,y+cfg.near],actuator=[x,y],tag=f'ACTUATOR_CANDIDATE_{i+1}',type='valve_actuator',automatic=True) for i,(x,y) in enumerate(auto_actuators) if not any('actuator' in o and xy_dist((x,y),o['actuator'])<=cfg.near for o in equipment)]
    tracks,used=make_tracks(strokes,cfg)
    graph,links,crossings,bridge_ids=track_graph(tracks,strokes,ink,cfg,used,bubbles,graph_exclusion,equipment)
    recover_supported_short_marks(tracks,strokes,used,graph,links,bridge_ids,bubbles,ink,cfg,equipment,offpage,graph_exclusion)
    recover_long_track_end_elbows(tracks,strokes,used,graph,links,bridge_ids,bubbles,ink,cfg,graph_exclusion)
    ports=find_ports(bubbles,tracks,strokes,used,bridge_ids,ink,cfg,equipment,offpage,exclusion,graph)

    motors={b.bubble_id for b in bubbles if b.function=='motor terminal'}
    valve_ports=detect_valve_signal_ports(equipment,tracks,strokes,graph,bubbles,ink,cfg,exclusion)
    comps=active_components(tracks,graph,[p for p in ports if p.bubble_id not in motors]+[PortHit(v['valve_id'],v['track_id'],None,tuple(v['actuator']),v['angle'],tuple(v['track_endpoint']),[],v['evidence'],'VALVE_SEED') for v in valve_ports])
    active={i for comp in comps for i in comp}
    ports=[p for p in ports if p.bubble_id not in motors or p.track_id in active]
    terminals=recover_terminals(tracks,comps,ports,strokes,used,bridge_ids,links,bubbles,cfg,equipment,offpage,ink)
    owner={i:j for j,c in enumerate(comps) for i in c}

    for v in valve_ports:
        i=v['track_id']; j=owner[i]
        terminals=[t for t in terminals if not (t['track']==i and xy_dist(t['endpoint'],v['track_endpoint'])<=cfg.near and (t['kind']=='UNRESOLVED_ENDPOINT' or t.get('target')==v['valve_id']))]
        terminals.append(dict(network=j,track=i,endpoint=v['track_endpoint'],kind='VALVE_DOUBLE_RING_REVIEW',target=v['valve_id'],actuator=v['actuator'],evidence=v['evidence']))

    uf=UnionFind([b.bubble_id for b in bubbles]+[f'N{j+1:03d}' for j in range(len(comps))])
    for p in ports:
        if p.track_id in owner: uf.union(p.bubble_id,f'N{owner[p.track_id]+1:03d}')
        if p.target_bubble: uf.union(p.bubble_id,p.target_bubble)
    for t in terminals:
        if t['kind']=='INSTRUMENT_CONTACT_REVIEW' and t['target'] in uf.parent: uf.union(f'N{t["network"]+1:03d}',t['target'])
    shown={b.bubble_id for b in bubbles if b.text and b.bubble_id not in motors}|{p.bubble_id for p in ports}
    shown|={p.target_bubble for p in ports if p.target_bubble}
    for t in terminals:
        if t['kind']=='INSTRUMENT_CONTACT_REVIEW' and t['target'] in uf.parent: shown.add(t['target'])
    groups={}; bubble_groups={}; net_groups={}
    for key in sorted(shown)+[f'N{j+1:03d}' for j in range(len(comps))]:
        root=uf.find(key)
        if root not in groups: groups[root]=f'G{len(groups)+1:03d}'
        if key in shown: bubble_groups[key]=groups[root]
        else: net_groups[key]=groups[root]
    for p in ports: p.group=bubble_groups[p.bubble_id]
    return dict(cfg=cfg,strokes=strokes,tracks=tracks,ports=ports,components=comps,owner=owner,links=links,crossings=crossings,terminals=terminals,bubble_groups=bubble_groups,net_groups=net_groups,equipment=equipment,valve_ports=valve_ports)

def save_table(path,rows,headers=None):
    headers=headers or list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        if not headers: return
        writer=csv.DictWriter(f,fieldnames=headers,extrasaction='ignore');writer.writeheader()
        for row in rows:
            writer.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict,tuple)) else v for k,v in row.items()})

def draw_stroke(image,ink,p,q,color,width=3,observed_only=True):

    h,w=ink.shape; pad=width+3
    x0=max(0,min(p[0],q[0])-pad);y0=max(0,min(p[1],q[1])-pad)
    x1=min(w,max(p[0],q[0])+pad+1);y1=min(h,max(p[1],q[1])+pad+1)
    if x1<=x0 or y1<=y0:return
    m=np.zeros((y1-y0,x1-x0),np.uint8)
    cv2.line(m,(p[0]-x0,p[1]-y0),(q[0]-x0,q[1]-y0),1,width)
    if observed_only:
        m &= cv2.dilate(ink[y0:y1,x0:x1],np.ones((3,3),np.uint8))
    image[y0:y1,x0:x1][m>0]=color

def export_results(original,ink,bubbles,solution,out,offpage,equipment):
    out.mkdir(parents=True,exist_ok=True)
    equipment=solution['equipment']
    cfg=solution['cfg']; strokes=solution['strokes'];tracks=solution['tracks'];ports=solution['ports'];comps=solution['components'];owner=solution['owner'];links=solution['links']; terminals=solution['terminals'];bg=solution['bubble_groups'];ng=solution['net_groups']
    colors={g:color_at(i) for i,g in enumerate(sorted(set(bg.values())|set(ng.values())))}
    base=original.copy(); ring=original.copy(); review_points=[]; stroke_rows=[]; track_rows=[]; gap_rows=[]; port_rows=[]; network_rows=[]; bubble_rows=[]; terminal_rows=[]; crossing_rows=[]
    thickness=max(2,round(.23*cfg.radius)); stroke_seen=set()
    def record(sid,p,q,g,n,kind):
        key=(sid,tuple(sorted((tuple(p),tuple(q)))),g)
        if key in stroke_seen:return
        stroke_seen.add(key);draw_stroke(base,ink,tuple(p),tuple(q),colors[g],thickness)
        stroke_rows.append(dict(stroke_id=sid,display_group=g,network_id=n,kind=kind,x1=p[0],y1=p[1],x2=q[0],y2=q[1],geometry_source='FITTED_ORIGINAL_INK_CENTERLINE'))
    for j,comp in enumerate(comps):
        n=f'N{j+1:03d}';g=ng[n]
        for i in comp:
            t=tracks[i]
            track_rows.append(dict(track_id=i,network_id=n,display_group=g,axis=t.axis,start=t.ends()[0],end=t.ends()[1],dash_length=t.dash_length,dash_gap=t.dash_gap,stroke_ids=t.strokes,evidence='REPEATED_DASH' if len(t.strokes)>=3 else 'TWO_MARK_REVIEW' if len(t.strokes)==2 else 'SHORT_ANCHORED_MARK_REVIEW'))
            for sid in t.strokes:record(sid,*strokes[sid].ends(),g,n,'DASHED' if len(t.strokes)>=2 else 'SHORT_ANCHORED_MARK_REVIEW')
            for a,b in zip(t.strokes,t.strokes[1:]):
                sa,sb=strokes[a],strokes[b];gap_rows.append(dict(network_id=n,track_id=i,start=sa.point(sa.b),end=sb.point(sb.a),blank_length_px=sb.a-sa.b-1,observed=False,evidence='DASH_PHASE_INFERRED'))
        ps=[p for p in ports if p.track_id in comp]
        ids=sorted({p.bubble_id for p in ps}|{t['target'] for t in terminals if t['network']==j and t['kind']=='INSTRUMENT_CONTACT_REVIEW'})
        network_rows.append(dict(network_id=n,display_group=g,track_ids=comp,instrument_ids=ids,color_hex='#%02X%02X%02X'%colors[g][::-1],review_required=True))
    link_rows=[]
    for l in links:
        if l['a'] not in owner or l['b'] not in owner:continue
        n=f'N{owner[l["a"]]+1:03d}';g=ng[n]
        link_rows.append({**l,'network_id':n,'display_group':g})
        if l['bridge_stroke'] is not None:
            s=strokes[l['bridge_stroke']];record(s.sid,*s.ends(),g,n,'SHORT_ELBOW')
        if l['kind'] in ('COLLINEAR_DASH_PHASE','MISSING_DASH_REVIEW','PROCESS_CROSSING_GAP_REVIEW'):
            a,b=tracks[l['a']],tracks[l['b']];p,q=min(((p,q) for p in a.ends() for q in b.ends()),key=lambda z:xy_dist(*z));gap_rows.append(dict(network_id=n,track_id=a.tid,start=p,end=q,blank_length_px=max(0,round(xy_dist(p,q))-1),observed=False,evidence=l['kind']))
        if l['review']:review_points.append((tuple(l['xy']),l['kind']))
    for i,p in enumerate(ports,1):
        n=f'N{owner[p.track_id]+1:03d}' if p.track_id in owner else f'M{i:03d}'
        g=p.group; row=asdict(p);row.update(port_id=f'P{i:03d}',network_id=n,display_group=g);port_rows.append(row)
        if p.stroke_id is not None and p.terminal:
            record(p.stroke_id,p.point,p.terminal,g,n,p.kind)
            kind,target=terminal_match(p.terminal,equipment,offpage,cfg)
            if p.terminal_kind=='INSTRUMENT_CONTACT_REVIEW': kind,target=p.terminal_kind,p.target_bubble
            elif kind=='UNRESOLVED_ENDPOINT':kind=p.terminal_kind
            terminal_rows.append(dict(network_id=n,display_group=g,source_instrument=p.bubble_id,endpoint=list(p.terminal),kind=kind,target=target))
        cv2.circle(ring,p.rim,max(2,thickness),colors[g],-1,cv2.LINE_AA)
        if p.evidence!='RIM_ALIGNED':review_points.append((p.rim,p.evidence))
    for t in terminals:
        n=f'N{t["network"]+1:03d}';g=ng[n];terminal_rows.append({**t,'network_id':n,'display_group':g})
        if 'stroke' in t:record(t['stroke'],tuple(t['start']),tuple(t['endpoint']),g,n,'TERMINAL_LEAD_REVIEW')
        for lead in t.get('lead_segments',[]):record(lead['stroke'],tuple(lead['start']),tuple(lead['endpoint']),g,n,'SHORT_TERMINAL_PATH_REVIEW')
        if t['kind']!='ACTUATOR_COORDINATE_CONTACT':review_points.append((tuple(t['endpoint']),t['kind']))
    for b in bubbles:
        if b.bubble_id not in bg:continue
        x,y,r=round(b.cx),round(b.cy),round(b.radius);g=bg[b.bubble_id];c=colors[g]
        if node_box(b):
            x1,y1,x2,y2=map(int,b.box);cv2.rectangle(base,(x1,y1),(x2,y2),c,thickness,cv2.LINE_AA);cv2.rectangle(ring,(x1,y1),(x2,y2),c,1,cv2.LINE_AA)
        else:
            cv2.circle(base,(x,y),r+max(1,thickness//2),c,thickness,cv2.LINE_AA)
            cv2.circle(ring,(x,y),r,c,1,cv2.LINE_AA)
            ri,ro=controller_ring_radii(b,cfg)
            cv2.circle(ring,(x,y),round(ri),(220,115,35),1,cv2.LINE_AA)
            cv2.circle(ring,(x,y),round(ro),(30,155,235),1,cv2.LINE_AA)
            for port in ports:
                if port.bubble_id!=b.bubble_id:continue
                for xx,yy in port.annulus_points:ring[yy,xx]=c
                cv2.circle(ring,port.point,max(2,thickness//2),c,-1,cv2.LINE_AA)
        row=asdict(b);row.update(display_group=g,color_hex='#%02X%02X%02X'%c[::-1],network_ids=sorted({p['network_id'] for p in port_rows if p['bubble_id']==b.bubble_id}));bubble_rows.append(row)
    review=base.copy()
    for z in solution['crossings']:
        if z['a'] not in owner or z['b'] not in owner:continue
        row={**z,'network_a':f'N{owner[z["a"]]+1:03d}','network_b':f'N{owner[z["b"]]+1:03d}'};crossing_rows.append(row)
        if z['kind']=='CROSSING_NOT_JOINED':cv2.circle(review,(z['x'],z['y']),max(3,round(.35*cfg.radius)),(0,130,255),1,cv2.LINE_AA)
    for p,kind in review_points:cv2.circle(review,p,max(2,round(.27*cfg.radius)),(0,125,255),1,cv2.LINE_AA)
    for b in offpage:cv2.rectangle(review,tuple(b[:2]),tuple(b[2:]),(155,155,155),1)
    image_save(out/'controller_seed_traces.png',base);image_save(out/'controller_ring_ports.png',ring);image_save(out/'controller_double_ring_review.png',ring);image_save(out/'controller_tracing_review.png',review);image_save(out/'black_ink_source.png',np.where(ink,0,255).astype(np.uint8))
    group_rows=[dict(display_group=g,color_hex='#%02X%02X%02X'%colors[g][::-1],instrument_ids=sorted(k for k,v in bg.items() if v==g),signal_network_ids=sorted(k for k,v in ng.items() if v==g)) for g in sorted(colors)]
    for name,rows,headers in [('instruments',bubble_rows,['bubble_id','text','cx','cy','radius','status','display_group','color_hex']),('controller_ports',port_rows,['port_id','bubble_id','network_id','display_group','rim','angle','evidence','kind']),('signal_tracks',track_rows,['track_id','network_id','display_group','axis','start','end']),('signal_observed_strokes',stroke_rows,['stroke_id','network_id','display_group','kind','x1','y1','x2','y2']),('signal_gaps_review',gap_rows,['network_id','track_id','start','end','blank_length_px','observed']),('signal_networks',network_rows,['network_id','display_group','track_ids','instrument_ids']),('junctions_review',link_rows,['a','b','xy','kind','review','network_id']),('crossing_review',crossing_rows,['x','y','network_a','network_b','kind']),('controller_equipment_connections_review',terminal_rows,['network_id','display_group','endpoint','kind','target']),('controller_color_groups',group_rows,['display_group','color_hex','instrument_ids','signal_network_ids'])]:
        save_table(out/(name+'.csv'),rows,None if rows else headers)
    graph=dict(schema_version='REV14.0',coordinate_system='original_image_pixels_top_left',image_size=[original.shape[1],original.shape[0]],settings=vars(cfg),instruments=bubble_rows,ports=port_rows,tracks=track_rows,observed_strokes=stroke_rows,inferred_gaps=gap_rows,junctions=link_rows,crossings=crossing_rows,networks=network_rows,display_groups=group_rows,terminals=terminal_rows,offpage_candidates=offpage,notes=['Display colors group controllers connected through candidate signal paths; they are not proof of one physical signal net.','Review geometry and endpoint associations against the PFD legend and source drawing.','Only fitted observed strokes are colored; inferred dash gaps are not painted.','Circular controller ports are evaluated using two external rings on their fitted signal centerlines; rings may fall in white dash phases. Annulus evidence and review exceptions are recorded per port.'])
    (out/'controller_signal_graph.json').write_text(json.dumps(graph,indent=2,ensure_ascii=False),encoding='utf-8')
    summary=dict(circle_candidates=len(bubbles),recognized_instruments=sum(bool(b.text) and b.function!='external signal connector' for b in bubbles),displayed_instruments=sum(row['function']!='external signal connector' for row in bubble_rows),port_candidates=len(ports),observed_ports=sum(p.evidence=='RIM_ALIGNED' for p in ports),phase_gap_review_ports=sum(p.evidence=='DASH_PHASE_REVIEW' for p in ports),dashed_networks=len(comps),display_groups=len(group_rows),observed_strokes=len(stroke_rows),crossings=len(crossing_rows),junctions=len(link_rows),unresolved_endpoints=sum(t['kind']=='UNRESOLVED_ENDPOINT' for t in terminal_rows),coordinate_system='original_image_pixels')
    summary['controller_annulus_ports']=sum(p.annulus_ink>0 for p in ports)
    summary['controller_both_ring_ports']=sum(p.ring_evidence=='BOTH_RINGS_INK' for p in ports)
    (out/'results.json').write_text(json.dumps(summary,indent=2),encoding='utf-8');return summary

def detect_lower_grid_start(ink):
    h,w=ink.shape
    if h<350 or w<500:return None
    region_w=int(.82*w)
    hline=cv2.morphologyEx(ink,cv2.MORPH_OPEN,np.ones((1,max(55,w//20)),np.uint8))
    rows=np.flatnonzero((np.arange(h)>=int(.65*h))&(hline[:,:region_w].sum(axis=1)>.22*w))
    for y in rows:
        crop=ink[int(y):min(h,int(y)+max(100,int(.11*h))),:region_w]
        length=max(20,round(.028*h))
        vline=cv2.morphologyEx(crop,cv2.MORPH_OPEN,np.ones((length,1),np.uint8))
        cols=np.flatnonzero(vline.sum(axis=0)>=length)
        distinct=[]
        for x in cols:
            if not distinct or x-distinct[-1]>max(4,w//300):distinct.append(x)
        if len(distinct)>=9:return int(y)-3
    return None

def table_regions(ink):

    h,w=ink.shape
    hl=cv2.morphologyEx(ink,cv2.MORPH_OPEN,np.ones((1,max(20,round(.023*w))),np.uint8))
    vl=cv2.morphologyEx(ink,cv2.MORPH_OPEN,np.ones((max(14,round(.025*h)),1),np.uint8))
    grid=cv2.dilate(hl|vl,np.ones((3,3),np.uint8))
    n,lab,st,_=cv2.connectedComponentsWithStats(grid,8)
    boxes=[]
    for x,y,bw,bh,area in st[1:]:
        x,y,bw,bh=map(int,(x,y,bw,bh))
        if bw<.075*w or bh<.065*h or bw>.90*w or bh>.80*h:continue
        H=hl[y:y+bh,x:x+bw];V=vl[y:y+bh,x:x+bw]
        rows=np.flatnonzero(H.sum(axis=1)>=.58*bw)
        cols=np.flatnonzero(V.sum(axis=0)>=.52*bh)
        def groups(a):return len(a)>0 and 1+int(np.count_nonzero(np.diff(a)>3)) or 0
        if groups(rows)>=5 and groups(cols)>=3:
            boxes.append([x,y,x+bw,y+bh])
    return boxes

def core_exclusion(ink,roi=None,auto=True):
    h,w=ink.shape;box=[0,0,w,h]; reason='FULL_IMAGE';tables=[]
    if roi:
        box=[round(roi[0]*w),round(roi[1]*h),round(roi[2]*w),round(roi[3]*h)];reason='MANUAL_ROI'
    elif auto and min(h,w)>=350:

        vclean=cv2.morphologyEx(ink,cv2.MORPH_CLOSE,np.ones((max(5,round(.006*h))|1,1),np.uint8))
        vr=cv2.morphologyEx(vclean,cv2.MORPH_OPEN,np.ones((max(30,int(.45*h)),1),np.uint8))
        hr=cv2.morphologyEx(ink,cv2.MORPH_OPEN,np.ones((1,max(30,int(.67*w))),np.uint8))
        cols=np.flatnonzero(vr.sum(axis=0)>.70*h)
        rows=np.flatnonzero(hr.sum(axis=1)>.70*w)
        right=[int(x) for x in cols if .62*w<x<.90*w]
        top=[int(y) for y in rows if y<.055*h]
        bottom=[int(y) for y in rows if y>.94*h]
        if right and top and bottom:
            x2=min(right)-max(2,round(.002*w));x1=max([int(x) for x in cols if .005*w<x<.045*w] or [0])+3

            y1=max(max(top)+3,round(.063*h));y2=min(bottom)-3
            box=[x1,y1,x2,y2];reason='AUTO_SHEET_FRAME'
    if auto:

        x1,y1,x2,y2=box;local=ink[y1:y2,x1:x2]
        if local.size:
            tables=[[a+x1,b+y1,c+x1,d+y1] for a,b,c,d in table_regions(local)]

            bottoms=[z for z in tables if z[1]>.58*h and z[2]-z[0]>.35*(x2-x1)]
            if bottoms:
                cut=min(z[1] for z in bottoms)-2
                slab=ink[max(y1,cut-round(.075*h)):cut,x1:x2]
                if slab.size:
                    line=cv2.morphologyEx(slab,cv2.MORPH_OPEN,np.ones((1,max(24,round(.045*w))),np.uint8))
                    active=np.flatnonzero(line.sum(1)>=max(24,.045*w))
                    if len(active):cut=min(cut,max(y1,cut-len(slab)+int(active[-1])+round(.020*h)))
                box[3]=min(box[3],cut)
    mask=np.ones_like(ink);x1,y1,x2,y2=box;mask[y1:y2,x1:x2]=0
    for a,b,c,d in tables:
        mask[max(0,b-2):min(h,d+2),max(0,a-2):min(w,c+2)]=1
    return mask,dict(roi_pixels=box,region_reason=reason,excluded_tables=tables,auto_enabled=auto)

def get_reader(gpu=False):
    import easyocr
    global _READER_CACHE
    if '_READER_CACHE' not in globals():_READER_CACHE={}
    if bool(gpu) not in _READER_CACHE:_READER_CACHE[bool(gpu)]=easyocr.Reader(['en'],gpu=gpu)
    return _READER_CACHE[bool(gpu)]

def control_block_candidates(ink,r):

    contours,_=cv2.findContours(ink,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    boxes=[]
    for c in contours:
        x,y,w,h=cv2.boundingRect(c)
        if not (3*r<=w<=16*r and 1.1*r<=h<=6*r and 1.25<=w/h<=8):continue
        if abs(cv2.contourArea(c))<.72*w*h:continue
        poly=cv2.approxPolyDP(c,.025*cv2.arcLength(c,True),True)
        if len(poly)!=4:continue
        box=[max(0,x-1),max(0,y-1),min(ink.shape[1]-1,x+w),min(ink.shape[0]-1,y+h)]
        if any(max(abs(a-b) for a,b in zip(box,z))<=max(3,.3*r) for z in boxes):continue
        boxes.append(box)
    return boxes

def detect_control_blocks(original,ink,r,gpu=False):
    reader=get_reader(gpu);result=[]
    gray=cv2.cvtColor(original,cv2.COLOR_BGR2GRAY)
    for box in control_block_candidates(ink,r):
        x,y,z,w=box;pad=max(1,round(.12*r));crop=gray[y+pad:w-pad+1,x+pad:z-pad+1]
        if not crop.size:continue
        crop=cv2.resize(crop,None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC)
        try:found=reader.readtext(crop,detail=1,paragraph=False,allowlist='ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz- /')
        except Exception as e:print('Control block OCR warning:',e);continue
        found=sorted(found,key=lambda k:(min(pt[1] for pt in k[0]),min(pt[0] for pt in k[0])))
        text=' '.join(str(k[1]).upper() for k in found if float(k[2])>=.28)
        clean=re.sub(r'[^A-Z]','',text)

        if not ('CONTROL' in clean and any(q in clean for q in ('ANTISURGE','PERFORMANCE','SPEED','CAPACITY','PRESSURE','FLOW','LEVEL','TEMPERATURE','COMPRESSOR','RATIO','ONOFF','LOAD'))) and clean not in ('CONTROL','ONOFFCONTROL'):continue
        confidence=float(np.mean([k[2] for k in found])) if found else 0.
        if confidence<.40:continue
        result.append(Bubble((x+z)/2,(y+w)/2,r,1.,text,confidence,'easyocr_block','functional control','control block','CONFIRMED_BLOCK',f'CB{len(result)+1:03d}',shape='rectangle',box=box))
    selected=[]
    for b in sorted(result,key=lambda z:-z.text_confidence):
        x,y,z,w=b.box
        def overlap(o):
            a,c,d,e=o.box;inter=max(0,min(z,d)-max(x,a))*max(0,min(w,e)-max(y,c))
            return inter/max(1,min((z-x)*(w-y),(d-a)*(e-c)))
        if not any(overlap(o)>.80 for o in selected):selected.append(b)
    return selected

def filter_instrument_context(bubbles,candidates,ink,r,offpage):

    ref=[b.radius for b in bubbles if b.shape=='circle' and b.function!='motor terminal'
         and b.text_confidence>=.60 and b.circle_score>=.65]
    prior=statistics.median(ref) if len(ref)>=4 else None

    text_boxes=list(offpage)
    h,w=ink.shape
    for x,y,z,v in control_block_candidates(ink,r):
        if z-x<4.0*r or v-y>3.2*r or (z-x)/max(1,v-y)<2.3:continue
        if not (x<.16*w or x>.62*w):continue
        patch=ink[y+2:v-1,x+2:z-1]
        if patch.size and .035<patch.mean()<.42:text_boxes.append([x,y,z,v])
    result=[]
    for b in bubbles:
        if b.ocr_source=='manual_annotation':result.append(b);continue
        if any(x1+1<b.cx<x2-1 and y1+1<b.cy<y2-1 for x1,y1,x2,y2 in text_boxes):
            b.status='REJECT_CONNECTOR_TEXT';continue
        if prior is not None and b.function!='motor terminal' and b.radius<.72*prior:

            b.status='REVIEW_SMALL_CIRCLE';continue
        if b.function=='motor terminal' and prior is not None and b.radius<.46*prior:
            b.status='REVIEW_SMALL_MOTOR';continue
        result.append(b)
    return result

def protected_text_ink(ink,box,cfg):

    h,w=ink.shape; x,y,z,v=map(int,box);pad=max(2,cfg.align+1)
    a,b,c,d=max(0,x-pad),max(0,y-pad),min(w,z+pad+1),min(h,v+pad+1)
    crop=ink[b:d,a:c];out=np.zeros_like(crop)
    if not crop.size:return (a,b,c,d),out
    n,l,st,_=cv2.connectedComponentsWithStats(crop,8)
    for i in range(1,n):
        xx,yy,bw,bh,area=map(int,st[i]); gx,gy=xx+a,yy+b
        if xx==0 or yy==0 or xx+bw==crop.shape[1] or yy+bh==crop.shape[0]:continue
        if gx<x-pad or gy<y-pad or gx+bw>z+pad+1 or gy+bh>v+pad+1:continue
        if bw>max(2.0*cfg.radius,.9*(z-x)) or bh>1.7*cfg.radius:continue

        if max(bw,bh)>=cfg.min_stroke and min(bw,bh)<=max(2,round(.14*cfg.radius)) and max(bw,bh)>=2.6*min(bw,bh):continue
        out[l==i]=1
    return (a,b,c,d),out

def mask_noninstrument_text(original,ink,bubbles,r,gpu=False):

    reader=get_reader(gpu);cfg=Settings(r);h,w=ink.shape
    tile=max(640,min(1500,round(95*r))); overlap=max(48,round(5*r)); step=max(1,tile-overlap)
    textmask=np.zeros_like(ink);rows=[]
    for y in range(0,h,step):
        for x in range(0,w,step):
            z,v=min(w,x+tile),min(h,y+tile)
            local=ink[y:v,x:z]
            if local.size==0 or local.mean()<.0008:continue
            gray=cv2.cvtColor(original[y:v,x:z],cv2.COLOR_BGR2GRAY)
            try:
                found=reader.readtext(gray,detail=1,paragraph=False,decoder='greedy',
                                      min_size=max(5,round(.55*r)),canvas_size=1800,mag_ratio=1.25)
            except Exception as e:
                print('Text-mask OCR warning:',e);continue
            for poly,txt,conf in found:
                txt=str(txt).strip().upper();conf=float(conf)
                compact=re.sub(r'\s+','',txt)

                if conf<.60 or sum(ch.isalnum() for ch in compact)<3:continue
                if not (re.search(r'[A-Z]{3}',compact) or re.search(r'\d{2,}',compact) or re.fullmatch(r'\d+\.\d+',compact)):continue
                pts=np.asarray(poly,float);a,b=np.floor(pts.min(0)).astype(int);c,d=np.ceil(pts.max(0)).astype(int)
                box=[int(a+x),int(b+y),int(c+x),int(d+y)]
                if any(box_distance((q.cx,q.cy),box)<=q.radius for q in bubbles):continue
                if any(max(abs(k-j) for k,j in zip(row['box'],box))<=cfg.align for row in rows):continue
                (a,b,c,d),removed=protected_text_ink(ink,box,cfg)
                if removed.any():
                    textmask[b:d,a:c]|=removed
                    rows.append(dict(text=txt,confidence=conf,box=box,removed_pixels=int(removed.sum())))
            if z==w:break
        if v==h:break
    return textmask,rows

def signal_connector_text(text):

    text=re.sub(r'[^A-Z0-9 ]',' ',str(text).upper())
    text=' '.join(text.split())
    return bool(re.search(r'\bSIGNAL\b',text) and
                re.search(r'\b(?:LC|PC|TC|FC|LIC|PIC|TIC|FIC|HS|PT|TT|LT|FT|LDC|TDC|AI)\b',text))

def detect_signal_connectors(original,ink,boxes,r,gpu=False):

    reader=get_reader(gpu); gray=cv2.cvtColor(original,cv2.COLOR_BGR2GRAY)
    result=[];cfg=Settings(r)
    for box in boxes:
        x,y,z,w=map(int,box);h=w-y;wid=z-x
        if wid<4*r or h<.9*r or wid/max(1,h)<2.6:continue
        if x<0 or y<0 or z>=gray.shape[1] or w>=gray.shape[0]:continue

        plausible=False
        for yy in range(max(y+2,round((y+w)/2-.3*h)),min(w-1,round((y+w)/2+.3*h)+1)):
            for a,b in ((max(0,x-round(7*r)),x),(z,min(ink.shape[1],z+round(7*r)))):
                seq=ink[yy,a:b];d=np.diff(np.r_[0,seq.astype(int),0]);starts=np.flatnonzero(d==1);ends=np.flatnonzero(d==-1)
                if sum(cfg.min_stroke<=v-u<=cfg.max_dash for u,v in zip(starts,ends))>=3:plausible=True;break
            if plausible:break
        if not plausible:continue
        crop=gray[y+2:w-1,x+2:z-1]
        if crop.size==0:continue
        variants=[cv2.resize(crop,None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC)]
        variants.append(cv2.threshold(variants[0],0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)[1])
        for v in variants:
            try: found=reader.readtext(v,detail=1,paragraph=False,allowlist='ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789- /')
            except Exception as e:print('Signal connector OCR warning:',e);continue
            found=sorted(found,key=lambda q:(min(p[1] for p in q[0]),min(p[0] for p in q[0])))
            txt=' '.join(str(q[1]).upper() for q in found if float(q[2])>=.32)
            conf=float(np.mean([q[2] for q in found])) if found else 0.
            if conf>=.40 and signal_connector_text(txt):
                result.append(Bubble((x+z)/2,(y+w)/2,r,1.,txt,conf,'easyocr_signal_connector','external signal','external signal connector','CONFIRMED_SIGNAL_CONNECTOR',f'SC{len(result)+1:03d}',shape='rectangle',box=list(box)))
                break
    return result

def retry_instrument_labels(original,bubbles,r,gpu=False):

    reader=get_reader(gpu)
    for b in bubbles:
        if accepted_node(b) or b.status=='REJECT_NUMERIC' or b.circle_score<.75 or not .78*r<=b.radius<=1.30*r:continue
        if any(re.fullmatch(r'[0-9. -]+',z['text']) and z['confidence']>=.50 for z in b.raw_ocr):continue
        votes=defaultdict(list)
        for i,crop in enumerate(make_ocr_crops(original,b,1.0)):
            if i not in (0,1,4,5):continue
            try: rows=reader.readtext(crop,detail=1,paragraph=False,allowlist='ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.- ',min_size=5,mag_ratio=1.5)
            except Exception as e:print('Instrument retry OCR warning:',e);continue
            for _,raw,conf in rows:
                raw=str(raw).strip().upper();conf=float(conf)
                b.raw_ocr.append({'text':raw,'confidence':round(conf,4),'pass':f'retry_{i}'})
                var,fn,status=classify_label(raw)
                if status=='READ' and raw!='M' and conf>=.40:votes[raw].append((i,conf,var,fn))
        if not votes:continue
        label,vals=max(votes.items(),key=lambda kv:(len(set(v[0] for v in kv[1])),max(v[1] for v in kv[1])))
        best=max(vals,key=lambda v:v[1]);numeric=max((q['confidence'] for q in b.raw_ocr if re.fullmatch(r'[0-9. -]+',q['text'])),default=0.)
        if len(set(v[0] for v in vals))>=2 and best[1]>=.55 and numeric<best[1]-.12:
            b.text=label;b.text_confidence=best[1];b.variable=best[2];b.function=best[3];b.status='CONFIRMED_LABEL';b.ocr_source='easyocr_retry'

def export_unseeded_long_tracks(original,ink,solution,out):

    cfg=solution['cfg'];rows=[];preview=original.copy()
    for t in solution['tracks']:
        if t.tid in solution['owner'] or len(t.strokes)<8 or t.b-t.a<8*cfg.radius:continue
        st=[solution['strokes'][i] for i in t.strokes]
        lens=[q.length for q in st];gaps=[v.a-u.b-1 for u,v in zip(st,st[1:])]
        if min(gaps)<1 or statistics.pstdev(lens)/max(1,t.dash_length)>.45 or statistics.pstdev(gaps)/max(1,t.dash_gap)>.55:continue
        rows.append(dict(track_id=t.tid,axis=t.axis,start=t.ends()[0],end=t.ends()[1],dash_count=len(st),reason='REGULAR_LONG_TRACK_WITHOUT_ACCEPTED_SEED_REVIEW'))
        for q in st:draw_stroke(preview,ink,*q.ends(),(0,145,255),max(2,round(.20*cfg.radius)))
    save_table(out/'unseeded_long_signal_candidates.csv',rows,None if rows else ['track_id','axis','start','end','dash_count','reason'])
    image_save(out/'unseeded_long_signal_review.png',preview)
    return len(rows)

def run_pipeline(image,out,labels=None,skip_ocr=False,gpu=False,roi=None,equipment_file=None,auto_table=True,radius=None,text_filter=True):
    global PROCESS_ROI
    PROCESS_ROI=roi
    original=image_read(image)
    ink=ink_mask(original)
    exclusion,region=core_exclusion(ink,roi,auto_table)
    ink[exclusion>0]=0

    clean=original.copy();clean[exclusion>0]=255
    work,scale=image_norm(clean)
    PROCESS_ROI=None
    out.mkdir(parents=True,exist_ok=True)
    diag=original.copy();diag[exclusion>0]=(diag[exclusion>0].astype(np.float32)*.35+165).clip(0,255).astype(np.uint8)
    x1,y1,x2,y2=region['roi_pixels'];cv2.rectangle(diag,(x1,y1),(x2-1,y2-1),(0,145,0),3)
    for a,b,c,d in region['excluded_tables']:cv2.rectangle(diag,(a,b),(c,d),(0,0,200),2)
    image_save(out/'process_region_review.png',diag)
    (out/'process_region.json').write_text(json.dumps(region,indent=2),encoding='utf-8')
    print('Process region:',region)
    print('Detecting circles and instrument labels...')
    entries=json.loads(labels.read_text(encoding='utf-8')) if skip_ocr and labels else []

    if entries and all('radius' in a for a in entries):
        bubbles=[]
        for i,a in enumerate(entries,1):
            label=str(a['label']).strip().upper();v,fn,st=classify_label(label)
            bubbles.append(Bubble(float(a['x'])*scale,float(a['y'])*scale,float(a['radius'])*scale,1.,label,1.,'manual_annotation',v,fn,'MANUALLY_LABELED' if st=='READ' else 'REVIEW_MANUAL',f'B{i:03d}'))
    else:
        bubbles=detect_circles(work)
        if not skip_ocr:run_easyocr(clean,bubbles,scale,out,gpu)
        if labels:apply_manual_labels(bubbles,scale,labels)
        if skip_ocr:bubbles=[b for b in bubbles if b.ocr_source=='manual_annotation']
    for b in bubbles:b.cx/=scale;b.cy/=scale;b.radius/=scale
    candidates=list(bubbles)
    known_retry=[b.radius for b in bubbles if accepted_node(b) and b.function!='motor terminal']
    if not skip_ocr and known_retry:retry_instrument_labels(clean,bubbles,float(statistics.median(known_retry)),gpu)

    bubbles=[b for b in bubbles if accepted_node(b) and not exclusion[min(exclusion.shape[0]-1,max(0,round(b.cy))),min(exclusion.shape[1]-1,max(0,round(b.cx)))]]
    equipment=load_equipment(equipment_file)
    known=[b.radius for b in bubbles if b.shape=='circle' and b.function!='motor terminal']
    r=float(radius or (statistics.median(known) if known else statistics.median([b.radius for b in candidates]) if candidates else 10))
    valves=run_original_valve_detector(image,out,region,ink,r) if ENABLE_VALVES else []
    equipment.extend(valves)

    for b in bubbles:
        if b.ocr_source=='manual_annotation' or b.shape!='circle':continue
        for v in valves:
            if 'actuator' in v and xy_dist((b.cx,b.cy),v['actuator_center'])<=v['actuator_radius']+max(1,.15*r) and b.radius<=max(1.3*v['actuator_radius'],.72*r):
                b.status='REJECT_VALVE_ACTUATOR';break
    bubbles=[b for b in bubbles if accepted_node(b)]
    offpage=offpage_candidates(ink,Settings(r))

    for b in bubbles:
        if any(x1<b.cx<x2 and y1<b.cy<y2 for x1,y1,x2,y2 in offpage):
            b.status='REJECT_OFFPAGE_TEXT'
    bubbles=[b for b in bubbles if accepted_node(b)]
    bubbles=filter_instrument_context(bubbles,candidates,ink,r,offpage)
    if not skip_ocr:
        bubbles+=detect_control_blocks(clean,ink,r,gpu)
        bubbles+=detect_signal_connectors(clean,ink,offpage,r,gpu)
    accepted_ids={b.bubble_id for b in bubbles}
    rejected=[asdict(b) for b in candidates if b.bubble_id not in accepted_ids]
    save_table(out/'rejected_circle_candidates.csv',rejected,['bubble_id','cx','cy','radius','status','text','raw_ocr'] if not rejected else None)
    save_table(out/'control_blocks.csv',[asdict(b) for b in bubbles if b.shape=='rectangle'],None if any(b.shape=='rectangle' for b in bubbles) else ['bubble_id','text','box','status'])
    print(f'Extracting original-resolution signal strokes (reference bubble radius {r:.1f}px)...')
    if text_filter and not skip_ocr:
        print('Suppressing confidently recognized non-instrument text (EasyOCR)...')
        mask,txtrows=mask_noninstrument_text(clean,ink,bubbles,r,gpu)
        ink[mask>0]=0
        save_table(out/'suppressed_text.csv',txtrows,None if txtrows else ['text','confidence','box','removed_pixels'])
        preview=original.copy();preview[mask>0]=(0,0,230);image_save(out/'text_suppression_review.png',preview)
    solution=solve_geometry(ink,bubbles,equipment,offpage,r,exclusion)

    if not skip_ocr:
        local=propose_signal_endpoint_circles(clean,ink,bubbles,candidates,solution,r)
        candidates.extend(local)
        if local:
            print(f'Active signal endpoint local circle proposals: {len(local)}')
            run_easyocr(clean,local,1.,out,gpu)
        local_verified=filter_instrument_context([b for b in local if accepted_node(b) and b.text_confidence>=.65 and b.function!='motor terminal'],candidates,ink,r,offpage)
        recovered=local_verified+retry_from_signal_networks(clean,ink,bubbles+local_verified,candidates,solution,r,offpage,gpu)
        if recovered:
            bubbles.extend(recovered)
            solution=solve_geometry(ink,bubbles,equipment,offpage,r,exclusion)
        accepted_ids={b.bubble_id for b in bubbles}
        rejected=[asdict(b) for b in candidates if b.bubble_id not in accepted_ids]
        save_table(out/'rejected_circle_candidates.csv',rejected,None if rejected else ['bubble_id','cx','cy','radius','status','text','raw_ocr'])
    print(f'Candidate tracks: {len(solution["tracks"])}; instrument ports: {len(solution["ports"])}')
    summary=export_results(original,ink,bubbles,solution,out,offpage,equipment)
    summary.update(export_valve_results(original,ink,solution,valves,out))
    summary['unseeded_long_track_candidates']=export_unseeded_long_tracks(original,ink,solution,out)
    summary['external_signal_connectors']=sum(b.function=='external signal connector' for b in bubbles)
    save_table(out/'external_signal_connectors.csv',[asdict(b) for b in bubbles if b.function=='external signal connector'],None if any(b.function=='external signal connector' for b in bubbles) else ['bubble_id','text','box','status'])
    summary.update(raw_circle_candidates=len(candidates),rejected_circle_candidates=len(rejected),control_blocks=sum(b.shape=='rectangle' for b in bubbles),process_region=region)
    (out/'results.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2));print('Saved:',out);return summary

def select_input_image():
    import tkinter as tk
    from tkinter import filedialog
    root=tk.Tk();root.withdraw();root.attributes('-topmost',True)
    path=filedialog.askopenfilename(title='Select original uncolored PFD',initialdir=str(DEFAULT_FOLDER),filetypes=[('Images','*.png *.jpg *.jpeg *.tif *.tiff *.bmp')]);root.destroy()
    if not path:raise SystemExit('No image selected.')
    return Path(path)

def self_test():

    def bubble(i,x,y):return Bubble(x,y,12,1.,'FC',1.,'manual_annotation','flow','controller','MANUALLY_LABELED',f'B{i:03d}')
    def dash(im,a,b,L=9,G=5):
        d=np.asarray(b)-a;n=int(np.linalg.norm(d));u=d/max(n,1)
        for k in range(0,n+1,L+G):
            p=tuple(np.rint(np.asarray(a)+u*k).astype(int));q=tuple(np.rint(np.asarray(a)+u*min(k+L-1,n)).astype(int));cv2.line(im,p,q,1,1)
    def scene(bs):
        im=np.zeros((270,380),np.uint8)
        for b in bs:cv2.circle(im,(int(b.cx),int(b.cy)),12,1,1)
        return im
    def check(name,ok):print(('PASS ' if ok else 'FAIL ')+name);assert ok,name
    bs=[bubble(1,30,100),bubble(2,320,100)]; im=scene(bs);dash(im,(42,100),(308,100));s=solve_geometry(im,bs)
    check('connected controller colors',s['bubble_groups']['B001']==s['bubble_groups']['B002'] and len(s['components'])==1)
    bs=[bubble(1,30,100),bubble(2,320,100),bubble(3,175,28),bubble(4,175,235)];im=scene(bs);dash(im,(42,100),(308,100));dash(im,(175,40),(175,223));s=solve_geometry(im,bs)
    check('no-dot crossing remains separate',s['bubble_groups']['B001']==s['bubble_groups']['B002'] and s['bubble_groups']['B003']==s['bubble_groups']['B004'] and s['bubble_groups']['B001']!=s['bubble_groups']['B003'])
    cv2.circle(im,(175,100),4,1,-1);s=solve_geometry(im,bs);check('filled-dot crossing joins',len(set(s['bubble_groups'].values()))==1)
    bs=[bubble(1,30,100),bubble(2,320,110)];im=scene(bs);dash(im,(42,100),(157,100));cv2.line(im,(157,100),(157,110),1,1);dash(im,(157,110),(308,110));s=solve_geometry(im,bs);check('short dogleg',s['bubble_groups']['B001']==s['bubble_groups']['B002'])
    bs=[bubble(1,30,100),bubble(2,320,100),bubble(3,175,235)];im=scene(bs);dash(im,(42,100),(308,100));dash(im,(175,100),(175,223));s=solve_geometry(im,bs);check('T branch',len(set(s['bubble_groups'].values()))==1)
    bs=[bubble(1,30,100),bubble(2,320,100)];im=scene(bs);dash(im,(41,104),(309,104));s=solve_geometry(im,bs);check('offset bubble ports',s['bubble_groups']['B001']==s['bubble_groups']['B002'])
    bs=[bubble(1,30,100),bubble(2,175,100),bubble(3,320,100)];im=scene(bs);dash(im,(42,100),(163,100));dash(im,(187,100),(308,100));s=solve_geometry(im,bs);check('cascade display color with two physical nets',len(s['components'])==2 and len(set(s['bubble_groups'].values()))==1)
    bs=[bubble(1,30,100)];im=scene(bs);cv2.line(im,(42,100),(200,100),1,1);cv2.line(im,(75,20),(75,240),1,1);s=solve_geometry(im,bs);check('solid lead stops at process contact',any(p.terminal==(75,100) for p in s['ports']))
    bs=[bubble(1,30,100),bubble(2,330,100)];im=scene(bs);dash(im,(42,100),(318,100));im[100,154:163]=0;s=solve_geometry(im,bs);check('one missing dash reconciled',len(set(s['bubble_groups'].values()))==1 and any(l['kind']=='MISSING_DASH_REVIEW' for l in s['links']))
    bs=[bubble(1,30,100),bubble(2,330,100),Bubble(220,240,12,1.,'M',1.,'manual_annotation','motor','motor terminal','MANUALLY_LABELED','B003'),Bubble(180,100,12,1.,'PERFORMANCE CONTROL',1.,'manual_annotation','functional control','control block','CONFIRMED_BLOCK','CB001',shape='rectangle',box=[130,75,230,125])]
    im=scene(bs[:3]);cv2.rectangle(im,(130,75),(230,125),1,1);dash(im,(42,100),(130,100));dash(im,(230,100),(318,100));dash(im,(220,125),(220,228));s=solve_geometry(im,bs);check('control block and motor color group, independent nets',len(set(s['bubble_groups'].values()))==1 and len(s['components'])==3)
    check('numeric symbols rejected',all(classify_label(t)[2]=='NON_INSTRUMENT' for t in ('20.2','0.7','47','2.3','P0.5')))
    check('unreadable geometry does not qualify',not accepted_node(Bubble(20,20,10,.99)))
    bs=[bubble(1,30,100),bubble(2,180,125)];im=scene(bs);dash(im,(42,100),(176,100));cv2.line(im,(180,103),(180,112),1,1);s=solve_geometry(im,bs)
    check('single short mark between dashed leg and controller',len(set(s['bubble_groups'].values()))==1 and any(l['kind']=='SHORT_ANCHORED_MARK_REVIEW' for l in s['links']))
    bs=[bubble(1,30,100),bubble(2,330,100)];im=scene(bs);dash(im,(42,100),(318,100));im[100,154:177]=0;cv2.line(im,(165,10),(165,260),1,1);s=solve_geometry(im,bs)
    check('two missing dashes across solid process line',len(set(s['bubble_groups'].values()))==1 and any(l['kind']=='PROCESS_CROSSING_GAP_REVIEW' for l in s['links']))
    im[:,165]=0;s=solve_geometry(im,bs)
    check('same long gap without crossing evidence remains unresolved',len(set(s['bubble_groups'].values()))==2)
    bs=[bubble(1,30,100),bubble(2,320,100),bubble(3,30,135),bubble(4,320,135)];im=scene(bs);dash(im,(42,100),(308,100));dash(im,(42,135),(308,135));s=solve_geometry(im,bs)
    check('parallel independent signals do not merge',s['bubble_groups']['B001']==s['bubble_groups']['B002'] and s['bubble_groups']['B003']==s['bubble_groups']['B004'] and len(set(s['bubble_groups'].values()))==2)
    bs=[bubble(1,30,100)];im=scene(bs);dash(im,(42,100),(176,100));cv2.line(im,(180,103),(180,112),1,1);s=solve_geometry(im,bs)
    check('unanchored short mark is not accepted as signal',not any(t.kind=='SHORT_RECOVERY_REVIEW' for t in s['tracks']))
    cfg=Settings(12);strokes=[Stroke(0,'H',20,28,30,1),Stroke(1,'H',34,42,30,1),Stroke(2,'V',20,28,60,1),Stroke(3,'V',34,42,60,1)];tracks,used=make_tracks(strokes,cfg)
    check('horizontal and vertical stroke ownership retained',used=={0,1,2,3})

    bs=[bubble(1,30,100),Bubble(320,100,10,1.,'M',1.,'manual_annotation','motor','motor terminal','MANUALLY_LABELED','B002')]
    im=scene(bs[:1]);cv2.circle(im,(320,100),10,1,1)
    dash(im,(42,100),(151,100),8,2);dash(im,(176,100),(310,100),8,3)
    cv2.line(im,(163,20),(163,240),1,2);s=solve_geometry(im,bs)
    check('phase-reset crossing connects TC to motor',s['bubble_groups'].get('B001')==s['bubble_groups'].get('B002') and any(l['kind']=='PROCESS_CROSSING_GAP_REVIEW' for l in s['links']))

    bs=[bubble(1,30,100),bubble(2,320,100)];im=scene(bs);dash(im,(50,100),(301,100),8,2);s=solve_geometry(im,bs)
    check('rim phase gap recovery at both ends',len(set(s['bubble_groups'].values()))==1)

    bs=[bubble(1,30,100),bubble(2,320,100)];im=scene(bs);dash(im,(42,100),(151,100),8,2);dash(im,(176,100),(308,100),8,3);s=solve_geometry(im,bs)
    check('no arbitrary phase-reset gap bridge',len(set(s['bubble_groups'].values()))==2)

    bs=[bubble(1,30,100),bubble(2,320,100)];im=scene(bs);dash(im,(42,100),(308,100));dash(im,(175,100),(175,121),6,4);s=solve_geometry(im,bs)
    check('unanchored short perpendicular glyph rejected',not any(l['kind']=='T_JUNCTION' for l in s['links']))

    cfg=Settings(20);marks=[Stroke(i,'H',i*14,i*14+(10 if i%2 else 11),30,1) for i in range(12)]
    ts,own=make_tracks(marks,cfg)
    check('interleaved dash marks form one track',len(ts)==1 and len(ts[0].strokes)==12)

    bs=[bubble(1,30,100),bubble(2,330,100)];im=scene(bs)
    dash(im,(42,100),(145,100),8,3);dash(im,(193,100),(318,100),8,3)
    cv2.line(im,(153,15),(153,250),1,1);cv2.line(im,(185,15),(185,250),1,1)
    sol=solve_geometry(im,bs)
    check('two pipe crossings recover compatible signal',len(set(sol['bubble_groups'].values()))==1)
    im[:,153]=0;im[:,185]=0;sol=solve_geometry(im,bs)
    check('two-pipe gap without pipes rejected',len(set(sol['bubble_groups'].values()))==2)
    im=np.zeros((150,180),np.uint8);cv2.line(im,(20,70),(145,70),1,1);cv2.line(im,(65,10),(65,140),1,1)
    st=Stroke(0,'H',20,145,70,1,'SOLID')
    check('raw pipe contact even without extracted transverse stroke',clip_solid(st,(20,70),[],'',[st],Settings(12),[],[],im)[0]==(65,70))
    bs=[bubble(i,25*i,50) for i in range(1,5)]
    for b in bs:b.ocr_source='easyocr_crop_0';b.status='CONFIRMED_LABEL'
    tiny=bubble(9,140,50);tiny.radius=6;tiny.ocr_source='easyocr_crop_0';tiny.status='CONFIRMED_LABEL'
    kept=filter_instrument_context(bs+[tiny],bs+[tiny],np.zeros((200,300),np.uint8),12,[])
    check('valve-sized false controller excluded by established size prior',len(kept)==4 and tiny.status=='REVIEW_SMALL_CIRCLE')
    im=np.zeros((100,180),np.uint8);cv2.putText(im,'123',(45,42),cv2.FONT_HERSHEY_SIMPLEX,.6,1,1);cv2.line(im,(8,52),(170,52),1,1)
    (a,b,c,d),mask=protected_text_ink(im,[38,22,93,55],Settings(12));removed=np.zeros_like(im);removed[b:d,a:c]=mask
    check('text glyph removal preserves through-running line',removed[52].sum()==0 and removed.sum()>0)
    cfg=Settings(12); marks=[Stroke(i,'H',i*10,i*10+7,50,1) for i in range(10)]
    ta=Track(0,'H',0,87,50,list(range(0,10,2)),8.,12.);tb=Track(1,'H',10,97,50,list(range(1,10,2)),8.,12.)
    ink=np.zeros((120,150),np.uint8)
    for st in marks:cv2.line(ink,*st.ends(),1,1)
    g,links,_,_=track_graph([ta,tb],marks,ink,cfg,set(range(10)))
    check('overlapping interleaved exact-centerline tracks reconcile',1 in g[0])
    bs=[bubble(1,30,100),bubble(2,320,100)];im=scene(bs)
    cv2.line(im,(43,100),(49,100),1,1);cv2.line(im,(57,20),(57,240),1,1);dash(im,(70,100),(308,100))
    sol=solve_geometry(im,bs)
    check('extended port gap with rim mark and transverse pipe',len(set(sol['bubble_groups'].values()))==1)
    im[:,57]=0;sol=solve_geometry(im,bs)
    check('extended rim gap without pipe not connected',len(set(sol['bubble_groups'].values()))==2)

    im=np.zeros((270,1400),np.uint8)
    cb=Bubble(80,100,12,1.,'LC SIGNAL FROM V184004',1.,'manual_annotation','external signal','external signal connector','CONFIRMED_SIGNAL_CONNECTOR','SC001',shape='rectangle',box=[20,85,140,115])
    cv2.rectangle(im,(20,85),(140,115),1,1);dash(im,(144,100),(1310,100),8,4)
    sol=solve_geometry(im,[cb],radius=12)
    check('long external signal seeded without controller',len(sol['components'])==1 and max(len(t.strokes) for t in sol['tracks'] if t.tid in sol['owner'])>=90)
    check('process connector label rejected',not signal_connector_text('LCGO PRODUCT FROM V184004') and signal_connector_text('LC SIGNAL FROM V184004'))
    sol=solve_geometry(im,[],radius=12)
    check('unseeded regular line remains outside accepted graph',not sol['components'])

    b=bubble(1,320,125);im=scene([b]);dash(im,(40,100),(320,100),8,4);cv2.line(im,(320,100),(320,107),1,1)
    sol=solve_geometry(im,[b],radius=12)
    check('short elbow port gap activates long track',any(p.track_id is not None for p in sol['ports']) and any(t.b-t.a>200 and t.tid in sol['owner'] for t in sol['tracks']))
    print('Synthetic geometry checks passed; real-PFD OCR and connectivity remain unvalidated.')

def main():
    global MIN_RADIUS,MAX_RADIUS,MAX_ANALYSIS_WIDTH,ENABLE_VALVES
    p=argparse.ArgumentParser(description='REV14 original-resolution PFD signal tracer')
    src=p.add_mutually_exclusive_group();src.add_argument('--image',type=Path);src.add_argument('--folder',type=Path)
    p.add_argument('--out',type=Path);p.add_argument('--labels',type=Path);p.add_argument('--skip-ocr',action='store_true');p.add_argument('--gpu',action='store_true');p.add_argument('--recursive',action='store_true');p.add_argument('--roi',type=float,nargs=4);p.add_argument('--equipment',type=Path);p.add_argument('--auto-exclude-table',dest='auto_exclude_table',action='store_true',default=True);p.add_argument('--no-auto-region',dest='auto_exclude_table',action='store_false',help='Disable automatic frame and table exclusion (manual ROI still applied)');p.add_argument('--min-radius',type=int,default=MIN_RADIUS);p.add_argument('--max-radius',type=int,default=MAX_RADIUS);p.add_argument('--circle-width',type=int,default=MAX_ANALYSIS_WIDTH);p.add_argument('--reference-radius',type=float,help='Typical original-resolution bubble radius (optional)');p.add_argument('--no-text-filter',action='store_true',help='Disable additional EasyOCR text-glyph suppression');p.add_argument('--self-test',action='store_true')
    p.add_argument('--no-valves',action='store_true',help='Disable supplied valve detector for comparison');a=p.parse_args()
    ENABLE_VALVES=not a.no_valves
    if a.self_test:self_test();valve_self_test();controller_double_ring_self_test();return
    if a.skip_ocr and not a.labels:p.error('--skip-ocr requires --labels')
    if a.folder and (a.labels or a.skip_ocr or a.equipment):p.error('Batch mode requires automatic OCR; manual labels and equipment are per-image.')
    if a.roi and not (0<=a.roi[0]<a.roi[2]<=1 and 0<=a.roi[1]<a.roi[3]<=1):p.error('Invalid normalized ROI')
    if not 4<=a.min_radius<a.max_radius or a.circle_width<300 or (a.reference_radius is not None and a.reference_radius<3):p.error('Invalid geometry scale')
    MIN_RADIUS,MAX_RADIUS,MAX_ANALYSIS_WIDTH=a.min_radius,a.max_radius,a.circle_width
    if a.folder:
        files=a.folder.rglob('*') if a.recursive else a.folder.glob('*');files=sorted(f for f in files if f.is_file() and f.suffix.lower() in {'.png','.jpg','.jpeg','.bmp','.tiff','.tif'} and not any(x.startswith('Controller_Signal_REV') for x in f.parts) and not f.name.startswith(('controller_seed_traces','controller_tracing_review','controller_ring_ports','controller_double_ring_review','valve_double_ring_review','process_region_review','black_ink_source','text_suppression_review','unseeded_long_signal_review')));root=a.out or a.folder/'Controller_Signal_REV14_Results';root.mkdir(parents=True,exist_ok=True);rows=[]
        for f in files:
            dest=root/f.relative_to(a.folder).parent/f.stem
            try:rows.append({'file':str(f),**run_pipeline(f,dest,gpu=a.gpu,roi=a.roi,auto_table=a.auto_exclude_table,radius=a.reference_radius,text_filter=not a.no_text_filter),'status':'COMPLETED'})
            except Exception as e:rows.append({'file':str(f),'status':'FAILED','error':str(e)});print('ERROR',f,e)
        save_table(root/'batch_summary.csv',rows,['file','status','error'] if not rows else None);return
    image=a.image or select_input_image();out=a.out or image.parent/'Controller_Signal_REV14'/image.stem
    run_pipeline(image,out,a.labels,a.skip_ocr,a.gpu,a.roi,a.equipment,a.auto_exclude_table,a.reference_radius,not a.no_text_filter)

ENABLE_VALVES = True

def run_original_valve_detector(image, out, region, ink, radius):

    m=valve_detector
    folder=out/'valve_detector'; folder.mkdir(parents=True,exist_ok=True)
    x,y,z,w=region['roi_pixels']; h,wi=ink.shape
    roi=(x/wi,y/h,z/wi,w/h)
    settings={k:getattr(m,k) for k in ('IMAGE_PATH','REV13_OUTPUT_DIR','REV13_SHOW_PREVIEW','SEARCH_REGION','REV13_EXTRA_REGION','OUTPUT_DIR','SHOW_PREVIEW')}
    try:
        m.IMAGE_PATH=Path(image); m.REV13_OUTPUT_DIR=folder
        m.REV13_SHOW_PREVIEW=False; m.SHOW_PREVIEW=False

        m.SEARCH_REGION=roi; m.REV13_EXTRA_REGION=roi
        locked,new,ratio=m.rev13_main()
    finally:
        for k,v in settings.items():setattr(m,k,v)

    original=m.read_image(image)
    work=cv2.resize(original,(round(wi*ratio),round(h*ratio)),interpolation=cv2.INTER_AREA) if ratio<1 else original
    vi=m.binary_ink(cv2.cvtColor(work,cv2.COLOR_BGR2GRAY))
    dist=cv2.distanceTransform(1-vi,cv2.DIST_L2,3)
    scale=work.shape[1]/2048.*m.SIZE_MULTIPLIER
    valves=[]
    rows=[(f'B{i}',q,'locked') for i,q in enumerate(locked,1)]
    rows += [(f'N{i}',q,'strong') for i,q in enumerate(new,1) if q['status']=='strong']
    for ident,q,status in rows:
        cx,cy=q['x']/ratio,q['y']/ratio; hx,hy=q['hx']/ratio,q['hy']/ratio
        vertical=q['hy']>=q['hx']; axis='H' if vertical else 'V'
        item=dict(valve_id='VALVE_'+ident,tag='VALVE_'+ident,type=q['cls'],source_status=status,
                  center=[round(cx,2),round(cy,2)],body_halfwidth=hx,body_halfheight=hy,
                  score=float(q['score']),pipe_axis='V' if vertical else 'H',automatic=True,
                  box=[cx-hx,cy-hy,cx+hx,cy+hy],seed_status='NO_VERIFIED_ACTUATOR')

        if q['cls'] in ('semicircle_actuator','open_bowtie'):
            a,info=m.legacy_actuator_score(dist,vi,q,scale)
            if info and a>=(.88 if q['cls']=='semicircle_actuator' else .93) and info['arc']>=.86 and info['open_space']>=.5:
                side=int(info['side']); off=info['offset']/ratio; ar=info['radius']/ratio
                u=(side,0) if vertical else (0,side)
                ac=(cx+u[0]*off,cy+u[1]*off); tip=(cx+u[0]*(off+ar),cy+u[1]*(off+ar))
                item.update(actuator=list(map(round,tip)),actuator_center=list(ac),actuator_radius=ar,
                            actuator_score=float(a),signal_axis=axis,signal_sign=side,
                            seed_status='ACTUATOR_GEOMETRY_REVIEW')
        valves.append(item)
    return valves

def mask_valve_symbols(source,equipment):

    for v in equipment:
        if not v.get('valve_id') or 'actuator' not in v:continue
        cx,cy=v['center']; ax,ay=v['actuator']; ar=v['actuator_radius']; hx=v.get('body_halfwidth',5);hy=v.get('body_halfheight',5)
        cv2.rectangle(source,(math.floor(cx-hx),math.floor(cy-hy)),(math.ceil(cx+hx),math.ceil(cy+hy)),0,-1)
        if v['signal_axis']=='V':
            cv2.rectangle(source,(math.floor(cx-ar),math.floor(min(cy,ay))),(math.ceil(cx+ar),math.ceil(max(cy,ay))),0,-1)
        else:
            cv2.rectangle(source,(math.floor(min(cx,ax)),math.floor(cy-ar)),(math.ceil(max(cx,ax)),math.ceil(cy+ar)),0,-1)
    return source

def detect_valve_signal_ports(equipment,tracks,strokes,graph,bubbles,ink,cfg,exclusion=None):

    hits=[]
    for v in equipment:
        if not v.get('valve_id') or 'actuator' not in v:continue
        cx,cy=v['center']; tip=tuple(v['actuator']); axis=v['signal_axis']; sign=v['signal_sign']
        t0,c0=(cx,cy) if axis=='H' else (cy,cx)
        tt=tip[0] if axis=='H' else tip[1]

        r1=abs(tt-t0)+max(1.,.10*cfg.radius)
        r2=r1+max(5.,1.35*cfg.radius)
        opts=[]
        for t in tracks:
            if t.axis!=axis or abs(t.c-c0)>max(1,cfg.align+1,.22*v['actuator_radius']):continue
            near,far=(t.a,t.b) if sign>0 else (t.b,t.a)
            gap=sign*(near-tt); extent=sign*(far-tt)
            if gap< -max(1,cfg.align) or extent<max(3,.45*cfg.radius):continue
            limit=min(cfg.port_gap,max(3,round(1.6*t.dash_gap+2)))
            if gap>limit:continue
            if len(t.strokes)<2 and not any(len(tracks[j].strokes)>=3 for j in graph.get(t.tid,())):continue
            p=t.point(near)
            if any(node_crosses(b,tip,p) for b in bubbles):continue
            if exclusion is not None and line_pixels(exclusion,tuple(map(round,tip)),p).any():continue

            if gap>2 and raw_crossing_bands(ink,axis,t.c,round(min(tt,near))+1,round(max(tt,near))-1,cfg):continue

            ann=0; ring_hits=[False,False]; support=[]
            for sid in t.strokes:
                st=strokes[sid]
                for a in range(st.a,st.b+1):
                    px,py=st.point(a); d=math.hypot(px-cx,py-cy)
                    if sign*(a-t0)<=0 or not (r1-1<=d<=r2+1):continue
                    if 0<=px<ink.shape[1] and 0<=py<ink.shape[0] and ink[py,px]:
                        ann+=1;support.append([px,py])
                        for k,rr in enumerate((r1,r2)):
                            if abs(d-rr)<=max(1,cfg.align):ring_hits[k]=True
            if ann<max(2,round(.22*cfg.radius)):continue
            evidence='BOTH_RINGS_INK' if all(ring_hits) else 'ANNULUS_DASH_PHASE_REVIEW'
            opts.append((abs(gap)+abs(t.c-c0),dict(valve_id=v['valve_id'],track_id=t.tid,center=v['center'],actuator=list(tip),track_endpoint=list(p),signal_side=('E' if sign>0 else 'W') if axis=='H' else ('S' if sign>0 else 'N'),angle=(0 if sign>0 else 180) if axis=='H' else (90 if sign>0 else 270),inner_radius=r1,outer_radius=r2,ring_hits=ring_hits,annulus_ink=ann,annulus_points=support,gap_px=gap,evidence=evidence)))
        opts.sort(key=lambda x:x[0])
        if not opts:continue

        best=opts[0][1]; visited={best['track_id']}; queue=deque(visited)
        while queue:
            for j in graph.get(queue.popleft(),()):
                if j not in visited:visited.add(j);queue.append(j)
        if any(q[1]['track_id'] not in visited and q[0]-opts[0][0]<=cfg.align+1 for q in opts[1:]):continue
        hits.append(best)
    return hits

def propose_signal_endpoint_circles(original,ink,bubbles,candidates,solution,r):

    cfg=solution['cfg']; tracks=solution['tracks']; owner=solution['owner']
    seeded=set(owner.values())
    out=[]; h,w=ink.shape; seen=[]
    for terminal in solution['terminals']:
        if terminal['network'] not in seeded or terminal['kind']!='UNRESOLVED_ENDPOINT':continue
        p=tuple(terminal['endpoint']); t=tracks[terminal['track']]
        if len(t.strokes)<2:continue
        if any(xy_dist(p,q)<.6*r for q in seen):continue
        seen.append(p)
        if len(seen)>120:break
        along=p[0] if t.axis=='H' else p[1]; sign=1 if along>(t.a+t.b)/2 else -1

        d=r+min(cfg.port_gap,.5*r)
        ex=p[0]+sign*d if t.axis=='H' else p[0]
        ey=p[1]+sign*d if t.axis=='V' else p[1]
        pad=round(2.5*r); x=max(0,round(ex)-pad);y=max(0,round(ey)-pad);z=min(w,round(ex)+pad+1);v=min(h,round(ey)+pad+1)
        crop=original[y:v,x:z]
        if min(crop.shape[:2])<max(10,round(2*r)):continue
        gray=cv2.GaussianBlur(cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY),(3,3),.7)
        found=cv2.HoughCircles(gray,cv2.HOUGH_GRADIENT,dp=1,minDist=max(5,round(r)),param1=100,param2=9,minRadius=max(3,round(.78*r)),maxRadius=max(4,round(1.30*r)))
        if found is None:continue
        for xx,yy,rr in found[0]:
            cx,cy,rad=round(xx+x),round(yy+y),round(rr)
            if any(xy_dist((cx,cy),(b.cx,b.cy))<.65*(rad+b.radius) for b in candidates+out):continue
            if any('actuator' in q and xy_dist((cx,cy),q['actuator_center'])<=q['actuator_radius']+rad*.5 for q in solution['equipment'] if q.get('valve_id')):continue
            support,inner=ring_quality(ink,cx,cy,rad);score=.73*support+.27*(1-inner)
            if support<MIN_CIRCULAR_SUPPORT or inner>MAX_INNER_INK_FRACTION or score<.66:continue
            b=Bubble(cx,cy,rad,score,bubble_id=f'VB{len(out)+1:03d}')
            hit=candidate_port(b,t.axis,t.a,t.b,t.c,ink,cfg)
            if hit is None or hit[0]>min(cfg.port_gap,max(3,1.6*t.dash_gap+2)):continue
            if xy_dist(hit[2],p)>cfg.near:continue
            if ring_check(b,t.axis,hit[1],[(solution['strokes'][i].a,solution['strokes'][i].b,solution['strokes'][i].c) for i in t.strokes],ink,cfg,hit[5]) is None:continue
            out.append(b)
    return out

def retry_from_signal_networks(original,ink,bubbles,candidates,solution,r,offpage,gpu):
    ids={b.bubble_id for b in bubbles}; cfg=solution['cfg']; tracks=solution['tracks']; owner=solution['owner']
    seeded=set(owner.values())
    if not seeded:return []
    eligible=[]
    for b in candidates:
        if b.bubble_id in ids or b.status.startswith('REJECT') or b.circle_score<.75:continue
        if any(node_contains(n,(b.cx,b.cy),1) for n in bubbles):continue
        if any(x<b.cx<z and y<b.cy<w for x,y,z,w in offpage):continue
        if not .78*r<=b.radius<=1.30*r:continue
        for t in tracks:
            if owner.get(t.tid) not in seeded or len(t.strokes)<2:continue
            hit=candidate_port(b,t.axis,t.a,t.b,t.c,ink,cfg)
            if hit is not None and hit[0]<=min(cfg.port_gap,max(3,1.6*t.dash_gap+2)):
                if ring_check(b,t.axis,hit[1],[(solution['strokes'][i].a,solution['strokes'][i].b,solution['strokes'][i].c) for i in t.strokes],ink,cfg,hit[5]) is not None:
                    eligible.append(b);break
    if not eligible:return []
    retry_instrument_labels(original,eligible,r,gpu)
    return filter_instrument_context([b for b in eligible if accepted_node(b)],candidates,ink,r,offpage)

def export_valve_results(original,ink,solution,valves,out):
    cfg=solution['cfg']; owner=solution['owner']; ng=solution['net_groups']; bg=solution['bubble_groups']
    colors={g:color_at(i) for i,g in enumerate(sorted(set(bg.values())|set(ng.values())))}
    hits=solution['valve_ports']; by={v['valve_id']:v for v in hits}; rings=original.copy()
    base=image_read(out/'controller_seed_traces.png');review=image_read(out/'controller_tracing_review.png')
    rows=[]; portrows=[]
    for v in valves:
        x,y=map(round,v['center']); h=by.get(v['valve_id']); row=dict(v)
        if h:
            n=f'N{owner[h["track_id"]]+1:03d}'; g=ng[n]; c=colors[g]
            row.update(network_id=n,display_group=g,signal_side=h['signal_side'],seed_status=h['evidence'])
            portrows.append(dict(h,network_id=n,display_group=g,color_hex='#%02X%02X%02X'%c[::-1]))
            for rad in (h['inner_radius'],h['outer_radius']):cv2.circle(rings,(x,y),round(rad),c,1,cv2.LINE_AA)
            cv2.circle(rings,tuple(map(round,h['actuator'])),3,c,-1);cv2.circle(rings,tuple(h['track_endpoint']),3,c,-1)

            ac=tuple(map(round,v['actuator_center'])); ar=max(2,round(v['actuator_radius']))
            for im in (base,review):
                cv2.circle(im,ac,ar+1,c,max(1,round(.18*cfg.radius)),cv2.LINE_AA)
            cv2.putText(rings,h['signal_side'],(x+round(h['outer_radius'])+2,y),cv2.FONT_HERSHEY_SIMPLEX,.4,c,1,cv2.LINE_AA)
        elif 'actuator' in v:
            rad=xy_dist(v['center'],v['actuator'])+max(1,.10*cfg.radius)
            for rr in (rad,rad+max(5,1.35*cfg.radius)):cv2.circle(rings,(x,y),round(rr),(150,150,150),1)
        rows.append(row)
    save_table(out/'detected_valves_original_coordinates.csv',rows,['valve_id','center','type','seed_status'] if not rows else None)
    save_table(out/'valve_signal_ports.csv',portrows,['valve_id','track_id','signal_side','network_id','display_group','evidence'] if not portrows else None)
    image_save(out/'valve_double_ring_review.png',rings); image_save(out/'controller_seed_traces.png',base);image_save(out/'controller_tracing_review.png',review)
    path=out/'controller_signal_graph.json'; data=json.loads(path.read_text(encoding='utf-8'));data['valves']=rows;data['valve_ports']=portrows
    for net in data['networks']:
        net['valve_ids']=[v['valve_id'] for v in portrows if v['network_id']==net['network_id']]
    for group in data['display_groups']:
        group['valve_ids']=[v['valve_id'] for v in portrows if v['display_group']==group['display_group']]
    save_table(out/'controller_color_groups.csv',data['display_groups'],None if data['display_groups'] else ['display_group','color_hex','instrument_ids','signal_network_ids','valve_ids'])
    path.write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding='utf-8')
    return dict(detected_valves=len(valves),valve_signal_ports=len(hits),valve_seeded_networks=len({owner[v['track_id']] for v in hits}))

def valve_self_test():

    def valve(x,y,axis='V',sign=-1):
        u=(sign,0) if axis=='H' else (0,sign)
        return dict(valve_id='VALVE_TEST',tag='VALVE_TEST',type='semicircle_actuator',automatic=True,center=[x,y],actuator=[x+15*u[0],y+15*u[1]],actuator_center=[x+11*u[0],y+11*u[1]],actuator_radius=4,signal_axis=axis,signal_sign=sign,box=[x-5,y-5,x+5,y+5])
    def dash(im,a,b):
        v=np.array(b)-a;n=round(np.linalg.norm(v));u=v/max(1,n)
        for k in range(0,n+1,13):cv2.line(im,tuple(np.rint(np.array(a)+u*k).astype(int)),tuple(np.rint(np.array(a)+u*min(k+7,n)).astype(int)),1,1)
    im=np.zeros((300,400),np.uint8);v=valve(180,250);cv2.line(im,(20,250),(380,250),1,2);dash(im,(180,231),(180,40))
    s=solve_geometry(im,[],[v],radius=12);assert len(s['valve_ports'])==1 and len(s['components'])==1;print('PASS valve-only seed activates long signal')
    b=Bubble(180,28,12,1.,'FC',1.,'manual_annotation','flow','controller','MANUALLY_LABELED','B001');cv2.circle(im,(180,28),12,1,1)
    s=solve_geometry(im,[b],[v],radius=12);assert s['valve_ports'] and s['net_groups']['N001']==s['bubble_groups']['B001'];print('PASS connected valve and controller same group')
    im=np.zeros((300,400),np.uint8);cv2.line(im,(20,250),(380,250),1,2);dash(im,(40,250),(150,250));dash(im,(180,265),(180,295));s=solve_geometry(im,[],[v],radius=12);assert not s['valve_ports'];print('PASS pipe-axis and opposite-side signals rejected')
    im=np.zeros((300,400),np.uint8);dash(im,(220,130),(220,250));s=solve_geometry(im,[],[v],radius=12);assert not s['valve_ports'];print('PASS nearby unrelated parallel track rejected')
    v=valve(100,150,'H',1);im=np.zeros((300,400),np.uint8);dash(im,(119,150),(350,150));s=solve_geometry(im,[],[v],radius=12);assert s['valve_ports'][0]['signal_side']=='E';print('PASS rotated right-side actuator seed')
    im=np.zeros((300,400),np.uint8);cv2.line(im,(119,150),(350,150),1,1);s=solve_geometry(im,[],[v],radius=12);assert not s['valve_ports'];print('PASS solid line not promoted to valve signal')

propose_valve_endpoint_circles = propose_signal_endpoint_circles
retry_from_valve_networks = retry_from_signal_networks

def controller_double_ring_self_test():

    b=Bubble(40,100,12,1.,'FC',1.,'manual_annotation','flow','controller','MANUALLY_LABELED','B001')
    def scene(start,y,L=9,G=5):
        im=np.zeros((220,360),np.uint8);cv2.circle(im,(40,100),12,1,1)
        for x in range(start,315,L+G):cv2.line(im,(x,y),(min(x+L-1,315),y),1,1)
        return im
    def check(name,ok):
        print(('PASS ' if ok else 'FAIL ')+name);assert ok,name
    im=scene(52,100);sol=solve_geometry(im,[b],radius=12);ports=sol['ports']
    check('controller double-ring observed ink at both rings',len(ports)==1 and ports[0].rings==[1,2] and ports[0].signal_side=='E')
    im=scene(60,100,8,2);sol=solve_geometry(im,[b],radius=12)
    check('white dash phases at both ring boundaries do not erase an annular signal',len(sol['ports'])==1 and sol['ports'][0].annulus_ink>=2 and sol['ports'][0].ring_evidence=='ANNULUS_INK_DASH_PHASE_REVIEW')
    im=scene(51,104);sol=solve_geometry(im,[b],radius=12)
    check('offset signal supported on actual centerline',len(sol['ports'])==1 and all(abs(p[1]-104)<=1 for p in sol['ports'][0].annulus_points))
    im=scene(52,112);sol=solve_geometry(im,[b],radius=12)
    check('tangent line near annulus is not a port',not sol['ports'])
    im=scene(65,100,8,3);sol=solve_geometry(im,[b],radius=12)
    check('unsupported long initial gap rejected',not sol['ports'])
    im=np.zeros((220,360),np.uint8);cv2.circle(im,(40,100),12,1,1)
    check('circle outline alone cannot supply two-ring evidence',ring_check(b,'H',(52,100),[(54,70,100)],im,Settings(12),'RIM_ALIGNED') is None)
    im=np.zeros((220,360),np.uint8);cv2.circle(im,(40,100),12,1,1);cv2.circle(im,(310,100),12,1,1)
    for x in range(52,298,14):cv2.line(im,(x,100),(min(x+8,298),100),1,1)
    sol=solve_geometry(im,[b],radius=12)
    proposals=propose_signal_endpoint_circles(cv2.cvtColor(255*(1-im),cv2.COLOR_GRAY2BGR),im,[b],[b],sol,12)
    check('controller-only network proposes missed endpoint circle',any(abs(q.cx-310)<=2 and abs(q.cy-100)<=2 for q in proposals))

if __name__=='__main__':main()
