from __future__ import annotations

import csv
import json
import math
import re
from dataclasses import dataclass, asdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(r"C:\Users\User\Desktop\New folder (2)")
PFD_FILENAME = ""
OUTPUT_ROOT = ROOT / "Turbine_Expander_Results"
SAMPLES_DIR = ROOT / "Turbine_Expander_Samples"

PROCESS_REGION = (0.015, 0.065, 0.795, 0.750)
OCR_REGION = (0.012, 0.015, 0.815, 0.760)
WORK_WIDTH = 2800
OCR_GLOBAL_WIDTH = 3300
OCR_TILED_PASS = True
OCR_TILE_EDGE = 1550
OCR_TILE_OVERLAP = 180
EASYOCR_GPU = False
OCR_MIN_CONF = 0.25
MIN_GEOMETRY_SCORE = 0.57
MAX_GEOMETRY_CANDIDATES = 250
MAX_TAG_RESCUES = 50
USE_SAMPLE_MATCHING = True
SAVE_CROPS = True

STRONG_TURBINE_PREFIXES = ("TUR", "TURB", "GT", "ST", "TG", "TB", "TRB")
STRONG_EXPANDER_PREFIXES = ("EXP", "EX", "TEX", "XT", "ET")
AMBIGUOUS_EQUIPMENT_PREFIXES = ("K", "KT", "C", "T", "X")
TAG_MIN_DIGITS = 2
TAG_MAX_DIGITS = 8

POSITIVE_REGEX = re.compile(r"\b(TURBO\s*EXPANDER|EXPANDER|EXPANSION\s*TURBINE|"
                            r"STEAM\s*TURBINE|GAS\s*TURBINE|TURBINE|TURBOEXPANDER)\b", re.I)
NEGATIVE_REGEX = re.compile(r"\b(PUMP|BLOWER|COMPRESSOR|REACTOR|FILTER|COLUMN|TOWER|"
                            r"VESSEL|DRUM|VALVE|HEAT\s*EXCHANGER)\b", re.I)

@dataclass
class Shape:
    x1: float
    y1: float
    x2: float
    y2: float
    family: str
    score: float
    evidence: str
    method: str

    @property
    def center(self):
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)

    @property
    def size(self):
        return max(self.x2 - self.x1, self.y2 - self.y1, 1.0)

@dataclass
class TextHit:
    text: str
    conf: float
    x1: float
    y1: float
    x2: float
    y2: float
    source: str

    @property
    def center(self):
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)

@dataclass
class TagHit:
    tag: str
    prefix: str
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float
    source: str
    raw: str

    @property
    def center(self):
        return ((self.x1+self.x2)/2, (self.y1+self.y2)/2)

def choose_image() -> Path:
    if PFD_FILENAME:
        p = Path(PFD_FILENAME)
        return p if p.is_absolute() else ROOT / p
    try:
        from tkinter import Tk, filedialog
        root = Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        filename = filedialog.askopenfilename(
            title="Select one PFD to detect turbines and expanders",
            initialdir=str(ROOT if ROOT.exists() else Path.home()),
            filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff"),
                       ("All files", "*.*")])
        root.destroy()
    except Exception as e:
        raise RuntimeError("File picker failed; set PFD_FILENAME in settings") from e
    if not filename:
        raise SystemExit("No image was selected")
    return Path(filename)

def read_image(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Unable to read image: {path}")
    return image

def save_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(path.suffix or ".png", image)
    if not ok:
        raise IOError(f"Cannot encode {path}")
    encoded.tofile(str(path))

def rect_from_fraction(image: np.ndarray, values) -> tuple[int,int,int,int]:
    H,W = image.shape[:2]
    x1,y1,x2,y2 = values
    return (max(0,round(x1*W)), max(0,round(y1*H)),
            min(W,round(x2*W)), min(H,round(y2*H)))

def scaled_copy(image, max_width):
    H,W = image.shape[:2]
    s = min(1., max_width / W)
    return (image.copy() if s == 1 else cv2.resize(
        image, (round(W*s),round(H*s)), interpolation=cv2.INTER_AREA), s)

def bgr_to_ink(image: np.ndarray) -> np.ndarray:
    b,g,r = cv2.split(image)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    red = ((r.astype(np.int16)-g.astype(np.int16)>35) &
           (r.astype(np.int16)-b.astype(np.int16)>35) & (r>105))
    gray[red] = 255
    return cv2.threshold(gray, 0, 255,
                         cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)[1]

def gray_for_ocr(image):
    b,g,r = cv2.split(image)
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    red=((r.astype(np.int16)-g.astype(np.int16)>35) &
         (r.astype(np.int16)-b.astype(np.int16)>35) & (r>105))
    gray[red]=255
    return gray

def box_iou(a, b):
    iw=max(0,min(a.x2,b.x2)-max(a.x1,b.x1))
    ih=max(0,min(a.y2,b.y2)-max(a.y1,b.y1))
    area_a=max(1.,(a.x2-a.x1)*(a.y2-a.y1))
    area_b=max(1.,(b.x2-b.x1)*(b.y2-b.y1))
    return iw*ih/max(1.,area_a+area_b-iw*ih)

def dist_to_box(cx,cy,box):
    return math.hypot(max(box.x1-cx,0,cx-box.x2),
                      max(box.y1-cy,0,cy-box.y2))

def contains_center(outer,inner,margin=0.):
    cx,cy=inner.center
    return (outer.x1-margin <= cx <= outer.x2+margin and
            outer.y1-margin <= cy <= outer.y2+margin)

def safe_clip_box(shape, W,H):
    return Shape(max(0,shape.x1),max(0,shape.y1),min(W,shape.x2),min(H,shape.y2),
                 shape.family,shape.score,shape.evidence,shape.method)

def classify_polygon(poly: np.ndarray):

    p=np.asarray(poly,dtype=np.float32).reshape(-1,2)
    if len(p)!=4 or not cv2.isContourConvex(p):return None
    edges=np.roll(p,-1,axis=0)-p
    lens=np.linalg.norm(edges,axis=1)
    if min(lens)<8 or max(lens)/max(min(lens),1)>5.5:return None
    area=abs(float(cv2.contourArea(p)))
    if area<180:return None
    def sin_diff(i,j):
        return abs(float(np.cross(edges[i],edges[j])))/float(lens[i]*lens[j])
    err02=sin_diff(0,2)
    err13=sin_diff(1,3)

    if min(err02,err13)>.23 or max(err02,err13)<.14:return None
    aligned=(0,2) if err02<err13 else (1,3)
    ratio=max(lens[aligned[0]],lens[aligned[1]])/min(lens[aligned[0]],lens[aligned[1]])
    if ratio<1.20:return None

    x,y,w,h=cv2.boundingRect(p.astype(np.int32))
    if min(w,h)<13 or max(w,h)>245 or max(w,h)/max(1,min(w,h))>4.8:
        return None
    fill=area/max(1.,w*h)
    if fill<.50 or fill>.99:return None
    quality=.52+.17*min(1.,(ratio-1.18)/.42)+.14*min(1.,max(err02,err13)/.42)
    quality+=.11*max(0,1-min(err02,err13)/.23)
    return float(min(.94,quality))

def contour_shape_candidates(ink,roi):

    x0,y0,x1,y1=roi
    tile=ink[y0:y1,x0:x1]
    if tile.size==0:return []
    H,W=ink.shape
    minimum=max(125,int(W*W*.000015))
    maximum=int((W*.11)**2)
    contours,_=cv2.findContours(tile,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    out=[]
    for cnt in contours:
        area=abs(cv2.contourArea(cnt))
        if area<minimum or area>maximum:continue
        x,y,w,h=cv2.boundingRect(cnt)
        if min(w,h)<13 or max(w,h)>min(260,.125*W):continue
        per=cv2.arcLength(cnt,True)
        if per<35:continue
        accepted=False
        for epsilon in (.012,.024,.038,.055):
            approx=cv2.approxPolyDP(cnt,epsilon*per,True)
            if len(approx)==4:
                score=classify_polygon(approx)
                if score is not None:
                    out.append(Shape(x0+x,y0+y,x0+x+w,y0+y+h,
                        "tapered_rotor",score,
                        "one parallel edge pair + tapered opposite edges",
                        "polygon-4"))
                    accepted=True
                    break
        if accepted:continue

        for epsilon in (.016,.032,.053):
            approx=cv2.approxPolyDP(cnt,epsilon*per,True)
            if len(approx)!=3 or not cv2.isContourConvex(approx):continue
            p=approx.reshape(-1,2).astype(np.float32)
            lengths=np.linalg.norm(np.roll(p,-1,axis=0)-p,axis=1)
            if min(lengths)<13 or max(lengths)/min(lengths)>3.8:continue
            if area<260 or max(w,h)<25 or max(w,h)/min(w,h)>2.8:continue
            if area/(w*h)<.30:continue
            out.append(Shape(x0+x,y0+y,x0+x+w,y0+y+h,
                             "triangle_turbine_candidate",.62,
                             "large triangular symbol; possible flow-arrow confusion",
                             "polygon-3"))
            break
    return out

def line_support(ink, ax,ay,bx,by,radius=2):
    H,W=ink.shape
    samples=max(15,int(math.hypot(bx-ax,by-ay)*1.2))
    xs=np.rint(np.linspace(ax,bx,samples)).astype(np.int32)
    ys=np.rint(np.linspace(ay,by,samples)).astype(np.int32)
    valid=(xs>=0)&(xs<W)&(ys>=0)&(ys<H)
    if not np.any(valid):return 0.
    xs=xs[valid];ys=ys[valid]
    found=np.zeros(xs.shape,dtype=bool)
    for dy in range(-radius,radius+1):
        for dx in range(-radius,radius+1):
            xx=np.clip(xs+dx,0,W-1);yy=np.clip(ys+dy,0,H-1)
            found|=(ink[yy,xx]>0)
    return float(found.mean())

def hough_open_trapezoids(ink,roi,max_lines=1300):

    x0,y0,x1,y1=roi
    crop=ink[y0:y1,x0:x1]
    if crop.size==0:return []
    min_len=max(11,int(min(crop.shape)*.035))
    raw=cv2.HoughLinesP(crop,1,np.pi/180,threshold=15,
        minLineLength=min_len,maxLineGap=5)
    if raw is None:return []

    segments=sorted(raw[:,0,:].tolist(),key=lambda p:-math.hypot(p[2]-p[0],p[3]-p[1]))[:max_lines]
    v=[];d=[]
    for ax,ay,bx,by in segments:
        ax+=x0;ay+=y0;bx+=x0;by+=y0
        dx=bx-ax;dy=by-ay
        if abs(dx)<=max(3,.12*abs(dy)) and abs(dy)>=18:
            v.append((.5*(ax+bx),min(ay,by),max(ay,by)))
        elif abs(dx)>=15 and .10<abs(dy/dx)<1.55:
            d.append((ax,ay,bx,by))
    if not v or len(v)>360:return []
    v.sort()
    out=[]
    for i,(left,topl,botl) in enumerate(v):
        for right,topr,botr in v[i+1:]:
            dx=right-left
            if dx>160:break
            if dx<15:continue
            overlap=max(0,min(botl,botr)-max(topl,topr))
            if overlap<.40*min(botl-topl,botr-topr):continue

            spanning=[]
            for ax,ay,bx,by in d:
                xx1=min(ax,bx);xx2=max(ax,bx)
                if xx1>left+max(5,.28*dx) or xx2<right-max(5,.28*dx):continue
                slope=(by-ay)/(bx-ax)
                yl=ay+slope*(left-ax)
                yr=ay+slope*(right-ax)
                if not (min(topl,topr)-12<=yl<=max(botl,botr)+12 and
                        min(topl,topr)-12<=yr<=max(botl,botr)+12):continue
                spanning.append((yl,yr,slope))
            if len(spanning)<2:continue
            spanning.sort(key=lambda k:(k[0]+k[1]))
            for lo in spanning[:3]:
                for hi in spanning[-3:]:
                    if lo is hi:continue
                    hleft=hi[0]-lo[0];hright=hi[1]-lo[1]
                    if min(hleft,hright)<13 or max(hleft,hright)>150:continue
                    taper=max(hleft,hright)/max(1,min(hleft,hright))
                    if taper<1.22 or taper>3.6:continue
                    if max(abs(lo[0]-topl),abs(lo[1]-topr))>max(10,.24*max(hleft,hright)):
                        continue
                    if max(abs(hi[0]-botl),abs(hi[1]-botr))>max(10,.24*max(hleft,hright)):
                        continue
                    ytop=min(lo[0],lo[1]);ybot=max(hi[0],hi[1])
                    if ybot-ytop>170:continue
                    sup1=line_support(ink,left,lo[0],right,lo[1])
                    sup2=line_support(ink,left,hi[0],right,hi[1])
                    if min(sup1,sup2)<.58:continue
                    v1=line_support(ink,left,lo[0],left,hi[0])
                    v2=line_support(ink,right,lo[1],right,hi[1])
                    if min(v1,v2)<.43:continue
                    score=.45+.18*min(sup1,sup2)+.17*min(v1,v2)+.12*min(1,(taper-1.2)/.6)
                    out.append(Shape(left-2,ytop-2,right+2,ybot+2,
                            "tapered_rotor",min(.90,score),
                            f"two end faces, tapered top/bottom, edge support {min(sup1,sup2):.2f}",
                            "hough-open-trapezoid"))
                    break
    return out

def circle_candidates(ink,roi):

    x0,y0,x1,y1=roi
    patch=ink[y0:y1,x0:x1]
    if min(patch.shape)<50:return []
    gray=255-patch
    max_r=min(75, int(min(gray.shape)*.22))
    if max_r<13:return []
    circles=cv2.HoughCircles(gray,cv2.HOUGH_GRADIENT,dp=1.3,
            minDist=25,param1=115,param2=26,minRadius=12,maxRadius=max_r)
    if circles is None:return []
    out=[]
    for xx,yy,rr in np.round(circles[0]).astype(int):
        cx,cy=x0+xx,y0+yy
        angles=np.linspace(0,2*np.pi,60,endpoint=False)
        xs=np.rint(cx+rr*np.cos(angles)).astype(int)
        ys=np.rint(cy+rr*np.sin(angles)).astype(int)
        valid=(xs>=0)&(xs<ink.shape[1])&(ys>=0)&(ys<ink.shape[0])
        if valid.sum()<45:continue
        ring=[]
        for dx in (-2,-1,0,1,2):
            for dy in (-2,-1,0,1,2):
                ring.append(ink[np.clip(ys[valid]+dy,0,ink.shape[0]-1),
                                np.clip(xs[valid]+dx,0,ink.shape[1]-1)]>0)
        fraction=float(np.max(np.asarray(ring),axis=0).mean())
        if fraction<.68:continue
        r2=max(5,int(rr*.63))
        inner=ink[max(0,cy-r2):cy+r2,max(0,cx-r2):cx+r2]
        density=float(np.mean(inner>0)) if inner.size else 0.
        if density<.04:continue
        out.append(Shape(cx-rr,cy-rr,cx+rr,cy+rr,
                         "circular_rotary_candidate",min(.73,.40+.30*fraction),
                         f"circular machine; internal ink fraction {density:.2f}",
                         "hough-circle"))
    return out

def hough_rotated(ink,roi):

    H,W=ink.shape
    out=hough_open_trapezoids(ink,roi)

    if (roi[2]-roi[0])*(roi[3]-roi[1])>550000:return out
    x0,y0,x1,y1=roi
    tile=ink[y0:y1,x0:x1]
    if tile.size==0:return out
    rotated=cv2.rotate(tile,cv2.ROTATE_90_CLOCKWISE)
    items=hough_open_trapezoids(rotated,(0,0,rotated.shape[1],rotated.shape[0]))

    tileH=tile.shape[0]
    for shape in items:
        xA,yA=shape.y1,tileH-1-shape.x2
        xB,yB=shape.y2,tileH-1-shape.x1
        out.append(Shape(x0+xA,y0+yA,x0+xB,y0+yB,
                         shape.family,shape.score,shape.evidence,
                         "hough-rot90"))
    return out

def deduplicate(shapes,limit=250):

    result=[]
    ordered=sorted(shapes,key=lambda q:(q.score,(q.x2-q.x1)*(q.y2-q.y1)),reverse=True)
    for s in ordered:
        if s.x2-s.x1<8 or s.y2-s.y1<8:continue
        duplicate=False
        for old in result:
            d=math.hypot(s.center[0]-old.center[0],s.center[1]-old.center[1])
            if box_iou(s,old)>.46 or (d<.23*min(s.size,old.size) and
                    max(s.size,old.size)/min(s.size,old.size)<1.7):
                duplicate=True;break
        if duplicate:continue
        result.append(s)
        if len(result)>=limit:break
    return result

def coupled_candidates(shapes,ink):

    tapered=[s for s in shapes if s.family=="tapered_rotor"]
    result=[]
    for i,a in enumerate(tapered):
        for b in tapered[i+1:]:
            if a.size<15 or b.size<15:continue

            adx=abs(a.center[0]-b.center[0]);ady=abs(a.center[1]-b.center[1])
            horizontal=(ady<.36*min(a.size,b.size) and adx>.45*max(a.size,b.size))
            vertical=(adx<.36*min(a.size,b.size) and ady>.45*max(a.size,b.size))
            if not (horizontal or vertical):continue
            if horizontal:
                left,right=sorted((a,b),key=lambda q:q.center[0])
                gap=right.x1-left.x2
                if gap<2 or gap>2.2*max(left.size,right.size):continue
                yy=(left.center[1]+right.center[1])/2
                support=line_support(ink,left.x2,yy,right.x1,yy,radius=2)
            else:
                top,bottom=sorted((a,b),key=lambda q:q.center[1])
                gap=bottom.y1-top.y2
                if gap<2 or gap>2.2*max(top.size,bottom.size):continue
                xx=(top.center[0]+bottom.center[0])/2
                support=line_support(ink,xx,top.y2,xx,bottom.y1,radius=2)
            if support<.58:continue
            score=min(.97,.65+.20*support+.10*min(a.score,b.score))
            result.append(Shape(min(a.x1,b.x1),min(a.y1,b.y1),
                max(a.x2,b.x2),max(a.y2,b.y2),"coupled_rotating_train",
                score,"two tapered rotating elements with shared shaft",
                "paired-rotors"))
    return result

def load_templates():
    if not (USE_SAMPLE_MATCHING and SAMPLES_DIR.is_dir()):return []
    samples=[]
    for family in ("turbine","expander","coupled"):
        for p in sorted((SAMPLES_DIR/family).glob("*"))[:35]:
            if p.suffix.lower() not in (".png",".jpg",".jpeg",".bmp"):continue
            try: im=read_image(p)
            except (OSError,ValueError):continue
            gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)

            _,bw=cv2.threshold(gray,0,255,cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)
            coords=cv2.findNonZero(bw)
            if coords is None:continue
            x,y,w,h=cv2.boundingRect(coords)
            if min(w,h)<8:continue
            bw=bw[max(0,y-3):min(bw.shape[0],y+h+3),
                  max(0,x-3):min(bw.shape[1],x+w+3)]
            samples.append((family,bw,p.name))
    return samples

def template_candidates(ink,roi,templates):

    if not templates:return []
    x0,y0,x1,y1=roi
    tile=ink[y0:y1,x0:x1]
    out=[]

    for fam,ref,name in templates[:35]:
        for rot in range(4):
            rotated=np.rot90(ref,k=rot)
            for size_factor in (.65,.85,1.0,1.25,1.55):
                w=int(round(rotated.shape[1]*size_factor))
                h=int(round(rotated.shape[0]*size_factor))
                if min(w,h)<12 or max(w,h)>175 or w>=tile.shape[1] or h>=tile.shape[0]:
                    continue
                sample=cv2.resize(rotated,(w,h),interpolation=cv2.INTER_AREA)
                if np.std(sample)<22:continue
                response=cv2.matchTemplate(tile,sample,cv2.TM_CCOEFF_NORMED)
                kernel=cv2.getStructuringElement(cv2.MORPH_RECT,(max(7,w//2)|1,max(7,h//2)|1))
                peaks=cv2.dilate(response,kernel)
                ys,xs=np.where((response>.73) & (response>=peaks-.00001))
                ranked=sorted(zip(xs.tolist(),ys.tolist()),key=lambda xy:-float(response[xy[1],xy[0]]))[:7]
                for xx,yy in ranked:
                    corr=float(response[yy,xx])

                    out.append(Shape(x0+xx,y0+yy,x0+xx+w,y0+yy+h,
                                     "sample_"+fam,min(.95,corr),
                                     f"template {name} corr={corr:.2f}","multiscale-template"))
    return deduplicate(out,140)

def find_candidates(ink,roi,templates=None,local=False):
    items=contour_shape_candidates(ink,roi)
    if local:
        items+=hough_rotated(ink,roi)
    items+=circle_candidates(ink,roi)
    if templates and not local:items+=template_candidates(ink,roi,templates)
    items=deduplicate(items,MAX_GEOMETRY_CANDIDATES if not local else 70)
    items+=coupled_candidates(items,ink)
    return deduplicate(items,MAX_GEOMETRY_CANDIDATES if not local else 70)

def scan_easyocr(reader,image,roi,source,target_width=None):

    H,W=image.shape[:2]
    x0,y0,x1,y1=[int(z) for z in roi]
    x0=max(0,x0);y0=max(0,y0);x1=min(W,x1);y1=min(H,y1)
    if x1<=x0 or y1<=y0:return []
    cropped=gray_for_ocr(image[y0:y1,x0:x1])
    factor=1.0
    if target_width is not None:
        factor=min(2.2,max(.55,target_width/max(1,cropped.shape[1])))
        if abs(factor-1)>.03:
            cropped=cv2.resize(cropped,None,fx=factor,fy=factor,
                       interpolation=cv2.INTER_CUBIC if factor>1 else cv2.INTER_AREA)
    try:
        result=reader.readtext(cropped,detail=1,paragraph=False)
    except Exception as e:
        print("WARNING: EasyOCR failed on region",roi,"=>",e)
        return []
    hits=[]
    for quad,text,confidence in result:
        pts=np.asarray(quad,dtype=np.float64).reshape(4,2)
        xs=x0+pts[:,0]/factor
        ys=y0+pts[:,1]/factor
        hits.append(TextHit(str(text),float(confidence),float(xs.min()),float(ys.min()),
                            float(xs.max()),float(ys.max()),source))
    return hits

def ocr_tiles(reader,original,roi):
    x0,y0,x1,y1=roi
    step=max(200,OCR_TILE_EDGE-OCR_TILE_OVERLAP)
    def starts(lo,hi):
        if hi-lo<=OCR_TILE_EDGE:return [lo]
        out=list(range(lo,hi-OCR_TILE_EDGE+1,step))
        end=hi-OCR_TILE_EDGE
        if out[-1]!=end:out.append(end)
        return sorted(set(out))
    all_hits=[]
    for row,y in enumerate(starts(y0,y1)):
        for col,x in enumerate(starts(x0,x1)):
            all_hits+=scan_easyocr(reader,original,(x,y,min(x1,x+OCR_TILE_EDGE),
                                min(y1,y+OCR_TILE_EDGE)),f"tile-{row}-{col}")
    return all_hits

def dedup_words(words):
    out=[]
    for w in sorted(words,key=lambda a:-a.conf):
        if any(w.text.strip().upper()==o.text.strip().upper() and
               abs(w.center[0]-o.center[0])<.55*max(5,w.x2-w.x1) and
               abs(w.center[1]-o.center[1])<.55*max(5,w.y2-w.y1)
               for o in out):continue
        out.append(w)
    return sorted(out,key=lambda w:(w.y1,w.x1))

def parse_equipment_tag(text):

    ss=re.sub(r"[\s_\-–—.:/#]", "",str(text).upper())
    names=(STRONG_TURBINE_PREFIXES+STRONG_EXPANDER_PREFIXES+
           AMBIGUOUS_EQUIPMENT_PREFIXES)
    for prefix in sorted(set(names),key=len,reverse=True):
        if not ss.startswith(prefix):continue
        tail=ss[len(prefix):]
        suffix=""
        if re.fullmatch(r"[0-9]{2,8}[A-Z]",tail):
            suffix=tail[-1];tail=tail[:-1]
        tail=tail.translate(str.maketrans({"O":"0","Q":"0","I":"1","L":"1",
                                           "S":"5","Z":"2","B":"8"}))
        if tail.isdigit() and TAG_MIN_DIGITS<=len(tail)<=TAG_MAX_DIGITS:
            return prefix+tail+suffix,prefix
    return None

def build_tag_inventory(words):
    hits=[]
    for w in words:
        if w.conf<OCR_MIN_CONF:continue
        parsed=parse_equipment_tag(w.text)
        if parsed:
            hits.append(TagHit(parsed[0],parsed[1],w.x1,w.y1,w.x2,w.y2,
                               w.conf,w.source,w.text))

    for a in words:
        tok=re.sub(r"[^A-Z]","",a.text.upper())
        if tok not in set(STRONG_TURBINE_PREFIXES+STRONG_EXPANDER_PREFIXES+
                          AMBIGUOUS_EQUIPMENT_PREFIXES):continue
        if a.conf<.30:continue
        for b in words:
            if a is b or b.conf<OCR_MIN_CONF:continue
            ht=max(4,a.y2-a.y1,b.y2-b.y1)
            if abs(a.center[1]-b.center[1])>.7*ht:continue
            if not (-.4*ht <= b.x1-a.x2 <= 2.0*ht):continue
            parsed=parse_equipment_tag(a.text+b.text)
            if not parsed:continue
            hits.append(TagHit(parsed[0],parsed[1],min(a.x1,b.x1),min(a.y1,b.y1),
                       max(a.x2,b.x2),max(a.y2,b.y2),min(a.conf,b.conf),
                       "joined",a.text+" "+b.text))
    out=[]
    for h in sorted(hits,key=lambda h:-h.conf):
        if any(h.tag==q.tag and math.hypot(h.center[0]-q.center[0],
                     h.center[1]-q.center[1])<max(8,.7*(h.y2-h.y1)) for q in out):continue
        out.append(h)
    return out

def is_reference_tag(tag,words):

    for w in words:
        label=re.sub(r"[^A-Z]","",w.text.upper())
        if label not in {"TO","FROM","REF","REFERENCE","SEE"}:continue
        gap=tag.x1-w.x2
        if (-5<=gap<=2.4*max(7,tag.y2-tag.y1) and
                abs(w.center[1]-tag.center[1])<.75*max(w.y2-w.y1,tag.y2-tag.y1)):
            return True
    return False

def joined_text_lines(words):

    lines=[]
    for w in sorted(words,key=lambda z:(z.center[1],z.x1)):
        if w.conf<.18:continue
        best=None
        for ln in lines:
            h=max(5,ln["h"],w.y2-w.y1)
            if abs(w.center[1]-ln["cy"])<.45*h and 0<=w.x1-ln["x2"]<=2.2*h:
                best=ln;break
        if best is None:
            lines.append({"words":[w],"h":w.y2-w.y1,"cy":w.center[1],
                         "x2":w.x2})
        else:
            best["words"].append(w)
            best["x2"]=max(w.x2,best["x2"])
    return [TextHit(" ".join(q.text for q in ln["words"]),
                 min(q.conf for q in ln["words"]),
                 min(q.x1 for q in ln["words"]),min(q.y1 for q in ln["words"]),
                 max(q.x2 for q in ln["words"]),max(q.y2 for q in ln["words"]),
                 "joined-line") for ln in lines if len(ln["words"])>=2]

def best_adjacent_label(shape, words, W):

    options=[]
    for hit in words:
        positive=POSITIVE_REGEX.search(hit.text)
        negative=NEGATIVE_REGEX.search(hit.text)
        if not (positive or negative):continue
        d=dist_to_box(*hit.center,shape)
        limit=min(.055*W,max(95.,2.5*shape.size))
        if d>limit:continue
        if hit.conf<.18:continue
        options.append((d/(max(shape.size,30.)),hit,positive,negative))
    options.sort(key=lambda x:x[0])
    if not options:return "", "", ""

    positive=[p for p in options if p[2]]
    negative=[p for p in options if p[3] and not p[2]]
    pos=positive[0] if positive else None
    neg=negative[0] if negative else None
    if pos and (not neg or pos[0]<=1.1*neg[0]):
        text=pos[1].text
        cls="EXPANDER" if "EXPAND" in text.upper() else "TURBINE"
        return cls,text,""
    if neg:return "", "",neg[1].text
    return "","",""

def association(shape,tag,W):
    d=dist_to_box(*tag.center,shape)
    near=min(.080*W,max(75.,3.5*shape.size))
    if d>near:return 0.,d

    score=math.exp(-d/max(29.,1.5*shape.size))
    return score,d

def optimize_shape_tag_associations(shapes,tags,W):

    proposals=[]
    for i,s in enumerate(shapes):
        for j,t in enumerate(tags):
            a,d=association(s,t,W)
            if a<.28:continue
            utility=.53*a+.35*s.score+.12*t.conf
            if s.family=="coupled_rotating_train":utility+=.03
            proposals.append((utility,i,j,a,d))
    proposals.sort(reverse=True)
    assigned={};used_occ=set();used_ids=set()
    for _,i,j,a,d in proposals:
        if i in assigned or j in used_occ:continue

        if tags[j].tag in used_ids:continue
        assigned[i]=(tags[j],a,d)
        used_occ.add(j);used_ids.add(tags[j].tag)
    return assigned,used_ids

def draw_bbox(image,shape,color,label,thickness=2):
    H,W=image.shape[:2]
    x1,y1,x2,y2=(max(0,round(shape.x1)),max(0,round(shape.y1)),
                 min(W-1,round(shape.x2)),min(H-1,round(shape.y2)))
    cv2.rectangle(image,(x1,y1),(x2,y2),color,thickness)
    fontsize=.47 if W<=2500 else .63
    (tw,th),_=cv2.getTextSize(label,cv2.FONT_HERSHEY_SIMPLEX,fontsize,2)
    ty=max(th+5,y1-6)
    cv2.rectangle(image,(x1,max(0,ty-th-5)),(min(W-1,x1+tw+5),ty+3),
                  (255,255,255),-1)
    cv2.putText(image,label,(x1+2,ty),cv2.FONT_HERSHEY_SIMPLEX,
                fontsize,color,2,cv2.LINE_AA)

def csv_write(path, rows, cols):
    with open(path,"w",newline="",encoding="utf-8-sig") as f:
        writer=csv.DictWriter(f,fieldnames=cols,extrasaction="ignore")
        writer.writeheader();writer.writerows(rows)

def scale_shapes(shapes,factor,H,W):
    return [safe_clip_box(Shape(s.x1/factor,s.y1/factor,s.x2/factor,s.y2/factor,
                     s.family,s.score,s.evidence,s.method),W,H) for s in shapes]

def tag_local_recovery(original,tag,scale,shapes,work,ink):

    H,W=original.shape[:2]
    cx,cy=tag.center
    radius=min(max(170,int(W*.065)),round(W*.13))
    rx=min(W,round(1.3*radius));ry=min(H,round(.85*radius))
    x0=max(0,int(cx-rx));x1=min(W,int(cx+rx))
    y0=max(0,int(cy-ry));y1=min(H,int(cy+ry))
    if x1-x0<50 or y1-y0<50:return []
    cut=original[y0:y1,x0:x1]

    cut,s=scaled_copy(cut,1350)
    local_ink=bgr_to_ink(cut)
    region=(0,0,local_ink.shape[1],local_ink.shape[0])
    found=find_candidates(local_ink,region,None,local=True)
    mapped=[]
    for sh in found:
        item=Shape(x0+sh.x1/s,y0+sh.y1/s,x0+sh.x2/s,y0+sh.y2/s,
                   sh.family,sh.score,sh.evidence,"tag-guided/"+sh.method)
        if dist_to_box(cx,cy,item) <= min(.08*W,max(90,3.8*item.size)):
            mapped.append(item)
    return mapped

def scan_ocr(reader,image):
    roi=rect_from_fraction(image,OCR_REGION)
    print("EasyOCR: global pass",flush=True)
    words=scan_easyocr(reader,image,roi,"whole",OCR_GLOBAL_WIDTH)
    if OCR_TILED_PASS and image.shape[1]>3600:
        print("EasyOCR: original-resolution tiled pass",flush=True)
        words+=ocr_tiles(reader,image,roi)
    return dedup_words(words)

def analyze(original,reader,output_dir,verbose=True):
    H,W=original.shape[:2]
    work,s=scaled_copy(original,WORK_WIDTH)
    ink=bgr_to_ink(work)
    roi=rect_from_fraction(work,PROCESS_REGION)
    if verbose:print("Image",W,"x",H,"| geometry",work.shape[1],"x",work.shape[0],
                     "| process ROI",roi,flush=True)
    samples=load_templates()
    if verbose:print("Optional template samples:",len(samples),flush=True)
    raw_shapes=find_candidates(ink,roi,samples,local=False)
    shapes=scale_shapes(raw_shapes,s,H,W)
    if verbose:print("Initial geometry proposals:",len(shapes),flush=True)

    words=scan_ocr(reader,original)
    tags=build_tag_inventory(words)
    text_lines=joined_text_lines(words)
    all_words=dedup_words(words+text_lines)
    if verbose:print("OCR word boxes:",len(words),"equipment tag occurrences:",len(tags),flush=True)

    usable_tags=[t for t in tags if not is_reference_tag(t,words)]

    retry=[]
    for tag in sorted(usable_tags,key=lambda t:-t.conf):
        if len(retry)>=MAX_TAG_RESCUES:break
        if any(association(sh,tag,W)[0]>=.33 for sh in shapes):continue
        retry.append(tag)
    if verbose:print("Tag-driven high-resolution recoveries:",len(retry),flush=True)
    for idx,tag in enumerate(retry,1):
        shapes+=tag_local_recovery(original,tag,s,shapes,work,ink)

    process_box=rect_from_fraction(original,PROCESS_REGION)
    word_recoveries=0
    for word in all_words:
        if word_recoveries>=25:break
        if not POSITIVE_REGEX.search(word.text) or word.conf<.30:continue
        if not (process_box[0]<=word.center[0]<=process_box[2] and
                process_box[1]<=word.center[1]<=process_box[3]):continue
        anchor=TagHit("","",word.x1,word.y1,word.x2,word.y2,
                      word.conf,word.source,word.text)
        if any(association(sh,anchor,W)[0]>=.40 for sh in shapes):continue
        shapes+=tag_local_recovery(original,anchor,s,shapes,work,ink)
        word_recoveries+=1

    shapes=deduplicate(shapes,MAX_GEOMETRY_CANDIDATES)
    assigned,used_ids=optimize_shape_tag_associations(shapes,usable_tags,W)

    for i,shape in enumerate(shapes):
        if shape.family!="coupled_rotating_train" or i in assigned:continue
        for j,other in list(assigned.items()):
            if other[0].prefix not in STRONG_EXPANDER_PREFIXES+STRONG_TURBINE_PREFIXES:
                continue
            if contains_center(shape,shapes[j]) and shape.size>1.3*shapes[j].size:
                assigned[i]=other;del assigned[j];break

    all_rows=[]
    for i,shape in enumerate(shapes):
        tag,assoc,distance=assigned.get(i,(None,0.,float("inf")))
        text_class,label_text,negative=best_adjacent_label(shape,all_words,W)
        prefix=tag.prefix if tag else ""
        strong_tur=prefix in STRONG_TURBINE_PREFIXES
        strong_exp=prefix in STRONG_EXPANDER_PREFIXES
        ambiguous=prefix in AMBIGUOUS_EQUIPMENT_PREFIXES
        strong_geom=(shape.score>=.60 if shape.family=="triangle_turbine_candidate"
                     else shape.score>=.63)
        is_taper=(shape.family in {"tapered_rotor","coupled_rotating_train"} or
                  shape.family.startswith("sample_"))
        if text_class=="EXPANDER":family="EXPANDER"
        elif text_class=="TURBINE":family="TURBINE"
        elif strong_exp:family="EXPANDER"
        elif strong_tur:family="TURBINE"
        else:family="TURBINE_OR_EXPANDER"

        if negative and not text_class:
            status="REJECTED_NEAR_NON_TURBINE_LABEL"
        elif strong_geom and ((text_class and (tag is not None or
                                    shape.score>=.76)) or
                              (tag is not None and (strong_exp or strong_tur)
                               and assoc>=.31 and (is_taper or shape.score>=.76 or
                              (shape.family=="triangle_turbine_candidate" and assoc>=.65)))):
            status="CONFIRMED"
        elif tag is not None or text_class or shape.score>=MIN_GEOMETRY_SCORE:
            status="REVIEW"
        else:
            status="REJECTED_WEAK"

        if shape.family=="circular_rotary_candidate" and not text_class:
            status="REVIEW" if tag else "REJECTED_WEAK"
        if shape.family=="triangle_turbine_candidate" and not(text_class or
                                                        (tag and (strong_exp or strong_tur))):
            status="REVIEW" if tag else "REJECTED_WEAK"
        if ambiguous and not text_class and status=="CONFIRMED":status="REVIEW"

        all_rows.append({"candidate_id":i+1,"tag":tag.tag if tag else "",
           "tag_prefix":prefix,"category":family,"symbol_family":shape.family,
           "status":status,"geometry_score":round(shape.score,3),
           "association_score":round(assoc,3),"ocr_confidence":round(tag.conf,3) if tag else 0,
           "distance_to_tag":round(distance,1) if math.isfinite(distance) else "",
           "x1":round(shape.x1),"y1":round(shape.y1),
           "x2":round(shape.x2),"y2":round(shape.y2),
           "detection_method":shape.method,"shape_evidence":shape.evidence,
           "identity_text":label_text,"negative_label":negative,
           "ocr_source":tag.source if tag else ""})

    for a,shape in enumerate(shapes):
        if all_rows[a]["symbol_family"]!="coupled_rotating_train":continue
        if all_rows[a]["status"] not in {"CONFIRMED","REVIEW"}:continue
        if not all_rows[a]["tag"] and not all_rows[a]["identity_text"]:continue
        for b,small in enumerate(shapes):
            if a==b or all_rows[b]["tag"]:continue
            if contains_center(shape,small) and shape.size>1.20*small.size:
                all_rows[b]["status"]="SUPPRESSED_COMPONENT"

    confirmed=[r for r in all_rows if r["status"]=="CONFIRMED"]
    review=[r for r in all_rows if r["status"]=="REVIEW"]
    excluded=[r for r in all_rows if r["status"].startswith("REJECTED")]
    output_dir.mkdir(parents=True,exist_ok=True)
    columns=list(all_rows[0].keys()) if all_rows else [
         "candidate_id","tag","tag_prefix","category","symbol_family","status",
         "geometry_score","association_score","ocr_confidence","distance_to_tag",
         "x1","y1","x2","y2","detection_method","shape_evidence",
         "identity_text","negative_label","ocr_source"]
    csv_write(output_dir/"turbines_expanders_all_candidates.csv",all_rows,columns)
    csv_write(output_dir/"turbines_expanders_confirmed.csv",confirmed,columns)
    csv_write(output_dir/"turbines_expanders_review.csv",review,columns)
    csv_write(output_dir/"rejected_non_turbine_shapes.csv",excluded,columns)
    audit=[]
    for t in tags:
        reference=is_reference_tag(t,words)
        name=next((r["status"] for r in all_rows if r["tag"]==t.tag),"UNMATCHED")
        audit.append({"tag":t.tag,"prefix":t.prefix,"ocr_confidence":round(t.conf,3),
                      "source":t.source,"raw":t.raw,"x1":round(t.x1),"y1":round(t.y1),
                      "x2":round(t.x2),"y2":round(t.y2),
                      "audit_status":"FLOW_REFERENCE" if reference else name})
    audit_cols=["tag","prefix","ocr_confidence","source","raw","x1","y1",
                "x2","y2","audit_status"]
    csv_write(output_dir/"equipment_tag_audit.csv",audit,audit_cols)
    csv_write(output_dir/"unmatched_equipment_tags.csv",
              [r for r in audit if r["audit_status"]=="UNMATCHED"],audit_cols)
    csv_write(output_dir/"ocr_raw.csv",[
       {"text":w.text,"confidence":round(w.conf,3),"x1":round(w.x1),
        "y1":round(w.y1),"x2":round(w.x2),"y2":round(w.y2),"source":w.source}
       for w in words],
       ["text","confidence","x1","y1","x2","y2","source"])
    with open(output_dir/"turbines_expanders.json","w",encoding="utf-8") as f:
        json.dump({"image_size":{"width":W,"height":H},
                   "confirmed":confirmed,"review":review,
                   "all_candidates":all_rows,"equipment_tags":audit},
                  f,indent=2,ensure_ascii=False)
    verified=original.copy();inspect=original.copy()
    for row in all_rows:
        if row["status"] not in {"CONFIRMED","REVIEW"}:continue
        shp=Shape(row["x1"],row["y1"],row["x2"],row["y2"],"",0,"","")
        label=f"{row['category']} {row['tag'] or '?'}"
        if row["status"]=="CONFIRMED":
            draw_bbox(verified,shp,(20,155,25),label)
            draw_bbox(inspect,shp,(20,155,25),label)
        else:
            draw_bbox(inspect,shp,(0,145,255),"REVIEW "+label,1)
    save_image(output_dir/"turbines_expanders_verified.png",verified)
    save_image(output_dir/"turbines_expanders_review.png",inspect)
    if SAVE_CROPS:
        crops=output_dir/"crops";crops.mkdir(exist_ok=True)
        for row in confirmed+review:
            pad=int(.25*max(row["x2"]-row["x1"],row["y2"]-row["y1"]))+8
            x0=max(0,row["x1"]-pad);x1=min(W,row["x2"]+pad)
            y0=max(0,row["y1"]-pad);y1=min(H,row["y2"]+pad)
            name=f"{row['status']}_{row['candidate_id']:03d}_{row['tag'] or 'untagged'}.png"
            if x1>x0 and y1>y0:save_image(crops/name,original[y0:y1,x0:x1])
    if verbose:
        print("\n===== RESULTS =====",flush=True)
        print("CONFIRMED:",len(confirmed),"REVIEW:",len(review),
              "REJECTED:",len(excluded),flush=True)
        for r in confirmed+review:
            print(r["status"],r["category"],r["tag"] or "(no tag)",
                  r["symbol_family"],"geometry",r["geometry_score"],flush=True)
        print("Results saved to:",output_dir,flush=True)
    return confirmed,review,audit

def main():
    path=choose_image()
    if not path.is_file():raise FileNotFoundError(path)
    original=read_image(path)
    try:
        import easyocr
    except ImportError as exc:
        raise SystemExit("EasyOCR is required. Run: pip install easyocr opencv-python numpy") from exc
    print("Loading EasyOCR (English, GPU="+str(EASYOCR_GPU)+")",flush=True)
    reader=easyocr.Reader(["en"],gpu=EASYOCR_GPU)
    out=OUTPUT_ROOT/path.stem
    analyze(original,reader,out)

if __name__=="__main__":
    main()
