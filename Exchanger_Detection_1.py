from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(r"C:\Users\User\Desktop\New folder (2)")
SAMPLES_DIR = ROOT / "Heat Exchangers Detection Samples"
OUTPUT_DIR = ROOT / "Hybrid_Exchanger_Detection_Results"
PFD_FILENAME = ""

PROCESS_REGION = (0.020, 0.058, 0.775, 0.755)
MAX_WORK_WIDTH = 2200

ENABLE_SAMPLE_MATCHING = True
ENABLE_GEOMETRY = True
ROTATIONS = (0, 90, 180, 270)
SAMPLE_SCALES = (0.40, 0.52, 0.66, 0.82, 1.00, 1.22, 1.50, 1.82)
SAMPLE_NCC_MIN = 0.61
SAMPLE_F1_MIN = 0.42
SAMPLE_ACCEPT_NCC = 0.70
SAMPLE_ACCEPT_F1 = 0.56
PEAKS_PER_VARIANT = 9
MAX_TEMPLATE_SIDE = 350

MIN_CIRCLE_RADIUS = 16
MAX_CIRCLE_RADIUS = 45
GEOMETRY_ACCEPT_SCORE = 0.77
REVIEW_SCORE = 0.60
NMS_IOU = 0.34
MAX_OUTPUTS = 180

INK_THRESHOLD = 211
REMOVE_COLORED_REVISIONS = True

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}

@dataclass
class Detection:
    family: str
    x: int
    y: int
    w: int
    h: int
    score: float
    method: str
    status: str = "REVIEW"
    sample: str = ""
    ncc: float = 0.0
    shape_f1: float = 0.0
    geometry: float = 0.0
    appearance: float = 0.0
    evidence: str = ""

def read_image(path: Path) -> np.ndarray:

    a = np.fromfile(str(path), np.uint8)
    im = cv2.imdecode(a, cv2.IMREAD_UNCHANGED)
    if im is None:
        raise ValueError(f"Cannot read image: {path}")
    if im.ndim == 2:
        return cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    if im.shape[2] == 4:
        alpha = im[:, :, 3:4].astype(np.float32) / 255.
        return np.clip(im[:, :, :3] * alpha + 255 * (1 - alpha), 0, 255).astype(np.uint8)
    return im[:, :, :3]

def write_png(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", image)
    if not ok:
        raise OSError(f"Failed encoding {path}")
    buf.tofile(str(path))

def ink_binary(bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    ink = (gray < INK_THRESHOLD).astype(np.uint8) * 255
    if REMOVE_COLORED_REVISIONS:
        high = bgr.max(2).astype(np.int16)
        low = bgr.min(2).astype(np.int16)
        chroma = ((high - low) >= 38) & (high > 125)
        ink[chroma] = 0
    return ink

def tight_binary(image: np.ndarray) -> np.ndarray | None:
    pts = cv2.findNonZero(image)
    if pts is None:
        return None
    x, y, w, h = cv2.boundingRect(pts)
    p = 2
    return image[max(0,y-p):min(image.shape[0],y+h+p),
                 max(0,x-p):min(image.shape[1],x+w+p)]

def samples_from_folder(folder: Path):
    refs = []
    if not folder.exists():
        print(f"[INFO] No samples folder ({folder}). Geometry will still run.")
        return refs
    for file in sorted(folder.rglob("*")):
        if not file.is_file() or file.suffix.lower() not in IMAGE_EXTS:
            continue
        try:
            pic = read_image(file)
            ink = tight_binary(ink_binary(pic))
            if ink is None or min(ink.shape) < 8 or max(ink.shape) > 800:
                continue
            fraction = np.count_nonzero(ink) / ink.size
            if not 0.012 < fraction < 0.88:
                continue
            rel = file.relative_to(folder)
            name = rel.as_posix()
            family = rel.parts[0] if len(rel.parts) > 1 else file.stem
            refs.append((name, family, ink))
        except Exception as exc:
            print(f"[SKIP] {file.name}: {exc}")
    return refs

def choose_pfd() -> Path:
    if PFD_FILENAME:
        path = Path(PFD_FILENAME)
        return path if path.is_absolute() else ROOT / path
    try:
        from tkinter import Tk, filedialog
        root = Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        name = filedialog.askopenfilename(
            parent=root, initialdir=str(ROOT),
            title="Choose a PFD image", filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp")])
        root.destroy()
        if name:
            return Path(name)
    except Exception as exc:
        print(f"Image picker unavailable: {exc}")
    raise ValueError("No PFD image was selected. Set PFD_FILENAME in the settings.")

def rect_iou(a: Detection, b: Detection) -> float:
    x0, y0 = max(a.x,b.x), max(a.y,b.y)
    x1, y1 = min(a.x+a.w,b.x+b.w), min(a.y+a.h,b.y+b.h)
    inter = max(0,x1-x0)*max(0,y1-y0)
    union = a.w*a.h+b.w*b.h-inter
    return inter/union if union > 0 else 0.

def same_object(a: Detection, b: Detection) -> bool:
    if rect_iou(a,b) >= NMS_IOU:
        return True

    if a.family == b.family:
        xi=max(a.x,b.x); yi=max(a.y,b.y)
        xj=min(a.x+a.w,b.x+b.w); yj=min(a.y+a.h,b.y+b.h)
        overlap=max(0,xj-xi)*max(0,yj-yi)
        if overlap/max(1,min(a.w*a.h,b.w*b.h))>.73:
            return True
    cx,cy = a.x+a.w/2,a.y+a.h/2
    dx,dy = b.x+b.w/2,b.y+b.h/2

    return (abs(cx-dx) <= .20*min(a.w,b.w) and
            abs(cy-dy) <= .20*min(a.h,b.h))

def prefer(a: Detection, b: Detection) -> Detection:
    methods = set(a.method.split("+")) | set(b.method.split("+"))
    winner = a if a.score >= b.score else b
    if {"sample", "geometry"}.issubset(methods):

        geometry_item = next((d for d in (a,b) if d.method == "geometry"),None)
        if geometry_item is not None:
            winner = geometry_item
        winner.score = min(.99, max(a.score, b.score) + .06)
    winner.method = "+".join(sorted(methods))
    winner.status = "MATCH" if winner.score >= GEOMETRY_ACCEPT_SCORE else "REVIEW"
    if not winner.sample:
        winner.sample = a.sample or b.sample
    winner.geometry = max(a.geometry, b.geometry)
    winner.appearance = max(a.appearance, b.appearance)
    winner.ncc = max(a.ncc, b.ncc)
    winner.shape_f1 = max(a.shape_f1,b.shape_f1)
    winner.evidence = (a.evidence + "; " + b.evidence)[:480]
    return winner

def consolidate(items: list[Detection]) -> list[Detection]:
    items = sorted(items, key=lambda d:d.score, reverse=True)
    chosen: list[Detection] = []
    for d in items:
        if d.score < REVIEW_SCORE:
            continue
        hit = next((i for i,p in enumerate(chosen) if same_object(d,p)), None)
        if hit is None:
            chosen.append(d)
        else:
            chosen[hit] = prefer(chosen[hit], d)
    return sorted(chosen, key=lambda q:q.score, reverse=True)[:MAX_OUTPUTS]

def rotate_90(t: np.ndarray, deg: int) -> np.ndarray:
    return (t if deg == 0 else cv2.rotate(t, {90:cv2.ROTATE_90_CLOCKWISE,
                180:cv2.ROTATE_180,270:cv2.ROTATE_90_COUNTERCLOCKWISE}[deg]))

def soft_f1(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape:
        return 0.
    aa, bb = (a > 0).astype(np.uint8), (b > 0).astype(np.uint8)
    if aa.sum() < 8 or bb.sum() < 8:
        return 0.
    k = np.ones((3,3),np.uint8)
    ra = np.logical_and(aa>0,cv2.dilate(bb,k)>0).sum()/max(1,aa.sum())
    rb = np.logical_and(bb>0,cv2.dilate(aa,k)>0).sum()/max(1,bb.sum())
    return float(2*ra*rb/(ra+rb+1e-8))

def sample_family(family: str) -> str:
    s = family.lower()
    if "air" in s or "fan" in s:
        return "air_cooler"
    if "circ" in s or "round" in s:
        return "circular_exchanger"
    if "rect" in s or "box" in s:
        return "rectangular_exchanger"
    if "shell" in s or "tube" in s or "horiz" in s:
        return "shell_tube_exchanger"
    return family

def local_maxima(scores: np.ndarray, threshold: float, top_n: int):
    k = cv2.getStructuringElement(cv2.MORPH_RECT,(13,13))
    maximum = cv2.dilate(scores,k)
    yy,xx = np.where((scores>=threshold)&(scores >= maximum-1e-6))
    if not len(xx):
        return []
    values = scores[yy,xx]
    inds = np.argsort(values)[-top_n:][::-1]
    return [(int(xx[j]),int(yy[j]),float(values[j])) for j in inds]

def template_proposals(ink:np.ndarray, refs, roi:tuple[int,int,int,int]) -> list[Detection]:

    x0,y0,x1,y1 = roi
    field = ink[y0:y1,x0:x1]
    out=[]
    for k,(name, folder_family, original) in enumerate(refs,1):
        print(f"[TEMPLATE {k}/{len(refs)}] {name}",flush=True)
        seen_shapes=set()
        for deg in ROTATIONS:
            oriented=rotate_90(original,deg)
            for scale in SAMPLE_SCALES:
                nw,nh=int(round(oriented.shape[1]*scale)),int(round(oriented.shape[0]*scale))
                if not(11<=min(nw,nh) and max(nw,nh)<=MAX_TEMPLATE_SIDE):
                    continue
                if nw>=field.shape[1] or nh>=field.shape[0]:
                    continue

                tpl=cv2.resize(oriented,(nw,nh),interpolation=cv2.INTER_NEAREST)
                key=(nw,nh,tpl.tobytes())
                if key in seen_shapes:
                    continue
                seen_shapes.add(key)
                if np.std(tpl)<8:
                    continue
                corr=cv2.matchTemplate(field,tpl,cv2.TM_CCOEFF_NORMED)
                for x,y,ncc in local_maxima(corr,SAMPLE_NCC_MIN,PEAKS_PER_VARIANT):
                    patch=field[y:y+nh,x:x+nw]
                    f1=soft_f1(tpl,patch)
                    if f1<SAMPLE_F1_MIN:
                        continue
                    score=0.62*ncc+0.38*f1
                    if ncc>=SAMPLE_ACCEPT_NCC and f1>=SAMPLE_ACCEPT_F1:
                        score=max(score,.79)
                    out.append(Detection(
                        sample_family(folder_family),x+x0,y+y0,nw,nh,
                        round(score,3),"sample", "MATCH" if score>=GEOMETRY_ACCEPT_SCORE else "REVIEW",
                        sample=name,ncc=round(ncc,3),shape_f1=round(f1,3),
                        appearance=round(f1,3),evidence=f"template angle={deg} scale={scale}"))
    print(f"[TEMPLATE] Candidate matches before NMS: {len(out)}")
    return consolidate(out)

def bound_roi(img_shape, region):
    h,w=img_shape[:2]
    x0=max(0,min(w-2,int(region[0]*w)))
    y0=max(0,min(h-2,int(region[1]*h)))
    x1=max(x0+1,min(w,int(region[2]*w)))
    y1=max(y0+1,min(h,int(region[3]*h)))
    return x0,y0,x1,y1

def ring_coverage(ink:np.ndarray, cx:int, cy:int, r:int) -> float:
    yy,xx=ink.shape[:2]
    theta=np.linspace(0,2*np.pi,120,endpoint=False)
    cov=[]
    for dr in (-2,-1,0,1,2):
        xx0=np.clip(np.rint(cx+(r+dr)*np.cos(theta)).astype(int),0,xx-1)
        yy0=np.clip(np.rint(cy+(r+dr)*np.sin(theta)).astype(int),0,yy-1)
        cov.append(ink[yy0,xx0]>0)
    return float(np.any(cov,axis=0).mean())

def diagonal_line_score(ink:np.ndarray, x:int,y:int,w:int,h:int,
                        internal_margin:float=.12) -> tuple[float,int]:

    dx=max(2,int(w*internal_margin)); dy=max(2,int(h*internal_margin))
    patch=ink[y+dy:y+h-dy,x+dx:x+w-dx]
    if min(patch.shape[:2])<8:
        return 0.,0

    length=max(7,int(min(w,h)*.33))
    ls=cv2.HoughLinesP(patch,1,np.pi/180,max(6,length//2),
                       minLineLength=length,maxLineGap=3)
    max_len=0.
    number=0
    if ls is not None:
        for ax,ay,bx,by in ls[:,0]:
            theta=abs(math.degrees(math.atan2(int(by-ay),int(bx-ax))))
            if 18<theta<75 or 105<theta<162:
                number+=1
                max_len=max(max_len,float(math.hypot(int(bx-ax),int(by-ay))))
    return min(1.,max_len/max(1.,.70*min(w,h))),number

def circular_exchangers(gray:np.ndarray, ink:np.ndarray, roi)->list[Detection]:
    x0,y0,x1,y1=roi
    crop=gray[y0:y1,x0:x1]
    blur=cv2.medianBlur(crop,3)
    cs=cv2.HoughCircles(blur,cv2.HOUGH_GRADIENT,dp=1.2,minDist=19,
                        param1=125,param2=18,
                        minRadius=MIN_CIRCLE_RADIUS,maxRadius=MAX_CIRCLE_RADIUS)
    if cs is None:
        return []
    out=[]
    for a,b,rr in cs[0]:
        cx,cy,r=round(float(a))+x0,round(float(b))+y0,round(float(rr))
        if cx-r-2<x0 or cy-r-2<y0 or cx+r+2>=x1 or cy+r+2>=y1:
            continue
        ring=ring_coverage(ink,cx,cy,r)
        if ring<.83:
            continue

        half=max(5,round(.72*r))
        diags,nd=diagonal_line_score(ink,cx-half,cy-half,2*half,2*half,.05)
        density=float(np.mean(ink[cy-half:cy+half,cx-half:cx+half]>0))
        if nd==0 or diags<.58 or density>.28:
            continue
        sc=min(.96,.37+.30*ring+.32*diags+.05*min(nd,2)-.15*max(0.,density-.19))
        out.append(Detection("circular_exchanger",cx-r,cy-r,2*r,2*r,
                        round(sc,3),"geometry", "MATCH" if sc>=GEOMETRY_ACCEPT_SCORE else "REVIEW",
                        geometry=round(ring,3),appearance=round(diags,3),
                        evidence=f"circle rim={ring:.2f} interior diagonal={diags:.2f}"))
    return consolidate(out)

def segment_walls(ink:np.ndarray, roi)->list[tuple[int,int,int]]:
    x0,y0,x1,y1=roi
    field=ink[y0:y1,x0:x1]
    long=cv2.morphologyEx(field,cv2.MORPH_OPEN,np.ones((1,11),np.uint8))
    count,_,stats,_=cv2.connectedComponentsWithStats(long,8)
    segments=[]
    for x,y,w,h,area in stats[1:]:
        if 18<=w<=175 and h<=5 and area>=13:
            segments.append((int(x+x0),int(y+y0),int(w)))
    return sorted(segments,key=lambda z:z[1])

def line_port_count(ink:np.ndarray,x:int,y:int,w:int,h:int)->int:
    H,W=ink.shape
    xm=x+w//2;ym=y+h//2
    span=max(6,min(15,round(min(w,h)*.43)))
    rad=max(2,min(5,round(min(w,h)*.14)))
    def filled(im,axis):
        return im.size>0 and float(np.any(im>0,axis=axis).mean())>.60
    p=0
    if x-span>=0 and filled(ink[max(0,ym-rad):min(H,ym+rad+1),x-span:x-2],axis=0):p+=1
    if x+w+span<W and filled(ink[max(0,ym-rad):min(H,ym+rad+1),x+w+2:x+w+span],axis=0):p+=1
    if y-span>=0 and filled(ink[y-span:y-2,max(0,xm-rad):min(W,xm+rad+1)],axis=1):p+=1
    if y+h+span<H and filled(ink[y+h+2:y+h+span,max(0,xm-rad):min(W,xm+rad+1)],axis=1):p+=1
    return p

def fan_signature(ink:np.ndarray,x:int,y:int,w:int,h:int)->tuple[float,bool]:

    H,W=ink.shape
    xa=max(0,x-3);xb=min(W,x+w+3)
    ya=max(0,y+h+1);yb=min(H,y+h+max(25,round(h*2.9),round(w*.42)))
    below=ink[ya:yb,xa:xb]
    if min(below.shape)<9:
        return 0.,False
    ls=cv2.HoughLinesP(below,1,np.pi/180,threshold=6,
                       minLineLength=max(7,round(.13*w)),maxLineGap=3)
    left=right=0
    if ls is not None:
        for a,b,c,d in ls[:,0]:
            theta=math.degrees(math.atan2(int(d-b),int(c-a)))
            if 18<theta<80 or -160<theta<-100:left+=1
            if -80<theta<-18 or 100<theta<160:right+=1

    motor=False
    contours,_=cv2.findContours(below,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
        xx,yy,ww,hh=cv2.boundingRect(c)
        if 7<=ww<=min(32,w*.55) and .65<ww/max(1,hh)<1.5:
            area=cv2.contourArea(c)
            if area>35 and .45<area/(ww*hh)<.9 and abs(xx+ww/2-below.shape[1]/2)<w*.22:
                motor=True
                break

    return (min(1.,.29*min(left,2)+.29*min(right,2)+.14*int(motor)),motor)

def walls_extend_upward(ink:np.ndarray, x:int,y:int,w:int) -> bool:

    top=max(0,y-38)
    if y-top<20:
        return False
    coverage=[]
    for px in (x,x+w-1):
        sample=ink[top:y-4,max(0,px-2):min(ink.shape[1],px+3)]
        coverage.append(float(np.any(sample>0,axis=1).mean()))
    return min(coverage)>.72

def rectangle_exchangers(ink:np.ndarray,roi)->list[Detection]:
    x0,y0,x1,y1=roi
    segments=segment_walls(ink,roi)
    dilated=cv2.dilate(ink,np.ones((3,3),np.uint8))
    out=[]
    for i,(ax,ay,aw) in enumerate(segments):
        for bx,by,bw in segments[i+1:]:
            height=by-ay
            if height>150:break
            if height<9:continue
            if abs(ax-bx)>max(5,.10*min(aw,bw)):continue
            if abs((ax+aw)-(bx+bw))>max(6,.10*min(aw,bw)):continue
            x=round((ax+bx)/2);w=round((aw+bw)/2);y=ay;h=height
            if w<25 or w>160 or h<14 or not(.40<w/h<12):continue
            if x<x0+2 or x+w>=x1-2 or y<y0+2 or y+h>=y1-2:continue
            ys=np.arange(y+2,y+h-1)
            if not len(ys):continue
            left=float(np.mean(dilated[ys,x]>0))
            right=float(np.mean(dilated[ys,x+w-1]>0))
            if min(left,right)<.63:continue
            interior=ink[y+3:y+h-3,x+3:x+w-3]
            if min(interior.shape)<4:continue
            density=float(np.mean(interior>0))
            if density>.39:continue
            ds,nd=diagonal_line_score(ink,x,y,w,h,.11)
            ports=line_port_count(ink,x,y,w,h)
            fan,motor=fan_signature(ink,x,y,w,h) if w/h>=2.75 and h<=38 and w>=44 else (0.,False)
            if fan>0 and walls_extend_upward(ink,x,y,w):
                fan=0.

            cross = ds >= .65 and nd >= 2
            if not cross and fan < .56:continue
            if not cross and fan<.56:continue
            if fan>=.56 and w/h>=2.75:
                family="air_cooler"
                score=min(.98,.37+.23*min(left,right)+.28*fan+.06*min(ports,2)+.07*int(motor))
            else:
                family="rectangular_exchanger"

                score=min(.745,.36+.21*min(left,right)+.21*ds+.08*min(ports,2)+.05*min(3,nd))
            if density>.22:score-=.09

            box_h=(min(y1-y,h+max(25,round(h*2.9),round(w*.42)))
                   if family == "air_cooler" else h)
            out.append(Detection(family,x,y,w,box_h,round(score,3),"geometry",
                    "MATCH" if score>=GEOMETRY_ACCEPT_SCORE else "REVIEW",
                    geometry=round(min(left,right),3),appearance=round(max(ds,fan),3),
                    evidence=f"walls={left:.2f}/{right:.2f} diagonal={nd} ports={ports} fan={fan:.2f}"))
    return consolidate(out)

def capsule_exchangers(ink:np.ndarray,roi)->list[Detection]:

    x0,y0,x1,y1=roi
    field=ink[y0:y1,x0:x1]
    cnts,_=cv2.findContours(field,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    out=[]
    for c in cnts:
        x,y,w,h=cv2.boundingRect(c)
        if not (46<=w<=270 and 16<=h<=90 and 1.9<w/h<9.5):continue
        area=cv2.contourArea(c)
        if area<.57*w*h or area>1.04*w*h:continue
        x+=x0;y+=y0
        if not(x0+2<x and y0+2<y and x+w<x1-2 and y+h<y1-2):continue

        rim=ink[y:y+h,x:x+w]
        if rim.size==0:continue
        corners=np.mean(np.array([rim[1,1],rim[1,-2],rim[-2,1],rim[-2,-2]])>0)
        if corners>.51:continue
        center_y=y+h//2
        cap_l=float(np.mean(ink[max(0,center_y-2):center_y+3,x:x+3]>0))
        cap_r=float(np.mean(ink[max(0,center_y-2):center_y+3,x+w-3:x+w]>0))
        if min(cap_l,cap_r)<.2:continue
        ds,nd=diagonal_line_score(ink,x,y,w,h,.18)

        inner=ink[y+3:y+h-3,x+max(5,w//5):x+w-max(5,w//5)]
        vert=cv2.morphologyEx(inner,cv2.MORPH_OPEN,
                       cv2.getStructuringElement(cv2.MORPH_RECT,(1,max(7,h//3))))
        baffle=float(np.count_nonzero(vert))/max(1,inner.size)
        if nd==0 and baffle<.025:continue
        score=min(.745,.42+.12*min(cap_l,cap_r)+.12*ds+.16*min(1.,baffle/.10))
        out.append(Detection("shell_tube_exchanger",x,y,w,h,round(score,3),"geometry",
                "MATCH" if score>=GEOMETRY_ACCEPT_SCORE else "REVIEW",
                geometry=round(min(cap_l,cap_r),3),appearance=round(max(ds,baffle/.10),3),
                evidence=f"rounded caps + internal baffle={baffle:.3f} diagonal={nd}"))
    return consolidate(out)

def geometric_proposals(gray:np.ndarray,ink:np.ndarray,roi)->list[Detection]:
    groups=[("circular",circular_exchangers),
            ("rectangular / air",lambda g,i,r:rectangle_exchangers(i,r)),
            ("shell with internals",lambda g,i,r:capsule_exchangers(i,r))]
    out=[]
    for title,fn in groups:
        result=fn(gray,ink,roi)
        print(f"[GEOMETRY] {title}: {len(result)} candidates")
        out.extend(result)
    return consolidate(out)

def shape_rescore_samples(candidates:list[Detection], gray:np.ndarray, ink:np.ndarray)->list[Detection]:

    refined=[]
    H,W=ink.shape
    for d in candidates:
        x,y,w,h=d.x,d.y,d.w,d.h
        if x<3 or y<3 or x+w+3>=W or y+h+3>=H:
            continue
        r=0.;note=""
        if d.family=="circular_exchanger":
            cx,cy=x+w//2,y+h//2
            rim=ring_coverage(ink,cx,cy,round(min(w,h)/2))
            diag,_=diagonal_line_score(ink,cx-max(5,w//3),cy-max(5,h//3),
                                       2*max(5,w//3),2*max(5,h//3),.03)
            r=.45*rim+.55*diag
            note=f"rim={rim:.2f} diagonal={diag:.2f}"
        elif d.family=="air_cooler":
            fan,_=fan_signature(ink,x,y,w,min(h,max(9,int(w*.26))))

            r=fan
            note=f"fan={fan:.2f}"
        elif d.family=="rectangular_exchanger":
            ds,_=diagonal_line_score(ink,x,y,w,h)
            r=ds
            note=f"internal strokes={ds:.2f}"
        elif d.family=="shell_tube_exchanger":
            ds,_=diagonal_line_score(ink,x,y,w,h,.18)
            r=ds
            note=f"shell internal diagonal={ds:.2f}"
        else:
            refined.append(d);continue
        d.geometry=max(d.geometry,round(r,3))
        d.evidence += "; " + note

        if r>.52:
            d.score=min(.99,d.score+.045)
        elif r<.16 and d.score<.90:
            d.score=max(.0,d.score-.065)
        d.status="MATCH" if d.score>=GEOMETRY_ACCEPT_SCORE else "REVIEW"
        refined.append(d)
    return refined

def save_results(path:Path,original:np.ndarray,results:list[Detection],
                 working:np.ndarray,factor:float,roi):
    out=OUTPUT_DIR/path.stem
    out.mkdir(parents=True,exist_ok=True)
    annotated=original.copy()
    review=original.copy()

    rows=[]
    for i,d in enumerate(results,1):
        x,y,w,h=(round(d.x/factor),round(d.y/factor),
                 round(d.w/factor),round(d.h/factor))
        rgb=(35,160,35) if d.status=="MATCH" else (0,160,250)
        lab=f"{i:02d} {d.family} {d.score:.2f}"
        cv2.rectangle(annotated,(x,y),(x+w,y+h),(255,0,0) if d.status=="MATCH" else rgb,5)
        cv2.putText(annotated,lab,(x,max(20,y-6)),cv2.FONT_HERSHEY_SIMPLEX,
                    .38,rgb,1,cv2.LINE_AA)
        if d.status=="MATCH":
            cv2.rectangle(review,(x,y),(x+w,y+h),(255,0,0),5)
            xa,ya=max(0,x-7),max(0,y-7)
            xb,yb=min(original.shape[1],x+w+7),min(original.shape[0],y+h+7)
            suffix="".join(ch for ch in d.family if ch.isalnum() or ch=="_")
            write_png(out/"crops"/f"{i:03d}_{suffix}.png",original[ya:yb,xa:xb])
        rows.append({"index":i,"family":d.family,"status":d.status,"method":d.method,
                     "x":x,"y":y,"w":w,"h":h,"score":d.score,"sample":d.sample,
                     "ncc":d.ncc,"shape_f1":d.shape_f1,"geometry":d.geometry,
                     "appearance":d.appearance,"evidence":d.evidence})
    write_png(out/"all_candidates_annotated.png",annotated)
    write_png(out/"accepted_only.png",review)
    with (out/"detections.csv").open("w",newline="",encoding="utf-8-sig") as fh:
        writer=csv.DictWriter(fh,fieldnames=list(rows[0]) if rows else
                              ["index","family","status","method","x","y","w","h","score","sample","ncc","shape_f1","geometry","appearance","evidence"])
        writer.writeheader();writer.writerows(rows)
    count=sum(d.status=="MATCH" for d in results)
    print(f"\n[RESULT] Accepted={count}  Review={len(results)-count}")
    print(f"[RESULT] {out / 'all_candidates_annotated.png'}")
    print(f"[RESULT] {out / 'accepted_only.png'}")
    print(f"[RESULT] {out / 'detections.csv'}")

def main():
    cv2.setNumThreads(2)
    path=choose_pfd()
    if not path.is_file():
        raise FileNotFoundError(path)
    original=read_image(path)
    factor=min(1.,MAX_WORK_WIDTH/original.shape[1])
    working=(cv2.resize(original,None,fx=factor,fy=factor,
                        interpolation=cv2.INTER_AREA) if factor<1 else original)
    gray=cv2.cvtColor(working,cv2.COLOR_BGR2GRAY)
    ink=ink_binary(working)
    roi=bound_roi(working.shape,PROCESS_REGION)
    print(f"PFD={path} | size={original.shape[1]}x{original.shape[0]} | scan ROI={roi}")
    proposals=[]
    if ENABLE_SAMPLE_MATCHING:
        refs=samples_from_folder(SAMPLES_DIR)
        print(f"[SAMPLES] {len(refs)} reference images")
        if refs:
            proposals.extend(shape_rescore_samples(template_proposals(ink,refs,roi),gray,ink))
    if ENABLE_GEOMETRY:
        proposals.extend(geometric_proposals(gray,ink,roi))
    combined=consolidate(proposals)
    print("[COUNTS]",{fam:sum(x.family==fam and x.status=='MATCH' for x in combined)
                      for fam in sorted(set(x.family for x in combined))})
    save_results(path,original,combined,working,factor,roi)

if __name__=="__main__":
    main()
