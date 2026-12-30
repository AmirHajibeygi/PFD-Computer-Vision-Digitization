from __future__ import annotations

import csv
import math
import os
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path

DETECTOR_VERSION = "3.1-separate-stages-verified-20261121"

import cv2
import numpy as np

INPUT_DIR = Path(r"C:\Users\User\Desktop\New folder (2)")
PFD_FILENAME = "page_008.png"

OUTPUT_DIR = Path(__file__).resolve().parent / "Compressor_Blower_Results_V3"

USE_OCR = True
TESSERACT_EXE = None
SHOW_REVIEW = False
SAVE_GEOMETRY_DEBUG = True
PROCESS_REGION = (0.045, 0.085, 0.775, 0.755)

COMPRESSOR_TAG = re.compile(r"\bC[0-9OILSB]{5,7}[A-D]?\b")
BLOWER_TAG = re.compile(r"\b(?:BL|B)[0-9OILSB]{4,7}[A-D]?\b")
ANY_TAG = re.compile(r"\b(?:TK|BL|[CVPHEFRAKB])[0-9OILSB]{5,7}[A-D]?\b")
DIGIT_FIX = str.maketrans({'O':'0','I':'1','L':'1','S':'5','B':'8'})

@dataclass
class Detection:
    cls: str
    family: str
    box: tuple[int,int,int,int]
    geometry: float
    status: str = "REVIEW"
    tag: str = ""
    description: str = ""
    score: float = 0.0
    stages: int = 1
    stage_no: int = 0
    train_size: int = 1
    train_id: str = ""
    reason: str = ""

    @property
    def cx(self): return (self.box[0]+self.box[2])/2
    @property
    def cy(self): return (self.box[1]+self.box[3])/2

def imread_unicode(path: Path):

    with path.open('rb') as f:
        payload = f.read()
    img = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"OpenCV could not decode the PFD image: {path}")
    return img

def imwrite_unicode(path: Path, img):

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    success, encoded = cv2.imencode('.png', img)
    if not success:
        raise OSError(f"OpenCV could not encode PNG: {path}")
    try:
        with path.open('wb') as f:
            f.write(encoded.tobytes())
    except OSError as exc:
        raise OSError(
            f"Cannot write output image: {path}\n"
            f"Try setting OUTPUT_DIR to a writable folder on G:, "
            f"and ensure the file is not open or locked. Original error: {exc}"
        ) from exc

def where_tesseract():
    if TESSERACT_EXE:
        p=Path(TESSERACT_EXE)
        if not p.is_file():
            print("Invalid Tesseract path:", p)
        else: return str(p)
    for exe in ('tesseract.exe','tesseract'):
        found=shutil.which(exe)
        if found: return found
    home=Path(os.environ.get('USERPROFILE',str(Path.home())))
    folders=[home/'Desktop', home/'OneDrive'/'Desktop', INPUT_DIR.parent]
    if os.environ.get('OneDrive'):
        folders.append(Path(os.environ['OneDrive'])/'Desktop')
    for directory in dict.fromkeys(folders):
        if not directory.is_dir(): continue

        for glob in ('tesseract.exe','*/tesseract.exe','*/*/tesseract.exe',
                     'Tesseract-OCR/tesseract.exe'):
            for p in directory.glob(glob):
                if p.is_file(): return str(p)
    for env in ('ProgramFiles','ProgramFiles(x86)','LOCALAPPDATA'):
        if os.environ.get(env):
            p=Path(os.environ[env])/'Tesseract-OCR'/'tesseract.exe'
            if p.is_file(): return str(p)
    return None

def box_iou(a,b):
    x=max(0,min(a[2],b[2])-max(a[0],b[0]))
    y=max(0,min(a[3],b[3])-max(a[1],b[1]))
    inter=x*y
    aa=max(0,a[2]-a[0])*max(0,a[3]-a[1])
    ab=max(0,b[2]-b[0])*max(0,b[3]-b[1])
    return inter/max(1,aa+ab-inter)

def preprocess(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray,(3,3),0)
    _,bw=cv2.threshold(gray,0,255,cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)
    H,W=bw.shape
    x1,y1,x2,y2=PROCESS_REGION
    mask=np.zeros_like(bw)
    mask[int(y1*H):int(y2*H),int(x1*W):int(x2*W)]=255
    return cv2.bitwise_and(bw,mask)

def contour_objects(ink):
    contours,_=cv2.findContours(ink,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    records=[]
    for c in contours:
        x,y,w,h=cv2.boundingRect(c)
        if w<9 or h<9:continue
        area=abs(cv2.contourArea(c))
        if area<50:continue
        per=cv2.arcLength(c,True)
        if per<1:continue
        poly=cv2.approxPolyDP(c,.018*per,True)
        records.append((c,(x,y,x+w,y+h),float(area),poly))
    return records

def is_tapered_stage(poly, box, area):

    x1,y1,x2,y2=box;w=x2-x1;h=y2-y1
    if w<25 or h<27 or w>150 or h>180:return 0.
    if not(.38<=w/h<=1.75): return 0.
    if not(.52<=area/max(1,w*h)<=.88):return 0.
    if len(poly)!=4:return 0.
    pts=sorted(poly.reshape(-1,2).astype(float),key=lambda p:p[0])
    left=sorted(pts[:2],key=lambda p:p[1]);right=sorted(pts[2:],key=lambda p:p[1])
    a,b=left;c,d=right
    if abs(a[0]-b[0])>max(3,.14*w):return 0.
    if abs(c[0]-d[0])>max(3,.14*w):return 0.
    lh=b[1]-a[1];rh=d[1]-c[1]
    if min(lh,rh)<.22*h or max(lh,rh)<.68*h:return 0.
    taper=abs(lh-rh)/max(lh,rh)
    if taper<.23: return 0.

    top_dy=c[1]-a[1];bottom_dy=d[1]-b[1]
    if top_dy*bottom_dy>=0:return 0.
    if min(abs(top_dy),abs(bottom_dy))<.11*h:return 0.
    symmetry=1-abs((a[1]+b[1])-(c[1]+d[1]))/max(1,h)
    if symmetry<.70:return 0.
    return float(np.clip(.62+.22*taper+.15*symmetry,0,1))

def stages_from_contours(records):
    out=[]
    for contour,box,area,poly in records:
        q=is_tapered_stage(poly,box,area)
        if q>0:
            out.append(Detection('compressor','tapered-stage',box,q,
                                 reason='tapered compressor-stage geometry'))
    return out

def stage_bridge(ink,a,b):

    if a.cx>b.cx: a,b=b,a
    ax=a.box[2];bx=b.box[0]
    if bx<=ax:return False
    yy=round((a.cy+b.cy)/2)
    H,W=ink.shape
    if not(0<=yy<H):return False
    if bx-ax<5:return True
    patch=ink[max(0,yy-3):min(H,yy+4),max(0,ax):min(W,bx)]
    if patch.size==0:return False
    return np.mean(np.any(patch>0,axis=0))>.65

def compact_package_candidates(records, shape):

    H,W=shape

    rings=[]
    for c,box,area,poly in records:
        x1,y1,x2,y2=box; w=x2-x1;h=y2-y1
        if not(10<=w<=65 and 10<=h<=65):continue
        if not(.72<=w/max(1,h)<=1.4):continue
        circ=4*np.pi*area/max(1,cv2.arcLength(c,True)**2)
        if circ<.59:continue
        rings.append((box,(x1+x2)/2,(y1+y2)/2,float(circ)))
    result=[]
    for c,box,area,poly in records:
        x1,y1,x2,y2=box;w=x2-x1;h=y2-y1
        if not(26<=w<=105 and 26<=h<=105):continue
        if not(.72<=w/h<=1.42):continue
        if area/(w*h)<.80 or area/(w*h)>1.03:continue
        if len(poly)!=4:continue

        good=[]
        for rbox,cx,cy,circularity in rings:
            rx1,ry1,rx2,ry2=rbox
            rw=rx2-rx1;rh=ry2-ry1
            if not(x1+4<rx1 and rx2<x2-4 and y1+4<ry1 and ry2<y2-4):continue
            if abs(cx-(x1+x2)/2)>.17*w or abs(cy-(y1+y2)/2)>.17*h:continue
            if not(.30<=rw/w<=.73 and .30<=rh/h<=.73):continue
            good.append(circularity)
        if not good:continue
        score=float(min(1,.67+.23*max(good)))
        result.append(Detection('compressor','ring-in-square-package',box,score,
                                reason='square compressor package with centered ring'))
    return result

def blower_shape_candidates(records, ink):

    H,W=ink.shape; out=[]
    for c,box,area,poly in records:
        x1,y1,x2,y2=box;w=x2-x1;h=y2-y1
        if not(29<=w<=125 and 29<=h<=125):continue
        if not(.78<=w/h<=1.3):continue
        p=cv2.arcLength(c,True)
        circularity=4*math.pi*area/max(1,p*p)
        if circularity<.72:continue

        side=min(w,h)
        margin=max(3,round(.15*side))
        cr=ink[y1+margin:y2-margin,x1+margin:x2-margin]
        if cr.size<30:continue
        black=float(np.count_nonzero(cr))/cr.size
        if black<.035 or black>.31:continue

        spokes = cv2.HoughLinesP(cr,1,np.pi/180,threshold=7,
                                minLineLength=max(8,int(.26*side)),maxLineGap=2)
        angles=[]
        if spokes is not None:
            for xA,yA,xB,yB in spokes[:,0]:
                if math.hypot(xB-xA,yB-yA) < .26*side:continue
                midx=(xA+xB)/2;midy=(yA+yB)/2
                angles.append(math.atan2(yB-yA,xB-xA) % math.pi)
        distinct=[]
        for angle in angles:
            if all(min(abs(angle-a),math.pi-abs(angle-a))>.40 for a in distinct):
                distinct.append(angle)
        if len(distinct)<2:continue
        out.append(Detection('blower','circular-impeller',box,
                             float(min(.80,.54+.20*circularity)),
                             reason='circular rotor; requires blower evidence'))
    return out

def suppress_cooler_fans(cands, ink):

    H,W=ink.shape
    kept=[]
    for c in cands:
        if c.cls!='blower': kept.append(c);continue
        x1,y1,x2,y2=c.box;ww=x2-x1;hh=y2-y1;xc=int(c.cx)

        above=ink[max(0,y1-3*hh):max(0,y1-3),max(0,xc-2*ww):min(W,xc+2*ww)]
        found_cooler=False
        if above.size:
            lines=cv2.HoughLinesP(above,1,np.pi/180,threshold=15,
                    minLineLength=max(20,int(ww*1.25)),maxLineGap=5)
            if lines is not None:
                for x1l,y1l,x2l,y2l in lines[:,0]:
                    if abs(y1l-y2l)<=2 and abs(x2l-x1l)>=ww*1.4:
                        found_cooler=True;break
        if not found_cooler:kept.append(c)
    return kept

def ocr_tokens(img):
    if not USE_OCR:return [],False
    exe=where_tesseract()
    if not exe:
        print('OCR disabled: Tesseract executable not found. Returning geometry REVIEW candidates.')
        return [],False
    try:
        import pytesseract
        pytesseract.pytesseract.tesseract_cmd=exe
        H,W=img.shape[:2]
        crop=img[:int(H*.77),:int(W*.78)]

        fx=2
        scaled=cv2.resize(crop,None,fx=fx,fy=fx,interpolation=cv2.INTER_CUBIC)
        data=pytesseract.image_to_data(scaled,config='--psm 11 --oem 3',
                        output_type=pytesseract.Output.DICT)
        tokens=[]
        for i,t in enumerate(data['text']):
            t=t.strip()
            if not t:continue
            try:conf=float(data['conf'][i])
            except (ValueError,TypeError):conf=0
            x,y,w,h=(int(round(data[k][i]/fx)) for k in ('left','top','width','height'))
            tokens.append({'text':t.upper(),'box':(x,y,x+w,y+h),
                           'cx':x+w/2,'cy':y+h/2,'conf':conf,
                           'line':(data['block_num'][i],data['par_num'][i],data['line_num'][i])})
        print(f'OCR: {len(tokens)} fragments; executable: {exe}')
        return tokens,True
    except Exception as exc:
        print('OCR failed; retaining geometric proposals:',exc)
        return [],False

def normalize_equipment_tag(s):
    s=re.sub(r'[^A-Z0-9]', '',s.upper())
    m=re.search(r'(TK|BL|[CVPHEFRAKB])([0-9OILSB]{5,7})([A-D]?)',s)
    if not m:return ''
    return m.group(1)+m.group(2).translate(DIGIT_FIX)+m.group(3)

def associate_text(c:Detection,tokens,shape):

    H,W=shape
    x1,y1,x2,y2=c.box; xc=c.cx;hh=y2-y1;ww=x2-x1
    local=[]
    max_dx=max(52,.80*ww)
    for t in tokens:
        tag=normalize_equipment_tag(t['text'])
        if not tag:continue
        xx=t['cx'];yy=t['cy']
        if abs(xx-xc)>max_dx:continue
        if yy<y1-max(30,.35*hh) or yy>y2+max(48,.75*hh):continue

        dy=max(0,y1-yy,yy-y2)
        dist=abs(xx-xc)/max(22,ww)+dy/max(25,hh)
        local.append((dist,tag,t))
    local.sort(key=lambda z:z[0])
    local_tag=local[0][1] if local else ''

    header=[]
    for t in tokens:
        tag=normalize_equipment_tag(t['text'])
        if tag and .018*H<=t['cy']<=.082*H:
            header.append((abs(t['cx']-xc),tag,t))
    header.sort(key=lambda z:z[0])
    header_tag=header[0][1] if header and header[0][0]<max(65,ww*.58) else ''
    tag=local_tag or header_tag
    nearby=[]
    for t in tokens:
        if abs(t['cx']-xc)<=max(55,ww*.62) and y1-max(50,.75*hh)<=t['cy']<=y2+max(80,hh):
            nearby.append(t['text'])
    if header_tag and header_tag==tag:
        for t in tokens:
            if abs(t['cx']-xc)<=max(55,ww*.43) and .020*H<=t['cy']<=.095*H:
                nearby.append(t['text'])
    return tag,' '.join(nearby)

def local_equipment_ocr(img, c: Detection):

    try:
        import pytesseract
        H,W=img.shape[:2]
        x1,y1,x2,y2=c.box
        ww=x2-x1; hh=y2-y1
        pad_x=max(80,min(110,round(ww*.48)))
        crop=img[max(0,y1-25):min(H,y2+max(55,round(.75*hh))),
                 max(0,x1-pad_x):min(W,x2+pad_x)]
        if crop.size==0:return '', ''
        big=cv2.resize(crop,None,fx=4,fy=4,interpolation=cv2.INTER_CUBIC)
        pieces=[]
        for psm in (11,6):
            raw=pytesseract.image_to_string(big,config=f'--oem 3 --psm {psm}')
            pieces.append(raw.upper())
        raw=' '.join(pieces).replace('€','C').replace('¢','C')
        raw=re.sub(r'(?<![A-Z0-9])C[\s:_\-]+(?=[0-9OILSB]{5,7})','C',raw)
        if c.cls=='compressor':
            tags=re.findall(r'(?<![A-Z0-9])C[0-9OILSB]{5,7}[A-D]?(?![A-Z0-9])',raw)
        else:
            tags=re.findall(r'(?<![A-Z0-9])(?:BL|B)[0-9OILSB]{4,7}[A-D]?(?![A-Z0-9])',raw)
        tag=normalize_equipment_tag(tags[0]) if tags else ''
        return tag,raw
    except Exception:
        return '', ''

def classify(c:Detection, tokens, ocr_works, shape, img=None):

    tag, desc = associate_text(c, tokens, shape) if ocr_works else ('', '')
    if ocr_works and img is not None:
        crop_tag, crop_text = local_equipment_ocr(img, c)
        if crop_tag:
            tag = crop_tag
        desc = (desc + ' ' + crop_text)[:1000]

    if c.cls == 'compressor':
        verified_tag = tag if tag.startswith('C') and len(tag) >= 6 else ''
        c.tag = verified_tag
        c.description = desc
        if verified_tag:
            c.status = 'CONFIRMED'
            c.score = min(1., c.geometry + .08)
            c.reason += '; nearby compressor tag ' + verified_tag
        elif c.family == 'tapered-stage' and c.geometry >= .80:
            c.status = 'GEOMETRY'
            c.score = c.geometry
            c.reason += '; isolated tapered stage confidently detected by geometry'
        elif c.family == 'ring-in-square-package' and c.geometry >= .80:
            c.status = 'GEOMETRY'
            c.score = c.geometry
            c.reason += '; distinctive square/ring housing, tag not verified'
        elif c.geometry >= .72:
            c.status = 'REVIEW'
            c.score = c.geometry
        else:
            c.status = 'REJECT'
    else:

        verified_tag = tag if (tag.startswith('BL') or (tag.startswith('B') and len(tag)>=6)) else ''
        desc_norm = ' '.join(re.findall(r'[A-Z]+', desc.upper()))
        label_blower = bool(re.search(r'\b(BLOWER|CENTRIFUGAL FAN|PROCESS FAN)\b', desc_norm))
        c.tag = verified_tag
        c.description = desc
        if verified_tag or (label_blower and c.geometry >= .70):
            c.status = 'CONFIRMED'
            c.score = min(1., c.geometry + .10)
        else:
            c.status = 'REVIEW'
            c.score = c.geometry
    return c

def identify_individual_stages(dets, ink):

    tapered = [d for d in dets if d.cls == 'compressor'
               and d.family == 'tapered-stage' and d.status != 'REJECT']
    tapered.sort(key=lambda d: (d.cx, d.cy))
    used=set(); group_id=0
    for i, first in enumerate(tapered):
        if i in used: continue
        group=[first]; used.add(i)
        while True:
            last=group[-1]; best=None
            for j, d in enumerate(tapered):
                if j in used or d.cx <= last.cx: continue
                h1=last.box[3]-last.box[1]; h2=d.box[3]-d.box[1]
                w1=last.box[2]-last.box[0]
                gap=d.box[0]-last.box[2]
                if not (2 <= gap <= 3.3*max(1, w1)):continue
                if abs(last.cy-d.cy)>max(8, .15*max(h1,h2)):continue
                if not stage_bridge(ink,last,d):continue
                if best is None or gap<best[0]:best=(gap,j,d)
            if best is None:break
            _,j,d=best;group.append(d);used.add(j)
        group_id+=1

        verified_tags=[d.tag for d in group if d.tag.startswith('C')]
        shared_tag=max(set(verified_tags),key=verified_tags.count) if verified_tags else ''
        group.sort(key=lambda d:d.cx)
        for index, d in enumerate(group,1):
            d.stage_no=index
            d.train_size=len(group)
            d.train_id=shared_tag or f'TRAIN_{group_id:02d}'
            d.stages=1
            if shared_tag and not d.tag:
                d.tag=shared_tag
                d.reason+='; compressor tag shared across adjacent stage outlines'
            d.reason+=f'; individual stage {index}/{len(group)}; shaft excluded'
    return dets

def nonmax(dets):
    dets=sorted(dets,key=lambda d:(d.status=='CONFIRMED',d.status=='GEOMETRY',d.geometry),reverse=True)
    out=[]
    for d in dets:
        if d.status=='REJECT':continue
        match=next((p for p in out if p.cls==d.cls and (box_iou(p.box,d.box)>.35 or
                       (abs(p.cx-d.cx)<9 and abs(p.cy-d.cy)<9))),None)
        if match is None:out.append(d)
    return out

def annotate(img,dets,kind,show_review=True):
    out=img.copy()
    visible=[d for d in dets if d.cls==kind and (
        d.status in ('CONFIRMED','GEOMETRY') or (show_review and d.status=='REVIEW'))]
    for i,d in enumerate(visible,start=1):
        color = ((15,155,20) if d.status=='CONFIRMED'
                 else (210,110,0) if d.status=='GEOMETRY'
                 else (0,175,235))
        x1,y1,x2,y2=d.box
        pad=4
        x1=max(0,x1-pad);y1=max(0,y1-pad)
        x2=min(out.shape[1]-1,x2+pad);y2=min(out.shape[0]-1,y2+pad)
        cv2.rectangle(out,(x1,y1),(x2,y2),color,3)
        name=d.tag or ('CANDIDATE' if kind=='compressor' else 'BLOWER?')
        stage_text=f' S{d.stage_no}/{d.train_size}' if kind=='compressor' and d.stage_no else ''

        if kind=='compressor' and d.stage_no:
            text = f"{name if d.tag else 'COMP'} S{d.stage_no}"
        else:
            text=f'{name} {d.status}'

        font=cv2.FONT_HERSHEY_SIMPLEX; scale=.43;thickness=1
        (tw,th),base=cv2.getTextSize(text,font,scale,thickness)
        tx=min(max(4,x1),max(4,out.shape[1]-tw-6))
        ty=max(th+5,y1-7)
        cv2.rectangle(out,(tx-2,ty-th-4),(tx+tw+3,ty+base+3),(255,255,255),-1)
        cv2.putText(out,text,(tx,ty),font,scale,color,thickness,cv2.LINE_AA)
    return out

def save_csv(path,dets):
    fields=['detector_version','class','status','tag','family','x1','y1','x2','y2',
            'aspect_w_over_h','geometry_score','score','stages','stage_no','train_size','train_id','ocr_context','reason']
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        wr=csv.DictWriter(f,fieldnames=fields);wr.writeheader()
        for d in dets:
            x1,y1,x2,y2=d.box
            wr.writerow({'detector_version':DETECTOR_VERSION,'class':d.cls,'status':d.status,'tag':d.tag,
                         'family':d.family,'x1':x1,'y1':y1,'x2':x2,'y2':y2,
                         'aspect_w_over_h':round((x2-x1)/max(1,y2-y1),3),
                         'geometry_score':round(d.geometry,3),
                         'score':round(d.score,3),'stages':d.stages,
                         'stage_no':d.stage_no,'train_size':d.train_size,'train_id':d.train_id,
                         'ocr_context':d.description,'reason':d.reason})

def run_one_image(path:Path,outdir:Path):
    print('\n' + '='*72)
    print('COMPRESSOR DETECTOR VERSION:', DETECTOR_VERSION)
    print('CODE FILE:', Path(__file__).resolve())
    print('='*72)
    original = imread_unicode(path)
    H_orig, W_orig = original.shape[:2]

    scale = 2048.0 / W_orig
    if abs(scale - 1.0) < .025:
        scale = 1.0
        img = original
    else:
        img = cv2.resize(original, (int(round(W_orig * scale)),
                                   int(round(H_orig * scale))),
                         interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    print(f"Selected input: {path.resolve()}")
    print(f"Original image: {W_orig} x {H_orig}; analysis scale: {scale:.3f}")
    ink=preprocess(img)
    records=contour_objects(ink)

    stages=stages_from_contours(records)
    packages=compact_package_candidates(records,ink.shape)
    blowers=suppress_cooler_fans(blower_shape_candidates(records,ink),ink)

    blowers=[b for b in blowers if not any(box_iou(b.box,p.box)>.38 for p in packages)]
    proposed=stages+packages+blowers
    print(f'Geometry proposals: {len(stages)} tapered compressors, {len(packages)} compact packages, {len(blowers)} round blower-like shapes')
    if stages:
        print('Tapered-stage boxes (analysis coordinates):', [d.box for d in stages])
    tokens,ocr_working=ocr_tokens(img)
    classified=[classify(d,tokens,ocr_working,ink.shape,img) for d in proposed]
    dets=identify_individual_stages(nonmax(classified), ink)

    if scale != 1.0:

        for d in proposed:
            x1,y1,x2,y2=d.box
            d.box = (int(round(x1/scale)), int(round(y1/scale)),
                     int(round(x2/scale)), int(round(y2/scale)))
    if not stages and not packages:
        print("WARNING: No compressor geometry found. Check PFD_FILENAME, the"
              " printed source path, and the selected drawing. The contour"
              " thresholds may need adjustment for this symbol family.")
    outdir.mkdir(parents=True,exist_ok=True)
    stem=path.stem
    for kind in ('compressor','blower'):
        imwrite_unicode(outdir/f'{stem}_{kind}s.png',annotate(original,dets,kind,SHOW_REVIEW))
        save_csv(outdir/f'{stem}_{kind}s.csv',[d for d in dets if d.cls==kind])
    combined=annotate(annotate(original,dets,'compressor',SHOW_REVIEW),dets,'blower',SHOW_REVIEW)
    imwrite_unicode(outdir/f'{stem}_compressor_blower_all.png',combined)
    save_csv(outdir/f'{stem}_review_candidates.csv',[d for d in dets if d.status=='REVIEW'])
    if SAVE_GEOMETRY_DEBUG:
        debug=original.copy()
        for d in proposed:
            cv2.rectangle(debug,d.box[:2],d.box[2:],(220,0,220),1)
        imwrite_unicode(outdir/f'{stem}_geometry_debug.png',debug)
    print('Input absolute path:',path.resolve())
    print('PFD:',path.name)
    for kind in ('compressor','blower'):
        sel=[d for d in dets if d.cls==kind]
        print(f'  {kind}s confirmed: {sum(d.status=="CONFIRMED" for d in sel)}, geometry-only: {sum(d.status=="GEOMETRY" for d in sel)}, review: {sum(d.status=="REVIEW" for d in sel)}')
        for d in sel:
            if d.status in ('CONFIRMED','GEOMETRY'):
                print('   ',d.tag or '?',d.family,d.box,'stage',d.stage_no,'of',d.train_size)
    print('Outputs:',outdir)
    return dets

def main():
    path=INPUT_DIR/PFD_FILENAME
    if not path.is_file():
        similar=sorted(str(q.name) for q in INPUT_DIR.glob('page_008*.png'))
        raise FileNotFoundError(f'PFD not found: {path}\nSimilar files: {similar}\nChange PFD_FILENAME at top of the script.')
    run_one_image(path,OUTPUT_DIR)

if __name__=='__main__':
    main()
