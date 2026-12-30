from __future__ import annotations
import csv
import re
import os
import shutil
from functools import lru_cache
from pathlib import Path
from dataclasses import dataclass
import cv2
import numpy as np

INPUT_DIR = Path(r"C:\Users\User\Desktop\New folder (2)")
PFD_FILENAME = "page_016.png"
OUTPUT_DIR = INPUT_DIR / "Storage_Tank_Results"

PROCESS_REGION = (0.025, 0.072, 0.77, 0.755)
USE_OCR = True
SHOW_REVIEW = False
SAVE_PROPOSALS = False
TESSERACT_EXE = None
MIN_CONTOUR_AREA = 240
MIN_BODY_WIDTH_FRAC = 0.018

def find_tesseract_executable():

    if TESSERACT_EXE:
        p = Path(TESSERACT_EXE).expanduser()
        if p.is_file():
            return p
        print(f"Tesseract override not found: {p}")
    user_home = Path(os.environ.get('USERPROFILE') or Path.home())
    desktop_dirs = [
        INPUT_DIR.parent,
        user_home / 'Desktop',
        user_home / 'OneDrive' / 'Desktop',
        Path(os.environ.get('OneDrive', str(user_home / 'OneDrive'))) / 'Desktop',
    ]
    tested = set()
    for d in desktop_dirs:
        ds = str(d).lower()
        if ds in tested or not d.is_dir():
            continue
        tested.add(ds)

        for pattern in ('tesseract.exe', '*/tesseract.exe', '*/*/tesseract.exe'):
            for p in d.glob(pattern):
                if p.is_file() and p.name.lower() == 'tesseract.exe':
                    return p
    for binary in ('tesseract.exe', 'tesseract'):
        located = shutil.which(binary)
        if located:
            return Path(located)
    for env in ('ProgramFiles', 'ProgramFiles(x86)', 'LOCALAPPDATA'):
        base = os.environ.get(env)
        if base:
            p = Path(base) / 'Tesseract-OCR' / 'tesseract.exe'
            if p.is_file():
                return p
    return None

@lru_cache(maxsize=1)
def ocr_available():

    if not USE_OCR:
        print('OCR manually disabled; generic tank/drum shapes need review.')
        return False
    try:
        import pytesseract
    except ImportError:
        print('OCR disabled: install Python wrapper with pip install pytesseract')
        return False
    executable = find_tesseract_executable()
    if executable is None:
        print('OCR disabled: tesseract.exe was not found. '
              'If you only have its installer, run the installer first. '
              'Then set TESSERACT_EXE to the installed tesseract.exe if necessary.')
        return False
    pytesseract.pytesseract.tesseract_cmd = str(executable)
    try:
        print('Tesseract found:', executable)
        print('Tesseract version:', pytesseract.get_tesseract_version())
    except Exception as exc:
        print('OCR disabled: Tesseract could not start:', exc)
        return False
    return True

def clean_tag_text(raw):

    txt = re.sub(r'[^A-Z0-9]', '', str(raw).upper().replace('¥', 'V'))
    if re.fullmatch(r'K[0-9OIL]{5,}[A-D]?', txt):
        txt = 'T' + txt
    match = re.search(r'(TK|V)([0-9OIL]{5,})([A-D]?)', txt)
    if match:
        digits = match.group(2).translate(str.maketrans({'O':'0','I':'1','L':'1'}))
        return match.group(1) + digits + match.group(3)
    return txt

@dataclass
class Primitive:
    box: tuple[int, int, int, int]
    area: float
    kind: str
    fill: float
    top_width: float
    bottom_width: float

@dataclass
class Detection:
    box: tuple[int,int,int,int]
    kind: str
    status: str
    tag: str
    score: float
    method: str

def read_image(path: Path):
    image = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Cannot read PFD: {path}")
    return image

def save_png(path: Path, image):
    ok, buffer = cv2.imencode('.png', image)
    if not ok:
        raise OSError(f"Cannot write image: {path}")
    buffer.tofile(str(path))

def prepare(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3,3), 0)
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((2,2),np.uint8))
    return ink

def rect_center(b):
    return ((b[0]+b[2])/2, (b[1]+b[3])/2)

def rect_union(*boxes):
    return (min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes))

def width(b): return b[2]-b[0]
def height(b): return b[3]-b[1]

def shape_widths(cnt, box):
    x,y,x2,y2=box
    w=x2-x;h=y2-y
    local=np.zeros((h,w),np.uint8)
    cv2.drawContours(local,[cnt-np.array([[[x,y]]],np.int32)],-1,255,cv2.FILLED)
    def mean_width(start, end):
        ys=np.arange(max(0,round(h*start)),min(h,round(h*end)))
        if not len(ys): return 0.0
        return float(np.median([(local[k]>0).sum()/max(1,w) for k in ys]))
    return mean_width(.08,.20),mean_width(.80,.92)

def build_primitives(ink):
    H,W=ink.shape
    x0,y0,x1,y1=PROCESS_REGION
    win=(round(x0*W),round(y0*H),round(x1*W),round(y1*H))
    contours,hierarchy=cv2.findContours(ink,cv2.RETR_TREE,cv2.CHAIN_APPROX_SIMPLE)
    primitives=[]
    if hierarchy is None: return primitives
    for i,cnt in enumerate(contours):
        if hierarchy[0,i,3]<0: continue
        x,y,w,h=cv2.boundingRect(cnt)
        b=(x,y,x+w,y+h)
        if x<win[0] or y<win[1] or x+w>win[2] or y+h>win[3]: continue
        if w<22 or h<15 or w>W*.27 or h>H*.53: continue
        area=cv2.contourArea(cnt)
        if area<max(MIN_CONTOUR_AREA,0.00009*H*W): continue
        fill=area/(w*h)
        if fill<.22: continue
        tw,bw=shape_widths(cnt,b)
        aspect=h/max(1,w)
        kind=None

        if w>=W*.025 and .11<=aspect<=.9 and tw<=.46 and bw>=.70 and bw-tw>=.30:
            kind='ROOF'

        elif w>=W*.025 and .13<=aspect<=1.2 and tw>=.73 and tw-bw>=.19 and bw<=.73:
            kind='HOPPER'

        elif w>=W*MIN_BODY_WIDTH_FRAC and h>=H*.023 and fill>=.84 and .35<=aspect<=8.0:
            kind='BODY'

        elif w>=W*.04 and 1.7<=w/max(1,h)<=6.5 and fill>=.74:
            kind='BULLET'
        elif min(w,h)>=max(36,H*.035) and .75<=aspect<=1.35 and .62<=fill<=.84:
            kind='ROUND'
        if kind:
            primitives.append(Primitive(b,area,kind,fill,tw,bw))

    result=[]
    for p in sorted(primitives,key=lambda z:z.area,reverse=True):
        if any(p.kind==q.kind and iou(p.box,q.box)>.85 for q in result):continue
        result.append(p)
    return result

def iou(a,b):
    left=max(a[0],b[0]);top=max(a[1],b[1]);right=min(a[2],b[2]);bottom=min(a[3],b[3]);
    inter=max(0,right-left)*max(0,bottom-top)
    return inter/max(1,width(a)*height(a)+width(b)*height(b)-inter)

def component_match(body,other,where):
    b=body.box;q=other.box
    wb=width(b);wq=width(q)
    center_delta=abs(rect_center(b)[0]-rect_center(q)[0])
    if center_delta>max(wb,wq)*.085: return False
    if min(wb,wq)/max(wb,wq)<.78:return False
    if where=='bottom':
        return -9 <= q[1]-b[3] <= max(13,wb*.12)
    return -max(13,wb*.12)<=b[1]-q[3]<=9

def wall_segments(ink):
    H,W=ink.shape
    min_length=max(23,int(H*.015))
    lines=cv2.HoughLinesP(ink,1,np.pi/1800,threshold=20,
                          minLineLength=min_length,maxLineGap=5)
    result=[]
    if lines is None:return result
    for xx,yy,xx2,yy2 in lines[:,0]:
        if abs(xx-xx2)<=2 and abs(yy2-yy)>=min_length:
            result.append((int((xx+xx2)/2),int(min(yy,yy2)),int(max(yy,yy2))))
    return result

def match_open_tank_walls(ink,lines,hopper):

    b=hopper.box;w=width(b);top=b[1]
    candidates=[]
    for position in [b[0], b[2]]:
        possible=[]
        for x,ya,yb in lines:
            if abs(x-position)>max(11,w*.065): continue
            if ya>=top-20 or yb<top-max(16,w*.10) or yb>top+max(20,w*.20):continue
            if yb-ya<max(35,w*.35):continue
            possible.append((x,ya,yb))
        candidates.append(sorted(possible,key=lambda z:abs(z[2]-top)+.06*z[1]))
    if not candidates[0] or not candidates[1]:return None
    l=candidates[0][0];r=candidates[1][0]
    if abs(l[1]-r[1])>max(20,w*.16):return None
    ytop=min(l[1],r[1]);
    if top-ytop<max(30,w*.33):return None
    return (min(l[0],r[0]),ytop,max(l[0],r[0])+1,b[3])

def ocr_words(image):
    if not ocr_available():return []
    try:
        import pytesseract
        from pytesseract import Output
        H,W=image.shape[:2]
        x0,y0,x1,y1=PROCESS_REGION
        ox,oy=round(W*x0),round(H*y0)
        crop=image[oy:round(H*y1),ox:round(W*x1)]
        crop=cv2.resize(crop,None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC)
        data=pytesseract.image_to_data(crop,config='--psm 11',output_type=Output.DICT)
        words=[]
        for i,raw in enumerate(data['text']):
            if not str(raw).strip():continue
            txt=clean_tag_text(raw)
            if not txt:continue
            words.append({'text':txt,
                    'x':ox+data['left'][i]/2,'y':oy+data['top'][i]/2,
                    'w':data['width'][i]/2,'h':data['height'][i]/2})
        return words
    except Exception as exc:
        print('OCR unavailable:',str(exc).splitlines()[0])
        return []

def nearest_equipment_tag(words,box):

    cx,cy=rect_center(box)
    w=width(box);h=height(box)
    good=[]
    for z in words:
        s=z['text']
        m=re.search(r'(TK\d{5,}[A-D]?|V\d{5,}[A-D]?)',s)
        if not m:continue
        zx=z['x']+z['w']/2; zy=z['y']+z['h']/2

        dx=max(0,abs(zx-cx)-w*.5); dy=max(0,abs(zy-cy)-h*.5)
        if dx>max(100,w*.95) or dy>max(47,h*.27):continue
        score=dx/max(30,w)+dy/max(20,h)
        good.append((score,m.group(1)))
    return min(good)[1] if good else ''

def has_storage_word(words,box):
    x1,y1,x2,y2=box
    W=x2-x1;H=y2-y1
    matching={'TANK','TANKS','STORAGE','WATERSETTLING','SETTLING','DEWATERING','BIN','BINS'}
    for p in words:
        if p['text'] not in matching:continue
        x=p['x']+p['w']/2;y=p['y']+p['h']/2
        if x1-W*.25<=x<=x2+W*.25 and y1-H*.1<=y<=y2+H*.18:
            return True
    return False

def compose_candidates(ink,primitives):
    bodies=[p for p in primitives if p.kind=='BODY']
    hoppers=[p for p in primitives if p.kind=='HOPPER']
    roofs=[p for p in primitives if p.kind=='ROOF']
    candidates=[]
    paired_hoppers=set()

    for body in bodies:
        bottoms=[p for p in hoppers if component_match(body,p,'bottom')]
        if not bottoms:continue
        base=min(bottoms,key=lambda p:abs(p.box[1]-body.box[3]))
        paired_hoppers.add(id(base))
        top_roofs=[p for p in roofs if component_match(body,p,'top')]
        roof=min(top_roofs,key=lambda p:abs(body.box[1]-p.box[3])) if top_roofs else None
        box=rect_union(body.box,base.box,*( [roof.box] if roof else []))
        kind='ROOFED HOPPER / DEWATERING BIN' if roof else 'SETTLING / HOPPER-BOTTOM TANK'
        candidates.append((box,kind,'body+hopper'+('+roof' if roof else ''),.86 if roof else .83))

    lines=wall_segments(ink)
    for hopper in hoppers:
        if id(hopper) in paired_hoppers:continue
        box=match_open_tank_walls(ink,lines,hopper)
        if box:
            candidates.append((box,'OPEN-TOP HOPPER-BOTTOM TANK','paired vertical walls + V-bottom',.83))

    for i,a in enumerate(bodies):
        for b in bodies[i+1:]:
            upper,lower=sorted([a,b],key=lambda p:p.box[1])
            aw,bw=width(upper.box),width(lower.box)
            ah,bh=height(upper.box),height(lower.box)
            if min(aw,bw)/max(aw,bw)<.85:continue
            if abs(rect_center(upper.box)[0]-rect_center(lower.box)[0])>max(aw,bw)*.1:continue
            gap=lower.box[1]-upper.box[3]
            if not max(5,ah*.09)<=gap<=max(24,ah*1.0):continue
            if min(ah,bh)/max(ah,bh)<.72:continue
            box=rect_union(upper.box,lower.box)

            if height(box)/max(1,width(box))>2.5:continue
            if max(ah/aw,bh/bw)>1.30:continue
            if gap/max(1,min(ah,bh))>.85:continue
            candidates.append((box,'RECTANGULAR CHEMICAL STORAGE PACKAGE','stacked matching tanks',.80))

    for p in primitives:
        b=p.box
        if width(b)/max(1,height(b))>=1.9 and p.fill>=.945 and width(b)>=ink.shape[1]*.043:
            if p.kind in ('BODY','BULLET'):
                candidates.append((b,'HORIZONTAL CYLINDRICAL VESSEL','capsule/round ends',.57))

    for p in primitives:
        b=p.box
        if p.kind=='BODY' and .62<=height(b)/max(1,width(b))<=6.5:
            candidates.append((b,'FLAT / DOMED / VERTICAL TANK (TAG REQUIRED)',
                               'enclosed body + TK tag',.50))
        elif p.kind=='ROUND':
            candidates.append((b,'SPHERICAL STORAGE TANK (TAG REQUIRED)',
                               'round silhouette + TK tag',.51))
    return candidates

def local_tag_ocr(image,box):

    if not ocr_available(): return ''
    try:
        import pytesseract
        H,W=image.shape[:2]
        l,t,r,b=box; ww=width(box); hh=height(box)
        crop=image[max(0,b-7):min(H,b+max(42,int(.8*hh))),
                   max(0,l-int(.6*ww)):min(W,r+int(.6*ww))]
        if not crop.size: return ''
        gray=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY)
        gray=cv2.resize(gray,None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC)
        raw=pytesseract.image_to_string(gray,config='--psm 11').upper()

        for token in re.split(r'\s+', raw):
            clean=clean_tag_text(token)
            match=re.fullmatch(r'(TK\d{5,}[A-D]?|V\d{5,}[A-D]?)',clean)
            if match:
                return match.group(1)
        return ''
    except Exception:
        return ''

def validate_candidates(candidates,words,image):
    out=[]
    for box,kind,method,raw_score in candidates:
        tag=nearest_equipment_tag(words,box)
        if not tag and kind in ('RECTANGULAR CHEMICAL STORAGE PACKAGE','HORIZONTAL CYLINDRICAL VESSEL'):
            tag=local_tag_ocr(image,box)
        confirmed_tk=tag.startswith('TK')
        has_word=has_storage_word(words,box)

        if kind=='HORIZONTAL CYLINDRICAL VESSEL':
            if not tag and not has_word: continue
            kind='HORIZONTAL STORAGE / PRESSURE VESSEL'
            status='TANK' if confirmed_tk else 'REVIEW'
        elif kind=='RECTANGULAR CHEMICAL STORAGE PACKAGE':

            if tag.startswith('V'): continue
            status='TANK' if confirmed_tk else 'REVIEW'
        elif '(TAG REQUIRED)' in kind:
            if not confirmed_tk:continue
            status='TANK'
        else:

            if height(box)/max(1,width(box))>2.8:continue
            status='TANK' if confirmed_tk or has_word else 'REVIEW'
        score=min(.99,raw_score+(.12 if confirmed_tk else .04 if has_word else 0))
        out.append(Detection(box,kind,status,tag,round(score,3),method))

    out.sort(key=lambda d:(d.status=='TANK',d.score,width(d.box)*height(d.box)),reverse=True)
    accepted=[]
    for d in out:
        if any(iou(d.box,e.box)>.43 or inside_overlap(d.box,e.box)>.72 for e in accepted): continue
        accepted.append(d)
    return sorted(accepted,key=lambda d:(d.box[1],d.box[0]))

def inside_overlap(a,b):
    inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return inter/max(1,min(width(a)*height(a),width(b)*height(b)))

def detect(image):
    ink=prepare(image)
    primitives=build_primitives(ink)
    words=ocr_words(image)
    raw=compose_candidates(ink,primitives)
    candidates=validate_candidates(raw,words,image)
    return candidates,primitives,ink,words

def package_units(detection, primitives):

    if detection.kind!='RECTANGULAR CHEMICAL STORAGE PACKAGE':return []
    full=detection.box
    found=[]
    for p in primitives:
        if p.kind!='BODY':continue
        if inside_overlap(p.box,full)<.93:continue
        if width(p.box)/max(1,width(full))<.80:continue
        if height(p.box)>height(full)*.58:continue
        found.append(p.box)
    return sorted(found,key=lambda b:b[1])[:2] if len(found)>=2 else []

def draw(image,detections,primitives):
    result=image.copy(); debug=image.copy()
    colors={'ROOF':(255,200,0),'HOPPER':(255,100,0),'BODY':(150,0,255),'BULLET':(255,0,255),'ROUND':(255,20,200)}
    for p in primitives:
        cv2.rectangle(debug,p.box[:2],p.box[2:],colors.get(p.kind,(80,80,80)),1)
    for i,d in enumerate(detections,1):
        if d.status=='REVIEW' and not SHOW_REVIEW:continue
        color=(25,160,25) if d.status=='TANK' else (0,180,255)
        x1,y1,x2,y2=d.box
        cv2.rectangle(result,(x1,y1),(x2,y2),color,3)

        for module in package_units(d,primitives):
            cv2.rectangle(result,module[:2],module[2:],(180,60,0),1)
        label=(d.tag if d.tag else 'TANK?')+f' {i:02d}'
        cv2.putText(result,label,(max(0,x1-5),max(18,y1-9)),
                    cv2.FONT_HERSHEY_SIMPLEX,.6,color,2,cv2.LINE_AA)
    return result,debug

def run_one(filename=None, folder=None, output=None):
    input_dir=Path(folder) if folder else INPUT_DIR
    fn=filename if filename else PFD_FILENAME
    outdir=Path(output) if output else OUTPUT_DIR
    input_path=input_dir/fn
    if not input_path.exists():raise FileNotFoundError(input_path)
    outdir.mkdir(parents=True,exist_ok=True)
    image=read_image(input_path)
    ds,ps,_,words=detect(image)
    annotated,proposals=draw(image,ds,ps)
    save_png(outdir/(input_path.stem+'_storage_tanks.png'),annotated)
    if SAVE_PROPOSALS:
        cv2.putText(proposals,'DEBUG: CONTOUR PRIMITIVES, NOT CONFIRMED TANKS',
                    (35,35),cv2.FONT_HERSHEY_SIMPLEX,.8,(0,0,255),2,cv2.LINE_AA)
        save_png(outdir/(input_path.stem+'_tank_primitives_DEBUG.png'),proposals)
    fields=['id','status','type','tag','score','x1','y1','x2','y2','height_over_width','method']
    with (outdir/(input_path.stem+'_storage_tanks.csv')).open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        for i,d in enumerate(ds,1):
            x1,y1,x2,y2=d.box
            writer.writerow(dict(id=f'T{i:02d}',status=d.status,type=d.kind,tag=d.tag,
                                 score=d.score,x1=x1,y1=y1,x2=x2,y2=y2,
                                 height_over_width=round(height(d.box)/max(1,width(d.box)),3),
                                 method=d.method))

    with (outdir/(input_path.stem+'_tank_units.csv')).open(
            'w',newline='',encoding='utf-8-sig') as f:
        writer=csv.writer(f)
        writer.writerow(['parent_tag','unit_number','x1','y1','x2','y2'])
        for d in ds:
            for j,b in enumerate(package_units(d,ps),1):
                writer.writerow([d.tag,j,*b])
    confirmed=sum(d.status=='TANK' for d in ds)
    review=sum(d.status=='REVIEW' for d in ds)
    print(f'PFD: {input_path.name} | primitives: {len(ps)} '
          f'| confirmed storage tanks: {confirmed} | review candidates: {review}')
    for d in ds:print(f'  {d.status:6} {d.kind:41} {d.tag:10} {d.box}')
    print('Results:',outdir)
    return ds

if __name__=='__main__':
    run_one()
