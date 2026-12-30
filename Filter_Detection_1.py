"""Standalone detector for cylindrical filters with internal X symbols.

Python 3.8+. Geometry first; EasyOCR (only OCR engine) optionally verifies F tags.
Coordinates are in original image pixels. No other equipment detector is modified.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
import re
from pathlib import Path
from datetime import datetime
import cv2
import numpy as np

INPUT_FOLDER = Path(r'C:\Users\User\Desktop\New folder (2)')
IMAGE_PATH = None
REFERENCE_WIDTH = 2048
INK_THRESHOLD = 190
MIN_WIDTH = 18
MAX_WIDTH = 85
MIN_HEIGHT = 26
MIN_DIAGONAL_SUPPORT = 0.80
BOUNDING_BOX_THICKNESS = 5
REMOVAL_PADDING = 15
REQUIRE_TAG = False
FILTER_COLOR = (180, 0, 180)
FIELDS = ['id','type','tag','status','score','x1','y1','x2','y2',
          'center_x','center_y','orientation','diagonal_support','ocr_confidence']

def read_image(path):
    im = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        raise ValueError('Cannot read image: ' + str(path))
    return im

def save_png(path, image):
    ok, data = cv2.imencode('.png', image)
    if not ok:
        raise OSError('Cannot encode ' + str(path))
    Path(path).write_bytes(data.tobytes())

def choose_image():
    from tkinter import Tk, filedialog
    root = Tk(); root.withdraw()
    try:
        path = filedialog.askopenfilename(
            initialdir=str(INPUT_FOLDER if INPUT_FOLDER.is_dir() else Path.home()),
            title='Select PFD for filter detection',
            filetypes=[('Images','*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp')])
    finally:
        root.destroy()
    if not path:
        raise SystemExit('No image selected.')
    return Path(path)

def clip_box(box, w, h):
    x1,y1,x2,y2 = box
    return [max(0,int(math.floor(x1))),max(0,int(math.floor(y1))),
            min(w-1,int(math.ceil(x2))),min(h-1,int(math.ceil(y2)))]

def line_support(dist, x1,y1,x2,y2,tol):

    t = np.linspace(.13,.87,32)
    xx = np.rint(x1+(x2-x1)*t).astype(int)
    yy = np.rint(y1+(y2-y1)*t).astype(int)
    hits = dist[yy,xx] <= tol
    return min(float(hits[:16].mean()), float(hits[16:].mean()))

def band_centers(rows):
    if len(rows)==0: return []
    return [int(round(float(g.mean()))) for g in np.split(rows,np.where(np.diff(rows)>1)[0]+1)]

def vertical_candidates(ink, scale):

    h,w = ink.shape
    mnw=max(7,round(MIN_WIDTH*scale)); mxw=max(mnw+1,round(MAX_WIDTH*scale))
    mnh=max(12,round(MIN_HEIGHT*scale))
    tol=max(1.1,1.45*scale)
    vertical=cv2.morphologyEx(ink,cv2.MORPH_OPEN,np.ones((mnh,1),np.uint8))
    _,_,stats,_=cv2.connectedComponentsWithStats(vertical,8)
    sides=[]
    for x,y,ww,hh,area in stats[1:]:
        if ww <= max(3,round(5*scale)) and mnh<=hh<=round(4.5*mxw) and area/(ww*hh)>=.65:
            sides.append((float(x+(ww-1)/2),int(y),int(y+hh-1)))
    sides.sort()
    dist=cv2.distanceTransform(1-ink,cv2.DIST_L2,5)
    results=[]
    for i,(xl,lt,lb) in enumerate(sides):
        for xr,rt,rb in sides[i+1:]:
            span=xr-xl
            if span>mxw: break
            if span<mnw: continue
            top=max(lt,rt); bot=min(lb,rb); height=bot-top+1
            if not 1.12*span<=height<=2.8*span: continue
            if abs(lt-rt)>.30*span or abs(lb-rb)>.30*span: continue
            a,b=int(round(xl)),int(round(xr))
            if a<1 or b>=w-1: continue

            ya=max(0,top-round(.23*span)); yb=min(h-1,bot+round(.30*span))
            interior=ink[ya:yb+1,a+1:b]
            bars=[ya+r for r in band_centers(np.flatnonzero(interior.mean(axis=1)>=.70))]
            if len(bars)<3: continue
            best=None
            for y1 in bars:
                if not top-.08*span <= y1 <= top+.47*height: continue
                for y2 in bars:
                    if not .72*span<=y2-y1<=1.9*span: continue
                    if y2>bot+.12*span: continue

                    cap_top=[v for v in bars if v<y1-.10*span and abs(v-top)<=.32*span]
                    cap_bottom=[v for v in bars if y2+.06*span<v<=bot+.32*span]
                    if not cap_top and not cap_bottom: continue
                    if not any(abs(v-top)<=.32*span for v in bars): continue
                    d1=line_support(dist,xl,y1,xr,y2,tol)
                    d2=line_support(dist,xr,y1,xl,y2,tol)
                    ds=min(d1,d2)
                    if ds<MIN_DIAGONAL_SUPPORT: continue
                    density=float(ink[y1+2:y2-1,a+2:b-1].mean())
                    if not .06<=density<=.52: continue
                    score=.75*ds+.15*(d1+d2)/2+.10*min(1.,len(cap_top+cap_bottom)/2.)
                    if best is None or score>best[0]: best=(score,ds)
            if best is None: continue

            xpad=max(2,.15*span)
            box=clip_box((xl-xpad,min(lt,rt)-.20*span,xr+xpad,max(lb,rb)+.25*span),w,h)
            results.append(dict(box=box,score=round(best[0],4),diagonal_support=round(best[1],4)))
    return results

def iou(a,b):
    overlap=max(0,min(a[2],b[2])-max(a[0],b[0])+1)*max(0,min(a[3],b[3])-max(a[1],b[1])+1)
    aa=(a[2]-a[0]+1)*(a[3]-a[1]+1); bb=(b[2]-b[0]+1)*(b[3]-b[1]+1)
    return overlap/max(1,aa+bb-overlap)

def detect_geometry(image, roi=None):
    h,w=image.shape[:2]; scale=w/REFERENCE_WIDTH
    x0,y0,x2,y2=clip_box(roi or (0,0,w-1,h-1),w,h)
    if x2<=x0 or y2<=y0: raise ValueError('Invalid ROI')
    crop=image[y0:y2+1,x0:x2+1]
    gray=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY)

    chroma=crop.max(axis=2).astype(np.int16)-crop.min(axis=2).astype(np.int16)
    ink=((gray<INK_THRESHOLD)&(chroma<45)).astype(np.uint8)
    all_c=[]
    for orientation, src in [('vertical',ink),('horizontal',np.ascontiguousarray(ink.T))]:
        for d in vertical_candidates(src,scale):
            a,b,c,e=d['box']
            if orientation=='horizontal': a,b,c,e=b,a,e,c
            d['box']=[a+x0,b+y0,c+x0,e+y0]; d['orientation']=orientation
            all_c.append(d)
    keep=[]
    for d in sorted(all_c,key=lambda k:k['score'],reverse=True):
        if not any(iou(d['box'],q['box'])>.35 for q in keep): keep.append(d)
    return sorted(keep,key=lambda d:(d['box'][1],d['box'][0]))

TAG_RE=re.compile(r'(?<![A-Z0-9])F\s*[- ]?\s*(\d(?:\s*\d){3,8})(?:\s*([A-D](?:\s*[,/&]\s*[A-D])*))?(?![A-Z0-9])',re.I)

def parse_tag(text):
    m=TAG_RE.search(text.upper())
    if not m: return ''
    tag='F'+re.sub(r'\s+','',m.group(1))
    if m.group(2): tag+=' '+re.sub(r'\s+','',m.group(2))
    return tag

def verify_tags(image,candidates,reader):

    h,w=image.shape[:2]; proposals=[]
    for i,d in enumerate(candidates):
        x1,y1,x2,y2=d['box']; cx=(x1+x2)/2; cy=(y1+y2)/2
        bw=x2-x1+1; bh=y2-y1+1; s=min(bw,bh)
        a,b,c,e=clip_box((x1-2.5*s,y1-1.8*s,x2+2.5*s,y2+2.0*s),w,h)
        crop=cv2.cvtColor(image[b:e+1,a:c+1],cv2.COLOR_BGR2GRAY)
        zoom=max(1.,min(4.,90./s)); crop=cv2.resize(crop,None,fx=zoom,fy=zoom,interpolation=cv2.INTER_CUBIC)
        for poly,text,conf in reader.readtext(crop,detail=1,paragraph=False):
            tag=parse_tag(text)
            if not tag or conf<.25: continue
            pts=np.asarray(poly,dtype=float)/zoom+np.array([a,b])
            tx,ty=pts.mean(axis=0)

            if x1<=tx<=x2 and y1<=ty<=y2: continue
            gap=math.hypot(max(x1-tx,0,tx-x2),max(y1-ty,0,ty-y2))
            if gap>2.0*s: continue

            cost=(gap+.35*abs(tx-cx)+.10*abs(ty-cy))/max(s,1)-.25*float(conf)
            proposals.append((cost,i,tag,float(conf),float(tx),float(ty)))
    used=set(); locations=[]
    for cost,i,tag,conf,x,y in sorted(proposals):
        if i in used: continue
        if any(math.hypot(x-u,y-v)<max(5,12*w/REFERENCE_WIDTH) for u,v in locations): continue
        candidates[i].update(tag=tag,ocr_confidence=round(conf,4)); used.add(i); locations.append((x,y))

def run_one_image(path,output_dir,reader=None,geometry_only=False,require_tag=REQUIRE_TAG,gpu=False,roi=None):
    path=Path(path); out=Path(output_dir); out.mkdir(parents=True,exist_ok=True)
    image=read_image(path); h,w=image.shape[:2]
    candidates=detect_geometry(image,roi)
    ocr_status='disabled' if geometry_only else 'not_needed'
    if candidates and not geometry_only:
        try:
            if reader is None:
                import easyocr
                reader=easyocr.Reader(['en'],gpu=gpu)
            verify_tags(image,candidates,reader); ocr_status='completed'
        except Exception as exc:
            ocr_status='unavailable: '+str(exc)
            print('WARNING: EasyOCR verification failed:',exc)
            for d in candidates: d.pop('tag',None); d.pop('ocr_confidence',None)
    if require_tag and geometry_only:
        print('WARNING: --require-tag with --geometry-only accepts no candidates.')
    rows=[]; overlay=image.copy(); mask=np.zeros((h,w),np.uint8)
    for i,d in enumerate(candidates,1):
        x1,y1,x2,y2=d['box']; tag=d.get('tag',''); status='TAG_VERIFIED' if tag else 'GEOMETRY'
        if require_tag and not tag: status='REVIEW'
        row=dict(id='FILT%03d'%i,type='filter',tag=tag,status=status,score=d['score'],x1=x1,y1=y1,x2=x2,y2=y2,
                 center_x=(x1+x2)/2,center_y=(y1+y2)/2,orientation=d['orientation'],
                 diagonal_support=d['diagonal_support'],ocr_confidence=d.get('ocr_confidence',''))
        rows.append(row)
        color=FILTER_COLOR if status!='REVIEW' else (0,165,255)
        cv2.rectangle(overlay,(x1,y1),(x2,y2),color,max(2,round(BOUNDING_BOX_THICKNESS*w/REFERENCE_WIDTH)))
        cv2.putText(overlay, row['id']+' '+(tag or 'FILTER'),(x1,max(15,y1-7)),cv2.FONT_HERSHEY_SIMPLEX,max(.35,.48*w/REFERENCE_WIDTH),color,1,cv2.LINE_AA)
        if status!='REVIEW':
            a,b,c,e=clip_box((x1-REMOVAL_PADDING,y1-REMOVAL_PADDING,x2+REMOVAL_PADDING,y2+REMOVAL_PADDING),w,h)
            cv2.rectangle(mask,(a,b),(c,e),255,-1)
    with (out/'filter_detections.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=FIELDS);writer.writeheader();writer.writerows(rows)
    accepted=[r for r in rows if r['status']!='REVIEW']
    inventory={'image':str(path.resolve()),'image_size':[w,h],'coordinate_system':'original_image_pixels_top_left',
               'padding_px':REMOVAL_PADDING,'ocr_status':ocr_status,'detections':[]}
    for r in accepted:
        box=[r[k] for k in ('x1','y1','x2','y2')]
        inventory['detections'].append(dict(id=r['id'],source='filter',type='filter',tag=r['tag'],status=r['status'],score=r['score'],bbox=box,center=[r['center_x'],r['center_y']],radius=None,mask_shapes=[dict(shape='rectangle',box=box)],mask_bbox=clip_box([box[0]-REMOVAL_PADDING,box[1]-REMOVAL_PADDING,box[2]+REMOVAL_PADDING,box[3]+REMOVAL_PADDING],w,h)))
    (out/'filter_detections.json').write_text(json.dumps(inventory,indent=2),encoding='utf-8')
    save_png(out/'01_detected_filters.png',overlay); save_png(out/'02_filter_removal_mask.png',mask)
    cleaned=image.copy(); cleaned[mask>0]=255; save_png(out/'03_PFD_without_filters.png',cleaned)
    print('Candidates:',len(rows),'Accepted:',len(accepted),'EasyOCR:',ocr_status,'Output:',out)
    return rows

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--image',type=Path);p.add_argument('--output',type=Path)
    p.add_argument('--geometry-only',action='store_true');p.add_argument('--require-tag',action='store_true',default=REQUIRE_TAG)
    p.add_argument('--gpu',action='store_true');p.add_argument('--roi',nargs=4,type=int,metavar=('X1','Y1','X2','Y2'))
    a=p.parse_args(); path=a.image or (Path(IMAGE_PATH) if IMAGE_PATH else choose_image())
    out=a.output or path.parent/'Filter_Results'/(path.stem+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    run_one_image(path,out,geometry_only=a.geometry_only,require_tag=a.require_tag,gpu=a.gpu,roi=a.roi)

if __name__=='__main__': main()
