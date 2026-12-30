"""REV27: pre-component crossing separation with unique pixel ownership; explicit opposite-arm crossing priority and transverse separation; REV21: fixed 15-pixel family grouping for overlapping rails and aligned gaps, including provisional standalone grouping; REV20: strict 15 actual-pixel horizontal/vertical family grouping before all exports; REV19:  wider local long-track duplicate suppression; REV18: pre-clustering shadow-rail suppression; REV17: local observed-stroke parallel grouping and duplicate terminal suppression; REV16: stream-number diamond exclusion and source-supported crossing repair; REV15:  connected micro-path recovery, port-aware micro-stub recovery, adaptive equipment-mask compatibility, duplicate-rail suppression, connectivity-aware underline rejection, continuity-first gap and crossing matching, unique stroke ownership, internal grid exclusion, topology export, short-stub recovery, adaptive-layout, faint-line, equipment-aware PFD streamline clustering with Windows folder configuration.
Install: python -m pip install opencv-python numpy scipy scikit-image
Run: python Streamline_Detection.py --image path/to/cleaned.png
No image argument: opens a file picker. All coordinates are original image pixels.
Verified equipment protection requires a matching equipment mask or removal inventory JSON.
Without them, fixed-distance and witnessed crossing grouping are provisional; other inferred junctions remain review-only.
Use --require-equipment to require equipment data and stop if it is missing.
"""
from __future__ import annotations
import argparse, csv, json, math, colorsys, hashlib
from pathlib import Path
from datetime import datetime
from collections import defaultdict
from scipy.spatial import cKDTree
import cv2
import numpy as np
from skimage.morphology import skeletonize

INPUT_FOLDER = Path(r"C:\Users\User\Desktop\New folder (2)")
PFD_FILENAME = ""

OUTPUT_FOLDER = INPUT_FOLDER / "Streamline_Results"
AUTO_FIND_EQUIPMENT = True
REVIEW_IF_EQUIPMENT_MISSING = True

PROCESS_REGION = None
REFERENCE_WIDTH = 2048
INK_THRESHOLD = 250
MIN_LINE_LENGTH = 23
SHORT_LINE_LENGTH = 9
SHORT_NEIGHBOR_GAP = 32
MIN_CLUSTER_SPAN = 11
DISPLAY_THICKNESS = 1

T_GAP = 5.0
CROSS_GAP = 13.0
CROSS_ARM_ACTUAL_PX = 30.0
COLLINEAR_GAP = 20.0
COLLINEAR_REVIEW_GAP = 60.0
COLLINEAR_LATERAL = 2.0
CROSSING_MODE = 'pass-through'
PARALLEL_DISTANCE = 15.0
ALIGNED_GAP_LATERAL = 2
CROSS_LATERAL_ACTUAL_PX = 4
PARALLEL_MIN_OVERLAP = 8.0
PARALLEL_OVERLAP_RATIO = 0.65

PARALLEL_SHORT_MAX = 60.0
PARALLEL_SHORT_MIN_OVERLAP = 2.0
PARALLEL_SHORT_COVERAGE = 0.85
PARALLEL_SHORT_DISTANCE_FACTOR = 2.0
PARALLEL_SHORT_DISTANCE_CAP = 8.0
PARALLEL_REFERENCE_EXTRA = 4.0
COLLINEAR_MODE = 'join'

def choose_image():
    from tkinter import Tk, filedialog
    root = Tk(); root.withdraw()
    try:
        p = filedialog.askopenfilename(title='Select PFD with equipment removed',
            initialdir=str(INPUT_FOLDER if INPUT_FOLDER.is_dir() else Path.home()),
            filetypes=[('Images','*.png *.jpg *.jpeg *.bmp *.tif *.tiff'),('All','*.*')])
    finally:
        root.destroy()
    if not p: raise SystemExit('No image selected.')
    return Path(p)

def save_image(path, image):
    ok, data = cv2.imencode('.png', image)
    if not ok: raise IOError(f'Cannot encode {path}')
    path.write_bytes(data.tobytes())

def odd(n):
    return max(3, int(round(n)) // 2 * 2 + 1)

def directional(ink, length, diagonal=False):
    n = odd(length)
    kernels = [np.ones((1,n),np.uint8),np.ones((n,1),np.uint8)]
    if diagonal:
        kernels += [np.eye(n,dtype=np.uint8),np.fliplr(np.eye(n,dtype=np.uint8)).copy()]
    result = np.zeros_like(ink)
    for kernel in kernels:
        result |= cv2.morphologyEx(ink,cv2.MORPH_OPEN,kernel)
    return result

def neutral_ink(original, threshold):
    gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)

    chroma = original.max(axis=2).astype(np.int16) - original.min(axis=2).astype(np.int16)
    return ((gray < threshold) & (chroma <= 22)).astype(np.uint8) * 255

def runs(indices):
    return np.split(indices, np.where(np.diff(indices) > 1)[0]+1) if len(indices) else []

def auto_region(original):

    h,w = original.shape[:2]; scale=w/REFERENCE_WIDTH
    ink=(cv2.cvtColor(original,cv2.COLOR_BGR2GRAY)<240).astype(np.uint8)*255
    v=cv2.morphologyEx(ink,cv2.MORPH_OPEN,np.ones((odd(.38*h),1),np.uint8))
    columns=np.count_nonzero(v,axis=0)
    left=np.flatnonzero((columns>.65*h)&(np.arange(w)<.07*w))
    right=np.flatnonzero((columns>.65*h)&(np.arange(w)>.58*w)&(np.arange(w)<.90*w))
    if not len(left) or not len(right):
        raise ValueError('Cannot locate drawing frame / notes divider. Supply --roi LEFT TOP RIGHT BOTTOM (fractions).')
    margin=max(3,round(5*scale)); x1=int(left[-1])+margin; x2=int(right[0])-margin
    horizontal=cv2.morphologyEx(ink,cv2.MORPH_OPEN,np.ones((1,odd(.25*w)),np.uint8))
    counts=np.count_nonzero(horizontal[:,x1:x2],axis=1)
    rows=[int(r[0]) for r in runs(np.flatnonzero((counts>.40*w)&(np.arange(h)>.55*h)&(np.arange(h)<.96*h)))]
    table=next((y for y in rows if sum(y<=q<=y+.075*h for q in rows)>=5),None)
    if table is None:
        raise ValueError('Cannot locate lower stream table reliably. Supply --roi LEFT TOP RIGHT BOTTOM (fractions).')

    y1=round(.055*h); y2=table-margin
    return (x1/w,y1/h,x2/w,y2/h)

def suppress_labels(ink, scale, diagonal, label_ink=None, region=None):

    h,w = ink.shape
    labels=np.zeros_like(ink); offpage=np.zeros_like(ink)
    contours,hierarchy=cv2.findContours(ink if label_ink is None else label_ink,cv2.RETR_TREE,cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None: return ink.copy(), labels
    for i,c in enumerate(contours):
        if hierarchy[0,i,3]<0: continue
        x,y,bw,bh=cv2.boundingRect(c)
        if region is not None:
            l,t,r,b=region
            if not (l-5*scale<=x+bw//2<r+5*scale and t-30*scale<=y+bh//2<b): continue
        area=cv2.contourArea(c)/max(1,bw*bh)
        if area<.49: continue
        compact=12*scale<=bw<=75*scale and 9*scale<=bh<=55*scale
        external=42*scale<=bw<=200*scale and 15*scale<=bh<=60*scale and area>.60 and (x<.13*w or x>.68*w)
        if not(compact or external): continue
        pad=max(1,round(2*scale))
        cv2.rectangle(offpage if external else labels,(x-pad,y-pad),(x+bw-1+pad,y+bh-1+pad),255,-1)

    strong=directional(ink,65*scale,diagonal)
    removed=((labels>0)&(strong==0))|(offpage>0)
    cleaned=ink.copy();cleaned[removed]=0
    return cleaned,removed.astype(np.uint8)*255

def directional_parts(ink, length, diagonal=False):
    n = odd(length)
    kernels = [np.ones((1,n),np.uint8),np.ones((n,1),np.uint8)]
    if diagonal:
        kernels += [np.eye(n,dtype=np.uint8),np.fliplr(np.eye(n,dtype=np.uint8)).copy()]
    return [cv2.morphologyEx(ink,cv2.MORPH_OPEN,k) for k in kernels]

def extract_lines(original, region, threshold, length, min_span, diagonal=False):

    h,w=original.shape[:2]; s=w/REFERENCE_WIDTH
    if region is None: region=auto_region(original)
    x1,y1,x2,y2=[round(v*n) for v,n in zip(region,(w,h,w,h))]
    if not (0<=x1<x2<=w and 0<=y1<y2<=h): raise ValueError('Invalid ROI')
    full_ink=neutral_ink(original,threshold)
    label_ink=neutral_ink(original,235)
    ink=np.zeros((h,w),np.uint8)
    ink[y1:y2,x1:x2]=full_ink[y1:y2,x1:x2]
    cleaned,labels=suppress_labels(ink,s,diagonal,label_ink,(x1,y1,x2,y2))

    dark=cleaned.copy(); dark[neutral_ink(original,min(threshold,235))==0]=0
    dark_parts=directional_parts(dark,length*s,diagonal)
    faint_parts=directional_parts(cleaned,max(length,40)*s,diagonal)
    faint_review=np.zeros_like(ink)

    if len(faint_parts)>1:
        f=faint_parts[1]; n,lab,stats,_=cv2.connectedComponentsWithStats(f,8)
        for i,(x,y,bw,bh,area) in enumerate(stats[1:],1):
            if bh<100*s:continue
            sl=np.s_[y:y+bh,x:x+bw];m=lab[sl]==i
            dark_fraction=np.count_nonzero(dark_parts[1][sl][m])/max(1,area)

            xx1=max(0,x-round(3*s));xx2=min(w,x+bw+round(3*s))
            crossings=runs(np.flatnonzero(np.any(dark_parts[0][y:y+bh,xx1:xx2]>0,axis=1)))
            if dark_fraction<.25 and len(crossings)>=3:
                faint_review[sl][m]=255;f[sl][m]=0
    strong_parts=[a|b for a,b in zip(dark_parts,faint_parts)]
    short_parts=directional_parts(dark,min(length,SHORT_LINE_LENGTH)*s,diagonal)
    short_parts=[a|b for a,b in zip(short_parts,strong_parts)]
    near_label=cv2.dilate(labels,np.ones((odd(7*s),odd(7*s)),np.uint8))
    accepted_parts=[np.zeros_like(ink) for _ in short_parts]
    strong=np.zeros_like(ink); weak=np.zeros_like(ink); rejected=np.zeros_like(ink)
    deferred_underlines=[]
    def underline(x,y,bw,bh):

        if bh>max(3,round(5*s)) or bw>110*s:return False
        patch=ink[max(0,y-round(15*s)):max(0,y-round(2*s)),x:x+bw]
        return bool(patch.size and (patch>0).mean()>.10 and np.any(patch>0,axis=0).mean()>.50)
    for direction,part in enumerate(short_parts):
        n,lab,stats,_=cv2.connectedComponentsWithStats(part,8)
        for i,(x,y,bw,bh,area) in enumerate(stats[1:],1):
            x,y,bw,bh=map(int,(x,y,bw,bh)); sl=np.s_[y:y+bh,x:x+bw]; m=lab[sl]==i
            span=max(bw,bh); cross=bh if direction==0 else bw
            long=bool(np.any(strong_parts[direction][sl][m]))

            label_touch=bool(np.any(near_label[sl][m]))
            is_underline = direction == 0 and underline(x,y,bw,bh)
            if is_underline:

                rejected[sl][m]=255
                if long and not (span<36*s and label_touch and cross<=max(4,round(5*s))):
                    deferred_underlines.append((x,y,bw,bh,m.copy()))
                continue
            if span<36*s and label_touch and cross<=max(4,round(5*s)):
                rejected[sl][m]=255;continue
            if long:
                strong[sl][m]=255;accepted_parts[direction][sl][m]=255
            else:weak[sl][m]=255

    vertical_seed=accepted_parts[1]
    support_length=max(5,round(length*s)-2)
    endpoint_width=max(1,round(2*s))
    for x,y,bw,bh,m in deferred_underlines:
        sl=np.s_[y:y+bh,x:x+bw]
        supported=False
        for left in (True,False):

            ys,xs=np.where(m)
            edge=xs.min() if left else xs.max()
            use=abs(xs-edge)<endpoint_width
            for yy,xx in zip(ys[use]+y,xs[use]+x):
                for vx in range(max(0,xx-1),min(w,xx+2)):
                    if not np.any(vertical_seed[max(0,yy-1):min(h,yy+2),vx]):
                        continue

                    for sign in (-1,1):
                        start=yy+sign
                        count=0
                        while 0<=start<h and vertical_seed[start,vx]>0 and count<support_length:
                            count+=1;start+=sign
                        if count>=support_length:
                            supported=True;break
                    if supported:break
                if supported:break
            if supported:break
        if supported:

            margin=max(2,round(3*s))
            top=max(0,y-round(15*s)); left=max(0,x-margin); right=min(w,x+bw+margin)
            above=cleaned[top:y,left:right]
            closed_cap=False
            if above.size:
                _,above_labels=cv2.connectedComponents(above,connectivity=8)
                bottom=above_labels[-min(margin,above.shape[0]):]
                a=set(np.unique(bottom[:,:min(2*margin,bottom.shape[1])]))-{0}
                b=set(np.unique(bottom[:,max(0,bottom.shape[1]-2*margin):]))-{0}
                closed_cap=bool(a & b)
            if closed_cap:
                continue
            strong[sl][m]=255
            accepted_parts[0][sl][m]=255
            rejected[sl][m]=0

    lines=strong.copy()
    review=weak|faint_review
    for direction,part in enumerate(short_parts):
        candidates=cv2.bitwise_and(part,weak)
        n,lab,stats,_=cv2.connectedComponentsWithStats(candidates,8)
        for i,(x,y,bw,bh,area) in enumerate(stats[1:],1):
            x,y,bw,bh=map(int,(x,y,bw,bh));sl=np.s_[y:y+bh,x:x+bw];m=lab[sl]==i
            gap=max(1,round(SHORT_NEIGHBOR_GAP*s)); tol=max(1,round(2*s))

            a=max(0,x-1);b=max(0,y-1);c=min(w,x+bw+1);d=min(h,y+bh+1)
            support=bool(np.any(strong[b:d,a:c]))
            if direction==0:
                yc=y+bh//2; ya=max(0,yc-tol);yb=min(h,yc+tol+1)
                support |= bool(np.any(accepted_parts[0][ya:yb,max(0,x-gap):x]) or np.any(accepted_parts[0][ya:yb,x+bw:min(w,x+bw+gap)]))
            elif direction==1:
                xc=x+bw//2;xa=max(0,xc-tol);xb=min(w,xc+tol+1)
                support |= bool(np.any(accepted_parts[1][max(0,y-gap):y,xa:xb]) or np.any(accepted_parts[1][y+bh:min(h,y+bh+gap),xa:xb]))

            if direction==1 and bh<20*s:
                hits=np.flatnonzero(np.any(accepted_parts[0][sl]>0,axis=1))
                if hits.size and hits[0]>=3*s and bh-1-hits[-1]>=3*s:
                    support=False
            if direction==0 and bw<20*s:
                hits=np.flatnonzero(np.any(accepted_parts[1][sl]>0,axis=0))
                if hits.size and hits[0]>=3*s and bw-1-hits[-1]>=3*s:
                    support=False
            if support:lines[sl][m]=255;review[sl][m]=0
    n,lab,stats,_=cv2.connectedComponentsWithStats(lines,8)
    for i,(x,y,bw,bh,area) in enumerate(stats[1:],1):
        if max(bw,bh)<min_span*s:
            review[lab==i]=255;lines[lab==i]=0
    review[lines>0]=0
    return lines,labels,(x1,y1,x2,y2),review,rejected

MICRO_LINE_LENGTH = 5
MICRO_MAX_LENGTH = 64
MICRO_EQUIPMENT_GAP = 6
MICRO_ALIGNMENT_GAP = 16

def recover_short_streams(original, lines, labels, roi, review, rejected,
                          protection=None, threshold=INK_THRESHOLD):

    h,w=lines.shape; s=w/REFERENCE_WIDTH
    x1,y1,x2,y2=roi
    ink=neutral_ink(original,threshold)
    ink[:y1]=0; ink[y2:]=0; ink[:,:x1]=0; ink[:,x2:]=0
    ink[labels>0]=0
    if protection is not None: ink[protection>0]=0
    dark=neutral_ink(original,min(235,threshold))
    seed=lines.copy(); added=np.zeros_like(lines)
    min_len=max(3,round(MICRO_LINE_LENGTH*s)); max_len=max(min_len,round(MICRO_MAX_LENGTH*s))
    thickness=max(2,round(5*s)); eq_gap=max(1,round(MICRO_EQUIPMENT_GAP*s))
    align_gap=max(2,round(MICRO_ALIGNMENT_GAP*s)); tol=max(1,round(1.5*s))

    ports=[]
    contours,hierarchy=cv2.findContours(neutral_ink(original,min(235,threshold)),cv2.RETR_TREE,cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is not None:
        for i,c in enumerate(contours):
            if hierarchy[0,i,3]<0:continue
            x,y,bw,bh=cv2.boundingRect(c)
            if not(42*s<=bw<=200*s and 15*s<=bh<=60*s and cv2.contourArea(c)>.60*bw*bh and (x<.13*w or x>.68*w) and y1<=y+bh//2<y2):continue
            poly=cv2.approxPolyDP(c,max(1.,1.5*s),True).reshape(-1,2)
            if not 5<=len(poly)<=8:continue
            left=x<.13*w
            px=x+bw-1 if left else x
            ports.append((px,y+bh//2,-1 if left else 1))
    audit=[]; candidates=[]

    for axis,part in enumerate(directional_parts(ink,min_len)):
        n,lab,stats,_=cv2.connectedComponentsWithStats(part,8)
        for i,(x,y,bw,bh,area) in enumerate(stats[1:],1):
            x,y,bw,bh,area=map(int,(x,y,bw,bh,area)); sl=np.s_[y:y+bh,x:x+bw]
            m=lab[sl]==i; span=bw if axis==0 else bh; cross=bh if axis==0 else bw
            if not(min_len<=span<=max_len and cross<=thickness and span>=1.8*cross and area>=.55*span*cross):continue
            new=m&(seed[sl]==0)
            if np.count_nonzero(new)<max(2,round(3*s)):continue

            old_reject=bool(np.any(rejected[sl][m]))
            center=round(float(np.median(np.where(m)[0 if axis==0 else 1])))
            ends=[(x,y+center),(x+bw-1,y+center)] if axis==0 else [(x+center,y),(x+center,y+bh-1)]
            candidates.append((axis,sl,m,new,span,ends,old_reject))
    for axis,sl,m,new,span,ends,old_reject in candidates:
        ev=[]; near_annotation=False
        for j,(x,y) in enumerate(ends):
            sign=-1 if j==0 else 1; dx,dy=(sign,0) if axis==0 else (0,sign)
            evidence='none'
            for k in range(1,align_gap+1):
                xx,yy=x+k*dx,y+k*dy
                if not(0<=xx<w and 0<=yy<h):break
                if protection is not None and protection[yy,xx]>0:
                    if k<=eq_gap:evidence='equipment_boundary'
                    break
                if labels[yy,xx]>0:
                    near_annotation=True;break
                if seed[yy,xx]>0:

                    if k<=2:evidence='touching_pipe'
                    else:
                        axial=0
                        for r in range(max(3,round(5*s))):
                            ax,ay=xx+r*dx,yy+r*dy
                            if 0<=ax<w and 0<=ay<h and seed[ay,ax]>0:axial+=1
                        if axial>=max(3,round(4*s)):evidence='aligned_pipe'
                    break
            if axis==0 and evidence=='none':
                for px,py,sign0 in ports:
                    if sign==sign0 and abs(y-py)<=max(2,round(2*s)) and 0<=sign*(px-x)<=max(4,round(9*s)):
                        evidence='offpage_port';break
            ev.append(evidence)
        y0,y1=sl[0].start,sl[0].stop; x0,x1=sl[1].start,sl[1].stop
        pad=max(2,round(3*s))

        near_annotation |= bool(np.any(labels[max(0,y0-pad):min(h,y1+pad),max(0,x0-pad):min(w,x1+pad)]))

        margin=max(3,round(6*s))
        if axis==0:
            sides=[dark[max(0,y0-margin):y0,x0:x1],dark[y1:min(h,y1+margin),x0:x1]]
        else:
            sides=[dark[y0:y1,max(0,x0-margin):x0],dark[y0:y1,x1:min(w,x1+margin)]]
        clutter=any(a.size and np.count_nonzero(a)/a.size>.15 for a in sides)
        frac=np.count_nonzero(dark[sl][m])/max(1,np.count_nonzero(m))
        equip=ev.count('equipment_boundary'); supported=sum(e!='none' for e in ev)
        port='offpage_port' in ev
        direct='touching_pipe' in ev
        aligned='aligned_pipe' in ev

        strong_ink=frac>=.40
        accept=((equip>=1 and supported==2) or
                (not old_reject and not near_annotation and (
                    (equip>=1 and span>=max(min_len,round(8*s)) and (strong_ink or span>=round(12*s))) or
                    (direct and strong_ink and span>=max(min_len,round(12*s))) or
                    (aligned and (strong_ink or supported==2) and span>=max(min_len,round(9*s))) or
                    (supported==2 and span>=max(min_len,round(8*s))))))
        if port and not clutter and span>=max(min_len,round(10*s)) and (strong_ink or supported==2 or span>=round(20*s)):
            accept=True
        if (near_annotation or clutter) and equip<1 and not(port and not clutter):accept=False
        if old_reject and not((equip>=1 and supported==2) or (port and not clutter and span>=round(10*s))):accept=False
        if accept: added[sl][new]=255
        elif not clutter and not near_annotation and not old_reject: review[sl][new]=255
        if not accept and (clutter or near_annotation or old_reject):continue
        audit.append(dict(x1=x0,y1=y0,x2=x1-1,y2=y1-1,orientation='horizontal' if axis==0 else 'vertical',length_px=span,endpoint_a=ev[0],endpoint_b=ev[1],dark_fraction=round(frac,3),decision='accepted' if accept else 'review',near_annotation=near_annotation,previously_rejected=old_reject))
    lines=seed|added
    review[lines>0]=0
    return lines,review,added,audit

def grid_exclusion(original, roi):

    h,w=original.shape[:2]; s=w/REFERENCE_WIDTH
    x1,y1,x2,y2=roi
    ink=neutral_ink(original,250)
    ink[:y1]=0;ink[y2:]=0;ink[:,:x1]=0;ink[:,x2:]=0
    horizontal,vertical=directional_parts(ink,max(20,35*s))
    grid=horizontal|vertical
    joined=cv2.dilate(grid,np.ones((3,3),np.uint8))
    n,lab,stats,_=cv2.connectedComponentsWithStats(joined,8)
    mask=np.zeros_like(ink); boxes=[]
    for i,(x,y,bw,bh,_) in enumerate(stats[1:],1):
        x,y,bw,bh=map(int,(x,y,bw,bh))
        if not (bw>=100*s and bh>=55*s and bw<=.65*w and bh<=.55*h):continue
        sl=np.s_[y:y+bh,x:x+bw]
        own=lab[sl]==i
        hh=(horizontal[sl]>0)&own;vv=(vertical[sl]>0)&own
        rows=runs(np.flatnonzero(hh.sum(axis=1)>=.67*bw))
        cols=runs(np.flatnonzero(vv.sum(axis=0)>=.67*bh))
        if len(rows)<5 or len(cols)<3:continue

        ry=[y+int(np.median(r)) for r in rows];cx=[x+int(np.median(c)) for c in cols]
        if ry[-1]-ry[0]<.7*bh or cx[-1]-cx[0]<.7*bw:continue
        hit=sum(bool(np.any(ink[max(0,b-2):b+3,max(0,a-2):a+3])) for a in cx for b in ry)
        if hit<.85*len(ry)*len(cx):continue
        pad=max(2,round(3*s)); box=[max(x1,cx[0]-pad),max(y1,ry[0]-pad),min(x2-1,cx[-1]+pad),min(y2-1,ry[-1]+pad)]
        cv2.rectangle(mask,tuple(box[:2]),tuple(box[2:]),255,-1);boxes.append(box)
    return mask,boxes

def border_exclusion(original, roi):

    h,w=original.shape[:2];s=w/REFERENCE_WIDTH
    ink=neutral_ink(original,245); mask=np.zeros_like(ink)
    x1,y1,x2,y2=roi

    edge=min(x2,round(.025*w))
    v=directional_parts(ink,45*s)[1];v[:,edge:]=0;v[:y1]=0;v[y2:]=0
    n,lab,stats,_=cv2.connectedComponentsWithStats(v,8)
    for i,(x,y,bw,bh,_) in enumerate(stats[1:],1):
        if bh>=45*s and bw<=6*s:
            cv2.rectangle(mask,(max(0,int(x)-2),max(y1,int(y)-3)),(min(edge-1,int(x+bw)+2),min(y2-1,int(y+bh)+3)),255,-1)
    return mask

def consolidate_stroke_support(original, lines, excluded, protection=None):

    h,w=lines.shape;s=w/REFERENCE_WIDTH
    gray=cv2.cvtColor(original,cv2.COLOR_BGR2GRAY)
    darkness=255-gray.astype(np.float32)
    neutral=(original.max(axis=2).astype(np.int16)-original.min(axis=2).astype(np.int16))<=22
    blocked=excluded>0
    if protection is not None:blocked|=protection>0
    added=np.zeros_like(lines); audit=[]
    max_gap=max(1,round(2*s));min_overlap=max(10,round(18*s));max_width=max(3,round(7*s))
    for axis in (0,1):
        z=lines if axis==0 else lines.T
        d=darkness if axis==0 else darkness.T
        good=(neutral&~blocked) if axis==0 else (neutral&~blocked).T
        a=added if axis==0 else added.T

        rail=cv2.morphologyEx(np.ascontiguousarray(z),cv2.MORPH_OPEN,np.ones((1,odd(min_overlap)),np.uint8))>0
        for gap in range(1,max_gap+1):
            sep=gap+1
            if sep>=z.shape[0]:continue
            candidates=rail[:-sep]&rail[sep:]
            valley=np.ones_like(candidates)
            ref=np.minimum(d[:-sep],d[sep:])
            for k in range(1,sep):
                valley &= good[k:k+len(ref)] & (d[k:k+len(ref)]>=np.maximum(2.,.12*ref))
            for r in np.flatnonzero(np.any(candidates,axis=1)):
                for run in runs(np.flatnonzero(candidates[r])):
                    if len(run)<min_overlap:continue
                    xx=run[valley[r,run]]
                    if len(xx)<.90*len(run):continue

                    if sep+1>max_width:continue
                    new=0
                    for k in range(1,sep):
                        cols=xx[z[r+k,xx]==0]
                        a[r+k,cols]=255;new+=len(cols)
                    if new:audit.append(dict(orientation='horizontal' if axis==0 else 'vertical',rail_a=int(r),rail_b=int(r+sep),start=int(run[0]),end=int(run[-1]),supported_fraction=float(len(xx)/len(run)),restored_pixels=int(new)))
    return lines|added,added,audit

def suppress_duplicate_rails(original, lines, protection=None, excluded=None):
    h,w=lines.shape;scale=w/REFERENCE_WIDTH
    gray=cv2.cvtColor(original,cv2.COLOR_BGR2GRAY)
    dark=255-gray.astype(np.float32)
    n,lab,stats,_=cv2.connectedComponentsWithStats(lines,connectivity=8)
    removed=np.zeros_like(lines);review=np.zeros_like(lines);restored=np.zeros_like(lines);audit=[]
    neutral=(original.max(axis=2).astype(np.int16)-original.min(axis=2).astype(np.int16))<=22
    blocked=np.zeros_like(lines,dtype=bool)
    if protection is not None:blocked|=protection>0
    if excluded is not None:blocked|=excluded>0
    near=max(2,round(3*scale));long_extra=max(5,round(8*scale))
    for i,(x,y,bw,bh,area) in enumerate(stats[1:],1):
        x,y,bw,bh,area=map(int,(x,y,bw,bh,area))
        axis=0 if bw>=bh else 1;span=max(bw,bh);cross=min(bw,bh)
        if not(max(4,round(5*scale))<=span<=max(12,round(64*scale)) and cross<=max(2,round(3*scale)) and span>=3*cross):continue
        sl=np.s_[y:y+bh,x:x+bw];m=lab[sl]==i

        z=lab if axis==0 else lab.T;d=dark if axis==0 else dark.T
        u,v,ln,th=(x,y,bw,bh) if axis==0 else (y,x,bh,bw)
        for r in list(range(max(0,v-near),v))+list(range(v+th,min(z.shape[0],v+th+near))):
            band=z[r,u:u+ln]; ids,counts=np.unique(band[band!=0],return_counts=True)
            if not len(ids):continue
            j=int(ids[np.argmax(counts)]);coverage=float(max(counts)/ln)
            if j==i or coverage<.95:continue

            idx=np.flatnonzero(z[r]==j); run=next((q for q in runs(idx) if q[0]<=u+1 and q[-1]>=u+ln-2),None)
            if run is None or len(run)<ln+long_extra:continue

            edge=v if r<v else v+th-1
            bridge_rows=list(range(min(r,edge)+1,max(r,edge)))
            target=d[r,u:u+ln];local=d[edge,u:u+ln]
            source_ok=(neutral&~blocked) if axis==0 else (neutral&~blocked).T
            if bridge_rows:
                support=(z[r,u:u+ln]==j)&(z[edge,u:u+ln]==i)
                for rr in bridge_rows:
                    support &= source_ok[rr,u:u+ln] & (d[rr,u:u+ln]>=np.maximum(5.,.15*np.minimum(target,local)))
                if support.mean()>=.95:
                    restore=restored if axis==0 else restored.T
                    for rr in bridge_rows:restore[rr,u:u+ln][support]=255
                    audit.append(dict(bbox=[x,y,x+bw-1,y+bh-1],component=i,reference_component=j,axis=axis,overlap=coverage,decision='consolidated_source_supported_rail'))
                    break

            if protection is not None:
                b0=max(0,y-1);b1=min(h,y+bh+1);a0=max(0,x-1);a1=min(w,x+bw+1)
                if np.any(protection[b0:b1,a0:a1]):continue

            own=z[max(0,v-1):min(z.shape[0],v+th+1)]
            left=own[:,max(0,u-near):u];right=own[:,u+ln:min(z.shape[1],u+ln+near)]
            if any(np.any((q!=0)&(q!=j)&(q!=i)) for q in (left,right)):continue
            weak=float(np.median(dark[sl][m]));strong=float(np.median(d[r,u:u+ln][band==j]))
            if weak<=65 and weak<=.35*strong and strong>=100:
                decision='suppressed_faint_duplicate';removed[sl][m]=255
            elif abs(r-edge)<=max(2,round(2*scale)):

                decision='review_only_close_parallel_fragment';review[sl][m]=255
            else:
                decision='retained_parallel_ink'
            audit.append(dict(bbox=[x,y,x+bw-1,y+bh-1],component=i,reference_component=j,axis=axis,overlap=coverage,fragment_darkness=weak,reference_darkness=strong,decision=decision))
            break
    accepted=cv2.bitwise_and(lines|restored,cv2.bitwise_not(removed|review))
    return accepted,removed,review,restored,audit

def recover_two_ended_stubs(original, lines, labels, roi, rejected, protection, threshold):

    added=np.zeros_like(lines); audit=[]
    if protection is None:return lines,added,audit
    h,w=lines.shape; scale=w/REFERENCE_WIDTH
    left,top,right,bottom=roi
    ink=neutral_ink(original,threshold);ink[labels>0]=0;ink[protection>0]=0
    ink[:top]=0;ink[bottom:]=0;ink[:,:left]=0;ink[:,right:]=0
    dark=neutral_ink(original,min(235,threshold))
    seed=lines.copy();blocked_mask=labels|protection;_,seed_lab=cv2.connectedComponents(seed,connectivity=8)
    _,eq_lab=cv2.connectedComponents(protection,connectivity=8)
    max_gap=max(3,round(10*scale)); tol=max(1,round(scale));minlen=max(5,round(6*scale))
    for axis,part in enumerate(directional_parts(ink,minlen)):
        n,lab,stats,_=cv2.connectedComponentsWithStats(part,connectivity=8)
        for i,(x,y,bw,bh,area) in enumerate(stats[1:],1):
            x,y,bw,bh,area=map(int,(x,y,bw,bh,area));span=bw if axis==0 else bh;cross=bh if axis==0 else bw
            if not(minlen<=span<=max(minlen,round(100*scale)) and cross<=max(2,round(4*scale)) and span>=2*cross):continue
            sl=np.s_[y:y+bh,x:x+bw];mask=lab[sl]==i;new=mask&(seed[sl]==0)
            if np.count_nonzero(new)<max(3,round(3*scale)):continue
            coords=np.where(mask);c=round(float(np.median(coords[0 if axis==0 else 1])))
            ends=[(x,y+c),(x+bw-1,y+c)] if axis==0 else [(x+c,y),(x+c,y+bh-1)]
            hits=[]
            for k,(ex,ey) in enumerate(ends):
                sign=1 if k else -1;dx,dy=(sign,0) if axis==0 else (0,sign)
                hit=None
                for gap in range(1,max_gap+1):

                    for off in [0]+[v for z in range(1,tol+1) for v in (-z,z)]:
                        xx=ex+gap*dx+(off if axis==1 else 0);yy=ey+gap*dy+(off if axis==0 else 0)
                        if not(0<=xx<w and 0<=yy<h):continue
                        if labels[yy,xx]>0:continue
                        if eq_lab[yy,xx] and gap<=max(2,round(6*scale)):
                            hit=('equipment',int(eq_lab[yy,xx]));break
                        if seed_lab[yy,xx] and (gap<=2 or any(0<=xx+r*dx<w and 0<=yy+r*dy<h and seed_lab[yy+r*dy,xx+r*dx]==seed_lab[yy,xx] for r in range(2,5))):

                            nn=max(2,gap+1);xy=np.rint(np.linspace((ex,ey),(xx,yy),nn)).astype(int)
                            if not np.any(blocked_mask[xy[:,1],xy[:,0]]):
                                hit=('pipe',int(seed_lab[yy,xx]));break
                    if hit:break
                hits.append(hit)
            if not all(hits) or hits[0]==hits[1]:continue

            if np.any(rejected[sl][mask]) and not any(a[0]=='equipment' for a in hits):continue
            margin=max(2,round(4*scale));sides=[dark[max(0,y-margin):y,x:x+bw],dark[y+bh:min(h,y+bh+margin),x:x+bw]] if axis==0 else [dark[y:y+bh,max(0,x-margin):x],dark[y:y+bh,x+bw:min(w,x+bw+margin)]]
            if any(a.size and np.count_nonzero(a)/a.size>.25 for a in sides):continue
            if not np.any(dark[sl][mask]) and not any(a[0]=='equipment' for a in hits):continue
            added[sl][new]=255
            audit.append(dict(bbox=[x,y,x+bw-1,y+bh-1],axis=axis,anchors=hits,pixels=int(np.count_nonzero(new))))
    return lines|added,added,audit

PORT_MIN_LENGTH = 3
PORT_MAX_LENGTH = 110
PORT_BOUNDARY_GAP = 3
PORT_PIPE_GAP = 4

def recover_port_stubs(original, lines, labels, roi, protection, inventory_path,
                       hard_exclusion, threshold=INK_THRESHOLD):

    h,w=lines.shape; scale=w/REFERENCE_WIDTH
    added=np.zeros_like(lines); review=np.zeros_like(lines); audit=[]
    if protection is None or inventory_path is None:
        return lines,added,review,audit
    data=json.loads(Path(inventory_path).read_text(encoding='utf-8-sig'))
    owner=np.zeros((h,w),np.int32)
    pad=float(data['padding_px']); names={}

    for i,d in enumerate(data['detections'],1):
        names[i]=str(d['id'])
        tmp=np.zeros_like(lines)
        for p in d['mask_shapes']:
            if p['shape']=='circle':
                x,y=map(round,p['center']);cv2.circle(tmp,(x,y),math.ceil(p['radius']+pad),255,-1)
            else:
                x,y,x2,y2=p['box'];cv2.rectangle(tmp,(math.floor(x-pad),math.floor(y-pad)),(math.ceil(x2+pad),math.ceil(y2+pad)),255,-1)
        hit=tmp>0
        owner[hit & (owner!=0)]=-1
        owner[hit & (owner==0)]=i

        if d.get('source','').lower()=='controller':owner[hit]=-1
    left,top,right,bottom=roi
    raw=neutral_ink(original,threshold);raw[protection>0]=0;raw[hard_exclusion>0]=0
    raw[:top]=0;raw[bottom:]=0;raw[:,:left]=0;raw[:,right:]=0
    dark=neutral_ink(original,min(235,threshold))
    min_len=max(3,round(PORT_MIN_LENGTH*scale));max_len=max(min_len,round(PORT_MAX_LENGTH*scale))
    eq_gap=max(1,round(PORT_BOUNDARY_GAP*scale));pipe_gap=max(2,round(PORT_PIPE_GAP*scale))
    tol=max(1,round(scale)); max_thick=max(2,round(4*scale))

    current=lines.copy()
    hard_block=protection|hard_exclusion
    for iteration in range(2):
        seed=current.copy();_,seed_lab=cv2.connectedComponents(seed,connectivity=8)
        recovered_now=np.zeros_like(lines)
        for axis,part in enumerate(directional_parts(raw,min_len)):
            n,lab,stats,_=cv2.connectedComponentsWithStats(part,connectivity=8)
            for i,(x,y,bw,bh,area) in enumerate(stats[1:],1):
                x,y,bw,bh,area=map(int,(x,y,bw,bh,area))
                span,cross=(bw,bh) if axis==0 else (bh,bw)
                if not(min_len<=span<=max_len and cross<=max_thick and span>=1.5*cross and area>=.55*span*cross):continue
                sl=np.s_[y:y+bh,x:x+bw];m=lab[sl]==i;new=m&(seed[sl]==0)
                if not np.any(new):continue

                ys,xs=np.where(m);mid=round(float(np.median(ys if axis==0 else xs)))
                ends=[(x,y+mid),(x+bw-1,y+mid)] if axis==0 else [(x+mid,y),(x+mid,y+bh-1)]
                hits=[]
                for j,(ex,ey) in enumerate(ends):
                    sign=-1 if j==0 else 1;dx,dy=(sign,0) if axis==0 else (0,sign)
                    hit=None
                    for gap in range(1,max(eq_gap,pipe_gap)+1):
                        xx,yy=ex+gap*dx,ey+gap*dy
                        if not(0<=xx<w and 0<=yy<h):break
                        if hard_exclusion[yy,xx]:break
                        if protection[yy,xx]:
                            e=int(owner[yy,xx])
                            if gap<=eq_gap and e>0:hit=('equipment',names[e],gap)
                            break

                        for off in [0]+[v for z in range(1,tol+1) for v in (-z,z)]:
                            ax,ay=xx+(off if axis==1 else 0),yy+(off if axis==0 else 0)
                            if not(0<=ax<w and 0<=ay<h) or protection[ay,ax] or hard_exclusion[ay,ax]:continue
                            k=int(seed_lab[ay,ax])
                            if not k:continue

                            axial=sum(0<=ax+r*dx<w and 0<=ay+r*dy<h and seed_lab[ay+r*dy,ax+r*dx]==k for r in range(1,4))
                            if (gap<=2 and abs(off)<=1) or (gap<=pipe_gap and axial>=2):
                                xy=np.rint(np.linspace((ex,ey),(ax,ay),max(2,2*gap+1))).astype(int)
                                if not np.any(hard_block[xy[:,1],xy[:,0]]):
                                    hit=('pipe',str(k),gap);break
                        if hit:break
                    hits.append(hit)
                equip=[a for a in hits if a and a[0]=='equipment']
                if not equip:continue
                independent=all(hits) and hits[0][:2]!=hits[1][:2]

                frac=float(np.count_nonzero(dark[sl][m])/max(1,np.count_nonzero(m)))
                annotation_fraction=float(np.count_nonzero(labels[sl][m])/max(1,np.count_nonzero(m)))
                side=max(2,round(3*scale))
                side_patches=[dark[max(0,y-side):y,x:x+bw],dark[y+bh:min(h,y+bh+side),x:x+bw]] if axis==0 else [dark[y:y+bh,max(0,x-side):x],dark[y:y+bh,x+bw:min(w,x+bw+side)]]
                clutter=max([float(np.count_nonzero(a)/a.size) for a in side_patches if a.size] or [0.])
                close=bool(independent and all(a[2]<=2 for a in hits))
                allowed=bool(independent and (frac>=.25 or close) and
                             (annotation_fraction==0 or (close and frac>=.5 and annotation_fraction<=.35)) and
                             (clutter<=.30 or (close and len(equip)==2 and clutter<=.50)))
                audit.append(dict(bbox=[x,y,x+bw-1,y+bh-1],axis=axis,iteration=iteration+1,
                    anchors=hits,span_px=span,dark_fraction=round(frac,3),annotation_fraction=round(annotation_fraction,3),
                    side_ink_fraction=round(clutter,3),decision='accepted' if allowed else 'review',pixels=int(np.count_nonzero(new))))
                if allowed:recovered_now[sl][new]=255
                else:review[sl][new]=255
        if not np.any(recovered_now):break
        added|=recovered_now;current|=recovered_now
    review[current>0]=0
    return current,added,review,audit

MICRO_PATH_MAX = 48

def recover_connected_micro_paths(original, lines, labels, roi, protection, inventory_path,
                                  hard_exclusion, threshold=INK_THRESHOLD):
    h,w=lines.shape; scale=w/REFERENCE_WIDTH
    added=np.zeros_like(lines); audit=[]
    if protection is None or inventory_path is None:
        return lines,added,audit
    data=json.loads(Path(inventory_path).read_text(encoding='utf-8-sig'))
    owner=np.zeros((h,w),np.int32); names={}; pad=float(data['padding_px'])
    for i,d in enumerate(data['detections'],1):
        names[i]=str(d['id']); tmp=np.zeros_like(lines)
        for p in d['mask_shapes']:
            if p['shape']=='circle':
                x,y=map(round,p['center']);cv2.circle(tmp,(x,y),math.ceil(p['radius']+pad),255,-1)
            else:
                x,y,x2,y2=p['box'];cv2.rectangle(tmp,(math.floor(x-pad),math.floor(y-pad)),(math.ceil(x2+pad),math.ceil(y2+pad)),255,-1)
        hit=tmp>0
        owner[hit & (owner!=0)]=-1
        owner[hit & (owner==0)]=i
        if d.get('source','').lower()=='controller':owner[hit]=-1
    raw=neutral_ink(original,threshold);dark=neutral_ink(original,min(235,threshold))
    l,t,r,b=roi
    raw[:t]=0;raw[b:]=0;raw[:,:l]=0;raw[:,r:]=0
    raw[(protection>0)|(hard_exclusion>0)|(labels>0)|(lines>0)]=0
    limit=max(8,round(MICRO_PATH_MAX*scale))
    current=lines.copy()

    for iteration in range(2):
        seed=current.copy();_,seed_lab=cv2.connectedComponents(seed,connectivity=8)
        residual=raw.copy();residual[current>0]=0
        n,lab,stats,_=cv2.connectedComponentsWithStats(residual,connectivity=8)
        fresh=np.zeros_like(lines)
        for k,(x,y,bw,bh,area) in enumerate(stats[1:],1):
            x,y,bw,bh,area=map(int,(x,y,bw,bh,area))
            if area<2 or area>limit*max(2,round(3*scale)) or max(bw,bh)>limit:continue
            sl=np.s_[y:y+bh,x:x+bw];local=lab[sl]==k

            yy,xx=np.where(local);pts=list(zip((xx+x).tolist(),(yy+y).tolist()))
            contacts=defaultdict(set); blocked=False
            for px,py in pts:
                for dx,dy in ((-1,0),(1,0),(0,-1),(0,1)):
                    ax,ay=px+dx,py+dy
                    if not(0<=ax<w and 0<=ay<h):continue
                    if hard_exclusion[ay,ax] or owner[ay,ax]<0:blocked=True;continue
                    e=int(owner[ay,ax]); s=int(seed_lab[ay,ax])
                    if e>0:contacts[('equipment',names[e])].add((px,py))
                    elif s>0:contacts[('pipe',str(s))].add((px,py))
            if blocked or len(contacts)!=2 or not any(a[0]=='equipment' for a in contacts):continue
            paths,ends,junctions=trace_skeleton(local)
            if len(paths)!=1 or len(ends)!=2 or junctions:continue
            path=np.asarray(paths[0],np.int32)+[x,y]
            if len(path)<2 or len(path)>limit or area>max(3,len(path)*max(2,round(3*scale))):continue

            delta=np.diff(path,axis=0); steps=[tuple(d) for d in delta]
            changes=sum(a!=b for a,b in zip(steps,steps[1:]))
            if changes>4:continue
            keys=list(contacts); tol=max(1,round(scale))
            def at_end(key,p):
                q=np.asarray(list(contacts[key]),np.int32)
                return bool(np.all(np.max(np.abs(q-p),axis=1)<=tol))
            valid=(at_end(keys[0],path[0]) and at_end(keys[1],path[-1])) or (at_end(keys[1],path[0]) and at_end(keys[0],path[-1]))
            if not valid or contacts[keys[0]]&contacts[keys[1]]:continue
            frac=float(np.count_nonzero(dark[sl][local])/area)
            if frac<.50:continue
            fresh[sl][local]=255
            audit.append(dict(bbox=[x,y,x+bw-1,y+bh-1],anchors=[list(a) for a in keys],pixels=area,iteration=iteration+1,decision='accepted_observed_micro_path'))
        if not np.any(fresh):break
        added|=fresh;current|=fresh
    return current,added,audit

SHADOW_LONG_COVERAGE = 0.90
SHADOW_SHORT_COVERAGE = 0.90
SHADOW_MAX_THICKNESS = 6.0
SHADOW_DISTANCE_FACTOR = 8.0 / 3.0
SHADOW_DISTANCE_CAP = 10.0
SHADOW_MAX_INTERNAL_GAP = 4.0
SHADOW_MAX_END_GAP = 2.0

def suppress_shadowed_tracks(original, lines, protection, excluded,
                             distance=PARALLEL_DISTANCE):

    removed=np.zeros_like(lines); audit=[]
    if distance<=0 or protection is None:
        return lines.copy(),removed,audit
    h,w=lines.shape; scale=w/REFERENCE_WIDTH
    gap=max(1,round(max(distance,min(SHADOW_DISTANCE_CAP,distance*SHADOW_DISTANCE_FACTOR))*scale))
    maxthick=max(2,round(SHADOW_MAX_THICKNESS*scale))
    contact=max(2,round(4*scale)); extra=max(2,round(PARALLEL_REFERENCE_EXTRA*scale))
    endgap=max(1,round(SHADOW_MAX_END_GAP*scale))
    intgap=max(1,round(SHADOW_MAX_INTERNAL_GAP*scale))
    n,lab,stats,_=cv2.connectedComponentsWithStats(lines,connectivity=8)
    _,eq_lab=cv2.connectedComponents((protection>0).astype(np.uint8),connectivity=8)
    gray=cv2.cvtColor(original,cv2.COLOR_BGR2GRAY)
    wall0=(protection>0)|(excluded>0)
    rank={}
    for i,(x,y,bw,bh,area) in enumerate(stats[1:],1):
        ink=255-gray[y:y+bh,x:x+bw][lab[y:y+bh,x:x+bw]==i].astype(np.float32)
        darkness=float(np.median(ink))

        rank[i]=(int(darkness//24),int(area),darkness,-i)
    suppressed=set(); survivors=set()
    for i in sorted(rank,key=lambda q:rank[q],reverse=True):
        x,y,bw,bh,area=map(int,stats[i]); axis=0 if bw>=bh else 1
        span,thick=(bw,bh) if axis==0 else (bh,bw)
        if i in survivors or span<2 or thick>maxthick or span<1.5*thick:continue
        z=lab if axis==0 else lab.T
        wall=wall0 if axis==0 else wall0.T
        eq=eq_lab if axis==0 else eq_lab.T
        u,v,ln,th=(x,y,bw,bh) if axis==0 else (y,x,bh,bw)
        pad=gap+contact+extra
        u0=max(0,u-pad);u1=min(z.shape[1],u+ln+pad)
        v0=max(0,v-pad);v1=min(z.shape[0],v+th+pad)
        local=z[v0:v1,u0:u1]; blocked=wall[v0:v1,u0:u1]; eqp=eq[v0:v1,u0:u1]
        m=local==i; ys,xs=np.where(m)
        near=local[max(0,v-v0-gap):min(local.shape[0],v-v0+th+gap),:]
        refs=[int(j) for j in np.unique(near) if j and j!=i and j not in suppressed and rank[int(j)]>rank[i]]
        if not refs:continue

        axial=np.zeros_like(local,dtype=np.int32)
        k=max(2,min(7,span))
        for j in refs:
            r=local==j
            rax=r & (cv2.morphologyEx(cv2.dilate(r.astype(np.uint8),np.ones((3,1),np.uint8)),
                                      cv2.MORPH_OPEN,np.ones((1,k),np.uint8))>0)
            axial[rax]=j
        best=None

        for sign in (-1,1):
            matched=np.zeros(len(xs),bool); ref_ids=np.zeros(len(xs),np.int32)
            offsets=np.zeros(len(xs),np.int32); ref_rows=np.full(len(xs),-1,np.int32)
            for t,(yy,xx) in enumerate(zip(ys,xs)):
                for d in range(1,gap+1):
                    ry=yy+sign*d
                    if not 0<=ry<local.shape[0]:break
                    if blocked[ry,xx]:break
                    j=axial[ry,xx]
                    if j:
                        matched[t]=True;ref_ids[t]=j;offsets[t]=d;ref_rows[t]=ry;break
            if not matched.any():continue
            cov=float(matched.mean())
            cols=np.unique(xs); supported=np.unique(xs[matched]); missing=np.setdiff1d(cols,supported)
            axial_cov=len(supported)/len(cols)
            if cov<(SHADOW_SHORT_COVERAGE if span<=round(PARALLEL_SHORT_MAX*scale) else SHADOW_LONG_COVERAGE) or axial_cov<SHADOW_LONG_COVERAGE:continue
            if supported[0]-cols[0]>endgap or cols[-1]-supported[-1]>endgap:continue
            if any(len(r)>intgap for r in runs(missing)):continue

            if len(missing) and np.any(blocked[min(ys.min(),ref_rows[matched].min()):max(ys.max(),ref_rows[matched].max())+1,missing]):continue
            ids=sorted(set(map(int,ref_ids[matched])))
            refmask=np.isin(axial,ids)
            band=refmask[max(0,ys.min()-gap):min(local.shape[0],ys.max()+gap+1)]
            refcols=np.flatnonzero(band.any(axis=0))
            if len(refcols)<max(2,math.ceil(.90*span)):continue

            bad=False
            for end,step in ((int(cols[0]),-1),(int(cols[-1]),1)):
                rows0=np.unique(ys[xs==end])
                own_ids=set(); target_ids=set()
                for t in range(1,contact+1):
                    xx=end+step*t
                    if not 0<=xx<local.shape[1]:break
                    own_ids.update(int(a) for a in eqp[max(0,rows0.min()-1):min(local.shape[0],rows0.max()+2),xx] if a)

                    oth=local[max(0,rows0.min()-1):min(local.shape[0],rows0.max()+2),xx]
                    if any(a and a!=i and a not in ids and a not in suppressed for a in oth) and xx not in refcols:
                        bad=True
                end_support=matched & (abs(xs-end)<=max(endgap,contact))
                if end_support.any():
                    rr=ref_rows[end_support]
                    for xx in range(end+step,end+step*(contact+endgap+1),step):
                        if 0<=xx<local.shape[1]:
                            target_ids.update(int(a) for a in eqp[max(0,rr.min()-1):min(local.shape[0],rr.max()+2),xx] if a)
                if own_ids-target_ids:bad=True
            if bad:continue
            score=(cov,axial_cov,-float(np.mean(offsets[matched])),len(refcols))
            if best is None or score>best[0]:best=(score,ids,cov,axial_cov,offsets[matched],missing)
        if best is None:continue
        _,ids,cov,axial_cov,offsets,missing=best
        yy,xx=np.where(lab[y:y+bh,x:x+bw]==i)
        removed[yy+y,xx+x]=255
        suppressed.add(i);survivors.update(ids)
        audit.append(dict(component=i,reference_component=ids[0],reference_components=ids,
                          bbox=[x,y,x+bw-1,y+bh-1],axis='horizontal' if axis==0 else 'vertical',
                          pixel_count=area,coverage=cov,axial_coverage=axial_cov,
                          max_distance_px=int(max(offsets)),mean_distance_px=float(np.mean(offsets)),
                          unmatched_axial_positions=int(len(missing)),
                          decision='suppressed_fully_shadowed_parallel_track',
                          pixels=np.column_stack((xx+x,yy+y)).astype(int).tolist()))
    return lines & cv2.bitwise_not(removed),removed,audit

def crossing_aware_components(lines, source, protection, excluded,
                              crossing_mode=CROSSING_MODE):

    h,w=lines.shape
    binary=(lines>0).astype(np.uint8)
    empty=np.zeros_like(lines)
    if crossing_mode!='pass-through':
        _,lab=cv2.connectedComponents(binary,connectivity=8)
        return lab,[],empty,[]

    support=odd(max(9,min(11,round(8*w/REFERENCE_WIDTH))))
    reach=int(CROSS_ARM_ACTUAL_PX)
    kx=cv2.getStructuringElement(cv2.MORPH_RECT,(support,1))
    ky=cv2.getStructuringElement(cv2.MORPH_RECT,(1,support))
    H=cv2.morphologyEx(binary,cv2.MORPH_OPEN,kx)
    V=cv2.morphologyEx(binary,cv2.MORPH_OPEN,ky)
    HC=cv2.morphologyEx(H,cv2.MORPH_CLOSE,np.ones((1,2*reach+1),np.uint8))
    VC=cv2.morphologyEx(V,cv2.MORPH_CLOSE,np.ones((2*reach+1,1),np.uint8))
    inter=HC&VC
    n,_,stats,_=cv2.connectedComponentsWithStats(inter,connectivity=8)

    dark=neutral_ink(source,180)>0
    cut=np.zeros_like(binary); candidates=[]; audit=[]
    blocked_mask=np.zeros_like(binary)
    if protection is not None:blocked_mask|=(protection>0).astype(np.uint8)
    if excluded is not None:blocked_mask|=(excluded>0).astype(np.uint8)
    maxband=max(5,min(12,round(6*w/REFERENCE_WIDTH)))

    def arm(mask,axis,band0,band1,lo,hi,side):

        z=mask if axis==0 else mask.T
        W=z.shape[1]
        if side<0:
            a=max(0,lo-reach-support); b=lo
        else:
            a=hi+1; b=min(W,hi+1+reach+support)
        if b<=a:return None
        best=None
        for v in range(band0,band1+1):
            for rr in runs(np.flatnonzero(z[v,a:b])+a):
                if len(rr)<support:continue
                u=int(rr[-1] if side<0 else rr[0])
                d=lo-u if side<0 else u-hi
                if d>reach:continue
                score=(d,-len(rr),abs(v-(band0+band1)/2),v)
                p=(u,v) if axis==0 else (v,u)
                if best is None or score<best[0]:best=(score,p)
        return None if best is None else best[1]

    def clear(p,q):
        x0,y0=min(p[0],q[0]),min(p[1],q[1]);x1,y1=max(p[0],q[0]),max(p[1],q[1])

        m=blocked_mask[y0:y1+1,x0:x1+1]
        return not np.any(m)

    for x,y,bw,bh,area in stats[1:]:
        x,y,bw,bh=map(int,(x,y,bw,bh));x1=x+bw-1;y1=y+bh-1
        if bw>maxband or bh>maxband:continue
        if min(x,y,w-1-x1,h-1-y1)<support+2:continue
        left=arm(H,0,y,y1,x,x1,-1);right=arm(H,0,y,y1,x,x1,1)
        top=arm(V,1,x,x1,y,y1,-1);bottom=arm(V,1,x,x1,y,y1,1)
        if any(p is None for p in (left,right,top,bottom)):continue
        if not (clear(left,right) and clear(top,bottom)):continue

        hl,hr=left[0],right[0];vt,vb=top[1],bottom[1]
        hs=float(np.mean(np.any(dark[y:y1+1,hl:hr+1],axis=0)))
        vs=float(np.mean(np.any(dark[vt:vb+1,x:x1+1],axis=1)))

        ho=float(np.mean(np.any(H[y:y1+1,hl:hr+1],axis=0)))
        vo=float(np.mean(np.any(V[vt:vb+1,x:x1+1],axis=1)))
        if max(ho,vo)<.82:continue

        pad=2 if w<3000 else 3
        corners=[dark[y-pad:y,x-pad:x],dark[y-pad:y,x1+1:x1+1+pad],
                 dark[y1+1:y1+1+pad,x-pad:x],dark[y1+1:y1+1+pad,x1+1:x1+1+pad]]

        hx=int((x+x1)//2);hy=int((y+y1)//2)
        def usual_band(z,u,center,extent):

            a=max(0,center-extent);b=min(z.shape[0],center+extent+1)
            rr=runs(np.flatnonzero(z[a:b,u])+a)
            if not rr:return None
            r=min(rr,key=lambda v:min(abs(v-center)))
            if min(abs(r-center))>2:return None
            return int(r[0]),int(r[-1])
        hb=[usual_band(H,left[0],left[1],maxband),usual_band(H,right[0],right[1],maxband)]
        vbds=[usual_band(V.T,top[1],top[0],maxband),usual_band(V.T,bottom[1],bottom[0],maxband)]
        if all(v is not None for v in hb+vbds):

            yy0=min(v[0] for v in hb); yy1=max(v[1] for v in hb)
            xx0=min(v[0] for v in vbds); xx1=max(v[1] for v in vbds)
            if min(xx0,yy0)>=pad and xx1+pad<w and yy1+pad<h:
                corners += [dark[yy0-pad:yy0,xx0-pad:xx0],dark[yy0-pad:yy0,xx1+1:xx1+1+pad],
                            dark[yy1+1:yy1+1+pad,xx0-pad:xx0],dark[yy1+1:yy1+1+pad,xx1+1:xx1+1+pad]]
        counts=[sum(a.size>0 and np.mean(a)>=.40 for a in corners[k:k+4]) for k in range(0,len(corners),4)]
        if max(counts)>=3:
            audit.append(dict(center=[hx,hy],decision='preserved_junction_dot_candidate'))
            continue

        horizontal=(hs,ho)>=(vs,vo)
        if horizontal and ho<.82:horizontal=False
        if not horizontal and vo<.82:horizontal=True

        seam=[]
        if horizontal:
            lo=max(0,x-2);hi=min(w-1,x1+2)
            for yy,away in ((y-1,-1),(y1+1,1)):
                cut[yy,lo:hi+1]|=binary[yy,lo:hi+1]
                seam.append((0,yy,lo,hi,away))
            cross_a,cross_b=top,bottom;through_a,through_b=left,right
        else:
            lo=max(0,y-2);hi=min(h-1,y1+2)
            for xx,away in ((x-1,-1),(x1+1,1)):
                cut[lo:hi+1,xx]|=binary[lo:hi+1,xx]
                seam.append((1,xx,lo,hi,away))
            cross_a,cross_b=left,right;through_a,through_b=top,bottom
        candidates.append(dict(center=[hx,hy],bbox=[x,y,x1,y1],
             interrupted_axis='vertical' if horizontal else 'horizontal',
             arm_a=list(cross_a),arm_b=list(cross_b),through_a=list(through_a),through_b=list(through_b),
             horizontal_source_coverage=hs,vertical_source_coverage=vs,
             convention='undotted four-arm pass-through',seams=seam))

    lateral=CROSS_LATERAL_ACTUAL_PX

    def opposing_support(z):
        above=np.zeros_like(z);below=np.zeros_like(z)
        for d in range(3,reach+1):
            above[d:] |= z[:-d]
            below[:-d] |= z[d:]
        side=np.ones((1,2*lateral+1),np.uint8)
        return cv2.dilate(above,side)&cv2.dilate(below,side)
    seeds=(H & opposing_support(V)) | (V & opposing_support(H.T).T)
    _,_,wide_stats,_=cv2.connectedComponentsWithStats(seeds,connectivity=8)
    def arm_options(mask,axis,u,v,side,band):
        z=mask if axis==0 else mask.T
        lo=max(0,u-reach-support);hi=min(z.shape[1],u+reach+support+1)
        opts=[]
        for r in range(max(0,v-band),min(z.shape[0],v+band+1)):

            a,b=(lo,max(lo,u-2)) if side<0 else (min(hi,u+3),hi)
            if b-a<support:continue
            for rr in runs(np.flatnonzero(z[r,a:b])+a):
                if len(rr)<support:continue
                t=int(rr[-1] if side<0 else rr[0])
                if abs(t-u)>reach:continue
                pt=(t,r) if axis==0 else (r,t)
                opts.append((pt,r,t,len(rr)))
        return opts
    def pair_at(mask,axis,u,v,band):
        left=arm_options(mask,axis,u,v,-1,band)
        right=arm_options(mask,axis,u,v,1,band)
        best=None
        for a in left:
            for b in right:
                if abs(a[1]-b[1])>lateral:continue
                if not clear(a[0],b[0]):continue
                score=(abs(a[1]-b[1]),abs(a[1]-v)+abs(b[1]-v),b[2]-a[2],-min(a[3],b[3]))
                if best is None or score<best[0]:best=(score,a,b)
        return None if best is None else best[1:]
    def coverage(mask,axis,a,b):
        z=mask if axis==0 else mask.T
        lo,hi=sorted((a[2],b[2]));v0,v1=sorted((a[1],b[1]))
        return float(np.mean(np.any(z[v0:v1+1,lo:hi+1]>0,axis=0)))
    def band_at(mask,axis,a,b,center):
        z=mask if axis==0 else mask.T
        lo=max(0,center-14);hi=min(z.shape[0],center+15)

        bands=[]
        for item in (a,b):
            r,t=item[1],item[2]
            rr=runs(np.flatnonzero(z[lo:hi,t])+lo)
            band=next((v for v in rr if v[0]<=r<=v[-1]),np.array([r]))
            bands.extend((int(band[0]),int(band[-1])))
        common=np.flatnonzero((z[lo:hi,a[2]]>0)&(z[lo:hi,b[2]]>0))+lo
        bands.extend(map(int,common))
        return min(bands),max(bands)
    for x,y,bw,bh,area in wide_stats[1:]:
        x,y,bw,bh=map(int,(x,y,bw,bh))

        x1=min(w,x+bw);y1=min(h,y+bh)
        ys=np.flatnonzero(np.any(H[y:y1,max(0,x-reach):min(w,x1+reach)]>0,axis=1))+y
        xs=np.flatnonzero(np.any(V[max(0,y-reach):min(h,y1+reach),x:x1]>0,axis=0))+x
        for yr in runs(ys):
            for xr in runs(xs):
                cx=int(np.median(xr));cy=int(np.median(yr))
                if not np.any(seeds[max(0,cy-3):cy+4,max(0,cx-3):cx+4]):continue
                if any(abs(cx-c['center'][0])<=6 and abs(cy-c['center'][1])<=6 for c in candidates):continue
                if min(cx,cy,w-1-cx,h-1-cy)<support+3:continue
                hp=pair_at(H,0,cx,cy,max(4,min(9,len(yr)+2)))
                vp=pair_at(V,1,cy,cx,max(4,min(9,len(xr)+2)))
                if hp is None or vp is None:continue
                a,b=hp;k,l=vp

                cx=int(round((k[1]+l[1])/2));cy=int(round((a[1]+b[1])/2))
                if not (a[2]<cx<b[2] and k[2]<cy<l[2]):continue
                if any(abs(cx-c['center'][0])<=6 and abs(cy-c['center'][1])<=6 for c in candidates):continue
                ho=coverage(H,0,a,b);vo=coverage(V,1,k,l)
                hs=coverage(dark,0,a,b);vs=coverage(dark,1,k,l)
                if max(ho,vo)<.82:continue

                if min(hs,vs)>=.94:continue
                if any(c['decision'].startswith('preserved_junction_dot') and abs(cx-c['center'][0])<=6 and abs(cy-c['center'][1])<=6 for c in audit):continue

                yy0,yy1=band_at(H,0,a,b,cy);xx0,xx1=band_at(V,1,k,l,cx)
                if min(xx0,yy0)<3 or xx1+3>=w or yy1+3>=h:continue

                def normal(z,axis,item):
                    z=z if axis==0 else z.T
                    rr=runs(np.flatnonzero(z[:,item[2]]))
                    r=next((r for r in rr if r[0]<=item[1]<=r[-1]),np.array([item[1]]))
                    return int(r[0]),int(r[-1])
                yh=[normal(H,0,t) for t in (a,b)];xv=[normal(V,1,t) for t in (k,l)]
                ya,yb=min(t[0] for t in yh),max(t[1] for t in yh)
                xa,xb=min(t[0] for t in xv),max(t[1] for t in xv)
                pad=2 if w<3000 else 3
                corners=[dark[ya-pad:ya,xa-pad:xa],dark[ya-pad:ya,xb+1:xb+1+pad],dark[yb+1:yb+1+pad,xa-pad:xa],dark[yb+1:yb+1+pad,xb+1:xb+1+pad]]
                if sum(t.size>0 and np.mean(t)>=.40 for t in corners)>=3:
                    audit.append(dict(center=[cx,cy],decision='preserved_junction_dot_candidate_relaxed'));continue
                horizontal=(hs,ho)>=(vs,vo)
                if horizontal and ho<.82:horizontal=False
                if not horizontal and vo<.82:horizontal=True
                if horizontal:
                    seam=[(0,yy0-1,max(0,xx0-2),min(w-1,xx1+2),-1),(0,yy1+1,max(0,xx0-2),min(w-1,xx1+2),1)]
                    cross_a,cross_b=k[0],l[0];through_a,through_b=a[0],b[0]
                else:
                    seam=[(1,xx0-1,max(0,yy0-2),min(h-1,yy1+2),-1),(1,xx1+1,max(0,yy0-2),min(h-1,yy1+2),1)]
                    cross_a,cross_b=a[0],b[0];through_a,through_b=k[0],l[0]

                if np.any(blocked_mask[yy0-1:yy1+2,xx0-1:xx1+2]):continue

                def outside(pt,axis,side):
                    v=pt[1] if axis==0 else pt[0]
                    lim=(yy0 if side<0 else yy1) if axis==0 else (xx0 if side<0 else xx1)
                    return v<lim-1 if side<0 else v>lim+1

                def outward(pt,axis,side):
                    q=list(pt);z=V if axis==0 else H
                    dim=1 if axis==0 else 0
                    for t in range(reach+1):
                        if not (0<=q[0]<w and 0<=q[1]<h) or not z[q[1],q[0]]:return None
                        if outside(q,axis,side):return q
                        q[dim]+=side
                    return None
                ca=outward(cross_a,0 if horizontal else 1,-1);cb=outward(cross_b,0 if horizontal else 1,1)
                if ca is None or cb is None:continue
                candidates.append(dict(center=[cx,cy],bbox=[xx0,yy0,xx1,yy1],
                    interrupted_axis='vertical' if horizontal else 'horizontal',
                    arm_a=ca,arm_b=cb,through_a=list(through_a),through_b=list(through_b),
                    horizontal_source_coverage=hs,vertical_source_coverage=vs,
                    convention='relaxed local four-arm pass-through',seams=seam))

    axial_min=max(9,support)
    axes=[cv2.morphologyEx(binary,cv2.MORPH_OPEN,np.ones((1,axial_min),np.uint8)),
          cv2.morphologyEx(binary,cv2.MORPH_OPEN,np.ones((axial_min,1),np.uint8))]
    for through_axis in (0,1):

        tr=axes[through_axis] if through_axis==0 else axes[through_axis].T
        ar=axes[1-through_axis] if through_axis==0 else axes[1-through_axis].T
        dk=dark if through_axis==0 else dark.T
        bm=blocked_mask if through_axis==0 else blocked_mask.T
        Hh,Ww=tr.shape
        core=cv2.erode(tr,np.ones((1,2*axial_min+1),np.uint8))

        run_cache={}
        def axial_runs(u):
            if u not in run_cache:
                run_cache[u]=[(int(r[0]),int(r[-1])) for r in runs(np.flatnonzero(ar[:,u])) if len(r)>=axial_min]
            return run_cache[u]
        def xy(u,v):return [int(u),int(v)] if through_axis==0 else [int(v),int(u)]

        ending=ar.copy();ending[:-1]&=(1-ar[1:]);ending[-1]=0
        starting=ar.copy();starting[1:]&=(1-ar[:-1]);starting[0]=0
        proposals={}
        for side,edge in ((1,ending),(-1,starting)):
            yy,xx=np.where(edge>0)
            for v,u in zip(yy.tolist(),xx.tolist()):
                if min(u,Ww-1-u)<axial_min+3:continue
                a,b=(v,min(Hh,v+reach+1)) if side==1 else (max(0,v-reach),v+1)
                if b<=a:continue

                hit=np.flatnonzero(np.any(core[a:b,max(0,u-lateral):min(Ww,u+lateral+1)]>0,axis=1))+a
                for hr in runs(hit):
                    cy=int(round(float(np.median(hr))))
                    if min(cy,Hh-1-cy)<axial_min+3:continue

                    poss=np.flatnonzero(core[cy,max(0,u-lateral):min(Ww,u+lateral+1)])+max(0,u-lateral)
                    if not len(poss):continue
                    cx=int(min(poss,key=lambda q:abs(int(q)-u)))
                    p=xy(cx,cy)
                    if any(abs(p[0]-c['center'][0])<=6 and abs(p[1]-c['center'][1])<=6 for c in candidates):continue
                    if any(c['decision'].startswith('preserved_junction_dot') and abs(p[0]-c['center'][0])<=6 and abs(p[1]-c['center'][1])<=6 for c in audit):continue
                    key=(cx,cy);proposals[key]=True

        extra=[]
        for cx,cy in sorted(proposals):
            tr_band=next((r for r in runs(np.flatnonzero(tr[:,cx])) if r[0]<=cy<=r[-1]),None)
            if tr_band is None:continue
            ya,yb=int(tr_band[0]),int(tr_band[-1])
            if yb-ya+1>max(12,2*maxband) or min(ya,Hh-1-yb)<3:continue
            top_opts=[];bottom_opts=[]
            for u in range(max(0,cx-lateral),min(Ww,cx+lateral+1)):
                for a,b in axial_runs(u):

                    if a<=ya-axial_min and b<=yb+1 and ya-b<=reach:
                        if min(b,ya-1)-a+1>=axial_min:
                            top_opts.append((u,a,b))
                    if b>=yb+axial_min and a>=ya-1 and a-yb<=reach:
                        if b-max(a,yb+1)+1>=axial_min:
                            bottom_opts.append((u,a,b))
            for top in top_opts:
                for bot in bottom_opts:
                    u0,a0,b0=top;u1,a1,b1=bot
                    if abs(u0-u1)>lateral or (u0==u1 and b0>=a1):continue

                    if b0>=ya-1 and a1<=yb+1 and u0==u1:continue
                    vt=min(b0,ya-2);vb=max(a1,yb+2)
                    if vt<a0 or vb>b1:continue
                    if max(cy-vt,vb-cy)>reach+2:continue
                    if not (core[cy,u0] and core[cy,u1]):continue

                    def run_band(z,v,u):
                        r=next((rr for rr in runs(np.flatnonzero(z[v])) if rr[0]<=u<=rr[-1]),None)
                        return None if r is None else (int(r[0]),int(r[-1]))
                    ub=run_band(ar,vt,u0);lb=run_band(ar,vb,u1)
                    if ub is None or lb is None:continue
                    xa,xb=min(ub[0],lb[0]),max(ub[1],lb[1])
                    if xb-xa+1>max(12,2*maxband) or min(xa,Ww-1-xb)<3:continue

                    arm_a=xy(u0,vt);arm_b=xy(u1,vb)
                    ta, tb=xy(xa-2,cy),xy(xb+2,cy)
                    if not tr[cy,xa-2] or not tr[cy,xb+2]:continue
                    if not (clear(arm_a,arm_b) and clear(ta,tb)):continue
                    if np.any(bm[ya-1:yb+2,xa-2:xb+3]):continue
                    pad=2 if w<3000 else 3
                    corners=[dk[ya-pad:ya,xa-pad:xa],dk[ya-pad:ya,xb+1:xb+1+pad],dk[yb+1:yb+1+pad,xa-pad:xa],dk[yb+1:yb+1+pad,xb+1:xb+1+pad]]
                    if sum(t.size>0 and np.mean(t)>=.40 for t in corners)>=3:continue

                    seams=[(through_axis,ya-1,xa-2,xb+2,-1),(through_axis,yb+1,xa-2,xb+2,1)]
                    center=xy(int(round((u0+u1)/2)),cy)
                    bb=[xa,ya,xb,yb] if through_axis==0 else [ya,xa,yb,xb]
                    record=dict(center=center,bbox=bb,interrupted_axis='vertical' if through_axis==0 else 'horizontal',
                        arm_a=arm_a,arm_b=arm_b,through_a=ta,through_b=tb,
                        horizontal_source_coverage=float(np.mean(tr[cy,xa-2:xb+3])) if through_axis==0 else float(np.mean(ar[vt:vb+1,u0])),
                        vertical_source_coverage=float(np.mean(ar[vt:vb+1,u0])) if through_axis==0 else float(np.mean(tr[cy,xa-2:xb+3])),
                        convention='endpoint-anchored four-arm pass-through',seams=seams)
                    score=(abs(u0-u1),abs(u0-cx)+abs(u1-cx),max(cy-vt,vb-cy),vb-vt,-min(b0-a0,b1-a1))
                    extra.append((score,record))
        for _,c in sorted(extra,key=lambda item:item[0]):
            if any(abs(c['center'][0]-z['center'][0])<=6 and abs(c['center'][1]-z['center'][1])<=6 for z in candidates):continue
            candidates.append(c)

    def label_with_seams(sites):
        cut=np.zeros_like(binary)
        for c in sites:
            for axis,v,lo,hi,away in c['seams']:
                z=cut if axis==0 else cut.T; b=binary if axis==0 else binary.T
                z[v,lo:hi+1]|=b[v,lo:hi+1]
        _,lab=cv2.connectedComponents(binary & (1-cut),connectivity=8)
        for c in sites:
            for axis,v,lo,hi,away in c['seams']:
                z=lab if axis==0 else lab.T; m=cut if axis==0 else cut.T
                for u in range(lo,hi+1):
                    if not m[v,u] or z[v,u]:continue
                    vals=[int(z[v+away,k]) for k in (u,u-1,u+1)
                          if 0<=k<z.shape[1] and z[v+away,k]>0]
                    if vals:z[v,u]=vals[0]
        rest=(binary>0)&(lab==0)
        if np.any(rest):
            _,extra=cv2.connectedComponents(rest.astype(np.uint8),connectivity=8)
            lab[rest]=extra[rest]+int(lab.max())
        assert np.array_equal(lab>0,binary>0)
        return lab,cut

    witness_keys=('arm_a','arm_b','through_a','through_b')
    def witness_ids(z,c):
        return tuple(int(z[c[key][1],c[key][0]]) for key in witness_keys)
    def separated(ids):
        a,b,k,l=ids
        return all(ids) and a not in (k,l) and b not in (k,l)
    def repair_seam(site, sites, original_lab):
        old_ids=witness_ids(original_lab,site)
        if not all(old_ids):return None
        old_valid=[c for c in sites if c is not site and separated(witness_ids(original_lab,c))]
        original_seams=site['seams'][:]
        for extra in (2,4,6,8,10,12):
            widened=[];safe=True
            for axis,v,lo,hi,away in original_seams:
                z=binary if axis==0 else binary.T
                bmask=blocked_mask if axis==0 else blocked_mask.T
                center=site['center'][axis]
                low=max(0,lo-extra);high=min(z.shape[1]-1,hi+extra)

                for other in sites:
                    if other is site:continue
                    oc=other['center'][axis];ov=other['center'][1-axis]
                    if abs(ov-v)>reach:continue
                    if oc<center:low=max(low,(oc+center)//2+1)
                    elif oc>center:high=min(high,(oc+center-1)//2)
                if low>lo or high<hi or np.any(bmask[v,low:high+1]&z[v,low:high+1]):
                    safe=False;break

                old=original_lab if axis==0 else original_lab.T
                added=np.r_[old[v,low:lo],old[v,hi+1:high+1]]
                if any(i not in (0,)+old_ids for i in np.unique(added)):
                    safe=False;break
                widened.append((axis,v,low,high,away))
            if not safe or widened==original_seams:continue
            trial=dict(site,seams=widened)
            trial_sites=[trial if c is site else c for c in sites]
            trial_lab,trial_cut=label_with_seams(trial_sites)
            if not separated(witness_ids(trial_lab,trial)):continue
            if any(not separated(witness_ids(trial_lab,c)) for c in old_valid):continue

            site['seams']=widened
            site['seam_repair_extra_px']=extra
            site['initial_seams']=original_seams
            site['seam_repair']='expanded lateral bypass cut; four witnesses verified'
            return trial_lab,trial_cut
        return None
    active=candidates[:]
    while True:
        lab,cut=label_with_seams(active)

        for c in active:
            if not separated(witness_ids(lab,c)):
                fixed=repair_seam(c,active,lab)
                if fixed is not None:lab,cut=fixed
        accepted=[]; rejected=[]
        for c in active:
            a,b,k,l=witness_ids(lab,c)
            c.update(arm_label_a=a,arm_label_b=b,through_label_a=k,through_label_b=l)
            if not separated((a,b,k,l)):
                c['decision']='unresolved_existing_contact';rejected.append(c)
            else:accepted.append(c)
        if not rejected:break
        audit.extend(rejected);active=accepted
    for c in accepted:c['decision']='pass_through'
    audit.extend(accepted)
    return lab,accepted,(cut*255).astype(np.uint8),audit

def local_crossing_links(crossings, label_to_component, components, protection):

    links=[]
    for c in crossings:
        a,b,k,l=[label_to_component[c[key]] for key in ('arm_label_a','arm_label_b','through_label_a','through_label_b')]
        def nearest_endpoint(i,p):

            ends=components[i]['ends']
            if ends and min(math.dist(q,p) for q in ends)<=8:
                return list(min(ends,key=lambda q:math.dist(q,p)))
            nodes=[q for path in components[i]['paths'] for q in path]
            return list(min(nodes,key=lambda q:math.dist(q,p))) if nodes else list(p)
        pa=nearest_endpoint(a,c['arm_a']);pb=nearest_endpoint(b,c['arm_b'])
        pk=nearest_endpoint(k,c['through_a']);pl=nearest_endpoint(l,c['through_b'])
        def add(kind,i,j,p,q,decision,reason):
            if i==j:return
            links.append(dict(kind=kind,component_a=i,component_b=j,point_a=list(p),point_b=list(q),
                 distance_px=round(math.dist(p,q),3),decision=decision,reason=reason,
                 provisional=protection is None))
        add('crossing_pass_through',a,b,pa,pb,'joined','REV27 local four-arm crossing: opposite-arm continuity')
        add('crossing_pass_through',k,l,pk,pl,'joined','REV27 transverse-axis continuity')
        for i,p in ((a,pa),(b,pb)):
            for j,q in ((k,pk),(l,pl)):
                add('crossing_transverse_review',i,j,p,q,'blocked','independent_crossing')
    return links

def parallel_overlap_links(components, width, protection, excluded, distance=PARALLEL_DISTANCE):

    maxsep=int(math.ceil(distance))-1
    if maxsep<1:return []
    buckets=defaultdict(list)
    for i,c in components.items():
        x0,y0,x1,y1=c['bbox']; bw,bh=x1-x0+1,y1-y0+1
        pixels=set(map(tuple,c['pixels'].tolist()))
        for axis in (0,1):
            span,thick=(bw,bh) if axis==0 else (bh,bw)
            if span<2 or (span<thick and span<=3):continue
            byrow=defaultdict(list)
            for x,y in c['pixels']:
                u,v=(int(x),int(y)) if axis==0 else (int(y),int(x))
                byrow[v].append(u)
            minrun=2 if span<=4 and span>=2*thick else 5
            for v,us in byrow.items():
                for rr in runs(np.array(sorted(set(us)),dtype=int)):
                    if len(rr)>=minrun:

                        if len(rr)<=30 and minrun>=5:

                            good=0
                            for u in (int(rr[len(rr)//4]),int(rr[len(rr)//2]),int(rr[3*len(rr)//4])):
                                t=1
                                for sign in (-1,1):
                                    for k in range(1,len(rr)+1):
                                        q=(u,v+sign*k) if axis==0 else (v+sign*k,u)
                                        if q not in pixels:break
                                        t+=1
                                if t<=max(1,len(rr)//2):good+=1
                            if good<2:continue
                        buckets[axis,v].append((i,int(rr[0]),int(rr[-1])))
    best={}
    for (axis,v),rails in sorted(buckets.items()):
        for r in range(v,v+maxsep+1):
            sep=r-v
            for i,a,b in rails:
                for j,c,d in buckets.get((axis,r),[]):
                    if i==j or (v==r and i>=j):continue
                    lo,hi=max(a,c),min(b,d);over=hi-lo+1
                    if over>0 and sep>0:
                        kind='parallel_overlap';u=(lo+hi)//2
                        p,q=([u,v],[u,r]) if axis==0 else ([v,u],[r,u])
                        sl=np.s_[v:r+1,lo:hi+1] if axis==0 else np.s_[lo:hi+1,v:r+1]
                        dist=sep; ratio=over/min(b-a+1,d-c+1)
                    elif over<=0 and sep<=ALIGNED_GAP_LATERAL:

                        u,z=(b,c) if b<c else (a,d)
                        dist=abs(z-u)
                        if not 0<dist<distance:continue
                        kind='aligned_gap_15px';over=0;ratio=0.
                        p,q=([u,v],[z,r]) if axis==0 else ([v,u],[r,z])
                        l,h=sorted((u,z))
                        sl=np.s_[v:r+1,l:h+1] if axis==0 else np.s_[l:h+1,v:r+1]
                    else:continue
                    blocked=('equipment_barrier' if protection is not None and np.any(protection[sl]) else
                             'annotation_exclusion' if excluded is not None and np.any(excluded[sl]) else '')
                    decision='blocked' if blocked else 'joined'
                    reason=blocked or ('fixed <15px geometric family grouping' if protection is not None else 'provisional fixed <15px family grouping; equipment protection missing')

                    e=dict(kind='parallel_overlap',component_a=i,component_b=j,point_a=p,point_b=q,
                           distance_px=float(dist),decision=decision,reason=reason,overlap_px=over,
                           overlap_ratio=round(ratio,3),short_rail_candidates=[],redundant_terminal_components=[],
                           distance_basis=('actual_image_perpendicular_stroke_pixels' if kind=='parallel_overlap' else 'actual_image_axial_gap_pixels'),
                           proximity_type=kind,provisional=protection is None)
                    key=tuple(sorted((i,j)))

                    score=(blocked=='equipment_barrier',decision=='joined',kind=='parallel_overlap',over,-dist)
                    if key not in best or score>best[key][0]:best[key]=(score,e)
    return [e for _,e in best.values()]

def parallel_redundant_components(links):

    return {i for e in links if e['decision']=='joined'
            for i in e.get('redundant_terminal_components',[])}

def topology_paths(cluster, links):

    adj=defaultdict(set); kinds={}
    def edge(a,b,kind):
        a,b=tuple(a),tuple(b)
        adj[a];adj[b]
        if a==b:return
        k=tuple(sorted((a,b)))
        adj[a].add(b);adj[b].add(a)
        if k not in kinds or kind=='observed':kinds[k]=kind
    for seg in cluster['segments']:
        if seg.get('redundant_parallel_track',False):continue
        pts=seg['points']
        if pts:adj[tuple(pts[0])]
        for a,b in zip(pts,pts[1:]):edge(a,b,'observed')
    for e in links:
        if e['kind']!='parallel_overlap' and e['decision']=='joined' and e['cluster_a']==cluster['cluster_id'] and e['cluster_b']==cluster['cluster_id']:
            edge(e['point_a'],e['point_b'],'inferred')
    visited=set();paths=[];nodes={p for p,ns in adj.items() if len(ns)!=2}
    def walk(a,b):
        pts=[a,b];k=tuple(sorted((a,b)));visited.add(k);types=[kinds[k]]
        while b not in nodes:
            opts=[q for q in sorted(adj[b]) if tuple(sorted((b,q))) not in visited]
            if not opts:break
            c=opts[0];k=tuple(sorted((b,c)));visited.add(k);types.append(kinds[k]);pts.append(c);b=c
        paths.append(dict(points=[list(p) for p in pts],edge_types=types,closed=pts[0]==pts[-1],start=list(pts[0]),end=list(pts[-1])))
    for a in sorted(nodes):
        if not adj[a]:paths.append(dict(points=[list(a)],edge_types=[],closed=False,start=list(a),end=list(a)))
        for b in sorted(adj[a]):
            if tuple(sorted((a,b))) not in visited:walk(a,b)
    for a in sorted(adj):
        for b in sorted(adj[a]):
            if tuple(sorted((a,b))) not in visited:walk(a,b)
    assert len(visited)==len(kinds)
    return paths,[list(p) for p in sorted(nodes) if len(adj[p])==1],[list(p) for p in sorted(nodes) if len(adj[p])>=3]

def trace_skeleton(binary):

    yy,xx=np.where(skeletonize(binary>0)); pixels=set(zip(xx.tolist(),yy.tolist()))
    adj={}
    for x,y in pixels:
        ns=[]
        for dx,dy in ((1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)):
            q=(x+dx,y+dy)
            if q not in pixels: continue
            if dx and dy and ((x+dx,y) in pixels or (x,y+dy) in pixels): continue
            ns.append(q)
        adj[(x,y)]=sorted(ns)
    nodes={p for p,ns in adj.items() if len(ns)!=2}
    visited=set(); paths=[]
    def edge(a,b): return tuple(sorted((a,b)))
    def walk(a,b):
        path=[a,b]; visited.add(edge(a,b)); prev,cur=a,b
        while cur not in nodes:
            choices=[q for q in adj[cur] if q!=prev and edge(cur,q) not in visited]
            if not choices: break
            nxt=choices[0]; visited.add(edge(cur,nxt)); path.append(nxt); prev,cur=cur,nxt
        return path
    for a in sorted(nodes):
        for b in adj[a]:
            if edge(a,b) not in visited: paths.append(walk(a,b))
    for a in sorted(pixels):
        for b in adj[a]:
            if edge(a,b) not in visited: paths.append(walk(a,b))
    for a in sorted(nodes):
        if not adj[a]: paths.append([a])
    return paths, sorted(p for p in nodes if len(adj[p])==1),sorted(p for p in nodes if len(adj[p])>=3)

def infer_connections(components, width, protection=None, annotation_mask=None,
                      crossing_mode=CROSSING_MODE, collinear_mode=COLLINEAR_MODE,
                      t_gap=T_GAP, cross_gap=CROSS_GAP, collinear_gap=COLLINEAR_GAP,
                      collinear_review_gap=COLLINEAR_REVIEW_GAP, crossing_exclusion=None):

    scale=width/REFERENCE_WIDTH
    tmax=max(1.,t_gap*scale); xmax=max(tmax,cross_gap*scale,CROSS_ARM_ACTUAL_PX)
    cmax=max(1.,collinear_gap*scale); align=max(1.5,2.5*scale)
    review_max=max(cmax,collinear_review_gap*scale)
    lateral=max(1.,COLLINEAR_LATERAL*scale)
    entries=[]; ends=[]; interiors=[]
    for i,c in components.items():
        endset=set(map(tuple,c['ends']))
        for path in c['paths']:
            a=np.asarray(path,dtype=float)
            if len(a)<2:continue
            arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(a,axis=0),axis=1))]
            for seq in (a,a[::-1]):
                p=tuple(map(int,seq[0]))
                if p not in endset:continue
                k=min(len(seq)-1,max(2,round(6*scale)))
                v=seq[0]-seq[k]; norm=np.linalg.norm(v)
                if norm>=max(1.,2*scale):ends.append((i,p,v/norm))
            span=max(2.,4*scale)
            for k,p in enumerate(a):
                if arc[k]<span or arc[-1]-arc[k]<span:continue
                lo=max(0,np.searchsorted(arc,arc[k]-span,side='right')-1)
                hi=min(len(a)-1,np.searchsorted(arc,arc[k]+span))
                v=a[hi]-a[lo]; norm=np.linalg.norm(v)
                if norm<1.:continue

                if norm/max(1e-6,arc[hi]-arc[lo])<.86:continue
                interiors.append((i,tuple(map(int,p)),v/norm))

    ends=list({(i,p):(i,p,u) for i,p,u in ends}.values())
    def exclusion(p, q, witnessed_crossing=False):

        x0, y0 = min(p[0], q[0]), min(p[1], q[1])
        x1, y1 = max(p[0], q[0]), max(p[1], q[1])
        corridor = np.zeros((y1-y0+1, x1-x0+1), np.uint8)
        cv2.line(corridor, (p[0]-x0,p[1]-y0), (q[0]-x0,q[1]-y0), 255, 1)
        n = max(2, int(math.ceil(math.dist(p,q)*3))+1)
        xy = np.rint(np.linspace(p,q,n)).astype(int)
        corridor[xy[:,1]-y0,xy[:,0]-x0] = 255
        for mask, reason in ((protection,'equipment_barrier'),
                             (crossing_exclusion if witnessed_crossing else annotation_mask,'annotation_exclusion')):
            if mask is not None and np.any((mask[y0:y1+1,x0:x1+1]>0)&(corridor>0)):
                return reason
        return ''
    links=[]
    def record(kind,a,b,p,q,decision,reason):
        witnessed=kind=='crossing_pass_through'
        barrier=exclusion(p,q,witnessed)
        if barrier:
            decision,reason='blocked',barrier
        elif decision=='joined' and protection is None:
            if witnessed:
                reason += '; provisional: equipment protection missing'
            else:
                decision,reason='review','equipment_data_missing; automatic joining disabled'
        links.append(dict(kind=kind,component_a=a,component_b=b,point_a=list(p),point_b=list(q),
                          distance_px=round(math.dist(p,q),3),decision=decision,reason=reason,provisional=protection is None))
        return links[-1]
    if not ends:return links

    candidates=[]
    if interiors:
        tree=cKDTree([p for _,p,_ in interiors])
        for ei,(i,p,u) in enumerate(ends):
            best={}
            for idx in tree.query_ball_point(p,xmax):
                j,q,v=interiors[idx]
                if i==j:continue
                d=np.asarray(q)-p; dist=float(np.linalg.norm(d))
                if dist<1e-6 or np.dot(d/dist,u)<.86 or abs(np.dot(u,v))>.35:continue

                if abs(float(u[0]*d[1]-u[1]*d[0]))>align:continue
                score=(dist,abs(float(np.dot(u,v))),q)
                if j not in best or score<best[j][0]:best[j]=(score,q,v,dist)
            for j,(_,q,v,dist) in best.items():candidates.append((ei,j,q,v,dist))

    def axis_tangent(u):
        k=int(np.argmax(np.abs(u)))
        if abs(u[k])>=.97:
            v=np.zeros(2);v[k]=np.sign(u[k]);return v
        return u
    itree=cKDTree([p for _,p,_ in interiors]) if interiors else None
    def transverse_hits(i,j,p,q):
        if itree is None:return []
        vec=np.asarray(q,dtype=float)-p; norm=float(np.linalg.norm(vec))
        if norm<=1:return []
        u=vec/norm;mid=(np.asarray(p)+q)/2
        best={}
        for idx in itree.query_ball_point(mid,norm/2+max(1.,scale)):
            k,r,v=interiors[idx]
            if k in (i,j) or abs(float(np.dot(u,v)))>.35:continue
            delta=np.asarray(r)-p;t=float(np.dot(delta,u))
            off=float(np.linalg.norm(delta-t*u))
            if not (0<t<norm) or off>max(1.,scale):continue
            score=(off,abs(t-norm/2),r)
            if k not in best or score<best[k][0]:best[k]=(score,r)
        return [(k,r) for k,(_,r) in sorted(best.items())]
    et=cKDTree([p for _,p,_ in ends]);options=[]
    for a,b in sorted(et.query_pairs(max(review_max,2*xmax))):
        i,p,u=ends[a];j,q,v=ends[b]
        if i==j:continue
        u,v=axis_tangent(u),axis_tangent(v)
        d=np.asarray(q)-p;dist=float(np.linalg.norm(d))
        if dist<1e-6:continue
        if np.dot(d/dist,u)<.86 or np.dot(-d/dist,v)<.86 or np.dot(u,v)>-.90:continue
        hits=transverse_hits(i,j,p,q)
        off=max(abs(float(u[0]*d[1]-u[1]*d[0])),abs(float(v[0]*d[1]-v[1]*d[0])))
        if off>(max(lateral,CROSS_LATERAL_ACTUAL_PX) if hits else lateral):continue
        if not hits and (np.dot(d/dist,u)<.94 or np.dot(-d/dist,v)<.94 or np.dot(u,v)>-.94):continue
        crossing_ok=bool(hits) and all(max(math.dist(p,r),math.dist(q,r))<=CROSS_ARM_ACTUAL_PX for _,r in hits)
        eligible=crossing_ok if hits else dist<=cmax
        if dist>review_max and not eligible:continue
        options.append((dist,a,b,hits,eligible))
    nearest={}
    def priority(option):
        dist,a,b,hits,eligible=option
        i,p,_=ends[a];j,q,_=ends[b]
        barrier=exclusion(p,q,bool(hits))
        return (bool(barrier), not eligible, not bool(hits),dist,a,b)
    ranked=sorted(options,key=priority)
    for dist,a,b,hits,eligible in ranked:
        nearest.setdefault(a,b);nearest.setdefault(b,a)
    reserved=set()

    for dist,a,b,hits,eligible in ranked:
        if nearest[a]!=b or nearest[b]!=a:continue
        i,p,_=ends[a];j,q,_=ends[b]
        reserved.update((a,b))
        barrier=exclusion(p,q,bool(hits))
        kind='crossing_pass_through' if hits else 'collinear_gap'
        if barrier:decision,reason='blocked',barrier
        elif not eligible:decision,reason='review','aligned endpoints but gap exceeds automatic threshold'
        elif collinear_mode!='join' or (hits and crossing_mode=='review'):
            decision,reason='review','aligned facing endpoints; review mode'
        else:decision,reason='joined','opposite aligned arms linked without merging transverse line; inferred' if hits else 'mutual facing collinear endpoints; inferred geometric continuation'
        continuation=record(kind,i,j,p,q,decision,reason)
        for k,r in hits:
            if crossing_mode=='join' and continuation['decision']=='joined':
                record('interrupted_crossing',i,k,p,r,'joined','explicit join mode; physical junction unverified')
                record('interrupted_crossing',j,k,q,r,'joined','explicit join mode; physical junction unverified')
            else:

                for arm,point in ((i,p),(j,q)):
                    if crossing_mode=='pass-through' and continuation['decision']=='joined':
                        links.append(dict(kind='crossing_transverse_review',component_a=arm,component_b=k,
                            point_a=list(point),point_b=list(r),distance_px=round(math.dist(point,r),3),
                            decision='blocked',reason='independent_crossing',provisional=protection is None))
                    else:
                        record('crossing_transverse_review',arm,k,point,r,'review','transverse pipe remains independent at interrupted crossing')

    by_end=defaultdict(list)
    for c in candidates:
        if c[0] not in reserved and c[-1]<=tmax:by_end[c[0]].append(c)
    for ei,choices in sorted(by_end.items()):
        i,p,u=ends[ei];choices.sort(key=lambda c:c[-1]);_,j,q,_,dist=choices[0]
        ambiguous=len(choices)>1 and choices[1][-1]-dist<=max(1.,scale)
        barrier=exclusion(p,q)
        decision='blocked' if barrier else ('review' if ambiguous else 'joined')
        record('near_T',i,j,p,q,decision,barrier or ('competing targets' if ambiguous else 'outward endpoint faces perpendicular line interior'))
    return links

def grouped_components(components,links):
    parents={i:i for i in components}
    def root(i):
        while parents[i]!=i:
            parents[i]=parents[parents[i]];i=parents[i]
        return i

    forbidden=[(e['component_a'],e['component_b']) for e in links
               if e['decision']=='blocked' and e['reason'] in ('equipment_barrier','independent_crossing')]
    forbidden_cross=[(e['component_a'],e['component_b']) for e in links
               if e['decision']=='blocked' and e['reason']=='independent_crossing']

    for edge in sorted(links,key=lambda e:0 if e['kind']=='crossing_pass_through' else 1):
        if edge['decision']=='joined':
            a,b=root(edge['component_a']),root(edge['component_b'])
            if a==b:continue
            if any({root(i),root(j)}=={a,b} for i,j in forbidden):
                edge['decision']='blocked'
                edge['reason']=('independent_crossing' if any({root(i),root(j)}=={a,b} for i,j in forbidden_cross)
                                else 'indirect_equipment_barrier')
                continue
            parents[max(a,b)]=min(a,b)
    groups=defaultdict(list)
    for i in components:groups[root(i)].append(i)
    return sorted(groups.values(),key=lambda g:min(g))

def color_for(i):

    rgb=colorsys.hsv_to_rgb(((i-1)*.61803398875+.01)%1,.88 if i%2 else .72,.78 if i%3 else .91)
    return tuple(round(255*v) for v in rgb)

def write_csv(path,fields,rows):
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        wr=csv.DictWriter(f,fieldnames=fields);wr.writeheader();wr.writerows(rows)

def mask_from_inventory(path, width, height):

    data=json.loads(Path(path).read_text(encoding='utf-8-sig'))
    if data.get('image_size') != [width,height] or data.get('coordinate_system') != 'original_image_pixels_top_left':
        raise ValueError('Equipment JSON has incompatible image size or coordinate system')
    pad=float(data['padding_px'])
    if not math.isfinite(pad) or pad<0:raise ValueError('Invalid equipment padding')
    mask=np.zeros((height,width),np.uint8)
    detections=data['detections']
    if not isinstance(detections,list):raise ValueError('Invalid detections list')
    for d in detections:
        parts=d['mask_shapes']
        if not parts:raise ValueError('Equipment detection without mask shapes')
        for p in parts:
            if p['shape']=='circle':
                x,y=map(float,p['center']);r=float(p['radius'])
                if not all(map(math.isfinite,(x,y,r))) or r<=0:raise ValueError('Invalid circle')
                cv2.circle(mask,(round(x),round(y)),math.ceil(r+pad),255,-1)
            elif p['shape']=='rectangle':
                a,b,c,e=map(float,p['box'])
                if not all(map(math.isfinite,(a,b,c,e))) or c<=a or e<=b:raise ValueError('Invalid box')
                a=max(0,math.floor(a-pad));b=max(0,math.floor(b-pad))
                c=min(width-1,math.ceil(c+pad));e=min(height-1,math.ceil(e+pad))
                if a<=c and b<=e:cv2.rectangle(mask,(a,b),(c,e),255,-1)
            else:raise ValueError('Unknown equipment mask shape: '+str(p['shape']))
    return mask

def load_equipment_protection(image_path, width, height, equipment_mask=None, equipment_json=None,
                              review_without_equipment=False):

    image_path=Path(image_path)
    if equipment_mask is None:
        p=image_path.parent/'02_equipment_removal_mask.png'
        if p.is_file():equipment_mask=p
    if equipment_json is None:
        p=image_path.parent/'all_detected_elements.json'
        if p.is_file():equipment_json=p
    protect=None
    if equipment_mask is not None:
        protect=cv2.imdecode(np.fromfile(str(equipment_mask),np.uint8),cv2.IMREAD_GRAYSCALE)
        if protect is None or protect.shape!=(height,width):
            raise ValueError('Equipment mask must match input image dimensions')
        if not np.all((protect==0)|(protect==255)):
            raise ValueError('Equipment mask must be binary: white=equipment, black=background')
    if equipment_json is not None:
        reconstructed=mask_from_inventory(equipment_json,width,height)
        if protect is not None and not np.array_equal(protect,reconstructed):
            raise ValueError('Equipment mask and JSON disagree. Use files from the same equipment-removal run.')
        protect=reconstructed if protect is None else protect
    if protect is None and not review_without_equipment:
        raise FileNotFoundError('Equipment protection missing. Place 02_equipment_removal_mask.png or '
            'all_detected_elements.json beside the cleaned PFD, or specify --equipment-mask / --equipment-json. '
            'For detection without joining, use --review-without-equipment.')
    return protect,equipment_mask,equipment_json

def stream_diamond_mask(original, roi, protection=None):
    h,w=original.shape[:2]; scale=w/REFERENCE_WIDTH
    ink=neutral_ink(original,235)
    contours,hierarchy=cv2.findContours(ink,cv2.RETR_TREE,cv2.CHAIN_APPROX_SIMPLE)
    mask=np.zeros((h,w),np.uint8); candidates=[]
    if hierarchy is None:return mask,[]
    l,t,r,b=roi
    for i,c in enumerate(contours):
        if hierarchy[0,i,3]<0:continue
        x,y,bw,bh=cv2.boundingRect(c)
        if not (max(8,12*scale)<=bw<=48*scale and max(8,12*scale)<=bh<=48*scale and .70<=bw/bh<=1.43):continue
        if not (l<=x+bw/2<r and t<=y+bh/2<b):continue
        hull=cv2.convexHull(c)
        p=cv2.approxPolyDP(hull,.045*cv2.arcLength(hull,True),True).reshape(-1,2)
        if len(p)!=4:continue
        center=np.array([x+(bw-1)/2,y+(bh-1)/2]); q=(p-center)/np.array([bw/2,bh/2])
        axis=np.argmax(abs(q),axis=1)
        if not (np.all(np.max(abs(q),axis=1)>.72) and np.all(np.min(abs(q),axis=1)<.27) and len(set(axis*2+(q[np.arange(4),axis]>0)))==4):continue
        if not .30<cv2.contourArea(c)/(bw*bh)<.63:continue
        local=np.zeros((bh,bw),np.uint8);cv2.fillConvexPoly(local,p-[x,y],255)
        inner=cv2.erode(local,np.ones((3,3),np.uint8),iterations=max(1,round(2*scale)))
        ratio=np.count_nonzero((ink[y:y+bh,x:x+bw]>0)&(inner>0))/max(1,np.count_nonzero(inner))
        if not .025<=ratio<=.78:continue
        if protection is not None and np.any(protection[y:y+bh,x:x+bw][local>0]):continue
        candidates.append((bw*bh,p,center,ratio))
    tags=[]; pad=max(1,round(2.5*scale))

    for _,p,center,ratio in sorted(candidates,key=lambda z:-z[0]):
        if any(np.linalg.norm(center-np.asarray(t['center']))<=max(3,5*scale) for t in tags):continue
        cv2.fillConvexPoly(mask,p,255)
        tags.append(dict(center=center.tolist(),polygon=p.tolist(),interior_ink_fraction=round(float(ratio),3),classification='numbered_diamond_geometry_candidate'))
    mask=cv2.dilate(mask,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*pad+1,2*pad+1)))

    anchor=max(4,round(7*scale))
    pipe_ink=neutral_ink(original,INK_THRESHOLD)
    for axis in (0,1):
        z=pipe_ink if axis==0 else pipe_ink.T; m=mask if axis==0 else mask.T
        for row in np.flatnonzero(np.any(m>0,axis=1)):
            for seg in runs(np.flatnonzero(z[row])):
                if len(seg)<2*anchor+1:continue
                for gap in runs(seg[m[row,seg]>0]):
                    if gap[0]-seg[0]<anchor or seg[-1]-gap[-1]<anchor:continue
                    if np.any(m[row,gap[0]-anchor:gap[0]]) or np.any(m[row,gap[-1]+1:gap[-1]+1+anchor]):continue
                    m[row,gap]=0
    return mask,tags

def matching_pre_signal_source(image_path, original, protect):

    folder=Path(image_path).parent
    p=folder/'03_PFD_without_elements.png'; q=folder/'05_observed_signal_mask.png'
    if protect is None or not p.is_file() or not q.is_file():return original.copy(),None
    pre=cv2.imdecode(np.fromfile(str(p),np.uint8),cv2.IMREAD_COLOR)
    sm=cv2.imdecode(np.fromfile(str(q),np.uint8),cv2.IMREAD_GRAYSCALE)
    if pre is None or sm is None or pre.shape!=original.shape or sm.shape!=original.shape[:2]:return original.copy(),None
    if not np.all((sm==0)|(sm==255)) or np.any(pre[protect>0]<245):return original.copy(),None
    expected=pre.copy();expected[sm>0]=255
    if not np.array_equal(expected,original):return original.copy(),None
    return pre,sm

def repair_anchored_source_runs(source, lines, hard, protection, signal_mask, threshold):

    h,w=lines.shape; scale=w/REFERENCE_WIDTH
    ink=neutral_ink(source,min(245,threshold));ink[hard>0]=0
    if protection is not None:ink[protection>0]=0
    seed=lines.copy(); added=np.zeros_like(lines); records=[]
    anchor=max(3,round(5*scale)); maxgap=max(3,round(50*scale)); sigmax=max(3,round(16*scale))
    for axis in (0,1):
        z=ink if axis==0 else ink.T; a=seed if axis==0 else seed.T
        out=added if axis==0 else added.T; sm=None if signal_mask is None else (signal_mask if axis==0 else signal_mask.T)
        for row in np.flatnonzero(np.count_nonzero(a,axis=1)>=2*anchor):
            for seg in runs(np.flatnonzero(z[row])):
                if len(seg)<2*anchor+1:continue
                for gap in runs(seg[a[row,seg]==0]):
                    first,last=int(gap[0]),int(gap[-1]); n=len(gap)
                    if n>maxgap or first-seg[0]<anchor or seg[-1]-last<anchor:continue
                    if not np.all(a[row,first-anchor:first]) or not np.all(a[row,last+1:last+1+anchor]):continue
                    removed=0 if sm is None else int(np.count_nonzero(sm[row,gap]))
                    if removed and (removed>sigmax or n>sigmax):continue
                    out[row,gap]=255
                    coords=([first,int(row)],[last,int(row)]) if axis==0 else ([int(row),first],[int(row),last])
                    records.append(dict(start=coords[0],end=coords[1],pixels=n,signal_mask_pixels=removed,reason='continuous source ink and two accepted anchors'))
    return lines|added,added,records

def run(image_path,out,region=PROCESS_REGION,threshold=INK_THRESHOLD,length=MIN_LINE_LENGTH,
        min_span=MIN_CLUSTER_SPAN,diagonal=False,equipment_mask=None,
        crossing_mode=CROSSING_MODE,collinear_mode=COLLINEAR_MODE,t_gap=T_GAP,
        cross_gap=CROSS_GAP,collinear_gap=COLLINEAR_GAP,
        collinear_review_gap=COLLINEAR_REVIEW_GAP,equipment_json=None,review_without_equipment=False,parallel_distance=PARALLEL_DISTANCE):

    if parallel_distance != PARALLEL_DISTANCE:
        print(f'REV27: ignoring legacy --parallel-distance {parallel_distance}; using {PARALLEL_DISTANCE:g} actual pixels.',flush=True)
    parallel_distance=PARALLEL_DISTANCE
    original=cv2.imdecode(np.fromfile(str(image_path),np.uint8),cv2.IMREAD_COLOR)
    if original is None: raise ValueError(f'Cannot read {image_path}')
    h,w=original.shape[:2]
    hsv=cv2.cvtColor(original,cv2.COLOR_BGR2HSV)
    saturated=((hsv[:,:,1]>100)&(hsv[:,:,2]>90)).astype(np.uint8)*255
    colored_tracks=directional(saturated,50*w/REFERENCE_WIDTH)
    if np.count_nonzero(colored_tracks)>.003*h*w:
        raise ValueError('Input appears to contain long colored overlays. Select the uncolored equipment-removed PFD, not 03_clustered_streamlines.png.')
    protect,equipment_mask,equipment_json=load_equipment_protection(image_path,w,h,equipment_mask,equipment_json,review_without_equipment)

    if protect is not None and np.any(original[protect>0]<245):
        raise ValueError('Protected pixels are not white in input PFD. Select the cleaned image and its own removal mask/JSON.')
    if protect is None:
        print('WARNING — REVIEW ONLY: no matching equipment mask or JSON found.\n'
              'Fixed <15px families and witnessed opposite-arm crossings will be grouped PROVISIONALLY; other inferred junctions will not be joined.\n'
              'Select the original equipment-removal run or provide --equipment-mask / --equipment-json.')
    else:
        print('Equipment protection loaded:',equipment_mask or equipment_json)
    out.mkdir(parents=True,exist_ok=True)
    provenance=dict(revision='REV27',script=str(Path(__file__).resolve()),
                    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    input_path=str(Path(image_path).resolve()),
                    input_sha256=hashlib.sha256(Path(image_path).read_bytes()).hexdigest(),
                    output_path=str(out.resolve()),run_started=datetime.now().isoformat(),
                    equipment_protection_available=protect is not None,
                    crossing_mode=crossing_mode,parallel_distance_actual_px=parallel_distance)
    (out/'run_provenance.json').write_text(json.dumps(provenance,indent=2),encoding='utf-8')
    print('REV27 script:',provenance['script'],'SHA256:',provenance['script_sha256'][:16],flush=True)
    work=original.copy()
    if protect is not None:work[protect>0]=255
    chosen_region=region if region is not None else auto_region(work)
    roi0=tuple(round(v*n) for v,n in zip(chosen_region,(w,h,w,h)))
    table_mask,table_boxes=grid_exclusion(work,roi0)
    frame_mask=border_exclusion(work,roi0)
    diamond_mask,diamond_tags=stream_diamond_mask(work,roi0,protect)
    hard_exclusion=table_mask|frame_mask|diamond_mask
    pre_signal,matched_signal=matching_pre_signal_source(image_path,original,protect)
    source_for_repair=pre_signal.copy(); source_for_repair[hard_exclusion>0]=255
    work[hard_exclusion>0]=255
    save_image(out/'26_stream_number_diamonds.png',diamond_mask)
    save_image(out/'27_PFD_without_stream_numbers.png',work)
    (out/'stream_number_diamonds.json').write_text(json.dumps(diamond_tags,indent=2),encoding='utf-8')
    lines,labels,roi,uncertain,rejected=extract_lines(work,chosen_region,threshold,length,min_span,diagonal)
    labels|=hard_exclusion
    lines,uncertain,recovered,short_audit=recover_short_streams(work,lines,labels,roi,uncertain,rejected,protect,threshold)
    lines,extra_stubs,extra_audit=recover_two_ended_stubs(work,lines,labels,roi,rejected,protect,threshold)
    lines,port_stubs,port_review,port_audit=recover_port_stubs(work,lines,labels,roi,protect,equipment_json,hard_exclusion,threshold)
    lines,micro_paths,micro_audit=recover_connected_micro_paths(work,lines,labels,roi,protect,equipment_json,hard_exclusion,threshold)
    save_image(out/'25_connected_micro_paths.png',micro_paths)
    (out/'connected_micro_paths.json').write_text(json.dumps(micro_audit,indent=2),encoding='utf-8')
    uncertain|=port_review;uncertain[lines>0]=0

    labels[port_stubs>0]=0
    save_image(out/'23_port_stubs_recovered.png',port_stubs)
    save_image(out/'24_port_stubs_review.png',port_review)
    (out/'port_stub_recovery.json').write_text(json.dumps(port_audit,indent=2),encoding='utf-8')
    save_image(out/'22_two_ended_stubs.png',extra_stubs)
    (out/'two_ended_stubs.json').write_text(json.dumps(extra_audit,indent=2),encoding='utf-8')
    lines,restored,rail_audit=consolidate_stroke_support(work,lines,labels,protect)
    lines[hard_exclusion>0]=0;uncertain[hard_exclusion>0]=0
    save_image(out/'15_excluded_internal_tables.png',table_mask)
    save_image(out/'16_restored_stroke_support.png',restored)
    save_image(out/'17_excluded_frame.png',frame_mask)
    (out/'stroke_consolidation.json').write_text(json.dumps(rail_audit,indent=2),encoding='utf-8')
    save_image(out/'13_recovered_short_streams_mask.png',recovered)
    recovery_overlay=original.copy(); recovery_overlay[cv2.dilate(recovered,np.ones((3,3),np.uint8))>0]=(0,150,0)
    save_image(out/'14_recovered_short_streams.png',recovery_overlay)
    write_csv(out/'short_stream_recovery.csv',['x1','y1','x2','y2','orientation','length_px','endpoint_a','endpoint_b','dark_fraction','decision','near_annotation','previously_rejected'],short_audit)
    if protect is not None:
        lines[protect>0]=0
        uncertain[protect>0]=0
        save_image(out/'12_protected_equipment_mask.png',protect)
    lines,anchored_pixels,anchored_audit=repair_anchored_source_runs(source_for_repair,lines,hard_exclusion,protect,matched_signal,threshold)
    labels[anchored_pixels>0]=0
    save_image(out/'28_restored_continuous_pipe_pixels.png',anchored_pixels)
    (out/'continuous_pipe_recovery.json').write_text(json.dumps(anchored_audit,indent=2),encoding='utf-8')

    work[anchored_pixels>0]=source_for_repair[anchored_pixels>0]
    lines,duplicate_mask,parallel_review,short_rail_support,duplicate_audit=suppress_duplicate_rails(work,lines,protect,labels)
    save_image(out/'21_consolidated_short_rails.png',short_rail_support)
    save_image(out/'19_suppressed_duplicate_rails.png',duplicate_mask)
    save_image(out/'20_parallel_streams_review.png',parallel_review)
    (out/'duplicate_rail_review.json').write_text(json.dumps(duplicate_audit,indent=2),encoding='utf-8')
    shadow_mask=np.zeros_like(lines); shadow_audit=[]
    save_image(out/'30_suppressed_shadow_tracks.png',shadow_mask)
    print('REV27: fixed horizontal/vertical family grouping, distance < 15 actual pixels; parallel and aligned gaps. Witnessed crossing arms <=30 actual pixels; pass-through priority.',flush=True)

    shadow_review=original.copy(); shadow_review[shadow_mask>0]=(0,0,255)
    save_image(out/'31_shadow_tracks_review.png',shadow_review)
    (out/'shadow_track_suppression.json').write_text(json.dumps(shadow_audit,indent=2),encoding='utf-8')
    lab,crossing_sites,crossing_seams,crossing_audit=crossing_aware_components(lines,work,protect,hard_exclusion,crossing_mode)
    save_image(out/'32_crossing_seams.png',crossing_seams)

    stats={}
    for i in np.unique(lab):
        if i==0:continue
        yy,xx=np.where(lab==i); x,y=int(xx.min()),int(yy.min())
        stats[int(i)]=(x,y,int(xx.max())-x+1,int(yy.max())-y+1,len(xx))
    order=sorted(stats,key=lambda i:(stats[i][1],stats[i][0])); components={}
    label_to_component={i:num for num,i in enumerate(order,1)}
    for num,i in enumerate(order,1):
        x,y,bw,bh,area=stats[i];local=lab[y:y+bh,x:x+bw]==i
        paths,ends,junctions=trace_skeleton(local)
        if max(bw,bh)<=max(4,round(12*w/REFERENCE_WIDTH)) and max(bw,bh)>=1.5*min(bw,bh):

            z=local if bw>=bh else local.T
            rr=[(len(r),v,r) for v in range(z.shape[0]) for r in runs(np.flatnonzero(z[v]))]
            if rr:
                ln,v,r=max(rr,key=lambda t:(t[0],-abs(t[1]-(z.shape[0]-1)/2)))
                if ln>=2 and ln>=z.shape[1]-1:
                    seq=[(int(u),v) if bw>=bh else (v,int(u)) for u in r]
                    paths=[seq];ends=[seq[0],seq[-1]];junctions=[]
        def pt(p):return [int(p[0]+x),int(p[1]+y)]
        yy,xx=np.where(local)
        components[num]=dict(bbox=[x,y,x+bw-1,y+bh-1],pixels=np.column_stack((xx+x,yy+y)).astype(np.int32),
             paths=[[pt(p) for p in path] for path in paths],ends=[pt(p) for p in ends],junctions=[pt(p) for p in junctions])
    parallel_links=parallel_overlap_links(components,w,protect,table_mask|frame_mask,parallel_distance)

    all_gap_links=infer_connections(components,w,protect,labels,crossing_mode,collinear_mode,t_gap,cross_gap,collinear_gap,collinear_review_gap,crossing_exclusion=table_mask|frame_mask)
    barriers=[e for e in all_gap_links if e['decision']=='blocked' and e['reason']=='equipment_barrier']
    redundant=parallel_redundant_components(parallel_links)
    active={i:c for i,c in components.items() if i not in redundant}
    gap_links=infer_connections(active,w,protect,labels,crossing_mode,collinear_mode,t_gap,cross_gap,collinear_gap,collinear_review_gap,crossing_exclusion=table_mask|frame_mask) if redundant else all_gap_links

    if redundant:
        gap_links += [e for e in barriers if e['component_a'] in redundant or e['component_b'] in redundant]
    local_links=local_crossing_links(crossing_sites,label_to_component,components,protect)

    strong_edges=[dict(e) for e in local_links]
    strong_edges += [dict(e) for e in parallel_links+gap_links
                     if e['decision']=='blocked' and e['reason']=='equipment_barrier']
    strong_groups=grouped_components(components,strong_edges)
    strong_owner={i:n for n,g in enumerate(strong_groups) for i in g}
    for e in gap_links:
        if (e['decision']=='blocked' and e['reason']=='independent_crossing'
                and strong_owner[e['component_a']]==strong_owner[e['component_b']]):
            e['decision']='review'
            e['reason']='weaker skeleton crossing conflicts with witnessed opposite-arm continuity'
    links=local_links+parallel_links+gap_links
    groups=grouped_components(components,links)
    print(f'REV27 local four-arm crossings: {len(crossing_sites)}; seam pixels retained: {np.count_nonzero(crossing_seams)}.',flush=True)
    print(f'REV27 fixed-distance grouping: {sum(e["decision"]=="joined" for e in parallel_links)} joined pairs; {len(groups)} final families.',flush=True)
    redundant=parallel_redundant_components(parallel_links)
    overlay=original.copy();only=np.full_like(original,255);review=original.copy();centerlines=np.full_like(original,255);owners=np.zeros((h,w),np.int32)
    cluster_list=[];segment_rows=[];point_rows=[];pixel_arrays={};mapping={}
    thickness=max(1,round(DISPLAY_THICKNESS*w/REFERENCE_WIDTH))
    for num,group in enumerate(groups,1):
        cid=f'S{num:03d}';rgb=color_for(num);bgr=rgb[::-1]
        members=[components[i] for i in group];pix=np.concatenate([c['pixels'] for c in members]);pixel_arrays[cid]=pix
        xx,yy=pix.T
        if np.any(owners[yy,xx]):raise AssertionError('Duplicate pixel ownership')
        owners[yy,xx]=num
        overlay[yy,xx]=bgr;only[yy,xx]=bgr
        x,y=map(int,pix.min(axis=0));x2,y2=map(int,pix.max(axis=0));segments=[];ends=[];junctions=[]
        for i,c in zip(group,members):
            mapping[i]=cid
            for pts in c['paths']:
                segid=f'{cid}_{len(segments)+1:03d}'
                ln=sum(math.dist(a,b) for a,b in zip(pts,pts[1:]))
                row=dict(cluster_id=cid,segment_id=segid,x1=pts[0][0],y1=pts[0][1],x2=pts[-1][0],y2=pts[-1][1],length_px=round(ln,3),point_count=len(pts))
                segment_rows.append(row);segments.append(dict(**row,points=pts,observed_component=i,redundant_parallel_track=i in redundant))
                xy=np.asarray(pts,dtype=np.int32)
                centerlines[xy[:,1],xy[:,0]]=bgr
            for kind,points in [('endpoint',c['ends']),('junction_candidate',c['junctions'])]:
                if i in redundant:continue
                (ends if kind=='endpoint' else junctions).extend(points)
                for px,py in points:
                    point_rows.append(dict(cluster_id=cid,type=kind,x=px,y=py))
                    cv2.circle(review,(px,py),4,(0,0,230) if kind=='endpoint' else (230,0,230),-1)
        cluster_list.append(dict(cluster_id=cid,color_rgb=rgb,bbox=[x,y,x2,y2],pixel_count=len(pix),segment_count=len(segments),total_length_px=round(sum(z['length_px'] for z in segments),3),endpoints=ends,junctions=junctions,segments=segments,pixels_npz_key=cid,observed_components=group))
    if protect is not None:
        overlay[protect>0]=255
        only[protect>0]=255
    link_rows=[];audit=overlay.copy()

    for c in crossing_sites:
        a,b,k,l=[mapping[label_to_component[c[key]]] for key in ('arm_label_a','arm_label_b','through_label_a','through_label_b')]
        c.update(arm_family_a=a,arm_family_b=b,through_family_a=k,through_family_b=l,
                 final_grouping_consistent=(a==b and k==l and a!=k))
    (out/'local_crossing_audit.json').write_text(json.dumps(crossing_audit,indent=2),encoding='utf-8')
    if any(not c['final_grouping_consistent'] for c in crossing_sites):
        print('WARNING: conflicting global crossing constraints; inspect local_crossing_audit.json',flush=True)
    for k,e in enumerate(links,1):
        e.update(connection_id=f'C{k:03d}',cluster_a=mapping[e['component_a']],cluster_b=mapping[e['component_b']])
        p,q=e['point_a'],e['point_b'];color={'joined':(0,160,0),'review':(0,140,255),'blocked':(0,0,220)}[e['decision']]

        if e['decision']!='blocked':cv2.line(audit,tuple(p),tuple(q),color,1)
        cv2.circle(audit,tuple(q),5,color,1)
        cv2.putText(audit,e['connection_id'],(q[0]+8,q[1]-7),0,.42,color,1,cv2.LINE_AA)
        if e['decision']=='joined' and e['kind']!='parallel_overlap':
            point_rows.append(dict(cluster_id=e['cluster_a'],type='inferred_contact',x=q[0],y=q[1]))
        link_rows.append({**{k:v for k,v in e.items() if k not in ('point_a','point_b')},'x1':p[0],'y1':p[1],'x2':q[0],'y2':q[1]})
    for c in cluster_list:
        c['inferred_connections']=[e['connection_id'] for e in links if e['decision']=='joined' and e['cluster_a']==c['cluster_id']]
    assert np.array_equal(owners>0,lines>0)
    np.save(out/'streamline_owner_labels.npy',owners)
    save_image(out/'18_unique_centerlines.png',centerlines)
    topology=[]
    for c in cluster_list:
        paths,terminals,branches=topology_paths(c,links)
        c['terminal_endpoints']=terminals;c['topology_junctions']=branches
        c['topology_paths']=paths
        topology.append(dict(cluster_id=c['cluster_id'],terminals=terminals,junctions=branches,paths=paths))
    (out/'streamline_topology.json').write_text(json.dumps(topology,indent=2),encoding='utf-8')

    audit[owners>0]=overlay[owners>0]
    save_image(out/'11_crossing_connection_review.png',audit)
    write_csv(out/'streamline_connections.csv',['connection_id','kind','component_a','component_b','cluster_a','cluster_b','x1','y1','x2','y2','distance_px','decision','reason','overlap_px','overlap_ratio','short_rail_candidates','redundant_terminal_components','distance_basis','proximity_type','provisional'],link_rows)
    (out/'parallel_overlap_connections.json').write_text(json.dumps(parallel_links,indent=2),encoding='utf-8')
    duplicate_overlay=original.copy()
    for i in redundant:
        px,py=components[i]['pixels'].T
        duplicate_overlay[py,px]=(0,130,255)
    save_image(out/'29_redundant_parallel_tracks.png',duplicate_overlay)
    (out/'streamline_connections.json').write_text(json.dumps(links,indent=2),encoding='utf-8')
    labeled=only.copy()
    for c in cluster_list:

        x,y=(c['endpoints'][0] if c['endpoints'] else c['bbox'][:2]); p=(min(w-65,x+5),max(15,y-7))
        cv2.putText(labeled,c['cluster_id'],p,cv2.FONT_HERSHEY_SIMPLEX,.39,(255,255,255),3,cv2.LINE_AA)
        cv2.putText(labeled,c['cluster_id'],p,cv2.FONT_HERSHEY_SIMPLEX,.39,tuple(c['color_rgb'][::-1]),1,cv2.LINE_AA)
    uncertain_overlay=original.copy(); uncertain_overlay[cv2.dilate(uncertain,np.ones((3,3),np.uint8))>0]=(0,130,255)
    for name,im in [('08_short_fragments_review.png',uncertain_overlay),('09_short_fragments_mask.png',uncertain),('10_rejected_annotation_strokes.png',rejected),('01_input_PFD.png',original),('02_streamline_mask.png',lines),('03_clustered_streamlines.png',overlay),('04_streamlines_only.png',only),('05_cluster_IDs.png',labeled),('06_junctions_endpoints.png',review),('07_suppressed_annotations.png',labels)]:save_image(out/name,im)
    write_csv(out/'streamline_segments.csv',['cluster_id','segment_id','x1','y1','x2','y2','length_px','point_count'],segment_rows)
    write_csv(out/'streamline_points.csv',['cluster_id','type','x','y'],point_rows)
    fields=['cluster_id','x1','y1','x2','y2','pixel_count','segment_count','total_length_px','color_rgb']
    write_csv(out/'streamline_clusters.csv',fields,[{**{k:c[k] for k in ('cluster_id','pixel_count','segment_count','total_length_px')},**dict(zip(('x1','y1','x2','y2'),c['bbox'])),'color_rgb':str(c['color_rgb'])} for c in cluster_list])
    np.savez_compressed(out/'streamline_pixels.npz',**pixel_arrays)
    result=dict(image=str(image_path),image_size=[w,h],coordinate_system='original_image_pixels_top_left',roi_pixels=roi,settings=dict(ink_threshold=threshold,label_threshold=235,automatic_roi=region is None,faint_line_minimum_at_2048=max(length,40),maximum_chroma=22,short_line_length_at_2048=SHORT_LINE_LENGTH,short_alignment_gap_at_2048=SHORT_NEIGHBOR_GAP,min_line_length_at_2048=length,min_cluster_span_at_2048=min_span,diagonal_45_degree=diagonal,connectivity=8,gap_bridging=False,proximity_clustering=True,crossing_mode=crossing_mode,collinear_mode=collinear_mode,t_gap_at_2048=t_gap,cross_gap_at_2048=cross_gap,collinear_gap_at_2048=collinear_gap,collinear_review_gap_at_2048=collinear_review_gap,collinear_lateral_at_2048=COLLINEAR_LATERAL,equipment_mask=str(equipment_mask) if equipment_mask is not None else None,equipment_json=str(equipment_json) if equipment_json is not None else None,equipment_protection_available=protect is not None,automatic_gap_joining=protect is not None,fixed_distance_family_grouping=True),observed_component_count=len(components),inferred_connection_count=sum(e['decision']=='joined' for e in links),connections=links,review_pixel_count=int(np.count_nonzero(uncertain)),cluster_count=len(cluster_list),segment_count=len(segment_rows),clusters=cluster_list,notes=['Direct contacts and accepted proximity links are grouped; physical connectivity is not verified.','Short fragments without corroborating geometry and long faint vertical strokes with multiple dark crossings are exported for review; residual annotations or missed lines remain possible.','Inferred links change cluster membership only, never observed pixels. Equipment barriers block direct and indirect inferred gap merges; without equipment data fixed-distance family associations and witnessed crossings are provisional; other inferred links stay in review. Detection errors or already connected visible paths may still affect physical stream identity.','Display thickness does not change exported coordinates.'])
    result['shadow_track_suppression']={'count':len(shadow_audit),'suppressed_pixels':int(np.count_nonzero(shadow_mask)), 'audit_file':'shadow_track_suppression.json','enabled':False, 'note':'REV21 retains shadow rails for fixed-distance family grouping.'}
    result['stream_number_diamonds']={'count':len(diamond_tags),'candidates':diamond_tags}
    result['continuous_pipe_recovery']={'matched_pre_signal_source':matched_signal is not None,'retained_pixels':int(np.count_nonzero((anchored_pixels>0)&(lines>0))),'candidates':anchored_audit}
    result['run_provenance']=provenance
    result['settings']['crossing_lateral_actual_px']=CROSS_LATERAL_ACTUAL_PX
    result['settings']['parallel_distance_at_2048']=parallel_distance
    result['settings']['crossing_arm_actual_px']=CROSS_ARM_ACTUAL_PX
    result['settings']['crossing_continuation_priority']=True
    result['local_crossings']={'accepted':len(crossing_sites),'consistent_final_families':sum(c['final_grouping_consistent'] for c in crossing_sites),'audit':crossing_audit,'seam_pixels_retained':int(np.count_nonzero(crossing_seams)),'convention':'Undotted four-arm intersections are assumed pass-through in pass-through mode; direction and physical connection require review.'}
    result['settings']['parallel_distance_actual_px']=parallel_distance
    result['settings']['parallel_distance_strict_less_than']=True
    result['settings']['parallel_distance_scaled']=False
    result['settings']['fixed_distance_family_grouping_provisional']=protect is None
    result['settings']['aligned_gap_lateral_actual_px']=ALIGNED_GAP_LATERAL
    result['parallel_overlap_processing']={'joined':sum(e['decision']=='joined' for e in parallel_links),'review':sum(e['decision']=='review' for e in parallel_links),'blocked':sum(e['decision']=='blocked' for e in parallel_links),'redundant_terminal_components':sorted(redundant),'distance_actual_px':parallel_distance,'strict_less_than':True,'note':'Close overlapping or aligned local strokes share one family by assumption. Accepted pixels retained; no artificial graph edge is added. Without equipment protection, family grouping is provisional.'}
    result['port_stub_recovery']={'added_pixels':int(np.count_nonzero((port_stubs>0)&(lines>0))), 'review_pixels':int(np.count_nonzero(port_review)), 'accepted_candidates':sum(a['decision']=='accepted' for a in port_audit), 'candidates':port_audit, 'minimum_length_at_2048':PORT_MIN_LENGTH}
    result['connected_micro_paths']={'added_pixels':int(np.count_nonzero((micro_paths>0)&(lines>0))), 'candidates':micro_audit}
    result['two_ended_stub_recovery']={'pixels':int(np.count_nonzero(extra_stubs)), 'candidates':extra_audit}
    result['settings']['underline_rejection'] = 'defer long candidates; restore only on actual endpoint contact with a verified continuous vertical seed'
    result['unique_stroke_processing']={'internal_table_boxes':table_boxes,'restored_source_pixels':int(np.count_nonzero(restored)),'duplicate_pixel_ownership':0,'rendering':'exact observed pixel ownership, no thick overlay','flow_direction':'unknown'}
    result['duplicate_rail_processing']={'suppressed_pixels':int(np.count_nonzero(duplicate_mask)),'review_pixels':int(np.count_nonzero(parallel_review)),'consolidated_source_pixels':int(np.count_nonzero(short_rail_support)),'candidates':duplicate_audit}
    result['short_stream_recovery']={'added_pixels':int(np.count_nonzero(recovered)), 'accepted_candidates':sum(a['decision']=='accepted' for a in short_audit), 'review_candidates':sum(a['decision']=='review' for a in short_audit), 'minimum_length_at_2048':MICRO_LINE_LENGTH}
    provenance.update(run_finished=datetime.now().isoformat(),local_crossings_accepted=len(crossing_sites),local_crossings_consistent=sum(c['final_grouping_consistent'] for c in crossing_sites),cluster_count=len(cluster_list))
    (out/'run_provenance.json').write_text(json.dumps(provenance,indent=2),encoding='utf-8')
    (out/'streamline_clusters.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(f'Clusters: {len(cluster_list)} | Skeleton segments: {len(segment_rows)} | RESULTS: {out}')
    return result

def find_matching_equipment(image_path, search_root):

    image_path = Path(image_path).resolve()
    search_root = Path(search_root)
    mask_name = '02_equipment_removal_mask.png'
    json_name = 'all_detected_elements.json'
    if not search_root.is_dir():
        return None, None
    original = cv2.imdecode(np.fromfile(str(image_path), np.uint8), cv2.IMREAD_COLOR)
    if original is None:
        raise ValueError(f'Cannot read {image_path}')
    matches = set()
    for name in ('03_PFD_without_elements.png', '06_PFD_without_elements_and_signals.png', 'page0061.png'):
        for candidate in search_root.rglob(name):
            folder = candidate.parent.resolve()
            if folder == image_path.parent or folder in matches:
                continue
            if not ((folder / mask_name).is_file() or (folder / json_name).is_file()):
                continue
            try:
                compare = cv2.imdecode(np.fromfile(str(candidate), np.uint8), cv2.IMREAD_COLOR)
            except OSError:
                continue
            if compare is not None and np.array_equal(original, compare):
                matches.add(folder)
    if len(matches) != 1:
        if matches:
            print('WARNING: multiple matching equipment runs. Specify the correct mask or JSON explicitly.')
            for folder in sorted(matches):
                print('  Candidate:', folder)
        return None, None
    folder = matches.pop()
    print('Matching equipment-removal run:', folder)
    mask, inventory = folder / mask_name, folder / json_name
    return (mask if mask.is_file() else None,
            inventory if inventory.is_file() else None)

def configured_image(image_arg=None):
    if image_arg is not None:
        image = Path(image_arg)
        if not image.is_absolute() and not image.is_file():
            image = INPUT_FOLDER / image
    elif PFD_FILENAME.strip():
        image = INPUT_FOLDER / PFD_FILENAME
    else:
        image = choose_image()
    image = image.resolve()
    if not image.is_file():
        raise FileNotFoundError(f'PFD image not found: {image}')
    return image

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--image',type=Path);p.add_argument('--output',type=Path)
    p.add_argument('--roi',nargs=4,type=float,default=PROCESS_REGION,metavar=('LEFT','TOP','RIGHT','BOTTOM'))
    p.add_argument('--threshold',type=int,default=INK_THRESHOLD);p.add_argument('--min-length',type=int,default=MIN_LINE_LENGTH);p.add_argument('--min-span',type=int,default=MIN_CLUSTER_SPAN)
    p.add_argument('--diagonal',action='store_true',help='Also extract 45-degree diagonal lines (unrecognized annotations may remain).')
    p.add_argument('--equipment-mask',type=Path,help='White=removed equipment; auto-load sibling 02_equipment_removal_mask.png when present.')
    p.add_argument('--equipment-json',type=Path,help='Removal inventory; auto-load sibling all_detected_elements.json when present.')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--review-without-equipment',dest='review_without_equipment',action='store_true',help='Allow provisional fixed-distance families and witnessed crossings without equipment data; other inferred joins remain review-only.')
    mode.add_argument('--require-equipment',dest='review_without_equipment',action='store_false',help='Stop if matching equipment data is missing.')
    p.set_defaults(review_without_equipment=REVIEW_IF_EQUIPMENT_MISSING)
    p.add_argument('--crossing-mode',choices=['join','pass-through','review'],default=CROSSING_MODE)
    p.add_argument('--collinear-mode',choices=['join','review'],default=COLLINEAR_MODE)
    p.add_argument('--t-gap',type=float,default=T_GAP);p.add_argument('--cross-gap',type=float,default=CROSS_GAP);p.add_argument('--collinear-gap',type=float,default=COLLINEAR_GAP)
    p.add_argument('--collinear-review-gap',type=float,default=COLLINEAR_REVIEW_GAP,help='Maximum gap considered for review; at least --collinear-gap.')
    p.add_argument('--parallel-distance',type=float,default=PARALLEL_DISTANCE,help='Legacy launcher argument accepted for compatibility; REV27 always uses the fixed PARALLEL_DISTANCE in actual input pixels.')
    a=p.parse_args(); image=configured_image(a.image)
    if not math.isfinite(a.parallel_distance) or a.parallel_distance<0:p.error('Invalid legacy parallel distance')
    print('Input PFD:', image)
    print('Configured input folder:', INPUT_FOLDER)
    if (AUTO_FIND_EQUIPMENT and a.equipment_mask is None and a.equipment_json is None
            and not (image.parent/'02_equipment_removal_mask.png').is_file()
            and not (image.parent/'all_detected_elements.json').is_file()):
        a.equipment_mask,a.equipment_json=find_matching_equipment(image,INPUT_FOLDER)
    if not (0<a.threshold<256 and a.min_length>=3 and a.min_span>=1):p.error('Invalid threshold or minimum size')
    if not (0<a.t_gap<=a.cross_gap and 0<a.collinear_gap<=a.collinear_review_gap and all(math.isfinite(v) for v in (a.t_gap,a.cross_gap,a.collinear_gap,a.collinear_review_gap))):p.error('Invalid gap tolerances')
    output_root = OUTPUT_FOLDER if INPUT_FOLDER.is_dir() else image.parent/'Streamline_Results'
    out=a.output or output_root/(image.stem+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    print('Output folder:', out.resolve())
    run(image,out,a.roi,a.threshold,a.min_length,a.min_span,a.diagonal,a.equipment_mask,a.crossing_mode,a.collinear_mode,a.t_gap,a.cross_gap,a.collinear_gap,a.collinear_review_gap,a.equipment_json,a.review_without_equipment,a.parallel_distance)

if __name__=='__main__':main()
