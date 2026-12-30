from pathlib import Path
from collections import Counter
import csv
import time
import cv2
import numpy as np

IMAGE_PATH = Path(r"C:\Users\User\Desktop\New folder (2)\input_PNG\2.jpg")
OUTPUT_DIR = None
SHOW_PREVIEW = True
AUTO_EXCLUDE_TABLES = True
SEARCH_REGION = (0.02, 0.07, 0.775, 0.79)
MAX_PROCESS_WIDTH = 3000
SIZE_MULTIPLIER = 1.0
SAVE_DIAGNOSTICS = True

BODY_MIN_SCORE = 0.76
MAX_CANDIDATES = 1500
DETECT_UNACTUATED_BOWTIES = True

NEW_MIN_PIPE = 0.82
NEW_MIN_EDGE = 0.70
NEW_MIN_CAP = 0.82
NEW_MIN_DIAGONAL = 0.82
NEW_MIN_BODY = 0.87

REVIEW_AMBIGUOUS = True

TYPES = {
    "solid_bowtie": (30, 70, 240),
    "open_bowtie": (0, 170, 215),
    "t_handle": (40, 180, 35),
    "dot_t_handle": (200, 55, 205),
    "center_dot": (255, 145, 30),
    "semicircle_actuator": (170, 80, 65),
}

REFERENCE_TYPES = {
    '88.png': ('solid_bowtie', 94),
    '87.png': ('open_bowtie', 117),
    '86(1).png': ('t_handle', 126),
    '89.png': ('dot_t_handle', 125),
    '90.png': ('center_dot', 101),
}

def read_image(path):
    data = np.fromfile(str(path), np.uint8)
    im = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if im is None:
        raise FileNotFoundError(str(path))
    if im.ndim == 2:
        return cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    if im.shape[2] == 4:
        alpha = im[:, :, 3:4].astype(np.float32) / 255
        im = np.uint8(im[:, :, :3] * alpha + 255 * (1-alpha))
    return im

def write_png(path, im):
    ok, buf = cv2.imencode('.png', im)
    if not ok:
        raise OSError(str(path))
    buf.tofile(str(path))

def binary_ink(gray):
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    _, bw = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return np.uint8(bw > 0)

def exclude_tables(ink):

    H, W = ink.shape
    allowed = np.full((H, W), 255, np.uint8)
    hline = cv2.morphologyEx(ink*255, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (max(45, int(.07*W)), 1)))
    _, _, stats, _ = cv2.connectedComponentsWithStats(hline, 8)
    lines = [(int(x),int(y),int(w)) for x,y,w,h,_ in stats[1:]
             if .11*W < w < .94*W and h < max(7, .01*H)]
    groups = []
    for x,y,w in sorted(lines, key=lambda a: -a[2]):
        grp = next((g for g in groups if abs(g['x']-x)<.012*W
                    and abs(g['end']-x-w)<.012*W), None)
        if grp is None:
            groups.append({'x':x, 'end':x+w, 'ys':[y]})
        else:
            grp['ys'].append(y)
    boxes = []
    for g in groups:
        ys = sorted(set(g['ys']))
        if len(ys)<8 or ys[-1]-ys[0] < .07*H:
            continue
        diffs=np.diff(ys)
        if np.median(diffs) > .085*H:
            continue
        x0=max(0,g['x']-5); x1=min(W,g['end']+5)
        y0=max(0,ys[0]-5); y1=min(H,ys[-1]+5)
        allowed[y0:y1,x0:x1]=0
        boxes.append((x0,y0,x1,y1))
    margin=max(3,round(min(W,H)*.006))
    allowed[:margin,:]=0; allowed[-margin:,:]=0
    allowed[:,:margin]=0; allowed[:,-margin:]=0
    return allowed,boxes

def point_ink(ink, x, y, radius=0):
    H,W=ink.shape
    x=int(round(x)); y=int(round(y))
    if x<0 or x>=W or y<0 or y>=H:
        return 0.
    if radius==0:
        return float(ink[y,x])
    part=ink[max(0,y-radius):min(H,y+radius+1),
             max(0,x-radius):min(W,x+radius+1)]
    return float(part.max()) if part.size else 0.

def triangle_fill(ink,c):

    x,y,hx,hy=(c[k] for k in ('x','y','hx','hy'))
    vals=[]
    if hx>=hy:
        for sgn in (-1,1):
            for u in (.42,.58,.73):
                for v in (-.23,0,.23):
                    vals.append(point_ink(ink,x+sgn*u*hx,y+v*hy))
    else:
        for sgn in (-1,1):
            for u in (.42,.58,.73):
                for v in (-.23,0,.23):
                    vals.append(point_ink(ink,x+v*hx,y+sgn*u*hy))
    return float(np.mean(vals)) if vals else 0.

def triangle_sides_filled(ink,c):

    x,y,hx,hy=(c[k] for k in ('x','y','hx','hy'))
    scores=[]
    for sign in (-1,1):
        values=[]
        for u in (.42,.55,.7):
            for v in (-.3,.3):
                if hx>=hy:
                    px=x+sign*u*hx; py=y+v*hy
                else:
                    px=x+v*hx; py=y+sign*u*hy
                values.append(point_ink(ink,px,py))
        scores.append(float(np.mean(values)))
    return min(scores)

def t_handle_score(ink,c,scale):

    x,y,hx,hy=(c[k] for k in ('x','y','hx','hy'))
    horizontal=hx>=hy
    short=hy if horizontal else hx
    long=hx if horizontal else hy
    start=max(2,round(short*.35))
    distances=range(max(5,round(short*.95)),max(7,round(short*2.8))+1)
    bar_half=max(3,round(long*.52))
    best=(0.,0,0)
    for sign in (-1,1):
        for off in distances:

            stem=[]
            for t in range(start,off+1):
                px=x if horizontal else x+sign*t
                py=y+sign*t if horizontal else y
                stem.append(point_ink(ink,px,py,1))
            if not stem:
                continue
            stem_score=float(np.mean(stem))

            cap=[]
            for u in range(-bar_half,bar_half+1):
                px=x+u if horizontal else x+sign*off
                py=y+sign*off if horizontal else y+u
                cap.append(point_ink(ink,px,py,1))
            cap_score=float(np.mean(cap))

            ext=[]
            for u in (-round(1.7*bar_half),round(1.7*bar_half)):
                px=x+u if horizontal else x+sign*off
                py=y+sign*off if horizontal else y+u
                ext.append(point_ink(ink,px,py,0))
            score=.46*stem_score+.54*cap_score-.09*float(np.mean(ext))
            if score>best[0]:
                best=(score,sign,off)
    return best

def bowtie_kernel(hx, hy):

    w, h = 2*hx+1, 2*hy+1
    k = np.zeros((h,w), np.float32)
    cen = (hx,hy)
    for end in [(0,0),(w-1,0),(0,h-1),(w-1,h-1)]:
        cv2.line(k, cen, end, 1., 1)
    if hx > hy:
        cv2.line(k, (0,0), (0,h-1), 1., 1)
        cv2.line(k, (w-1,0), (w-1,h-1), 1., 1)
    else:
        cv2.line(k, (0,0), (w-1,0), 1., 1)
        cv2.line(k, (0,h-1), (w-1,h-1), 1., 1)
    return k / max(float(k.sum()),1.)

def body_size_pairs(scale):

    hxs = sorted(set(max(3,round(v*scale)) for v in (5,6,7,8,9)))
    hys = sorted(set(max(2,round(v*scale)) for v in (3,4,5)))
    pairs = set()
    for a in hxs:
        for b in hys:
            if a > b:
                pairs.add((a,b))
                pairs.add((b,a))
    return sorted(pairs)

def body_candidates(ink, allowed, scale):

    H,W = ink.shape
    src = ink.astype(np.float32)
    best = np.zeros((H,W),np.float32)
    best_id = np.zeros((H,W),np.uint8)
    pairs = body_size_pairs(scale)
    for i,(hx,hy) in enumerate(pairs):
        k = bowtie_kernel(hx,hy)
        response = cv2.filter2D(src,cv2.CV_32F,k,
                                borderType=cv2.BORDER_CONSTANT)
        stronger = response > best
        best[stronger] = response[stronger]
        best_id[stronger] = i

    radius = max(9,round(8*scale))
    window = cv2.getStructuringElement(cv2.MORPH_RECT,
                                       (radius*2+1,radius*2+1))
    maxima = cv2.dilate(best, window)
    thresholded = np.uint8((best >= BODY_MIN_SCORE) &
                           (best >= maxima-0.00001) &
                           (allowed > 0))
    n,_,stats,centroids = cv2.connectedComponentsWithStats(thresholded, 8)
    cand = []
    for a in range(1,n):
        x = int(round(centroids[a][0]))
        y = int(round(centroids[a][1]))
        if not (0 <= x < W and 0 <= y < H):
            continue
        j = int(best_id[y,x])
        hx,hy = pairs[j]
        cand.append(dict(x=x,y=y,hx=hx,hy=hy,
                         body=float(best[y,x])))
    cand.sort(key=lambda c: -c['body'])
    return cand[:MAX_CANDIDATES], best

def legacy_pipe_score(ink, x, y, hx, hy, scale):

    H,W = ink.shape
    d = max(7,round(15*scale))
    scores=[]
    if hy >= hx:
        for direction in (-1,1):
            ys = np.arange(y+direction*(hy+1),
                           y+direction*(hy+d+1),direction)
            ys = ys[(ys>=0)&(ys<H)]
            if len(ys)<2: scores.append(0.); continue
            xs=np.clip(np.arange(x-1,x+2),0,W-1)
            score=float(np.max(ink[ys[:,None],xs[None,:]].mean(axis=0)))
            scores.append(score)
    else:
        for direction in (-1,1):
            xs = np.arange(x+direction*(hx+1),
                           x+direction*(hx+d+1),direction)
            xs=xs[(xs>=0)&(xs<W)]
            if len(xs)<2: scores.append(0.); continue
            ys=np.clip(np.arange(y-1,y+2),0,H-1)
            score=float(np.max(ink[ys[:,None],xs[None,:]].mean(axis=1)))
            scores.append(score)
    return min(scores), scores

def legacy_interior_score(ink, x, y, hx, hy):

    H,W=ink.shape
    samples=[]
    if hy >= hx:
        for direction in (-1,1):
            samples.extend([(x,y+direction*max(2,int(hy*.48))),
                            (x,y+direction*max(2,int(hy*.7)))])
    else:
        for direction in (-1,1):
            samples.extend([(x+direction*max(2,int(hx*.48)),y),
                            (x+direction*max(2,int(hx*.7)),y)])
    vals=[1-int(ink[py,px]) for px,py in samples
          if 0<=px<W and 0<=py<H]
    return float(np.mean(vals)) if vals else 0.

def legacy_make_arc_points(axis,side,off,rad):

    pts=[];weights=[]

    for theta in np.linspace(-np.pi/2,np.pi/2,13):
        outward=off+rad*np.cos(theta)
        tangent=rad*np.sin(theta)
        if axis == 'vertical':
            pts.append((side*outward,tangent))
        else:
            pts.append((tangent,side*outward))
        weights.append(1.)

    for tangent in np.linspace(-rad,rad,7):
        if axis=='vertical': pts.append((side*off,tangent))
        else:pts.append((tangent,side*off))
        weights.append(.9)

    for distance in np.linspace(1,off,8):
        if axis=='vertical':pts.append((side*distance,0))
        else:pts.append((0,side*distance))
        weights.append(.55)
    return np.asarray(pts,np.float32),np.asarray(weights,np.float32)

def legacy_actuator_score(distance_map, ink, c, scale):

    x,y=c['x'],c['y']
    H,W=ink.shape
    axis='vertical' if c['hy']>=c['hx'] else 'horizontal'
    radii=sorted(set(max(2,round(v*scale)) for v in (3,4,5,6)))
    offsets=sorted(set(max(4,round(v*scale)) for v in (7,9,11,13,15)))
    best_score=-1.
    best_info={}
    for side in (-1,1):
        for rad in radii:
            for off in offsets:
                pts,weights=legacy_make_arc_points(axis,side,off,rad)
                xy=np.rint(pts+np.array([x,y],np.float32)).astype(np.int32)
                if (xy[:,0].min()<0 or xy[:,0].max()>=W or
                    xy[:,1].min()<0 or xy[:,1].max()>=H):
                    continue
                dist=distance_map[xy[:,1],xy[:,0]]

                evidence=np.exp(-np.maximum(0.,dist-.4)**2/
                                (2*(.8*scale+.45)**2))
                contour=float(np.average(evidence,weights=weights))

                white_pts=[]
                for tangent in (-.36*rad,.36*rad):
                    outward=off+.4*rad
                    if axis=='vertical':
                        a,b=x+side*outward,y+tangent
                    else:
                        a,b=x+tangent,y+side*outward
                    a,b=round(a),round(b)
                    if 0<=a<W and 0<=b<H:
                        white_pts.append(1-int(ink[b,a]))
                whiteness=float(np.mean(white_pts)) if white_pts else 0.
                value=.88*contour+.12*whiteness
                if value>best_score:
                    best_score=value
                    best_info=dict(side=side,axis=axis,
                                   offset=off,radius=rad,
                                   arc=contour,open_space=whiteness)
    return best_score,best_info

def segment_coverage(ink, p0, p1, tolerance=0):

    x0,y0=map(int,p0)
    x1,y1=map(int,p1)
    n=max(abs(x1-x0),abs(y1-y0),1)+1
    xs=np.rint(np.linspace(x0,x1,n)).astype(int)
    ys=np.rint(np.linspace(y0,y1,n)).astype(int)
    H,W=ink.shape
    ok=(xs>=0)&(ys>=0)&(xs<W)&(ys<H)
    if not ok.any(): return 0.0
    xs=xs[ok]; ys=ys[ok]
    if tolerance:

        pooled=cv2.dilate(ink,np.ones((2*tolerance+1,2*tolerance+1),np.uint8))
        vals=pooled[ys,xs]
    else:
        vals=ink[ys,xs]
    return float(vals.mean())

def bowtie_strokes(ink, c):

    x,y,hx,hy=(int(c[q]) for q in ('x','y','hx','hy'))
    if hx >= hy:
        diagonals=[((x,y),(x-hx,y-hy)),((x,y),(x-hx,y+hy)),
                   ((x,y),(x+hx,y-hy)),((x,y),(x+hx,y+hy))]
        caps=[((x-hx,y-hy),(x-hx,y+hy)),
              ((x+hx,y-hy),(x+hx,y+hy))]
    else:
        diagonals=[((x,y),(x-hx,y-hy)),((x,y),(x+hx,y-hy)),
                   ((x,y),(x-hx,y+hy)),((x,y),(x+hx,y+hy))]
        caps=[((x-hx,y-hy),(x+hx,y-hy)),
              ((x-hx,y+hy),(x+hx,y+hy))]

    d=[segment_coverage(ink,a,b) for a,b in diagonals]
    e=[segment_coverage(ink,a,b) for a,b in caps]
    return float(np.mean(d)),float(min(d)),float(min(e)),d,e

def side_pipe_support(ink,c,scale):

    x,y,hx,hy=(int(c[q]) for q in ('x','y','hx','hy'))
    H,W=ink.shape
    d=max(18,round(26*scale))
    s=max(2,round(2*scale))
    out=[]
    for side in (-1,1):
        scores=[]
        for displacement in (-1,0,1):
            if hx>=hy:
                a=(x+side*(hx+s),y+displacement)
                b=(x+side*(hx+d),y+displacement)
            else:
                a=(x+displacement,y+side*(hy+s))
                b=(x+displacement,y+side*(hy+d))
            scores.append(segment_coverage(ink,a,b))
        out.append(max(scores))
    return out

def center_dot_evidence(ink,c):

    x,y=(int(c[q]) for q in ('x','y'))
    H,W=ink.shape

    coords=[(0,-2),(0,2),(-2,-1),(-2,1),(2,-1),(2,1),
            (-1,-2),(1,-2),(-1,2),(1,2)]
    vals=[point_ink(ink,x+dx,y+dy) for dx,dy in coords
          if 0<=x+dx<W and 0<=y+dy<H]
    return float(np.mean(vals)) if vals else 0.0

def nearby_ink_density(ink,c,scale):
    x,y=int(c['x']),int(c['y'])
    r=max(11,round(22*scale))
    crop=ink[max(0,y-r):y+r+1,max(0,x-r):x+r+1]
    return float(crop.mean()) if crop.size else 1.0

def geometric_symbol_candidates(ink,allowed,scale,body_proposals):

    proposals=[]
    for c in body_proposals:
        x,y=int(c['x']),int(c['y'])
        if allowed[y,x]==0 or c['body']<NEW_MIN_BODY:
            continue
        d_mean,d_min,cap_min,d_list,cap_list=bowtie_strokes(ink,c)
        if (d_mean<NEW_MIN_DIAGONAL or
            d_min<.72 or cap_min<NEW_MIN_CAP):
            continue
        pipes=side_pipe_support(ink,c,scale)
        pipe=min(pipes)

        if pipe<NEW_MIN_PIPE:
            continue
        density=nearby_ink_density(ink,c,scale)
        if density>.185:
            continue
        fill=triangle_fill(ink,c)
        both_fill=triangle_sides_filled(ink,c)
        dot=center_dot_evidence(ink,c)
        th,sign,offset=t_handle_score(ink,c,scale)

        if both_fill>=.88 and dot>=.67 and th<.78:
            cls='solid_bowtie'
        elif th>=.91 and dot>=.72:
            cls='dot_t_handle'
        elif th>=.91 and dot<.72:
            cls='t_handle'
        elif dot>=.82 and fill<.58 and th<.75:
            cls='center_dot'
        elif fill<.62 and th<.78:
            cls='open_bowtie'
        else:

            continue
        geom=.45*c['body']+.25*d_mean+.20*cap_min+.10*pipe
        if geom<.88:
            continue
        item=dict(c)
        item.update(cls=cls,score=geom,fill=fill,dot=dot,t=th,
                    arc=0.,pipe=pipe,side=sign,
                    cap_score=cap_min,diagonal_score=d_mean,
                    ref='analytic_bowtie',correlation=0.,
                    review=(th>.68 and cls=='open_bowtie') or
                           (cls in ('center_dot','dot_t_handle') and dot<.90))
        proposals.append(item)
    return proposals

def legacy_semicircle_hits(ink, allowed, scale, proposals=None):

    H,W=ink.shape
    if proposals is None:
        proposals,_=body_candidates(ink,allowed,scale)
    dist=cv2.distanceTransform(1-ink,cv2.DIST_L2,3)
    result=[]
    for c in proposals:
        x,y=c['x'],c['y']
        if (allowed[y,x]==0 or x<22*scale or x>=W-22*scale or
            y<22*scale or y>=H-22*scale):
            continue
        pipe,_=legacy_pipe_score(ink,x,y,c['hx'],c['hy'],scale)
        if pipe<.62:
            continue
        r=max(13,round(25*scale))
        patch=ink[max(0,y-r):min(H,y+r+1),max(0,x-r):min(W,x+r+1)]
        if patch.size and float(patch.mean())>.185:
            continue
        white=legacy_interior_score(ink,x,y,c['hx'],c['hy'])
        if white<.24:
            continue
        act,info=legacy_actuator_score(dist,ink,c,scale)
        if act<.88:
            continue
        score=.31*c['body']+.43*act+.16*pipe+.10*white
        if score<.77:
            continue
        c.update(cls='semicircle_actuator',score=score,fill=1-white,
                 dot=0.,t=0.,arc=act,pipe=pipe,side=info.get('side',0))
        result.append(c)
    return result

def nms(candidates,scale):
    result=[]
    for c in sorted(candidates,key=lambda t: (t['cls']=='semicircle_actuator',t['score']),reverse=True):
        if any(np.hypot(c['x']-v['x'],c['y']-v['y'])<max(6,round(8*scale))
               for v in result):
            continue
        result.append(c)
    return sorted(result,key=lambda c:(c['y'],c['x']))

def exclude_stream_diamonds(ink,allowed):

    contours,_=cv2.findContours(ink*255,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    H,W=ink.shape
    boxes=[]
    for cnt in contours:
        x,y,w,h=cv2.boundingRect(cnt)
        if not (12 <= w <= max(24,round(.025*W)) and
                12 <= h <= max(24,round(.025*W)) and
                .68 <= w/max(1,h) <= 1.5):
            continue
        per=cv2.arcLength(cnt,True)
        approx=cv2.approxPolyDP(cnt,.05*per,True)
        if len(approx)!=4:continue
        pts=approx.reshape(-1,2)

        if not all(np.any(np.abs(pts[:,q]-edge)<=3)
                   for q,edge in ((0,x),(0,x+w-1),(1,y),(1,y+h-1))):
            continue
        if cv2.contourArea(cnt)<.29*w*h:
            continue
        pad=3
        x0=max(0,x-pad);y0=max(0,y-pad)
        x1=min(W,x+w+pad);y1=min(H,y+h+pad)
        allowed[y0:y1,x0:x1]=0
        boxes.append((x0,y0,x1,y1))
    return boxes

def process(path):
    start=time.perf_counter()
    original=read_image(path)
    H0,W0=original.shape[:2]
    shrink=min(1.,MAX_PROCESS_WIDTH/W0) if MAX_PROCESS_WIDTH else 1.
    image=(cv2.resize(original,(round(W0*shrink),round(H0*shrink)),
                      interpolation=cv2.INTER_AREA) if shrink<1 else original)
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    H,W=gray.shape
    scale=W/2048.*SIZE_MULTIPLIER
    ink=binary_ink(gray)
    if AUTO_EXCLUDE_TABLES:
        allowed,boxes=exclude_tables(ink)
    else:
        allowed=np.full((H,W),255,np.uint8); boxes=[]
    if SEARCH_REGION:
        left,top,right,bottom=SEARCH_REGION
        area=np.zeros_like(allowed)
        area[max(0,round(H*top)):min(H,round(H*bottom)),
             max(0,round(W*left)):min(W,round(W*right))]=255
        allowed=cv2.bitwise_and(allowed,area)
    diamond_boxes=exclude_stream_diamonds(ink,allowed)
    proposals,_=body_candidates(ink,allowed,scale)
    found=[]
    if DETECT_UNACTUATED_BOWTIES:
        found.extend(geometric_symbol_candidates(ink,allowed,scale,proposals))
    found.extend(legacy_semicircle_hits(ink,allowed,scale,proposals))
    hits=nms(found,scale)
    verified=[q for q in hits if q['cls'] in ('semicircle_actuator','open_bowtie')]
    needs_review=[q for q in hits if q['cls'] not in ('semicircle_actuator','open_bowtie')]
    output=(Path(OUTPUT_DIR) if OUTPUT_DIR else path.parent/(path.stem+'_multi_valves'))
    output.mkdir(parents=True,exist_ok=True)
    overlay=original.copy()
    records=[]
    for i,c in enumerate(verified,1):
        x=round(c['x']/shrink); y=round(c['y']/shrink)
        radius=max(8,round((max(c['hx'],c['hy'])*2.0)/shrink))
        color=TYPES[c['cls']]
        cv2.circle(overlay,(x,y),radius,color,5,cv2.LINE_AA)
        cv2.putText(overlay,f'V{i}',(x+radius+2,max(12,y-3)),
                    cv2.FONT_HERSHEY_SIMPLEX,.43,color,1,cv2.LINE_AA)
        records.append(dict(id=f'V{i}',valve_type=c['cls'],center_x=x,
            center_y=y,radius=radius,orientation=('vertical' if c['hy']>=c['hx'] else 'horizontal'),
            score=round(c['score'],3),body_score=round(c['body'],3),
            fill_score=round(c['fill'],3),dot_score=round(c['dot'],3),
            t_score=round(c['t'],3),semicircle_score=round(c['arc'],3),
            pipe_score=round(c['pipe'],3),
            reference_image=c.get('ref','analytic_semicircle'),
            normalized_match=round(c.get('correlation',0.),3),
            review_recommended=('yes' if c['score']<.86 or c.get('review',False) else 'no')))
    fields=['id','valve_type','center_x','center_y','radius','orientation',
            'score','body_score','fill_score','dot_score','t_score','semicircle_score','pipe_score',
            'reference_image','normalized_match','review_recommended']
    with (output/'valves.csv').open('w',newline='',encoding='utf-8-sig') as f:
        wr=csv.DictWriter(f,fieldnames=fields); wr.writeheader(); wr.writerows(records)

    review_overlay=overlay.copy()
    review_records=[]
    for i,c in enumerate(needs_review,1):
        x=round(c['x']/shrink); y=round(c['y']/shrink)
        radius=max(8,round((max(c['hx'],c['hy'])*2.0)/shrink))
        cv2.circle(review_overlay,(x,y),radius,(0,140,255),5,cv2.LINE_AA)
        cv2.putText(review_overlay,'R'+str(i)+':'+c['cls'][:4],
                    (x+radius+2,max(12,y-3)),cv2.FONT_HERSHEY_SIMPLEX,
                    .43,(0,110,230),1,cv2.LINE_AA)
        review_records.append(dict(id='R'+str(i),proposed_class=c['cls'],
            center_x=x,center_y=y,radius=radius,score=round(c['score'],3),
            reason='Distinctive actuator or solid-body evidence needs verification'))
    with (output/'review_candidates.csv').open('w',newline='',encoding='utf-8-sig') as f:
        wr=csv.DictWriter(f,fieldnames=['id','proposed_class','center_x','center_y',
                                         'radius','score','reason'])
        wr.writeheader();wr.writerows(review_records)
    write_png(output/'review_candidates.png',review_overlay)

    legend=overlay.copy()
    for i,(name,color) in enumerate(TYPES.items()):
        cv2.circle(legend,(16,20+i*23),5,color,2)
        cv2.putText(legend,name,(30,25+i*23),cv2.FONT_HERSHEY_SIMPLEX,
                    .47,color,1,cv2.LINE_AA)
    write_png(output/'detected_valves.png',legend)
    if SAVE_DIAGNOSTICS:
        write_png(output/'search_mask.png',allowed)
        dbg=image.copy()
        for c in verified:
            cv2.circle(dbg,(c['x'],c['y']),3,(0,0,200),1)
        write_png(output/'candidate_centers.png',dbg)
    print('Image:',path.name,'| shape families:',len(REFERENCE_TYPES)+1,
          '| higher-priority candidates:',len(verified),'| review:',len(needs_review),'| excluded tables:',len(boxes), '| stream diamonds:',len(diamond_boxes))
    print('Higher-priority candidate families:',dict(Counter(v['cls'] for v in verified)))
    print('Seconds:',round(time.perf_counter()-start,2),'| Output:',output)
    if SHOW_PREVIEW:
        shown=legend
        if shown.shape[1]>1500:
            rat=1500/shown.shape[1]
            shown=cv2.resize(shown,(1500,round(shown.shape[0]*rat)))
        cv2.imshow('Multi-family valve candidates',shown)
        cv2.waitKey(0); cv2.destroyAllWindows()
    return verified

import shutil

IMAGE_PATH = Path(r"C:\Users\User\Desktop\New folder (2)\7.jpg")
REV13_SHOW_PREVIEW = True
REV13_OUTPUT_DIR = None
REV13_USE_FILLED = True
REV13_USE_OPEN = True
REV13_MIN_FILLED_NCC = 0.665
REV13_MIN_OPEN_SEED_NCC = 0.49
REV13_CROP_REVIEW = True

REV13_EXTRA_REGION = (0.15, 0.07, 0.72, 0.79)

def r13_template(hx, hy, filled):

    h, w = 2*hy+1, 2*hx+1
    tpl = np.zeros((h, w), np.uint8)
    if hx >= hy:
        polys = [np.array([(0,0),(0,h-1),(hx,hy)],np.int32),
                 np.array([(w-1,0),(w-1,h-1),(hx,hy)],np.int32)]
    else:
        polys = [np.array([(0,0),(w-1,0),(hx,hy)],np.int32),
                 np.array([(0,h-1),(w-1,h-1),(hx,hy)],np.int32)]
    for polygon in polys:
        if filled:
            cv2.fillConvexPoly(tpl,polygon,255)
        else:
            cv2.polylines(tpl,[polygon],True,255,1)
    return tpl

def r13_lobe_masks(hx,hy):

    yy,xx=np.mgrid[-hy:hy+1,-hx:hx+1]
    if hx>=hy:
        a=(xx<=-1)&(np.abs(yy) <= hy*(-xx)/max(hx,1)-.20)
        b=(xx>=1)&(np.abs(yy) <= hy*xx/max(hx,1)-.20)
    else:
        a=(yy<=-1)&(np.abs(xx) <= hx*(-yy)/max(hy,1)-.20)
        b=(yy>=1)&(np.abs(xx) <= hx*yy/max(hy,1)-.20)
    return a,b

def r13_lobe_fills(ink,q):
    x,y,hx,hy=[int(q[k]) for k in ('x','y','hx','hy')]
    if x-hx<0 or y-hy<0 or x+hx>=ink.shape[1] or y+hy>=ink.shape[0]:
        return 0.,0.
    crop=ink[y-hy:y+hy+1,x-hx:x+hx+1]
    aa,bb=r13_lobe_masks(hx,hy)
    if aa.sum()<3 or bb.sum()<3: return 0.,0.
    return float(crop[aa].mean()),float(crop[bb].mean())

def r13_nms(items,dist=9):
    output=[]
    for q in sorted(items,key=lambda o:-o.get('ncc',o.get('score',0))):
        if any(abs(q['x']-p['x'])<dist and abs(q['y']-p['y'])<dist
               and q.get('cls')==p.get('cls') for p in output):continue
        output.append(q)
    return output

def r13_find_filled(ink,allowed,scale):

    ys,xs=np.where(allowed>0)
    if not len(xs):return []
    x0=max(0,int(xs.min())-12);x1=min(ink.shape[1],int(xs.max())+13)
    y0=max(0,int(ys.min())-12);y1=min(ink.shape[0],int(ys.max())+13)
    image=(ink[y0:y1,x0:x1]*255).astype(np.uint8)
    candidates=[];sizes=set()
    for a in range(3,9):
        for b in range(3,10):
            if max(a,b)<=5 or a==b or max(a,b)/min(a,b)>2.4:continue
            hx=max(3,round(a*scale));hy=max(3,round(b*scale))
            if hx==hy:continue
            sizes.add((hx,hy))
    for hx,hy in sorted(sizes):
        tpl=r13_template(hx,hy,True)
        if tpl.std()<15:continue
        response=cv2.matchTemplate(image,tpl,cv2.TM_CCOEFF_NORMED)
        neighborhood=cv2.dilate(response,np.ones((9,9),np.uint8))
        yy,xx=np.where((response>=REV13_MIN_FILLED_NCC)&
                       (response>=neighborhood-1.e-5))
        if len(xx)>300:
            idx=np.argsort(response[yy,xx])[-300:];xx=xx[idx];yy=yy[idx]
        for u,v in zip(xx,yy):
            x=int(u+x0+hx);y=int(v+y0+hy)
            if not allowed[y,x]:continue
            q={'x':x,'y':y,'hx':hx,'hy':hy,'cls':'solid_bowtie',
               'ncc':float(response[v,u]),'source':'filled_geometry'}
            fa,fb=r13_lobe_fills(ink,q)
            if min(fa,fb)<.89 or abs(fa-fb)>.18:continue
            dm,dmin,cap,_,_=bowtie_strokes(ink,q)
            if dm<.64 or dmin<.51 or cap<.52:continue
            pipe=legacy_pipe_score(ink,x,y,hx,hy,scale)[1]
            if max(pipe)<.25 and q['ncc']<.80:continue
            q.update(lobe_a=fa,lobe_b=fb,geom=.60*q['ncc']+.40*min(dm,cap),
                     pipe=max(pipe),pipe_both=min(pipe))
            candidates.append(q)
    return r13_nms(candidates,dist=max(7,int(8*scale)))

def r13_seed_crop(ink,q):

    x,y,hx,hy=[int(q[k]) for k in ('x','y','hx','hy')]
    if x-hx<0 or y-hy<0 or x+hx>=ink.shape[1] or y+hy>=ink.shape[0]:
        return None
    raw=ink[y-hy:y+hy+1,x-hx:x+hx+1].copy()
    mask=np.ones_like(raw,dtype=np.uint8)

    if hx>=hy:mask[max(0,hy-1):hy+2,:]=0
    else:mask[:,max(0,hx-1):hx+2]=0
    a,b=r13_lobe_masks(hx,hy)

    cover=cv2.dilate(np.uint8(a|b),np.ones((3,3),np.uint8))
    mask &= cover
    return raw,mask,a,b

def r13_similarity(ink,q,seed):

    cropped=r13_seed_crop(ink,seed)
    if cropped is None:return 0.,0.
    raw,mask,_,_=cropped
    hx,hy=int(q['hx']),int(q['hy']);tw,th=2*hx+1,2*hy+1
    ref=cv2.resize(raw,(tw,th),interpolation=cv2.INTER_NEAREST)
    mm=cv2.resize(mask,(tw,th),interpolation=cv2.INTER_NEAREST)>0
    ma=mm.copy();mb=mm.copy()
    if hx>=hy:
        ma[:,hx:]=False;mb[:,:hx+1]=False
    else:
        ma[hy:,:]=False;mb[:hy+1,:]=False
    if ma.sum()<3 or mb.sum()<3:return 0.,0.
    H,W=ink.shape;best=0.;best_two=0.
    for dy in (-1,0,1):
        y0=q['y']-hy+dy
        if y0<0 or y0+th>H:continue
        for dx in (-1,0,1):
            x0=q['x']-hx+dx
            if x0<0 or x0+tw>W:continue
            patch=ink[y0:y0+th,x0:x0+tw]
            sa=1.-float(np.mean(patch[ma]!=ref[ma]))
            sb=1.-float(np.mean(patch[mb]!=ref[mb]))
            score=.3*max(sa,sb)+.7*min(sa,sb)
            if score>best:best=score;best_two=min(sa,sb)
    return best,best_two

def r13_choose_seeds(ink,locked,filled,scale):

    seedpool=[]
    for q in locked:
        qq=dict(q);qq['source']='locked';qq['ncc']=float(q['score']);qq['pipe_both']=float(q['pipe'])
        qq['geom']=float(q['body']);seedpool.append(qq)

    seedpool.extend(filled)
    selected=[]
    for cls in TYPES:
        for vertical in (True,False):
            options=[q for q in seedpool if q['cls']==cls and (q['hy']>q['hx'])==vertical]
            if not options:continue
            options.sort(key=lambda q:(q.get('source')=='locked',
                                       .45*q.get('ncc',0)+.25*q.get('geom',0)+
                                       .30*q.get('pipe_both',0)),reverse=True)
            top=options[0]

            if cls=='solid_bowtie' and top.get('source')!='locked':
                if min(top.get('lobe_a',0),top.get('lobe_b',0))<.91:continue
            if r13_seed_crop(ink,top) is not None:
                selected.append(top)
    return selected

def r13_open_seed_proposals(ink,allowed,seeds,scale):

    ys,xs=np.where(allowed>0)
    if not len(xs):return []
    x0,x1=max(0,int(xs.min())-16),min(ink.shape[1],int(xs.max())+17)
    y0,y1=max(0,int(ys.min())-16),min(ink.shape[0],int(ys.max())+17)
    scene=(ink[y0:y1,x0:x1]*255).astype(np.uint8)
    result=[]
    for i,seed in enumerate(seeds):
        if seed['cls']!='open_bowtie':continue
        patch=r13_seed_crop(ink,seed)
        if patch is None:continue
        orig=patch[0]*255
        seen=set()
        for factor in (.90,1.,1.10):
            hx=max(3,round(seed['hx']*factor));hy=max(3,round(seed['hy']*factor))
            if (hx,hy) in seen:continue
            seen.add((hx,hy))
            ref=cv2.resize(orig,(2*hx+1,2*hy+1),interpolation=cv2.INTER_NEAREST)
            if ref.std()<12:continue
            scores=cv2.matchTemplate(scene,ref,cv2.TM_CCOEFF_NORMED)
            peaks=cv2.dilate(scores,np.ones((9,9),np.uint8))
            yy,xx=np.where((scores>=REV13_MIN_OPEN_SEED_NCC)&(scores>=peaks-1.e-5))
            if len(xx)>150:
                idx=np.argsort(scores[yy,xx])[-150:];xx=xx[idx];yy=yy[idx]
            for u,v in zip(xx,yy):
                x=int(u+x0+hx);y=int(v+y0+hy)
                if allowed[y,x]:
                    result.append(dict(x=x,y=y,hx=hx,hy=hy,cls='open_bowtie',
                                       ncc=float(scores[v,u]),source='open_seed_search'))
    return r13_nms(result,dist=max(7,int(8*scale)))

def r13_verify(ink,locked,seeds,filled,open_candidates,scale):

    candidates=filled+open_candidates
    results=[]
    for q in candidates:
        x,y,hx,hy=[q[k] for k in ('x','y','hx','hy')]
        radius=max(14,round(18*scale))
        density=float(ink[max(0,y-radius):y+radius+1,max(0,x-radius):x+radius+1].mean())
        if density>.275:continue
        if any(np.hypot(x-v['x'],y-v['y'])<max(8,8*scale) for v in locked):continue
        dm,dmin,cap,_,_=bowtie_strokes(ink,q)
        fa,fb=r13_lobe_fills(ink,q)
        if q['cls']=='solid_bowtie':
            if min(fa,fb)<.86 or abs(fa-fb)>.2 or dmin<.48 or cap<.5:continue
        else:
            if dm<.65 or dmin<.5 or cap<.55 or min(fa,fb)>.92:continue
        pipe=legacy_pipe_score(ink,x,y,hx,hy,scale)[1]
        same=[s for s in seeds if s['cls']==q['cls'] and (s['hy']>s['hx'])==(hy>hx)]
        if not same:continue
        matches=[r13_similarity(ink,q,s) for s in same]
        sim,two=max(matches,key=lambda z:z[0])
        if sim<(.77 if q['cls']=='solid_bowtie' else .73) or two<.69:continue
        struct=.45*q['ncc']+.25*min(dmin,cap)+.30*min(fa,fb) if q['cls']=='solid_bowtie' else .5*q['ncc']+.5*min(dm,cap)
        score=.40*sim+.30*struct+.20*two+.10*max(pipe)
        strong=(score>=.78 and sim>=.81 and two>=.77 and
                (min(pipe)>.24 or (q['cls']=='solid_bowtie' and q['ncc']>.81)))

        if q['cls']=='solid_bowtie':
            strong=strong and q['ncc']>=.735 and min(fa,fb)>=.94

            if (q['ncc']>=.78 and sim>=.90 and two>=.87 and density<.24):
                strong=True
            if (q['ncc']>=.80 and sim>=.82 and two>=.78 and density<.20):
                strong=True
            if (sim>=.89 and score>=.82 and two>=.82 and density<.24):
                strong=True
        else:

            strong=strong and min(pipe)>.22
        results.append(dict(q,score=float(score),similarity=float(sim),
                            two_lobe=float(two),status='strong' if strong else 'review',
                            pipe=max(pipe),pipe_both=min(pipe),lobe_a=fa,lobe_b=fb))
    return r13_nms(results,dist=max(8,int(9*scale)))

def r13_export(original,folder,locked,new,ratio,seeds):
    baseline=read_image(folder/'detected_valves_base.png')
    combined=baseline.copy();review=baseline.copy();newimg=original.copy()
    cols=['id','valve_type','status','origin','center_x','center_y','score',
          'similarity','two_lobe','pipe_score','orientation']
    rows=[]
    for n,q in enumerate(new,1):
        x=round(q['x']/ratio);y=round(q['y']/ratio)
        rad=max(8,round((max(q['hx'],q['hy'])+5)/ratio))
        strong=q['status']=='strong';color=TYPES.get(q['cls'],(0,155,255)) if strong else (0,150,255)
        name=('N' if strong else 'R')+str(n)
        for im in ([combined,review,newimg] if strong else [review,newimg]):
            cv2.circle(im,(x,y),rad,color,5,cv2.LINE_AA)
        rows.append(dict(id=name,valve_type=q['cls'],status=q['status'],origin=q['source'],
                         center_x=x,center_y=y,score=round(q['score'],3),
                         similarity=round(q['similarity'],3),two_lobe=round(q['two_lobe'],3),
                         pipe_score=round(q['pipe'],3),
                         orientation='vertical' if q['hy']>q['hx'] else 'horizontal'))
    for name,im in [('detected_valves.png',combined),('all_candidates.png',review),
                    ('new_valves_only.png',newimg)]:write_png(folder/name,im)
    with (folder/'new_valves.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=cols);writer.writeheader();writer.writerows(rows)
    base_rows=[]
    for j,q in enumerate(locked,1):
        base_rows.append(dict(id='B'+str(j),valve_type=q['cls'],status='locked',origin='base',
                              center_x=round(q['x']/ratio),center_y=round(q['y']/ratio),
                              score=round(q['score'],3),similarity='',two_lobe='',pipe_score=q.get('pipe',''),
                              orientation='vertical' if q['hy']>q['hx'] else 'horizontal'))
    with (folder/'all_valves.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=cols);writer.writeheader();writer.writerows(base_rows+rows)
    gallery=original.copy()
    for i,s in enumerate(seeds,1):
        cx,cy=round(s['x']/ratio),round(s['y']/ratio)
        cv2.circle(gallery,(cx,cy),15,(0,160,0),2)
        cv2.putText(gallery,'S'+str(i),(cx+16,cy),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,160,0),1)
    write_png(folder/'seed_locations.png',gallery)
    cropdir=folder/'chosen_seed_crops';cropdir.mkdir(exist_ok=True)
    for i,s in enumerate(seeds,1):
        x,y=round(s['x']/ratio),round(s['y']/ratio)
        r=max(18,round(20/ratio))
        im=original[max(0,y-r):min(original.shape[0],y+r+1),
                    max(0,x-r):min(original.shape[1],x+r+1)]
        if im.size:write_png(cropdir/f'S{i:02d}_{s["cls"]}.png',im)

def rev13_main():
    started=time.perf_counter()
    original=read_image(IMAGE_PATH)
    H,W=original.shape[:2]
    ratio=min(1.,MAX_PROCESS_WIDTH/W) if MAX_PROCESS_WIDTH else 1.
    work=cv2.resize(original,(round(W*ratio),round(H*ratio)),
                    interpolation=cv2.INTER_AREA) if ratio<1 else original
    ink=binary_ink(cv2.cvtColor(work,cv2.COLOR_BGR2GRAY))
    if AUTO_EXCLUDE_TABLES:allowed,_=exclude_tables(ink)
    else:allowed=np.full(ink.shape,255,np.uint8)
    if SEARCH_REGION:
        l,t,r,b=SEARCH_REGION;roi=np.zeros_like(allowed)
        roi[max(0,round(t*ink.shape[0])):min(ink.shape[0],round(b*ink.shape[0])),
            max(0,round(l*ink.shape[1])):min(ink.shape[1],round(r*ink.shape[1]))]=255
        allowed=cv2.bitwise_and(allowed,roi)
    exclude_stream_diamonds(ink,allowed)
    if REV13_EXTRA_REGION:
        l,t,r,b=REV13_EXTRA_REGION;extra=np.zeros_like(allowed)
        extra[max(0,round(t*ink.shape[0])):min(ink.shape[0],round(b*ink.shape[0])),
              max(0,round(l*ink.shape[1])):min(ink.shape[1],round(r*ink.shape[1]))]=255
        extra_allowed=cv2.bitwise_and(allowed,extra)
    else:extra_allowed=allowed
    scale=work.shape[1]/2048.*SIZE_MULTIPLIER
    folder=(Path(REV13_OUTPUT_DIR) if REV13_OUTPUT_DIR else IMAGE_PATH.parent/(IMAGE_PATH.stem+'_REV13'))
    folder.mkdir(parents=True,exist_ok=True)
    global OUTPUT_DIR,SHOW_PREVIEW
    OUTPUT_DIR=folder;SHOW_PREVIEW=False

    locked=process(IMAGE_PATH)
    shutil.copyfile(folder/'detected_valves.png',folder/'detected_valves_base.png')
    shutil.copyfile(folder/'valves.csv',folder/'valves_base.csv')
    filled=r13_find_filled(ink,extra_allowed,scale) if REV13_USE_FILLED else []
    seeds=r13_choose_seeds(ink,locked,filled,scale)
    open_candidates=r13_open_seed_proposals(ink,extra_allowed,seeds,scale) if REV13_USE_OPEN else []
    new=r13_verify(ink,locked,seeds,filled,open_candidates,scale)

    followup=[]
    for vertical in (True,False):
        options=[q for q in new if q['status']=='strong' and
                 q['cls']=='open_bowtie' and (q['hy']>q['hx'])==vertical]
        options.sort(key=lambda q:-q['score'])
        if options:followup.append(options[0])
    second_candidates=r13_open_seed_proposals(ink,extra_allowed,followup,scale) if followup else []
    second_additions=r13_verify(ink,locked+new,seeds+followup,[],second_candidates,scale)
    new=r13_nms(new+second_additions,dist=max(8,int(9*scale)))
    r13_export(original,folder,locked,new,ratio,seeds+followup)
    print('REV13 | second pass candidates=',len(second_candidates),'| second pass new=',len(second_additions))
    print('REV13 | locked=',len(locked),'| filled proposals=',len(filled),
          '| open proposals=',len(open_candidates),'| seeds=',len(seeds),
          '| new strong=',sum(q['status']=='strong' for q in new),
          '| review=',sum(q['status']=='review' for q in new))
    print('Runtime',round(time.perf_counter()-started,2),'seconds | output:',folder)
    if REV13_SHOW_PREVIEW:
        im=read_image(folder/'all_candidates.png')
        k=min(1.,1500./im.shape[1]);im=cv2.resize(im,(round(im.shape[1]*k),round(im.shape[0]*k))) if k<1 else im
        cv2.imshow('REV13: locked detections + additional candidates',im)
        cv2.waitKey(0);cv2.destroyAllWindows()

    return locked, new, ratio

if __name__=='__main__':
    rev13_main()
