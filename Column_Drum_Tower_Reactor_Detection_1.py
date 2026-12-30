from __future__ import annotations
from pathlib import Path
from dataclasses import dataclass
import csv
import os
import re
import shutil
import cv2
import numpy as np

INPUT_DIR = Path(r"C:\Users\User\Desktop\New folder (2)")
PFD_FILENAME = "7.jpg"
OUTPUT_DIR = INPUT_DIR / "Unified_Column_Vessel_Tank_Results_V7"
USE_OCR = True
TESSERACT_EXE = None
SHOW_REVIEW = False
SAVE_DEBUG = False
INCLUDE_STORAGE_TANKS = True
TAG_GUIDED_PASS = False
TAG_COUNT_GUIDED_SEARCH = False
MAX_LOCAL_GEOMETRY_CROPS = 12
SAVE_V6_CROPS = False
SAVE_V6_AUDIT = True
MAX_V6_SIDE_TAG_OCR = 8
V6_GEOMETRY_VARIANTS = 2
V6_LOCAL_MIN_ASSOCIATION = .55

TAG_ROI_X_FRAC = .055
TAG_ROI_Y_FRAC = .095
SAVE_TAG_CROPS = False
SAVE_TAG_AUDIT = True
MAX_TAG_CROP_OCR = 8
TAG_MIN_GEOMETRY = .84
ANALYSIS_WIDTH = 2048
UPSCALE_SMALL = True

COLUMN_REGION = (0.015, 0.075, 0.78, 0.735)
PROCESS_REGION = (0.10, 0.078, 0.765, 0.752)

MIN_CAP_SCORE = .78
MIN_CURVE_GAIN = .10
REQUIRE_BOTH_CAPS = True
MIN_COLUMN_ASPECT = 2.35
MIN_COLUMN_REGIONS = 2
MIN_VESSEL_HEIGHT_FRAC = .055
MIN_POCKET_AREA_FRAC = .000024
MIN_MERGED_AREA_FRAC = .00014
ALLOW_STEPPED_TOWERS = True
MIN_DIAMETER_CHANGE = 1.20
MIN_SHOULDER_SUPPORT = .32
MIN_STEPPED_REGIONS = 3

MIN_HORIZONTAL_RATIO = 1.65
MIN_VERTICAL_RATIO = 1.22
MIN_CONTOUR_AREA = 290

POSITIVE_WORDS = {"DRUM","ORUM","SEPARATOR","ACCUMULATOR","KNOCKOUT","KNOCK-OUT",
    "K.O.","FLASH","RECEIVER","COALESCER","SURGE","VAPOR","VESSEL","SCRUBBER","SUMP"}
NEGATIVE_WORDS = {"TOWER","COLUMN","ABSORBER","STRIPPER","CONTACTOR","REACTOR",
    "GENERATOR","EXCHANGER","COOLER","HEATER","FILTER","SILO","TANK",
    "FURNACE","BOILER","STABILIZER"}

def read_image(path):
    data = np.fromfile(str(path), dtype=np.uint8)
    im = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if im is None:
        raise ValueError(f"Cannot decode {path}")
    return im

def save_image(path, im):
    ok, data = cv2.imencode(path.suffix or '.png', im)
    if not ok:
        raise IOError(f"Cannot save {path}")
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_bytes(data.tobytes())

def tower_preprocess(image):

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, bw = cv2.threshold(gray, 0, 255,
                          cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    return bw

def extract_big_closed_contours(binary):

    H, W = binary.shape
    left, top, right, bottom = COLUMN_REGION
    x0, y0, x1, y1 = (int(left*W), int(top*H),
                          int(right*W), int(bottom*H))

    cnts, hierarchy = cv2.findContours(
        binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE
    )
    if hierarchy is None:
        return []

    result = []
    for i, contour in enumerate(cnts):
        if hierarchy[0, i, 3] < 0:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        area = float(cv2.contourArea(contour))
        if not (x0 < x < x1 and y0 < y < y1):
            continue
        if not (max(12, int(W*.007)) < w < min(W*.09, H*.22)):
            continue
        if not (max(10, int(H*.009)) < h < H*.43):
            continue
        if area < max(80., W*H*MIN_POCKET_AREA_FRAC):
            continue
        if area / (w*h) < .40:
            continue
        result.append(dict(box=(x, y, x+w, y+h), area=area))
    return result

def combine_stacked_contours(pockets, image_size, relaxed=False):

    H, W = image_size
    N = len(pockets)
    roots = list(range(N))

    def get_root(i):
        while roots[i] != i:
            roots[i] = roots[roots[i]]
            i = roots[i]
        return i

    def link(i, j):
        ri, rj = get_root(i), get_root(j)
        if ri != rj:
            roots[rj] = ri

    for i in range(N):
        al, at, ar, ab = pockets[i]['box']
        aw = ar-al
        for j in range(i+1, N):
            bl, bt, br, bb = pockets[j]['box']
            bw = br-bl
            x_overlap = max(0, min(ar, br)-max(al, bl))
            x_agreement = x_overlap/max(aw, bw)
            center_difference = abs((al+ar)-(bl+br))/2
            y_gap = max(0, max(at, bt)-min(ab, bb))
            y_overlap = max(0, min(ab, bb)-max(at, bt))

            if (x_agreement > .72
                    and center_difference < .22*max(aw, bw)
                    and y_gap < max(12., .45*min(aw, bw))
                    and y_overlap < .35*min(ab-at, bb-bt)):
                link(i, j)

    groups = {}
    for i, p in enumerate(pockets):
        groups.setdefault(get_root(i), []).append(p)

    results = []
    for members in groups.values():
        l = min(p['box'][0] for p in members)
        t = min(p['box'][1] for p in members)
        r = max(p['box'][2] for p in members)
        b = max(p['box'][3] for p in members)
        width, height = r-l, b-t
        area = sum(p['area'] for p in members)
        aspect = height/max(1.,width)

        if (l < int(COLUMN_REGION[0]*W) or t < int(COLUMN_REGION[1]*H)
                or r > int(COLUMN_REGION[2]*W) or b > int(COLUMN_REGION[3]*H)):
            continue
        height_needed = max(32., H*MIN_VESSEL_HEIGHT_FRAC*.44) if relaxed else max(65., H*MIN_VESSEL_HEIGHT_FRAC)
        aspect_needed = 0.70 if relaxed else 2.0
        area_needed = max(180., H*W*MIN_MERGED_AREA_FRAC*.25) if relaxed else max(500., H*W*MIN_MERGED_AREA_FRAC)
        if height < height_needed or aspect < aspect_needed or width < 15 or area < area_needed:
            continue

        results.append(dict(
            box=(l,t,r,b),
            aspect=aspect,
            contour_area=area,
            image_area_fraction=area/(H*W),
            fill=area/max(1.,width*height),
            regions=len(members),
            sections=[(l,t,r,b)]
        ))
    return results

def count_runs(values, gap=3):
    indices = np.flatnonzero(values)
    return 0 if not len(indices) else 1+int(np.count_nonzero(np.diff(indices)>gap))

def table_grid_rows(binary, box):

    H,W = binary.shape
    left,top,right,bottom = box
    width = right-left
    xa = max(0,int(left-1.3*width))
    xb = min(W,int(right+1.3*width))
    sub = binary[max(0,top):min(H,bottom),xa:xb]
    if not sub.size:
        return 0,0
    horizontal = cv2.morphologyEx(
        sub, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT,
                                   (max(8,int(width*.55)),1))) > 0
    inside = horizontal[:,max(0,left+5-xa):max(0,right-5-xa)]
    L = horizontal[:,max(0,int(left-.9*width)-xa):max(0,int(left-.3*width)-xa)]
    R = horizontal[:,min(xb-xa,int(right+.3*width)-xa):
                       min(xb-xa,int(right+.9*width)-xa)]
    if not inside.size:
        return 0,0
    ins = np.count_nonzero(inside,axis=1) >= inside.shape[1]*.45
    outside_left = (np.count_nonzero(L,axis=1) >= max(3,L.shape[1]*.55)) if L.size else np.zeros(len(ins),bool)
    outside_right = (np.count_nonzero(R,axis=1) >= max(3,R.shape[1]*.55)) if R.size else np.zeros(len(ins),bool)
    extended = ins & (outside_left | outside_right)
    return count_runs(extended),count_runs(ins)

def cap_shape_score(distance_to_ink, box, is_top):

    H, W = distance_to_ink.shape
    l, t, r, b = [int(v) for v in box]
    width = r - l
    if width < 15:
        return dict(score=0., flat=1., gain=-1., radius_y=0.)

    u = np.concatenate((np.linspace(-0.88, -0.25, 18),
                        np.linspace(0.25, 0.88, 18)))
    xx = np.clip(np.rint((l + r) / 2 + u * width / 2).astype(int), 0, W - 1)
    baseline = t if is_top else b - 1

    flat_score = 0.
    for shift in range(-3, 4):
        yy = np.clip(baseline + shift, 0, H - 1)
        dist = distance_to_ink[yy, xx]
        similarity = np.exp(-0.5 * (dist / 1.1)**2)
        flat_score = max(flat_score, float(min(similarity[:18].mean(),
                                               similarity[18:].mean())))

    best_score, best_ry = 0., 0.
    for ry in np.arange(max(5., width * 0.23),
                        max(6., width * 0.60), max(1., width * 0.035)):
        offset = ry * (1 - np.sqrt(np.maximum(0, 1 - u*u)))
        for shift in range(-2, 3):
            yy = np.rint(baseline + shift +
                          (offset if is_top else -offset)).astype(int)
            yy = np.clip(yy, 0, H-1)
            dist = distance_to_ink[yy, xx]
            similarity = np.exp(-0.5 * (dist / 1.1)**2)

            score = float(min(similarity[:18].mean(), similarity[18:].mean()))
            if score > best_score:
                best_score, best_ry = score, float(ry)

    return dict(score=best_score, flat=flat_score,
                gain=best_score-flat_score, radius_y=best_ry)

def _line_support(binary, a, b, tolerance=3):

    H, W = binary.shape
    n = max(10, int(np.hypot(b[0]-a[0], b[1]-a[1]))*2)
    xx = np.rint(np.linspace(a[0], b[0], n)).astype(int)
    yy = np.rint(np.linspace(a[1], b[1], n)).astype(int)
    good = []
    for x,y in zip(xx,yy):
        if 0 <= x < W and 0 <= y < H:
            good.append(np.any(binary[max(0,y-tolerance):y+tolerance+1,
                                      max(0,x-tolerance):x+tolerance+1]))
    return float(np.mean(good)) if good else 0.

def staged_connection(binary, distance_to_ink, upper, lower):

    ul,ut,ur,ub = upper['box']; ll,lt,lr,lb = lower['box']
    uw, lw = ur-ul, lr-ll
    if uw < 10 or lw < 10:
        return None
    factor=max(uw,lw)/min(uw,lw)
    if factor < MIN_DIAMETER_CHANGE or factor > 4.5:
        return None
    if not (lt >= ut and lb > ub):
        return None
    dy=lt-ub
    if dy < -min(ub-ut,lb-lt)*.15 or dy > max(16,max(uw,lw)*.58):
        return None
    xc1=(ul+ur)/2.;xc2=(ll+lr)/2.
    if abs(xc1-xc2) > .16*max(uw,lw):
        return None
    if max(0,min(ur,lr)-max(ul,ll)) < .74*min(uw,lw):
        return None

    cap1=cap_shape_score(distance_to_ink, upper['box'], False)
    cap2=cap_shape_score(distance_to_ink, lower['box'], True)

    if (cap1['score']>.75 and cap2['score']>.75
            and cap1['gain']>.065 and cap2['gain']>.065):
        return None

    left=_line_support(binary,(ul,ub-3),(ll,lt+3))
    right=_line_support(binary,(ur,ub-3),(lr,lt+3))
    shoulder=min(left,right)
    if -5 <= dy <= 6 and factor <= 3.5:
        shoulder=max(shoulder,.45)
    if shoulder < MIN_SHOULDER_SUPPORT:
        return None
    return float(shoulder)

def combine_variable_diameter_sections(binary, sections):

    if not ALLOW_STEPPED_TOWERS or len(sections)<2:
        return sections
    H,W=binary.shape
    dist=cv2.distanceTransform((255-binary).astype(np.uint8),cv2.DIST_L2,3)

    sections=sorted(sections,key=lambda d:(d['box'][1],d['box'][0]))
    parents=list(range(len(sections)))
    def root(i):
        while parents[i]!=i:
            parents[i]=parents[parents[i]]
            i=parents[i]
        return i
    def union(i,j):
        i,j=root(i),root(j)
        if i!=j:parents[j]=i

    for i,a in enumerate(sections):
        for j,b in enumerate(sections):
            if i==j or b['box'][1] <= a['box'][1]:continue
            if any(s['box'][1] > a['box'][3]-4 and
                   s['box'][3] < b['box'][1]+4 and
                   abs((s['box'][0]+s['box'][2]) - (a['box'][0]+a['box'][2])) < 2*max(a['box'][2]-a['box'][0], b['box'][2]-b['box'][0])
                   for k,s in enumerate(sections) if k!=i and k!=j):
                continue
            score=staged_connection(binary,dist,a,b)
            if score is not None:
                union(i,j)
    groups={}
    for i,s in enumerate(sections):groups.setdefault(root(i),[]).append(s)
    out=[]
    for parts in groups.values():
        if len(parts)==1:
            out.append(parts[0]);continue
        parts=sorted(parts,key=lambda a:a['box'][1])
        boxes=[p['box'] for p in parts]
        l=min(b[0] for b in boxes);t=min(b[1] for b in boxes)
        r=max(b[2] for b in boxes);b=max(b[3] for b in boxes)
        area=sum(p['contour_area'] for p in parts)
        out.append(dict(box=(l,t,r,b),aspect=(b-t)/max(1,r-l),
                        contour_area=area,image_area_fraction=area/(H*W),
                        fill=area/max(1,(r-l)*(b-t)),
                        regions=sum(p['regions'] for p in parts),
                        sections=boxes,stepped=True))
    return out

def stage_outer_caps(distance_to_ink, candidate):
    sections=sorted(candidate.get('sections',[candidate['box']]),key=lambda b:b[1])
    return (cap_shape_score(distance_to_ink,sections[0],True),
            cap_shape_score(distance_to_ink,sections[-1],False))

def tower_validate_candidates(binary, merged):

    H,W=binary.shape

    distance_to_ink = cv2.distanceTransform(
        (255-binary).astype(np.uint8), cv2.DIST_L2, 3
    )
    accepted=[]
    rejected=[]
    for c in merged:
        l,t,r,b=c['box']
        aspect=c['aspect']
        n=c['regions']
        extended, horizontal_lines=table_grid_rows(binary,c['box'])
        c.update(extended_grid_rows=extended, internal_rows=horizontal_lines)
        top_cap,bottom_cap=stage_outer_caps(distance_to_ink, c)
        c['top_cap'] = top_cap
        c['bottom_cap'] = bottom_cap
        cap_ok = all(end['score'] >= MIN_CAP_SCORE and
                     end['gain'] >= MIN_CURVE_GAIN
                     for end in (top_cap, bottom_cap))
        if not REQUIRE_BOTH_CAPS:
            cap_ok = any(end['score'] >= MIN_CAP_SCORE and
                         end['gain'] >= MIN_CURVE_GAIN
                         for end in (top_cap, bottom_cap))

        table = (extended>=4 and extended/max(1,horizontal_lines)>.28)

        table |= (n>=10 and aspect<4.3 and c['fill']<.70)

        sufficient_regions = n>=MIN_COLUMN_REGIONS

        is_step = bool(c.get('stepped',False))
        clear_column=(aspect>=MIN_COLUMN_ASPECT and sufficient_regions
                      and (aspect>=3.6 or n>=5 or (is_step and n>=MIN_STEPPED_REGIONS))
                      and not table and cap_ok
                      and c['contour_area'] >= max(500,H*W*MIN_MERGED_AREA_FRAC))

        review=(not table and cap_ok and aspect>=2.1 and n>=1)

        if clear_column:
            c['category']='COLUMN/TOWER'
            accepted.append(c)
        elif review:
            c['category']='REVIEW: VERTICAL VESSEL'
            rejected.append(c)
        else:
            c['category']='REJECTED: GRID/SHAPE/ENDCAP'
            rejected.append(c)

    accepted.sort(key=lambda d:(d['regions'],d['contour_area']),reverse=True)
    selected=[]
    for candidate in accepted:
        a=candidate['box']
        discard=False
        for other in selected:
            b=other['box']
            overlap=max(0,min(a[2],b[2])-max(a[0],b[0])) * max(0,min(a[3],b[3])-max(a[1],b[1]))
            a_area=(a[2]-a[0])*(a[3]-a[1]); b_area=(b[2]-b[0])*(b[3]-b[1])
            if overlap/max(1,min(a_area,b_area))>.65:
                discard=True;break
        if not discard:
            selected.append(candidate)

    reviews=[]
    for candidate in rejected:
        if candidate['category']!='REVIEW: VERTICAL VESSEL':
            continue
        a=candidate['box']
        a_area=(a[2]-a[0])*(a[3]-a[1])
        if any((max(0,min(a[2],b['box'][2])-max(a[0],b['box'][0])) *
                max(0,min(a[3],b['box'][3])-max(a[1],b['box'][1]))) / max(1,a_area)>.65
               for b in selected):
            continue
        reviews.append(candidate)
    return sorted(selected,key=lambda c:(c['box'][0],c['box'][1])),reviews

def tower_draw_boxes(original, items, color, prefix):
    out=original
    for i,c in enumerate(items,1):
        l,t,r,b=c['box']

        p=3
        cv2.rectangle(out,(max(0,l-p),max(0,t-p)),
                      (min(out.shape[1]-1,r+p),min(out.shape[0]-1,b+p)),color,5)
        label=f'{prefix}{i:02d} H/W={c["aspect"]:.1f} N={c["regions"]}'
        if c.get('stepped'):label += ' STEP'
        if 'top_cap' in c:
            label += f' CAPS:{c["top_cap"]["score"]:.2f}/{c["bottom_cap"]["score"]:.2f}'
        cv2.putText(out,label,(l,max(18,t-9)),
                    cv2.FONT_HERSHEY_SIMPLEX,.52,color,2,cv2.LINE_AA)
    return out

@dataclass
class Candidate:
    box: tuple[int, int, int, int]
    direction: str
    shape: str
    geometry: float
    curved: float
    parts: int = 1
    tag: str = ""
    label: str = ""
    status: str = "REVIEW"
    score: float = 0.0

def read_img(p):
    img = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {p}")
    return img

def save_img(p, img):
    ok, buf = cv2.imencode('.png', img)
    if not ok:
        raise IOError(f"Cannot write: {p}")
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(buf.tobytes())

def tesseract_location():

    if TESSERACT_EXE:
        p = Path(TESSERACT_EXE)
        if p.is_file():
            return str(p)
        print("Tesseract override does not exist:", p)
    home = Path(os.environ.get("USERPROFILE") or Path.home())
    dirs = [INPUT_DIR.parent, home / 'Desktop', home / 'OneDrive' / 'Desktop']
    if os.environ.get('OneDrive'):
        dirs.append(Path(os.environ['OneDrive']) / 'Desktop')
    for directory in dict.fromkeys(dirs):
        if not directory.is_dir():
            continue
        for pattern in ('tesseract.exe', '*/tesseract.exe', '*/*/tesseract.exe'):
            for p in directory.glob(pattern):
                if p.is_file() and p.name.lower() == 'tesseract.exe':
                    return str(p)
    for command in ('tesseract.exe', 'tesseract'):
        path = shutil.which(command)
        if path:
            return path
    for env in ('ProgramFiles', 'ProgramFiles(x86)', 'LOCALAPPDATA'):
        base = os.environ.get(env)
        if base:
            path = Path(base) / 'Tesseract-OCR' / 'tesseract.exe'
            if path.is_file():
                return str(path)
    return None

def get_ocr(img):
    if not USE_OCR:
        return [], False
    try:
        import pytesseract
        loc = tesseract_location()
        if not loc:
            print('Tesseract executable not installed/found. Geometry candidates only.')
            return [], False
        pytesseract.pytesseract.tesseract_cmd = loc
        h,w = img.shape[:2]

        roi = img[:int(h * .77), :int(w * .78)]
        big = cv2.resize(roi, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        data = pytesseract.image_to_data(
            big, output_type=pytesseract.Output.DICT,
            config='--oem 3 --psm 11')
        words = []
        for i, raw in enumerate(data['text']):
            token = raw.strip()
            if not token:
                continue
            x,y,bw,bh = [int(data[k][i] / 2) for k in ('left','top','width','height')]
            words.append({'s':token.upper(), 'box':(x,y,x+bw,y+bh),
                          'cx':x+bw/2, 'cy':y+bh/2})
        print(f'OCR: {len(words)} text fragments; executable: {loc}')
        return words, True
    except Exception as exc:
        print(f'OCR unavailable: {exc}')
        return [], False

def normalize_tag(word):

    word = re.sub(r'[^A-Z0-9]', '', word.upper().replace('¥','V').replace('£','E').replace('\\','V'))
    m = re.search(r'(TK|V|E|R|H|C|P|F|A)([0-9OILSB]{6,7})([A-D]?)', word)
    if not m:
        return ''
    nums = m.group(2).translate(str.maketrans({'O':'0','I':'1','L':'1','S':'5','B':'8'}))
    return m.group(1) + nums + m.group(3)

def preprocess(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3,3), 0)
    _, fg = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    h,w = fg.shape
    xl,yt,xr,yb = PROCESS_REGION
    mask = np.zeros_like(fg)
    mask[int(yt*h):int(yb*h), int(xl*w):int(xr*w)] = 255
    return cv2.bitwise_and(fg, mask)

def box_area(b):
    return max(0,b[2]-b[0])*max(0,b[3]-b[1])

def iou(a,b):
    iw=max(0,min(a[2],b[2])-max(a[0],b[0]))
    ih=max(0,min(a[3],b[3])-max(a[1],b[1]))
    u=box_area(a)+box_area(b)-iw*ih
    return iw*ih/max(1,u)

def contour_profile(c,box):

    x,y,w,h=box
    if min(w,h)<10:
        return None
    mask=np.zeros((h,w), np.uint8)
    cc=c.copy(); cc[:,0,0]-=x; cc[:,0,1]-=y
    cv2.drawContours(mask,[cc],-1,255,-1)
    return mask

def cap_h_sides(mask):

    h,w=mask.shape
    xx=[]
    for f in (.07,.5,.93):
        row=np.flatnonzero(mask[int((h-1)*f)])
        if not len(row): return 0.,0.
        xx.append((int(row.min()),int(row.max())))
    le,ri=np.asarray(xx).T
    return (max(0., min(le[0]-le[1],le[2]-le[1])/max(1,h)),
            max(0., min(ri[1]-ri[0],ri[1]-ri[2])/max(1,h)))

def round_cap_h(mask):

    h,w=mask.shape
    yy=[int((h-1)*f) for f in (.07,.18,.50,.82,.93)]
    vals=[]
    for k in yy:
        arr=np.flatnonzero(mask[k])
        if not len(arr): return 0., 0., 0.
        vals.append((int(arr.min()),int(arr.max())))
    left, right = np.array(vals).T
    L=max(0.,min(left[0]-left[2],left[4]-left[2])/max(1,h))
    R=max(0.,min(right[2]-right[0],right[2]-right[4])/max(1,h))

    rounded=min(1., (L+R)/.29)
    return rounded,L,R

def round_cap_v(mask):

    h,w=mask.shape
    xx=[int((w-1)*f) for f in (.07,.18,.50,.82,.93)]
    vals=[]
    for k in xx:
        arr=np.flatnonzero(mask[:,k])
        if not len(arr): return 0., 0., 0.
        vals.append((int(arr.min()),int(arr.max())))
    top,bottom=np.array(vals).T
    T=max(0.,min(top[0]-top[2],top[4]-top[2])/max(1,w))
    B=max(0.,min(bottom[2]-bottom[0],bottom[2]-bottom[4])/max(1,w))
    rounded=min(1.,(T+B)/.28)
    return rounded,T,B

def candidate_contours(ink):
    h,w=ink.shape
    contours,_=cv2.findContours(ink,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    scale=w*h/(2048*1446)
    raw=[]
    for contour in contours:
        x,y,cw,ch=cv2.boundingRect(contour)
        area=cv2.contourArea(contour)
        if area < MIN_CONTOUR_AREA*scale:
            continue
        if cw<max(18,int(w*.009)) or ch<max(19,int(h*.012)):
            continue
        if cw > int(w*.20) or ch > int(h*.35):
            continue
        fill=area/(cw*ch)
        if fill<.52:
            continue
        raw.append((contour,x,y,cw,ch,fill))
    return raw

def horizontal_candidates(raw,img_shape):
    h,w=img_shape[:2]
    candidates=[]
    for contour,x,y,cw,ch,fill in raw:
        ratio=cw/ch
        if ratio<MIN_HORIZONTAL_RATIO or ratio>9.0:
            continue
        if cw<max(48,w*.026) or ch<max(25,h*.019):
            continue
        mask=contour_profile(contour,(x,y,cw,ch))
        curved,l,r=round_cap_h(mask)
        if min(l,r)<.052:
            continue
        quality = np.clip(.60*curved+.30*min(1,fill/.9)+.10*min(1,cw/(ch*3)),0,1)
        label='horizontal capsule' if fill>.86 else 'horizontal vessel (possible boot)'
        candidates.append(Candidate((x,y,x+cw,y+ch),'horizontal',label,float(quality),float(curved)))
    return candidates

def arc_support_h(ink,x1,y1,x2,h):

    H,W=ink.shape
    best=(0.,0.)
    for r in (.30,.43,.54):
        scores=[]
        for side in (0,1):
            hits=[]
            for t in np.linspace(.12,.88,21):
                u=2*t-1
                offset=r*h*(1-np.sqrt(max(0.,1-u*u)))
                xx=int(round(x1+offset if side==0 else x2-offset))
                yy=int(round(y1+t*h))
                if 3<=xx<W-3 and 3<=yy<H-3:
                    hits.append(bool(np.any(ink[yy-2:yy+3,xx-2:xx+3])))
            scores.append(float(np.mean(hits)) if hits else 0.)
        if min(scores)>min(best):
            best=tuple(scores)
    return best

def rescued_segmented_capsules(raw,ink,img_shape):

    H,W=img_shape[:2]
    parts=[p for p in raw if p[3]>=max(31,W*.015) and
           23<=p[4]<=H*.070 and p[3]<=W*.12]
    found=[]
    for i,a in enumerate(parts):
        for b in parts[i+1:]:
            ca,xa,ya,wa,ha,fa=a
            cb,xb,yb,wb,hb,fb=b
            if xa>xb:
                ca,xa,ya,wa,ha,fa,cb,xb,yb,wb,hb,fb=\
                    cb,xb,yb,wb,hb,fb,ca,xa,ya,wa,ha,fa
            if abs(ya-yb)>max(4,min(ha,hb)*.16):continue
            if abs(ha-hb)>max(8,min(ha,hb)*.20):continue
            gap=xb-(xa+wa)
            if not(-3<=gap<=max(16,ha*.45)):continue
            hh=min(ha,hb)
            xx1=int(round(xa-.35*hh))
            xx2=int(round(xb+wb+.35*hh))
            if not(1.8<=(xx2-xx1)/max(1,hh)<8):continue
            L,R=arc_support_h(ink,xx1,min(ya,yb),xx2,hh)
            if min(L,R)<.75:continue
            box=(max(0,xx1),min(ya,yb),min(W,xx2),max(ya+ha,yb+hb))
            score=float(min(.86,.64+.22*min(L,R)))
            found.append(Candidate(box,'horizontal','reconstructed rounded drum',
                                   score,min(L,R),2))
    return found

def endcap_reconstruction(raw, ink, img_shape):

    H, W=img_shape[:2]
    found=[]
    for contour,x,y,w,h,fill in raw:
        if fill < .87 or not (1.7 <= w/max(1,h) <= 7.8):
            continue
        if w < max(48,int(W*.026)) or h < max(23,int(H*.018)):
            continue
        if w>W*.17 or h>H*.085:
            continue
        best=(0,None)
        for ll in (.27,.35,.43,.51):
            for rr in (.27,.35,.43,.51):
                x1=int(round(x-ll*h))
                x2=int(round(x+w+rr*h))
                if x1<3 or x2>=W-3: continue
                L,R=arc_support_h(ink,x1,y,x2,h)
                sc=min(L,R)
                if sc>best[0]: best=(sc,(x1,y,x2,y+h))
        if best[0] >= .73:
            found.append(Candidate(best[1],'horizontal',
                'reconstructed two-ended capsule',
                float(min(.88,.63+.27*best[0])),float(best[0]),3))
    return found

def joined_horizontal_candidates(raw,img_shape):

    H,W=img_shape[:2]
    pieces=[a for a in raw if a[3]>=max(29,int(W*.015)) and a[4]>=max(24,int(H*.017))
            and a[3]<W*.13 and a[4]<H*.10]
    out=[]
    for i,first in enumerate(pieces):
        c1,x1,y1,w1,h1,fill1=first
        for second in pieces[i+1:]:
            c2,x2,y2,w2,h2,fill2=second
            if x1>x2:
                c1,x1,y1,w1,h1,fill1,c2,x2,y2,w2,h2,fill2 = \
                    c2,x2,y2,w2,h2,fill2,c1,x1,y1,w1,h1,fill1
            if abs(y1-y2)>max(7,min(h1,h2)*.22): continue
            if abs(h1-h2)>max(19,min(h1,h2)*.65): continue
            gap=x2-(x1+w1)
            if not(-3<=gap<=max(18,min(h1,h2)*.52)): continue
            if w1+w2 < max(75,W*.042): continue

            body_h=min(h1,h2)
            if body_h < max(25,H*.018): continue
            m1=contour_profile(c1,(x1,y1,w1,h1))[:body_h]
            m2=contour_profile(c2,(x2,y2,w2,h2))[:body_h]
            left,_=cap_h_sides(m1)
            _,right=cap_h_sides(m2)
            if min(left,right)<.060: continue
            xx1=x1;xx2=x2+w2;yy1=min(y1,y2); yy2=max(y1+h1,y2+h2)
            if (xx2-xx1)/body_h < MIN_HORIZONTAL_RATIO:continue
            curved=float(min(1,(left+right)/.30))
            score=float(np.clip(.56*curved+.30+.14*min(1,(xx2-xx1)/(body_h*3)),0,1))
            out.append(Candidate((xx1,yy1,xx2,yy2),'horizontal',
                                 'assembled horizontal drum/boot',score,curved,2))
    return out

def vertical_candidates(raw,img_shape):
    H,W=img_shape[:2]
    components=[]

    for contour,x,y,w,h,fill in raw:
        if w>int(W*.09) or w<max(23,W*.012) or h>int(H*.30):
            continue
        if h < max(17,H*.012):
            continue
        components.append((contour,x,y,w,h,fill))
    result=[]

    for contour,x,y,w,h,fill in components:
        if h/w<MIN_VERTICAL_RATIO or h<max(72,H*.052):
            continue
        curved,top,bottom=round_cap_v(contour_profile(contour,(x,y,w,h)))
        if min(top,bottom)<.035:
            continue
        quality=float(np.clip(.52*curved+.32*min(1,fill/.85)+.16*min(1,h/(w*2.0)),0,1))
        result.append(Candidate((x,y,x+w,y+h),'vertical','vertical rounded vessel',quality,curved))

    for top_contour,x,y,w,h,fill in components:
        if not(.70<=w/h<=5.0) or h>max(75,H*.07):
            continue
        _,top_curve,_=round_cap_v(contour_profile(top_contour,(x,y,w,h)))
        if top_curve<.095:
            continue
        current=[(top_contour,x,y,w,h,fill)]
        bottom=y+h
        for _ in range(10):
            options=[]
            for obj in components:
                if any(obj is o for o in current):
                    continue
                c2,x2,y2,w2,h2,f2=obj
                dx=abs((x+w/2)-(x2+w2/2))
                narrowing=0.42 <= w2/max(1,w) <= 1.15
                if dx > max(9,w*.13) or not narrowing:
                    continue

                if w2/w<.83 and len(current)<2:
                    continue
                gap=y2-bottom
                if -3 <= gap <= max(10,H*.008) and h2<=H*.30:
                    options.append((abs(gap),obj))
            if not options:
                break
            _,nxt=min(options,key=lambda v:v[0])
            current.append(nxt)
            bottom=max(bottom,nxt[2]+nxt[4])
        if len(current)<2:
            continue
        htotal=bottom-y
        if htotal/w < MIN_VERTICAL_RATIO or htotal<max(73,H*.052) or htotal>int(H*.36):
            continue

        last=current[-1]
        _,_,curve_end=round_cap_v(contour_profile(last[0],last[1:5]))

        cone_end = last[3] < w*.86 and len(current)>=3 and last[4]>=14
        if curve_end<.07 and not cone_end:
            continue
        if cone_end:
            curve_end=max(curve_end,.15)

        structure_penalty=max(0,len(current)-3)*.065
        quality=float(np.clip(.61*min(1,(top_curve+curve_end)/.30)
                              +.25*min(1,htotal/(w*2.8))+.14-structure_penalty,0,1))
        result.append(Candidate((x,y,x+w,bottom),'vertical','assembled vertical vessel',
                                quality,float(min(1,(top_curve+curve_end)/.30)),len(current)))
    return result

def short_vertical_stacked_caps(ink, img_shape):

    H,W=ink.shape
    contours,_=cv2.findContours(ink,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    top=[]; bottom=[]
    minw=max(25,int(W*.014))
    for contour in contours:
        x,y,w,h=cv2.boundingRect(contour)
        if not (minw<=w<=W*.064 and 6<=h<=max(22,w*.70)):
            continue
        if cv2.contourArea(contour) < max(60,w*h*.13):continue
        if y<H*.085 or y>H*.75:continue
        mask=contour_profile(contour,(x,y,w,h))
        if mask is None:continue
        _,t,b=round_cap_v(mask)
        if t>=.060:top.append((x,y,w,h,t))
        if b>=.060:bottom.append((x,y,w,h,b))
    results=[]
    for x,y,w,h,ts in top:
        for xb,yb,wb,hb,bs in bottom:
            cy_diff=yb-(y+h)
            if cy_diff < max(25,w*.55) or cy_diff > min(H*.29,w*8.0):continue
            if abs((x+w/2)-(xb+wb/2))>max(5,w*.16):continue
            if not(.76 <=wb/max(1,w)<=1.24):continue
            x1=round((x+xb)/2)
            x2=round((x+w+xb+wb)/2)
            top_y=y
            bot_y=yb+hb
            aspect=(bot_y-top_y)/max(1,x2-x1)
            if aspect<MIN_VERTICAL_RATIO or aspect>8.0:continue

            ok=[]
            for xx in (x1,x2-1):
                hits=[]
                for yy in np.linspace(y+h+2,yb-2,20):
                    yy=int(yy)
                    a=ink[max(0,yy-2):min(H,yy+3),max(0,xx-2):min(W,xx+3)]
                    hits.append(bool(a.size and a.any()))
                ok.append(np.mean(hits))
            wall=min(ok)
            if wall<.63:continue
            quality=float(np.clip(.43*min(1.,(ts+bs)/.19)+.47*wall+.10,0,1))
            results.append(Candidate((x1,top_y,x2,bot_y),'vertical',
                'reconstructed short vertical drum', quality,
                min(1.,(ts+bs)/.20),3))
    return results

def horizontal_boot_candidates(raw, img_shape):

    H,W=img_shape[:2]
    out=[]
    for contour,x,y,w,h,fill in raw:
        if not (max(95,W*.055) <= w <= W*.23 and
                max(46,H*.032) <= h <= H*.14 and
                1.75 <= w/max(1,h) <= 6.8 and .50 <= fill <= .86):
            continue
        m=contour_profile(contour,(x,y,w,h))
        if m is None:continue
        best=(0.,0.,0.,0.)
        for fraction in (.55,.60,.65,.70,.75):
            k=int(round(fraction*h))
            if k<20:continue
            curve,l,r=round_cap_h(m[:k,:])
            if min(l,r)>best[0]:best=(min(l,r),curve,l,r)

        row=m[min(h-1,int(h*.91)),:]
        active=np.flatnonzero(row)
        if not len(active):continue
        boot_width=(active.max()-active.min()+1)/w
        boot_centre=(active.max()+active.min()+1)/(2*w)
        if not (.06<=boot_width<=.52 and .22<=boot_centre<=.88):continue
        if best[0]<.065:continue
        quality=float(np.clip(.59+.25*min(1,best[0]/.16)+.16*min(1,w/(3*h)),0,1))
        out.append(Candidate((x,y,x+w,y+h),'horizontal',
                     'boot-type horizontal drum',quality,float(best[1]),1))
    return out

def vertical_cap_pairs_relaxed(ink):

    H,W=ink.shape
    cs,_=cv2.findContours(ink,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    tops=[]; bottoms=[]
    for c in cs:
        x,y,w,h=cv2.boundingRect(c)
        if not (max(19,int(W*.010))<=w<=W*.09 and
                8<=h<=max(50,w*1.1) and
                H*.078<=y<=H*.752):continue
        a=cv2.contourArea(c)
        if a<max(70,.11*w*h):continue
        mask=contour_profile(c,(x,y,w,h))
        if mask is None:continue
        _,t,b=round_cap_v(mask)
        if t>=.042:tops.append((x,y,w,h,float(t)))
        if b>=.068:bottoms.append((x,y,w,h,float(b)))
    found=[]
    for x,y,w,h,top in tops:
        for xb,yb,wb,hb,bottom in bottoms:
            gap=yb-(y+h)
            if gap<max(7,w*.12) or gap>min(H*.20,w*8):continue
            if abs((x+w/2)-(xb+wb/2))>max(5,w*.14):continue
            if not (.70<=wb/max(1,w)<=1.33):continue
            x1=int(round((x+xb)/2)); x2=int(round((x+w+xb+wb)/2))
            y1=y; y2=yb+hb
            asp=(y2-y1)/max(1,x2-x1)
            if not (1.18<=asp<=7.8):continue
            side=[]
            for xx in (x1,x2-1):
                points=[]
                for yy in np.linspace(y+h+2,yb-2,23):
                    iy=int(round(yy))
                    win=ink[max(0,iy-2):min(H,iy+3),
                            max(0,xx-2):min(W,xx+3)]
                    points.append(bool(win.size and win.any()))
                side.append(float(np.mean(points)))
            wall=min(side)
            if wall<.74:continue
            q=float(min(.93,.50+.20*min(1,(top+bottom)/.20)+.23*wall))
            found.append(Candidate((x1,y1,x2,y2),'vertical',
                         'reconstructed rounded vertical drum',q,
                         min(1.,(top+bottom)/.22),3))
    return found

def compact_vertical_vessels(raw,img_shape):

    H,W=img_shape[:2]
    out=[]
    for c,x,y,w,h,fill in raw:
        if not (max(18,W*.009)<=w<=W*.050 and
                max(43,H*.030)<=h<=H*.13 and
                1.5<=h/max(1,w)<=4.4 and .85<=fill<=.995):continue
        if w*h<max(550,W*H*.00019):continue
        m=contour_profile(c,(x,y,w,h))
        if m is None:continue
        top_w=np.count_nonzero(m[0,:])/w
        bottom_w=np.count_nonzero(m[-1,:])/w
        near_top=np.count_nonzero(m[min(4,h-1),:])/w
        near_bottom=np.count_nonzero(m[max(0,h-5),:])/w
        if not (top_w<=.96 and bottom_w<=.96 and near_top>=.9 and near_bottom>=.9):continue
        q=float(min(.78,.55+.14*fill+.04*min(1,h/(w*3))))
        out.append(Candidate((x,y,x+w,y+h),'vertical',
                    'compact curved-end vertical vessel',q,.35))
    return out

def _line_coverage(ink, xy, radius=2):

    hh, ww = ink.shape
    values = []
    for xx, yy in xy:
        ix = int(round(xx)); iy = int(round(yy))
        if radius <= ix < ww-radius and radius <= iy < hh-radius:
            values.append(bool(np.any(ink[iy-radius:iy+radius+1,
                                          ix-radius:ix+radius+1])))
    return float(np.mean(values)) if values else 0.0

def conical_bottom_vessels(ink, img_shape):

    HH, WW = ink.shape
    long_vertical = cv2.morphologyEx(
        ink, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(20, round(HH*.018)))))
    n, _, st, _ = cv2.connectedComponentsWithStats(long_vertical, 8)
    sides = []
    for xx, yy, ww, hh, _ in st[1:]:
        if (max(55, HH*.040) <= hh <= HH*.30 and
            ww <= max(4, WW*.003) and
            .082*WW < xx < .765*WW and .085*HH < yy < .70*HH):
            sides.append((xx+ww/2, yy, yy+hh, hh))
    sides.sort(key=lambda a: a[0])
    proposals = []
    for ia, (xa, ya, ba, ha) in enumerate(sides):
        for xb, yb, bb, hb in sides[ia+1:]:
            width = xb-xa
            if width > .095*WW:break
            if width < max(35, .018*WW):continue
            if abs(ya-yb) > max(10, .14*width):continue
            if abs(ba-bb) > max(12, .14*width):continue
            wall_top=max(ya,yb)
            wall_bottom=min(ba,bb)
            body_height=wall_bottom-wall_top
            if body_height < max(70,HH*.05) or body_height/width<1.12:continue

            head_score, head_depth = 0.0, 0.0
            for depth in np.linspace(.12*width,.43*width,9):
                samples=[((xa+xb)/2 + u*width/2,
                          wall_top-depth*np.sqrt(max(0,1-u*u)))
                         for u in np.linspace(-.93,.93,33) if abs(u)>.13]
                ss=_line_coverage(ink,samples,3)
                if ss>head_score: head_score,head_depth=ss,depth
            if head_score < .79:continue

            cone_score, cone_depth, cone_slope = 0.0,0.0,0.0
            for depth in np.linspace(.39*width,.78*width,11):
                for shrink in (.37,.42,.47):
                    samples=[]
                    for t in np.linspace(.13,.94,19):
                        samples.extend([(xa+shrink*width*t,wall_bottom+depth*t),
                                        (xb-shrink*width*t,wall_bottom+depth*t)])
                    ss=_line_coverage(ink,samples,3)
                    if ss+.025*depth/width > cone_score+.025*cone_depth/width:
                        cone_score,cone_depth,cone_slope=ss,depth,shrink
            if cone_score<.81:continue

            x1=int(xa+4);x2=int(xb-4)
            roi=ink[int(wall_top+8):int(wall_bottom-7),x1:x2]
            if roi.size==0:continue
            long_lines=cv2.morphologyEx(
                roi,cv2.MORPH_OPEN,
                cv2.getStructuringElement(cv2.MORPH_RECT,
                    (max(16,int(.66*width)),1)))
            row_counts=np.count_nonzero(long_lines,axis=1)
            idx=np.flatnonzero(row_counts>.66*width)
            tray_count=int(np.sum(np.diff(idx)>3)+1) if len(idx) else 0
            if tray_count>=4:continue
            top=int(round(wall_top-head_depth))
            bottom=int(round(wall_bottom+cone_depth))
            box=(max(0,int(round(xa))),max(0,top),
                 min(WW,int(round(xb))+1),min(HH,bottom))
            quality=float(min(.99,.64+.18*head_score+.17*cone_score))
            proposals.append(Candidate(box,'vertical',
                'rounded-top conical-bottom vessel',quality,
                min(head_score,cone_score),1))

    proposals.sort(key=lambda c:c.geometry,reverse=True)
    kept=[]
    for c in proposals:
        if not any(iou(c.box,d.box)>.50 for d in kept):
            kept.append(c)
    return kept

def classify_conical_vessel(c, words, ocr_working, img_shape):

    H,W=img_shape[:2]
    cx=(c.box[0]+c.box[2])/2
    y_bottom=c.box[3]
    c.status='VESSEL'
    c.score=float(c.geometry*.92)
    c.tag=''
    c.label='rounded head + paired sidewalls + conical bottom'
    if not ocr_working:
        c.status='REVIEW - GEOMETRY ONLY'
        return c
    local=[p for p in words if abs(p['cx']-cx)<max(145,(c.box[2]-c.box[0])*1.35)
           and y_bottom-80<=p['cy']<=y_bottom+90]
    tags=[]
    for p in local:
        tag=normalize_tag(p['s'])
        if tag.startswith('V'):
            tags.append((abs(p['cx']-cx),tag,p))
        elif re.fullmatch(r'1[0-9]{5}',p['s']):

            potential='V'+p['s']
            if any(normalize_tag(t['s'])==potential for t in words):
                tags.append((abs(p['cx']-cx)+10,potential,p))
    if tags:
        _,tag,p=min(tags,key=lambda a:a[0])
        c.tag=tag

        suffixes=[q['s'] for q in local if q is not p and
                  0 <= q['cx']-p['cx'] <= 38 and abs(q['cy']-p['cy'])<=9 and
                  q['s'] in {'A','B','C','D'}]
        if suffixes and not tag.endswith(tuple('ABCD')):
            c.tag += suffixes[0]

    heading_words=[p['s'] for p in words if 0.028*H<=p['cy']<=0.062*H]
    header=' '.join(heading_words)
    coke_drum=bool(re.search(r'COKE\s+(DRUM|ORUM)',header))
    if coke_drum and c.tag.startswith('V'):
        c.status='DRUM'
        c.label='COKE DRUM (heading + geometry)'
        c.score=float(min(.99,.88+.10*c.geometry))
    elif c.tag.startswith('V'):
        c.status='VESSEL'
    else:
        c.status='REVIEW - GEOMETRY ONLY'
    return c

def vtag_from_nearby_words(box,words):

    x1,y1,x2,y2=box
    xc=(x1+x2)/2;ww=x2-x1
    opts=[]
    for word in words:
        t=normalize_tag(word['s'])
        if not t:
            digits=re.fullmatch(r'[1-9][0-9OILSB]{5}',re.sub(r'[^A-Z0-9]','',word['s'].upper()))
            if digits:

                proposed='V'+digits.group().translate(str.maketrans({'O':'0','I':'1','L':'1','S':'5','B':'8'}))
                if any(normalize_tag(p['s'])==proposed and p['cy'] < .055*1446
                       for p in words):
                    t=proposed
        if not t.startswith('V'):continue
        wx,wy=word['cx'],word['cy']
        if abs(wx-xc)>max(85,ww*.73):continue
        if wy<y1-max(36,.42*(y2-y1)) or wy>y2+max(65,.50*(y2-y1)):continue

        dx=abs(wx-xc)/max(30,ww)
        dy=max(0,y1-wy,wy-y2)/max(25,.25*(y2-y1))
        opts.append((dx+dy,t))
    return sorted(opts)[0][1] if opts else ''

def vessel_heading_text(words, box, tag, img_shape):

    H,W=img_shape[:2]
    titles=[]
    for p in words:
        if not (.026*H <= p['cy'] <= .042*H):continue
        ident=normalize_tag(p['s'])
        if not ident:
            digits=re.fullmatch(r'1[0-9OILSB]{5}',re.sub(r'[^A-Z0-9]','',p['s'].upper()))
            if digits:ident='V'+digits.group().translate(str.maketrans({'O':'0','I':'1','L':'1','S':'5','B':'8'}))
        if ident:
            titles.append((float(p['cx']),ident,p))
    if not titles:return ''
    titles.sort(key=lambda e:e[0])
    same=[i for i,t in enumerate(titles) if tag and t[1]==tag]
    xc=(box[0]+box[2])/2
    if same:

        i=min(same,key=lambda k:abs(titles[k][0]-xc))
    else:
        i=min(range(len(titles)),key=lambda k:abs(titles[k][0]-xc))
        if abs(titles[i][0]-xc)>max(92,(box[2]-box[0])*.55):return ''
    x=titles[i][0]
    before=titles[i-1][0] if i else x-180
    after=titles[i+1][0] if i+1<len(titles) else x+180
    left=max(x-96,(before+x)/2)
    right=min(x+96,(after+x)/2)
    rows=[p for p in words if left<=p['cx']<=right and
                              .038*H<=p['cy']<=.074*H]
    rows.sort(key=lambda z:(round(z['cy']/9),z['cx']))
    return ' '.join(p['s'] for p in rows)

def stacked_instrument_bubbles(ink, box):

    x1,y1,x2,y2=box
    H,W=ink.shape
    bw=x2-x1; bh=y2-y1
    if bw<12 or bh < 1.8*bw:
        return False
    a=max(0,x1-3); b=min(W,x2+4)
    t=max(0,y1-3); d=min(H,y2+4)
    roi=ink[t:d,a:b]
    if roi.size == 0:
        return False
    contours,_=cv2.findContours(roi,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    centres=[]
    for c in contours:
        rx,ry,rw,rh=cv2.boundingRect(c)
        if not (.67*bw<=rw<=1.38*bw and .65*bw<=rh<=1.40*bw):
            continue
        area=cv2.contourArea(c)
        peri=cv2.arcLength(c,True)
        if area<.20*bw*bw or peri<=0:continue
        circ=4*np.pi*area/(peri*peri)
        if circ<.73:continue
        centre=(ry+rh*.5,rx+rw*.5)
        if not any(abs(centre[0]-c0[0])<.3*bw and
                   abs(centre[1]-c0[1])<.3*bw for c0 in centres):
            centres.append(centre)
    return len(centres)>=2

def robust_classify(c,words,works,img_shape,img):

    if c.geometry<.52:return None
    if c.shape == 'rounded-top conical-bottom vessel':
        return classify_conical_vessel(c,words,works,img_shape)
    nearby=vtag_from_nearby_words(c.box,words) if works else ''

    if not nearby and works and c.geometry>=.66:
        nearby=read_local_vessel_tag(img,c.box)
    result=classify(c,words,works,img_shape,img)
    if nearby:
        c.tag=nearby
    header=vessel_heading_text(words,c.box,c.tag,img_shape) if works else ''
    terms=' '.join(re.findall(r'[A-Z0-9]+',header.upper()))
    neg=bool(re.search(r'\b(TOWER|COLUMN|STABILIZER|STABIUZER|STRIPPER|ABSORBER|CONTACTOR|REACTOR|FURNACE|EXCHANGER|GENERATOR|HEATER|COOLER|BOILER|FILTER|COMPRESSOR)\b',terms))
    label_is_other = bool(re.search(
        r'\b(STRIPPER|ABSORBER|FRACTIONATOR|COLUMN|TOWER|REACTOR|CONTACTOR)\b',
        c.label.upper()))
    label_is_drum = bool(re.search(
        r'\b(DRUM|ORUM|SEPARATOR|KNOCKOUT|KNOCK.OUT|COALESCER|REFLUX|RECEIVER)\b',
        c.label.upper()))

    is_drum=bool(re.search(r'\b(DRUM|ORUM|KODRUM|KNOCKOUT|KNOCK OUT|ACCUMULATOR|REFLUX)\b',terms))
    is_separator=bool(re.search(r'\b(SEPARATOR|COALESCER|SCRUBBER)\b',terms))
    if (neg or label_is_other) and not (is_drum or is_separator or label_is_drum):
        return None

    local_read = ''
    if works and not nearby:
        local_read=read_local_vessel_tag(img,c.box)
    if not nearby and not local_read and not (is_drum or is_separator):

        if c.geometry >= .87 and not c.shape.startswith('compact'):
            c.status='REVIEW - GEOMETRY ONLY'
            c.score=float(c.geometry*.65)
            return c
        return None
    if local_read and not nearby:
        c.tag=local_read
    hh=c.box[3]-c.box[1];ww=max(1,c.box[2]-c.box[0])

    if c.direction=='vertical' and hh/ww>3.0 and not (is_drum or is_separator):
        return None
    if (c.direction=='vertical' and c.parts>=5 and not (is_drum or is_separator)):
        return None
    if c.tag.startswith(('TK','E','R','H','C','P','F','A')):return None
    if result is None and not c.tag.startswith('V'):

        if c.geometry>=.87 and c.shape!='compact curved-end vertical vessel':
            c.status='REVIEW - OCR NOT VERIFIED'
            c.score=float(c.geometry*.70)
            return c
        return None
    if c.tag.startswith('V'):
        if is_drum or 'boot-type' in c.shape:
            c.status='DRUM'
        elif is_separator:
            c.status='SEPARATOR'
        elif result and result.status in ('DRUM','SEPARATOR','VESSEL'):
            c.status=result.status
        else:
            c.status='VESSEL'
        c.score=float(min(1,.78*c.geometry+.18))
        return c
    if result and result.status in ('DRUM','SEPARATOR','VESSEL'):
        return result
    return None

def nearby_label(c,words,img_shape):

    x1,y1,x2,y2=c.box
    xc=(x1+x2)/2
    ww=x2-x1
    HH,WW=img_shape[:2]
    local_tags=[]
    for word in words:
        tag=normalize_tag(word['s'])
        if not tag:continue
        x,y=word['cx'],word['cy']
        if abs(x-xc) < max(75,ww*.87) and y1-max(40,HH*.03)<=y<=y2+max(65,HH*.055):
            dist=abs(x-xc)/max(50,ww) + max(0,y1-y,y-y2)/max(45,HH*.045)
            local_tags.append((dist,tag,word))
    local_tags.sort(key=lambda p:p[0])
    local_tag=local_tags[0][1] if local_tags else ''

    titles=[]
    for word in words:
        if 0.027*HH<=word['cy']<=0.052*HH:
            t=normalize_tag(word['s'])

            if not t:
                numeric=re.fullmatch(r'1[0-9OIL]{5}',word['s'])
                if numeric:
                    t='V'+word['s'].translate(str.maketrans({'O':'0','I':'1','L':'1'}))
            if t:titles.append((word['cx'],t,word))
    titles.sort(key=lambda p:p[0])
    nearest_header=None
    if titles:
        nearest_idx=min(range(len(titles)),key=lambda i:abs(titles[i][0]-xc))
        tx,tt,tw=titles[nearest_idx]
        if abs(tx-xc)<=max(65,ww*.58):
            before=titles[nearest_idx-1][0] if nearest_idx else tx-140
            after=titles[nearest_idx+1][0] if nearest_idx<len(titles)-1 else tx+140
            left=max(tx-90,(tx+before)/2)
            right=min(tx+90,(tx+after)/2)
            title_words=[p['s'] for p in words
                         if left<=p['cx']<=right and .036*HH<=p['cy']<.086*HH]
            nearest_header=(tt,' '.join(title_words))

    local_words=[p['s'] for p in words if abs(p['cx']-xc)<=max(50,ww*.48)
                 and y1-max(25,HH*.020)<=p['cy']<=y2+max(55,HH*.048)]

    header_near = ' '.join(p['s'] for p in words
        if .034*HH <= p['cy'] <= .066*HH
        and abs(p['cx']-xc) < max(44,min(60,ww*.58)))
    if local_tag:
        if nearest_header and nearest_header[0]==local_tag:
            return local_tag,nearest_header[1]+' '+header_near+' '+' '.join(local_words)
        return local_tag,header_near+' '+' '.join(local_words)
    if nearest_header:
        return nearest_header[0],nearest_header[1]+' '+header_near+' '+' '.join(local_words)
    return '', header_near+' '+' '.join(local_words)

def read_local_vessel_tag(img, box):

    try:
        import pytesseract
        H,W=img.shape[:2]
        x1,y1,x2,y2=box
        pad=max(45,round((x2-x1)*.40))
        a=max(0,x1-pad); b=min(W,x2+pad)

        t=max(0,y2-32); d=min(H,y2+max(50,int(H*.05)))
        crop=img[t:d,a:b]
        if crop.size==0:return ''
        crop=cv2.resize(crop,None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC)
        for psm in (6,11):
            result=pytesseract.image_to_string(crop,config=f'--psm {psm}')
            tokens=re.findall(r'[A-Za-z0-9]{5,12}',result.upper())
            for token in tokens:
                tag=normalize_tag(token)
                if tag.startswith('V'):
                    return tag
    except Exception:
        pass
    return ''

def classify(c, words, ocr_working, img_shape, img=None):

    if ocr_working:
        c.tag, c.label = nearby_label(c, words, img_shape)
        if not c.tag and img is not None and c.geometry >= .66:
            c.tag=read_local_vessel_tag(img,c.box)
    prefix = re.match(r'^(TK|V|E|R|H|C|P|F|A)', c.tag)
    prefix = prefix.group(1) if prefix else ''
    label = ' '.join(re.findall(r'[A-Z0-9]+', c.label.upper()))
    has = lambda expr: bool(re.search(expr, label))
    drum = has(r'\b(DRUM|ORUM|KNOCKOUT|KNOCK OUT|ACCUMULATOR|RECEIVER|FLASH|SURGE)\b')
    separator = has(r'\b(SEPARATOR|COALESCER|SCRUBBER|K O|KO DRUM|KNOCK OUT)\b')
    vessel = has(r'\b(VESSEL|PRESSURE VESSEL|SUMP)\b')
    storage = has(r'\b(STORAGE|TANK|SILO)\b')
    if has(r'\b(PERFORMANCE|CONTROL|INSTRUMENT|NOTES|LEGEND)\b'):
        return None
    negative = has(r'\b(TOWER|COLUMN|ABSORBER|STRIPPER|CONTACTOR|REACTOR|GENERATOR|EXCHANGER|COOLER|HEATER|FILTER|FURNACE|BOILER|STABILIZER|STABI[A-Z]*ER)\b')

    if prefix in {'TK','E','R','H','C','P','F','A'}:
        return None

    bh = c.box[3]-c.box[1]
    bw = max(1,c.box[2]-c.box[0])
    tall_trays = c.direction == 'vertical' and (c.parts >= 5 or bh/bw > 4.5)
    if (tall_trays or (c.direction=='vertical' and bh/bw > 3.05)) and not (drum or separator or vessel):
        return None

    if negative and not (drum or separator or vessel):
        if not (c.direction == 'horizontal' and prefix == 'V' and c.geometry >= .78):
            return None
    if c.geometry < .47:
        return None
    if storage and not (drum or separator):

        if prefix != 'V' or c.geometry < .70:
            return None
        c.status='REVIEW - STORAGE VESSEL'
        c.score = float(c.geometry * .68)
        return c
    if drum:
        c.status='DRUM'
        c.score=float(min(1, .74*c.geometry+.26))
    elif separator:
        c.status='SEPARATOR'
        c.score=float(min(1, .72*c.geometry+.28))
    elif vessel and prefix=='V':
        c.status='VESSEL'
        c.score=float(min(1,.80*c.geometry+.20))
    elif prefix=='V' and c.geometry >= .64:
        c.status='VESSEL'
        c.score=float(.85*c.geometry)
    elif c.geometry >= .76:
        c.status='REVIEW - NO RELIABLE TAG'
        c.score=float(c.geometry*.68)
    else:
        return None
    return c

def merge_duplicate_fragments(candidates):

    ordered=sorted(candidates,key=lambda c:(c.tag,c.direction,c.box[1],c.box[0]))
    groups=[]
    for c in ordered:
        if not c.tag.startswith('V'):
            groups.append([c]);continue
        target=None
        for g in groups:
            anchor=g[0]
            if anchor.tag!=c.tag or anchor.direction!=c.direction:continue
            b=anchor.box; a=c.box
            if c.direction=='vertical':
                center_dist=abs((a[0]+a[2])/2-(b[0]+b[2])/2)
                width=max(1,max(a[2]-a[0],b[2]-b[0]))
                gap=max(0,max(a[1],b[1])-min(a[3],b[3]))
                if center_dist<=max(6,width*.18) and gap<=max(12,width*.33):
                    target=g;break
            else:
                center_dist=abs((a[1]+a[3])/2-(b[1]+b[3])/2)
                height=max(1,max(a[3]-a[1],b[3]-b[1]))
                gap=max(0,max(a[0],b[0])-min(a[2],b[2]))
                if center_dist<=max(7,height*.20) and gap<=max(15,height*.33):
                    target=g;break
        if target is None:groups.append([c])
        else:target.append(c)
    merged=[]
    for g in groups:
        if len(g)==1:
            merged.append(g[0]);continue
        left=min(c.box[0] for c in g); top=min(c.box[1] for c in g)
        right=max(c.box[2] for c in g); bottom=max(c.box[3] for c in g)
        selected=max(g,key=lambda c:(c.status in ('DRUM','SEPARATOR','VESSEL'),c.score))
        selected.box=(left,top,right,bottom)
        selected.parts=max(c.parts for c in g)
        merged.append(selected)
    return merged

def nonmax(candidates):
    result=[]
    ordered=sorted(candidates,key=lambda c:(c.status in {'DRUM','SEPARATOR','VESSEL'},c.score,box_area(c.box)),reverse=True)
    for c in ordered:
        if any(iou(c.box,d.box)>.30 or
               (c.box[0]>=d.box[0]-4 and c.box[1]>=d.box[1]-4
                and c.box[2]<=d.box[2]+4 and c.box[3]<=d.box[3]+4)
               for d in result):
            continue
        result.append(c)
    return sorted(result,key=lambda c:(c.box[1],c.box[0]))

def draw_detections(img,candidates):
    res=img.copy()
    for j,c in enumerate(candidates,1):
        if c.status not in {'DRUM','SEPARATOR','VESSEL'} and not SHOW_REVIEW:
            continue
        x1,y1,x2,y2=c.box
        color=(180,85,0) if c.status in {'DRUM','SEPARATOR','VESSEL'} else (0,170,255)
        cv2.rectangle(res,(x1,y1),(x2,y2),color,5)
        label=f'{c.tag or "Vessel "+str(j)} | {c.status if len(c.status)<10 else "REVIEW"}'
        cv2.putText(res,label,(max(0,x1-10),max(22,y1-10)),
                    cv2.FONT_HERSHEY_SIMPLEX,.45,color,1,cv2.LINE_AA)
    return res

COLUMN_WORDS = re.compile(r"\b(COLUMN|FRACTIONATOR|FRACTIONATION|STRIPPER|ABSORBER|CONTACTOR|ONTACTOR|STABILIZER|STABIUZER|TOWER|SPLITTER)\b")
REACTOR_WORDS = re.compile(r"\b(REACTOR|HYDROTREATER)\b")
DRUM_WORDS = re.compile(r"\b(DRUM|ORUM|ACCUMULATOR|RECEIVER|KNOCKOUT|KNOCK.OUT|REFLUX)\b")
SEP_WORDS = re.compile(r"\b(SEPARATOR|COALESCER|SCRUBBER)\b")
OTHER_WORDS = re.compile(r"\b(FURNACE|COOLER|EXCHANGER|PUMP|COMPRESSOR|FILTER|TANK|SILO|VESSEL GENERATOR|STEAM GENERATOR)\b")

def _overlap(a,b):
    x=max(0,min(a[2],b[2])-max(a[0],b[0]))
    y=max(0,min(a[3],b[3])-max(a[1],b[1]))
    area=x*y
    aa=max(1,(a[2]-a[0])*(a[3]-a[1]))
    bb=max(1,(b[2]-b[0])*(b[3]-b[1]))
    return area/max(1,aa+bb-area), area/min(aa,bb)

def _candidate_tag(words, box, image_shape, preferred_prefix=None):

    H,W=image_shape[:2]
    l,t,r,b=box
    xc=(l+r)/2; ww=r-l; hh=b-t
    header_tags={normalize_tag(p['s']) for p in words
                 if .025*H<=p['cy']<=.059*H}
    options=[]
    for token in words:
        y=token['cy'];x=token['cx']

        if y<t-max(28,.16*hh) or y>b+max(55,.23*hh):continue
        if abs(x-xc)>max(68,ww*.95):continue
        tag=normalize_tag(token['s'])
        if not tag:
            raw=re.sub(r'[^A-Z0-9]','',token['s'].upper())
            if re.fullmatch(r'1[0-9OILSB]{5}',raw):
                candidate='V'+raw.translate(str.maketrans({'O':'0','I':'1','L':'1','S':'5','B':'8'}))
                if candidate in header_tags:tag=candidate
        if not tag or not tag.startswith(('V','R','TK')):continue
        d=abs(x-xc)/max(32,ww)+max(0,t-y,y-b)/max(24,.22*hh)
        if preferred_prefix and tag.startswith(preferred_prefix):d-=.15

        if y> b+10:d+=.06
        options.append((d,tag))
    if not options:return ''
    score,tag=min(options)
    return tag if score<=1.75 else ''

def _heading(words,box,image_shape,tag=''):

    H,W=image_shape[:2]
    xc=(box[0]+box[2])/2
    width=max(46,min(100,(box[2]-box[0])*.75))
    near=[p for p in words if abs(p['cx']-xc)<=width and .027*H<=p['cy']<=.065*H]
    near.sort(key=lambda p:(round(p['cy']/7),p['cx']))
    text=' '.join(p['s'] for p in near)
    return text

def _semantic_for_box(words,box,shape,tag=''):
    H,W=shape[:2]
    l,t,r,b=box
    ww=r-l;hh=b-t;xc=(l+r)/2

    nearby=[q for q in words if abs(q['cx']-xc)<max(48,ww*.80) and
             t-max(18,hh*.12)<=q['cy']<=b+max(27,hh*.14)]
    direct=' '.join(q['s'] for q in nearby)
    heading=vessel_heading_text(words,box,tag,shape) if tag else ''
    if not heading:
        heading=_heading(words,box,shape,tag)
    return direct,heading

def recover_towers_from_vessel_primitives(geometric,words,img_shape,ink):

    H,W=img_shape[:2]
    vertical=[c for c in geometric if c.direction=='vertical' and
              c.geometry>=.69 and c.box[3]-c.box[1]>=max(70,H*.05)]
    generated=[]

    boxes=[(c.box,c.geometry,c.shape) for c in vertical]
    for i,c in enumerate(vertical):
        for d in vertical[i+1:]:
            a=c.box;b=d.box
            xca=(a[0]+a[2])/2; xcb=(b[0]+b[2])/2
            wa=a[2]-a[0]; wb=b[2]-b[0]
            vertical_overlap=max(0,min(a[3],b[3])-max(a[1],b[1]))
            if vertical_overlap<max(7,.10*min(a[3]-a[1],b[3]-b[1])):continue
            if abs(xca-xcb)>max(7,.15*max(wa,wb)):continue
            if max(wa,wb)/max(1,min(wa,wb))>2.3:continue
            union=(min(a[0],b[0]),min(a[1],b[1]),max(a[2],b[2]),max(a[3],b[3]))
            if union not in [t[0] for t in boxes]:
                boxes.append((union,max(c.geometry,d.geometry),'joined stepped body'))
    for box,geometry,shape in boxes:
        w=box[2]-box[0];h=box[3]-box[1]
        if h/max(w,1)<2.0 or h>H*.40:continue
        if stacked_instrument_bubbles(ink,box):continue
        tag=_candidate_tag(words,box,img_shape)
        direct,heading=_semantic_for_box(words,box,img_shape,tag)
        text=' '.join(re.findall(r'[A-Z0-9]+',(direct+' '+heading).upper()))
        valid=bool(COLUMN_WORDS.search(text) or 'STABIUZER' in text or
                   'STABIIZER' in text or (tag.startswith('R') and REACTOR_WORDS.search(text)))
        disqualifier=bool((DRUM_WORDS.search(text) or SEP_WORDS.search(text)) and not COLUMN_WORDS.search(text))
        if not valid or disqualifier:continue
        if SEP_WORDS.search(text) and not COLUMN_WORDS.search(direct):continue
        typ='REACTOR' if tag.startswith('R') or REACTOR_WORDS.search(text) else 'COLUMN/TOWER'
        generated.append({'box':box,'type':typ,'tag':tag,'score':float(min(.87,.62+.18*geometry)),
              'source':'recovered_tower_geometry','shape':shape,
              'evidence':f'vertical vessel contour with column description; H/W={h/max(w,1):.2f}',
              'text':text[:130]})
    return generated

def _classify_tower(c,words,img_shape):
    box=c['box']
    tag=_candidate_tag(words,box,img_shape)
    direct,heading=_semantic_for_box(words,box,img_shape,tag)

    text=direct+' '+heading

    if tag.startswith('R') or REACTOR_WORDS.search(text):
        typ='REACTOR'
    elif DRUM_WORDS.search(text) and not COLUMN_WORDS.search(text):
        typ='REVIEW'
    elif SEP_WORDS.search(text) and not COLUMN_WORDS.search(text):
        typ='REVIEW'
    else:
        typ='COLUMN/TOWER'
    score=float(min(.95, .60+.06*min(c['regions'],5)
                    +.14*min(c['top_cap']['score'],c['bottom_cap']['score'])))
    return {'box':box,'type':typ,'tag':tag,'score':score,'source':'tower_geometry',
            'shape':'stepped' if c.get('stepped') else 'uniform',
            'evidence':f"H/W={c['aspect']:.2f}, regions={c['regions']}, caps={c['top_cap']['score']:.2f}/{c['bottom_cap']['score']:.2f}",
            'text':(direct+' '+heading).strip()[:130]}

def _classify_vessel(c):
    typ=c.status if c.status in ('DRUM','SEPARATOR','VESSEL') else 'REVIEW'
    return {'box':c.box,'type':typ,'tag':c.tag,'score':float(c.score or c.geometry),
            'source':'vessel_geometry','shape':c.shape,
            'evidence':f"geometry={c.geometry:.2f}, curved={c.curved:.2f}, parts={c.parts}",
            'text':c.label[:130]}

def resolve_conflicts(items):

    def rank(c):
        typed = c['type']!='REVIEW'
        tagged = bool(c['tag'])

        semantic = bool(re.search(r'\b(COLUMN|STRIPPER|ABSORBER|FRACTIONATOR|TOWER|DRUM|SEPARATOR|REACTOR)\b',
                                  c.get('text','').upper()))
        return (typed,tagged and semantic,tagged,c['score'])
    items=sorted(items,key=rank,reverse=True)
    keep=[]
    for item in items:
        overlaps=[k for k in keep if _overlap(item['box'],k['box'])[0]>.27 or
                  _overlap(item['box'],k['box'])[1]>.70]
        if not overlaps:
            keep.append(item)
            continue
        existing=overlaps[0]

        if rank(item)>rank(existing) and item['type']!='REVIEW':
            keep.remove(existing);keep.append(item)
        elif not existing['tag'] and item['tag'] and item['type']==existing['type']:
            existing['tag']=item['tag']
    return sorted(keep,key=lambda a:(a['box'][1],a['box'][0]))

def draw_unified(img,dets, display_scale=1.0):
    palette={'TANK':(165,50,165),'COLUMN/TOWER':(0,145,30),'REACTOR':(110,75,170),
             'DRUM':(220,105,20),'SEPARATOR':(225,150,0),
             'VESSEL':(170,75,0),'REVIEW':(0,165,245)}
    out=img.copy()
    for i,d in enumerate(dets,1):
        if d['type']=='REVIEW' and not SHOW_REVIEW:continue
        x1,y1,x2,y2=d['box']; color=palette[d['type']]
        stroke=max(5,int(round(5.0*display_scale)))
        fontscale=max(.38,.45*display_scale)
        cv2.rectangle(out,(x1,y1),(x2,y2),color,stroke)
        txt=f"{i:02d} {d['type']} {d['tag']}".strip()
        cv2.putText(out,txt,(max(1,x1-int(3*display_scale)),max(int(22*display_scale),y1-int(9*display_scale))),
                    cv2.FONT_HERSHEY_SIMPLEX,fontscale,color,max(1,int(round(1.4*display_scale))),cv2.LINE_AA)
    return out

from functools import lru_cache
tank_INPUT_DIR = INPUT_DIR
tank_PFD_FILENAME = PFD_FILENAME
tank_OUTPUT_DIR = OUTPUT_DIR
tank_PROCESS_REGION = (0.025,0.072,0.77,0.755)
tank_USE_OCR = USE_OCR
tank_SHOW_REVIEW = SHOW_REVIEW
tank_SAVE_PROPOSALS = False
tank_TESSERACT_EXE = TESSERACT_EXE
tank_MIN_CONTOUR_AREA = 240
tank_MIN_BODY_WIDTH_FRAC = 0.018

def tank_find_tesseract_executable():

    if tank_TESSERACT_EXE:
        p = Path(tank_TESSERACT_EXE).expanduser()
        if p.is_file():
            return p
        print(f"Tesseract override not found: {p}")
    user_home = Path(os.environ.get('USERPROFILE') or Path.home())
    desktop_dirs = [
        tank_INPUT_DIR.parent,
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
def tank_ocr_available():

    if not tank_USE_OCR:
        print('OCR manually disabled; generic tank/drum shapes need review.')
        return False
    try:
        import pytesseract
    except ImportError:
        print('OCR disabled: install Python wrapper with pip install pytesseract')
        return False
    executable = tank_find_tesseract_executable()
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

def tank_clean_tag_text(raw):

    txt = re.sub(r'[^A-Z0-9]', '', str(raw).upper().replace('¥', 'V'))
    if re.fullmatch(r'K[0-9OIL]{5,}[A-D]?', txt):
        txt = 'T' + txt
    match = re.search(r'(TK|V)([0-9OIL]{5,})([A-D]?)', txt)
    if match:
        digits = match.group(2).translate(str.maketrans({'O':'0','I':'1','L':'1'}))
        return match.group(1) + digits + match.group(3)
    return txt

@dataclass
class tank_Primitive:
    box: tuple[int, int, int, int]
    area: float
    kind: str
    fill: float
    top_width: float
    bottom_width: float

@dataclass
class tank_Detection:
    box: tuple[int,int,int,int]
    kind: str
    status: str
    tag: str
    score: float
    method: str

def tank_read_image(path: Path):
    image = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Cannot read PFD: {path}")
    return image

def tank_save_png(path: Path, image):
    ok, buffer = cv2.imencode('.png', image)
    if not ok:
        raise OSError(f"Cannot write image: {path}")
    buffer.tofile(str(path))

def tank_prepare(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3,3), 0)
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((2,2),np.uint8))
    return ink

def tank_rect_center(b):
    return ((b[0]+b[2])/2, (b[1]+b[3])/2)

def tank_rect_union(*boxes):
    return (min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes))

def tank_width(b): return b[2]-b[0]
def tank_height(b): return b[3]-b[1]

def tank_shape_widths(cnt, box):
    x,y,x2,y2=box
    w=x2-x;h=y2-y
    local=np.zeros((h,w),np.uint8)
    cv2.drawContours(local,[cnt-np.array([[[x,y]]],np.int32)],-1,255,cv2.FILLED)
    def mean_width(start, end):
        ys=np.arange(max(0,round(h*start)),min(h,round(h*end)))
        if not len(ys): return 0.0
        return float(np.median([(local[k]>0).sum()/max(1,w) for k in ys]))
    return mean_width(.08,.20),mean_width(.80,.92)

def tank_build_primitives(ink):
    H,W=ink.shape
    x0,y0,x1,y1=tank_PROCESS_REGION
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
        if area<max(tank_MIN_CONTOUR_AREA,0.00009*H*W): continue
        fill=area/(w*h)
        if fill<.22: continue
        tw,bw=tank_shape_widths(cnt,b)
        aspect=h/max(1,w)
        kind=None

        if w>=W*.025 and .11<=aspect<=.9 and tw<=.46 and bw>=.70 and bw-tw>=.30:
            kind='ROOF'

        elif w>=W*.025 and .13<=aspect<=1.2 and tw>=.73 and tw-bw>=.19 and bw<=.73:
            kind='HOPPER'

        elif w>=W*tank_MIN_BODY_WIDTH_FRAC and h>=H*.023 and fill>=.84 and .35<=aspect<=8.0:
            kind='BODY'

        elif w>=W*.04 and 1.7<=w/max(1,h)<=6.5 and fill>=.74:
            kind='BULLET'
        elif min(w,h)>=max(36,H*.035) and .75<=aspect<=1.35 and .62<=fill<=.84:
            kind='ROUND'
        if kind:
            primitives.append(tank_Primitive(b,area,kind,fill,tw,bw))

    result=[]
    for p in sorted(primitives,key=lambda z:z.area,reverse=True):
        if any(p.kind==q.kind and tank_iou(p.box,q.box)>.85 for q in result):continue
        result.append(p)
    return result

def tank_iou(a,b):
    left=max(a[0],b[0]);top=max(a[1],b[1]);right=min(a[2],b[2]);bottom=min(a[3],b[3]);
    inter=max(0,right-left)*max(0,bottom-top)
    return inter/max(1,tank_width(a)*tank_height(a)+tank_width(b)*tank_height(b)-inter)

def tank_component_match(body,other,where):
    b=body.box;q=other.box
    wb=tank_width(b);wq=tank_width(q)
    center_delta=abs(tank_rect_center(b)[0]-tank_rect_center(q)[0])
    if center_delta>max(wb,wq)*.085: return False
    if min(wb,wq)/max(wb,wq)<.78:return False
    if where=='bottom':
        return -9 <= q[1]-b[3] <= max(13,wb*.12)
    return -max(13,wb*.12)<=b[1]-q[3]<=9

def tank_wall_segments(ink):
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

def tank_match_open_tank_walls(ink,lines,hopper):

    b=hopper.box;w=tank_width(b);top=b[1]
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

def tank_ocr_words(image):
    if not tank_ocr_available():return []
    try:
        import pytesseract
        from pytesseract import Output
        H,W=image.shape[:2]
        x0,y0,x1,y1=tank_PROCESS_REGION
        ox,oy=round(W*x0),round(H*y0)
        crop=image[oy:round(H*y1),ox:round(W*x1)]
        crop=cv2.resize(crop,None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC)
        data=pytesseract.image_to_data(crop,config='--psm 11',output_type=Output.DICT)
        words=[]
        for i,raw in enumerate(data['text']):
            if not str(raw).strip():continue
            txt=tank_clean_tag_text(raw)
            if not txt:continue
            words.append({'text':txt,
                    'x':ox+data['left'][i]/2,'y':oy+data['top'][i]/2,
                    'w':data['width'][i]/2,'h':data['height'][i]/2})
        return words
    except Exception as exc:
        print('OCR unavailable:',str(exc).splitlines()[0])
        return []

def tank_nearest_equipment_tag(words,box):

    cx,cy=tank_rect_center(box)
    w=tank_width(box);h=tank_height(box)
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

def tank_has_storage_word(words,box):
    x1,y1,x2,y2=box
    W=x2-x1;H=y2-y1
    matching={'TANK','TANKS','STORAGE','WATERSETTLING','SETTLING','DEWATERING','BIN','BINS'}
    for p in words:
        if p['text'] not in matching:continue
        x=p['x']+p['w']/2;y=p['y']+p['h']/2
        if x1-W*.25<=x<=x2+W*.25 and y1-H*.1<=y<=y2+H*.18:
            return True
    return False

def tank_compose_candidates(ink,primitives):
    bodies=[p for p in primitives if p.kind=='BODY']
    hoppers=[p for p in primitives if p.kind=='HOPPER']
    roofs=[p for p in primitives if p.kind=='ROOF']
    candidates=[]
    paired_hoppers=set()

    for body in bodies:
        bottoms=[p for p in hoppers if tank_component_match(body,p,'bottom')]
        if not bottoms:continue
        base=min(bottoms,key=lambda p:abs(p.box[1]-body.box[3]))
        paired_hoppers.add(id(base))
        top_roofs=[p for p in roofs if tank_component_match(body,p,'top')]
        roof=min(top_roofs,key=lambda p:abs(body.box[1]-p.box[3])) if top_roofs else None
        box=tank_rect_union(body.box,base.box,*( [roof.box] if roof else []))
        kind='ROOFED HOPPER / DEWATERING BIN' if roof else 'SETTLING / HOPPER-BOTTOM TANK'
        candidates.append((box,kind,'body+hopper'+('+roof' if roof else ''),.86 if roof else .83))

    lines=tank_wall_segments(ink)
    for hopper in hoppers:
        if id(hopper) in paired_hoppers:continue
        box=tank_match_open_tank_walls(ink,lines,hopper)
        if box:
            candidates.append((box,'OPEN-TOP HOPPER-BOTTOM TANK','paired vertical walls + V-bottom',.83))

    for i,a in enumerate(bodies):
        for b in bodies[i+1:]:
            upper,lower=sorted([a,b],key=lambda p:p.box[1])
            aw,bw=tank_width(upper.box),tank_width(lower.box)
            ah,bh=tank_height(upper.box),tank_height(lower.box)
            if min(aw,bw)/max(aw,bw)<.85:continue
            if abs(tank_rect_center(upper.box)[0]-tank_rect_center(lower.box)[0])>max(aw,bw)*.1:continue
            gap=lower.box[1]-upper.box[3]
            if not max(5,ah*.09)<=gap<=max(24,ah*1.0):continue
            if min(ah,bh)/max(ah,bh)<.72:continue
            box=tank_rect_union(upper.box,lower.box)

            if tank_height(box)/max(1,tank_width(box))>2.5:continue
            if max(ah/aw,bh/bw)>1.30:continue
            if gap/max(1,min(ah,bh))>.85:continue
            candidates.append((box,'RECTANGULAR CHEMICAL STORAGE PACKAGE','stacked matching tanks',.80))

    for p in primitives:
        b=p.box
        if tank_width(b)/max(1,tank_height(b))>=1.9 and p.fill>=.945 and tank_width(b)>=ink.shape[1]*.043:
            if p.kind in ('BODY','BULLET'):
                candidates.append((b,'HORIZONTAL CYLINDRICAL VESSEL','capsule/round ends',.57))

    for p in primitives:
        b=p.box
        if p.kind=='BODY' and .62<=tank_height(b)/max(1,tank_width(b))<=6.5:
            candidates.append((b,'FLAT / DOMED / VERTICAL TANK (TAG REQUIRED)',
                               'enclosed body + TK tag',.50))
        elif p.kind=='ROUND':
            candidates.append((b,'SPHERICAL STORAGE TANK (TAG REQUIRED)',
                               'round silhouette + TK tag',.51))
    return candidates

def tank_local_tag_ocr(image,box):

    if not tank_ocr_available(): return ''
    try:
        import pytesseract
        H,W=image.shape[:2]
        l,t,r,b=box; ww=tank_width(box); hh=tank_height(box)
        crop=image[max(0,b-7):min(H,b+max(42,int(.8*hh))),
                   max(0,l-int(.6*ww)):min(W,r+int(.6*ww))]
        if not crop.size: return ''
        gray=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY)
        gray=cv2.resize(gray,None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC)
        raw=pytesseract.image_to_string(gray,config='--psm 11').upper()

        for token in re.split(r'\s+', raw):
            clean=tank_clean_tag_text(token)
            match=re.fullmatch(r'(TK\d{5,}[A-D]?|V\d{5,}[A-D]?)',clean)
            if match:
                return match.group(1)
        return ''
    except Exception:
        return ''

def tank_validate_candidates(candidates,words,image):
    out=[]
    for box,kind,method,raw_score in candidates:
        tag=tank_nearest_equipment_tag(words,box)
        if not tag and kind in ('RECTANGULAR CHEMICAL STORAGE PACKAGE','HORIZONTAL CYLINDRICAL VESSEL'):
            tag=tank_local_tag_ocr(image,box)
        confirmed_tk=tag.startswith('TK')
        has_word=tank_has_storage_word(words,box)

        bw=tank_width(box); bh=tank_height(box)
        if bw<max(30,image.shape[1]*.014):
            continue
        if kind != 'HORIZONTAL CYLINDRICAL VESSEL' and bh<max(44,image.shape[0]*.031):
            continue
        if ('TAG REQUIRED' in kind and bw/max(1,bh)>2.4):
            continue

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

            if tank_height(box)/max(1,tank_width(box))>2.8:continue
            status='TANK' if confirmed_tk or has_word else 'REVIEW'
        score=min(.99,raw_score+(.12 if confirmed_tk else .04 if has_word else 0))
        out.append(tank_Detection(box,kind,status,tag,round(score,3),method))

    out.sort(key=lambda d:(d.status=='TANK',d.score,tank_width(d.box)*tank_height(d.box)),reverse=True)
    accepted=[]
    for d in out:
        if any(tank_iou(d.box,e.box)>.43 or tank_inside_overlap(d.box,e.box)>.72 for e in accepted): continue
        accepted.append(d)
    return sorted(accepted,key=lambda d:(d.box[1],d.box[0]))

def tank_inside_overlap(a,b):
    inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return inter/max(1,min(tank_width(a)*tank_height(a),tank_width(b)*tank_height(b)))

def tank_detect(image):
    ink=tank_prepare(image)
    primitives=tank_build_primitives(ink)
    words=tank_ocr_words(image)
    raw=tank_compose_candidates(ink,primitives)
    candidates=tank_validate_candidates(raw,words,image)
    return candidates,primitives,ink,words

def _tank_tag_with_suffix(d, words):

    tag=d.tag
    if not re.fullmatch(r'TK[0-9]{5,}',tag or ''):
        return tag
    x1,y1,x2,y2=d.box
    refs=[w for w in words if w['text']==tag and x1<=w['x']+w['w']/2<=x2
          and y1<=w['y']+w['h']/2<=y2]
    for r in refs:
        matches=[w for w in words if w['text'] in ('A','B','C','D')
                 and 1 <= w['x']-(r['x']+r['w']) <= 11
                 and abs((w['y']+w['h']/2)-(r['y']+r['h']/2)) <= 7]
        if matches:
            suffix=min(matches,key=lambda q:q['x']-(r['x']+r['w']))['text']
            return tag+suffix
    return tag

def _recover_missing_v_tag(words, box):

    x1,y1,x2,y2=box
    w=x2-x1;h=y2-y1
    proposals=[]
    for p in words:
        raw=re.sub(r'[^0-9]','',p['s'])
        if not re.fullmatch(r'1[0-9]{5}',raw):
            continue
        cx,cy=p['cx'],p['cy']
        dx=max(0,x1-cx,cx-x2)
        dy=max(0,y1-cy,cy-y2)
        if dx>max(76,w*.95) or dy>max(38,h*.18):
            continue
        proposals.append((dx/max(28,w)+dy/max(20,h),'V'+raw))
    return min(proposals)[1] if proposals and min(proposals)[0]<1.0 else ''

def working_image_and_scale(original):

    H,W=original.shape[:2]
    desired=min(ANALYSIS_WIDTH,W) if not UPSCALE_SMALL else ANALYSIS_WIDTH
    if W==desired:
        return original,1.0,1.0
    factor=desired/float(W)
    if W<desired and factor>2.0:
        factor=2.0
    nW=max(1,round(W*factor));nH=max(1,round(H*factor))
    working=cv2.resize(original,(nW,nH),interpolation=cv2.INTER_AREA if factor<1 else cv2.INTER_CUBIC)
    return working,W/float(nW),H/float(nH)

def back_to_native(result, sx, sy, native_size):
    H,W=native_size[:2]
    transformed=[]
    for d in result:
        l,t,r,b=d['box']
        dd=dict(d)
        dd['box']=(max(0,min(W,int(round(l*sx)))),
                   max(0,min(H,int(round(t*sy)))),
                   max(0,min(W,int(round(r*sx)))),
                   max(0,min(H,int(round(b*sy)))))
        transformed.append(dd)
    return transformed

def promote_review_vessel_from_header(c, words, image_shape):

    if not c.status.startswith('REVIEW') or c.direction!='vertical' or c.geometry<.90:
        return c
    H,W=image_shape[:2]
    left,top,right,bottom=c.box
    cx=(left+right)/2.0
    bw=right-left

    possibles=[]
    for word in words:
        if not (.025*H <= word['cy'] <= .060*H):
            continue
        tag=normalize_tag(word['s'])
        if not re.fullmatch(r'V\d{6}[A-D]?',tag):
            continue
        dx=abs(word['cx']-cx)
        if dx>max(125,2.65*bw):
            continue
        near_title=' '.join(q['s'] for q in words
            if abs(q['cx']-word['cx'])<80 and .034*H<=q['cy']<=.085*H)
        is_drum=bool(re.search(r'\b(DRUM|DECOKING|KNOCKOUT|RECEIVER|ACCUMULATOR)\b',near_title))
        is_sep=bool(re.search(r'\b(SEPARATOR|SCRUBBER|COALESCER)\b',near_title))
        if not (is_drum or is_sep):
            continue

        possibles.append((dx,tag,'DRUM' if is_drum else 'SEPARATOR',near_title))
    if not possibles:
        return c
    possibles.sort(key=lambda a:a[0])
    if len(possibles)>1 and possibles[1][0]-possibles[0][0]<max(20,.5*bw):
        return c
    dx,tag,typ,caption=possibles[0]
    c.tag=tag
    c.status=typ
    c.score=max(.82,min(.95,.76*c.geometry+.15))
    c.label='header-confirmed '+caption[:100]
    return c

@dataclass(frozen=True)
class EquipmentTag:
    value: str
    box: tuple[int,int,int,int]
    source: str = 'page_ocr'

    @property
    def cx(self): return .5*(self.box[0]+self.box[2])

    @property
    def cy(self): return .5*(self.box[1]+self.box[3])

def strict_equipment_tag(raw):

    clean=re.sub(r'[^A-Z0-9]', '', str(raw).upper())

    m=re.fullmatch(r'(TK|V|R|T)([0-9OILSB]{6})([A-D]?)',clean)
    if not m:return ''
    digits=m.group(2).translate(str.maketrans({'O':'0','I':'1','L':'1','S':'5','B':'8'}))

    if not digits.startswith('1'):return ''
    return m.group(1)+digits+m.group(3)

def collect_local_equipment_tags(words, image_shape):

    H,W=image_shape[:2]
    local=[p for p in words if .082*H < p['cy'] < .755*H
           and .025*W < p['cx'] < .775*W]
    seen={}
    def insert(value,box,source):
        if not value:return
        t=EquipmentTag(value,tuple(map(int,box)),source)
        key=(value,round(t.cx/6),round(t.cy/6))
        if key not in seen or (source=='page_ocr' and seen[key].source!='page_ocr'):
            seen[key]=t
    for p in local:
        insert(strict_equipment_tag(p['s']),p['box'],'page_ocr')

    for p in local:
        first=re.sub(r'[^A-Z]','',p['s'].upper())
        if first not in ('V','R','T','TK'):continue
        for q in local:
            if q is p:continue
            if not (0<=q['box'][0]-p['box'][2]<=max(18,(p['box'][3]-p['box'][1])*.7)):
                continue
            if abs(p['cy']-q['cy'])>max(5,.6*(p['box'][3]-p['box'][1])):
                continue
            tag=strict_equipment_tag(first+q['s'])
            if tag:
                box=(p['box'][0],min(p['box'][1],q['box'][1]),
                     q['box'][2],max(p['box'][3],q['box'][3]))
                insert(tag,box,'joined_ocr')

    return sorted(seen.values(),key=lambda t:(t.cy,t.cx,t.value))

def tag_roi(tag, image_shape):
    H,W=image_shape[:2]
    dx=max(75, int(W*TAG_ROI_X_FRAC))
    dy=max(70, int(H*TAG_ROI_Y_FRAC))
    return (max(0,int(tag.cx-dx)), max(0,int(tag.cy-dy)),
            min(W,int(tag.cx+dx)), min(H,int(tag.cy+dy)))

def tag_shape_proximity(tag,box, image_shape):

    l,t,r,b=box; w=r-l; h=b-t
    dx=max(0.,l-tag.cx,tag.cx-r)
    dy=max(0.,t-tag.cy,tag.cy-b)
    if dx>max(42, min(82,w*.65)) or dy>max(35, min(65,h*.30)):
        return None

    roi=tag_roi(tag,image_shape)
    _,intersection_fraction=_overlap(roi,box)
    if intersection_fraction<.22:
        return None
    distance=float(np.hypot(dx/max(24,min(70,w*.55)),
                            dy/max(22,min(53,h*.25))))
    if distance>1.75:return None
    inside=(l<=tag.cx<=r and t<=tag.cy<=b)

    bonus=.13 if inside else .03 if (tag.cy>=b and dy<20) else 0.
    return float(max(0.,min(1.,1.0-.27*distance+bonus)))

def v5_geometry_pool(columns, column_reviews, vessel_shapes, tank_shapes, image_shape, ink):

    pool=[]
    for c in columns+column_reviews:
        if 'top_cap' not in c or 'bottom_cap' not in c:continue
        if min(c['top_cap']['score'],c['bottom_cap']['score'])<.78:continue
        if c['regions']<2 or c['aspect']<2.15:continue
        pool.append({'box':c['box'],'geometry':min(.99,.60+.07*min(5,c['regions'])
                    +.14*min(c['top_cap']['score'],c['bottom_cap']['score'])),
                    'type':'COLUMN/TOWER','shape':'column contour, paired caps',
                    'source':'tag_near_column_geometry'})
    for c in vessel_shapes:
        if c.geometry<TAG_MIN_GEOMETRY:continue
        if stacked_instrument_bubbles(ink,c.box):continue
        box=c.box; w=box[2]-box[0]; h=box[3]-box[1]
        if min(w,h)<13 or max(w,h)/max(1,min(w,h))<1.2:continue
        if c.shape=='rounded-top conical-bottom vessel':
            typ='DRUM'
        else:
            typ='COLUMN/TOWER' if (c.direction=='vertical' and h/w>3.1 and c.parts>=4) else 'VESSEL'
        pool.append({'box':box,'geometry':c.geometry,'type':typ,
                     'shape':c.shape,'source':'tag_near_vessel_geometry'})
    for c in tank_shapes:
        box,kind,method,score=c
        if score<.73 or 'TAG REQUIRED' in kind:continue
        w=box[2]-box[0];h=box[3]-box[1]
        if w<32 or h<40 or w/h>2.8 or h/w>4.5:continue
        pool.append({'box':box,'geometry':min(.99,score),'type':'TANK',
                     'shape':kind,'source':'tag_near_tank_geometry'})

    pool.sort(key=lambda d:d['geometry'],reverse=True)
    kept=[]
    for d in pool:
        if any(d['type']==q['type'] and _overlap(d['box'],q['box'])[0]>.83 for q in kept):
            continue
        kept.append(d)
    return kept

def allowed_tag_type(tag, typ):
    if tag.startswith('TK'):return typ=='TANK'
    if tag.startswith('R'):return typ in {'COLUMN/TOWER','REACTOR'}
    if tag.startswith('T'):return typ=='COLUMN/TOWER'
    if tag.startswith('V'):return typ in {'COLUMN/TOWER','VESSEL','DRUM','SEPARATOR'}
    return False

def crop_ocr_tags_around_geometry(image, pool, existing_tags):

    try:
        import pytesseract
    except ImportError:
        return []
    H,W=image.shape[:2]

    selected=[]
    for c in sorted(pool,key=lambda z:z['geometry'],reverse=True):
        if c['geometry']<.84:continue
        if any(_overlap(c['box'],v['box'])[0]>.72 for v in selected):continue
        selected.append(c)
        if len(selected)>=MAX_TAG_CROP_OCR:break
    found=[]
    for shape in selected:
        l,t,r,b=shape['box'];bw=r-l
        pad=max(60,int(.80*bw))
        xa=max(0,l-pad);xb=min(W,r+pad)
        for yoff,extend in ((2,56),(8,50)):
            ya=max(0,b+yoff);yb=min(H,b+extend)
            if yb-ya<12 or xb-xa<20:continue

            gray=cv2.cvtColor(image[ya:yb,xa:xb],cv2.COLOR_BGR2GRAY)
            enlarged=cv2.resize(gray,None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC)
            try:
                data=pytesseract.image_to_data(enlarged,config='--oem 3 --psm 6',
                      output_type=pytesseract.Output.DICT)
            except Exception:
                break
            for i,token in enumerate(data['text']):
                tag=strict_equipment_tag(token)
                if not tag:continue
                x=int(xa+data['left'][i]/2);y=int(ya+data['top'][i]/2)
                w=max(1,int(data['width'][i]/2));h=max(1,int(data['height'][i]/2))
                possible=EquipmentTag(tag,(x,y,x+w,y+h),'local_crop_ocr')
                if tag_shape_proximity(possible,shape['box'],image.shape) is None:continue
                if any(q.value==tag and abs(q.cx-possible.cx)<16 and
                       abs(q.cy-possible.cy)<16 for q in existing_tags+found):continue
                found.append(possible)

            if any(tag_shape_proximity(q,shape['box'],image.shape) is not None
                   for q in found):break
    return found

def tag_postprocess(result, words, working, column_proposals, column_reviews,
                    vessel_proposals, binary_ink, tank_proposals, dest, stem, sx=1., sy=1.):

    tags=collect_local_equipment_tags(words,working.shape)
    pool=v5_geometry_pool(column_proposals,column_reviews,vessel_proposals,
                           tank_proposals,working.shape,binary_ink)
    cropped_tags=crop_ocr_tags_around_geometry(working,pool,tags)
    tags=sorted(tags+cropped_tags,key=lambda t:(t.cy,t.cx))
    output=[dict(r) for r in result]
    audit=[]; recovered=0; tagged=0
    if SAVE_TAG_CROPS:
        cropdir=dest/(stem+'_tag_crops')
        cropdir.mkdir(parents=True,exist_ok=True)
    for i,tag in enumerate(tags,1):
        area=tag_roi(tag,working.shape)
        x1,y1,x2,y2=area
        crop=working[y1:y2,x1:x2]
        if crop.size==0:continue
        if SAVE_TAG_CROPS:
            annotated=crop.copy()
            cv2.circle(annotated,(int(tag.cx-x1),int(tag.cy-y1)),4,(0,0,255),2)
            safe=re.sub(r'[^A-Z0-9]','',tag.value)
            save_img(cropdir/f'{i:03d}_{safe}.png',annotated)
        entry={'tag':tag.value,'tag_x':int(tag.cx),'tag_y':int(tag.cy),
               'roi_x1':x1,'roi_y1':y1,'roi_x2':x2,'roi_y2':y2,
               'status':'UNMATCHED','equipment_type':'','equipment_box':'',
               'geometry_score':'','association_score':'','source':tag.source}

        existing=[]
        for j,d in enumerate(output):
            if d['type']=='REVIEW':continue
            if not allowed_tag_type(tag.value,d['type']):continue
            prox=tag_shape_proximity(tag,d['box'],working.shape)
            if prox is None:continue
            same=(d.get('tag','')==tag.value)
            current=str(d.get('tag',''))
            if current and not same:continue
            existing.append((prox+(.28 if same else 0),j))
        existing.sort(reverse=True)
        if existing and existing[0][0]>=.47:
            _,j=existing[0]
            d=output[j]
            if not d.get('tag'):

                d['tag']=tag.value
                d['evidence']+='; tag-first local OCR association'
                tagged+=1
                entry['status']='ASSIGNED_EXISTING'
            else:
                entry['status']='CONFIRMED_EXISTING'
            entry.update(equipment_type=d['type'],equipment_box=str(d['box']),
                         geometry_score=round(float(d['score']),3),
                         association_score=round(existing[0][0],3))
            audit.append(entry)
            continue

        conflicts=[]
        for d in output:
            if d['type']=='REVIEW' or not d.get('tag') or d['tag']==tag.value:continue
            if not allowed_tag_type(tag.value,d['type']):continue
            prox=tag_shape_proximity(tag,d['box'],working.shape)
            if prox is not None and prox>.69:
                conflicts.append((prox,d))
        if conflicts:
            _,conflict=max(conflicts,key=lambda z:z[0])
            entry.update(status='CONFLICT_REVIEW',equipment_type=conflict['type'],
                         equipment_box=str(conflict['box']),
                         geometry_score=round(float(conflict['score']),3),
                         association_score=round(max(z[0] for z in conflicts),3))
            audit.append(entry)
            continue

        if tag.value.startswith('T') and not tag.value.startswith('TK'):
            audit.append(entry);continue
        options=[]
        for candidate in pool:
            if not allowed_tag_type(tag.value,candidate['type']):continue
            box=candidate['box']
            if any(_overlap(box,d['box'])[1]>.66 for d in output if d['type']!='REVIEW'):
                continue
            prox=tag_shape_proximity(tag,box,working.shape)
            if prox is None:continue
            quality=candidate['geometry']
            min_quality=.80 if candidate['type']=='COLUMN/TOWER' else TAG_MIN_GEOMETRY
            if quality<min_quality:continue
            options.append((.68*quality+.32*prox,candidate,prox))
        options.sort(key=lambda p:p[0],reverse=True)

        if not options or options[0][0]<.825:
            audit.append(entry);continue
        if len(options)>1 and options[0][0]-options[1][0]<.025 and \
           _overlap(options[0][1]['box'],options[1][1]['box'])[0]<.20:
            entry['status']='AMBIGUOUS_GEOMETRY'
            audit.append(entry);continue
        score,candidate,prox=options[0]
        typ=candidate['type']
        if tag.value.startswith('R'):typ='REACTOR'
        if tag.value.startswith('V') and typ=='VESSEL':

            heading=vessel_heading_text(words,candidate['box'],tag.value,working.shape)
            if re.search(r'\b(DRUM|ORUM|ACCUMULATOR|RECEIVER|REFLUX)\b',heading):typ='DRUM'
            elif re.search(r'\b(SEPARATOR|SCRUBBER|COALESCER)\b',heading):typ='SEPARATOR'
        if tag.value.startswith('TK'):typ='TANK'
        new={'box':candidate['box'],'type':typ,'tag':tag.value,
             'score':float(round(score,4)),'source':candidate['source'],
             'shape':candidate['shape'],
             'evidence':f'tag-first crop geometry={candidate["geometry"]:.2f}; local association={prox:.2f}',
             'text':f'{tag.value} verified by local equipment silhouette'}
        output.append(new)
        recovered+=1
        entry.update(status='RECOVERED_GEOMETRY',equipment_type=typ,
                     equipment_box=str(new['box']),geometry_score=round(candidate['geometry'],3),
                     association_score=round(score,3))
        audit.append(entry)

    output=resolve_conflicts(output)
    if SAVE_TAG_AUDIT:

        for entry in audit:
            for key,fac in [('tag_x',sx),('roi_x1',sx),('roi_x2',sx),
                            ('tag_y',sy),('roi_y1',sy),('roi_y2',sy)]:
                entry[key]=round(entry[key]*fac)
            if entry['equipment_box']:
                coords=[int(z) for z in re.findall(r'\d+',entry['equipment_box'])]
                if len(coords)==4:
                    entry['equipment_box']=str(tuple(round(v*f) for v,f in
                                                zip(coords,(sx,sy,sx,sy))))
        dest.mkdir(parents=True,exist_ok=True)
        audit_path=dest/(stem+'_v5_tag_audit.csv')
        with audit_path.open('w',newline='',encoding='utf-8-sig') as f:
            writer=csv.DictWriter(f,fieldnames=['tag','tag_x','tag_y','roi_x1','roi_y1',
                'roi_x2','roi_y2','status','equipment_type','equipment_box',
                'geometry_score','association_score','source'])
            writer.writeheader();writer.writerows(audit)
    print(f'TAG POST-PASS: {len(tags)} local equipment tags, {tagged} existing labels assigned, '
          f'{recovered} geometry proposals recovered; {len(output)} final objects')
    return output

def v6_base(tag):
    m=re.fullmatch(r'(TK|V|R|T)([0-9]{6})([A-D]?)', tag or '')
    return m.group(1)+m.group(2) if m else ''

def v6_family(tag):
    if tag.startswith('TK'): return 'TANK'
    if tag.startswith('V'): return 'V-SHELL'
    if tag.startswith('R'): return 'REACTOR'
    if tag.startswith('T'): return 'T-UNCERTAIN'
    return ''

def v6_detection_family(typ):
    if typ == 'TANK': return 'TANK'
    if typ == 'REACTOR': return 'REACTOR'
    if typ in ('COLUMN/TOWER','VESSEL','DRUM','SEPARATOR'): return 'V-SHELL'
    return ''

def v6_tag_mentions(words, img_shape):

    H,W=img_shape[:2]
    seen=set(); out=[]
    def add(tag, box, origin):
        if not tag:return
        x=(box[0]+box[2])/2; y=(box[1]+box[3])/2
        if not (.016*W<=x<=.78*W and .019*H<=y<=.77*H):return
        scope='HEADER' if y<.082*H else 'LOCAL'
        if scope=='HEADER' and y<.019*H:return
        key=(tag, round(x/8), round(y/8))
        if key in seen:return
        seen.add(key)
        out.append({'tag':tag,'scope':scope,'box':tuple(map(int,box)),
                    'source':origin, 'reference':False})
    for p in words:
        add(strict_equipment_tag(p['s']),p['box'],'page_ocr')

    for p in words:
        prefix=re.sub('[^A-Z]','',str(p['s']).upper())
        if prefix not in ('TK','V','R','T'):continue
        for q in words:
            if p is q:continue
            gap=q['box'][0]-p['box'][2]
            if not (0<=gap<=max(14,.85*(p['box'][3]-p['box'][1]))):continue
            if abs(p['cy']-q['cy'])>max(5,.5*(p['box'][3]-p['box'][1])):continue
            tag=strict_equipment_tag(prefix+str(q['s']))
            if tag:
                add(tag,(p['box'][0],min(p['box'][1],q['box'][1]),
                         q['box'][2],max(p['box'][3],q['box'][3])),'joined_ocr')

    for m in out:
        if m['scope'] != 'LOCAL':continue
        cx=(m['box'][0]+m['box'][2])/2
        cy=(m['box'][1]+m['box'][3])/2
        near=' '.join(str(p['s']).upper() for p in words
                      if abs(p['cy']-cy)<max(21,.018*H)
                      and abs(p['cx']-cx)<max(110,.071*W))
        near=re.sub(r'[^A-Z ]',' ',near)

        m['reference']=bool(re.search(r'\b(TO|FROM)\b',near)
                            and (cx>.66*W or cx<.095*W))
    return sorted(out,key=lambda d:(d['scope'],d['box'][1],d['box'][0]))

def v6_add_crop_mentions(mentions, crop_tags):

    for t in crop_tags:
        if not any(m['tag']==t.value and
                   abs((m['box'][0]+m['box'][2])/2-t.cx)<23 and
                   abs((m['box'][1]+m['box'][3])/2-t.cy)<23
                   for m in mentions):
            mentions.append({'tag':t.value,'scope':'LOCAL','box':t.box,
                             'source':t.source,'reference':False})
    return mentions

def v6_inventory(mentions, detections):

    rows=[]
    for fam in ('V-SHELL','REACTOR','TANK','T-UNCERTAIN'):
        local={m['tag'] for m in mentions if m['scope']=='LOCAL' and
               not m['reference'] and v6_family(m['tag'])==fam}
        headers={m['tag'] for m in mentions if m['scope']=='HEADER'
                 and v6_family(m['tag'])==fam}
        det=[d for d in detections if v6_detection_family(d['type'])==fam]
        tagged=[d for d in det if strict_equipment_tag(d.get('tag',''))]
        tags=[strict_equipment_tag(d.get('tag','')) for d in tagged]
        ids=set(tags)

        unique_and_complete=(len(det)==len(tagged)==len(ids))
        equivalent_ids=(local==ids)
        exact=bool(local) and unique_and_complete and equivalent_ids and len(local)==len(det)

        rows.append({'family':fam,'local_unique_ids':len(local),
                     'header_unique_ids':len(headers),'observed_unique_ids':len(local|headers),
                     'confirmed_geometry':len(det),'geometry_with_valid_tag':len(tagged),
                     'unique_assigned_ids':len(ids),'local_unmatched_ids':len(local-ids),
                     'header_only_ids':len(headers-local),
                     'tag_coverage':'ONE_TO_ONE' if exact else 'INCOMPLETE_OR_UNCERTAIN',
                     'local_ids':';'.join(sorted(local)),
                     'header_ids':';'.join(sorted(headers)),
                     'assigned_ids':';'.join(sorted(ids))})
    return rows

def v6_overlap_roi(tag, image_shape, level):

    H,W=image_shape[:2]
    x=(tag.box[0]+tag.box[2])*.5
    y=(tag.box[1]+tag.box[3])*.5
    if level==0:
        left,right,above,below=138,160,185,105
    else:
        left,right,above,below=225,240,420,240
    if tag.value.startswith('TK'):
        above=210 if level==0 else 330
    x1=max(round(.012*W),int(x-left))
    x2=min(round(.785*W),int(x+right))
    y1=max(round(.068*H),int(y-above))
    y2=min(round(.773*H),int(y+below))
    return (x1,y1,x2,y2) if x2-x1>=55 and y2-y1>=45 else None

def v6_strong_geometry_near_tag(box,tag,image_shape):

    H,W=image_shape[:2]
    l,t,r,b=box;bw=r-l;bh=b-t
    if bw<=0 or bh<=0:return None
    dx=max(0,l-tag.cx,tag.cx-r)
    dy=max(0,t-tag.cy,tag.cy-b)
    if dx>max(22,min(85,bw*.76)) or dy>max(25,min(92,bh*.34)):
        return None
    return float(max(0,1-.30*np.hypot(dx/max(30,bw*.65),
                                    dy/max(35,bh*.30))))

def v6_full_shell_check(candidate, image_shape):

    H,W=image_shape[:2]
    l,t,r,b=candidate['box'];w=r-l;h=b-t
    if l<.085*W or r>.785*W or t<.073*H or b>.765*H:return False
    if candidate['type']=='TANK':
        return w>=max(38,W*.02) and h>=max(55,H*.038)
    if candidate['type']=='COLUMN/TOWER':
        return w>=max(24,W*.012) and h>=max(95,H*.065) and h/w>=2.1
    if h>w:
        return w>=max(24,W*.011) and h>=max(58,H*.040) and h/w>=1.22
    return (w>=max(90,W*.044) and h>=max(26,H*.017)
            and w/h>=2.05)

def v6_local_geometry(image, roi, tag):

    H,W=image.shape[:2]
    xa,ya,xb,yb=roi
    sample=image[ya:yb,xa:xb]
    if not sample.size:return []
    gray=cv2.cvtColor(sample,cv2.COLOR_BGR2GRAY)
    if gray.min()>220:return []
    prepared=cv2.GaussianBlur(gray,(3,3),0)
    base=cv2.threshold(prepared,0,255,cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)[1]
    alternatives=[base]
    if V6_GEOMETRY_VARIANTS>1:
        local=cv2.adaptiveThreshold(prepared,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                    cv2.THRESH_BINARY_INV,25,9)
        alternatives.append(local)
    all_candidates=[]
    for variant,roi_ink in enumerate(alternatives[:max(1,V6_GEOMETRY_VARIANTS)]):
        ink=np.zeros((H,W),np.uint8)
        ink[ya:yb,xa:xb]=roi_ink

        raw=candidate_contours(ink)
        if tag.value.startswith('TK'):
            tank_bits=tank_build_primitives(ink)
            tank_raw=tank_compose_candidates(ink,tank_bits)
            for box,kind,method,sc in tank_raw:
                bw=box[2]-box[0];bh=box[3]-box[1]
                if bw<max(32,W*.017) or bh<max(44,H*.03):continue
                if 'TAG REQUIRED' in kind:

                    contained=box[0]<=tag.cx<=box[2] and box[1]<=tag.cy<=box[3]
                    if not(contained and bh>=.055*H and
                           box_area(box)>=.00070*H*W):continue
                    sc=min(sc+.24,.79)
                if sc<.76:continue
                all_candidates.append({'box':box,'geometry':float(sc),
                           'type':'TANK','shape':kind,
                           'source':f'v6_local_crop_tank_variant{variant}'})
        else:
            close=cv2.morphologyEx(ink,cv2.MORPH_CLOSE,
                                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3)))
            extra=candidate_contours(close)
            seen={(p[1],p[2],p[3],p[4]) for p in raw}
            raw += [p for p in extra if (p[1],p[2],p[3],p[4]) not in seen]
            vessel_shapes=(horizontal_candidates(raw,image.shape)
                 +joined_horizontal_candidates(raw,image.shape)
                 +rescued_segmented_capsules(raw,ink,image.shape)
                 +endcap_reconstruction(raw,ink,image.shape)
                 +vertical_candidates(raw,image.shape)
                 +short_vertical_stacked_caps(ink,image.shape)
                 +vertical_cap_pairs_relaxed(ink)
                 +compact_vertical_vessels(raw,image.shape)
                 +horizontal_boot_candidates(raw,image.shape)
                 +conical_bottom_vessels(ink,image.shape))
            for c in vessel_shapes:
                if c.geometry<max(.81,TAG_MIN_GEOMETRY-.015):continue
                if stacked_instrument_bubbles(ink,c.box):continue
                ww=c.box[2]-c.box[0];hh=c.box[3]-c.box[1]
                if min(ww,hh)<13:continue
                if c.shape=='rounded-top conical-bottom vessel':typ='DRUM'
                elif c.direction=='vertical' and hh/max(1,ww)>3.1 and c.parts>=4:
                    typ='COLUMN/TOWER'
                else:typ='VESSEL'
                all_candidates.append({'box':c.box,'geometry':float(c.geometry),
                         'type':typ,'shape':c.shape,
                         'source':f'v6_local_crop_vessel_variant{variant}'})

            pockets=extract_big_closed_contours(ink)
            sections=combine_stacked_contours(pockets,ink.shape,relaxed=True)
            sections=combine_variable_diameter_sections(ink,sections)
            feasible=[c for c in sections if c['aspect']>=2.15
                      and c['box'][3]-c['box'][1]>=max(55,H*.043)]
            towers,reviews=tower_validate_candidates(ink,feasible)
            for c in towers+reviews:
                top=c.get('top_cap',{});bot=c.get('bottom_cap',{})
                if min(top.get('score',0),bot.get('score',0))<.78:continue
                if c.get('regions',0)<2:continue
                geometry=min(.96,.60+.075*min(c['regions'],5)
                               +.14*min(top['score'],bot['score']))
                all_candidates.append({'box':c['box'],'geometry':float(geometry),
                     'type':'COLUMN/TOWER','shape':'local column contour + curved caps',
                     'source':f'v6_local_crop_column_variant{variant}'})

    retained=[]
    for c in sorted(all_candidates,key=lambda d:d['geometry'],reverse=True):
        l,t,r,b=c['box']
        if l<xa+2 or r>xb-2 or t<ya+2 or b>yb-2:continue
        if not allowed_tag_type(tag.value,c['type']):continue
        if not v6_full_shell_check(c,image.shape):continue
        relation=v6_strong_geometry_near_tag(c['box'],tag,image.shape)
        if relation is None or relation<V6_LOCAL_MIN_ASSOCIATION:continue
        if any(c['type']==d['type'] and _overlap(c['box'],d['box'])[0]>.67 for d in retained):continue
        c['proximity']=relation
        retained.append(c)
    return retained

def v6_match_existing(tag, detections, image_shape):

    exact=[];refine=[];free=[];conflicts=[]
    for j,d in enumerate(detections):
        if d['type']=='REVIEW' or not allowed_tag_type(tag.value,d['type']):continue
        relation=v6_strong_geometry_near_tag(d['box'],tag,image_shape)
        if relation is None:continue
        old=strict_equipment_tag(d.get('tag',''))
        if old==tag.value:exact.append((relation,j))
        elif (old and tag.value.startswith(old) and
              len(tag.value)==len(old)+1 and tag.value[-1] in 'ABCD'):

            refine.append((relation,j))
        elif old:conflicts.append((relation,j))
        else:free.append((relation,j))
    exact.sort(reverse=True);refine.sort(reverse=True)
    free.sort(reverse=True);conflicts.sort(reverse=True)
    if exact:return ('MATCHED_EXISTING',exact[0][1],exact[0][0])
    if refine and refine[0][0]>=.60:
        return ('REFINE_EXISTING_BASE',refine[0][1],refine[0][0])
    if free and free[0][0]>=.68:

        if len(free)>1 and free[0][0]-free[1][0]<.12:
            return ('AMBIGUOUS_NEIGHBORS',None,free[0][0])
        return ('ASSIGN_EXISTING',free[0][1],free[0][0])
    if conflicts and conflicts[0][0]>=.76:
        return ('CONFLICTING_ID',conflicts[0][1],conflicts[0][0])
    return ('NO_MATCH',None,0.)

def v6_shape_side_tag_ocr(image,detections):

    if not MAX_V6_SIDE_TAG_OCR:return []
    try:
        import pytesseract
    except ImportError:
        return []
    H,W=image.shape[:2]
    result=[];attempts=0
    for d in detections:
        if d['type']=='REVIEW':continue
        previous=strict_equipment_tag(d.get('tag',''))
        if previous and previous[-1] in 'ABCD':continue

        if d['type']=='TANK' and previous:continue
        l,t,r,b=d['box'];ww=r-l;hh=b-t
        if min(ww,hh)<20:continue
        xa=max(0,l-max(70,int(.95*ww)))
        xb=min(W,r+max(30,int(.35*ww)))
        ya=max(0,b-max(100,int(.32*hh)))
        yb=min(H,b+max(42,int(.20*hh)))
        if yb-ya<25 or xb-xa<40:continue
        crop=cv2.cvtColor(image[ya:yb,xa:xb],cv2.COLOR_BGR2GRAY)
        resize=3 if crop.shape[1]<500 else 2
        enlarged=cv2.resize(crop,None,fx=resize,fy=resize,
                            interpolation=cv2.INTER_CUBIC)
        for psm in (11,12):
            if attempts>=MAX_V6_SIDE_TAG_OCR:break
            attempts+=1
            try:
                data=pytesseract.image_to_data(enlarged,config=f'--oem 3 --psm {psm}',
                                              output_type=pytesseract.Output.DICT)
            except Exception:
                break
            for i,raw in enumerate(data['text']):
                tag=strict_equipment_tag(raw)
                if not tag or not allowed_tag_type(tag,d['type']):continue
                if previous and tag!=previous and not (
                   tag.startswith(previous) and len(tag)==len(previous)+1
                   and tag[-1] in 'ABCD'):
                    continue
                x=round(xa+data['left'][i]/resize)
                y=round(ya+data['top'][i]/resize)
                w=max(1,round(data['width'][i]/resize))
                h=max(1,round(data['height'][i]/resize))
                e=EquipmentTag(tag,(x,y,x+w,y+h),'v6_side_of_shell_ocr')
                relation=v6_strong_geometry_near_tag(d['box'],e,image.shape)
                if relation is None or relation<.59:continue
                if not any(z.value==e.value and abs(z.cx-e.cx)<20
                           and abs(z.cy-e.cy)<20 for z in result):
                    result.append(e)
            if any(z.value==previous or (not previous and
                   v6_strong_geometry_near_tag(d['box'],z,image.shape) is not None)
                   for z in result):
                break
        if attempts>=MAX_V6_SIDE_TAG_OCR:break
    return result

def v6_reconcile(detections,words,image,geometry_pool,ocr_available,dest,stem,sx,sy):

    H,W=image.shape[:2]
    out=[dict(d) for d in detections]
    mentions=v6_tag_mentions(words,image.shape)
    seen_values={(m['tag'],m['box']) for m in mentions}

    geom_tags=crop_ocr_tags_around_geometry(image,geometry_pool,
             [EquipmentTag(m['tag'],m['box'],m['source']) for m in mentions
              if m['scope']=='LOCAL']) if ocr_available else []
    v6_add_crop_mentions(mentions,geom_tags)

    if ocr_available:
        v6_add_crop_mentions(mentions,v6_shape_side_tag_ocr(image,out))
    before=v6_inventory(mentions,out)
    print('V6 TAG CENSUS (BEFORE LOCAL RE-SEARCH):')
    for r in before:
        print(' ',r['family'],'local IDs=',r['local_unique_ids'],
              'header IDs=',r['header_unique_ids'],
              'geometry=',r['confirmed_geometry'],
              'tagged geometry=',r['geometry_with_valid_tag'],r['tag_coverage'])
    audit=[];used=0;recovered=0
    saved_crops=dest/(stem+'_v6_local_crops')
    if SAVE_V6_CROPS:saved_crops.mkdir(parents=True,exist_ok=True)

    needs_research={r['family'] for r in before
                     if r['tag_coverage']!='ONE_TO_ONE'}

    tags=[];unique=set()
    for m in sorted(mentions,key=lambda d:(d['scope']!='LOCAL',d['reference'])):
        if m['scope']!='LOCAL' or m['reference'] or m['tag'] in unique:continue
        unique.add(m['tag'])
        tags.append(m)
    for m in tags:
        tag=EquipmentTag(m['tag'],m['box'],m['source'])
        family=v6_family(tag.value)

        status,j,association=v6_match_existing_tag(tag,out,image.shape)
        entry={'tag':tag.value,'family':family,'scope':m['scope'],
               'reference_suspect':m['reference'],'tag_x':round(tag.cx*sx),
               'tag_y':round(tag.cy*sy),'status':status,
               'matched_type':'','equipment_box':'',
               'geometry_score':'','association_score':round(association,3),
               'search_level':'','source':m['source']}
        if j is not None:
            d=out[j]
            if status in ('ASSIGN_EXISTING','REFINE_EXISTING_BASE'):
                already={strict_equipment_tag(z.get('tag','')) for k,z in enumerate(out)
                         if k!=j}
                if tag.value not in already:
                    d['tag']=tag.value
                    d['evidence']+='; v6 targeted OCR one-to-one ID association'
                    status=('REFINED_SUFFIX_FROM_LOCAL_OCR' if
                            status=='REFINE_EXISTING_BASE' else 'ASSIGNED_EXISTING')
                else:
                    status='AMBIGUOUS_REPEATED_ID'
            entry.update(status=status,matched_type=d['type'],
                         equipment_box=str(back_to_native([d],sx,sy,(round(H*sy),round(W*sx),3))[0]['box']),
                         geometry_score=round(float(d.get('score',0)),3))
            audit.append(entry);continue

        if status!='NO_MATCH' or family not in needs_research:
            audit.append(entry);continue
        if tag.value.startswith('T') and not tag.value.startswith('TK'):
            entry['status']='T_PREFIX_REVIEW_ONLY'
            audit.append(entry);continue

        if tag.cx<.09*W or tag.cx>.765*W:
            entry['status']='EDGE_TAG_REVIEW_NO_RECOVERY'
            audit.append(entry);continue
        if not ocr_available or MAX_LOCAL_GEOMETRY_CROPS<=used:
            entry['status']='NOT_SEARCHED_BUDGET_OR_OCR'
            audit.append(entry);continue
        best=[];last_level=None
        for level in (0,1):
            roi=v6_overlap_roi(tag,image.shape,level)
            if roi is None:continue
            last_level=level
            used+=1
            xa,ya,xb,yb=roi
            if SAVE_V6_CROPS:
                crop=image[ya:yb,xa:xb].copy()
                cv2.rectangle(crop,(max(0,tag.box[0]-xa),max(0,tag.box[1]-ya)),
                              (min(xb-xa-1,tag.box[2]-xa),min(yb-ya-1,tag.box[3]-ya)),(0,0,255),2)
                save_img(saved_crops/f'{len(audit)+1:03d}_{tag.value}_L{level}.png',crop)
            try:
                found=v6_local_geometry(image,roi,tag)
            except Exception as exc:
                print(f'V6 local geometry error for {tag.value} level {level}: {exc}')
                found=[]
            found=[c for c in found if not any(
                _overlap(c['box'],d['box'])[1]>.65 for d in out if d['type']!='REVIEW')]
            for c in found:
                q=.76*c['geometry']+.24*c['proximity']
                if q>=.82:best.append((q,c))
            if best or used>=MAX_LOCAL_GEOMETRY_CROPS:break
        entry['search_level']='' if last_level is None else last_level
        if not best:
            entry['status']='UNMATCHED_AFTER_CROP_SEARCH'
            audit.append(entry);continue
        best.sort(key=lambda x:x[0],reverse=True)
        if len(best)>1 and best[0][0]-best[1][0]<.035 and \
                _overlap(best[0][1]['box'],best[1][1]['box'])[0]<.25:
            entry['status']='AMBIGUOUS_MULTIPLE_SHAPES'
            audit.append(entry);continue
        quality,c=best[0]
        typ='REACTOR' if tag.value.startswith('R') else 'TANK' if tag.value.startswith('TK') else c['type']
        if typ=='VESSEL':
            heading=vessel_heading_text(words,c['box'],tag.value,image.shape)
            if DRUM_WORDS.search(heading):typ='DRUM'
            elif SEP_WORDS.search(heading):typ='SEPARATOR'
        new={'box':c['box'],'type':typ,'tag':tag.value,'score':float(round(quality,3)),
             'shape':c['shape'],'source':c['source'],
             'evidence':f'V6 tag-crop shape={c["geometry"]:.2f}, proximity={c["proximity"]:.2f}',
             'text':f'{tag.value}: verified on a NEW local geometry pass'}
        out.append(new);recovered+=1
        entry.update(status='RECOVERED_IN_CROP',matched_type=typ,
             equipment_box=str(back_to_native([new],sx,sy,(round(H*sy),round(W*sx),3))[0]['box']),
             geometry_score=round(c['geometry'],3),association_score=round(quality,3))
        audit.append(entry)
    out=resolve_conflicts(out)

    local_ids={m['tag'] for m in tags}
    for m in mentions:
        if m['scope']=='LOCAL' and not m['reference']:continue
        if m['tag'] in local_ids and m['scope']=='HEADER':continue
        audit.append({'tag':m['tag'],'family':v6_family(m['tag']),
           'scope':m['scope'],'reference_suspect':m['reference'],
           'tag_x':round((m['box'][0]+m['box'][2])*.5*sx),
           'tag_y':round((m['box'][1]+m['box'][3])*.5*sy),
           'status':'HEADER_ONLY_INVENTORY' if m['scope']=='HEADER' else 'POSSIBLE_OFFPAGE_REFERENCE',
           'matched_type':'','equipment_box':'','geometry_score':'',
           'association_score':'','search_level':'','source':m['source']})
    after=v6_inventory(mentions,out)
    if SAVE_V6_AUDIT:
        dest.mkdir(parents=True,exist_ok=True)
        keys=['tag','family','scope','reference_suspect','tag_x','tag_y','status',
              'matched_type','equipment_box','geometry_score','association_score',
              'search_level','source']
        with (dest/(stem+'_v6_tag_audit.csv')).open('w',newline='',encoding='utf-8-sig') as f:
            w=csv.DictWriter(f,keys);w.writeheader();w.writerows(audit)
        with (dest/(stem+'_v6_count_audit.csv')).open('w',newline='',encoding='utf-8-sig') as f:
            fieldnames=list(after[0]);w=csv.DictWriter(f,fieldnames)
            w.writeheader();w.writerows(after)
    print('V6 CROP SEARCH:',used,'local crop variants examined,',recovered,'new shells')
    print('V6 TAG CENSUS (AFTER LOCAL RE-SEARCH):')
    for row in after:
        print(' ',row['family'],'local',row['local_unique_ids'],
              'header',row['header_unique_ids'],'geometries',row['confirmed_geometry'],
              'ids assigned',row['unique_assigned_ids'],row['tag_coverage'])
    return out

def v6_match_existing_tag(tag, detections, image_shape):

    return v6_match_existing(tag,detections,image_shape)

def run_one(original_img, image_path, dest):
    img,sx,sy=working_image_and_scale(original_img)
    h,w=img.shape[:2]
    print(f'WORKING RESOLUTION: {w} x {h} (native {original_img.shape[1]} x {original_img.shape[0]}; scales {sx:.4f}, {sy:.4f})')

    words, ocr_ok=get_ocr(img)

    colink=tower_preprocess(img)
    pockets=extract_big_closed_contours(colink)
    colsections=combine_stacked_contours(pockets,colink.shape,relaxed=True)
    colmerged=combine_variable_diameter_sections(colink,colsections)
    colmerged=[c for c in colmerged if c['box'][3]-c['box'][1]>=max(65,h*MIN_VESSEL_HEIGHT_FRAC)
               and c['aspect']>=2]
    column_proposals,column_reviews=tower_validate_candidates(colink,colmerged)
    tower_items=[_classify_tower(c,words,img.shape) for c in column_proposals]

    if ocr_ok:
        for c in column_reviews:
            if c['aspect']<2.25 or c['regions']<2:continue
            tag=_candidate_tag(words,c['box'],img.shape)
            direct,heading=_semantic_for_box(words,c['box'],img.shape,tag)
            sem=(direct+' '+heading).upper()
            if not COLUMN_WORDS.search(sem):continue
            if DRUM_WORDS.search(sem) or SEP_WORDS.search(sem):continue
            if min(c['top_cap']['score'],c['bottom_cap']['score'])<.78:continue
            inferred=_classify_tower(c,words,img.shape)
            inferred['source']='short_tower_with_OCR'
            inferred['score']=min(inferred['score'],.82)
            tower_items.append(inferred)

    ink=preprocess(img)
    raw=candidate_contours(ink)
    close=cv2.morphologyEx(ink,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3)))
    extras=candidate_contours(close)
    seen={(p[1],p[2],p[3],p[4]) for p in raw}
    raw += [p for p in extras if (p[1],p[2],p[3],p[4]) not in seen]
    proposals=(horizontal_candidates(raw,img.shape)
       +joined_horizontal_candidates(raw,img.shape)
       +rescued_segmented_capsules(raw,ink,img.shape)
       +endcap_reconstruction(raw,ink,img.shape)
       +vertical_candidates(raw,img.shape)
       +short_vertical_stacked_caps(ink,img.shape)
       +vertical_cap_pairs_relaxed(ink)
       +compact_vertical_vessels(raw,img.shape)
       +horizontal_boot_candidates(raw,img.shape)
       +conical_bottom_vessels(ink,img.shape))
    recovered_towers=recover_towers_from_vessel_primitives(proposals,words,img.shape,ink) if ocr_ok else []

    def reject_instrument_stack(c):
        if not stacked_instrument_bubbles(ink,c.box):return False
        return not (ocr_ok and vtag_from_nearby_words(c.box,words))
    vessel_judged=[robust_classify(c,words,ocr_ok,img.shape,img) for c in proposals
                   if not reject_instrument_stack(c)]
    vessel_judged=[c for c in vessel_judged if c is not None]

    if ocr_ok:
        vessel_judged=[promote_review_vessel_from_header(c,words,img.shape)
                       for c in vessel_judged]

    cone_items=[c for c in vessel_judged
                if c.shape=='rounded-top conical-bottom vessel'
                and c.geometry>=.94]
    for c in cone_items:
        bw=c.box[2]-c.box[0]
        bh=c.box[3]-c.box[1]
        partners=[d for d in cone_items if d is not c and
                  .76<=(d.box[2]-d.box[0])/max(1,bw)<=1.30 and
                  .65<=(d.box[3]-d.box[1])/max(1,bh)<=1.40 and
                  abs((c.box[1]+c.box[3])/2-(d.box[1]+d.box[3])/2)<.18*max(bh,d.box[3]-d.box[1]) and
                  abs((c.box[0]+c.box[2])/2-(d.box[0]+d.box[2])/2)>1.20*bw]
        if partners and c.status in ('REVIEW - GEOMETRY ONLY','VESSEL','DRUM'):
            c.status='DRUM'
            c.score=max(.87,float(c.score))
            if not c.tag:
                c.label='paired conical-bottom process drum; tag not OCR-confirmed'
            else:
                c.label='paired conical-bottom drum; OCR tag '+c.tag
    vessel_judged=nonmax(merge_duplicate_fragments(vessel_judged))
    vessel_items=[_classify_vessel(c) for c in vessel_judged
                  if not (c.status.startswith('REVIEW') and c.tag.startswith(('R','E','H','C','P','F','A','TK')))]

    reviews=[]
    if SHOW_REVIEW:
        for c in column_reviews:
            if c['aspect']>=2.5 and c.get('regions',0)>=2:
                reviews.append({'box':c['box'],'type':'REVIEW','tag':'',
                    'score':.45,'source':'tower_geometry','shape':'ambiguous short vessel',
                    'evidence':f"H/W={c['aspect']:.2f},regions={c['regions']}",'text':''})

    tank_items=[]
    if INCLUDE_STORAGE_TANKS:
        tank_detections, _, _, tank_words = tank_detect(img)
        for d in tank_detections:
            if d.status != 'TANK':
                continue
            tank_items.append({'box':d.box, 'type':'TANK', 'tag':_tank_tag_with_suffix(d,tank_words),
                'score':float(d.score), 'source':'storage_geometry',
                'shape':d.kind, 'evidence':d.method, 'text':d.kind})
    result=resolve_conflicts(tower_items+recovered_towers+vessel_items+tank_items+reviews)

    if ocr_ok:
        for d in result:
            if d['type']=='COLUMN/TOWER' and not d['tag']:
                recovered=_recover_missing_v_tag(words,d['box'])
                if recovered:
                    d['tag']=recovered
                    d['evidence']+='; local OCR numeric tag recovered'

    if TAG_GUIDED_PASS and ocr_ok:
        raw_tank_pool=[]
        if INCLUDE_STORAGE_TANKS and any(strict_equipment_tag(p['s']).startswith('TK') for p in words):
            tank_ink=tank_prepare(img)
            raw_tank_pool=tank_compose_candidates(tank_ink,tank_build_primitives(tank_ink))
        result=tag_postprocess(result,words,img,column_proposals,column_reviews,
                                proposals,ink,raw_tank_pool,dest,image_path.stem,sx,sy)

    if TAG_COUNT_GUIDED_SEARCH and ocr_ok:
        raw_tank_pool_v6=[]
        if INCLUDE_STORAGE_TANKS:
            tank_ink_v6=tank_prepare(img)
            raw_tank_pool_v6=tank_compose_candidates(tank_ink_v6,
                                     tank_build_primitives(tank_ink_v6))
        pool_v6=v5_geometry_pool(column_proposals,column_reviews,proposals,
                                raw_tank_pool_v6,img.shape,ink)
        result=v6_reconcile(result,words,img,pool_v6,ocr_ok,dest,image_path.stem,sx,sy)

    result=back_to_native(result,sx,sy,original_img.shape)
    confirmed=[d for d in result if d['type']!='REVIEW']
    review_only=[d for d in result if d['type']=='REVIEW']
    dest.mkdir(parents=True,exist_ok=True)
    image_out=dest/(image_path.stem+'_v6_unified.png')
    save_img(image_out,draw_unified(original_img, result if SHOW_REVIEW else confirmed, display_scale=sx))
    csv_out=dest/(image_path.stem+'_v6_unified.csv')
    with csv_out.open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=['id','type','tag','x1','y1','x2','y2',
                    'score_heuristic','geometry','detector','evidence','ocr_context'])
        writer.writeheader()
        for i,d in enumerate(confirmed,1):
            l,t,r,b=d['box']
            writer.writerow({'id':f'E{i:03d}','type':d['type'],'tag':d['tag'],
                 'x1':l,'y1':t,'x2':r,'y2':b,'score_heuristic':round(d['score'],3),
                 'geometry':d['shape'],'detector':d['source'],'evidence':d['evidence'],
                 'ocr_context':d['text']})
    if review_only:
        review_path=dest/(image_path.stem+'_review_candidates.csv')
        with review_path.open('w',newline='',encoding='utf-8-sig') as f:
            writer=csv.writer(f)
            writer.writerow(['type','tag','x1','y1','x2','y2','geometry','evidence'])
            for d in review_only:writer.writerow([d['type'],d['tag'],*d['box'],d['shape'],d['evidence']])
    if SAVE_DEBUG:
        debug=img.copy()
        tower_draw_boxes(debug,colmerged,(255,0,0),'T')
        save_img(dest/(image_path.stem+'_column_proposals.png'),debug)
        dbg=img.copy()
        for c in proposals:
            l,t,r,b=c.box
            cv2.rectangle(dbg,(l,t),(r,b),(0,190,220),1)
        save_img(dest/(image_path.stem+'_vessel_proposals.png'),dbg)
    print('INPUT:',image_path.name,'NATIVE SIZE:',original_img.shape[1],'x',original_img.shape[0])
    print('COLUMN proposals:',len(column_proposals),'VESSEL proposals:',len(proposals),'TANK confirmed:',len(tank_items))
    print('CONFIRMED:',len(confirmed),'REVIEW:',len(review_only))
    for c in confirmed:
        print(' ',c['type'],c['tag'] or '(unverified)',c['box'],c['source'])
    print('Annotated:',image_out)
    print('CSV:',csv_out)
    return confirmed

def main():
    print('DETECTOR VERSION: unified-column-vessel-tank-v6.0-census-local-search-20261122')
    print('RUNNING SCRIPT:',Path(__file__).resolve())
    print('OUTPUT FOLDER:',OUTPUT_DIR)
    path=INPUT_DIR/PFD_FILENAME
    if '_unified' in path.stem.lower() or '_review' in path.stem.lower():
        raise ValueError('Selected file appears to be a previous detection output. '
                         'Choose the ORIGINAL PFD, not an annotated image: '+path.name)
    if not path.is_file():
        raise FileNotFoundError(f'PFD not found: {path}; verify PFD_FILENAME')
    img=read_img(path)
    import hashlib
    print('ORIGINAL INPUT SHA256:',hashlib.sha256(path.read_bytes()).hexdigest())
    run_one(img,path,OUTPUT_DIR)

V7_SAVE_CROPS = True
V7_STRICT_CENSUS = True
V7_MAX_LOCAL_PASSES = 3
V7_INCLUDE_UNHEADED_VESSEL_TAGS = True
V7_PROCESS_BOTTOM = .715

def v7_clean(raw):
    value=str(raw).upper().strip().replace('¥','V').replace('￥','V')
    value=value.replace('\\','V').replace('∨','V')
    value=re.sub(r'[^A-Z0-9]','',value)
    value=re.sub(r'^V{2,}', 'V', value)
    m=re.fullmatch(r'(TK|V|R)([0-9OILSB]{6})([A-D]?)',value)
    if not m:return ''
    digits=m.group(2).translate(str.maketrans({'O':'0','I':'1','L':'1','S':'5','B':'8'}))
    if not digits.startswith('1'):return ''
    return m.group(1)+digits+m.group(3)

def v7_ocr_header(im):

    import pytesseract
    H,W=im.shape[:2]
    xa,ya,xb,yb=round(.014*W),round(.019*H),round(.775*W),round(.077*H)
    crop=im[ya:yb,xa:xb]
    up=cv2.resize(crop,None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC)
    data=pytesseract.image_to_data(up,config='--oem 3 --psm 6',
                                    output_type=pytesseract.Output.DICT)
    rows=[]
    for i,token in enumerate(data['text']):
        token=str(token).strip()
        if not token:continue
        box=(round(xa+data['left'][i]/3),round(ya+data['top'][i]/3),
             round(xa+(data['left'][i]+data['width'][i])/3),
             round(ya+(data['top'][i]+data['height'][i])/3))
        rows.append({'raw':token.upper(),'tag':v7_clean(token),'box':box,
                     'cx':(box[0]+box[2])/2,'cy':(box[1]+box[3])/2})

    tags={}
    for r in rows:
        if r['tag']:
            tags.setdefault(r['tag'],r)

    return tags,rows

def v7_header_caption(tag,header,header_words):
    if tag not in header:return ''
    ordered=sorted(header.values(),key=lambda p:p['cx'])
    chosen=header[tag]
    index=next((i for i,p in enumerate(ordered) if p is chosen),None)
    if index is None:return ''
    xpos=chosen['cx']
    before=(ordered[index-1]['cx']+xpos)/2 if index else xpos-95
    after=(ordered[index+1]['cx']+xpos)/2 if index+1<len(ordered) else xpos+95

    nearby=[w for w in header_words if before<=w['cx']<=after and
            w['cy']>chosen['cy']+3 and not w['tag']]
    nearby.sort(key=lambda w:(round(w['cy']/7),w['cx']))
    return ' '.join(q['raw'] for q in nearby)

def v7_is_boundary_reference(p,words,shape):

    H,W=shape[:2]
    x,y=p['cx'],p['cy']
    if .10*W<x<.68*W:return False
    neighbor=' '.join(q['s'].upper() for q in words
                      if abs(q['cy']-y)<20 and abs(q['cx']-x)<124)
    return bool(re.search(r'\b(TO|FROM)\b',neighbor) and
                (x<.12*W or x>.69*W))

def v7_micro_geometry(image, anchor, return_all=False):

    H,W=image.shape[:2]
    ax,ay=anchor.cx,anchor.cy
    xa=max(15,int(ax-116));xb=min(round(.78*W),int(ax+150))
    ya=max(round(.09*H),int(ay-160));yb=min(round(.73*H),int(ay+92))
    gray=cv2.cvtColor(image[ya:yb,xa:xb],cv2.COLOR_BGR2GRAY)
    bw=cv2.threshold(gray,0,255,cv2.THRESH_BINARY_INV|cv2.THRESH_OTSU)[1]
    cnts,hier=cv2.findContours(bw,cv2.RETR_TREE,cv2.CHAIN_APPROX_SIMPLE)
    possibilities=[]
    if hier is None:return []
    for j,c in enumerate(cnts):
        if hier[0,j,3]<0:continue
        x,y,w,h=cv2.boundingRect(c)
        if not (20<=w<=max(85,.045*W) and 32<=h<=170 and 1.15<=h/w<=5.2):continue
        if cv2.contourArea(c)<max(530,w*h*.55):continue
        fill=cv2.contourArea(c)/(w*h)
        if fill<.74:continue
        global_box=(x+xa,y+ya,x+xa+w,y+ya+h)

        dx=max(0,global_box[0]-ax,ax-global_box[2])
        dy=max(0,global_box[1]-ay,ay-global_box[3])
        if dx>max(31,w*.65) or dy>max(28,h*.40):continue
        if global_box[3]>.72*H:continue
        m=contour_profile(c,(x,y,w,h))
        if m is None:continue
        cur,top,bottom=round_cap_v(m)

        if max(top,bottom)<.072:continue

        sc=.58+.19*min(1,max(top,bottom)/.12)+.13*min(1,fill/.90)
        sc-=.07*max(0,abs(h/w-1.9)/3)
        possibilities.append({'box':global_box,'geometry':float(min(.93,sc)),
                   'type':'VESSEL','shape':'compact flat-top rounded-bottom vessel',
                   'source':'v7_compact_tag_crop'})
    return sorted(possibilities,key=lambda z:z['geometry'],reverse=True)

def v7_local_tags(words,header,image):

    H,W=image.shape[:2]
    records=[]
    for p in words:
        y=p['cy'];x=p['cx']
        if not(.079*H<=y<=V7_PROCESS_BOTTOM*H and .028*W<=x<=.785*W):
            continue
        if v7_is_boundary_reference(p,words,image.shape):continue
        full=v7_clean(p['s'])
        if full.startswith('TK') and x>.675*W:

            context=' '.join(q['s'].upper() for q in words if
                    abs(q['cy']-y)<33 and abs(q['cx']-x)<140)
            if any(term in context for term in ('TREATED','TO STORAGE','TO TK','FROM TK')):
                continue
        if full:
            records.append({'tag':full,'box':p['box'],'source':'EXPLICIT_OCR',
                            'cx':x,'cy':y,'strength':3})
            continue

        original=str(p['s']).strip().upper()
        if original.startswith(('£','€','E','C','P','R','H','A','F','T','K')):
            continue
        raw=re.sub(r'[^A-Z0-9]','',original)
        if not re.fullmatch(r'1[0-9OILSB]{5}',raw):continue
        digits=raw.translate(str.maketrans({'O':'0','I':'1','L':'1','S':'5','B':'8'}))
        inferred='V'+digits
        if inferred in header:
            records.append({'tag':inferred,'box':p['box'],
                            'source':'NUMERIC_CONFIRMED_BY_HEADER',
                            'cx':x,'cy':y,'strength':2})
        elif V7_INCLUDE_UNHEADED_VESSEL_TAGS:

            anchor=EquipmentTag(inferred,p['box'],'tentative_numeric')
            micro=v7_micro_geometry(image,anchor)
            if micro and micro[0]['geometry']>=.78:
                records.append({'tag':inferred,'box':p['box'],
                                'source':'NUMERIC_CONFIRMED_BY_COMPACT_SHELL',
                                'cx':x,'cy':y,'strength':1})

    grouped={}
    for p in records:
        grouped.setdefault(p['tag'],[]).append(p)
    selected={}
    for tag,group in grouped.items():
        group.sort(key=lambda z:(-z['strength'],z['cy']))

        selected[tag]=group[0]
        selected[tag]['occurrences']=len(group)
    return selected

def v7_expected_type(tag,caption):
    a=caption.upper()
    if tag.startswith('TK'):return 'TANK'
    if tag.startswith('R'):return 'REACTOR'
    if re.search(r'\b(DRUM|KO|K\.O\.|KNOCK.?OUT|ACCUMULATOR|RECEIVER)\b',a):
        return 'DRUM'
    if re.search(r'\b(SEPARATOR|COALESCER|SCRUBBER)\b',a):return 'SEPARATOR'
    if re.search(r'\b(COLUMN|CONTACTOR|STRIPPER|ABSORBER|FRACTIONATOR|TOWER)\b',a):
        return 'COLUMN/TOWER'
    return 'VESSEL'

def v7_relation(anchor,box):
    l,t,r,b=box;ww=r-l;hh=b-t
    dx=max(0,l-anchor.cx,anchor.cx-r)
    dy=max(0,t-anchor.cy,anchor.cy-b)
    if dx>max(48,ww*.95) or dy>max(45,min(110,hh*.55)):return None
    distance=np.hypot(dx/max(28,ww*.75),dy/max(33,hh*.42))
    return max(0,1-.26*distance)

def v7_kind_score(candidate,expected):
    typ=candidate['type'];shp=candidate.get('shape','')
    score=.0
    if expected in ('DRUM','SEPARATOR','VESSEL'):
        if typ=='VESSEL':score=.13
        elif typ=='COLUMN/TOWER':score=-.12
    elif expected=='COLUMN/TOWER':
        if typ=='COLUMN/TOWER':score=.15
        else:score=-.12
    elif expected=='TANK' and typ=='TANK':score=.17
    if 'compact' in shp and expected!='COLUMN/TOWER':score+=.03
    return score

def v7_find_for_tag(image,entry,expected,existing,crop_directory=None):

    anchor=EquipmentTag(entry['tag'],entry['box'],entry['source'])
    all_found=[]
    for level in range(2):
        roi=v6_overlap_roi(anchor,image.shape,level)
        if not roi:continue
        if crop_directory is not None:
            xa,ya,xb,yb=roi
            thumbnail=image[ya:yb,xa:xb].copy()
            cv2.circle(thumbnail,(round(anchor.cx-xa),round(anchor.cy-ya)),
                       max(10,85 if level==0 else 170),(255,0,255),2)
            save_img(crop_directory/f'{entry["tag"]}_L{level}.png',thumbnail)
        candidates=v6_local_geometry(image,roi,anchor)

        complete=any(c['type']=='VESSEL' and c['geometry']>=.82 and
                     v7_relation(anchor,c['box']) is not None
                     for c in candidates)
        if anchor.value.startswith('V') and (not complete or
              entry['source']=='NUMERIC_CONFIRMED_BY_COMPACT_SHELL'):
            candidates+=v7_micro_geometry(image,anchor)
        for c in candidates:
            if not allowed_tag_type(anchor.value,c['type']):continue
            if any(_overlap(c['box'],old['box'])[1]>.70 for old in existing):
                continue
            relation=v7_relation(anchor,c['box'])
            if relation is None:continue
            score=.72*c['geometry']+.28*relation+v7_kind_score(c,expected)
            if score<.76:continue
            all_found.append((score,c,level))
        if all_found:break
    all_found.sort(key=lambda s:s[0],reverse=True)

    if len(all_found)>1 and abs(all_found[0][0]-all_found[1][0])<.035:
        a,b=all_found[0][1]['box'],all_found[1][1]['box']
        if _overlap(a,b)[1]<.28:
            return None,'MULTIPLE_PLAUSIBLE_SHELLS'
    return (all_found[0] if all_found else None),'RECOVERED' if all_found else 'NO_VERIFIED_SHELL'

def v7_initial_geometry(img,words,ocr_ok):

    H,W=img.shape[:2]
    column_ink=tower_preprocess(img)
    pockets=extract_big_closed_contours(column_ink)
    sections=combine_stacked_contours(pockets,column_ink.shape,relaxed=True)
    sections=combine_variable_diameter_sections(column_ink,sections)
    sections=[c for c in sections if c['box'][3]-c['box'][1]>=max(65,H*MIN_VESSEL_HEIGHT_FRAC)
              and c['aspect']>=2]
    strong,reviews=tower_validate_candidates(column_ink,sections)
    towers=[_classify_tower(c,words,img.shape) for c in strong]
    if ocr_ok:
        for c in reviews:
            if c['aspect']<2.25 or c['regions']<2:continue
            tag=_candidate_tag(words,c['box'],img.shape)
            text=' '.join(_semantic_for_box(words,c['box'],img.shape,tag))
            if COLUMN_WORDS.search(text) and not(DRUM_WORDS.search(text) or SEP_WORDS.search(text)):
                if min(c['top_cap']['score'],c['bottom_cap']['score'])>=.78:
                    d=_classify_tower(c,words,img.shape)
                    d['score']=min(.82,d['score']);towers.append(d)
    ink=preprocess(img)
    raw=candidate_contours(ink)
    closed=cv2.morphologyEx(ink,cv2.MORPH_CLOSE,
                           cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3)))
    additional=candidate_contours(closed)
    seen={(p[1],p[2],p[3],p[4]) for p in raw}
    raw+=[p for p in additional if (p[1],p[2],p[3],p[4]) not in seen]
    proposals=(horizontal_candidates(raw,img.shape)
        +joined_horizontal_candidates(raw,img.shape)
        +rescued_segmented_capsules(raw,ink,img.shape)
        +endcap_reconstruction(raw,ink,img.shape)
        +vertical_candidates(raw,img.shape)
        +short_vertical_stacked_caps(ink,img.shape)
        +vertical_cap_pairs_relaxed(ink)
        +compact_vertical_vessels(raw,img.shape)
        +horizontal_boot_candidates(raw,img.shape)
        +conical_bottom_vessels(ink,img.shape))
    vessel_objs=[]
    for c in proposals:
        if stacked_instrument_bubbles(ink,c.box) and not vtag_from_nearby_words(c.box,words):
            continue
        judged=robust_classify(c,words,ocr_ok,img.shape,img)
        if judged is not None:vessel_objs.append(judged)
    if ocr_ok:
        vessel_objs=[promote_review_vessel_from_header(c,words,img.shape) for c in vessel_objs]
    vessel_objs=nonmax(merge_duplicate_fragments(vessel_objs))
    vessels=[_classify_vessel(c) for c in vessel_objs]
    tanks=[]
    if INCLUDE_STORAGE_TANKS:
        tk_tags=any(v7_clean(p['s']).startswith('TK') for p in words)
        if tk_tags:
            dets,_,_,tw=tank_detect(img)
            for d in dets:
                if d.status=='TANK':
                    tanks.append({'box':d.box,'type':'TANK',
                        'tag':_tank_tag_with_suffix(d,tw),'score':d.score,
                        'source':'storage_geometry','shape':d.kind,
                        'evidence':d.method,'text':d.kind})
    return resolve_conflicts(towers+vessels+tanks)

def v7_reconcile(image,words,header,header_words,tagged,initial,folder,stem):
    H,W=image.shape[:2]
    dest=Path(folder)
    crops=dest/(stem+'_v7_search_crops')
    if V7_SAVE_CROPS:crops.mkdir(parents=True,exist_ok=True)
    dets=[dict(d) for d in initial]

    claimed=set();report=[]
    inventory=set(header)|set(tagged)
    active=[tagged[k] for k in sorted(tagged)]
    for ent in active:
        tag=ent['tag'];anchor=EquipmentTag(tag,ent['box'],ent['source'])
        title=v7_header_caption(tag,header,header_words)
        expected=v7_expected_type(tag,title)
        valid=[]
        for i,d in enumerate(dets):
            if i in claimed or d['type']=='REVIEW':continue
            if not allowed_tag_type(tag,d['type']):continue
            rel=v7_relation(anchor,d['box'])
            if rel is None or rel<.66:continue
            prev=v7_clean(d.get('tag',''))
            if prev and prev!=tag and prev in tagged:continue
            strength=(.73*float(d.get('score',.70))+.27*rel+
                v7_kind_score({'type':d['type'],'shape':d.get('shape','')},expected))
            valid.append((strength,i,rel))
        valid.sort(reverse=True)
        outcome='';selected=None;score=0.
        if valid and valid[0][0]>=.73:
            sc,i,rel=valid[0]
            if len(valid)<2 or sc-valid[1][0]>.05 or \
               _overlap(dets[i]['box'],dets[valid[1][1]]['box'])[1]>.50:
                selected=dets[i];claimed.add(i)
                selected['tag']=tag;score=sc

                if expected not in ('VESSEL',):selected['type']=expected
                selected['evidence']=str(selected.get('evidence',''))+'; V7 local tag census'
                outcome='MATCHED_EXISTING'
        if selected is None:
            found,status=v7_find_for_tag(image,ent,expected,
                    [dets[j] for j in claimed],crops if V7_SAVE_CROPS else None)
            if found:
                score,c,level=found
                selected={'box':c['box'],'type':expected if expected!='VESSEL'
                     else ('TANK' if tag.startswith('TK') else 'REACTOR' if tag.startswith('R') else 'VESSEL'),
                     'tag':tag,'score':min(.99,float(score)),
                     'shape':c['shape'],'source':c['source'],
                     'evidence':f'V7 true local crop level={level}; geometry={c["geometry"]:.3f}',
                     'text':title}
                dets.append(selected);claimed.add(len(dets)-1)
                outcome='RECOVERED_IN_TAG_CROP'
            else:outcome=status
        report.append({'tag':tag,'tag_source':ent['source'],
              'caption':title,'tag_x':round(anchor.cx),'tag_y':round(anchor.cy),
              'expected_type':expected,'result':outcome,
              'equipment_type':selected['type'] if selected else '',
              'x1':selected['box'][0] if selected else '',
              'y1':selected['box'][1] if selected else '',
              'x2':selected['box'][2] if selected else '',
              'y2':selected['box'][3] if selected else '',
              'score_heuristic':round(float(score),3) if selected else ''})
    found_ids={d['tag'] for j,d in enumerate(dets) if j in claimed and d.get('tag')}
    for tag in sorted(inventory-set(tagged)):
        report.append({'tag':tag,'tag_source':'HEADER_ONLY',
                       'caption':v7_header_caption(tag,header,header_words),
                       'tag_x':'','tag_y':'','expected_type':v7_expected_type(tag,''),
                       'result':'HEADER_TAG_WITHOUT_LOCAL_ANCHOR',
                       'equipment_type':'','x1':'','y1':'','x2':'','y2':'',
                       'score_heuristic':''})

    result=[]
    for j,d in enumerate(dets):
        if j in claimed:result.append(d)
        elif d['type']!='REVIEW':
            dd=dict(d);dd['type']='REVIEW';dd['tag']=''
            dd['evidence']=str(dd.get('evidence',''))+'; no tag matched V7 inventory'
            result.append(dd)
    result=resolve_conflicts(result)
    count=len([d for d in result if d['type']!='REVIEW'])
    unique_assigned={d['tag'] for d in result if d['type']!='REVIEW' and d.get('tag')}
    good=(count==len(inventory)==len(unique_assigned) and
          inventory==unique_assigned and not any(d['type']=='REVIEW' for d in result)
          and all(r['result'] in
          ('MATCHED_EXISTING','RECOVERED_IN_TAG_CROP') for r in report))
    rows=[{'inventory_type':'V/R/TK supported families',
       'header_unique':len(header),'local_unique':len(tagged),
       'combined_unique':len(inventory),'confirmed_shapes':count,
       'unique_ids_on_shapes':len(unique_assigned),
       'unmatched_ids':';'.join(sorted(inventory-unique_assigned)),
       'unmatched_geometry':sum(d['type']=='REVIEW' for d in result),
       'status':'ONE_TO_ONE_MATCHED' if good else 'INCOMPLETE_NEEDS_REVIEW'}]
    return result,report,rows

def v7_read_tags_under_existing_shells(image,existing,tagged,header):

    try:
        import pytesseract
    except ImportError:
        return []
    H,W=image.shape[:2]
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    ink=cv2.threshold(gray,0,255,cv2.THRESH_BINARY_INV|cv2.THRESH_OTSU)[1]
    newly=[]
    known=set(tagged)
    for d in existing:
        if d['type']=='REVIEW':continue

        if any(v7_relation(EquipmentTag(z['tag'],z['box'],z['source']),d['box']) is not None
               and v7_relation(EquipmentTag(z['tag'],z['box'],z['source']),d['box'])>.70
               for z in tagged.values()):
            continue
        l,t,r,b=d['box'];ww=r-l;hh=b-t
        if min(ww,hh)<18:continue
        xa=max(0,l-145);xb=min(W,l+min(160,ww+40))
        ya=max(0,b-32);yb=min(H,b+50)
        roi=ink[ya:yb,xa:xb]
        if not roi.size:continue
        underline=cv2.morphologyEx(roi,cv2.MORPH_OPEN,
                                   cv2.getStructuringElement(cv2.MORPH_RECT,(18,1)))
        contours,_=cv2.findContours(underline,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        segments=[]
        for c in contours:
            x,y,w,h=cv2.boundingRect(c)
            if not (26<=w<=125 and h<=4):continue
            gx=x+xa;gy=y+ya
            if abs(gx-l)>max(145,ww*.9):continue
            segments.append((gx,gy,w))
        segments.sort(key=lambda v:(abs(v[1]-b),abs(v[0]-l)))
        for gx,gy,width in segments[:7]:
            candidates=[]

            for px1,py1,px2,py2 in ((-4,-17,5,3),(-1,-14,6,2)):
                x1=max(0,gx+px1);x2=min(W,gx+width+px2)
                y1=max(0,gy+py1);y2=min(H,gy+py2)
                if x2-x1<26 or y2-y1<12:continue
                source=gray[y1:y2,x1:x2]
                big=cv2.resize(source,None,fx=5,fy=5,interpolation=cv2.INTER_CUBIC)
                for psm in (7,13):
                    raw=pytesseract.image_to_string(big,config=
                        f'--oem 3 --psm {psm} -c tessedit_char_whitelist=RTKV0123456789').strip()
                    tag=v7_clean(raw)
                    if tag:candidates.append(tag)
                    else:
                        naked=re.sub('[^A-Z0-9]','',raw.upper())
                        if re.fullmatch(r'1[0-9]{5}',naked):
                            guess='V'+naked
                            if guess in header:candidates.append(guess)
                if any(tag in header and tag not in known for tag in candidates):break
            if not candidates:continue

            ranked=sorted(candidates,key=lambda k:(k in header,candidates.count(k)),reverse=True)
            tag=ranked[0]
            if tag in known:continue
            if tag not in header and candidates.count(tag)<2:

                old=v7_clean(d.get('tag',''))
                if not old or len(old)!=len(tag) or old[:1]!=tag[:1]:continue
                diff=sum(a!=b for a,b in zip(old,tag))
                if diff>2:continue
            box=(gx,gy-13,gx+width,gy+2)
            new={'tag':tag,'box':box,'source':'UNDERLINE_TIGHT_CROP_OCR',
                 'cx':(box[0]+box[2])/2,'cy':(box[1]+box[3])/2,
                 'strength':4,'occurrences':1}
            newly.append(new);known.add(tag)
            break
    return newly

def v7_repair_ocr_header_aliases(header,local):

    for htag in list(header):
        if htag in local:continue
        if not htag.startswith(('V','R','TK')):continue
        h=header[htag]
        possible=[]
        for ltag,l in local.items():
            if ltag in header or l['source']!='UNDERLINE_TIGHT_CROP_OCR':continue
            if len(ltag)!=len(htag) or ltag[:1]!=htag[:1]:continue
            delta=sum(a!=b for a,b in zip(ltag,htag))
            if delta!=1:continue

            if abs(h['cx']-l['cx'])>240:continue
            possible.append(ltag)
        if len(possible)==1:
            corrected=possible[0]
            header[corrected]=dict(header.pop(htag))
            header[corrected]['tag']=corrected
            header[corrected]['raw']+=' [OCR spelling corrected by local label]'
            print('V7 header OCR correction:',htag,'->',corrected)

def v7_run_one(original,image_path,dest):
    path=Path(image_path);dest=Path(dest);dest.mkdir(parents=True,exist_ok=True)
    working,sx,sy=working_image_and_scale(original)
    H,W=working.shape[:2]
    words,ocr_ok=get_ocr(working)
    if not ocr_ok:
        raise RuntimeError('V7 needs Tesseract. Set TESSERACT_EXE to your tesseract.exe path.')

    header,header_words=v7_ocr_header(working)

    for p in words:
        if .018*H<=p['cy']<.077*H and p['cx']<=.78*W:
            tag=v7_clean(p['s'])
            if tag and tag not in header:
                header[tag]={'raw':p['s'],'tag':tag,'box':p['box'],
                    'cx':p['cx'],'cy':p['cy']}
    local=v7_local_tags(words,header,working)
    print('V7 OCR INVENTORY: header=',len(header),'local=',len(local),
          'combined=',len(set(header)|set(local)))
    print('  header IDs:',', '.join(sorted(header)))
    print('  local IDs:',', '.join(sorted(local)))

    initial=v7_initial_geometry(working,words,ocr_ok)
    print('V7 BASELINE GEOMETRY:',len(initial))

    extra=v7_read_tags_under_existing_shells(working,initial,local,header)
    for tag in extra:
        if tag['tag'] not in local:
            local[tag['tag']]=tag
    v7_repair_ocr_header_aliases(header,local)
    if extra:print('V7 additional underlined tags:',[z['tag'] for z in extra])

    resolved,report,counts=v7_reconcile(working,words,header,header_words,
                                         local,initial,dest,path.stem)
    native=back_to_native(resolved,sx,sy,original.shape)
    accepted=[d for d in native if d['type']!='REVIEW']

    png=dest/(path.stem+'_v7_tag_first.png')
    save_img(png,draw_unified(original,accepted,display_scale=max(1,sx)))
    boxes=dest/(path.stem+'_v7_equipment.csv')
    with boxes.open('w',newline='',encoding='utf-8-sig') as f:
        fields=['tag','type','x1','y1','x2','y2','score_heuristic','source','shape','evidence']
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for d in accepted:
            x1,y1,x2,y2=d['box']
            writer.writerow({'tag':d['tag'],'type':d['type'],
                 'x1':x1,'y1':y1,'x2':x2,'y2':y2,
                 'score_heuristic':round(float(d['score']),3),
                 'source':d.get('source',''),'shape':d.get('shape',''),
                 'evidence':d.get('evidence','')})
    audit=dest/(path.stem+'_v7_tag_audit.csv')
    with audit.open('w',newline='',encoding='utf-8-sig') as f:
        fieldnames=list(report[0]) if report else ['tag','result']
        writer=csv.DictWriter(f,fieldnames=fieldnames);writer.writeheader()
        for row in report:
            row=dict(row)
            for key in ('tag_x','x1','x2'):
                if row.get(key)!='':row[key]=round(row[key]*sx)
            for key in ('tag_y','y1','y2'):
                if row.get(key)!='':row[key]=round(row[key]*sy)
            writer.writerow(row)
    tally=dest/(path.stem+'_v7_count_audit.csv')
    with tally.open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(counts[0]));writer.writeheader()
        writer.writerows(counts)
    print('V7 FINAL:',counts[0]['status'],'tags=',counts[0]['combined_unique'],
          'verified shapes=',counts[0]['confirmed_shapes'])
    for r in report:print(' ',r['tag'],r['result'],r['equipment_type'],
                          (r['x1'],r['y1'],r['x2'],r['y2']))
    print('Annotated:',png,'\nEquipment CSV:',boxes,'\nAudit:',audit)
    return accepted,report,counts

def v7_main():
    print('DETECTOR VERSION: V7 TAG-FIRST + INDEPENDENT-CROP GEOMETRY')
    print('Script:',Path(__file__).resolve())
    path=INPUT_DIR/PFD_FILENAME
    if not path.is_file():
        raise FileNotFoundError(f'Original PFD not found: {path}. Edit PFD_FILENAME near the top.')
    if any(s in path.stem.lower() for s in ('_unified','_tag_first','_annotated')):
        raise ValueError('Select the ORIGINAL PFD, not the already annotated output.')
    original=read_img(path)
    v7_run_one(original,path,OUTPUT_DIR)

from collections import defaultdict

V8_FAMILIES = ('PK','TK','MX','DS','SG','CR','V','R','T','E','C','P','F','H','A')
V8_REGEX = re.compile(r'(PK|TK|MX|DS|SG|CR|V|R|T|E|C|P|F|H|A)\s*([1I][0-9OILSB]{5})(?:\s*([A-D]))?',re.I)
V8_OUTPUT = INPUT_DIR / 'PFD_Tag_First_V8_Results'
V8_OCR_SCALE = 5
V8_MIN_OCR_SCORE = 0.0
V8_CHECK_CONTEXT = True
V8_EXPECTED_FAMILIES = {'V':'VESSEL/COLUMN/DRUM', 'R':'REACTOR',
    'TK':'STORAGE TANK', 'T':'TOWER', 'P':'PUMP', 'E':'EXCHANGER',
    'C':'COMPRESSOR', 'A':'AIR COOLER', 'F':'FILTER', 'H':'HEATER',
    'PK':'PACKAGE', 'MX':'MIXER', 'DS':'DRUM/DEVICE', 'SG':'DEVICE','CR':'CRUSHER'}

def v8_clean_token(text):
    raw=str(text).upper().strip()
    raw=raw.replace('¥','V').replace('￥','V').replace('£','E').replace('€','C').replace('∨','V')
    raw=raw.replace('０','0').replace('１','1')
    raw=re.sub(r'^[\-_.~\\| ]+','',raw)
    raw=raw.replace(' ', '')

    raw=re.sub(r'[^A-Z0-9]','',raw)
    raw=re.sub(r'^VV+', 'V',raw)
    m=V8_REGEX.search(raw)
    if not m: return ''
    prefix=m.group(1).upper()
    digits=m.group(2).upper().translate(str.maketrans({'O':'0','I':'1','L':'1','S':'5','B':'8'}))
    if len(digits)!=6 or not digits.startswith('1'):return ''
    return prefix+digits

def v8_infer_header_tag(token,description):

    t=v8_clean_token(token)
    if t:return t, 'EXPLICIT_HEADER_OCR'
    digits=re.sub('[^A-Z0-9]','',str(token).upper())
    if not re.fullmatch(r'[1I][0-9OILSB]{5}',digits):return '', ''
    digits=digits.translate(str.maketrans({'I':'1','O':'0','L':'1','S':'5','B':'8'}))
    s=description.upper()
    if any(w in s for w in ('DRUM','SEPARATOR','VESSEL','COLUMN','CONTACTOR','ABSORBER','STRIPPER','SCRUBBER','ACCUMULATOR')):return 'V'+digits,'INFERRED_HEADER_CAPTION'
    if any(w in s for w in ('EXCHANGER','COOLER','CONDENSER','REBOILER')):return 'E'+digits,'INFERRED_HEADER_CAPTION'
    if 'PUMP' in s:return 'P'+digits,'INFERRED_HEADER_CAPTION'
    if 'TANK' in s:return 'TK'+digits,'INFERRED_HEADER_CAPTION'
    if any(w in s for w in ('COMPRESSOR','BLOWER')):return 'C'+digits,'INFERRED_HEADER_CAPTION'
    if 'REACTOR' in s:return 'R'+digits,'INFERRED_HEADER_CAPTION'
    return '', ''

def v8_header_inventory(image,header_words):
    H,W=image.shape[:2]
    tops=[x for x in header_words if .025*H<x['cy']<.051*H and
          x['cx']<.77*W and re.search(r'[1I][0-9OILSB]{5}',x['raw'])]
    tops=sorted(tops,key=lambda r:r['cx'])
    data={}
    for j,item in enumerate(tops):
        left=(tops[j-1]['cx']+item['cx'])/2 if j else item['cx']-75
        right=(tops[j+1]['cx']+item['cx'])/2 if j<len(tops)-1 else item['cx']+80
        caption=' '.join(str(t['raw']) for t in sorted(header_words,key=lambda a:(a['cy'],a['cx']))
               if (left<=t['cx']<right and item['cy']+5<t['cy']<.065*H))
        tag,source=v8_infer_header_tag(item['raw'],caption)
        if not tag:continue
        data[tag]={'tag':tag,'header':True,'header_source':source,'header_caption':caption,
            'heading_box':item['box'],'local':[], 'references':[]}
    return data

def v8_ref_box(image, words, rec):
    H,W=image.shape[:2]
    x,y=rec['cx'],rec['cy']
    if y<.075*H or y>.705*H:return True

    if x<.14*W or x>.70*W:
        a=[str(t['s']).upper() for t in words if abs(t['cy']-y)<16 and abs(t['cx']-x)<135]
        context=' '.join(a)
        if re.search(r'\b(FROM|TO|STORAGE|HEADER|TANK)\b',context):return True
    return False

def v8_focused_label(image, box, psm=7):
    import pytesseract
    H,W=image.shape[:2]
    x1,y1,x2,y2=box
    w=x2-x1;h=y2-y1

    x1=max(0,int(x1-max(8,w*.17)));x2=min(W,int(x2+max(12,w*.2)))
    y1=max(0,int(y1-max(4,h*.40)));y2=min(H,int(y2+max(5,h*.5)))
    patch=cv2.cvtColor(image[y1:y2,x1:x2],cv2.COLOR_BGR2GRAY)
    if patch.size==0:return ''
    patch=cv2.resize(patch,None,fx=V8_OCR_SCALE,fy=V8_OCR_SCALE,
                        interpolation=cv2.INTER_CUBIC)
    patch=cv2.copyMakeBorder(patch,6,6,8,8,cv2.BORDER_CONSTANT,value=255)
    return pytesseract.image_to_string(patch,config=f'--oem 3 --psm {psm}').strip()

def v8_inventory(image,words,header_words,legacy_header,legacy_local):
    H,W=image.shape[:2]
    entries=v8_header_inventory(image,header_words)
    for tag,record in legacy_header.items():
        if tag not in entries:
            entries[tag]={'tag':tag,'header':True,'header_source':'LEGACY_OCR',
               'header_caption':v7_header_caption(tag,legacy_header,header_words),
               'heading_box':record['box'],'local':[],'references':[]}
    scans=0; raw_references=[]

    for p in words:
        raw=str(p['s']).upper()
        if p['cy']<.073*H or p['cy']>.705*H:continue
        if not re.search(r'[1I][0-9OILSB]{5}',raw):continue
        if not (.012*W<p['cx']<.79*W):continue
        found=v8_clean_token(raw)
        original=found

        if scans<85:
            focused=v8_focused_label(image,p['box'],7);scans+=1
            if not v8_clean_token(focused) and not found and scans<85:
                focused2=v8_focused_label(image,p['box'],13);scans+=1
            else:focused2=''
            ftag=v8_clean_token(focused) or v8_clean_token(focused2)
            if ftag:found=ftag
        else: focused='';focused2=''

        if not found:
            digits=re.sub(r'[^A-Z0-9]','',raw)
            if re.fullmatch(r'1[0-9OILSB]{5}',digits):
                num=digits.translate(str.maketrans({'I':'1','O':'0','L':'1','S':'5','B':'8'}))
                options=[t for t in entries if t.endswith(num)]
                if len(options)==1:found=options[0]
        if not found:continue
        pos={'box':p['box'],'cx':p['cx'],'cy':p['cy'],
             'original':raw,'focused':focused,'source':'FOCUSED_OCR' if found!=original else 'GLOBAL_OCR',
             'confirmed':bool(v8_clean_token(focused))}

        off_page = v8_ref_box(image,words,p)
        if p['cx'] < .105*W and not found.startswith('V') and not v8_clean_token(raw):
            off_page = True
        if p['cx'] > .70*W and found.startswith('TK'):
            off_page = True
        if off_page:
            raw_references.append({'tag':found,**pos})
            if found not in entries:
                entries[found]={'tag':found,'header':False,'header_caption':'',
                     'header_source':'','heading_box':None,'local':[],'references':[]}
            entries[found]['references'].append(pos)
        else:
            if found not in entries:
                entries[found]={'tag':found,'header':False,'header_caption':'',
                     'header_source':'','heading_box':None,'local':[],'references':[]}
            entries[found]['local'].append(pos)
    for tag, p in legacy_local.items():
        if tag not in entries:
            entries[tag]={'tag':tag,'header':False,'header_caption':'',
                     'header_source':'','heading_box':None,'local':[],'references':[]}
        if not any(abs(q['cx']-p['cx'])<35 and abs(q['cy']-p['cy'])<21
                   for q in entries[tag]['local']):
            entries[tag]['local'].append({'box':p['box'],'cx':p['cx'],'cy':p['cy'],
                'original':p['tag'],'focused':'','source':p['source'],'confirmed':False})
    return entries,raw_references,scans

V9_OUTPUT = INPUT_DIR / 'Vessel_Drum_Tower_V9_Results'
V9_INCLUDE_REACTORS = True
V9_INCLUDE_STORAGE_TANKS = False
V9_SHOW_REVIEW = True
V9_SAVE_TAG_CROPS = True
V9_SAVE_BASE_GEOMETRY = False
V7_SAVE_CROPS = False

V9_COLUMN_TERMS = re.compile(
    r'\b(COLUMN|TOWER|STRIPPER|ABSORBER|FRACTIONATOR|CONTACTOR|STABILIZER|'
    r'RECTIFIER|DEBUTANIZER|DEPROPANIZER|REGENERATOR|DISTILLATION)\b',re.I)
V9_DRUM_TERMS = re.compile(
    r'\b(DRUM|KO[ -]?DRUM|KNOCK[ -]?OUT|RECEIVER|ACCUMULATOR|REFLUX DRUM)\b',re.I)
V9_SEPARATOR_TERMS = re.compile(r'\b(SEPARATOR|SCRUBBER|COALESCER)\b',re.I)

def v9_is_target(tag):
    prefix=re.match(r'^[A-Z]+',tag)
    if not prefix:return False
    return prefix[0] in ({'V','T','R'} if V9_INCLUDE_REACTORS else {'V','T'}) or (
        V9_INCLUDE_STORAGE_TANKS and prefix[0]=='TK')

def v9_clean_reference(image, word, words, entry):

    return v8_ref_box(image,words,word)

def v9_inventory_only(image, words, header_words, legacy_header, legacy_local):

    raw, _refs, npasses = v8_inventory(image,words,header_words,
                                      legacy_header,legacy_local)
    inv={k:v for k,v in raw.items() if v9_is_target(k)}

    for tag, p in legacy_local.items():
        if not v9_is_target(tag):continue
        r=inv.setdefault(tag,{'tag':tag,'header':False,'header_source':'',
                    'header_caption':'','heading_box':None,'local':[],
                    'references':[]})
        if not any(abs(q['cx']-p['cx'])<30 and abs(q['cy']-p['cy'])<20
                   for q in r['local']):
            r['local'].append({'box':p['box'],'cx':p['cx'],'cy':p['cy'],
                     'source':p.get('source','LOCAL_OCR'),'original':tag,
                     'focused':'','confirmed':False})
    return inv,npasses

def v9_header_for_reconciler(inventory,legacy_header):
    header={k:v for k,v in legacy_header.items() if k in inventory}
    for tag, item in inventory.items():
        if not item.get('header') or not item.get('heading_box'):continue
        b=item['heading_box']
        header[tag]={'tag':tag,'raw':tag,'box':b,
               'cx':(b[0]+b[2])/2,'cy':(b[1]+b[3])/2}
    return header

def v9_local_for_reconciler(inventory,image):
    result={}
    H,W=image.shape[:2]
    for tag,item in inventory.items():
        good=[]
        for p in item['local']:
            if not (.075*H<=p['cy']<=.722*H and .015*W<=p['cx']<=.77*W):
                continue
            good.append(p)
        if not good:continue

        good.sort(key=lambda p:(bool(p.get('confirmed')),
                    p.get('source','').startswith('EXPLICIT'),
                    .15*W<p['cx']<.70*W),reverse=True)
        p=good[0]
        result[tag]={'tag':tag,'box':p['box'],'source':p.get('source','FOCUSED_OCR'),
              'cx':p['cx'],'cy':p['cy'],'strength':3 if p.get('confirmed') else 2,
              'occurrences':len(good)}
    return result

def v9_internal_trays(img,box):

    gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    b=cv2.threshold(gray,0,255,cv2.THRESH_BINARY_INV|cv2.THRESH_OTSU)[1]
    x1,y1,x2,y2=[int(x) for x in box]
    w=x2-x1;h=y2-y1
    if w<17 or h<30:return 0
    xs=max(0,x1+round(.14*w));xe=min(b.shape[1],x2-round(.14*w))
    if xe-xs<8:return 0
    ya=max(0,y1+round(.18*h));yb=min(b.shape[0],y2-round(.18*h))
    lines=[]
    for y in range(ya,yb):
        strip=b[y,xs:xe]
        amount=(strip>0).mean()
        if amount>.55:lines.append(y)
    if not lines:return 0

    n=1
    for i in range(1,len(lines)):
        if lines[i]-lines[i-1]>max(3,round(.012*h)):n+=1
    return n

def v9_classify(tag,entry,box,image,raw_shape=''):

    name=re.sub(r'\s+',' ',entry.get('header_caption','').upper()).strip()
    kind='VESSEL';subtype='UNSPECIFIED';reason=[]
    x1,y1,x2,y2=box;w=max(1,x2-x1);h=max(1,y2-y1)
    aspect=h/w;trays=v9_internal_trays(image,box)
    if tag.startswith('R'):
        kind='REACTOR';subtype='VERTICAL REACTOR' if aspect>=1 else 'REACTOR VESSEL'
        reason.append('R tag')
    elif tag.startswith('TK'):
        kind='STORAGE TANK';subtype='STORAGE TANK';reason.append('TK tag')
    elif V9_DRUM_TERMS.search(name):
        kind='DRUM';subtype='KO DRUM' if re.search(r'\b(KO|K\.O\.|KNOCK.?OUT)\b',name) else ('SEPARATOR DRUM' if V9_SEPARATOR_TERMS.search(name) else 'PROCESS DRUM')
        reason.append('header says DRUM')
    elif V9_SEPARATOR_TERMS.search(name):
        kind='SEPARATOR';subtype='SEPARATOR VESSEL';reason.append('header says SEPARATOR')
    elif V9_COLUMN_TERMS.search(name):
        kind='COLUMN/TOWER';subtype='PROCESS COLUMN';reason.append('column title')
    elif tag.startswith('T') and not tag.startswith('TK'):
        kind='COLUMN/TOWER';subtype='TOWER';reason.append('T tag')
    elif aspect<.80:
        kind='DRUM';subtype='HORIZONTAL VESSEL';reason.append('horizontal capsule')
    elif aspect>=2.1 and trays>=3:
        kind='COLUMN/TOWER';subtype='TRAY COLUMN - GEOMETRY INFERRED'
        reason.append(f'{trays} internal trays')
    elif aspect>=1.2:
        kind='VESSEL';subtype='VERTICAL PRESSURE VESSEL'
        reason.append('parallel side walls + end caps')
    else:
        kind='VESSEL';subtype='OTHER VESSEL'
    reason+=['aspect={:.2f}'.format(aspect),f'tray_lines={trays}',
              'shape='+str(raw_shape)[:80]]
    return kind,subtype,'; '.join(reason)

def v9_vertical_pair_rescue(image,anchor,other_boxes):

    H,W=image.shape[:2]
    ax,ay=anchor['cx'],anchor['cy']
    halfw=max(115,round(.083*W));up=max(175,round(.19*H));down=90
    xa=max(round(.02*W),round(ax-halfw));xb=min(round(.765*W),round(ax+halfw))
    ya=max(round(.083*H),round(ay-up));yb=min(round(.72*H),round(ay+down))
    if xb-xa<40 or yb-ya<60:return []
    crop=image[ya:yb,xa:xb]
    gray=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY)
    binary=cv2.threshold(gray,0,255,cv2.THRESH_BINARY_INV|cv2.THRESH_OTSU)[1]

    vert=cv2.morphologyEx(binary,cv2.MORPH_OPEN,
                          cv2.getStructuringElement(cv2.MORPH_RECT,(1,27)))
    num,labels,stats,centers=cv2.connectedComponentsWithStats(vert,8)
    lines=[]
    for i in range(1,num):
        x,y,w,h,area=stats[i]
        if h<max(30,round(H*.022)) or w>max(6,h*.18):continue
        if area<max(22,h*.45):continue
        lines.append((round(xa+x+w/2),ya+y,ya+y+h,w))
    pairs=[]
    for i,left in enumerate(lines):
        for right in lines[i+1:]:
            x1,t1,b1,_=left;x2,t2,b2,_=right
            if x1>x2:x1,x2,t1,t2,b1,b2=x2,x1,t2,t1,b2,b1
            sep=x2-x1
            if not (max(18,W*.008)<sep<W*.075):continue
            top=max(t1,t2);bottom=min(b1,b2)
            length=bottom-top
            if length<max(28,.028*H):continue
            overlap=length/max(1,max(b1,b2)-min(t1,t2))
            if overlap<.67:continue

            yl=max(ya,round(min(t1,t2)-.65*sep));yr=min(yb,round(top+.23*sep))
            top_scan=binary[max(0,yl-ya):max(0,yr-ya),max(0,x1-xa):min(binary.shape[1],x2-xa+1)]
            upper_arc=(top_scan>0).sum()/max(1,top_scan.shape[0]*sep) if top_scan.size else 0
            c0=max(0,int((x1+x2)/2-xa-sep*.22))
            c1=min(binary.shape[1],int((x1+x2)/2-xa+sep*.22)+1)
            center_top=binary[max(0,yl-ya):max(0,top-ya),c0:c1]
            arch=bool(center_top.size and (center_top>0).any())
            bottomline=binary[max(0,bottom-ya-5):min(binary.shape[0],bottom-ya+7),
                              max(0,x1-xa):min(binary.shape[1],x2-xa+1)]
            bottom_scan=(bottomline>0).sum()/max(1,bottomline.size) if bottomline.size else 0

            if not (upper_arc>.042 and arch and bottom_scan>.075):continue

            y0=max(ya,round(min(t1,t2)-.60*sep));y1=max(b1,b2)
            box=(x1,y0,x2,y1)
            if (y1-y0)/sep<1.12:continue
            dx=max(0,box[0]-ax,ax-box[2])
            dy=max(0,box[1]-ay,ay-box[3])
            if dx>max(65,.9*sep) or dy>max(60,.45*(box[3]-box[1])):continue
            if any(_overlap(box,old)[1]>.62 for old in other_boxes):continue
            score=.62+.12*min(1,upper_arc/.1)+.10*min(1,bottom_scan/.22)+.10*overlap+.05*arch
            pairs.append({'box':box,'type':'VESSEL','geometry':min(.96,score),
                     'shape':'parallel walls + arched top + bottom closure',
                     'source':'V9_VERTICAL_WALL_PAIR'})

    return sorted(pairs,key=lambda d:d['geometry'],reverse=True)

def v9_header_only_search(image,entry,initial,used):

    b=entry.get('heading_box')
    if not b:return None
    hx=(b[0]+b[2])/2
    H,W=image.shape[:2]
    valid=[]
    for d in initial:
        if d['type']=='REVIEW' or d.get('score',0)<.82:continue
        bx=d['box'];cx=(bx[0]+bx[2])/2
        if not (.12*H<(bx[1]+bx[3])/2<.69*H):continue
        if abs(cx-hx)>max(85,.060*W):continue
        if any(_overlap(bx,taken)[1]>.40 for taken in used):continue
        geometry=d.get('score',0)
        score=geometry-.16*abs(cx-hx)/max(85,.060*W)
        valid.append((score,d))
    valid.sort(key=lambda q:q[0],reverse=True)
    if not valid or valid[0][0]<.81:return None
    if len(valid)>1 and valid[0][0]-valid[1][0]<.055:return None
    result=dict(valid[0][1]);result['source']='V9_HEADING_ALIGNED_GEOMETRY'
    return result

def v9_writes(path,items,fields):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore')
        writer.writeheader();writer.writerows(items)

def v9_annotate(original,found,missing,sx,sy):
    out=original.copy()
    palette={'DRUM':(245,90,35),'SEPARATOR':(190,65,140),
        'VESSEL':(210,110,45),'COLUMN/TOWER':(45,160,40),
        'REACTOR':(115,130,0),'STORAGE TANK':(170,70,150)}
    for rec in found:
        x1,y1,x2,y2=(int(round(v*k)) for v,k in zip(rec['box'],(sx,sy,sx,sy)))
        clr=palette.get(rec['category'],(200,100,20))
        cv2.rectangle(out,(x1,y1),(x2,y2),clr,5)
        label=f"{rec['tag']} {rec['category']}"
        scale=max(.37,min(.60,original.shape[1]/3800))
        (tw,th),base=cv2.getTextSize(label,cv2.FONT_HERSHEY_SIMPLEX,scale,1)
        tx=max(0,min(x1,original.shape[1]-tw-5))
        ty=y1-7 if y1-7>th+6 else y2+th+8
        cv2.rectangle(out,(tx,max(0,ty-th-3)),(tx+tw+3,ty+4),(255,255,255),-1)
        cv2.putText(out,label,(tx,ty),cv2.FONT_HERSHEY_SIMPLEX,scale,clr,1,cv2.LINE_AA)
    if V9_SHOW_REVIEW:
        for item in missing:
            for p in item.get('local',[])[:1]:
                x,y=int(p['cx']*sx),int(p['cy']*sy)
                cv2.circle(out,(x,y),13,(0,155,245),2)
                cv2.putText(out,'UNMATCHED '+item['tag'],(x+16,y-5),
                    cv2.FONT_HERSHEY_SIMPLEX,.42,(0,130,225),1,cv2.LINE_AA)
    return out

def v9_run_image(image_path,outdir=None):
    image_path=Path(image_path)
    if not image_path.is_file():raise FileNotFoundError(str(image_path))
    if re.search(r'(_v\d+|_unified|annotated|_tags_and_equipment)',
                 image_path.stem,re.I):
        raise ValueError('Use the ORIGINAL PFD, not an annotated detector output.')
    dest=Path(outdir) if outdir else V9_OUTPUT
    dest.mkdir(parents=True,exist_ok=True)
    original=read_img(image_path)
    image,sx,sy=working_image_and_scale(original)
    H,W=image.shape[:2]

    words,ocr_ok=get_ocr(image)
    if not ocr_ok:raise RuntimeError('Tesseract unavailable. Set TESSERACT_EXE.')
    legacy_header,header_words=v7_ocr_header(image)
    legacy_local=v7_local_tags(words,legacy_header,image)
    inventory,passes=v9_inventory_only(image,words,header_words,legacy_header,legacy_local)

    header=v9_header_for_reconciler(inventory,legacy_header)
    locals_=v9_local_for_reconciler(inventory,image)
    print('\n======= V9 TARGET EQUIPMENT TAGS: BEFORE GEOMETRY =======')
    for tag,entry in sorted(inventory.items()):
        print(f"  {tag:12s} header={bool(entry['header'])}  local={len(entry['local'])}  "
              f"reference={len(entry['references'])}  title={entry['header_caption']}")
    print('Distinct vessel-family tags:',len(inventory),'OCR refinement passes:',passes)
    firstfile=dest/(image_path.stem+'_V9_inventory_FIRST.csv')
    v9_writes(firstfile,[{'tag':k,'header':int(v['header']),
         'local_count':len(v['local']),'references':len(v['references']),
         'description':v['header_caption'],
         'local_positions':';'.join(f"{round(p['cx']*sx)},{round(p['cy']*sy)}" for p in v['local'])}
         for k,v in sorted(inventory.items())],
         ['tag','header','local_count','references','description','local_positions'])

    global INCLUDE_STORAGE_TANKS
    INCLUDE_STORAGE_TANKS=V9_INCLUDE_STORAGE_TANKS
    initial=v7_initial_geometry(image,words,ocr_ok)
    initial=[d for d in initial if d['type'] in
             {'VESSEL','COLUMN/TOWER','DRUM','SEPARATOR','REACTOR','TANK'}]
    print('Global vessel-family geometry proposals:',len(initial))

    extras=v7_read_tags_under_existing_shells(image,initial,locals_,header)
    for ent in extras:
        tag=ent['tag']
        if not v9_is_target(tag):continue
        if tag not in inventory:
            inventory[tag]={'tag':tag,'header':False,'header_source':'',
                'header_caption':'','heading_box':None,'local':[], 'references':[]}
        if tag not in locals_:
            locals_[tag]=ent
            inventory[tag]['local'].append({'box':ent['box'],'cx':ent['cx'],
                    'cy':ent['cy'],'source':'GEOMETRY_ASSISTED_OCR',
                    'original':tag,'confirmed':False})
    if extras:print('Tag recovery near shapes:',[x['tag'] for x in extras])

    verified,report,_counts=v7_reconcile(image,words,header,header_words,
                        locals_,initial,dest,image_path.stem)
    matched={}
    for det in verified:
        tag=det.get('tag','')
        if tag in inventory and det['type']!='REVIEW' and tag not in matched:
            matched[tag]=det

    for tag,entry in sorted(inventory.items()):
        if tag in matched:continue
        used=[v['box'] for v in matched.values()]
        if entry['local']:
            for anchor in entry['local']:
                rescues=v9_vertical_pair_rescue(image,anchor,used)
                if not rescues:continue
                top=rescues[0]
                if len(rescues)>1 and rescues[0]['geometry']-rescues[1]['geometry']<.035:
                    continue
                matched[tag]={'tag':tag,'box':top['box'],'type':'VESSEL',
                    'shape':top['shape'],'source':top['source'],
                    'score':top['geometry'],'evidence':'tag-local wall-pair and curved cap'}
                print('V9 RESCUED:',tag,top['box'])
                break
        elif entry['header']:
            d=v9_header_only_search(image,entry,initial,used)
            if d:
                d['tag']=tag;matched[tag]=d
                print('V9 HEADER-ONLY REVIEW MATCH:',tag,d['box'])

    used=[];found=[];audit=[]
    for tag,entry in sorted(inventory.items()):
        obj=matched.get(tag)
        if obj is not None and any(_overlap(obj['box'],d['box'])[1]>.62 for d in used):
            obj=None
        if obj is not None:
            category,subtype,evidence=v9_classify(tag,entry,obj['box'],
                                                image,obj.get('shape',''))
            conf=float(obj.get('score',.0))
            rec={'tag':tag,'box':obj['box'],'category':category,
                 'subtype':subtype,'score':round(min(1,conf),3),
                 'method':obj.get('source',''),
                 'geometry_evidence':obj.get('evidence',''),
                 'classification_evidence':evidence}
            found.append(rec);used.append(rec)
            status='MATCHED_SHAPE'
        else:
            if not entry['local'] and entry['references'] and not entry['header']:
                status='EXTERNAL_REFERENCE_NOT_DRAWN'
            elif entry['header'] and not entry['local']:
                status='HEADER_ONLY_NO_VERIFIED_SHAPE'
            else:
                status='UNMATCHED_LOCAL_TAG'
        row={'tag':tag,'status':status,'header_title':entry['header_caption'],
             'local_tag_count':len(entry['local']),'off_page_refs':len(entry['references']),
             'category':'','subtype':'','score':'','x1':'','y1':'','x2':'','y2':'',
             'method':'','classification_evidence':''}
        if obj is not None:
            x1,y1,x2,y2=rec['box']
            row.update({'category':rec['category'],'subtype':rec['subtype'],
                 'score':rec['score'],'method':rec['method'],
                 'classification_evidence':rec['classification_evidence'],
                 'x1':round(x1*sx),'y1':round(y1*sy),
                 'x2':round(x2*sx),'y2':round(y2*sy)})
        audit.append(row)
    missing=[dict(item,tag=tag) for tag,item in inventory.items()
               if tag not in {d['tag'] for d in found}
               and (item['local'] or item['header'])]
    auditcols=['tag','status','header_title','local_tag_count','off_page_refs',
               'category','subtype','score','x1','y1','x2','y2','method',
               'classification_evidence']
    v9_writes(dest/(image_path.stem+'_V9_audit.csv'),audit,auditcols)
    v9_writes(dest/(image_path.stem+'_V9_equipment.csv'),
           [r for r in audit if r['status']=='MATCHED_SHAPE'],auditcols)
    out=v9_annotate(original,found,missing,sx,sy)
    saved=dest/(image_path.stem+'_V9_VESSELS_ONLY.png')
    save_img(saved,out)
    if V9_SAVE_TAG_CROPS and missing:
        cropsdir=dest/(image_path.stem+'_unmatched_tag_crops')
        cropsdir.mkdir(parents=True,exist_ok=True)
        for item in missing:
            for z,loc in enumerate(item['local'][:2]):
                a,b,c,d=[int(v) for v in (
                     max(0,loc['cx']-.085*W),max(0,loc['cy']-.20*H),
                     min(W,loc['cx']+.085*W),min(.725*H,loc['cy']+.095*H))]
                if c>a and d>b:
                    patch=image[b:d,a:c].copy()
                    cv2.circle(patch,(round(loc['cx']-a),round(loc['cy']-b)),
                               max(25,round(.05*W)),(255,80,200),2)
                    save_img(cropsdir/f"{item['tag']}_crop_{z}.png",patch)
    expected=sum(bool(r['local'] or r['header']) for r in inventory.values())
    unresolved=[r['tag'] for r in audit if r['status'] in
            ('UNMATCHED_LOCAL_TAG','HEADER_ONLY_NO_VERIFIED_SHAPE')]
    print('\n======= V9 ONLY: VESSELS / DRUMS / COLUMNS / TOWERS =======')
    print('Local-or-header vessel-family identifiers:',expected)
    print('One-to-one geometrically matched symbols:',len(found))
    for obj in found:
        print(f"  {obj['tag']:<12} {obj['category']:<15} {obj['subtype']:<26}",
               obj['box'],obj['method'])
    print('Unresolved IDs:',', '.join(unresolved) or '(none)')
    print('Annotated:',saved)
    print('OCR-first inventory:',firstfile)
    print('Audit:',dest/(image_path.stem+'_V9_audit.csv'))
    return found,audit

def main():
    path=INPUT_DIR/PFD_FILENAME
    v9_run_image(path,V9_OUTPUT)

if __name__=='__main__':
    main()
