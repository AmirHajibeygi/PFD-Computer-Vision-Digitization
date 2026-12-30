from pathlib import Path
import csv
import hashlib
import math
import re

import cv2
import numpy as np

IMAGE_PATH = Path(r"C:\Users\User\Desktop\New folder (2)\7.jpg")
OUTPUT_FOLDER = IMAGE_PATH.parent / "pump_stage_results"
PUMP_SAMPLES_FOLDER = Path(r"C:\Users\User\Desktop\New folder (2)\Pump Samples")

PROCESS_X_RANGE = (0.014, 0.775)
PROCESS_Y_RANGE = (0.045, 0.730)

TARGET_WIDTH = 2048
MIN_MATCH = 0.56
MIN_CIRCLE_SUPPORT = 0.42
SAVE_ALL_CANDIDATES = True
USE_OCR = True
AGGRESSIVE_TEXT_MASK = True

def write_image(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)

    ok, buf = cv2.imencode(path.suffix or '.png', image)
    if not ok:
        raise IOError(f"Could not encode {path}")
    try:
        buf.tofile(str(path))
    except OSError as exc:
        raise IOError(f"Could not write {path}: {exc}") from exc

def prepare(image):
    h, w = image.shape
    scale = max(1.0, TARGET_WIDTH / w)
    if scale > 1:
        image = cv2.resize(image, None, fx=scale, fy=scale,
                           interpolation=cv2.INTER_CUBIC)
    return image, scale

def find_table_top(gray, right_x):

    h, w = gray.shape
    ink = (gray < 180).astype(np.uint8) * 255
    roi = ink[:, :right_x]
    long_rows = cv2.morphologyEx(
        roi, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT,
                                  (max(40,round(0.40*w)), 1)))
    count = np.count_nonzero(long_rows,axis=1)
    start,stop=round(.61*h),round(.87*h)
    candidate_rows=np.flatnonzero(count[start:stop] > .39*w)+start

    rows=[]
    for y in candidate_rows:
        if not rows or y-rows[-1] > 3:
            rows.append(int(y))
    for y in rows:
        below=sum(1 for z in rows if y+4<=z<=y+0.11*h)
        if below >= 3:
            return max(0,y-6)
    return round(PROCESS_Y_RANGE[1]*h)

def find_right_panel_start(gray):

    h,w=gray.shape
    ink=(gray<180).astype(np.uint8)*255
    vertical=cv2.morphologyEx(ink,cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT,(1,max(40,round(.50*h)))))
    counts=np.count_nonzero(vertical,axis=0)
    indexes=np.flatnonzero(counts[round(.69*w):round(.88*w)]>.52*h)
    if indexes.size:
        return max(0,int(indexes[0]+round(.69*w)-7))
    return round(PROCESS_X_RANGE[1]*w)

def cut_process_region(gray):
    h, w = gray.shape
    x0 = round(w * PROCESS_X_RANGE[0])
    x1 = find_right_panel_start(gray)
    y0 = round(h * PROCESS_Y_RANGE[0])
    y1 = find_table_top(gray,x1)
    if not (x1 > x0 + 100 and y1 > y0 + 100):
        raise ValueError("Invalid process crop parameters")
    return gray[y0:y1, x0:x1].copy(), (x0, y0, x1, y1)

def ink_of(gray):
    return cv2.threshold(gray, 0, 255,
                         cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]

def find_ocr_mask(roi):

    ink = ink_of(roi)
    text_mask = np.zeros_like(roi)
    words = []
    if USE_OCR:
        try:
            import pytesseract
            from pytesseract import Output
            import os
            if os.name == 'nt':
                possible = Path(r'C:\Program Files\Tesseract-OCR\tesseract.exe')
                if possible.exists():
                    pytesseract.pytesseract.tesseract_cmd = str(possible)
            data = pytesseract.image_to_data(roi, config='--psm 11',
                                            output_type=Output.DICT)
            for i, token in enumerate(data['text']):
                txt = token.strip()
                try:
                    conf = float(data['conf'][i])
                except (ValueError, TypeError):
                    conf = -1
                if conf < 25 or not re.search(r'[a-zA-Z0-9]', txt):
                    continue
                x = int(data['left'][i]); y = int(data['top'][i])
                w = int(data['width'][i]); h = int(data['height'][i])
                if w < 2 or h < 3 or w > 0.50 * roi.shape[1]:
                    continue
                p = 2
                cv2.rectangle(text_mask, (max(0, x-p), max(0, y-p)),
                              (min(roi.shape[1]-1, x+w+p),
                               min(roi.shape[0]-1, y+h+p)), 255, -1)
                words.append((txt, x, y, w, h))
            print(f'  OCR detected {len(words)} text items')
        except Exception as e:
            print(f'  OCR unavailable ({str(e)[:110]}). '
                  'Text may remain; install pytesseract + Tesseract OCR.')

    if AGGRESSIVE_TEXT_MASK:

        long_h = cv2.morphologyEx(
            ink, cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_RECT, (24, 1)))
        long_v = cv2.morphologyEx(
            ink, cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_RECT, (1, 24)))
        glyphs = cv2.subtract(ink, cv2.bitwise_or(long_h, long_v))
        words_like = cv2.morphologyEx(
            glyphs, cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_RECT, (7, 2)))
        total, label_img, stats, _ = cv2.connectedComponentsWithStats(
            words_like, 8)
        for i in range(1, total):
            x, y, w, h, area = map(int, stats[i])
            if not (13 <= w <= 160 and 4 <= h <= 24):
                continue
            if not (1.9 <= w / max(h, 1) <= 17):
                continue
            if not (0.08 < area / (w*h) < 0.83):
                continue

            roi_ink = ink[y:y+h, x:x+w]
            if np.count_nonzero(roi_ink) < 9:
                continue
            cv2.rectangle(text_mask, (max(0, x-1), max(0, y-1)),
                          (min(roi.shape[1]-1, x+w+1),
                           min(roi.shape[0]-1, y+h+1)), 255, -1)

    cleaned = roi.copy()
    cleaned[text_mask != 0] = 255

    binary=(cleaned<170).astype(np.uint8)*255
    total,_,stats,_ = cv2.connectedComponentsWithStats(binary,8)
    for i in range(1,total):
        x,y,w,h,area = map(int,stats[i])
        if (2 <= w <= 20 and 3 <= h <= 19 and 4 <= area <= 115
                and 0.22 <= w/max(1,h) <= 4.5):
            cv2.rectangle(text_mask,(max(0,x-1),max(0,y-1)),
               (min(roi.shape[1]-1,x+w+1),
                min(roi.shape[0]-1,y+h+1)),255,-1)
    cleaned[text_mask != 0] = 255
    return cleaned, text_mask, words

def polar_support(ink, x, y, r):
    if r < 7 or x-r-3<0 or y-r-3<0 or x+r+3>=ink.shape[1] or y+r+3>=ink.shape[0]:
        return 0.0
    t = np.linspace(0, 2*np.pi, 96, endpoint=False)
    observations=[]
    for rad in [r-2, r-1, r, r+1, r+2]:
        xx = np.rint(x+rad*np.cos(t)).astype(int)
        yy = np.rint(y+rad*np.sin(t)).astype(int)
        observations.append(ink[yy, xx] != 0)
    return float(np.mean(np.any(observations, axis=0)))

def circular_candidates(gray):

    ink = ink_of(gray)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    raw = []
    for accumulator in (17, 23):
        circles = cv2.HoughCircles(
            blurred, cv2.HOUGH_GRADIENT, dp=1, minDist=16,
            param1=110, param2=accumulator, minRadius=9, maxRadius=36)
        if circles is not None:
            raw.extend((round(x), round(y), round(r))
                       for x,y,r in circles[0])

    horizontal = cv2.morphologyEx(
        ink, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT,(17,1)))
    vertical = cv2.morphologyEx(
        ink, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT,(1,17)))
    arcs = cv2.subtract(ink, cv2.bitwise_or(horizontal,vertical))
    contours, _ = cv2.findContours(arcs, cv2.RETR_LIST,
                                   cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        if len(contour) < 13: continue
        x,y,w,h = cv2.boundingRect(contour)
        if not (16 < w < 90 and 16 < h < 90): continue
        if not (0.67 < w/max(h,1) < 1.50): continue
        (cx,cy),r = cv2.minEnclosingCircle(contour)
        if 9 <= r <= 40:
            raw.append((round(cx),round(cy),round(r)))

    valid = []
    for x,y,r in raw:
        coverage = polar_support(ink,x,y,r)
        if coverage >= 0.28:
            valid.append((x,y,r,coverage))
    valid.sort(key=lambda c:-c[3])
    unique=[]
    for cand in valid:
        if any((cand[0]-c[0])**2+(cand[1]-c[1])**2 < 10**2 for c in unique):
            continue
        unique.append(cand)
        if len(unique) >= 650: break
    return unique

def sample_circle_anchor(ink):

    h, w = ink.shape
    smooth = cv2.GaussianBlur(255 - ink, (3, 3), 0)
    minr = max(6, round(min(h, w) * 0.16))
    maxr = max(minr + 3, round(min(h, w) * 0.46))
    circles = cv2.HoughCircles(
        smooth, cv2.HOUGH_GRADIENT, dp=1, minDist=12,
        param1=85, param2=11, minRadius=minr, maxRadius=maxr
    )
    hits = []
    if circles is not None:
        for cx, cy, r in circles[0]:
            cx, cy, r = int(round(cx)), int(round(cy)), int(round(r))

            if cy > 0.72 * h or cx < 0.12 * w or cx > 0.88 * w:
                continue
            rim = polar_support(ink, cx, cy, r)
            hits.append((rim, cx, cy, r))
    if not hits:
        return None
    rim, cx, cy, r = max(hits, key=lambda t: t[0])
    if rim < 0.30:
        return None
    return cx, cy, r

SAMPLE_IMAGE_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}
SAMPLE_DIR_HINTS = {'pumpsamples', 'pumpsample', 'pumpreference', 'pumpreferences',
                    'pumptemplates', 'pumpimages', 'pump'}

def _sample_files(folder):

    if not folder.is_dir():
        return []
    try:
        return sorted(p for p in folder.rglob('*')
                      if p.is_file() and p.suffix.lower() in SAMPLE_IMAGE_EXTENSIONS
                      and p.name.lower().startswith('pump'))
    except (OSError, PermissionError):
        return []

def _folder_key(name):
    return ''.join(ch.lower() for ch in str(name) if ch.isalnum())

def _nearby_folders(root, max_depth=3, max_dirs=700):

    from collections import deque
    queue = deque([(root, 0)])
    seen = set()
    visits = 0
    excluded = {'output', 'results', 'crops', 'venv', '.venv',
                '__pycache__', 'node_modules', '.git', 'site-packages'}
    while queue and visits < max_dirs:
        folder, depth = queue.popleft()
        try:
            resolved = str(folder.resolve()).casefold()
            if resolved in seen or not folder.is_dir():
                continue
            seen.add(resolved)
            visits += 1
            yield folder
            if depth >= max_depth:
                continue
            for child in folder.iterdir():
                if child.is_dir() and child.name.lower() not in excluded:
                    queue.append((child, depth + 1))
        except (OSError, PermissionError):
            continue

def resolve_pump_samples():

    script_dir = Path(__file__).resolve().parent
    cache = OUTPUT_FOLDER / 'last_pump_samples_folder.txt'
    exact = [PUMP_SAMPLES_FOLDER, script_dir / 'pump_samples',
             script_dir / 'Pump_Samples', IMAGE_PATH.parent / 'pump_samples',
             IMAGE_PATH.parent / 'Pump_Samples']
    if cache.is_file():
        try:
            saved = cache.read_text(encoding='utf-8').strip()
            if saved:
                exact.insert(1, Path(saved))
        except OSError:
            pass
    print('Configured pump folder:', PUMP_SAMPLES_FOLDER)
    print('Exists at that exact path:', PUMP_SAMPLES_FOLDER.is_dir())
    for folder in exact:
        files = _sample_files(folder)
        if files:
            print(f'Found {len(files)} pump image files in {folder}')
            return folder, files

    parents = [IMAGE_PATH.parent, script_dir]

    home = Path.home()
    parents += [home / 'Desktop', home / 'OneDrive' / 'Desktop']
    visited = set()

    for root in parents:
        if not root.is_dir():
            continue
        scored = []
        for folder in _nearby_folders(root):
            k = str(folder.resolve()).casefold()
            if k in visited:
                continue
            visited.add(k)
            key = _folder_key(folder.name)
            is_pump_folder = key in SAMPLE_DIR_HINTS or (
                'pump' in key and ('sample' in key or 'template' in key))
            if is_pump_folder:
                files = _sample_files(folder)
                if files:
                    scored.append((len(files), folder, files))
        if scored:
            _, folder, files = max(scored, key=lambda x: x[0])
            print(f'Automatically discovered {len(files)} sample images in {folder}')
            return folder, files

    for root in parents[:2]:
        if root.is_dir():
            loose = sorted(p for p in root.iterdir() if p.is_file()
                           and p.suffix.lower() in SAMPLE_IMAGE_EXTENSIONS
                           and p.stem.lower().startswith('pump'))
            if loose:
                print(f'Found {len(loose)} loose pump sample images in {root}')
                return root, loose

    print('\nThe configured pump folder cannot be accessed.')
    if IMAGE_PATH.parent.is_dir():
        try:
            names = [p.name for p in IMAGE_PATH.parent.iterdir() if p.is_dir()]
            print('Folders visible beside the PFD:', names[:40])
        except OSError:
            pass
    print('Choose the folder that contains Pump.png / Pump_11.png in the dialog.')
    chosen = None
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        root.attributes('-topmost', True)
        chosen = filedialog.askdirectory(
            parent=root,
            title='Select the folder containing your pump sample PNG images',
            initialdir=str(IMAGE_PATH.parent if IMAGE_PATH.parent.is_dir()
                           else script_dir))
        root.destroy()
    except Exception as exc:
        print('Folder-selection dialog unavailable:', exc)
    if chosen:
        folder = Path(chosen)
        files = _sample_files(folder)
        if files:
            try:
                cache.parent.mkdir(parents=True, exist_ok=True)
                cache.write_text(str(folder), encoding='utf-8')
            except OSError:
                pass
            print(f'Using user-selected folder: {folder} ({len(files)} images)')
            return folder, files
        raise FileNotFoundError(f'No files named Pump*.png/jpg were found under {folder}')
    raise FileNotFoundError(
        'No sample images found. Select the actual folder in Windows File Explorer, '
        'click the address bar and copy its exact location into PUMP_SAMPLES_FOLDER. '
        f'Configured folder was: {PUMP_SAMPLES_FOLDER}')

def templates():

    selected, paths = resolve_pump_samples()
    print(f'Pump samples directory selected: {selected}')

    bank = []
    seen = set()
    normalized_radius = 24.0
    loaded = 0
    for path in paths:
        signature = hashlib.sha256(path.read_bytes()).hexdigest()
        if signature in seen:
            continue
        seen.add(signature)
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if gray is None or min(gray.shape) < 20:
            print(f'  Skipping unreadable/small sample: {path.name}')
            continue
        ink = ink_of(gray)
        anchor = sample_circle_anchor(ink)
        if anchor is None:
            print(f'  Skipping {path.name}: no circular pump head found.')
            continue
        ax, ay, ar = anchor

        normalization = normalized_radius / ar
        new_w = max(16, round(gray.shape[1]*normalization))
        new_h = max(16, round(gray.shape[0]*normalization))
        normalized = cv2.resize(ink, (new_w,new_h), interpolation=cv2.INTER_AREA
                                if normalization < 1 else cv2.INTER_LINEAR)
        nx,ny = ax*new_w/gray.shape[1], ay*new_h/gray.shape[0]
        nr = ar*(new_w/gray.shape[1]+new_h/gray.shape[0])*0.5
        for flip in (False, True):
            changed = cv2.flip(normalized,1) if flip else normalized
            px = (new_w-1-nx) if flip else nx
            bank.append((path.name, changed, px, ny, nr))
        loaded += 1
    if not bank:
        raise ValueError('No usable circular pump samples found. '
                         'Ensure each crop includes a pump circle and base.')
    print(f'Loaded {loaded} unique pump images ({len(paths)} files) from: {selected}')
    return bank

def local_template_score(ink, x, y, r, bank):

    best = None
    H, W = ink.shape
    for name, example, ax, ay, ref_radius in bank:
        if ref_radius <= 0:
            continue
        for factor in (0.86, 0.96, 1.06, 1.16):
            scale = (r / ref_radius) * factor
            if not (0.22 <= scale <= 4.5):
                continue
            tw = max(10, round(example.shape[1] * scale))
            th = max(10, round(example.shape[0] * scale))
            if tw > W or th > H:
                continue
            templ = cv2.resize(example, (tw, th), interpolation=cv2.INTER_LINEAR)
            anchor_x = ax * tw / example.shape[1]
            anchor_y = ay * th / example.shape[0]

            pad = max(5, round(0.38*r))
            left = round(x - anchor_x - pad)
            top = round(y - anchor_y - pad)
            right = left + tw + 2*pad
            bottom = top + th + 2*pad
            if left < 0 or top < 0 or right > W or bottom > H:
                continue
            search = ink[top:bottom, left:right]
            response = cv2.matchTemplate(search, templ, cv2.TM_CCOEFF_NORMED)
            if not np.isfinite(response).all():
                continue
            _, value, _, loc = cv2.minMaxLoc(response)
            if best is None or value > best[0]:
                cx = round(left + loc[0] + anchor_x)
                cy = round(top + loc[1] + anchor_y)
                best = (float(value), cx, cy, name)
    return best

COARSE_SEARCH_WIDTH = 1050
COARSE_MATCH_MIN = 0.46
MAX_COARSE_PROTOTYPES = 6
MAX_LOCAL_REFINEMENTS = 120
SEARCH_RADII = (7, 9, 11, 13, 15, 18, 21)

def normalized_pump_icon(ink, ax, ay, r):

    xa, xb = round(ax - 1.55*r), round(ax + 1.55*r)
    ya, yb = round(ay - 1.20*r), round(ay + 1.95*r)
    if xb <= xa or yb <= ya:
        return None
    patch = np.zeros((yb-ya, xb-xa), dtype=np.uint8)
    H, W = ink.shape
    x0, x1 = max(0, xa), min(W, xb)
    y0, y1 = max(0, ya), min(H, yb)
    if x1 > x0 and y1 > y0:
        patch[y0-ya:y1-ya, x0-xa:x1-xa] = ink[y0:y1, x0:x1]
    return cv2.resize(patch, (62, 63), interpolation=cv2.INTER_AREA)

def choose_global_prototypes(bank):

    prototypes = []
    for name, ink, ax, ay, r in bank:
        icon = normalized_pump_icon(ink, ax, ay, r)
        if icon is None:
            continue
        duplicate = any(
            float(cv2.matchTemplate(icon, previous,
                                    cv2.TM_CCOEFF_NORMED)[0, 0]) > 0.86
            for _, previous in prototypes
        )
        if not duplicate:
            prototypes.append((name, icon))
        if len(prototypes) >= MAX_COARSE_PROTOTYPES:
            break
    if not prototypes:
        raise RuntimeError('Pump samples could not be normalized.')
    return prototypes

def full_image_pump_proposals(gray, bank):

    h, w = gray.shape
    scale = min(1.0, COARSE_SEARCH_WIDTH / w)
    if scale < 1:
        view = cv2.resize(gray, (round(w*scale), round(h*scale)),
                          interpolation=cv2.INTER_AREA)
    else:
        view = gray
    ink = ink_of(view)
    prototypes = choose_global_prototypes(bank)
    detections = []

    for radius in SEARCH_RADII:
        for name, icon in prototypes:
            tw, th = round(3.10*radius), round(3.15*radius)
            if tw >= ink.shape[1] or th >= ink.shape[0]:
                continue
            candidate = cv2.resize(icon, (tw, th),
                                   interpolation=cv2.INTER_AREA)
            response = cv2.matchTemplate(ink, candidate,
                                         cv2.TM_CCOEFF_NORMED)

            neighborhood = max(5, round(radius*.8)) | 1
            peakmap = cv2.dilate(response,
                cv2.getStructuringElement(cv2.MORPH_RECT,
                                          (neighborhood, neighborhood)))
            yy, xx = np.where((response >= COARSE_MATCH_MIN) &
                              (response >= peakmap - 0.0001))
            for y, x in zip(yy, xx):

                cx = (x + 0.50*tw)/scale
                cy = (y + (1.20/3.15)*th)/scale
                detections.append((float(response[y, x]), cx, cy,
                                   radius/scale, name))

    detections.sort(key=lambda v:-v[0])
    selected=[]
    for proposal in detections:
        _, x, y, r, _ = proposal
        if any((x-p[1])**2+(y-p[2])**2 <
               (0.95*max(r,p[3]))**2 for p in selected):
            continue
        selected.append(proposal)
        if len(selected) >= MAX_LOCAL_REFINEMENTS:
            break
    return selected

def detect_pumps(gray, candidates):

    bank = templates()
    ink = ink_of(gray)
    proposals = full_image_pump_proposals(gray, bank)
    print(f'  Full-image pump template candidates: {len(proposals)}')
    verified=[]
    for _, cx, cy, radius, _ in proposals:
        match=local_template_score(ink, round(cx), round(cy),
                                   max(9, round(radius)), bank)
        if match is None or match[0] < 0.56:
            continue
        score, x, y, reference = match
        verified.append(dict(
            x=x, y=y, radius=round(radius),
            template_score=round(score, 3),
            geometry_score=0.0,
            combined_score=round(score, 3),
            left_edges=0, right_edges=0, base_lines=0,
            status='full-image pump sample match',
            reference=reference
        ))

    verified.sort(key=lambda obj: -obj['template_score'])
    chosen=[]
    for item in verified:
        if any((item['x']-p['x'])**2+(item['y']-p['y'])**2
               < max(12, 0.90*max(item['radius'],p['radius']))**2
               for p in chosen):
            continue
        chosen.append(item)
    return sorted(chosen, key=lambda obj:(obj['y'],obj['x']))

SEED_SEARCH_WIDTH = 1600
SEED_SCALE_FACTORS = (0.76, 0.88, 1.00, 1.12, 1.26, 1.42)
SEED_PROPOSAL_THRESHOLD = 0.65
SEED_MAX_PROPOSALS = 100
NEW_PUMP_MIN_TEMPLATE = 0.56
NEW_PUMP_MIN_RIM = 0.52
NEW_PUMP_STRONG_SEED = 0.685
NEW_PUMP_MIN_TRIANGLE = 0.99
NEW_PUMP_RECOVERY_SAMPLE_FLOOR = 0.48

def _seed_pattern(gray, seed):

    x, y, r = seed['x'], seed['y'], seed['radius']
    r = float(r)
    x0, x1 = round(x-1.48*r), round(x+1.48*r)
    y0, y1 = round(y-1.21*r), round(y+2.02*r)
    if x0 < 0 or y0 < 0 or x1 >= gray.shape[1] or y1 >= gray.shape[0]:
        return None
    patch = ink_of(gray[y0:y1, x0:x1])
    hh, ww = patch.shape

    yy, xx = np.indices((hh, ww))
    xx = (xx + x0 - x) / r
    yy = (yy + y0 - y) / r
    mask = ((xx*xx + yy*yy <= 1.22**2) & (yy <= 1.12))
    mask |= ((yy > .65) & (yy < 1.93) & (np.abs(xx) < 1.47))

    return patch, (mask.astype(np.uint8)*255), (x-x0, y-y0), r

def _deduplicate_seed_proposals(items):
    items.sort(key=lambda v:-v[0])
    chosen=[]
    for v in items:
        sc,x,y,r=v
        if any((x-c[1])**2+(y-c[2])**2 < (0.85*max(r,c[3]))**2 for c in chosen):
            continue
        chosen.append(v)
        if len(chosen)>=SEED_MAX_PROPOSALS:
            break
    return chosen

def _seed_whole_image_candidates(gray, best):

    tpl_data = _seed_pattern(gray,best)
    if tpl_data is None:
        print('  Seed is too close to the process-region edge; second pass skipped.')
        return []
    patch,mask,anchor,seed_r=tpl_data
    h,w=gray.shape
    resize_factor=min(1.0, SEED_SEARCH_WIDTH/w)
    if resize_factor<1:
        view=cv2.resize(gray,(round(w*resize_factor),round(h*resize_factor)),
                        interpolation=cv2.INTER_AREA)
    else:
        view=gray
    image_ink=ink_of(view)

    image_feature=cv2.GaussianBlur(image_ink,(3,3),0)
    all_hits=[]
    for ratio in SEED_SCALE_FACTORS:
        factor=resize_factor*ratio
        tw=max(15,round(patch.shape[1]*factor))
        th=max(15,round(patch.shape[0]*factor))
        if tw>=image_feature.shape[1] or th>=image_feature.shape[0]:
            continue
        tp=cv2.resize(patch,(tw,th),interpolation=cv2.INTER_AREA if factor<1 else cv2.INTER_LINEAR)
        mk=cv2.resize(mask,(tw,th),interpolation=cv2.INTER_NEAREST)

        response=cv2.matchTemplate(image_feature,tp,cv2.TM_CCORR_NORMED,mask=mk)
        response=np.nan_to_num(response,nan=-1,posinf=-1,neginf=-1)
        k=max(5,round(seed_r*resize_factor*ratio))|1
        peaks=cv2.dilate(response,cv2.getStructuringElement(cv2.MORPH_RECT,(k,k)))
        ys,xs=np.where((response>=SEED_PROPOSAL_THRESHOLD)&(response>=peaks-0.00001))

        ranked=sorted(zip(ys,xs),key=lambda a:-float(response[a[0],a[1]]))[:90]
        for iy,ix in ranked:
            cx=(ix+anchor[0]*factor)/resize_factor
            cy=(iy+anchor[1]*factor)/resize_factor
            all_hits.append((float(response[iy,ix]),cx,cy,seed_r*ratio))
    return _deduplicate_seed_proposals(all_hits)

def pump_triangle_evidence(ink, x, y, r):

    r = max(7.0, float(r))
    H, W = ink.shape
    xa = max(0, int(round(x - 1.7 * r)))
    xb = min(W, int(round(x + 1.7 * r)))
    ya = max(0, int(round(y + 0.52 * r)))
    yb = min(H, int(round(y + 2.0 * r)))
    if xb - xa < 12 or yb - ya < 9:
        return 0.0, {'base': False, 'left': False, 'right': False}

    patch = ink[ya:yb, xa:xb]
    segments = cv2.HoughLinesP(
        patch, 1, np.pi / 180, threshold=max(5, round(0.23*r)),
        minLineLength=max(5, round(0.24*r)),
        maxLineGap=max(2, round(0.16*r)))
    have = {'base': False, 'left': False, 'right': False}
    if segments is None:
        return 0.0, have
    for x0, y0, x1, y1 in segments[:, 0]:
        dx = float(x1 - x0)
        dy = float(y1 - y0)
        span = math.hypot(dx, dy)
        mx = (x0 + x1) / 2 + xa - x
        my = (y0 + y1) / 2 + ya - y
        angle = abs(math.degrees(math.atan2(dy, dx)))

        if (abs(dy) <= max(2.0, .13*r) and span >= .70*r
            and abs(mx) <= .60*r and .86*r <= my <= 1.96*r):
            have['base'] = True

        if (18 <= angle <= 75 and span >= .23*r and
            .56*r <= my <= 1.88*r):
            if -1.5*r <= mx <= -.16*r:
                have['left'] = True
            if .16*r <= mx <= 1.5*r:
                have['right'] = True
    return sum(have.values()) / 3.0, have

def expand_from_best_pump(gray, locked_pumps, bank=None):

    if not locked_pumps:
        print('  No locked pumps; no reliable positive example to expand from.')
        return [], [], None
    seed=max(locked_pumps,key=lambda p:float(p.get('template_score',0)))
    print(f'  Best seed: center=({seed["x"]},{seed["y"]}) '
          f'score={seed["template_score"]:.3f}')
    proposals=_seed_whole_image_candidates(gray,seed)
    print(f'  Second-pass seed candidates: {len(proposals)}')
    if bank is None:
        bank=templates()
    ink=ink_of(gray)
    new=[]
    for s,cx,cy,r in proposals:

        if any((cx-p['x'])**2+(cy-p['y'])**2 <
               (1.10*max(r,p['radius']))**2 for p in locked_pumps):
            continue
        x,y,rr=int(round(cx)),int(round(cy)),max(7,int(round(r)))
        if x-2*rr<0 or y-2*rr<0 or x+2*rr>=ink.shape[1] or y+3*rr>=ink.shape[0]:
            continue

        local_rims = [(polar_support(ink,x,y,k), k)
                      for k in range(max(7,rr-3), rr+4)]
        rim, fitted_r = max(local_rims, key=lambda t:t[0])
        if rim < NEW_PUMP_MIN_RIM:
            continue

        triangle_score, triangle_parts = pump_triangle_evidence(
            ink, x, y, fitted_r)
        match=local_template_score(ink,x,y,rr,bank)
        score = float(match[0]) if match is not None else 0.0

        by_sample = (score >= NEW_PUMP_MIN_TEMPLATE
                     and triangle_score >= NEW_PUMP_MIN_TRIANGLE)

        by_seed_and_shape = (s >= NEW_PUMP_STRONG_SEED
                             and triangle_score >= NEW_PUMP_MIN_TRIANGLE
                             and score >= NEW_PUMP_RECOVERY_SAMPLE_FLOOR)
        if not (by_sample or by_seed_and_shape):
            continue

        if not by_sample and not all(triangle_parts.values()):
            continue

        if by_sample:
            _,rx,ry,ref=match
        else:

            rx,ry,ref=x,y,'best-locked-pump seed'

        if any((rx-p['x'])**2+(ry-p['y'])**2 <
               (1.10*max(rr,p['radius']))**2 for p in locked_pumps+new):
            continue
        new.append(dict(x=rx,y=ry,radius=rr,
           template_score=round(score,3),geometry_score=round(rim,3),
           combined_score=round(max(score,s) if by_seed_and_shape else score,3),
           left_edges=int(triangle_parts['left']),
           right_edges=int(triangle_parts['right']),
           base_lines=int(triangle_parts['base']),
           status=('ADDED: strong-seed + circle + connected triangle'
                   if not by_sample else 'ADDED: best-pump sample match'),
           reference=ref,seed_score=round(s,3)))
    new.sort(key=lambda p:-p['template_score'])
    chosen=[]
    for item in new:
        if not any((item['x']-q['x'])**2+(item['y']-q['y'])**2 <
                   (1.10*max(item['radius'],q['radius']))**2 for q in chosen):
            chosen.append(item)
    return chosen, proposals, seed

def draw_seed_review(roi, locked, added, proposals, seed):
    diag=cv2.cvtColor(roi,cv2.COLOR_GRAY2BGR)
    for _,x,y,r in proposals:
        cv2.circle(diag,(round(x),round(y)),max(5,round(r)),(0,185,255),1)
    for p in locked:
        cv2.circle(diag,(p['x'],p['y']),p['radius']+3,(0,190,0),5)
    for p in added:
        cv2.circle(diag,(p['x'],p['y']),p['radius']+4,(220,0,200),5)
    if seed is not None:
        cv2.circle(diag,(seed['x'],seed['y']),seed['radius']+9,(240,0,0),3)
        cv2.putText(diag,'BEST SEED',(seed['x']+12,seed['y']-10),
                    cv2.FONT_HERSHEY_SIMPLEX,.52,(240,0,0),2)
    return diag

def draw_detections(process_gray,items):
    painted=cv2.cvtColor(process_gray,cv2.COLOR_GRAY2BGR)
    for idx,e in enumerate(items,1):
        x,y,r=e['x'],e['y'],e['radius']
        cv2.circle(painted,(x,y),r+3,(25,160,15),5)
        cv2.rectangle(painted,(x-round(1.35*r),y-round(1.2*r)),
                      (x+round(1.35*r),y+round(1.95*r)),(30,160,15),5)
        cv2.putText(painted,f'P{idx:02d}',(x+round(1.25*r),y-round(.7*r)),
                    cv2.FONT_HERSHEY_SIMPLEX,.52,(20,100,220),2,cv2.LINE_AA)
    return painted

def save_gallery(roi,items,out):
    w,h=180,175
    cols=4; rows=max(1,math.ceil(len(items)/cols))
    gallery=np.full((rows*h,cols*w,3),255,np.uint8)
    out.mkdir(parents=True,exist_ok=True)
    for i,obj in enumerate(items):
        r=obj['radius']; x=obj['x']; y=obj['y']
        pad=round(2.2*r)
        xa=max(0,x-pad); xb=min(roi.shape[1],x+pad)
        ya=max(0,y-pad); yb=min(roi.shape[0],y+pad)
        crop=roi[ya:yb,xa:xb]
        write_image(out / f'Pump_{i+1:02d}.png',crop)
        panel=cv2.resize(crop,(140,130),interpolation=cv2.INTER_NEAREST)
        xx=(i%cols)*w; yy=(i//cols)*h
        gallery[yy+5:yy+135,xx+20:xx+160]=cv2.cvtColor(panel,cv2.COLOR_GRAY2BGR)
        cv2.putText(gallery,f'Pump {i+1:02d} | {obj["template_score"]:.2f}',
            (xx+14,yy+158),cv2.FONT_HERSHEY_SIMPLEX,.41,(30,30,30),1,cv2.LINE_AA)
    write_image(out.parent/'05_detected_pumps_gallery.png',gallery)

def main():
    if not IMAGE_PATH.is_file():
        raise FileNotFoundError(f'Input image does not exist: {IMAGE_PATH}')
    gray_src=cv2.imread(str(IMAGE_PATH),cv2.IMREAD_GRAYSCALE)
    if gray_src is None:
        raise RuntimeError(f'Cannot read image: {IMAGE_PATH}')
    OUTPUT_FOLDER.mkdir(parents=True,exist_ok=True)
    gray,scale=prepare(gray_src)
    roi,rect=cut_process_region(gray)
    print('PROCESS REGION:',rect, 'upscale:',round(scale,3))
    write_image(OUTPUT_FOLDER/'01_process_region.png',roi)
    cleaned,mask,words=find_ocr_mask(roi)

    c_raw=circular_candidates(roi)
    c_clean=circular_candidates(cleaned)
    merged=c_raw+c_clean
    all_cands=[]
    for c in sorted(merged,key=lambda v:-v[3]):
        if any((c[0]-a[0])**2+(c[1]-a[1])**2<10**2 for a in all_cands):continue
        all_cands.append(c)
    if SAVE_ALL_CANDIDATES:
        pic=cv2.cvtColor(roi,cv2.COLOR_GRAY2BGR)
        for x,y,r,s in all_cands:cv2.circle(pic,(x,y),r,(0,150,255),1)
        write_image(OUTPUT_FOLDER/'04_circle_candidates.png',pic)

    locked_pumps = detect_pumps(roi, all_cands)
    additional_pumps, seed_candidates, seed = expand_from_best_pump(roi, locked_pumps)
    pumps = locked_pumps + additional_pumps
    print(f'  Locked originals: {len(locked_pumps)}; NEW pumps: {len(additional_pumps)}')
    write_image(OUTPUT_FOLDER/'07_best_seed_search.png',
                draw_seed_review(roi,locked_pumps,additional_pumps,seed_candidates,seed))

    for p in pumps:
        x,y,r=p['x'],p['y'],p['radius']
        x0=max(0,round(x-1.18*r)); x1=min(roi.shape[1],round(x+1.18*r))
        y0=max(0,round(y-1.16*r)); y1=min(roi.shape[0],round(y+1.85*r))
        cleaned[y0:y1,x0:x1]=roi[y0:y1,x0:x1]
        mask[y0:y1,x0:x1]=0
    write_image(OUTPUT_FOLDER/'02_text_mask.png',mask)
    write_image(OUTPUT_FOLDER/'03_text_removed.png',cleaned)
    print(f'Circle candidates: {len(all_cands)}; final pumps: {len(pumps)}')
    for i,p in enumerate(pumps,1):
        print(f' P{i:02d}: center=({p["x"]},{p["y"]}) '
              f'r={p["radius"]}, template={p["template_score"]:.3f}, '
              f'geometry={p["geometry_score"]:.3f}, {p["status"]}')
    annotated=draw_detections(roi,pumps)
    write_image(OUTPUT_FOLDER/'06_detected_pumps.png',annotated)
    save_gallery(roi,pumps,OUTPUT_FOLDER/'crops')

    with (OUTPUT_FOLDER/'pump_results.csv').open('w',newline='',encoding='utf-8-sig') as f:
        fields=['id','original_image_x','original_image_y','original_radius',
          'template_score','geometry_score','combined_score','left_edges',
          'right_edges','base_lines','status','reference']
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for i,p in enumerate(pumps,1):
            writer.writerow(dict(id=f'P{i:02d}',
              original_image_x=round((p['x']+rect[0])/scale,1),
              original_image_y=round((p['y']+rect[1])/scale,1),
              original_radius=round(p['radius']/scale,1),
              **{k:p[k] for k in fields[4:]}))
    print('Saved results to:',OUTPUT_FOLDER)

if __name__=='__main__':
    main()
