"""Automatic PFD process-region cropper (OpenCV only).

Detects the main PFD region while excluding:
  * sheet border and equipment-description headings (top)
  * reference documents / notes / legend / title block (right)
  * heat-and-material balance stream tables (bottom)

Designed for engineering PFD sheets with a prominent right-side divider
and a multi-column bottom stream table, such as the supplied refinery PFD.
If that sheet layout is absent, it uses configurable conservative fractions;
the annotated overview makes fallback crops easy to inspect.

Quick start (Windows / VS Code):
    pip install opencv-python numpy
    1) Put the script anywhere and click 'Run Python File'.
    2) Select a PFD image from the file chooser.
    3) Inspect the 'sheet_crop_box.png' overlay and 'process_pfd.png'.

Alternatively:
    python PFD_Process_Region_Auto_Crop.py --image "C:\\path\\to\\page_001.png"
    python PFD_Process_Region_Auto_Crop.py --dir "C:\\path\\to\\all_pages" --all

The coordinates in crop_metadata.json refer to the ORIGINAL input pixels.
No text recognition is used or required for cropping.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, asdict
from pathlib import Path

import cv2
import numpy as np

IMAGE_DIRECTORY = Path(r"C:\Users\User\Desktop\New folder (2)")
IMAGE_FILENAME = "page_015.png"
OUTPUT_SUBDIR = "PFD_Process_Crop_Results"

USE_AUTO_LAYOUT = True

FALLBACK_FRACTIONS = (0.024, 0.075, 0.772, 0.798)

MANUAL_ROI = None

BORDER_INSET_PX = 2
TABLE_INSET_PX = 3
ENLARGEMENT = 2
WRITE_GRAYSCALE = True
WRITE_ENLARGED = True
WRITE_DEBUG_LINE_MAP = False

SUPPORTED_SUFFIXES = {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp', '.webp'}

@dataclass
class CropResult:
    x1: int
    y1: int
    x2: int
    y2: int
    left_border_x: int | None
    right_separator_x: int | None
    bottom_table_y: int | None
    top_gap_y: int | None
    source: str

def read_image(path: Path) -> np.ndarray:

    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f'Could not load: {path}')
    return img

def save_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(path.suffix, image)
    if not ok:
        raise RuntimeError(f'Could not encode {path.name}')
    encoded.tofile(str(path))

def morph_lines(ink: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    h, w = ink.shape

    vk = max(45, round(0.095 * h))
    hk = max(60, round(0.058 * w))
    vertical = cv2.morphologyEx(
        ink, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (1, vk)))
    horizontal = cv2.morphologyEx(
        ink, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (hk, 1)))
    return vertical, horizontal

def vertical_components(mask: np.ndarray) -> list[dict]:
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    return [dict(x=int(x), y=int(y), width=int(ww), height=int(hh), pixels=int(area))
            for x, y, ww, hh, area in stats[1:] if hh >= 40]

def find_sheet_dividers(vertical: np.ndarray) -> tuple[int | None, int | None]:
    h, w = vertical.shape
    comps = vertical_components(vertical)

    right = [c for c in comps
             if 0.57*w < c['x'] < 0.90*w and c['height'] > 0.57*h
             and c['width'] <= max(8, round(.006*w))]
    right_x = (max(right, key=lambda c: c['height'])['x'] if right else None)

    left = [c for c in comps
            if .010*w < c['x'] < .105*w and c['height'] > .58*h
            and c['width'] <= max(8, round(.006*w))]
    left_x = (max(left, key=lambda c: (c['x'], c['height']))['x']
              if left else None)
    return left_x, right_x

def find_stream_table_start(vertical: np.ndarray, left_x: int,
                            right_x: int) -> int | None:

    h, w = vertical.shape
    entries = []
    for c in vertical_components(vertical):
        if not (left_x + .05*w < c['x'] < right_x - .015*w):
            continue
        if not (.65*h < c['y'] < .91*h):
            continue
        if c['height'] < .063*h or c['y'] + c['height'] < .82*h:
            continue
        if c['width'] > max(7, round(.005*w)):
            continue
        entries.append(c['y'])
    if len(entries) < 5:
        return None
    tol = max(5, round(.006*h))
    best = []
    for candidate in entries:
        near = [y for y in entries if abs(y-candidate) <= tol]
        if len(near) > len(best):
            best = near
    if len(best) < 5:
        return None
    return int(round(float(np.median(best))))

def find_table_by_horizontal_lines(horizontal: np.ndarray,
                                   left_x: int, right_x: int) -> int | None:

    h, w = horizontal.shape
    roi = horizontal[:, left_x + 2:right_x - 2] > 0
    counts = np.count_nonzero(roi, axis=1)
    ys = np.where((np.arange(h) > .69*h) &
                  (np.arange(h) < .89*h) &
                  (counts > .80*roi.shape[1]))[0]

    if len(ys) >= 2:
        return int(ys.min())
    return None

def find_title_gap(gray: np.ndarray, left_x: int,
                   right_x: int) -> int | None:

    h, w = gray.shape
    xa = min(right_x-50, left_x + max(12, int(.02*w)))
    xb = max(xa+50, right_x - max(12, int(.03*w)))
    row_density = np.mean(gray[:, xa:xb] < 165, axis=1)
    lo, hi = int(.045*h), int(.135*h)
    lo = min(max(lo, 1), h-2)
    hi = max(lo+2, min(hi, h-1))

    smooth = np.convolve(row_density, np.ones(7)/7, mode='same')
    blank = smooth[lo:hi] < .006
    runs = []
    active = None
    for i, ok in enumerate(blank):
        if ok and active is None:
            active = i + lo
        if not ok and active is not None:
            runs.append((active, i + lo))
            active = None
    if active is not None:
        runs.append((active, hi))

    eligible = [(s, e) for s, e in runs
                if e-s >= max(8, int(.008*h)) and e > .065*h]
    if not eligible:
        return None
    s, e = max(eligible, key=lambda q: (q[1]-q[0], q[0]))

    return max(0, int(s - max(3, round(.006*h))))

def detect_region(bgr: np.ndarray) -> tuple[CropResult, np.ndarray, np.ndarray]:
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    ink = (gray < 178).astype(np.uint8)*255
    vertical, horizontal = morph_lines(ink)
    l, r = find_sheet_dividers(vertical)

    left_auto = (l is not None)
    right_auto = (r is not None)
    xl = int(l if l is not None else FALLBACK_FRACTIONS[0]*w)
    xr = int(r if r is not None else FALLBACK_FRACTIONS[2]*w)

    table_y = find_stream_table_start(vertical, xl, xr)
    if table_y is None:
        table_y = find_table_by_horizontal_lines(horizontal, xl, xr)
    top_y = find_title_gap(gray, xl, xr)

    x1 = xl + (BORDER_INSET_PX if left_auto else 0)
    x2 = xr + 1 if right_auto else xr
    y1 = int(top_y if top_y is not None else FALLBACK_FRACTIONS[1]*h)
    y2 = int(table_y-TABLE_INSET_PX if table_y is not None
             else FALLBACK_FRACTIONS[3]*h)

    if MANUAL_ROI is not None:
        x1, y1, x2, y2 = [int(v) for v in MANUAL_ROI]
        source = 'manual coordinates'
    else:
        parts = []
        if left_auto: parts.append('left border')
        if right_auto: parts.append('right divider')
        if table_y is not None: parts.append('stream-table columns/rulings')
        if top_y is not None: parts.append('title whitespace')
        source = 'auto: ' + ', '.join(parts) if parts else 'fraction fallback'

    x1 = max(0, min(w-2, x1)); x2 = max(x1+2, min(w, x2))
    y1 = max(0, min(h-2, y1)); y2 = max(y1+2, min(h, y2))
    if (x2-x1 < .30*w or y2-y1 < .30*h):
        raise ValueError('Inferred crop is too small; adjust FALLBACK_FRACTIONS or MANUAL_ROI')
    result = CropResult(x1, y1, x2, y2, l, r, table_y, top_y, source)
    return result, vertical, horizontal

def make_enlarged(crop: np.ndarray, factor: int) -> np.ndarray:
    enlarged = cv2.resize(crop, None, fx=factor, fy=factor,
                          interpolation=cv2.INTER_LANCZOS4)
    return enlarged

def process_image(path: Path) -> CropResult:
    bgr = read_image(path)
    h, w = bgr.shape[:2]
    if USE_AUTO_LAYOUT or MANUAL_ROI is not None:
        box, vertical, horizontal = detect_region(bgr)
    else:
        a,b,c,d = FALLBACK_FRACTIONS
        box = CropResult(round(w*a),round(h*b),round(w*c),round(h*d),
                         None,None,None,None,'fraction crop (auto disabled)')
        vertical = horizontal = None

    result_dir = path.parent / OUTPUT_SUBDIR / path.stem
    result_dir.mkdir(parents=True, exist_ok=True)
    crop = bgr[box.y1:box.y2, box.x1:box.x2].copy()
    save_image(result_dir/'process_pfd.png', crop)

    if WRITE_GRAYSCALE:
        save_image(result_dir/'process_pfd_grayscale.png',
                   cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY))
    if WRITE_ENLARGED and ENLARGEMENT > 1:
        save_image(result_dir/'process_pfd_enlarged.png',
                   make_enlarged(crop, ENLARGEMENT))

    overlay = bgr.copy()
    tint = overlay.copy()
    cv2.rectangle(tint, (box.x1,box.y1), (box.x2-1,box.y2-1),
                  (40,170,30), -1)
    overlay = cv2.addWeighted(tint,.10,overlay,.90,0)
    thickness = max(2,round(w/1000))
    cv2.rectangle(overlay, (box.x1,box.y1), (box.x2-1,box.y2-1),
                  (40,170,30), thickness)
    label = f'PFD process region  {box.x2-box.x1} x {box.y2-box.y1}'
    label_y = box.y1+max(22,round(h*.018))
    cv2.putText(overlay,label,(box.x1+6,label_y),
                cv2.FONT_HERSHEY_SIMPLEX,max(.55,w/2600),(20,105,25),2,cv2.LINE_AA)
    save_image(result_dir/'sheet_crop_box.png',overlay)

    if WRITE_DEBUG_LINE_MAP and vertical is not None:
        debug = np.zeros((h,w,3),np.uint8)
        debug[:,:,2] = vertical
        debug[:,:,1] = horizontal
        save_image(result_dir/'line_detection_debug.png',debug)

    metadata = {'input_file':str(path),
                'original_resolution':{'width':w,'height':h},
                'crop':asdict(box),
                'cropped_resolution':{'width':box.x2-box.x1,
                                      'height':box.y2-box.y1},
                'output_directory':str(result_dir)}
    (result_dir/'crop_metadata.json').write_text(
        json.dumps(metadata,indent=2),encoding='utf-8')

    print(f'\nFile: {path.name}\n  Original: {w} x {h}'
          f'\n  Crop: ({box.x1}, {box.y1}) -> ({box.x2}, {box.y2})'
          f'\n  Crop size: {box.x2-box.x1} x {box.y2-box.y1}'
          f'\n  Method: {box.source}\n  Saved to: {result_dir}')
    return box

def choose_input_image(directory: Path) -> Path:
    if IMAGE_FILENAME:
        p=Path(IMAGE_FILENAME)
        return p if p.is_absolute() else directory/p
    try:
        import tkinter as tk
        from tkinter import filedialog
        root=tk.Tk()
        root.withdraw()
        selected=filedialog.askopenfilename(
            title='Select a PFD sheet',initialdir=str(directory),
            filetypes=[('PFD images','*.png *.jpg *.jpeg *.tif *.tiff *.bmp *.webp'),
                       ('All files','*.*')])
        root.destroy()
        if selected:
            return Path(selected)
    except Exception:

        pass
    images=[p for p in directory.iterdir() if p.is_file()
            and p.suffix.lower() in SUPPORTED_SUFFIXES]
    if len(images)==1:
        return images[0]
    raise SystemExit('No image selected. Set IMAGE_FILENAME or use --image.')

def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image',type=Path,help='PFD file to crop')
    parser.add_argument('--dir',type=Path,default=IMAGE_DIRECTORY,
                        help='Input folder when --all is selected')
    parser.add_argument('--all',action='store_true',
                        help='Crop every image directly in --dir')
    args=parser.parse_args()

    if args.all:
        files=sorted(p for p in args.dir.iterdir() if p.is_file()
                     and p.suffix.lower() in SUPPORTED_SUFFIXES)
        if not files:
            raise SystemExit(f'No image files in {args.dir}')
        failed=[]
        for f in files:
            try: process_image(f)
            except Exception as exc:
                print(f'ERROR: {f.name}: {exc}',file=sys.stderr)
                failed.append(f.name)
        print(f'\nCompleted: {len(files)-len(failed)}/{len(files)} sheets.')
        if failed: sys.exit(1)
    else:
        process_image(args.image if args.image is not None
                      else choose_input_image(args.dir))

if __name__=='__main__':
    main()
