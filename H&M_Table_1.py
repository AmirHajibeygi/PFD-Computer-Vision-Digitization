import argparse
from datetime import datetime
import cv2
import numpy as np
import pytesseract
import csv
import json
import re
import os
import shutil

from pathlib import Path
from collections import Counter

IMAGE_PATH = Path(
    r"C:\Users\User\Desktop\New folder (2)\1216.jpg"
)

TESSERACT_PATH = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

OUTPUT_DIR = IMAGE_PATH.parent

MIN_CONFIDENCE = 60

def configure_tesseract():

    candidates = [
        TESSERACT_PATH,
        shutil.which("tesseract"),
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"
    ]

    for path in candidates:

        if path and Path(path).is_file():

            pytesseract.pytesseract.tesseract_cmd = str(path)

            print("Tesseract:", path)

            return

    raise RuntimeError(
        "Tesseract OCR executable not found. "
        "Please correct TESSERACT_PATH."
    )

def load_image(path):

    if not path.is_file():
        raise FileNotFoundError(path)

    data = np.fromfile(
        str(path),
        dtype=np.uint8
    )

    image = cv2.imdecode(
        data,
        cv2.IMREAD_COLOR
    )

    if image is None:
        raise ValueError("Unable to read image.")

    return image

def save_image(path, image):

    success, encoded = cv2.imencode(
        ".png",
        image
    )

    if not success:
        raise IOError("Cannot save image.")

    encoded.tofile(str(path))

def group_positions(values, tolerance=2):

    groups = []

    for value in sorted(map(int, values)):

        if (
            groups
            and value - groups[-1][-1] <= tolerance
        ):
            groups[-1].append(value)

        else:
            groups.append([value])

    return [
        int(round(np.median(group)))
        for group in groups
    ]

def remove_red_annotations(image):

    result = image.copy()

    b, g, r = cv2.split(image)

    red_mask = (
        (r.astype(np.int16) - g.astype(np.int16) > 45)
        &
        (r.astype(np.int16) - b.astype(np.int16) > 45)
        &
        (r > 105)
    )

    result[red_mask] = (255, 255, 255)

    return result

def binarize(image):

    if len(image.shape) == 3:

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

    else:
        gray = image

    binary = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        11
    )

    return binary

MIN_ROW_LINES = 5
MIN_COLUMN_LINES = 4
REMOVAL_PADDING = 2

def detect_hm_tables(image):

    binary = binarize(remove_red_annotations(image))
    H, W = binary.shape
    scale = W / 2048.0
    tol = max(3, round(5 * scale))
    horiz = cv2.morphologyEx(binary, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (max(12, round(18*scale)), 1)))
    vert = cv2.morphologyEx(binary, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(8, round(10*scale)))))
    _, _, stats, _ = cv2.connectedComponentsWithStats(horiz, 8)
    groups = []
    for x,y,w,h,area in sorted(stats[1:].tolist(), key=lambda r:-r[2]):
        if not (max(45, round(75*scale)) <= w < .96*W and h <= max(6, round(6*scale))):
            continue
        for g in groups:
            if abs(g['left']-x)<=tol and abs(g['right']-(x+w))<=tol:
                g['rows'].append(y+h//2); break
        else:
            groups.append(dict(left=x,right=x+w,rows=[y+h//2]))

    sidebar=group_positions(np.flatnonzero(np.mean(vert>0,axis=0)>.65),3)
    sidebar=[x for x in sidebar if .65*W<x<.90*W]
    candidates=[]
    for g in groups:
        left,right=g['left'],g['right']
        if sidebar and left>=min(sidebar)-tol: continue
        rows=group_positions(g['rows'], tolerance=max(2,round(2*scale)))
        if len(rows)<MIN_ROW_LINES: continue
        def columns_between(y0,y1, threshold=.72):

            if y1-y0<3: return []
            cut=vert[y0+1:y1, max(0,left-tol):min(W,right+tol)]
            if not cut.size: return []
            cols=group_positions(np.flatnonzero(np.mean(cut>0,axis=0)>=threshold),tol//2+1)
            return [x+max(0,left-tol) for x in cols]
        runs=[]; run=[rows[0]]
        for y0,y1 in zip(rows[:-1],rows[1:]):
            cols=columns_between(y0,y1,.42)

            bridge=(len(cols)>=3 or (len(cols)>=2 and abs(cols[0]-left)<=tol+2 and abs(cols[-1]-(right-1))<=tol+2))
            if bridge:
                run.append(y1)
            else:
                runs.append(run);run=[y1]
        runs.append(run)
        for rr in runs:
            if len(rr)<MIN_ROW_LINES: continue
            top,bottom=rr[0],rr[-1]

            pitch=max(5,int(np.median(np.diff(rr))))
            row_support=np.mean(horiz[:,left:right]>0,axis=1)
            for yy in reversed(range(max(0,top-2*pitch),top-2)):
                if row_support[yy]>.85 and len(columns_between(yy,top,.45))>=2:
                    top=yy;rr=[yy]+rr;break
            for yy in range(bottom+3,min(H,bottom+2*pitch+1)):
                if row_support[yy]>.85 and len(columns_between(bottom,yy,.45))>=2:
                    bottom=yy;rr=rr+[yy];break
            if bottom-top<max(20,round(28*scale)): continue
            cols=columns_between(top,bottom,.40)
            if len(cols)<MIN_COLUMN_LINES: continue
            if abs(cols[0]-left)>tol+2 or abs(cols[-1]-(right-1))>tol+2: continue
            gaps=np.diff(rr)
            if float(np.max(gaps))>max(5*float(np.median(gaps)),round(55*scale)): continue

            band_cols=[len(columns_between(y0,y1,.42)) for y0,y1 in zip(rr[:-1],rr[1:])]
            if sum(n>=MIN_COLUMN_LINES for n in band_cols)<max(3, int(.55*len(band_cols))): continue
            x0=max(0,min(left,cols[0])-2); x1=min(W,max(right,cols[-1]+1)+2)
            y0=max(0,top-2); y1=min(H,bottom+3)
            candidates.append(dict(bbox=[int(x0),int(y0),int(x1),int(y1)],
                row_lines=len(rr),column_lines=len(cols),score=float(len(rr)*len(cols)),
                classification='unverified_rectangular_data_table'))

    def overlap(a,b):
        x0,y0,x1,y1=a; u0,v0,u1,v1=b
        inter=max(0,min(x1,u1)-max(x0,u0))*max(0,min(y1,v1)-max(y0,v0))
        return inter/max(1,min((x1-x0)*(y1-y0),(u1-u0)*(v1-v0)))
    keep=[]
    for c in sorted(candidates,key=lambda c:c['score'],reverse=True):
        if not any(overlap(c['bbox'],k['bbox'])>.70 for k in keep): keep.append(c)
    return sorted(keep,key=lambda c:(c['bbox'][1],c['bbox'][0]))

def detect_grid(table):

    gray = cv2.cvtColor(
        remove_red_annotations(table),
        cv2.COLOR_BGR2GRAY
    )

    H, W = gray.shape

    _, binary = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    horizontal = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (max(18, int(W * 0.14)), 1)
        )
    )

    vertical = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (1, max(10, int(H * 0.20)))
        )
    )

    h_profile = np.count_nonzero(
        horizontal,
        axis=1
    )

    v_profile = np.count_nonzero(
        vertical,
        axis=0
    )

    rows = group_positions(
        np.where(
            h_profile > W * 0.60
        )[0],
        tolerance=max(2, int(H * 0.002))
    )

    if len(rows) < MIN_ROW_LINES:

        raise RuntimeError(
            "Insufficient horizontal lines."
        )

    columns = group_positions(
        np.where(
            v_profile >
            (rows[-1] - rows[0]) * 0.48
        )[0],
        tolerance=max(2, int(W * 0.001))
    )

    if len(columns) < MIN_COLUMN_LINES:

        raise RuntimeError(
            "Insufficient vertical lines."
        )

    gaps = np.diff(columns)

    ordinary = (
        gaps[2:]
        if len(gaps) > 6
        else gaps
    )

    valid = ordinary[
        (ordinary > max(8, W * 0.009))
        &
        (ordinary < W * 0.13)
    ]

    if len(valid) >= 3:

        median_gap = np.median(valid)

        pitch = float(
            np.median(
                valid[valid <= median_gap * 1.3]
            )
        )

    else:

        pitch = float(
            np.median(gaps)
        )

    corrected = [columns[0]]

    virtual = set()

    for i, (left, right) in enumerate(
        zip(columns[:-1], columns[1:])
    ):

        gap = right - left

        count = 1

        if (
            len(columns) >= 9 and i >= 2
            and gap > 1.63 * pitch
        ):

            count = max(
                1,
                int(round(gap / pitch))
            )

        for k in range(1, count):

            position = int(round(
                left + gap * k / count
            ))

            corrected.append(position)

            virtual.add(position)

        corrected.append(right)

    return (
        rows,
        corrected,
        virtual,
        binary
    )

def vertical_line_exists(
    binary,
    x,
    y0,
    y1
):

    if y1 - y0 < 7:
        return True

    region = binary[
        y0 + 2:y1 - 2,
        max(0, x - 1):min(binary.shape[1], x + 2)
    ]

    if region.size == 0:
        return False

    occupancy = np.mean(
        np.max(
            region > 0,
            axis=1
        )
    )

    return occupancy > 0.62

def find_cell_spans(
    columns,
    rows,
    binary,
    virtual,
    row_index
):

    number_rows = len(rows) - 1
    number_columns = len(columns) - 1

    present = []

    for r in range(number_rows):

        states = []

        for c in range(1, number_columns):

            states.append(
                vertical_line_exists(
                    binary,
                    columns[c],
                    rows[r],
                    rows[r + 1]
                )
            )

        present.append(states)

    stable = {}

    for c in range(1, number_columns):

        observations = [
            present[r][c - 1]
            for r in range(number_rows)
            if r != row_index
        ]

        stable[c] = (
            sum(observations) / len(observations)
            >= 0.65
        )

    absent = set()

    for c in range(1, number_columns):

        if (
            columns[c] not in virtual
            and stable[c]
            and not present[row_index][c - 1]
        ):

            absent.add(c)

    data_columns = list(
        range(3, number_columns)
    )

    missing = [
        c for c in data_columns
        if c in absent
    ]

    parity_counts = [
        sum(c % 2 == p for c in missing)
        for p in (0, 1)
    ]

    patterned = False
    parity = 0

    if missing:

        parity = int(
            np.argmax(parity_counts)
        )

        patterned = (
            len(missing) >= 3
            and max(parity_counts) / len(missing) >= 0.8
            and len(missing) / max(1, len(data_columns)) >= 0.24
        )

    groups = []

    start = 0

    for c in range(1, number_columns):

        in_pattern = (
            c in absent
            or (
                columns[c] in virtual
                and c % 2 == parity
            )
        )

        merge = (
            (number_columns <= 7 and c in absent)
            or (c == 1 and c in absent)
            or (patterned and in_pattern)
        )

        if not merge:

            groups.append(
                (start, c)
            )

            start = c

    groups.append(
        (start, number_columns)
    )

    return groups

def extract_cell(
    gray,
    x0,
    y0,
    x1,
    y1
):

    width = x1 - x0
    height = y1 - y0

    px = max(
        2,
        min(4, width // 13)
    )

    py = max(
        1,
        min(2, height // 7)
    )

    x0 += px
    x1 -= px

    y0 += py
    y1 -= py

    if x1 <= x0 or y1 <= y0:

        return np.full(
            (10, 10),
            255,
            dtype=np.uint8
        )

    return gray[y0:y1, x0:x1]

def clean_text(text):

    text = str(text)

    text = text.replace(
        "\x0c", " "
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()

def ocr_variant(
    cell,
    mode="gray",
    numeric=False,
    psm=7
):

    if cell.size == 0:
        return "", 0.0

    if np.count_nonzero(cell < 170) < 2:
        return "", 100.0

    scale = (
        5 if cell.shape[0] < 23
        else 4
    )

    resized = cv2.resize(
        cell,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_CUBIC
    )

    if mode == "otsu":

        resized = cv2.threshold(
            resized,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )[1]

    elif mode == "adaptive":

        resized = cv2.adaptiveThreshold(
            resized,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            21,
            8
        )

    elif mode == "clahe":

        resized = cv2.createCLAHE(
            clipLimit=3.0,
            tileGridSize=(4, 4)
        ).apply(resized)

    resized = cv2.copyMakeBorder(
        resized,
        12,
        12,
        16,
        16,
        cv2.BORDER_CONSTANT,
        value=255
    )

    config = f"--oem 3 --psm {psm}"

    if numeric:

        config += (
            " -c tessedit_char_whitelist="
            "0123456789.-+"
        )

    result = pytesseract.image_to_data(
        resized,
        config=config,
        output_type=pytesseract.Output.DICT
    )

    words = []
    confidences = []

    for text, conf in zip(
        result["text"],
        result["conf"]
    ):

        try:
            conf = float(conf)
        except (ValueError, TypeError):
            continue

        if text.strip() and conf >= 0:

            words.append(text.strip())
            confidences.append(conf)

    value = clean_text(
        " ".join(words)
    )

    confidence = (
        float(np.mean(confidences))
        if confidences
        else 0
    )

    return value, confidence

def recognize_cell(cell, numeric=False, psm=7):

    results = []

    for mode in (
        "gray",
        "otsu",
        "adaptive",
        "clahe"
    ):

        value, confidence = ocr_variant(
            cell,
            mode=mode,
            numeric=numeric, psm=psm
        )

        if value:

            results.append(
                (value, confidence)
            )

    if not results:
        return "", 0.0

    votes = Counter(
        value
        for value, confidence in results
    )

    ranked = sorted(
        results,
        key=lambda x: (
            votes[x[0]],
            x[1]
        ),
        reverse=True
    )

    return ranked[0]

def reconstruct_table(
    table,
    rows,
    columns,
    virtual,
    binary
):

    cleaned = remove_red_annotations(table)

    gray = cv2.cvtColor(
        cleaned,
        cv2.COLOR_BGR2GRAY
    )

    nrows = len(rows) - 1
    ncols = len(columns) - 1

    matrix = [
        [""] * ncols
        for _ in range(nrows)
    ]

    review = []
    cell_map = []
    merged_cells = []

    for r in range(nrows):

        spans = find_cell_spans(
            columns,
            rows,
            binary,
            virtual,
            r
        )

        for start, end in spans:

            x0 = columns[start]
            x1 = columns[end]

            y0 = rows[r]
            y1 = rows[r + 1]

            cell_image = extract_cell(
                gray,
                x0,
                y0,
                x1,
                y1
            )

            psm = (
                6 if y1 - y0 > 27
                else 7
            )

            value, confidence = recognize_cell(
                cell_image, psm=psm
            )

            matrix[r][start] = value

            for c in range(start + 1, end):
                matrix[r][c] = ""

            cell_map.append({
                "row": r + 1,
                "column": start + 1,
                "value": value,
                "confidence": confidence,
                "x0": x0,
                "y0": y0,
                "x1": x1,
                "y1": y1
            })

            if end - start > 1:

                merged_cells.append({
                    "row": r + 1,
                    "start_column": start + 1,
                    "end_column": end,
                    "text": value
                })

            if (
                confidence < MIN_CONFIDENCE
                and np.count_nonzero(cell_image < 170) > 4
            ):

                review.append({
                    "row": r + 1,
                    "column": start + 1,
                    "value": value,
                    "confidence": round(confidence, 2)
                })

    return (
        matrix,
        cell_map,
        review,
        merged_cells
    )

def save_csv(matrix, path, delimiter=","):

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.writer(
            f,
            delimiter=delimiter
        )

        writer.writerows(matrix)

    with open(
        path,
        "r",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        recovered = list(
            csv.reader(
                f,
                delimiter=delimiter
            )
        )

    if recovered != matrix:

        raise RuntimeError(
            "CSV structure validation failed."
        )

def save_cell_map(cell_map, path):

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "row",
            "column",
            "value",
            "confidence",
            "x0",
            "y0",
            "x1",
            "y1"
        ])

        for cell in cell_map:

            writer.writerow([
                cell["row"],
                cell["column"],
                cell["value"],
                cell["confidence"],
                cell["x0"],
                cell["y0"],
                cell["x1"],
                cell["y1"]
            ])

def save_grid_preview(
    table,
    rows,
    columns,
    path
):

    preview = table.copy()

    for y in rows:

        cv2.line(
            preview,
            (0, y),
            (preview.shape[1] - 1, y),
            (255, 0, 0),
            1
        )

    for x in columns:

        cv2.line(
            preview,
            (x, 0),
            (x, preview.shape[0] - 1),
            (0, 0, 255),
            1
        )

    save_image(path, preview)

def dump(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')

def choose_image():
    from tkinter import Tk, filedialog
    root=Tk(); root.withdraw()
    try:
        name=filedialog.askopenfilename(title='Select original PFD',
            initialdir=str(IMAGE_PATH.parent if IMAGE_PATH.parent.is_dir() else Path.home()),
            filetypes=[('Images','*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp')])
    finally: root.destroy()
    if not name: raise SystemExit('No image selected.')
    return Path(name)

def run(image_path, output, geometry_only=False, padding=REMOVAL_PADDING,
        exclude=(), extra_boxes=()):
    image=load_image(image_path)
    H,W=image.shape[:2]
    output.mkdir(parents=True, exist_ok=False)
    save_image(output/'01_original_PFD.png',image)
    candidates=detect_hm_tables(image)
    for box in extra_boxes:
        x0,y0,x1,y1=map(int,box)
        if not (0<=x0<x1<=W and 0<=y0<y1<=H): raise ValueError('Invalid manual table box')
        candidates.append(dict(bbox=[x0,y0,x1,y1],classification='manual_table',score=None))
    mask=np.zeros((H,W),np.uint8); preview=image.copy(); records=[]
    errors=[]
    if candidates and not geometry_only:
        try: configure_tesseract()
        except Exception as exc: errors.append('OCR configuration: '+str(exc))
    ocr_ready=not geometry_only and not errors
    for i,c in enumerate(candidates,1):
        tid='Table_%03d'%i
        rec=dict(c,table_id=tid)
        records.append(rec)
        if i in exclude:
            rec['status']='EXCLUDED_BY_USER';continue
        x0,y0,x1,y1=c['bbox']
        crop=image[y0:y1,x0:x1].copy(); folder=output/tid;folder.mkdir()
        save_image(folder/'01_table_crop.png',crop)
        print(tid, c['bbox'],flush=True)

        try:
            rows,columns,virtual,binary=detect_grid(crop)
            rec.update(rows=len(rows)-1,columns=len(columns)-1,
                grid_rows_original=[y0+y for y in rows],grid_columns_original=[x0+x for x in columns],
                virtual_columns_original=[x0+x for x in sorted(virtual)])
            save_grid_preview(crop,rows,columns,folder/'02_grid.png')
            if ocr_ready:
                matrix,cells,review,merged=reconstruct_table(crop,rows,columns,virtual,binary)
                save_csv(matrix,folder/'table.csv'); save_csv(matrix,folder/'table_semicolon.csv',';')
                save_cell_map(cells,folder/'cell_map_local.csv')
                global_cells=[dict(cell,x0=cell['x0']+x0,x1=cell['x1']+x0,y0=cell['y0']+y0,y1=cell['y1']+y0) for cell in cells]
                save_cell_map(global_cells,folder/'cell_map_original.csv')
                dump(folder/'review.json',dict(merged_cells=merged,uncertain_cells=review))
                dump(folder/'table_data.json',dict(table_id=tid,bbox=c['bbox'],matrix=matrix,cells=global_cells,merged_cells=merged,uncertain_cells=review))
                rec.update(status='EXTRACTED',uncertain_cells=len(review),csv=str(folder/'table.csv'),data_json=str(folder/'table_data.json'))
            else:
                rec['status']='GEOMETRY_ONLY' if geometry_only else 'OCR_UNAVAILABLE'
        except Exception as exc:
            rec.update(status='EXTRACTION_FAILED',error=str(exc)); errors.append(tid+': '+str(exc))

        box=[max(0,x0-padding),max(0,y0-padding),min(W,x1+padding),min(H,y1+padding)]
        rec['removal_bbox']=box
        a,b,c1,d=box;mask[b:d,a:c1]=255
        color=(20,150,20) if rec['status'] in ('EXTRACTED','GEOMETRY_ONLY') else (0,100,255)
        cv2.rectangle(preview,(a,b),(c1-1,d-1),color,max(2,round(W/1024)))
        cv2.putText(preview,tid,(a,max(15,b-5)),cv2.FONT_HERSHEY_SIMPLEX,max(.45,W/3000),color,2,cv2.LINE_AA)
        dump(folder/'table_summary.json',rec)
    clean=image.copy();clean[mask>0]=255
    save_image(output/'02_detected_tables.png',preview)
    save_image(output/'03_table_removal_mask.png',mask)
    save_image(output/'04_PFD_without_tables.png',clean)
    status='PARTIAL' if errors else ('GEOMETRY_ONLY' if geometry_only else 'COMPLETED')
    report=dict(status=status,image=str(image_path),image_size=[W,H],coordinate_system='original_image_pixels_top_left',
        bbox_convention='x0,y0 inclusive; x1,y1 exclusive',table_count=sum('removal_bbox' in c for c in records),
        tables=records,errors=errors,geometry_candidates_not_semantically_verified=True,
        cleaned_image=str(output/'04_PFD_without_tables.png'))
    dump(output/'all_detected_tables.json',report)
    print('STATUS:',status,'TABLES:',report['table_count'],'OUTPUT:',output,flush=True)
    return report

def main():
    p=argparse.ArgumentParser(description='Multi-table H&M extraction and PFD cleaning')
    p.add_argument('--image',type=Path);p.add_argument('--output',type=Path)
    p.add_argument('--geometry-only',action='store_true',help='Detect, crop and remove grids without OCR')
    p.add_argument('--padding',type=int,default=REMOVAL_PADDING)
    p.add_argument('--exclude',type=int,nargs='*',default=[],help='Table numbers to leave in the image')
    p.add_argument('--extra-box',type=int,nargs=4,action='append',default=[],help='Manually add a missed grid x0 y0 x1 y1')
    a=p.parse_args()
    if a.padding<0:p.error('Padding must be nonnegative')
    image=(a.image or choose_image()).resolve()
    out=(a.output or (image.parent/'HM_Table_Results'/(image.stem+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')))).resolve()
    report=run(image,out,a.geometry_only,a.padding,a.exclude,a.extra_box)
    return 1 if report['status']=='PARTIAL' else 0

if __name__=='__main__':
    raise SystemExit(main())
