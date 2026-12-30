"""Reuse supplied PFD detectors and whiten detected symbols on a separate copy.

Run: python Remove_Detected_PFD_Elements.py --image "C:\\path\\page.png"
Or run without arguments to select one clean PFD. See README for dependencies.
All detector algorithms are unchanged; only their runtime inputs/outputs are set.
"""
from __future__ import annotations
import argparse
import csv
import importlib.util
import json
import math
import sys
import traceback
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent

FILES = {
    'vessel': ('Column_Drum_Tower_Reactor_Detection_1.py', 'Column_Drum_Tower_Reactor_Detection_1(1).py', 'Vessel_Column_Tower_Detection_Thicker_Bounding_Boxes.py', 'Pasted text(20261126-212336).txt'),
    'tank': ('StorageTankeDetection_1.py', 'StorageTankeDetection_1(1).py'),
    'filter': ('Filter_Detection_1.py',),
    'exchanger': ('Exchanger_Detection_1.py', 'Exchanger_Detection_1(2).py'),
    'pump': ('Pump_Detection_1.py', 'Pump_Detection_1(2).py'),
    'compressor': ('detect_compressors_blowers_1.py', 'detect_compressors_blowers_1(1).py'),
    'furnace': ('Furnace_1.py', 'Furnace_1(3).py', 'Furnace_1(2).py'),
    'turbine': ('Turbin_expanders_1.py', 'Turbin_expanders_1(1).py'),
    'valve': ('PFD_Valve_1.py', 'PFD_Valve_1(5).py'),
    'controller': ('ControllerDetection.py', 'ControllerDetection(2).py'),
}

MASK_PADDING = 15
COMPACT_PADDING = 2
MIN_FREE_PIPE = 6
ADAPTIVE_PADDING = True

EXPORT_PADDING = 0
INPUT_FOLDER = Path(r'C:\Users\User\Desktop\New folder (2)')

REMOVE_EXTERNAL_CONNECTORS = False
REMOVE_REVIEW_MOTORS = False

def choose_image():
    from tkinter import Tk, filedialog
    root = Tk(); root.withdraw()
    try:
        filename = filedialog.askopenfilename(title='Choose original, unmarked PFD',
            initialdir=str(INPUT_FOLDER) if INPUT_FOLDER.is_dir() else str(Path.home()),
            filetypes=[('Images', '*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp')])
    finally:
        root.destroy()
    if not filename:
        raise SystemExit('No image selected.')
    return Path(filename)

def load_detector(key, directory):
    path = next((directory / n for n in FILES[key] if (directory / n).is_file()), None)
    if path is None:
        raise FileNotFoundError(f'{key}: expected one of {FILES[key]} in {directory}')

    name = 'PFD_Valve_1' if key == 'valve' else '_pfd_original_' + key
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        from importlib.machinery import SourceFileLoader
        spec = importlib.util.spec_from_loader(name, SourceFileLoader(name, str(path)))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module

def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def write_csv(path, rows, fields):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader(); writer.writerows(rows)

def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')

def save_png(path, img):
    ok, payload = cv2.imencode('.png', img)
    if not ok:
        raise OSError(f'Cannot encode {path}')
    path.write_bytes(payload.tobytes())

def box_from(row):
    return [float(row[k]) for k in ('x1','y1','x2','y2')]

def rect(box):
    return {'shape': 'rectangle', 'box': list(map(float, box))}

def circle(x,y,r):
    return {'shape': 'circle', 'center': [float(x),float(y)], 'radius': float(r)}

def bounds(shape):
    if shape['shape'] == 'rectangle':
        return shape['box']
    x,y = shape['center']; r = shape['radius']
    return [x-r,y-r,x+r,y+r]

def expand_mask_shapes(parts, padding):

    expanded = []
    for p in parts:
        if p['shape'] == 'circle':
            x, y = map(round, p['center'])
            expanded.append(circle(x, y, math.ceil(p['radius'] + padding)))
        else:
            x1, y1, x2, y2 = p['box']
            expanded.append(rect([math.floor(x1-padding), math.floor(y1-padding),
                                  math.ceil(x2+padding), math.ceil(y2+padding)]))
    return expanded

def add(items, source, family, parts, *, tag='', status='', score='', source_id='', center=None, radius=None):
    if not parts:
        return
    boxes = [bounds(p) for p in parts]
    if any(not all(math.isfinite(x) for x in b) or b[2]<=b[0] or b[3]<=b[1] for b in boxes):
        raise ValueError(f'Invalid {source} geometry: {boxes}')
    b = [min(t[0] for t in boxes),min(t[1] for t in boxes),max(t[2] for t in boxes),max(t[3] for t in boxes)]
    c = center if center is not None else [(b[0]+b[2])/2,(b[1]+b[3])/2]
    items.append(dict(source=source, type=str(family), tag=str(tag or ''), status=str(status),
        score=str(score), source_id=str(source_id), detected_bbox=b,
        detected_center=list(map(float,c)), detected_radius=None if radius is None else float(radius),
        detected_mask_shapes=parts))

def add_box_rows(items, source, rows, family_key, accept, status_key='status', score_key='score'):
    for r in rows:
        if accept(r):
            add(items,source,r.get(family_key) or source,[rect(box_from(r))],tag=r.get('tag'),
                status=r.get(status_key,''),score=r.get(score_key,''),source_id=r.get('id',r.get('candidate_id',r.get('index',''))))

def collect_filters(module, path, dest, items, *, gpu=False,
                    geometry_only=False, require_tag=False):

    module.REMOVAL_PADDING = MASK_PADDING
    rows = module.run_one_image(path, dest, gpu=gpu,
        geometry_only=geometry_only, require_tag=require_tag)
    add_box_rows(items, 'filter', rows, 'type',
                 lambda r: r['status'] in ('TAG_VERIFIED', 'GEOMETRY'))

    data = json.loads((dest/'filter_detections.json').read_text(encoding='utf-8'))
    return data['ocr_status']

def configure_samples(module, attr, override, input_path):
    if override:
        p = override.resolve()
        if not p.is_dir(): raise FileNotFoundError(p)
        setattr(module,attr,p); return
    current = getattr(module,attr)
    if current.is_dir(): return
    for parent in (input_path.parent,input_path.parent.parent,HERE,HERE.parent):
        for name in (current.name,current.name.replace(' ','_')):
            p = parent/name
            if p.is_dir(): setattr(module,attr,p); return

def collect_valves(items, valves):
    for v in valves:
        cx,cy = map(float,v['center']); parts=[rect(v['box'])]
        if 'actuator_center' in v and 'actuator' in v:
            ax,ay=map(float,v['actuator_center']); ar=float(v['actuator_radius'])
            parts.append(circle(ax,ay,ar))

            half=max(1., ar*.25)
            parts.append(rect([min(cx,ax)-half,min(cy,ay)-half,max(cx,ax)+half,max(cy,ay)+half]))
        add(items,'valve',v['type'],parts,status=v['source_status'],score=v.get('score',''),
            source_id=v['valve_id'],center=[cx,cy])

def fallback_valves(module,path,dest,items,arrow_audit=None):
    module.IMAGE_PATH=path; module.REV13_OUTPUT_DIR=dest
    module.REV13_SHOW_PREVIEW=False; module.SHOW_PREVIEW=False
    locked,new,ratio=module.rev13_main()
    original=module.read_image(path); h,w=original.shape[:2]
    work=cv2.resize(original,(round(w*ratio),round(h*ratio)),interpolation=cv2.INTER_AREA) if ratio<1 else original
    ink=module.binary_ink(cv2.cvtColor(work,cv2.COLOR_BGR2GRAY))
    dist=cv2.distanceTransform(1-ink,cv2.DIST_L2,3)
    scale=work.shape[1]/2048.*module.SIZE_MULTIPLIER
    rows=[(f'B{i}',q,'locked') for i,q in enumerate(locked,1)]
    rows += [(f'N{i}',q,'strong') for i,q in enumerate(new,1) if q['status']=='strong']
    valves=[]
    for ident,q,status in rows:
        cx,cy=q['x']/ratio,q['y']/ratio; hx,hy=q['hx']/ratio,q['hy']/ratio
        v=dict(valve_id=ident,type=q['cls'],source_status=status,center=[cx,cy],box=[cx-hx,cy-hy,cx+hx,cy+hy],score=q['score'])

        if q['cls'] in ('semicircle_actuator','open_bowtie'):
            score,info=module.legacy_actuator_score(dist,ink,q,scale)
            if info and score>=(.88 if q['cls']=='semicircle_actuator' else .93) and info['arc']>=.86 and info['open_space']>=.5:
                side=info['side']; off=info['offset']/ratio; ar=info['radius']/ratio
                u=(side,0) if q['hy']>=q['hx'] else (0,side)
                v.update(actuator_center=[cx+u[0]*off,cy+u[1]*off],actuator_radius=ar,actuator=[cx+u[0]*(off+ar),cy+u[1]*(off+ar)])
        valves.append(v)
    accepted=[]
    for v in valves:
        evidence=flow_arrow_evidence(original,v['box'])
        if evidence:
            if arrow_audit is not None:arrow_audit.append(dict(source='valve',source_id=v['valve_id'],bbox=v['box'],reason='filled_single_arrowhead_with_pipe_shaft',evidence=evidence))
        else:accepted.append(v)
    collect_valves(items,accepted)

def collect_instruments(items, nodes):
    for b in nodes:
        if b.function=='external signal connector' and not REMOVE_EXTERNAL_CONNECTORS: continue
        if b.function=='motor terminal' and not REMOVE_REVIEW_MOTORS: continue
        parts=[rect(b.box)] if b.shape=='rectangle' and b.box else [circle(b.cx,b.cy,b.radius)]
        add(items,'controller',b.function or 'instrument',parts,tag=b.text,status=b.status,
            score=b.text_confidence,source_id=b.bubble_id,center=[b.cx,b.cy],radius=b.radius if b.shape=='circle' else None)

def _flow_arrow_evidence_axial(original, box):
    h,w=original.shape[:2]; scale=w/2048.
    a,b,c,d=map(float,box)
    if max(c-a,d-b)>max(15,35*scale) or min(c-a,d-b)<2:
        return None
    margin=max(4,round(5*scale))
    x0=max(0,math.floor(a)-margin);x1=min(w,math.ceil(c)+margin+1)
    y0=max(0,math.floor(b)-margin);y1=min(h,math.ceil(d)+margin+1)
    patch=original[y0:y1,x0:x1]
    if not patch.size:return None
    dark=cv2.cvtColor(patch,cv2.COLOR_BGR2GRAY)<150

    for axis in (0,1):
        z=dark if axis==0 else dark.T
        mid=(b+d)/2-y0 if axis==0 else (a+c)/2-x0

        half=min(max(5,9*scale),max(2,((d-b) if axis==0 else (c-a))/2+1))
        lo=max(0,round(mid-half));hi=min(z.shape[0],round(mid+half)+1)
        z=z[lo:hi,:]
        if z.shape[0]<5 or z.shape[1]<7:continue
        for reverse in (False,True):
            v=z[:,::-1] if reverse else z
            widths=[];fills=[];centers=[]
            for col in v.T:
                q=np.flatnonzero(col)
                widths.append(int(q[-1]-q[0]+1) if len(q) else 0)
                fills.append(float(len(q)/widths[-1]) if widths[-1] else 0.)
                centers.append(float((q[0]+q[-1])/2) if len(q) else -100.)
            widths=np.asarray(widths);fills=np.asarray(fills);centers=np.asarray(centers)
            peak=int(widths.max());shaft=max(3,round(3*scale))
            if not max(4,round(4*scale))<=peak<=max(14,round(18*scale)):continue
            wide=np.flatnonzero(widths>=max(shaft+1,math.ceil(.48*peak)))
            if len(wide)<2 or np.any(np.diff(wide)>1):continue
            left,right=int(wide[0]),int(wide[-1]); n=right-left+1
            if n>max(12,round(17*scale)):continue
            k=left+int(np.argmax(widths[left:right+1]));
            if k-left>max(1,round(.20*n)) or right-k<1:continue
            if float(np.mean(fills[left:right+1]))<.88 or float(np.min(fills[left:right+1]))<.68:continue
            if np.max(abs(centers[left:right+1]-centers[k]))>max(1.5,2*scale):continue
            if np.any(np.diff(widths[k:right+1])>max(1,round(scale))):continue
            if widths[right]>.80*peak:continue

            q=widths[max(0,left-max(4,round(6*scale))):left]
            if len(q)<2 or np.count_nonzero((q>0)&(q<=shaft))<2:continue

            outside=np.r_[widths[:left],widths[right+1:]]
            if np.any(outside>max(shaft,math.ceil(.48*peak)-1)):continue

            u=(left+right)/2
            if reverse:u=z.shape[1]-1-u
            px,py=(x0+u,y0+lo+centers[k]) if axis==0 else (x0+lo+centers[k],y0+u)
            if not(a-1<=px<=c+1 and b-1<=py<=d+1):continue
            return dict(orientation='horizontal' if axis==0 else 'vertical',head_center=[float(px),float(py)],peak_width=peak,filled_fraction=float(np.mean(fills[left:right+1])))
    return None

def flow_arrow_evidence(original, box):

    direct=_flow_arrow_evidence_axial(original,box)
    if direct:return direct
    h,w=original.shape[:2]; scale=w/2048.
    a,b,c,d=map(float,box)
    if max(c-a,d-b)>max(15,35*scale) or min(c-a,d-b)<2:return None
    margin=max(15,round(24*scale));x=max(0,math.floor(a)-margin);y=max(0,math.floor(b)-margin)
    xe=min(w,math.ceil(c)+margin+1);ye=min(h,math.ceil(d)+margin+1)
    patch=original[y:ye,x:xe].copy(); ink=(cv2.cvtColor(patch,cv2.COLOR_BGR2GRAY)<150).astype(np.uint8)*255

    local=[a-x,b-y,c-x,d-y]; n=max(13,round(22*scale))
    for axis in (0,1):
        cross=cv2.morphologyEx(ink,cv2.MORPH_OPEN,np.ones((1,n),np.uint8) if axis==0 else np.ones((n,1),np.uint8))
        z=cross if axis==0 else cross.T; raw=patch if axis==0 else patch.transpose(1,0,2)
        lo,hi=(local[1],local[3]) if axis==0 else (local[0],local[2])
        left,right=(local[0],local[2]) if axis==0 else (local[1],local[3])
        for row in range(max(0,math.floor(lo)-2),min(z.shape[0],math.ceil(hi)+3)):
            if min(abs(row-lo),abs(row-hi))>max(3,4*scale):continue
            cols=np.flatnonzero(z[row]);
            if not len(cols) or cols[0]>left-max(4,5*scale) or cols[-1]<right+max(4,5*scale):continue
            modified=patch.copy(); target=modified if axis==0 else modified.transpose(1,0,2)

            band=max(1,round(scale))
            for k in range(max(0,row-band),min(z.shape[0],row+band+1)):
                if np.count_nonzero(z[k])>=n:target[k,z[k]>0]=255

            probe=original.copy();probe[y:ye,x:xe]=modified
            evidence=_flow_arrow_evidence_axial(probe,box)
            if evidence and evidence['orientation']!=('horizontal' if axis==0 else 'vertical'):
                evidence['transverse_pipe_at_tip']=True;return evidence
    return None

def reject_flow_arrows(original,items,audit):
    kept=[]
    for item in items:
        evidence=None

        if item['source']!='controller' and len(item['detected_mask_shapes'])==1:
            evidence=flow_arrow_evidence(original,item['detected_bbox'])
        if evidence:
            audit.append(dict(source=item['source'],source_id=item['source_id'],bbox=item['detected_bbox'],reason='filled_single_arrowhead_with_pipe_shaft',evidence=evidence))
        else:kept.append(item)
    return kept

def effective_paddings(items, width, pad, adaptive=True):

    if not adaptive:
        return [int(pad)] * len(items)
    scale = width / 2048.0
    compact = max(1, round(COMPACT_PADDING * scale))
    keep = max(3, round(MIN_FREE_PIPE * scale))
    boxes = [[math.floor(d['detected_bbox'][0]),math.floor(d['detected_bbox'][1]),
              math.ceil(d['detected_bbox'][2]),math.ceil(d['detected_bbox'][3])] for d in items]
    result = [min(pad,compact) if d['source'] in ('pump','valve','filter','exchanger','compressor','turbine','controller') else pad for d in items]
    for i, a in enumerate(boxes):
        for j in range(i+1, len(boxes)):
            b = boxes[j]
            gx=max(b[0]-a[2]-1,a[0]-b[2]-1,0)
            gy=max(b[1]-a[3]-1,a[1]-b[3]-1,0)
            if gx and gy:
                gap=max(gx,gy)
            elif gx or gy:
                gap=gx+gy
            else:

                gap=0

            budget=max(0,gap-min(keep,gap))
            if result[i]+result[j]>budget:

                pi=min(result[i], max(budget//2,budget-result[j]))
                pj=min(result[j],budget-pi)
                result[i],result[j]=pi,pj
    return result

def finalize_items(items, width, height, pad, adaptive=ADAPTIVE_PADDING):

    margins = effective_paddings(items, width, pad, adaptive)
    for i, (item, margin) in enumerate(zip(items, margins), 1):
        parts = item['detected_mask_shapes']
        expanded = expand_mask_shapes(parts, margin)
        item['mask_shapes'] = expanded
        one = symbol_mask((height, width), [item], EXPORT_PADDING)
        x, y, w, h = cv2.boundingRect(one)
        if w == 0 or h == 0:
            raise ValueError(f'Detection outside image: {item}')
        box = [x, y, x+w-1, y+h-1]

        center = item['detected_center']
        radius = expanded[0]['radius'] if len(expanded)==1 and expanded[0]['shape']=='circle' else None
        item.update(id=f'E{i:04d}', bbox=box.copy(), mask_bbox=box.copy(),
                    x1=box[0], y1=box[1], x2=box[2], y2=box[3],
                    center=center.copy(), radius=radius,
                    mask_center=[(box[0]+box[2])/2,(box[1]+box[3])/2],
                    extra_mask_padding_px=margin, effective_mask_padding_px=margin)
    return items

def inventory_csv(path, items):
    rows=[]
    for d in items:
        x1,y1,x2,y2=d['bbox']; cx,cy=d['center']; a,b,c,e=d['mask_bbox']
        ox1,oy1,ox2,oy2=d['detected_bbox']; mcx,mcy=d['mask_center']
        rows.append({**d,'x1':x1,'y1':y1,'x2':x2,'y2':y2,'center_x':cx,'center_y':cy,
            'mask_x1':a,'mask_y1':b,'mask_x2':c,'mask_y2':e,
            'mask_center_x':mcx,'mask_center_y':mcy,
            'detected_x1':ox1,'detected_y1':oy1,'detected_x2':ox2,'detected_y2':oy2,
            'mask_shapes':json.dumps(d['mask_shapes']),
            'detected_mask_shapes':json.dumps(d['detected_mask_shapes'])})
    fields=['id','source','type','tag','status','score','source_id','x1','y1','x2','y2','center_x','center_y','radius',
        'mask_x1','mask_y1','mask_x2','mask_y2','mask_center_x','mask_center_y','mask_shapes',
        'detected_x1','detected_y1','detected_x2','detected_y2','detected_radius','detected_mask_shapes',
        'extra_mask_padding_px','effective_mask_padding_px']
    write_csv(path,rows,fields)

def symbol_mask(shape,items,pad):
    h,w=shape[:2]; mask=np.zeros((h,w),np.uint8)
    for d in items:
        for p in d['mask_shapes']:
            if p['shape']=='circle':
                x,y=map(round,p['center']); r=math.ceil(p['radius']+pad)
                cv2.circle(mask,(x,y),r,255,-1)
            else:
                a,b,c,e=p['box']
                a=max(0,math.floor(a-pad)); b=max(0,math.floor(b-pad)); c=min(w-1,math.ceil(c+pad)); e=min(h-1,math.ceil(e+pad))
                if a<=c and b<=e: cv2.rectangle(mask,(a,b),(c,e),255,-1)
    return mask

def signal_mask(original, strokes, radius, observed_ink=None):

    m=np.zeros(original.shape[:2],np.uint8)
    thickness=max(2,round(.23*radius))
    for s in strokes:
        p=(round(float(s['x1'])),round(float(s['y1'])))
        q=(round(float(s['x2'])),round(float(s['y2'])))
        cv2.line(m,p,q,255,thickness,cv2.LINE_8)

    ink=(cv2.cvtColor(original,cv2.COLOR_BGR2GRAY)<245).astype(np.uint8)*255 if observed_ink is None else observed_ink
    if ink.shape!=original.shape[:2]: raise ValueError("Signal ink mask size mismatch")
    return cv2.bitwise_and(m,cv2.dilate(ink,np.ones((3,3),np.uint8)))

def run(args):
    path=(args.image or choose_image()).resolve()
    original=cv2.imdecode(np.fromfile(str(path),np.uint8),cv2.IMREAD_COLOR)
    if original is None: raise ValueError(f'Cannot read {path}')
    h,w=original.shape[:2]

    root=(args.output or path.parent/'PFD_Element_Removal_Results').resolve()
    out=root/(path.stem+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True,exist_ok=False)
    raw=out/'detector_outputs'; raw.mkdir()
    items=[]; report={}; strokes=[]; signal_radius=10.; arrow_audit=[]
    modules={}
    def mod(key):
        if key not in modules: modules[key]=load_detector(key,args.detectors.resolve())
        return modules[key]
    def stage(key,fn):
        dest=raw/key;dest.mkdir(exist_ok=True); temp=[]
        print(f'\n===== {key.upper()} =====',flush=True)
        try:
            fn(dest,temp)
            temp=reject_flow_arrows(original,temp,arrow_audit) if key!='controller' else temp
            items.extend(temp); report[key]={'status':'COMPLETED','detections':len(temp)}
            print(f'{key}: {len(temp)} accepted locations',flush=True)
            return True
        except (Exception,SystemExit) as exc:
            report[key]={'status':'FAILED','error':str(exc),'detections':0}
            (dest/'error.txt').write_text(traceback.format_exc(),encoding='utf-8')
            print(f'{key} FAILED: {exc}',flush=True)
            return False
    def vessel(d,t):
        m=mod('vessel')
        print('Column / drum / tower / reactor detector:', m.__file__, flush=True)
        m.v9_run_image(path,d)
        add_box_rows(t,'vessel',read_csv(d/(path.stem+'_V9_equipment.csv')),'category',lambda r:r['status']=='MATCHED_SHAPE')
        print('V9 accepted by category:', dict(Counter(item['type'] for item in t)), flush=True)
    def tank(d,t):
        m=mod('tank');m.run_one(path.name,path.parent,d)
        add_box_rows(t,'tank',read_csv(d/(path.stem+'_storage_tanks.csv')),'type',lambda r:r['status']=='TANK')
    filter_info = {}
    def filters(d,t):
        filter_info['ocr_status'] = collect_filters(
            mod('filter'), path, d, t, gpu=args.gpu,
            geometry_only=args.filter_geometry_only,
            require_tag=args.filter_require_tag)
    def exchanger(d,t):
        m=mod('exchanger');m.PFD_FILENAME=str(path);m.OUTPUT_DIR=d
        configure_samples(m,'SAMPLES_DIR',args.exchanger_samples,path);m.main()
        for r in read_csv(d/path.stem/'detections.csv'):
            if r['status']!='MATCH':continue
            x,y,ww,hh=map(float,(r['x'],r['y'],r['w'],r['h']))
            add(t,'exchanger',r['family'],[rect([x,y,x+ww,y+hh])],status=r['status'],score=r['score'],source_id=r['index'])
    def pump(d,t):
        m=mod('pump');m.IMAGE_PATH=path;m.OUTPUT_FOLDER=d
        configure_samples(m,'PUMP_SAMPLES_FOLDER',args.pump_samples,path);m.main()
        for r in read_csv(d/'pump_results.csv'):
            x,y,rad=map(float,(r['original_image_x'],r['original_image_y'],r['original_radius']))

            add(t,'pump','pump',[rect([x-1.35*rad,y-1.2*rad,x+1.35*rad,y+1.95*rad])],
                status=r['status'],score=r['template_score'],source_id=r['id'],center=[x,y],radius=rad)
    def compressor(d,t):
        m=mod('compressor');m.run_one_image(path,d)
        for kind in ('compressor','blower'):
            add_box_rows(t,'compressor',read_csv(d/f'{path.stem}_{kind}s.csv'),'class',lambda r:r['status'] in ('CONFIRMED','GEOMETRY'))
    def furnace(d,t):
        m=mod('furnace');m.PFD_IMAGE=str(path);m.INPUT_FOLDER=d;m.OUTPUT_SUBFOLDER='results';m.main()
        add_box_rows(t,'furnace',read_csv(d/'results'/path.stem/'confirmed_furnaces.csv'),'family',lambda r:r['verification']=='TAG_VERIFIED',status_key='verification',score_key='geometry_score')
    def turbine(d,t):
        m=mod('turbine');configure_samples(m,'SAMPLES_DIR',args.turbine_samples,path)
        import easyocr
        reader=easyocr.Reader(['en'],gpu=args.gpu)
        m.analyze(original.copy(),reader,d)
        add_box_rows(t,'turbine',read_csv(d/'turbines_expanders_confirmed.csv'),'category',lambda r:r['status']=='CONFIRMED',score_key='geometry_score')
    if not args.skip_vessels:stage('vessel',vessel)
    else:report['vessel']={'status':'SKIPPED','detections':0}
    for key,fn in [('tank',tank),('filter',filters),('exchanger',exchanger),('pump',pump),('compressor',compressor),('furnace',furnace),('turbine',turbine)]: stage(key,fn)
    report['filter'].update(filter_info)

    finalize_items(items,w,h,args.padding,not args.uniform_padding)
    context=out/'equipment_for_controller.csv';inventory_csv(context,items)
    def controller(d,t):
        nonlocal strokes,signal_radius
        mod('valve'); m=mod('controller');m.ENABLE_VALVES=True

        accepted=[]; exported=m.export_results
        def capture(original_,ink,bubbles,solution,out_,offpage,equipment):
            accepted[:] = [b for b in bubbles if m.accepted_node(b)]
            return exported(original_,ink,bubbles,solution,out_,offpage,equipment)

        valve_detector=m.run_original_valve_detector
        def filtered_valves(*a,**kw):
            result=[]
            for v in valve_detector(*a,**kw):
                evidence=flow_arrow_evidence(original,v['box'])
                if evidence:arrow_audit.append(dict(source='valve',source_id=v['valve_id'],bbox=v['box'],reason='filled_single_arrowhead_with_pipe_shaft',evidence=evidence))
                else:result.append(v)
            return result
        m.export_results=capture
        m.run_original_valve_detector=filtered_valves
        try: m.run_pipeline(path,d,gpu=args.gpu,equipment_file=context)
        finally:
            m.export_results=exported
            m.run_original_valve_detector=valve_detector
        graph=json.loads((d/'controller_signal_graph.json').read_text(encoding='utf-8'))
        if graph['image_size']!=[w,h] or graph['coordinate_system']!='original_image_pixels_top_left':
            raise ValueError('Controller coordinate system differs from input PFD')
        collect_valves(t,graph['valves']);collect_instruments(t,accepted)
        strokes=graph['observed_strokes'];signal_radius=float(graph['settings']['radius'])
    if not args.skip_controllers:
        success=stage('controller',controller)
    else:
        report['controller']={'status':'SKIPPED','detections':0};success=False
    if success:
        report['valve']={'status':'COMPLETED','detections':sum(x['source']=='valve' for x in items),'via':'REV14 calls original REV13 once'}
        report['controller']['detections']=sum(x['source']=='controller' for x in items)
    else:
        strokes=[]
        stage('valve',lambda d,t:fallback_valves(mod('valve'),path,d,t,arrow_audit))
    finalize_items(items,w,h,args.padding,not args.uniform_padding)
    write_json(out/'rejected_flow_arrows.json',arrow_audit)
    arrow_review=original.copy()
    for r in arrow_audit:
        a,b,c,d=map(round,r['bbox']);cv2.rectangle(arrow_review,(a,b),(c,d),(0,140,255),2)
    save_png(out/'07_rejected_flow_arrows.png',arrow_review)
    inventory_csv(out/'all_detected_elements.csv',items)
    write_json(out/'all_detected_elements.json',{'image':str(path),'image_size':[w,h],
        'coordinate_system':'original_image_pixels_top_left','padding_px':EXPORT_PADDING,
        'removal_padding_px':args.padding,'other_element_padding_px':args.padding,
        'padding_policy':'uniform' if args.uniform_padding else 'adaptive_maximum',
        'effective_padding_by_id':{d['id']:d['effective_mask_padding_px'] for d in items},
        'bbox_semantics':'expanded_removal_bounds_inclusive','mask_shapes_semantics':'fully_expanded',
        'detections':items})
    mask=symbol_mask(original.shape,items,EXPORT_PADDING)
    cleaned=original.copy();cleaned[mask!=0]=(255,255,255)
    save_png(out/'01_original_PFD.png',original)
    save_png(out/'02_equipment_removal_mask.png',mask)
    nominal_items=[{'mask_shapes':expand_mask_shapes(d['detected_mask_shapes'],args.padding)} for d in items]
    nominal=symbol_mask(original.shape,nominal_items,0)
    preserved=(nominal>0)&(mask==0)
    save_png(out/'08_preserved_equipment_corridors.png',preserved.astype(np.uint8)*255)
    write_json(out/'equipment_padding_review.json',{'maximum_padding_px':args.padding,'adaptive':not args.uniform_padding,
        'preserved_region_pixels':int(np.count_nonzero(preserved)),
        'items':[{'id':d['id'],'source':d['source'],'detected_bbox':d['detected_bbox'],'mask_bbox':d['mask_bbox'],
                  'effective_padding_px':d['effective_mask_padding_px']} for d in items]})
    save_png(out/'03_PFD_without_elements.png',cleaned)
    overlay=original.copy()
    for d in items:
        x1,y1,x2,y2=d['mask_bbox'];cv2.rectangle(overlay,(x1,y1),(x2,y2),(0,0,230),2)
        cv2.putText(overlay,d['id'],(x1,max(12,y1-4)),cv2.FONT_HERSHEY_SIMPLEX,.4,(0,0,230),1,cv2.LINE_AA)
    save_png(out/'04_location_review.png',overlay)
    if success:
        ink_source=cv2.imdecode(np.fromfile(str(raw/'controller'/'black_ink_source.png'),np.uint8),cv2.IMREAD_GRAYSCALE)
        if ink_source is None: raise ValueError("Controller ink export cannot be read")
        sm=signal_mask(original,strokes,signal_radius,255-ink_source)
        clean2=cleaned.copy();clean2[sm!=0]=(255,255,255)
        save_png(out/'05_observed_signal_mask.png',sm)
        save_png(out/'page0061.png',clean2)
        save_png(out/'06_PFD_without_elements_and_signals.png',clean2)
        write_json(out/'observed_signal_coordinates.json',strokes)
    failed=[k for k,v in report.items() if v['status']=='FAILED']
    skipped=[k for k,v in report.items() if v['status']=='SKIPPED']
    summary={'image':str(path),'status':'PARTIAL' if failed or skipped else 'ALL_STAGES_COMPLETED',
        'stages':report,'counts_by_module':dict(Counter(d['source'] for d in items)),
        'rejected_flow_arrow_count':len(arrow_audit),'total_symbol_records':len(items),'failed':failed,'skipped':skipped,
        'notes':['No cross-module deduplication: overlapping accepted regions are unioned in the mask.',
                 'Detection completion does not establish accuracy or completeness.',
                 'Symbols are removed by bounding geometry, not exact segmentation; adjacent lines may be erased.',
                 f'Maximum requested padding: {args.padding} px; per-element margins are saved in the inventory.',
                 'Adaptive mode reserves a corridor between nearby raw equipment boxes and limits compact-symbol padding. Raw overlaps cannot be recovered.',
                 'Primary bbox and mask_shapes represent removal geometry; detected_bbox and detected_mask_shapes retain original geometry.',
                 'External signal connectors and review motor terminals are preserved by default.',
                 'Text outside equipment masks and inferred signal gaps are preserved.']}
    write_json(out/'run_summary.json',summary)
    print('\nRESULTS:',out,'\n',json.dumps(summary,indent=2),flush=True)
    return 1 if failed else 0

def remask_run(args):

    prior=args.remask_run.resolve()
    data=json.loads((prior/'all_detected_elements.json').read_text(encoding='utf-8-sig'))
    original=cv2.imdecode(np.fromfile(str(prior/'01_original_PFD.png'),np.uint8),cv2.IMREAD_COLOR)
    if original is None: raise ValueError('Cannot read prior original PFD')
    h,w=original.shape[:2]
    if data.get('image_size')!=[w,h] or data.get('coordinate_system')!='original_image_pixels_top_left':
        raise ValueError('Prior inventory does not match original image geometry')
    items=data['detections']
    old_pad=float(data['padding_px'])
    old_mask=cv2.imdecode(np.fromfile(str(prior/'02_equipment_removal_mask.png'),np.uint8),cv2.IMREAD_GRAYSCALE)
    if old_mask is None or not np.array_equal(old_mask,symbol_mask(original.shape,items,old_pad)):
        raise ValueError('Prior mask and JSON do not agree; use a matching removal-results folder')

    for item in items:
        parts=item.get('detected_mask_shapes')
        if parts is None:
            if item.get('extra_mask_padding_px',0):
                raise ValueError('Cannot safely reconstruct original detection geometry')
            parts=item['mask_shapes']
        if not parts: raise ValueError('Empty detected geometry')
        item['detected_mask_shapes']=parts
        boxes=[bounds(p) for p in parts]
        item['detected_bbox']=[min(b[0] for b in boxes),min(b[1] for b in boxes),
                               max(b[2] for b in boxes),max(b[3] for b in boxes)]
        item.setdefault('detected_center',item['center'])
        item.setdefault('detected_radius',item.get('radius'))
    finalize_items(items,w,h,args.padding,not args.uniform_padding)

    sm=None
    signal_path=prior/'05_observed_signal_mask.png'
    if signal_path.is_file():
        sm=cv2.imdecode(np.fromfile(str(signal_path),np.uint8),cv2.IMREAD_GRAYSCALE)
        if sm is None or sm.shape!=(h,w) or not np.all((sm==0)|(sm==255)):
            raise ValueError('Prior signal mask is not a matching binary mask')
    out=(args.output or prior.parent)/('REMASK_'+prior.name+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True,exist_ok=False)
    mask=symbol_mask(original.shape,items,EXPORT_PADDING)
    cleaned=original.copy(); cleaned[mask!=0]=255
    inventory_csv(out/'all_detected_elements.csv',items)
    data.update(padding_px=EXPORT_PADDING,removal_padding_px=args.padding,
                other_element_padding_px=args.padding,bbox_semantics='expanded_removal_bounds_inclusive',
                mask_shapes_semantics='fully_expanded',detections=items,
                padding_policy='uniform' if args.uniform_padding else 'adaptive_maximum',
                effective_padding_by_id={d['id']:d['effective_mask_padding_px'] for d in items})
    write_json(out/'all_detected_elements.json',data)
    save_png(out/'01_original_PFD.png',original)
    save_png(out/'02_equipment_removal_mask.png',mask)
    nominal_items=[{'mask_shapes':expand_mask_shapes(d['detected_mask_shapes'],args.padding)} for d in items]
    nominal=symbol_mask(original.shape,nominal_items,0)
    preserved=(nominal>0)&(mask==0)
    save_png(out/'08_preserved_equipment_corridors.png',preserved.astype(np.uint8)*255)
    write_json(out/'equipment_padding_review.json',{'maximum_padding_px':args.padding,'adaptive':not args.uniform_padding,
        'preserved_region_pixels':int(np.count_nonzero(preserved)),
        'items':[{'id':d['id'],'source':d['source'],'detected_bbox':d['detected_bbox'],'mask_bbox':d['mask_bbox'],
                  'effective_padding_px':d['effective_mask_padding_px']} for d in items]})
    save_png(out/'03_PFD_without_elements.png',cleaned)
    overlay=original.copy()
    for d in items:
        x1,y1,x2,y2=d['mask_bbox']; cv2.rectangle(overlay,(x1,y1),(x2,y2),(0,0,230),2)
        cv2.putText(overlay,d['id'],(x1,max(12,y1-4)),cv2.FONT_HERSHEY_SIMPLEX,.4,(0,0,230),1,cv2.LINE_AA)
    save_png(out/'04_location_review.png',overlay)
    if sm is not None:
        save_png(out/'05_observed_signal_mask.png',sm)
        clean2=cleaned.copy(); clean2[sm!=0]=255
        save_png(out/'page0061.png',clean2)
        save_png(out/'06_PFD_without_elements_and_signals.png',clean2)
        coords=prior/'observed_signal_coordinates.json'
        if coords.is_file(): (out/coords.name).write_bytes(coords.read_bytes())
    else:
        save_png(out/'page0061.png',cleaned)
    summary_path=prior/'run_summary.json'
    summary=json.loads(summary_path.read_text(encoding='utf-8-sig')) if summary_path.is_file() else {}
    summary.update(remask_only=True,prior_run=str(prior),detectors_rerun=False,
                   padding_px=EXPORT_PADDING,removal_padding_px=args.padding,other_element_padding_px=args.padding,
                   signal_mask_reused=sm is not None)
    write_json(out/'run_summary.json',summary)
    print('REMASK RESULTS:',out,flush=True)
    return 0

def self_test():

    pad=MASK_PADDING
    size=max(100,4*pad+100)
    x=pad+30
    for source in FILES:
        sample=[]; add(sample,source,source,[rect([x,x,x+20,x+20])])
        finalize_items(sample,size,size,pad,False)
        expected=np.zeros((size,size),np.uint8)
        expected[x-pad:x+21+pad,x-pad:x+21+pad]=255
        assert np.array_equal(symbol_mask((size,size),sample,EXPORT_PADDING),expected),source
        assert sample[0]['bbox']==sample[0]['mask_bbox']==[x-pad,x-pad,x+20+pad,x+20+pad]
        assert sample[0]['detected_bbox']==[x,x,x+20,x+20]
        before=json.dumps(sample,sort_keys=True)
        finalize_items(sample,size,size,pad,False)
        assert before==json.dumps(sample,sort_keys=True)
    print('PASS: all equipment categories, original and expanded coordinates, no double expansion.')
    sample=[]; add(sample,'controller','controller',[circle(x+.4,x+.6,10.2)],radius=10.2)
    finalize_items(sample,size,size,pad,False)
    expected=np.zeros((size,size),np.uint8)
    cv2.circle(expected,(x,x+1),math.ceil(10.2+pad),255,-1)
    assert np.array_equal(symbol_mask((size,size),sample,EXPORT_PADDING),expected)
    assert sample[0]['radius']==math.ceil(10.2+pad) and sample[0]['detected_radius']==10.2
    sample=[]; collect_valves(sample,[dict(center=[x,x],box=[x-5,x-4,x+5,x+4],
        actuator_center=[x,x-12],actuator_radius=4,actuator=[x,x-16],type='semicircle_actuator',source_status='locked',valve_id='B1')])
    finalize_items(sample,size,size,pad,False)
    mask=symbol_mask((size,size),sample,EXPORT_PADDING)
    assert mask[x-12,x]==255 and mask[x,x]==255
    bx,by,bw,bh=cv2.boundingRect(mask)
    assert sample[0]['bbox']==[bx,by,bx+bw-1,by+bh-1]
    sample=[]; add(sample,'pump','pump',[rect([1,2,20,30])],radius=7)
    finalize_items(sample,size,size,pad,False)
    assert sample[0]['bbox']==[max(0,1-pad),max(0,2-pad),20+pad,30+pad]
    image=np.zeros((size,size,3),np.uint8)
    mask=symbol_mask(image.shape,sample,EXPORT_PADDING); clean=image.copy(); clean[mask>0]=255
    assert np.all(clean[mask>0]==255) and np.all(clean[mask==0]==image[mask==0]) and np.all(image==0)
    print('PASS: fractional circle, composite valve, border clipping, source preservation.')

def main():
    global MASK_PADDING
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--image',type=Path);p.add_argument('--detectors',type=Path,default=HERE/'detectors' if (HERE/'detectors').is_dir() else HERE)
    p.add_argument('--output',type=Path);p.add_argument('--padding','--other-padding',dest='padding',type=int,default=MASK_PADDING,help='Maximum margin in original pixels (default 15).')
    p.add_argument('--uniform-padding',action='store_true',help='Use the old uniform padding; may erase short pipes.')
    p.add_argument('--remask-run',type=Path,help='Rebuild masks from an existing removal-results folder without rerunning detectors.')
    p.add_argument('--pump-samples',type=Path);p.add_argument('--exchanger-samples',type=Path);p.add_argument('--turbine-samples',type=Path)
    p.add_argument('--gpu',action='store_true');p.add_argument('--skip-vessels',action='store_true');p.add_argument('--skip-controllers',action='store_true');p.add_argument('--self-test',action='store_true')
    p.add_argument('--filter-geometry-only',action='store_true',help='Skip EasyOCR for filters only.')
    p.add_argument('--filter-require-tag',action='store_true',help='Accept only filters verified by an EasyOCR F tag.')
    a=p.parse_args()
    if a.filter_geometry_only and a.filter_require_tag:
        p.error('--filter-geometry-only and --filter-require-tag are mutually exclusive')
    if a.padding<0:p.error('--padding must be nonnegative')
    MASK_PADDING=a.padding
    if a.self_test:self_test();return 0
    if a.remask_run:
        if a.image is not None:p.error('--remask-run uses its own original PFD; do not also specify --image')
        return remask_run(a)
    return run(a)

if __name__=='__main__':
    sys.exit(main())
