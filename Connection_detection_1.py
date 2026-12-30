"""One-click PFD workflow: multi-table extraction -> existing equipment -> existing streamlines -> existing families -> controller connections.
Run with Python 3.8+; original detector modules are not modified.
"""
from __future__ import annotations
import argparse
import csv
import importlib.util
from collections import defaultdict
from itertools import combinations
from types import SimpleNamespace
import json
import math
import subprocess
import sys
import traceback
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
INPUT_FOLDER = Path(r'C:\Users\User\Desktop\New folder (2)')
TABLE_SCRIPT = 'H&M_Table_1.py'
EQUIPMENT_SCRIPT = 'Remove_PFD_detected_elements.py'
STREAM_SCRIPT = 'Streamline_Detection.py'
FAMILY_SCRIPT = 'PFD_Equipment_Families.py'
PADDING = 15
BOX_THICKNESS = 5
CONTROLLER_THICKNESS = 8
CONTACT_GAP = 8.0
REVIEW_GAP = 24.0
PARALLEL_DISTANCE = 3.0

def choose_image():
    from tkinter import Tk, filedialog
    root = Tk(); root.withdraw()
    try:
        p = filedialog.askopenfilename(title='Select ORIGINAL PFD (only once)',
            initialdir=str(INPUT_FOLDER if INPUT_FOLDER.is_dir() else Path.home()),
            filetypes=[('PFD images','*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp')])
    finally:
        root.destroy()
    if not p:
        raise SystemExit('No PFD selected.')
    return Path(p).resolve()

def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def require_files(folder, names):
    missing = [str(folder/n) for n in names if not (folder/n).is_file()]
    if missing:
        raise FileNotFoundError('Missing required file: ' + ', '.join(missing))

def launch(script, args):
    cmd = [sys.executable, '-u', str(script)] + [str(x) for x in args]
    print('\nCOMMAND:', subprocess.list2cmdline(cmd), flush=True)

    return subprocess.run(cmd, cwd=str(script.parent)).returncode

def load_existing_family_module(path):

    spec = importlib.util.spec_from_file_location('PFD_Equipment_Families', str(path))
    if spec is None or spec.loader is None:
        raise ImportError('Cannot load existing family detector: '+str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    required = ('prepare_equipment', 'coords', 'samples', 'read_image',
                'validate_pair', 'base_image', 'write_png')
    missing = [name for name in required if not callable(getattr(module, name, None))]
    if missing:
        raise RuntimeError('Existing PFD_Equipment_Families.py is incompatible: missing '+', '.join(missing))
    return module

def _controller_engine(fam):
    import cv2
    import numpy as np
    COORD = 'original_image_pixels_top_left'
    REFERENCE_WIDTH = 2048
    CONTACT_GAP = 8.0
    REVIEW_GAP = 24.0
    AMBIGUITY_GAP = 2.0

    def read_json(p):
        return json.loads(Path(p).read_text(encoding='utf-8-sig'))

    def dump(p, x):
        Path(p).write_text(json.dumps(x, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')

    def csv_save(p, rows, fields):
        with Path(p).open('w', newline='', encoding='utf-8-sig') as f:
            writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
            writer.writeheader()
            for row in rows:
                writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in row.items()})

    def point(p):
        a = np.asarray(p, dtype=float)
        if a.shape != (2,) or not np.isfinite(a).all():
            raise ValueError('Invalid signal coordinate: '+str(p))
        return a

    def xy(p):
        return [int(round(float(x))) for x in point(p)]

    def unit(v):
        n = np.linalg.norm(v)
        return v/n if n > 1e-8 else None

    def role(b):
        f = str(b.get('function','')).lower()
        if 'controller' in f: return 'controller'
        if 'transmitter' in f: return 'transmitter'
        if f == 'motor terminal': return 'motor'
        if f == 'external signal connector': return 'external'
        return 'instrument'

    def unique_by(rows, key):
        out = {}
        for r in rows:
            k = str(r[key])
            if k in out: raise ValueError('Duplicate '+key+': '+k)
            out[k] = r
        return out

    def network_index(g):

        nets = {str(n['network_id']): dict(instruments=set(map(str,n.get('instrument_ids',[]))), ports=[], terminals=[], valves=[], strokes=[])
                for n in g['networks']}
        def net(n):
            return nets.setdefault(str(n),dict(instruments=set(),ports=[],terminals=[],valves=[],strokes=[]))
        for b in g['instruments']:
            for n in b.get('network_ids',[]): net(n)['instruments'].add(str(b['bubble_id']))
        for p in g['ports']:
            n=net(p['network_id']); n['ports'].append(p); n['instruments'].add(str(p['bubble_id']))
        for t in g['terminals']:
            n=net(t['network_id']); n['terminals'].append(t)
            if t.get('source_instrument'): n['instruments'].add(str(t['source_instrument']))
            if t.get('kind')=='INSTRUMENT_CONTACT_REVIEW' and t.get('target'): n['instruments'].add(str(t['target']))
        for v in g.get('valve_ports',[]): net(v['network_id'])['valves'].append(v)
        for s in g['observed_strokes']: net(s['network_id'])['strokes'].append(s)
        return nets

    def terminal_direction(t, n, tracks):

        p=point(t['endpoint']); starts=[]
        for lead in t.get('lead_segments',[]):
            if np.linalg.norm(point(lead['endpoint'])-p)<=2: starts.append(lead['start'])
        if t.get('start') is not None: starts.append(t['start'])
        for port in n['ports']:
            if port.get('terminal') is not None and np.linalg.norm(point(port['terminal'])-p)<=2:
                if port.get('point') is not None: starts.append(port['point'])
        for start in starts:
            v=unit(p-point(start))
            if v is not None: return v
        track=tracks.get(str(t.get('track',t.get('track_id',''))))
        if track:
            a,b=point(track['start']),point(track['end'])
            if min(np.linalg.norm(p-a),np.linalg.norm(p-b))<=3:
                return unit(a-b if np.linalg.norm(p-a)<=np.linalg.norm(p-b) else b-a)

        vs=[]
        for s in n['strokes']:
            a=point([s['x1'],s['y1']]); b=point([s['x2'],s['y2']])
            for q,z in ((a,b),(b,a)):
                if np.linalg.norm(p-q)<=1.5:
                    v=unit(q-z)
                    if v is not None: vs.append(v)
        if vs and all(np.dot(vs[0],v)>.9 for v in vs): return vs[0]
        return None

    def analyze(inv, g, streams, pixels, families, contact_gap=CONTACT_GAP, review_gap=REVIEW_GAP):
        w,h=inv['image_size']; scale=w/REFERENCE_WIDTH
        short=max(1.5,contact_gap*scale); long=max(short,review_gap*scale); amb=max(1.,AMBIGUITY_GAP*scale)
        equipment, union=fam.prepare_equipment(inv,w,h)

        raw={}
        for eid,e in equipment.items():
            d=e['data']; shapes=d.get('detected_mask_shapes')
            if shapes: raw[eid]=shapes
        ids=[c['cluster_id'] for c in streams['clusters']]
        owner=np.zeros((h,w),np.int32)
        for i,sid in enumerate(ids,1):
            p=fam.coords(pixels[sid],w,h)
            if not len(p) or np.any(owner[p[:,1],p[:,0]]) or np.any(union[p[:,1],p[:,0]]):
                raise ValueError('Overlapping/empty stream or equipment pixels: '+sid)
            owner[p[:,1],p[:,0]]=i
        bubs=unique_by(g['instruments'],'bubble_id'); valves=unique_by(g.get('valves',[]),'valve_id')
        tracks=unique_by(g['tracks'],'track_id'); nets=network_index(g)
        source_map=defaultdict(list)
        for eid,e in equipment.items():
            d=e['data'];source_map[(str(d.get('source')),str(d.get('source_id')))].append(eid)
        contacts=[]; network_rows={}; warnings=[]
        def add(nid, kind, target, p, q, d, status, evidence, upstream_kind='', signal_target=''):
            r=dict(network_id=nid,target_kind=kind,target_id=target,endpoint=xy(p),contact=xy(q),distance_px=round(float(d),3),status=status,evidence=evidence,upstream_kind=upstream_kind,signal_target=signal_target)
            if r not in contacts: contacts.append(r)
        def mask_hits(e,ray):
            a,b,c,d=e['box']; x,y=ray.T; ok=(x>=a)&(x<=c)&(y>=b)&(y<=d)
            j=np.flatnonzero(ok);return j[e['mask'][y[j]-b,x[j]-a]>0]
        def raw_hit(eid,ray):
            x,y=ray.T
            for shape in raw.get(eid,[]):
                if shape['shape']=='rectangle':
                    a,b,c,d=shape['box']
                    if np.any((x>=math.floor(a))&(x<=math.ceil(c))&(y>=math.floor(b))&(y<=math.ceil(d))):return True
                elif shape['shape']=='circle':
                    a,b=map(round,shape['center']);r=math.ceil(shape['radius'])
                    if np.any((x-a)**2+(y-b)**2<=r*r):return True
            return False
        def classify_terminal(nid,n,t):
            p=point(t['endpoint']); kind=t.get('kind',''); target=str(t.get('target',''))
            if not (0<=p[0]<w and 0<=p[1]<h): raise ValueError('Signal terminal outside PFD')
            if kind=='INSTRUMENT_CONTACT_REVIEW':
                add(nid,'instrument',target,p,p,0,'review','upstream_instrument_contact',kind,target);return
            if 'OFFPAGE' in kind:
                add(nid,'external',target,p,p,0,'review','offpage_signal',kind,target);return
            if 'ACTUATOR' in kind:

                options=[]
                for vid,v in valves.items():
                    if 'actuator' in v:
                        d=math.dist(p,point(v['actuator']))
                        if d<=short: options.append((d,vid,v['actuator']))
                options.sort()
                if len(options)==1 or (len(options)>1 and options[1][0]-options[0][0]>amb):
                    d,vid,q=options[0]; match=source_map['valve',vid]
                    add(nid,'valve',match[0] if len(match)==1 else vid,p,q,d,'review','actuator_terminal_geometry',kind,target)
                else: add(nid,'unresolved','',p,p,0,'review','ambiguous_or_unmapped_actuator',kind,target)
                return
            if 'AMBIGUOUS' in kind or 'TRUNCATED' in kind:
                add(nid,'unresolved','',p,p,0,'review','upstream_terminal_uncertain',kind,target);return
            v=terminal_direction(t,n,tracks)

            ray=fam.samples(p,p+v*long) if v is not None else np.array([xy(p)],np.int32)
            ray=ray[(ray[:,0]>=0)&(ray[:,0]<w)&(ray[:,1]>=0)&(ray[:,1]<h)]
            if not len(ray): return
            hits=[]; labels=owner[ray[:,1],ray[:,0]]
            for k in np.unique(labels[labels>0]):
                j=int(np.flatnonzero(labels==k)[0]); hits.append((j,'stream',ids[int(k)-1]))

            for eid,e in equipment.items():
                js=mask_hits(e,ray)
                if len(js): hits.append((int(js[0]),'equipment',eid))
            hits.sort()
            if hits:
                first=hits[0][0]; d0=math.dist(p,ray[first])
                contenders=[z for z in hits if math.dist(p,ray[z[0]])<=d0+amb]
                for j,k,eid in contenders:
                    q=ray[j]; d=math.dist(p,q); status='review'; why='ambiguous_terminal_targets' if len(contenders)>1 else 'long_or_unoriented_terminal_extension'
                    if len(contenders)==1 and d<=short and v is not None:
                        if k=='stream':

                            radius=max(3,round(5*scale)); x,y=map(int,q)
                            a,b=max(0,x-radius),max(0,y-radius); c,d2=min(w,x+radius+1),min(h,y+radius+1)
                            yy,xx=np.where(owner[b:d2,a:c]==ids.index(eid)+1)
                            pts=np.column_stack((xx+a,yy+b)).astype(float)
                            if len(pts)>=3:
                                _,sv,V=np.linalg.svd(pts-pts.mean(axis=0),full_matrices=False)
                                transverse=abs(float(np.dot(V[0],v)))<.75 and sv[0]>1.5*sv[1]
                            else: transverse=False
                            if transverse:
                                status='geometry_candidate';why='outward_signal_terminal_intersects_process_stream'
                            else: why='parallel_or_junction_pipe_contact_review'
                        else:
                            src=equipment[eid]['data'].get('source','')
                            if src in ('valve','controller'): why='body_contact_not_signal_port'
                            elif raw_hit(eid,ray[:next((k for k in range(len(ray)) if math.dist(p,ray[k])>short),len(ray))]) and kind=='EQUIPMENT_BOX_REVIEW':
                                status='geometry_candidate';why='equipment_terminal_reaches_detected_geometry'
                            else: why='expanded_equipment_boundary_only'
                    add(nid,k,eid,p,q,d,status,why,kind,target)
                return

            x,y=xy(p); r=int(math.ceil(long)); a,b=max(0,x-r),max(0,y-r);c,d=min(w,x+r+1),min(h,y+r+1)
            local=owner[b:d,a:c]; found=[]
            for k in np.unique(local[local>0]):
                yy,xx=np.where(local==k); ds=(xx+a-p[0])**2+(yy+b-p[1])**2;j=int(np.argmin(ds))
                if ds[j]<=long**2: found.append((math.sqrt(ds[j]),ids[int(k)-1],[int(xx[j]+a),int(yy[j]+b)]))
            if found:
                for dist,sid,q in sorted(found): add(nid,'stream',sid,p,q,dist,'review','near_terminal_without_directional_intersection',kind,target)
            else: add(nid,'unresolved','',p,p,0,'review','no_terminal_target',kind,target)
        for nid,n in sorted(nets.items()):
            unknown=n['instruments']-set(bubs)
            if unknown: warnings.append('Unknown instrument IDs in '+nid+': '+', '.join(sorted(unknown)))
            n['instruments']&=set(bubs)
            for vp in n['valves']:
                vid=str(vp['valve_id']); match=source_map['valve',vid]
                p=vp['track_endpoint'];q=vp['actuator'];ev=vp.get('evidence','')
                status='geometry_candidate' if vid in valves and len(match)==1 and ev=='BOTH_RINGS_INK' else 'review'
                add(nid,'valve',match[0] if len(match)==1 else vid,p,q,math.dist(p,q),status,'valve_signal_port:'+ev,signal_target=vid)
            for t in n['terminals']: classify_terminal(nid,n,t)

            members=sorted(n['instruments']); cs=[i for i in members if role(bubs[i])=='controller']; tx=[i for i in members if role(bubs[i])=='transmitter']; motors=[i for i in members if role(bubs[i])=='motor']
            rows=[r for r in contacts if r['network_id']==nid]

            strong=[r for r in rows if r['status']=='geometry_candidate']; weak=[r for r in rows if r['status']=='review']
            sources=sorted({r['target_id'] for r in strong if r['target_kind']=='stream'})
            source_eq=sorted({r['target_id'] for r in strong if r['target_kind']=='equipment'})
            actuators=sorted({r['target_id'] for r in strong if r['target_kind']=='valve'})

            mixed=bool((sources or source_eq or tx) and actuators)
            network_rows[nid]=dict(network_id=nid,ports=n['ports'],upstream_terminals=n['terminals'],valve_ports=n['valves'],instrument_ids=members,controller_ids=cs,transmitter_ids=tx,motor_ids=motors,
                 measured_stream_candidates=sources,measured_equipment_candidates=source_eq,actuator_candidates=actuators,
                 role_status='mixed_roles_review' if mixed else 'multiple_controllers_review' if len(cs)>1 else 'direction_inferred_only',
                 review_contact_count=len(weak),observed_stroke_count=len(n['strokes']))

        for nid,r in network_rows.items():
            weak=[x for x in contacts if x['network_id']==nid and x['status']=='review']
            for kind,name in [('stream','review_stream_candidates'),('equipment','review_equipment_candidates'),('valve','review_actuator_candidates')]:
                r[name]=sorted({x['target_id'] for x in weak if x['target_kind']==kind and x['target_id']})
        def collect(key,rows):return sorted({x for r in rows for x in r[key]})
        controllers={}; eq_to_stream=families['equipment_to_streams']; stream_to_eq=families['stream_to_equipment']
        for bid,b in sorted(bubs.items()):
            if role(b)!='controller': continue
            ns=[n for n,r in network_rows.items() if bid in r['controller_ids']]

            rel=[network_rows[n] for n in ns]; single=[r for r in rel if r['role_status']=='direction_inferred_only']
            measured=collect('measured_stream_candidates',single); meq=collect('measured_equipment_candidates',single)
            valve_ids=collect('actuator_candidates',single); tx=collect('transmitter_ids',single)

            tx_evidence=[]
            for tid in tx:
                for nid,r in network_rows.items():
                    if tid not in r['transmitter_ids'] or r['controller_ids'] or r['actuator_candidates']:continue
                    if r['measured_stream_candidates'] or r['measured_equipment_candidates']:
                        tx_evidence.append(dict(transmitter_id=tid,network_id=nid,streams=r['measured_stream_candidates'],equipment=r['measured_equipment_candidates']))
            measured=sorted(set(measured)|{s for r in tx_evidence for s in r['streams']});meq=sorted(set(meq)|{e for r in tx_evidence for e in r['equipment']})
            manipulated=sorted({s for e in valve_ids for s in eq_to_stream.get(e,[])})
            peers=sorted(set(collect('controller_ids',rel))-{bid})
            ctr_eq=source_map['controller',bid]
            controllers[bid]=dict(controller_id=bid,tag=b.get('text',''),variable=b.get('variable',''),function=b.get('function',''),equipment_id=ctr_eq[0] if len(ctr_eq)==1 else '',network_ids=ns,
                measured_stream_candidates=measured,measured_equipment_candidates=meq,measurement_transmitter_candidates=tx,transmitter_measurement_evidence=tx_evidence,
                measured_stream_associated_equipment=sorted({e for s in measured for e in stream_to_eq.get(s,[])}),controlled_valve_candidates=valve_ids,
                manipulated_stream_candidates=manipulated,manipulated_stream_associated_equipment=sorted({e for s in manipulated for e in stream_to_eq.get(s,[])}-set(valve_ids)),
                linked_controller_ids=peers,shared_or_mixed_network_ids=[r['network_id'] for r in rel if r not in single],
                network_measurement_candidates=collect('measured_stream_candidates',rel),network_equipment_candidates=collect('measured_equipment_candidates',rel),network_actuator_candidates=collect('actuator_candidates',rel),
                connected_instrument_ids=sorted(set(collect('instrument_ids',rel))-{bid}),
                motor_terminal_candidates=collect('motor_ids',rel),
                review_stream_candidates=collect('review_stream_candidates',rel),review_equipment_candidates=collect('review_equipment_candidates',rel),review_actuator_candidates=collect('review_actuator_candidates',rel),
                status='review_required' if not measured and not meq and not tx or not valve_ids or peers or any(r not in single for r in rel) else 'candidate_measurement_and_actuation',direction_verified=False)

        groups=[]; remaining=set(controllers)
        while remaining:
            first=min(remaining); todo=[first]; group=set()
            while todo:
                bid=todo.pop()
                if bid in group:continue
                group.add(bid);todo+=controllers[bid]['linked_controller_ids']
            remaining-=group
            ns=sorted({n for bid in group for n in controllers[bid]['network_ids']});rel=[network_rows[n] for n in ns]
            v=collect('actuator_candidates',rel); measured=sorted(set(collect('measured_stream_candidates',rel))|{s for bid in group for s in controllers[bid]['measured_stream_candidates']})
            groups.append(dict(group_id='CG%03d'%(len(groups)+1),controller_ids=sorted(group),network_ids=ns,
                 measured_stream_candidates=measured,measured_equipment_candidates=sorted(set(collect('measured_equipment_candidates',rel))|{e for bid in group for e in controllers[bid]['measured_equipment_candidates']}),
                 actuator_candidates=v,manipulated_stream_candidates=sorted({s for e in v for s in eq_to_stream.get(e,[])}),
                 review_stream_candidates=collect('review_stream_candidates',rel),review_equipment_candidates=collect('review_equipment_candidates',rel),review_actuator_candidates=collect('review_actuator_candidates',rel),
                 role_status='group_geometry_only_no_cascade_order'))
        return dict(image_size=[w,h],coordinate_system=COORD,equipment_index={eid:{'tag':e['data'].get('tag',''),'type':e['data'].get('type',''),'source':e['data'].get('source',''),'bbox':list(e['box'])} for eid,e in equipment.items()},instruments=bubs,controllers=controllers,controller_groups=groups,signal_networks=network_rows,contacts=contacts,warnings=warnings,
            notes=['All controller signal links are geometric candidates, not verified signal direction.', 'Measurement and actuation roles are inferred from terminal geometry and instrument function. Shared/mixed signal nets are not assigned to a single controller.', 'Associated equipment on a stream is context, not necessarily the controlled process variable or manipulated equipment.', 'Only terminal contacts are used; interior signal/pipe crossings are not automatically taps.', 'A detected valve port is not a validated control action. Motor and body contacts remain review-only.'])

    def highlight_controllers(im, result, group_colors, selected=None):

        h,w=im.shape[:2]; scale=w/REFERENCE_WIDTH
        thick=max(4,round(CONTROLLER_THICKNESS*scale))
        halo=max(2,round(2*scale)); margin=thick+halo+max(2,round(3*scale))
        font=max(.5,.65*scale); weight=max(1,round(1.7*scale)); pad=max(4,round(5*scale))
        group_by_id={bid:g['group_id'] for g in result['controller_groups'] for bid in g['controller_ids']}
        specs=[]
        for bid,r in result['controllers'].items():
            if selected is not None and bid not in selected: continue
            b=result['instruments'][bid]; col=group_colors[group_by_id[bid]]
            if b.get('shape')=='rectangle' and b.get('box'):
                x,y,a,z=map(round,b['box']); rect=(x-margin,y-margin,a+margin,z+margin)
                cv2.rectangle(im,rect[:2],rect[2:],(255,255,255),thick+2*halo,cv2.LINE_AA)
                cv2.rectangle(im,rect[:2],rect[2:],col,thick,cv2.LINE_AA)
            else:
                x,y=round(b['cx']),round(b['cy']); radius=max(2,round(b['radius']))+margin
                rect=(x-radius,y-radius,x+radius,y+radius)
                cv2.circle(im,(x,y),radius,(255,255,255),thick+2*halo,cv2.LINE_AA)
                cv2.circle(im,(x,y),radius,col,thick,cv2.LINE_AA)

            text=' '.join((str(r.get('tag') or 'CTRL'),str(bid),group_by_id[bid]))
            text=' '.join(text.split())
            specs.append((rect,col,text))
        occupied=[(a-thick,b-thick,c+thick,d+thick) for (a,b,c,d),_,_ in specs]
        def overlap(a,b):
            return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
        for rect,col,text in specs:
            x,y,a,z=rect; fs=font
            (tw,th),bl=cv2.getTextSize(text,cv2.FONT_HERSHEY_SIMPLEX,fs,weight)
            if tw+2*pad>w-4:
                fs=max(.2,fs*(w-4-2*pad)/max(1,tw))
                (tw,th),bl=cv2.getTextSize(text,cv2.FONT_HERSHEY_SIMPLEX,fs,weight)
            bw,bh=tw+2*pad,th+bl+2*pad; gap=thick+halo+3
            options=[]
            for extra in (0,bh+gap,2*(bh+gap),3*(bh+gap)):
                for px,py in [(a+gap+extra,y-bh//2),(x-bw-gap-extra,y-bh//2),((x+a-bw)//2,y-bh-gap-extra),((x+a-bw)//2,z+gap+extra),(a+gap+extra,z-bh//2),(x-bw-gap-extra,z-bh//2)]:
                    px=max(1,min(px,w-bw-2));py=max(1,min(py,h-bh-2))
                    box=(px,py,px+bw,py+bh)
                    penalty=sum(overlap(box,o) for o in occupied)

                    roi=im[py:py+bh,px:px+bw]
                    ink=float(np.mean(np.min(roi,axis=2)<230)) if roi.size else 1.
                    options.append((penalty,ink,extra,box))
            _,_,_,box=min(options,key=lambda v:v[:3]);px,py,qx,qy=box

            cx,cy=(x+a)//2,(y+z)//2; lx,ly=(px+qx)//2,(py+qy)//2
            start=(max(x,min(a,lx)),max(y,min(z,ly)))
            end=(max(px,min(qx,cx)),max(py,min(qy,cy)))
            cv2.line(im,start,end,(255,255,255),halo+3,cv2.LINE_AA)
            cv2.line(im,start,end,col,max(1,halo),cv2.LINE_AA)
            cv2.rectangle(im,(px,py),(qx,qy),(255,255,255),2,cv2.LINE_AA)
            cv2.rectangle(im,(px+1,py+1),(qx-1,qy-1),(25,25,25),-1)
            cv2.rectangle(im,(px+1,py+1),(qx-1,qy-1),col,max(1,halo),cv2.LINE_AA)
            cv2.putText(im,text,(px+pad,py+pad+th),cv2.FONT_HERSHEY_SIMPLEX,fs,(255,255,255),weight,cv2.LINE_AA)
            occupied.append(box)

    def export(out,base,inv,g,result,pixels,box_thickness=5,family_image=None,signal_removal_mask=None):
        out=Path(out);out.mkdir(parents=True,exist_ok=False)
        ctr=list(result['controllers'].values()); groups=result['controller_groups']; rows=result['contacts']
        csv_save(out/'controller_connections.csv',ctr,['controller_id','tag','variable','function','equipment_id','network_ids','measured_stream_candidates','measured_equipment_candidates','measurement_transmitter_candidates','transmitter_measurement_evidence','measured_stream_associated_equipment','controlled_valve_candidates','manipulated_stream_candidates','manipulated_stream_associated_equipment','motor_terminal_candidates','connected_instrument_ids','review_stream_candidates','review_equipment_candidates','review_actuator_candidates','linked_controller_ids','shared_or_mixed_network_ids','network_measurement_candidates','network_equipment_candidates','network_actuator_candidates','status','direction_verified'])
        csv_save(out/'controller_groups.csv',groups,['group_id','controller_ids','network_ids','measured_stream_candidates','measured_equipment_candidates','actuator_candidates','manipulated_stream_candidates','review_stream_candidates','review_equipment_candidates','review_actuator_candidates','role_status'])
        csv_save(out/'controller_terminal_contacts.csv',rows,['network_id','target_kind','target_id','endpoint','contact','distance_px','status','evidence','upstream_kind','signal_target'])
        nets=list(result['signal_networks'].values())
        csv_save(out/'controller_signal_networks.csv',nets,['network_id','instrument_ids','controller_ids','transmitter_ids','motor_ids','measured_stream_candidates','measured_equipment_candidates','actuator_candidates','review_stream_candidates','review_equipment_candidates','review_actuator_candidates','role_status','review_contact_count','observed_stroke_count'])
        pairs=[]
        for n in nets:
            for a,b in combinations(n['controller_ids'],2): pairs.append(dict(controller_a=a,controller_b=b,network_id=n['network_id'],direction='unknown'))
        csv_save(out/'controller_to_controller.csv',pairs,['controller_a','controller_b','network_id','direction'])
        eq={d['id']:d for d in inv['detections']}; group_colors={}; net_colors={}
        thickness=max(1,round(box_thickness*base.shape[1]/REFERENCE_WIDTH));font=max(.35,.48*base.shape[1]/REFERENCE_WIDTH)
        def label(im,text,p,color):
            x,y=xy(p);cv2.putText(im,str(text),(max(0,x),max(12,y)),cv2.FONT_HERSHEY_SIMPLEX,font,(255,255,255),max(2,thickness),cv2.LINE_AA)
            cv2.putText(im,str(text),(max(0,x),max(12,y)),cv2.FONT_HERSHEY_SIMPLEX,font,color,max(1,thickness//3),cv2.LINE_AA)
        def box(im,eid,color):
            if eid not in eq:return
            x,y,a,b=map(int,eq[eid].get('mask_bbox',eq[eid]['bbox']));cv2.rectangle(im,(x,y),(a,b),color,thickness);label(im,eid,(x,y-3),color)
        def bubble(im,bid,color):
            b=result['instruments'].get(bid)
            if not b:return
            if b.get('shape')=='rectangle' and b.get('box'):
                x,y,a,z=map(round,b['box']);cv2.rectangle(im,(x,y),(a,z),color,thickness)
            else:
                x,y=round(b['cx']),round(b['cy']);cv2.circle(im,(x,y),max(2,round(b['radius'])),color,thickness)
            label(im,bid,(x,y-6),color)
        for i,grp in enumerate(groups):
            palette=[(200,40,170),(200,95,0),(35,135,0),(0,65,215),(145,0,85),(0,125,155),(165,55,50),(45,60,155)]
            c=palette[i] if i<len(palette) else tuple(int(x) for x in cv2.cvtColor(np.uint8([[[int((i*68.754+102)%180),235,195]]]),cv2.COLOR_HSV2BGR)[0,0])
            group_colors[grp['group_id']]=c
            grp['display_color_rgb']=list(c[::-1])
            for n in grp['network_ids']:net_colors[n]=c

        lead_groups=defaultdict(set)
        for grp in groups:
            for bid in grp['controller_ids']:
                for t in result['controllers'][bid]['transmitter_measurement_evidence']:
                    lead_groups[t['network_id']].add(grp['group_id'])
        for nid,gids in lead_groups.items():
            if nid not in net_colors and len(gids)==1:net_colors[nid]=group_colors[next(iter(gids))]
        dump(out/'controller_connections.json',result)

        process_owner=np.zeros(base.shape[:2],np.uint8)
        for pp in pixels.values():process_owner[pp[:,1],pp[:,0]]=255
        source_ink=cv2.cvtColor(base,cv2.COLOR_BGR2GRAY)<245
        allowed=source_ink & (process_owner==0)
        if signal_removal_mask is not None:
            if signal_removal_mask.shape!=allowed.shape:raise ValueError('Signal mask shape mismatch')
            allowed &= signal_removal_mask>0
        owner=np.zeros(allowed.shape,np.int32); conflicts=np.zeros(allowed.shape,bool)
        network_ids=sorted(net_colors);index={n:i+1 for i,n in enumerate(network_ids)}
        width=max(2,round(.23*float(g.get('settings',{}).get('radius',10))))

        for nid in network_ids:
            m=np.zeros(allowed.shape,np.uint8)
            for stroke in g['observed_strokes']:
                if stroke['network_id']==nid:
                    cv2.line(m,xy([stroke['x1'],stroke['y1']]),xy([stroke['x2'],stroke['y2']]),255,width,cv2.LINE_8)
            hit=(m>0)&allowed
            conflicts |= hit & (owner!=0) & (owner!=index[nid])
            owner[hit & (owner==0)]=index[nid]
        owner[conflicts]=0
        def paint_signals(im,selected=None,color=None):
            for nid in network_ids:
                if selected is None or nid in selected:
                    im[owner==index[nid]]=net_colors[nid] if color is None else color
        np.save(out/'controller_signal_owner_labels.npy',owner)
        fam.write_png(out/'05_signal_pixel_conflicts.png',conflicts.astype(np.uint8)*255)
        dump(out/'signal_render_audit.json',dict(network_index=index,conflicting_pixels=int(np.count_nonzero(conflicts)),assigned_pixels=int(np.count_nonzero(owner)),process_signal_overlap_pixels=int(np.count_nonzero((owner>0)&(process_owner>0))),rendering='exclusive observed pixels; no thick signal strokes'))
        overview=base.copy()
        paint_signals(overview)
        for grp in groups:
            c=group_colors[grp['group_id']]
            for eid in grp['actuator_candidates']+grp['measured_equipment_candidates']:box(overview,eid,c)
        review=overview.copy()
        for r in rows:
            if r['network_id'] not in net_colors:continue
            c=(35,155,25) if r['status']=='geometry_candidate' else (0,145,255)
            cv2.circle(review,tuple(r['contact']),max(3,thickness+1),c,thickness,cv2.LINE_AA)
            if r['endpoint']!=r['contact']:cv2.line(review,tuple(r['endpoint']),tuple(r['contact']),c,1,cv2.LINE_AA)
        highlight_controllers(overview,result,group_colors)
        highlight_controllers(review,result,group_colors)
        fam.write_png(out/'01_controller_networks.png',overview)
        fam.write_png(out/'02_controller_contacts_review.png',review)
        only=base.copy()
        highlight_controllers(only,result,group_colors)
        fam.write_png(out/'03_highlighted_controllers.png',only)
        if family_image is not None:
            combined=family_image.copy()
            paint_signals(combined)
            highlight_controllers(combined,result,group_colors)
            fam.write_png(out/'04_complete_process_and_control_network.png',combined)

        per=out/'Individual_Controllers';per.mkdir()
        import re
        for i,r in enumerate(ctr,1):
            im=base.copy(); ns=set(r['network_ids'])|{t['network_id'] for t in r['transmitter_measurement_evidence']}
            green=(35,155,25);magenta=(175,35,175);blue=(210,85,20)
            paint_signals(im,ns,blue)
            both=set(r['measured_stream_candidates'])&set(r['manipulated_stream_candidates'])
            for sid in set(r['measured_stream_candidates'])|set(r['manipulated_stream_candidates']):
                pp=pixels[sid];c=(0,140,225) if sid in both else green if sid in r['measured_stream_candidates'] else magenta
                im[pp[:,1],pp[:,0]]=c
            for e in r['measured_equipment_candidates']:box(im,e,green)
            for e in r['controlled_valve_candidates']:box(im,e,magenta)
            for b in r['measurement_transmitter_candidates']:bubble(im,b,blue)
            for c in rows:
                if c['network_id'] in ns and c['status']=='review':cv2.circle(im,tuple(c['contact']),max(3,thickness+1),(0,145,255),1,cv2.LINE_AA)
            highlight_controllers(im,result,group_colors,set([r['controller_id']]+r['linked_controller_ids']))
            name=re.sub(r'[^A-Za-z0-9_-]','_',r['controller_id']+'_'+r['tag'])
            fam.write_png(per/('%03d_%s.png'%(i,name)),im)
        summary=dict(controllers=len(ctr),controller_groups=len(groups),signal_networks=len(nets),candidate_contacts=sum(r['status']=='geometry_candidate' for r in rows),review_contacts=sum(r['status']=='review' for r in rows),controllers_with_measurement_and_actuation_candidates=sum(r['status']=='candidate_measurement_and_actuation' for r in ctr),controller_peer_edges=len(pairs),direction_verified=False,warnings=result['warnings'])
        dump(out/'controller_summary.json',summary)
        print(json.dumps(summary,indent=2));print('CONTROLLER RESULTS:',out,flush=True)
        return summary

    def run(eq_dir,stream_dir,family_dir,out,contact_gap=CONTACT_GAP,review_gap=REVIEW_GAP,allow_partial=False,box_thickness=5):
        eq_dir,stream_dir,family_dir,out=map(Path,(eq_dir,stream_dir,family_dir,out))
        inv_path=eq_dir/'all_detected_elements.json';stream_path=stream_dir/'streamline_clusters.json';graph_path=eq_dir/'detector_outputs'/'controller'/'controller_signal_graph.json'
        inv=read_json(inv_path);streams=read_json(stream_path);g=read_json(graph_path);families=read_json(family_dir/'equipment_families.json')
        w,h=inv['image_size']
        for d in (inv,streams,g,families):
            if d.get('image_size')!=[w,h] or d.get('coordinate_system')!=COORD:raise ValueError('Mismatched coordinate systems or dimensions')
        if not str(g.get('schema_version','')).startswith('REV14'):raise ValueError('Expected controller REV14 graph')

        signal_path=eq_dir/'observed_signal_coordinates.json'
        if not signal_path.is_file() or read_json(signal_path)!=g['observed_strokes']:
            raise ValueError('Controller graph does not match the saved observed signal coordinates')
        clean=fam.read_image(stream_dir/'01_input_PFD.png');equipment,union=fam.prepare_equipment(inv,w,h)
        warnings=fam.validate_pair(inv_path,stream_path,inv,streams,clean,union,allow_partial)
        base,_=fam.base_image(inv_path,clean,union)
        if not np.array_equal(clean,fam.read_image(eq_dir/'06_PFD_without_elements_and_signals.png')):
            raise ValueError('Controller analysis requires the matching signal-cleaned PFD')
        if Path(families.get('equipment_inventory','')).resolve()!=inv_path.resolve() or Path(families.get('streamline_inventory','')).resolve()!=stream_path.resolve():
            raise ValueError('Equipment families were generated from different input files; rerun family stage')
        ids={c['cluster_id'] for c in streams['clusters']};eids=set(equipment)
        if set(families['stream_to_equipment'])!=ids or set(families['equipment_to_streams'])!=eids:raise ValueError('Family IDs disagree with current stage outputs')
        for s,es in families['stream_to_equipment'].items():
            if any(e not in eids or s not in families['equipment_to_streams'][e] for e in es):raise ValueError('Inconsistent family membership')
        for e,ss in families['equipment_to_streams'].items():
            if any(s not in ids or e not in families['stream_to_equipment'][s] for s in ss):raise ValueError('Inconsistent reverse family membership')
        with np.load(str(stream_dir/'streamline_pixels.npz'),allow_pickle=False) as archive:
            pixels={c['cluster_id']:fam.coords(archive[c['pixels_npz_key']],w,h) for c in streams['clusters']}
        observed=np.zeros((h,w),np.uint8)
        for c in streams['clusters']:
            p=pixels[c['cluster_id']]
            if len(p)!=c['pixel_count'] or len(np.unique(p,axis=0))!=len(p):raise ValueError('Stream pixel count disagrees')
            observed[p[:,1],p[:,0]]=255
        if not np.array_equal(fam.read_image(stream_dir/'02_streamline_mask.png'),np.repeat(observed[:,:,None],3,axis=2)):raise ValueError('Streamline pixels do not reconstruct mask')
        result=analyze(inv,g,streams,pixels,families,contact_gap,review_gap)
        result['warnings']+=warnings+list(families.get('warnings',[]));result['warnings']=sorted(set(result['warnings']))
        result.update(equipment_inventory=str(inv_path.resolve()),streamline_inventory=str(stream_path.resolve()),controller_signal_graph=str(graph_path.resolve()),equipment_families=str((family_dir/'equipment_families.json').resolve()))
        if result['warnings'] and not allow_partial:raise ValueError('; '.join(result['warnings']))
        signal_mask=fam.read_image(eq_dir/'05_observed_signal_mask.png')[:,:,0]
        return export(out,base,inv,g,result,pixels,box_thickness,fam.read_image(family_dir/'02_equipment_families_and_streamlines.png'),signal_mask)
    return SimpleNamespace(COORD=COORD, read_json=read_json, dump=dump, csv_save=csv_save, point=point, xy=xy, unit=unit, role=role, unique_by=unique_by, network_index=network_index, terminal_direction=terminal_direction, analyze=analyze, highlight_controllers=highlight_controllers, export=export, run=run)

def connection_report_rows(family_data, controller_data=None, stream_data=None, provisional=False):

    f=family_data; c=controller_data or {}; st=stream_data or {}
    elements=f['elements']; instruments=c.get('instruments',{}); controllers=c.get('controllers',{})
    groups=c.get('controller_groups',[]); group_of={cid:g['group_id'] for g in groups for cid in g['controller_ids']}
    def names(ids):
        return ', '.join(equipment_name(e) for e in sorted(set(ids)))
    def equipment_name(e):
        d=elements.get(e,{})
        tag=str(d.get('tag') or '').strip(); typ=str(d.get('type') or d.get('source') or 'equipment')
        return '{} [{}; {}]'.format(tag,typ,e) if tag else '{} [{}; tag unavailable]'.format(typ,e)
    def instrument_name(i):
        d=controllers.get(i,instruments.get(i,{})); tag=d.get('tag') or d.get('text') or 'instrument'
        return '{} [{}]'.format(tag,i)
    def ids(values):return ', '.join(sorted(set(map(str,values))))
    def assoc(ss):return names(e for s in ss for e in f['stream_to_equipment'].get(s,[]))
    state='PROVISIONAL' if provisional else 'GEOMETRY ONLY'
    merged=defaultdict(list)
    for link in st.get('connections',[]):
        if link.get('kind')=='parallel_overlap' and link.get('decision')=='joined':merged[link['cluster_a']].append(link['connection_id'])
    review=defaultdict(set)
    for row in f.get('contacts',[]):
        if row.get('status')=='review':review[row['stream_id']].add(row['equipment_id'])
    stream_rows=[]; member_rows=[]
    for sid,d in sorted(f['families'].items()):
        members=sorted(set(d['equipment_ids'])); pending=review[sid]-set(members)
        stream_rows.append([sid,len(members),names(members),ids(members),names(pending),len(merged[sid]),ids(merged[sid]),d['status'],state])
        for eid in members:
            e=elements[eid];member_rows.append([sid,eid,e.get('tag') or '',e.get('type') or '',equipment_name(eid),'accepted geometry'])
    loop_rows=[]
    for cid,d in sorted(controllers.items()):
        ms=d.get('measured_stream_candidates',[]);vs=d.get('controlled_valve_candidates',[]); ps=d.get('manipulated_stream_candidates',[])
        loop_rows.append([group_of.get(cid,''),cid,d.get('tag',''),d.get('variable',''),ids(d.get('network_ids',[])),
            ids(ms),names(d.get('measured_equipment_candidates',[])),assoc(ms),
            ', '.join(instrument_name(i) for i in d.get('measurement_transmitter_candidates',[])),names(vs),ids(ps),assoc(ps),
            ', '.join(instrument_name(i) for i in d.get('linked_controller_ids',[])),
            ids(d.get('shared_or_mixed_network_ids',[])),ids(d.get('review_stream_candidates',[])),
            names(d.get('review_equipment_candidates',[])),names(d.get('review_actuator_candidates',[])),
            ids(d.get('motor_terminal_candidates',[])),ids(d.get('network_measurement_candidates',[])),names(d.get('network_equipment_candidates',[])),names(d.get('network_actuator_candidates',[])),d.get('status',''),'NOT VERIFIED',state])
    group_rows=[]
    for g in groups:
        group_rows.append([g['group_id'],', '.join(instrument_name(i) for i in g['controller_ids']),ids(g.get('network_ids',[])),
            ids(g.get('measured_stream_candidates',[])),names(g.get('measured_equipment_candidates',[])),names(g.get('actuator_candidates',[])),
            ids(g.get('manipulated_stream_candidates',[])),ids(g.get('review_stream_candidates',[])),names(g.get('review_equipment_candidates',[])),
            names(g.get('review_actuator_candidates',[])),g.get('role_status',''),'NOT VERIFIED',state])
    notes=[['Run status',state],['Source of names','Existing detector tags; missing tags use type and generated equipment ID.'],
        ['Stream IDs','Generated cluster IDs, not H&M stream tags.'],['Parallel grouping','Close overlapping tracks are grouped by assumption; not physical junction evidence.'],
        ['Controller roles','Measurement and actuation are candidates; signal direction and cascade order are not verified.'],
        ['Controller data','Available' if controller_data is not None else 'Not available; controller sheets intentionally empty.'],
        ['Equipment warnings','; '.join(f.get('warnings',[])) or 'None reported'],['Controller warnings','; '.join(c.get('warnings',[])) or 'None reported']]
    return {
        'Stream Families':(['Stream ID','Equipment count','Connected equipment (tag/type/ID)','Equipment IDs','Review-only equipment','Parallel merge count','Merge evidence IDs','Family status','Run status'],stream_rows),
        'Controller Loops':(['Group ID','Controller ID','Controller tag','Variable','Signal networks','Measured streams','Measured equipment','Equipment on measured streams','Transmitters','Controlled valve candidates','Manipulated streams','Equipment on manipulated streams','Linked controllers','Mixed networks','Review streams','Review equipment','Review actuators','Motor terminal candidates','Network-level measurement streams','Network-level measurement equipment','Network-level actuation candidates','Loop status','Signal direction','Run status'],loop_rows),
        'Controller Groups':(['Group ID','Controllers','Networks','Measured streams','Measured equipment','Actuator candidates','Manipulated streams','Review streams','Review equipment','Review actuators','Role status','Signal direction','Run status'],group_rows),
        'Stream Members':(['Stream ID','Equipment ID','Detected tag','Equipment type','Equipment name','Evidence'],member_rows),
        'Read Me':(['Field','Explanation'],notes),
    }

def export_connection_workbook(path, family_data, controller_data=None, stream_data=None, provisional=False):

    try:import xlsxwriter
    except ImportError as exc:raise RuntimeError('Install XlsxWriter in this Python environment: python -m pip install XlsxWriter') from exc
    tables=connection_report_rows(family_data,controller_data,stream_data,provisional)
    path=Path(path); temp=path.with_name(path.stem+'.tmp.xlsx')
    with xlsxwriter.Workbook(str(temp),{'strings_to_formulas':False,'strings_to_urls':False}) as wb:
        header=wb.add_format({'bold':True,'bg_color':'#173B50','font_color':'#FFFFFF','text_wrap':True,'valign':'vcenter'})
        body=wb.add_format({'text_wrap':True,'valign':'top','font_color':'#172B3B'})
        alternate=wb.add_format({'text_wrap':True,'valign':'top','font_color':'#172B3B','bg_color':'#EEF4F6'})
        for name,(columns,rows) in tables.items():
            sheet=wb.add_worksheet(name);sheet.hide_gridlines(2);sheet.freeze_panes(1,1)
            sheet.write_row(0,0,columns,header);sheet.set_row(0,32)
            for k,col in enumerate(columns):
                width=48 if any(t in col.lower() for t in ('equipment','candidate','controllers','transmitters','explanation')) else 23
                if col in ('Equipment count','Parallel merge count'):width=16
                if col.endswith('ID'):width=15
                sheet.set_column(k,k,width,body)
            for n,row in enumerate(rows,1):
                fmt=alternate if n%2==0 else body
                sheet.write_row(n,0,row,fmt)
                max_chars=max((len(str(v)) for v in row),default=0)
                sheet.set_row(n,min(240,max(30,15*(1+max_chars//40))))
            if rows:sheet.autofilter(0,0,len(rows),len(columns)-1)
    temp.replace(path)
    return {k:len(v[1]) for k,v in tables.items()}

def execute(a):
    try:import xlsxwriter
    except ImportError as exc:raise RuntimeError('Install XlsxWriter: python -m pip install XlsxWriter') from exc
    scripts = a.scripts.resolve()
    require_files(scripts, [TABLE_SCRIPT, EQUIPMENT_SCRIPT, STREAM_SCRIPT, FAMILY_SCRIPT])
    detector_dir = (a.detectors or (scripts/'detectors' if (scripts/'detectors').is_dir() else scripts)).resolve()
    if not detector_dir.is_dir():
        raise FileNotFoundError(detector_dir)
    image = (a.image or choose_image()).resolve()
    if not image.is_file():
        raise FileNotFoundError(image)

    if image.name.startswith(('02_equipment_removal_mask','03_clustered_streamlines','03_PFD_without_elements',
                              '06_PFD_without_elements_and_signals','01_equipment_families','02_equipment_families_and_streamlines')):
        raise ValueError('Select the original PFD, not an intermediate result.')
    parent = (a.output or ((INPUT_FOLDER if INPUT_FOLDER.is_dir() else image.parent)/'PFD_Connection_Results')).resolve()
    run = parent/(image.stem+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    run.mkdir(parents=True,exist_ok=False)
    tables = run/'00_HM_Tables'
    eqroot = run/'01_Equipment_Detection'
    stream = run/'02_Streamline_Detection'
    family = run/'03_Equipment_Connections'
    controllers = run/'04_Controller_Connections'
    summary_file = run/'pipeline_summary.json'
    report = {'status':'RUNNING','original_image':str(image),'python':sys.executable,
              'detector_folder':str(detector_dir),'stages':{},'allow_partial':a.allow_partial,
              'flow_direction':'unknown','physical_connectivity_verified':False}
    def save():
        summary_file.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    def start(key):
        report['stages'][key]={'status':'RUNNING'}; save()
        print('\n'+'='*65+'\n'+key+'\n'+'='*65,flush=True)
    def finish(key, **fields):
        report['stages'][key].update(status='COMPLETED',**fields);save()
    stage='tables'; partial=False
    try:
        start(stage)
        targs=['--image',image,'--output',tables]
        if a.table_geometry_only:targs+=['--geometry-only']
        if a.table_exclude:targs+=['--exclude']+a.table_exclude
        for box in a.table_extra_box:targs+=['--extra-box']+box
        rc=launch(scripts/TABLE_SCRIPT,targs)
        require_files(tables,['all_detected_tables.json','01_original_PFD.png','03_table_removal_mask.png','04_PFD_without_tables.png'])
        table_report=read_json(tables/'all_detected_tables.json')
        report['stages'][stage].update(returncode=rc,folder=str(tables),table_report=table_report);save()
        if rc or table_report['status']=='PARTIAL':
            if not a.allow_partial:raise RuntimeError('Table extraction incomplete. Inspect all_detected_tables.json; no downstream detection started.')
            partial=True
        if a.table_geometry_only:partial=True
        import cv2
        import numpy as np
        def load_png(p):
            im=cv2.imdecode(np.fromfile(str(p),dtype=np.uint8),cv2.IMREAD_COLOR)
            if im is None:raise ValueError('Cannot read '+str(p))
            return im
        original=load_png(tables/'01_original_PFD.png')
        mask=load_png(tables/'03_table_removal_mask.png')
        table_free=tables/'04_PFD_without_tables.png'
        stripped=load_png(table_free)
        if original.shape!=mask.shape or original.shape!=stripped.shape or not np.array_equal(mask[:,:,0],mask[:,:,1]) or not np.array_equal(mask[:,:,0],mask[:,:,2]) or not np.all((mask==0)|(mask==255)):
            raise ValueError('Invalid table mask or image registration')
        region_mask=mask[:,:,0]>0
        expected=original.copy();expected[region_mask]=255
        if not np.array_equal(expected,stripped):raise ValueError('Table cleaning modified pixels outside the recorded mask')

        region=a.roi
        if region is None:
            spec=importlib.util.spec_from_file_location('_stream_roi_helper',str(scripts/STREAM_SCRIPT))
            if spec is None or spec.loader is None:raise ImportError('Cannot import streamline ROI helper')
            module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
            if not callable(getattr(module,'auto_region',None)):
                raise RuntimeError('Current Streamline_Detection.py has no auto_region; supply --roi LEFT TOP RIGHT BOTTOM')
            try:region=list(module.auto_region(original))
            except Exception as exc:raise RuntimeError('Automatic ROI on original PFD failed; supply --roi LEFT TOP RIGHT BOTTOM: '+str(exc)) from exc
        if not (len(region)==4 and 0<=region[0]<region[2]<=1 and 0<=region[1]<region[3]<=1):raise ValueError('Invalid pre-removal ROI')
        report['table_inventory']=str(tables/'all_detected_tables.json')
        report['streamline_roi_before_table_removal']=region
        finish(stage,cleaned_image=str(table_free),table_count=table_report['table_count'])
        if partial:report['stages'][stage]['status']='PARTIAL';save()
        stage='equipment';start(stage)
        args=['--image',table_free,'--output',eqroot,'--detectors',detector_dir,'--padding',a.padding]
        for name in ('pump_samples','exchanger_samples','turbine_samples'):
            val=getattr(a,name)
            if val is not None:args += ['--'+name.replace('_','-'),val.resolve()]
        if a.gpu:args+=['--gpu']
        if a.filter_geometry_only:args+=['--filter-geometry-only']
        if a.filter_require_tag:args+=['--filter-require-tag']
        rc=launch(scripts/EQUIPMENT_SCRIPT,args)

        candidates=[p for p in eqroot.iterdir() if p.is_dir()] if eqroot.is_dir() else []
        if len(candidates)!=1:
            raise RuntimeError('Expected exactly one fresh equipment results directory; found '+str(len(candidates)))
        eq=candidates[0]
        require_files(eq,['run_summary.json','all_detected_elements.json','02_equipment_removal_mask.png','01_original_PFD.png','03_PFD_without_elements.png'])
        eq_summary=read_json(eq/'run_summary.json')
        report['stages'][stage].update(returncode=rc,folder=str(eq),detector_summary=eq_summary);save()
        equipment_partial=rc!=0 or eq_summary.get('status')!='ALL_STAGES_COMPLETED'
        partial=partial or equipment_partial
        if equipment_partial and not a.allow_partial:
            raise RuntimeError('Equipment stage incomplete. Check run_summary.json and detector_outputs/*/error.txt. No final connections generated.')
        clean=eq/'06_PFD_without_elements_and_signals.png'
        if not clean.is_file():
            if not a.allow_partial:raise RuntimeError('Signal-cleaned image missing; refusing to treat signals as process pipes.')
            clean=eq/'03_PFD_without_elements.png';partial=True
        if equipment_partial or clean.name!='06_PFD_without_elements_and_signals.png':
            print('WARNING: PROVISIONAL run; some equipment/signals may be missing.',flush=True)
            report['stages'][stage]['status']='PARTIAL';report['stages'][stage]['cleaned_image']=str(clean);save()
        else:finish(stage,cleaned_image=str(clean))
        stage='streamlines';start(stage)
        args=['--image',clean,'--output',stream,'--equipment-mask',eq/'02_equipment_removal_mask.png',
              '--equipment-json',eq/'all_detected_elements.json','--require-equipment','--crossing-mode','pass-through','--collinear-mode','join']
        args+=['--roi']+region+['--parallel-distance',a.parallel_distance]
        if a.diagonal:args+=['--diagonal']
        rc=launch(scripts/STREAM_SCRIPT,args)
        if rc:raise RuntimeError('Streamline detector exited with code '+str(rc))
        require_files(stream,['streamline_clusters.json','streamline_pixels.npz','01_input_PFD.png','02_streamline_mask.png','12_protected_equipment_mask.png'])
        data=read_json(stream/'streamline_clusters.json')
        if not data.get('settings',{}).get('equipment_protection_available'):
            raise RuntimeError('Streamlines were not protected by the equipment mask.')
        finish(stage,folder=str(stream),clusters=len(data['clusters']))
        stage='connections';start(stage)
        args=['--equipment-json',eq/'all_detected_elements.json','--streamline-json',stream/'streamline_clusters.json',
              '--base-image',eq/'01_original_PFD.png','--output',family,'--contact-gap',a.contact_gap,
              '--review-gap',a.review_gap,'--box-thickness',a.box_thickness]
        if a.allow_partial:args+=['--allow-partial']
        if a.no_individual_images:args+=['--no-individual-images']
        rc=launch(scripts/FAMILY_SCRIPT,args)
        if rc:raise RuntimeError('Connection/family detector exited with code '+str(rc))
        require_files(family,['family_summary.json','equipment_families.json','01_equipment_families.png','02_equipment_families_and_streamlines.png','03_contacts_review.png','shared_stream_equipment_pairs.csv','streamline_families.csv'])
        stats=read_json(family/'family_summary.json')
        partial=partial or bool(stats.get('warnings'))
        finish(stage,folder=str(family),family_summary=stats)
        stage='controller_connections';start(stage)
        graph=eq/'detector_outputs'/'controller'/'controller_signal_graph.json'
        if not graph.is_file() or not (eq/'observed_signal_coordinates.json').is_file() or clean.name!='06_PFD_without_elements_and_signals.png':
            if not a.allow_partial:raise RuntimeError('Matching controller signal graph or signal-cleaned image missing. Check the controller detection stage.')
            partial=True
            report['stages'][stage].update(status='SKIPPED',reason='Matching controller signal records unavailable; no controller connections inferred.');save()
        else:
            existing_family = load_existing_family_module(scripts/FAMILY_SCRIPT)
            ctrl = _controller_engine(existing_family)
            ctrl.run(eq,stream,family,controllers,a.contact_gap,a.review_gap,a.allow_partial,a.box_thickness)
            require_files(controllers,['controller_connections.json','controller_connections.csv','controller_groups.csv',
                         'controller_summary.json','01_controller_networks.png','02_controller_contacts_review.png',
                         '03_highlighted_controllers.png','04_complete_process_and_control_network.png'])
            cstats=read_json(controllers/'controller_summary.json')
            partial=partial or bool(cstats.get('warnings'))
            finish(stage,folder=str(controllers),controller_summary=cstats)
            report['controller_dictionary']=str(controllers/'controller_connections.json')
            report['controller_image']=str(controllers/'03_highlighted_controllers.png')
            report['signal_direction_verified']=False
            print('CONTROLLER CONNECTIONS:',report['controller_dictionary'],flush=True)
        stage='excel_report';start(stage)
        excel_path=run/'PFD_Connections.xlsx'
        controller_data=read_json(controllers/'controller_connections.json') if (controllers/'controller_connections.json').is_file() else None
        sheet_counts=export_connection_workbook(excel_path,read_json(family/'equipment_families.json'),controller_data,data,partial)
        report['excel_workbook']=str(excel_path);finish(stage,workbook=str(excel_path),sheet_rows=sheet_counts)
        print('EXCEL CONNECTION REPORT:',excel_path,flush=True)
        report['status']='PROVISIONAL_PARTIAL' if partial else 'ALL_STAGES_COMPLETED_GEOMETRY_ONLY'
        report['final_image']=str(controllers/'04_complete_process_and_control_network.png' if (controllers/'04_complete_process_and_control_network.png').is_file() else family/'02_equipment_families_and_streamlines.png')
        report['family_dictionary']=str(family/'equipment_families.json')

        final=load_png(Path(report['final_image']))
        if final.shape!=original.shape:raise ValueError('Final image registration disagrees with original PFD')
        restored=final.copy();restored[region_mask]=original[region_mask]
        ok,encoded=cv2.imencode('.png',restored)
        if not ok:raise IOError('Cannot encode final original-PFD view')
        final_original=run/'05_complete_network_on_original_PFD.png';encoded.tofile(str(final_original))
        report['final_analysis_image']=report['final_image'];report['final_image']=str(final_original);save()
        print('\nFINAL STATUS:',report['status'],'\nFINAL IMAGE:',report['final_image'],'\nFAMILIES:',report['family_dictionary'], '\nRUN FOLDER:',run,flush=True)
        return 0
    except (Exception,KeyboardInterrupt) as exc:
        report['status']='FAILED';report['stages'].setdefault(stage,{}).update(status='FAILED',error=str(exc) or type(exc).__name__)
        save();(run/'pipeline_error.txt').write_text(traceback.format_exc(),encoding='utf-8')
        print('\nSTOPPED at',stage,':',exc,'\nDiagnostics:',run,file=sys.stderr,flush=True)
        return 1

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--image',type=Path,help='Original PFD; otherwise one file-selection dialog.')
    p.add_argument('--scripts',type=Path,default=HERE,help='Directory containing the table extractor and three existing stage scripts.')
    p.add_argument('--detectors',type=Path);p.add_argument('--output',type=Path)
    p.add_argument('--pump-samples',type=Path);p.add_argument('--exchanger-samples',type=Path);p.add_argument('--turbine-samples',type=Path)
    p.add_argument('--padding',type=int,default=PADDING);p.add_argument('--gpu',action='store_true')
    f=p.add_mutually_exclusive_group();f.add_argument('--filter-geometry-only',action='store_true');f.add_argument('--filter-require-tag',action='store_true')
    p.add_argument('--roi',type=float,nargs=4,help='Optional normalized left top right bottom process region.')
    p.add_argument('--diagonal',action='store_true');p.add_argument('--contact-gap',type=float,default=CONTACT_GAP)
    p.add_argument('--review-gap',type=float,default=REVIEW_GAP);p.add_argument('--box-thickness',type=int,default=BOX_THICKNESS)
    p.add_argument('--allow-partial',action='store_true',help='Explicitly allow provisional results after incomplete equipment detection.')
    p.add_argument('--no-individual-images',action='store_true')
    p.add_argument('--parallel-distance',type=float,default=PARALLEL_DISTANCE,help='Centerline distance at 2048px; zero disables close-parallel merging')
    p.add_argument('--table-geometry-only',action='store_true',help='Skip table OCR; mark overall result provisional')
    p.add_argument('--table-exclude',type=int,nargs='*',default=[],help='Leave specified detected table numbers unmasked')
    p.add_argument('--table-extra-box',type=int,nargs=4,action='append',default=[],help='Manually add a table rectangle in original pixel coordinates')
    a=p.parse_args()
    if not math.isfinite(a.parallel_distance) or not 0<=a.parallel_distance<=10:p.error('Parallel distance must be in [0,10]')
    if a.padding<0 or a.box_thickness<1 or not (math.isfinite(a.contact_gap) and math.isfinite(a.review_gap) and 0<a.contact_gap<=a.review_gap):p.error('Invalid padding, thickness or contact distances')
    if a.roi and not (0<=a.roi[0]<a.roi[2]<=1 and 0<=a.roi[1]<a.roi[3]<=1):p.error('ROI must be normalized and ordered')
    return execute(a)

if __name__=='__main__':
    sys.exit(main())
