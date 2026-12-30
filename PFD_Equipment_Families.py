"""Equipment families from enlarged REV06 equipment and REV11 streamline exports.
Python 3.8+, numpy, opencv-python. Run without arguments for file dialogs.
Coordinates are original-image pixels (x,y). No equipment or stream detector is rerun.
"""
from __future__ import annotations
import argparse, csv, json, math
from collections import defaultdict
from datetime import datetime
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

INPUT_FOLDER = Path(r'C:\Users\User\Desktop\New folder (2)')
OUTPUT_FOLDER = INPUT_FOLDER / 'Equipment_Family_Results'
REFERENCE_WIDTH = 2048
CONTACT_GAP = 8.0
REVIEW_GAP = 24.0
TANGENT_LENGTH = 12.0
AMBIGUITY_GAP = 2.0
COORD_SYSTEM = 'original_image_pixels_top_left'

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def read_image(path):
    im = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    if im is None: raise ValueError('Cannot read image: '+str(path))
    return im

def write_png(path, im):
    ok, buf = cv2.imencode('.png', im)
    if not ok: raise IOError(str(path))
    Path(path).write_bytes(buf.tobytes())

def dump(path, data):
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')

def write_csv(path, fields, rows):
    with Path(path).open('w', newline='', encoding='utf-8-sig') as f:
        wr = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        wr.writeheader(); wr.writerows(rows)

def draw_equipment(item, w, h, pad):

    mask = np.zeros((h,w), np.uint8)
    for shape in item['mask_shapes']:
        if shape['shape']=='rectangle':
            a,b,c,d = map(float,shape['box'])
            if not all(map(math.isfinite,(a,b,c,d))) or c<=a or d<=b: raise ValueError('Invalid rectangle')
            a,b=max(0,math.floor(a-pad)),max(0,math.floor(b-pad))
            c,d=min(w-1,math.ceil(c+pad)),min(h-1,math.ceil(d+pad))
            if a<=c and b<=d: cv2.rectangle(mask,(a,b),(c,d),255,-1)
        elif shape['shape']=='circle':
            x,y=map(float,shape['center']);r=float(shape['radius'])
            if not all(map(math.isfinite,(x,y,r))) or r<=0: raise ValueError('Invalid circle')
            cv2.circle(mask,(round(x),round(y)),math.ceil(r+pad),255,-1)
        else: raise ValueError('Unsupported shape: '+str(shape['shape']))
    return mask

def prepare_equipment(data,w,h):
    pad=float(data['padding_px'])
    if not math.isfinite(pad) or pad<0: raise ValueError('Invalid padding')
    union=np.zeros((h,w),np.uint8); equipment={}
    for d in data['detections']:
        eid=str(d['id'])
        if eid in equipment: raise ValueError('Duplicate equipment ID '+eid)
        m=draw_equipment(d,w,h,pad); x,y,bw,bh=cv2.boundingRect(m)
        if not bw or not bh: raise ValueError('Empty equipment region '+eid)
        union |= m
        equipment[eid]={'data':d,'mask':m[y:y+bh,x:x+bw].copy(),'box':(x,y,x+bw-1,y+bh-1)}
    return equipment,union

def coords(arr,w,h):
    p=np.asarray(arr)
    if p.size==0: return np.empty((0,2),np.int32)
    if p.ndim!=2 or p.shape[1]!=2 or not np.all(np.isfinite(p)) or not np.all(p==np.rint(p)):
        raise ValueError('Invalid pixel coordinate array')
    if np.any(p<0) or np.any(p[:,0]>=w) or np.any(p[:,1]>=h): raise ValueError('Coordinate outside PFD')
    return p.astype(np.int32)

def samples(p,q):
    n=max(2,int(math.ceil(math.dist(p,q)*3))+1)
    return np.rint(np.linspace(p,q,n)).astype(np.int32)

def ray_hits(e,ray):
    x,y,x2,y2=e['box']; px,py=ray.T
    valid=np.flatnonzero((px>=x)&(px<=x2)&(py>=y)&(py<=y2))
    return valid[e['mask'][py[valid]-y,px[valid]-x]!=0]

def outward_directions(p,paths,length):

    result=[]; p=np.asarray(p,float)
    for path in paths:
        for a in (path,path[::-1]):
            if len(a)<2 or not np.array_equal(a[0],p): continue
            distances=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(a.astype(float),axis=0),axis=1))]
            j=min(len(a)-1,int(np.searchsorted(distances,length)))
            v=p-a[j]; norm=np.linalg.norm(v)
            if norm>=2: result.append(v/norm)
    return result

def nearest_pixel(e,pixels,radius):
    x,y,x2,y2=e['box']; r=math.ceil(radius)
    a=pixels[(pixels[:,0]>=x-r)&(pixels[:,0]<=x2+r)&(pixels[:,1]>=y-r)&(pixels[:,1]<=y2+r)]
    if not len(a): return None

    m=np.pad(e['mask'],r,constant_values=0)
    dist=cv2.distanceTransform((m==0).astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)

    ay=a[:,1]-y+r; ax=a[:,0]-x+r
    k=int(np.argmin(dist[ay,ax])); p=a[k]
    if dist[ay[k],ax[k]]>radius+1: return None
    xx0=max(0,int(p[0])-x-r); yy0=max(0,int(p[1])-y-r)
    xx1=min(e['mask'].shape[1],int(p[0])-x+r+1); yy1=min(e['mask'].shape[0],int(p[1])-y+r+1)
    yy,xx=np.where(e['mask'][yy0:yy1,xx0:xx1]>0)
    if not len(xx): return None
    b=np.column_stack((xx+xx0+x,yy+yy0+y)); dd=np.linalg.norm(b-p,axis=1); k=int(np.argmin(dd))
    return (p,b[k],float(dd[k])) if dd[k]<=radius else None

def contact_rows(clusters,pixel_arrays,equipment,union,w,h,links,contact_gap,review_gap):
    scale=w/REFERENCE_WIDTH; rows=[]
    short=max(1.5,contact_gap*scale); long=max(short,review_gap*scale)
    ambiguity=max(1.,AMBIGUITY_GAP*scale)

    consumed=defaultdict(list)
    for e in links:
        if e['decision']!='joined': continue
        p,q=coords([e['point_a'],e['point_b']],w,h); ray=samples(p,q)
        if e['cluster_a']!=e['cluster_b']: raise ValueError('Joined link has inconsistent cluster IDs')
        if np.any(union[ray[:,1],ray[:,0]]):
            raise ValueError('An inferred streamline link crosses equipment. Rerun Streamline_Detection with the matching equipment mask.')
        consumed[e['cluster_a']].append(p);consumed[e['cluster_b']].append(q)

    owners=np.zeros((h,w),np.int32)
    for idx,c in enumerate(clusters,1):
        pix=pixel_arrays[c['cluster_id']]; xx,yy=pix.T
        if np.any(union[yy,xx]): raise ValueError('Stream pixels overlap removed equipment; rerun streamline detector.')
        if len(np.unique(pix,axis=0))!=len(pix) or np.any(owners[yy,xx]): raise ValueError('Duplicate stream pixels')
        owners[yy,xx]=idx
    def record(cid,eid,p,q,decision,reason,distance):
        d=equipment[eid]['data']; source=d.get('source','')
        if source.lower()=='controller' and decision=='accepted_geometry': decision,reason='review','instrument_not_process_equipment'
        rows.append(dict(stream_id=cid,equipment_id=eid,element_type=d.get('type',''),tag=d.get('tag',''),
                         endpoint_x=int(p[0]),endpoint_y=int(p[1]),contact_x=int(q[0]),contact_y=int(q[1]),
                         distance_px=round(float(distance),3),status=decision,reason=reason))
    for idx,c in enumerate(clusters,1):
        cid=c['cluster_id']; paths=[coords(s['points'],w,h) for s in c['segments']]
        seen=set()
        for p in coords(c.get('terminal_endpoints',c['endpoints']),w,h):
            if any(np.array_equal(p,a) for a in consumed[cid]): continue
            dirs=outward_directions(p,paths,max(3.,TANGENT_LENGTH*scale))
            hits={}
            for v in dirs:
                ray=samples(p,p+v*long)
                ray=ray[(ray[:,0]>=0)&(ray[:,0]<w)&(ray[:,1]>=0)&(ray[:,1]<h)]
                if not len(ray): continue
                blocked=np.flatnonzero((owners[ray[:,1],ray[:,0]]!=0)&(owners[ray[:,1],ray[:,0]]!=idx))
                stop=int(blocked[0]) if len(blocked) else len(ray)
                for eid,e in equipment.items():
                    a=ray_hits(e,ray[:stop])
                    if len(a):
                        q=ray[a[0]]; d=math.dist(p,q)
                        if d<=long+.75 and (eid not in hits or d<hits[eid][0]): hits[eid]=(d,q)
            ranked=sorted(hits.items(),key=lambda t:t[1][0])
            if not ranked: continue
            dmin=ranked[0][1][0]
            competing=[(eid,dq) for eid,dq in ranked if dq[0]<=dmin+ambiguity]
            for eid,(distance,q) in competing:
                if len(competing)>1: status,why='review','ambiguous_equipment_at_endpoint'
                elif distance<=short+.001: status,why='accepted_geometry','outward_endpoint_hits_removal_boundary'
                else: status,why='review','long_endpoint_extension'
                record(cid,eid,p,q,status,why,distance);seen.add(eid)

        for eid,e in equipment.items():
            if eid in seen: continue
            near=nearest_pixel(e,pixel_arrays[cid],long)
            if near is not None:
                p,q,d=near;record(cid,eid,p,q,'review','nearby_pixel_without_verified_endpoint',d)
    return rows

def validate_pair(inv_path, stream_path, inv, streams, clean, union, allow_partial):
    h,w=clean.shape[:2]
    for d in (inv,streams):
        if d.get('coordinate_system')!=COORD_SYSTEM or d.get('image_size')!=[w,h]: raise ValueError('Coordinate system or image dimensions disagree')

    matches=[]
    for name in ('03_PFD_without_elements.png','06_PFD_without_elements_and_signals.png','page0061.png'):
        p=inv_path.parent/name
        if p.is_file() and np.array_equal(read_image(p),clean): matches.append(name)
    if not matches: raise ValueError('No exact matching cleaned PFD in equipment run. Select matching files from the same run.')
    if np.any(clean[union>0]<245): raise ValueError('Equipment mask is not white in cleaned PFD')
    p=inv_path.parent/'02_equipment_removal_mask.png'
    if p.is_file():
        im=read_image(p)
        if not np.array_equal(im,np.repeat(union[:,:,None],3,axis=2)): raise ValueError('Inventory and removal mask disagree')
    protected=stream_path.parent/'12_protected_equipment_mask.png'
    if streams.get('settings',{}).get('equipment_protection_available',False) and not protected.is_file(): raise ValueError('Missing saved streamline protection mask.')
    if protected.is_file() and not np.array_equal(read_image(protected),np.repeat(union[:,:,None],3,axis=2)):
        raise ValueError('Streamline detector used a different equipment mask')
    warnings=[]
    summary=inv_path.parent/'run_summary.json'
    if summary.is_file() and read_json(summary).get('status')!='ALL_STAGES_COMPLETED': warnings.append('Equipment detector run reported partial completion.')
    if not summary.is_file(): warnings.append('Equipment completion report unavailable.')
    if inv.get('manual_demo') or inv.get('not_complete_equipment_inventory'): warnings.append('Manual/partial equipment inventory: not an automatic full-PFD verification.')
    if not streams.get('settings',{}).get('equipment_protection_available',False): warnings.append('Streamline run was not equipment-protected; rerun for complete gap clustering.')
    if warnings and not allow_partial: raise ValueError(' '.join(warnings)+' Use --allow-partial to inspect provisional results.')
    return warnings

BOX_THICKNESS = 5
SAVE_INDIVIDUAL_FAMILY_IMAGES = True

def base_image(inv_path, clean, union, explicit=None):

    path = Path(explicit) if explicit else inv_path.parent/'01_original_PFD.png'
    if not path.is_file():
        raise FileNotFoundError('Original PFD missing. Supply --base-image with the exact pre-removal image.')
    base = read_image(path)
    if base.shape != clean.shape:
        raise ValueError('Base image dimensions differ from the cleaned image')
    canonical = inv_path.parent/'01_original_PFD.png'
    if canonical.is_file() and not np.array_equal(base,read_image(canonical)):
        raise ValueError('Selected base is not the saved original PFD')
    test = base.copy(); test[union>0] = 255
    if not np.array_equal(test,clean):
        sp = inv_path.parent/'05_observed_signal_mask.png'
        if not sp.is_file(): raise ValueError('Base cannot reproduce the cleaned PFD; signal mask missing or wrong image')
        signal=read_image(sp)
        if signal.shape!=base.shape or not np.all((signal==0)|(signal==255)) or not np.array_equal(signal[:,:,0],signal[:,:,1]) or not np.array_equal(signal[:,:,0],signal[:,:,2]):
            raise ValueError('Invalid signal mask')
        test[signal[:,:,0]>0]=255
        if not np.array_equal(test,clean): raise ValueError('Base and cleaned PFD are not registered to the same run')
    return base,path

def family_data(equipment,clusters,contacts,warnings,w,h):

    colors={c['cluster_id']:list(c['color_rgb']) for c in clusters}
    memberships=defaultdict(set); by_stream=defaultdict(set)
    for r in contacts:
        if r['status']=='accepted_geometry':
            s,e=r['stream_id'],r['equipment_id']; memberships[e].add(s);by_stream[s].add(e)
    elements={}
    for eid, e in equipment.items():
        d=e['data']; ids=sorted(memberships[eid]); box=list(e['box'])
        elements[eid]=dict(equipment_id=eid,tag=d.get('tag',''),type=d.get('type',''),source=d.get('source',''),
            bbox=box,mask_bbox=box,detected_bbox=d.get('detected_bbox',d.get('bbox')),
            mask_shapes=d['mask_shapes'],center=d.get('center'),family_ids=ids,
            status='multiple_families' if len(ids)>1 else 'one_family' if ids else 'unassigned')
    families={}
    for s in colors:
        ids=sorted(by_stream[s]);
        families[s]=dict(family_id=s,stream_id=s,color_rgb=colors[s],equipment_count=len(ids),equipment_ids=ids,
            elements=[{k:elements[e][k] for k in ('equipment_id','tag','type','bbox','detected_bbox')} for e in ids],
            status='shared_stream' if len(ids)>=2 else 'single_equipment' if ids else 'no_equipment')
    pairs=defaultdict(list)
    for s,f in families.items():
        for a,b in combinations(f['equipment_ids'],2): pairs[a,b].append(s)
    return dict(image_size=[w,h],coordinate_system=COORD_SYSTEM,flow_direction='unknown',
        family_definition='One family per streamline cluster; equipment can belong to several families. No transitive merging.',
        warnings=warnings,families=families,elements=elements,
        stream_to_equipment={s:f['equipment_ids'] for s,f in families.items()},
        equipment_to_streams={e:d['family_ids'] for e,d in elements.items()},
        shared_stream_pairs=[dict(element_a=a,element_b=b,family_ids=ids) for (a,b),ids in sorted(pairs.items())],contacts=contacts)

def color_bgr(rgb):
    if len(rgb)!=3 or any(not isinstance(v,int) or v<0 or v>255 for v in rgb): raise ValueError('Invalid stream color')
    return tuple(rgb[::-1])

def label(im,text,x,y,scale,color):

    (tw,th),bl=cv2.getTextSize(text,cv2.FONT_HERSHEY_SIMPLEX,scale,1)
    x=max(0,min(x,im.shape[1]-tw-2)); y=max(th+2,min(y,im.shape[0]-bl-2))
    cv2.putText(im,text,(x,y),0,scale,(255,255,255),3,cv2.LINE_AA)
    cv2.putText(im,text,(x,y),0,scale,color,1,cv2.LINE_AA)

def segmented_box(im,box,colors,thick):

    x,y,x2,y2=box; dx=x2-x;dy=y2-y; total=2*(dx+dy)
    if total==0: return
    corners=[0,dx,dx+dy,2*dx+dy,total]
    def at(t):
        if t<=dx:return (round(x+t),y)
        if t<=dx+dy:return (x2,round(y+t-dx))
        if t<=2*dx+dy:return (round(x2-(t-dx-dy)),y2)
        return (x,round(y2-(t-2*dx-dy)))
    for i,c in enumerate(colors):
        a=total*i/len(colors);b=total*(i+1)/len(colors)
        steps=[a]+[v for v in corners if a<v<b]+[b]
        for p,q in zip(steps,steps[1:]):cv2.line(im,at(p),at(q),c,thick,cv2.LINE_8)

def family_images(out,base,result,pixels,thickness,individual):
    families=result['families']; elements=result['elements']; scale=base.shape[1]/REFERENCE_WIDTH
    thick=max(2,round(thickness*scale)); font=max(.35,.48*scale)
    boxes=base.copy(); both=base.copy(); review=base.copy()
    for sid,f in families.items():
        p=pixels[sid]; both[p[:,1],p[:,0]]=color_bgr(f['color_rgb'])
    for eid,e in elements.items():
        ids=e['family_ids']; box=e['bbox'];x,y=box[:2]
        colors=[color_bgr(families[s]['color_rgb']) for s in ids] or [(145,145,145)]
        text=eid+' '+('/'.join(ids) if ids else 'unassigned')
        for im in (boxes,both,review):
            segmented_box(im,box,colors,thick);label(im,text,x,y-5,font,(35,35,35))
    for r in result['contacts']:
        p=(r['endpoint_x'],r['endpoint_y']);q=(r['contact_x'],r['contact_y'])
        col=color_bgr(families[r['stream_id']]['color_rgb']) if r['status']=='accepted_geometry' else (0,140,255)
        cv2.line(review,p,q,col,2);cv2.circle(review,q,max(3,round(4*scale)),col,2)
    write_png(out/'01_equipment_families.png',boxes)
    write_png(out/'02_equipment_families_and_streamlines.png',both)
    write_png(out/'03_contacts_review.png',review)
    if individual:
        dest=out/'Individual_Families';dest.mkdir()
        for sid,f in families.items():
            if not f['equipment_ids']:continue

            if not sid.isalnum(): raise ValueError('Unsafe stream ID')
            im=base.copy();col=color_bgr(f['color_rgb']);p=pixels[sid]
            im[p[:,1],p[:,0]]=col
            for eid in f['equipment_ids']:
                e=elements[eid];x,y=e['bbox'][:2];segmented_box(im,e['bbox'],[col],thick)
                label(im,eid+' '+sid,x,y-5,font,col)
            write_png(dest/(sid+'.png'),im)

def export_families(out,result):
    dump(out/'equipment_families.json',result)
    families=result['families']; elements=result['elements']; rows=[]
    for s,f in families.items():
        for e in f['elements']:
            rows.append(dict(family_id=s,stream_id=s,color_rgb=json.dumps(f['color_rgb']),
                equipment_id=e['equipment_id'],tag=e['tag'],type=e['type'],
                **dict(zip(('x1','y1','x2','y2'),e['bbox']))))
    write_csv(out/'family_memberships.csv',['family_id','stream_id','color_rgb','equipment_id','tag','type','x1','y1','x2','y2'],rows)
    write_csv(out/'streamline_families.csv',['family_id','stream_id','color_rgb','equipment_count','equipment_ids','equipment_tags','status'],
        [{**f,'color_rgb':json.dumps(f['color_rgb']),'equipment_ids':';'.join(f['equipment_ids']),
          'equipment_tags':';'.join(e['tag'] for e in f['elements']),'status':f['status']} for f in families.values()])
    write_csv(out/'equipment_family_index.csv',['equipment_id','tag','type','source','x1','y1','x2','y2','family_count','family_ids','status'],
        [{**e,**dict(zip(('x1','y1','x2','y2'),e['bbox'])),'family_count':len(e['family_ids']),'family_ids':';'.join(e['family_ids'])} for e in elements.values()])
    write_csv(out/'shared_stream_equipment_pairs.csv',['element_a','element_b','family_ids'],
        [{**p,'family_ids':';'.join(p['family_ids'])} for p in result['shared_stream_pairs']])
    write_csv(out/'contact_points.csv',['stream_id','equipment_id','element_type','tag','endpoint_x','endpoint_y','contact_x','contact_y','distance_px','status','reason'],result['contacts'])

def run(inv_path,stream_path,out,base_path=None,contact_gap=CONTACT_GAP,review_gap=REVIEW_GAP,allow_partial=False,thickness=BOX_THICKNESS,individual=True):
    inv_path,stream_path,out=map(Path,(inv_path,stream_path,out))
    inv,streams=read_json(inv_path),read_json(stream_path)
    clean=read_image(stream_path.parent/'01_input_PFD.png');h,w=clean.shape[:2]
    equipment,union=prepare_equipment(inv,w,h)
    warnings=validate_pair(inv_path,stream_path,inv,streams,clean,union,allow_partial)
    base,base_path=base_image(inv_path,clean,union,base_path)
    if inv.get('bbox_semantics')=='expanded_removal_bounds_inclusive':
        for eid,e in equipment.items():
            if list(e['box'])!=e['data']['bbox'] or list(e['box'])!=e['data']['mask_bbox']:
                raise ValueError('Expanded bounding box differs from removal mask for '+eid)
    clusters=streams['clusters'];ids=[c['cluster_id'] for c in clusters]
    if len(set(ids))!=len(ids) or set(ids)&set(equipment): raise ValueError('Duplicate graph IDs')
    for c in clusters: color_bgr(c['color_rgb'])
    with np.load(str(stream_path.parent/'streamline_pixels.npz'),allow_pickle=False) as data:
        pixel_arrays={c['cluster_id']:coords(data[c['pixels_npz_key']],w,h) for c in clusters}
    observed=np.zeros((h,w),np.uint8)
    for c in clusters:
        p=pixel_arrays[c['cluster_id']]
        if len(p)!=c['pixel_count'] or not len(p): raise ValueError('Pixel count mismatch')
        observed[p[:,1],p[:,0]]=255
    if not np.array_equal(read_image(stream_path.parent/'02_streamline_mask.png'),np.repeat(observed[:,:,None],3,axis=2)):
        raise ValueError('Streamline mask and coordinate export disagree')
    rows=contact_rows(clusters,pixel_arrays,equipment,union,w,h,streams.get('connections',[]),contact_gap,review_gap)
    result=family_data(equipment,clusters,rows,warnings,w,h)
    result.update(equipment_inventory=str(inv_path.resolve()),streamline_inventory=str(stream_path.resolve()),base_image=str(base_path.resolve()),
                  padding_px=inv['padding_px'],contact_gap_at_2048=contact_gap,review_gap_at_2048=review_gap)
    out.mkdir(parents=True,exist_ok=False)
    export_families(out,result);family_images(out,base,result,pixel_arrays,thickness,individual)
    summary=dict(families=len(clusters),shared_families=sum(f['equipment_count']>=2 for f in result['families'].values()),
        memberships=sum(len(e['family_ids']) for e in result['elements'].values()),
        equipment=len(equipment),multi_family_equipment=sum(len(e['family_ids'])>1 for e in result['elements'].values()),
        unassigned_equipment=sum(not e['family_ids'] for e in result['elements'].values()),
        accepted_contacts=sum(r['status']=='accepted_geometry' for r in rows),review_contacts=sum(r['status']=='review' for r in rows),warnings=warnings)
    dump(out/'family_summary.json',summary)
    for s,f in result['families'].items():
        if f['equipment_ids']:print(s,':',', '.join(e['equipment_id']+' '+e['tag'] for e in f['elements']))
    print(json.dumps(summary,indent=2));print('RESULTS:',out)
    return result

def choose(title,name):
    from tkinter import Tk,filedialog
    root=Tk();root.withdraw()
    try: p=filedialog.askopenfilename(title=title,initialdir=str(INPUT_FOLDER if INPUT_FOLDER.is_dir() else Path.home()),filetypes=[(name,name),('JSON files','*.json')])
    finally:root.destroy()
    if not p:raise SystemExit('Selection cancelled')
    return Path(p)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--equipment-json',type=Path);p.add_argument('--streamline-json',type=Path);p.add_argument('--output',type=Path)
    p.add_argument('--base-image',type=Path,help='Optional exact original PFD; defaults to saved 01_original_PFD.png')
    p.add_argument('--contact-gap',type=float,default=CONTACT_GAP);p.add_argument('--review-gap',type=float,default=REVIEW_GAP)
    p.add_argument('--box-thickness',type=int,default=BOX_THICKNESS)
    p.add_argument('--no-individual-images',action='store_true')
    p.add_argument('--allow-partial',action='store_true',help='Allow provisional families when upstream metadata reports incomplete detection; image/mask checks remain mandatory.')
    a=p.parse_args()
    if not (math.isfinite(a.contact_gap) and math.isfinite(a.review_gap) and 0<a.contact_gap<=a.review_gap and a.box_thickness>=1):p.error('Invalid gaps or thickness')
    inv=a.equipment_json or choose('Select enlarged equipment inventory','all_detected_elements.json')
    stream=a.streamline_json or choose('Select REV11 streamline clusters','streamline_clusters.json')
    root=OUTPUT_FOLDER if INPUT_FOLDER.is_dir() else stream.parent/'Equipment_Family_Results'
    out=a.output or root/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    run(inv,stream,out,a.base_image,a.contact_gap,a.review_gap,a.allow_partial,a.box_thickness,SAVE_INDIVIDUAL_FAMILY_IMAGES and not a.no_individual_images)

if __name__=='__main__':main()
