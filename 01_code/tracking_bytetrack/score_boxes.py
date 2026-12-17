"""TrackEval box metrics on human KITTI-MOTS-mask-derived GT boxes.

This is explicitly a box protocol, not official mask-IoU KITTI-MOTS HOTA.
Ground truth is read only after inference. Unmatched boxes mostly in ignore are excluded.
"""
import argparse
import hashlib
import importlib
import json
import sys
import types
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment

HERE=Path(__file__).resolve().parent
def jsonable(v):
    if isinstance(v,dict):return {k:jsonable(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)):return [jsonable(x) for x in v]
    if isinstance(v,np.ndarray):return v.tolist()
    if isinstance(v,np.generic):return v.item()
    return v
def load_metrics():
    root=HERE/'TrackEval';pin=json.loads((HERE/'TRACKEVAL_PIN.json').read_text())
    for name,digest in pin['files'].items():
        if hashlib.sha256((root/name).read_bytes()).hexdigest()!=digest:raise ValueError('TrackEval source changed: '+name)
    for name,value in [('float',float),('int',int),('bool',np.bool_)]:
        if name not in np.__dict__:setattr(np,name,value)
    if 'trackeval' not in sys.modules:
        module=types.ModuleType('trackeval');module.__path__=[str(root/'trackeval')];sys.modules['trackeval']=module
    elif Path(sys.modules['trackeval'].__path__[0]).resolve()!=(root/'trackeval').resolve():raise RuntimeError('Another TrackEval already loaded')
    # Import the three pinned metrics without the upstream dataset and CLI imports.
    hota = importlib.import_module('trackeval.metrics.hota').HOTA()
    identity = importlib.import_module('trackeval.metrics.identity').Identity({'PRINT_CONFIG': False})
    clear = importlib.import_module('trackeval.metrics.clear').CLEAR({'PRINT_CONFIG': False})
    return [hota, identity, clear], pin

def bbox_iou(a,b):
    a=np.asarray(a,float).reshape(-1,4);b=np.asarray(b,float).reshape(-1,4)
    inter=np.maximum(0,np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2])).prod(2)
    area=lambda v:np.maximum(0,v[:,2:]-v[:,:2]).prod(1)
    return inter/np.maximum(1e-12,area(a)[:,None]+area(b)[None,:]-inter)
def gt_frame(labels,cls):
    ids=[int(v) for v in np.unique(labels) if int(v)//1000==(1 if cls==2 else 2)];boxes=[]
    for identity in ids:
        y,x=np.nonzero(labels==identity);boxes.append([int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1)])
    return np.asarray(ids,dtype=int),np.asarray(boxes,float).reshape(-1,4)
def prepare(gt_paths,frames,cls,geometry=None):
    gt_ids=[];tracker_ids=[];similarities=[];ignored=0
    for index,(path,frame) in enumerate(zip(gt_paths,frames)):
        if frame['frame']!=index:raise ValueError('Frame order or count changed')
        with Image.open(path) as mask:
            labels = np.array(mask)
        if labels.ndim != 2 or (geometry is not None and labels.shape[::-1] != tuple(geometry)):
            raise ValueError(f'Expected a single-channel GT mask aligned to the decoded frame: {path}')
        gids,gb=gt_frame(labels,cls);tracks=[t for t in frame['tracks'] if t['class_id']==cls];tb=np.array([t['box'] for t in tracks],float).reshape(-1,4);tids=np.array([t['id'] for t in tracks],int)
        if len(set(tids.tolist()))!=len(tids):raise ValueError('Duplicate predicted identity in a frame')
        sim=bbox_iou(gb,tb);protected=set()
        # Preserve GT matches before excluding unmatched boxes inside the ignore region.
        if sim.size:
            a,b=linear_sum_assignment(-((sim>=.5)*(min(sim.shape)+1)+sim*(sim>=.5)));protected={int(j) for i,j in zip(a,b) if sim[i,j]>=.5}
        keep=[];ignore=labels==10000;h,w=labels.shape
        for j,box in enumerate(tb):
            x0,y0=np.maximum(0,np.floor(box[:2])).astype(int);x1,y1=np.minimum([w,h],np.ceil(box[2:])).astype(int)
            fraction=float(ignore[y0:y1,x0:x1].sum())/max(1,(x1-x0)*(y1-y0))
            if j not in protected and fraction>.5:ignored+=1
            else:keep.append(j)
        gt_ids.append(gids);tracker_ids.append(tids[keep]);similarities.append(sim[:,keep])
    allg=sorted({int(i) for a in gt_ids for i in a});allt=sorted({int(i) for a in tracker_ids for i in a});gm={v:i for i,v in enumerate(allg)};tm={v:i for i,v in enumerate(allt)}
    return dict(num_timesteps=len(frames),num_gt_dets=sum(map(len,gt_ids)),num_tracker_dets=sum(map(len,tracker_ids)),num_gt_ids=len(allg),num_tracker_ids=len(allt),gt_ids=[np.array([gm[int(i)] for i in a],int) for a in gt_ids],tracker_ids=[np.array([tm[int(i)] for i in a],int) for a in tracker_ids],similarity_scores=similarities),ignored
def summarize(native):
    return dict(HOTA=float(np.mean(native['HOTA']['HOTA'])),IDF1=float(native['Identity']['IDF1']),AssA=float(np.mean(native['HOTA']['AssA'])),DetA=float(np.mean(native['HOTA']['DetA'])),MOTA=float(native['CLEAR']['MOTA']),IDSW=int(native['CLEAR']['IDSW']),FN=int(native['CLEAR']['CLR_FN']),FP=int(native['CLEAR']['CLR_FP']))
def score(gt_paths,prediction_file,out,geometry=None):
    frames=[json.loads(l) for l in Path(prediction_file).read_text(encoding='utf8').splitlines() if l.strip()]
    if not frames or len(frames)!=len(gt_paths):raise ValueError('Incomplete sequence predictions')
    metrics,pin=load_metrics();native={};classes={};gt_hash=hashlib.sha256()
    for p in gt_paths:gt_hash.update(hashlib.sha256(Path(p).read_bytes()).digest())
    for cls,name in [(2,'car'),(0,'pedestrian')]:
        data,ignored=prepare(gt_paths,frames,cls,geometry);native[name]={m.get_name():m.eval_sequence(data) for m in metrics};classes[name]={**summarize(native[name]),'GT_detections':data['num_gt_dets'],'tracker_detections':data['num_tracker_dets'],'ignored_unmatched_boxes':ignored}
    combined={m.get_name():m.combine_classes_det_averaged({name:vals[m.get_name()] for name,vals in native.items()}) for m in metrics}
    result=dict(**summarize(combined),classes=classes,official_native=jsonable(dict(classes=native,combined=combined)),metric_protocol='BOX IoU on KITTI-MOTS human-mask-derived tight boxes; NOT mask-IoU MOTS results',hota_thresholds=[i/20 for i in range(1,20)],identity_iou_threshold=.5,clear_iou_threshold=.5,ignore_policy='Exclude unmatched predicted boxes with >50% integer-box-area overlap with human ignore mask; GT match protected at IoU>=0.5',scale='native fractions; multiply HOTA/IDF1/AssA/DetA by 100 for percent',frames=len(frames),GT_hash=gt_hash.hexdigest(),TrackEval_commit=pin['commit'],predictions_sha256=hashlib.sha256(Path(prediction_file).read_bytes()).hexdigest(),GT_used_at_inference=False)
    Path(out).write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8');return result

def self_check():
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp);paths=[];frames=[]
        for i in range(3):
            a=np.zeros((50,70),np.uint16);a[10:30,20:35]=1001;a[:10,:10]=10000;p=root/f'{i}.png';Image.fromarray(a).save(p);paths.append(str(p));frames.append(dict(frame=i,tracks=[dict(id=11,class_id=2,box=[20,10,35,30],score=.9),dict(id=99,class_id=2,box=[0,0,9,9],score=.9)]))
        pred=root/'tracks.jsonl';pred.write_text('\n'.join(json.dumps(f) for f in frames));perfect=score(paths,pred,root/'perfect.json');assert abs(perfect['HOTA']-1)<1e-8 and abs(perfect['IDF1']-1)<1e-8 and perfect['FP']==0,perfect
        frames[2]['tracks'][0]['id']=12;pred.write_text('\n'.join(json.dumps(f) for f in frames));switch=score(paths,pred,root/'switch.json');assert switch['IDF1']<1 and switch['IDSW']==1,switch
        print('BOX_METRICS_SELF_CHECK_PASS',flush=True)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-check', action='store_true')
    parser.add_argument('--inference', type=Path, help='Completed output directory of test_video.py track')
    parser.add_argument('--gt-list', type=Path, help='JSON list of KITTI-MOTS GT mask paths in frame order')
    parser.add_argument('--out', type=Path, help='Output metrics JSON')
    args = parser.parse_args()
    if args.self_check:
        self_check()
        return
    if None in (args.inference, args.gt_list, args.out):
        parser.error('Use --self-check or provide --inference, --gt-list and --out')
    prediction_file = args.inference / 'tracks.jsonl'
    complete = json.loads((args.inference / 'COMPLETE.json').read_text(encoding='utf8'))
    protocol = json.loads((args.inference / 'PROTOCOL.json').read_text(encoding='utf8'))
    digest = hashlib.sha256(prediction_file.read_bytes()).hexdigest()
    if complete['status'] != 'COMPLETE' or digest != complete['tracks_sha256']:
        raise ValueError('Incomplete or modified tracking output')
    paths = json.loads(args.gt_list.read_text(encoding='utf-8-sig'))
    if not isinstance(paths, list) or not all(isinstance(p, str) for p in paths):
        parser.error('--gt-list must contain a JSON list of mask paths')
    if len(paths) != complete['frames']:
        raise ValueError('GT and prediction frame counts differ')
    if args.out.exists():
        raise FileExistsError(f'Use a new metrics output path: {args.out}')
    gt_paths = [args.gt_list.parent / path for path in paths]
    result = score(gt_paths, prediction_file, args.out, geometry=protocol['geometry'])
    print(json.dumps({name: result[name] for name in ('HOTA', 'IDF1', 'AssA', 'DetA')}))


if __name__ == '__main__':
    main()
