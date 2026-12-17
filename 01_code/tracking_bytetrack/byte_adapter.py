"""Class-separated official ByteTrack. No features, masks, or GT enter association."""
import hashlib
import importlib
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace
import numpy as np

HERE=Path(__file__).resolve().parent

def load_bytetrack():
    pin=json.loads((HERE/'BYTETRACK_PIN.json').read_text(encoding='utf8'))
    root=HERE/'ByteTrack'
    for name,expected in pin['files'].items():
        if hashlib.sha256((root/name).read_bytes()).hexdigest()!=expected:
            raise ValueError('Official ByteTrack source changed: '+name)
    # Load only the official tracker package; YOLOX detector and training utilities are not used.
    if 'yolox' not in sys.modules:
        module=types.ModuleType('yolox');module.__path__=[str(root/'yolox')];sys.modules['yolox']=module
    elif Path(sys.modules['yolox'].__path__[0]).resolve()!=(root/'yolox').resolve():
        raise RuntimeError('A different yolox package is already imported')
    if 'float' not in np.__dict__:np.float=float
    tracker=importlib.import_module('yolox.tracker.byte_tracker')
    return tracker,pin

class ByteTrackBoxes:
    def __init__(self,fps=10.0,track_thresh=.5,match_thresh=.8,track_buffer=30):
        module,pin=load_bytetrack();module.BaseTrack._count=0
        args=SimpleNamespace(track_thresh=float(track_thresh),match_thresh=float(match_thresh),track_buffer=int(track_buffer),mot20=False)
        self.trackers={c:module.BYTETracker(args,frame_rate=float(fps)) for c in [0,2]}
        self.frame=0
        self.protocol=dict(name='ByteTrack',repository=pin['repository'],commit=pin['commit'],classes_COCO=[0,2],independent_tracker_per_class=True,track_thresh=track_thresh,low_thresh=.1,new_track_thresh=track_thresh+.1,match_thresh=match_thresh,second_stage_cost_threshold=.5,track_buffer=track_buffer,effective_lost_frames=int(fps/30*track_buffer),fps=fps,mot20=False,GT_used_at_inference=False,embedding_model_used=False,segmentation_model_used=False,reset_each_sequence_and_codec_point=True)

    def update(self,boxes,scores,classes,image_shape):
        boxes=np.asarray(boxes,dtype=np.float64).reshape(-1,4);scores=np.asarray(scores,dtype=np.float64).reshape(-1);classes=np.asarray(classes,dtype=np.int64).reshape(-1)
        if len(boxes)!=len(scores) or len(scores)!=len(classes):raise ValueError('Detection array lengths differ')
        if not np.isfinite(boxes).all() or not np.isfinite(scores).all():raise ValueError('Non-finite detections')
        if np.any((scores<0)|(scores>1)) or np.any(boxes[:,2:]<=boxes[:,:2]):raise ValueError('Invalid confidence or box geometry')
        height,width=map(int,image_shape);self.frame+=1;result=[]
        for cls,tracker in self.trackers.items():
            keep=classes==cls;detections=np.column_stack([boxes[keep],scores[keep]])
            tracks=tracker.update(detections.copy(),(height,width),(height,width))
            for track in tracks:
                if track.frame_id!=self.frame:raise AssertionError('Lost/predicted-only track was emitted')
                b=np.asarray(track.tlbr,float);b[[0,2]]=np.clip(b[[0,2]],0,width);b[[1,3]]=np.clip(b[[1,3]],0,height)
                if b[2]<=b[0] or b[3]<=b[1]:continue
                result.append(dict(id=int(track.track_id),class_id=cls,box=b.tolist(),score=float(track.score)))
        result.sort(key=lambda r:(r['class_id'],r['id']))
        if len({r['id'] for r in result})!=len(result):raise AssertionError('IDs collide between classes')
        return result

def self_check():
    tracker=ByteTrackBoxes();shape=(100,200)
    a=tracker.update([[20,20,40,60]],[.95],[0],shape);assert len(a)==1;identity=a[0]['id']
    b=tracker.update([[21,20,41,60]],[.30],[0],shape);assert len(b)==1 and b[0]['id']==identity,'Low-score second-stage association failed'
    assert tracker.update([],[],[],shape)==[],'Lost-only tracks should not be output'
    c=tracker.update([[22,20,42,60]],[.95],[0],shape);assert len(c)==1 and c[0]['id']==identity,'Reactivation changed ID'
    separate=ByteTrackBoxes();d=separate.update([[20,20,40,60],[20,20,40,60]],[.95,.95],[0,2],shape);assert len(d)==2 and len({r['id'] for r in d})==2,'Class IDs are not separated'
    for _ in range(14):separate.update([],[],[],shape)
    d=separate.update([[20,20,40,60]],[.95],[0],shape);d=separate.update([[20,20,40,60]],[.95],[0],shape);assert d and d[0]['id']>2,'Expired ID was reused'
    print('BYTETRACK_SELF_CHECK_PASS',flush=True)

if __name__=='__main__':self_check()
