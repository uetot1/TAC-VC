"""Independent tracking inference: its own frozen YOLOv5s instance + ByteTrack."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
import numpy as np
from PIL import Image
from byte_adapter import ByteTrackBoxes

PROJECT = Path(__file__).resolve().parents[2]

DETECTOR_SHA='8b3b748c1e592ddd8868022e8732fde20025197328490623cc16c6f24d0782ee'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):Path(p).write_text(json.dumps(v,indent=2,allow_nan=False),encoding='utf8')
def run(job_path,out):
    job = json.loads(Path(job_path).read_text(encoding='utf-8-sig'))
    allowed = {'project', 'detector_weights', 'sequence', 'codec', 'rate_index',
               'frames', 'width', 'height', 'fps', 'device'}
    unexpected = job.keys() - allowed
    if unexpected:
        raise ValueError(f'Unexpected tracking input fields: {sorted(unexpected)}')
    if 'project' in job and Path(job['project']).resolve() != PROJECT:
        raise ValueError(f'Remove the project field or set it to {PROJECT}')
    if not job['frames']:
        raise ValueError('Tracking requires at least one decoded frame')
    weight = Path(job['detector_weights'])
    if sha(weight) != DETECTOR_SHA:
        raise ValueError(f'Wrong YOLOv5s weights: {weight}')
    out.mkdir(parents=True, exist_ok=True)
    if (out/'COMPLETE.json').exists():
        raise RuntimeError('Tracking result already complete; use a new output directory')
    sys.path.insert(0, str(PROJECT))
    import torch
    from dcvc_rt.src.models.yolov5_extractor import load_yolov5
    torch.set_num_threads(2);torch.manual_seed(0);torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    device=torch.device(job.get('device','cuda:0'));model=load_yolov5('yolov5s',weights=str(weight)).to(device).eval()
    for parameter in model.parameters():parameter.requires_grad_(False)
    model.conf=.10;model.iou=.45;model.max_det=300
    first=np.asarray(Image.open(job['frames'][0]).convert('RGB'))
    with torch.inference_mode():
        for _ in range(3):model([first],size=640)
    tracker=ByteTrackBoxes(fps=job['fps']);audit=[];seconds=0.;track_count=0
    temporary=out/'tracks.jsonl.tmp'
    handles={cls:(out/('car.txt' if cls==2 else 'pedestrian.txt')).open('w',encoding='utf8') for cls in [0,2]}
    try:
        with temporary.open('w',encoding='utf8') as f,torch.inference_mode():
            for index,path in enumerate(job['frames']):
                with Image.open(path) as frame:
                    image = np.asarray(frame.convert('RGB'))
                if image.shape[:2] != (job['height'], job['width']):
                    raise ValueError(f'Decoded frame has unexpected geometry: {path}')
                if device.type=='cuda':torch.cuda.synchronize()
                start=time.perf_counter();rows=model([image],size=640).xyxy[0].detach().cpu().numpy();selected=rows[np.isin(rows[:,5],[0,2])];tracks=tracker.update(selected[:,:4],selected[:,4],selected[:,5],image.shape[:2])
                if device.type=='cuda':torch.cuda.synchronize()
                seconds+=time.perf_counter()-start;track_count+=len(tracks);digest=sha(path);audit.append(dict(frame=index,input_png_sha256=digest))
                f.write(json.dumps(dict(frame=index,input_png_sha256=digest,detections=selected.tolist(),tracks=tracks),allow_nan=False)+'\n')
                for t in tracks:
                    x0,y0,x1,y1=t['box'];handles[t['class_id']].write(f'{index+1},{t["id"]},{x0:.6f},{y0:.6f},{x1-x0:.6f},{y1-y0:.6f},{t["score"]:.8f},-1,-1,-1\n')
                if index%100==0:print('TRACK_FRAME',job['sequence'],job['codec'],job['rate_index'],index,len(job['frames']),flush=True)
    finally:
        for h in handles.values():h.close()
    temporary.replace(out/'tracks.jsonl');write(out/'INPUT_AUDIT.json',audit)
    write(out/'PROTOCOL.json',dict(tracker=tracker.protocol,detector='YOLOv5s',weights_sha256=sha(weight),input_size=640,detector_confidence=.10,nms_iou=.45,max_det=300,classes_COCO=[0,2],frames=len(job['frames']),geometry=[job['width'],job['height']],gpu=torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU',torch=torch.__version__,GT_used_at_inference=False,other_task_predictions_used=False,training_updates=0,source_sha256=sha(__file__)))
    write(out/'COMPLETE.json',dict(status='COMPLETE',frames=len(job['frames']),track_detections=track_count,task_seconds=seconds,task_FPS=len(job['frames'])/seconds,tracks_sha256=sha(out/'tracks.jsonl')))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--job',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();run(a.job,a.out)
