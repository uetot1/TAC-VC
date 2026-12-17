"""Validate a completed CPU VTM encode before the existing GPU task evaluator uses it."""
import hashlib
import json
import math
import re
import shutil
from pathlib import Path


def sha256(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(2**20),b''):digest.update(chunk)
    return digest.hexdigest()


def restore(manifest_path,sequence,qp,input_yuv,config,version,destination):
    manifest_path=Path(manifest_path)
    state=json.loads(manifest_path.read_text())
    expected={'phase':'encoding_complete','sequence':sequence.name,'qp':qp,
              'frames':sequence.frame_count,'width':sequence.width,'height':sequence.height}
    for name,value in expected.items():
        if state.get(name)!=value:raise ValueError(f'Cached VTM {name} differs from the evaluation')
    if not math.isclose(state['fps'],sequence.fps):raise ValueError('Cached VTM fps differs')
    if version!='VTM-17.0 '+state['vtm_commit']:raise ValueError('Cached VTM revision differs')
    for path,field in ((input_yuv,'input_sha256'),(config,'config_sha256')):
        if sha256(path)!=state[field]:raise ValueError(f'Cached VTM {field} differs')
    source=manifest_path.parent/'stream.bin'
    if sha256(source)!=state['bitstream_sha256'] or source.stat().st_size*8!=state['actual_bits']:
        raise ValueError('Cached VTM bitstream bytes differ')
    seconds=state['active_encode_seconds'];overhead=state['checkpoint_seconds']
    if not all(isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v) for v in (seconds,overhead)) or seconds<=0 or overhead<0:
        raise ValueError('Invalid cached VTM encoding time')
    if type(state.get('sessions')) is not int or state['sessions']<1:
        raise ValueError('Invalid cached VTM session count')
    if not re.fullmatch('[0-9a-f]{64}',state.get('reconstruction_sha256','')):
        raise ValueError('Missing cached VTM reconstruction hash')
    destination=Path(destination);destination.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(source,destination)
    return {'encode_seconds':seconds,'encode_timing_source':'sum of active CPU encode sessions; excludes pause and checkpoint',
            'encode_checkpoint_seconds':overhead,'encode_sessions':state['sessions'],
            'source_bitstream_sha256':state['bitstream_sha256'],
            'source_reconstruction_sha256':state['reconstruction_sha256']}


def verify_reconstruction(cached,decoded_yuv):
    digest=sha256(decoded_yuv)
    if digest!=cached['source_reconstruction_sha256']:
        raise ValueError('Decoded cached VTM differs from the verified CPU reconstruction')
    return digest
