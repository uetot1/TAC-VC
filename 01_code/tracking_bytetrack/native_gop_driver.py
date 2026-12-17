"""Checkpoint complete native GOPs; assemble one full container, then decode it fresh."""
from pathlib import Path
import copy,json,subprocess,sys,time
import full_native as native
def phase(cfg,path,model,rate,operation):
 folder=Path(cfg['output'])/'cases'/f's0_{model}_r{rate}_repeat0';folder.mkdir(parents=True,exist_ok=True);target=folder/(operation+'.json')
 if target.exists():return folder
 log=folder/(operation+'.log')
 if log.exists():raise RuntimeError('Retained unresolved phase; inspect terminal receipt before any new attempt: '+str(log))
 with log.open('x',encoding='utf-8') as f:subprocess.run([sys.executable,str(Path(native.__file__).resolve()),'case','--config',str(path),'--model',model,'--sequence-index','0','--rate-index',str(rate),'--repeat','0','--operation',operation],stdout=f,stderr=subprocess.STDOUT,check=True)
 return folder
def encode_decode(cfg,config_path,model,rate):
 seq=cfg['sequences'][0];n=cfg['protocol']['frames'];folder=Path(cfg['output'])/'cases'/f's0_{model}_r{rate}_repeat0';folder.mkdir(parents=True,exist_ok=True)
 if(folder/'verified.json').exists():native.verify_case(folder,cfg);return folder
 gops=[];all_rows=[];packets=[];backend=None
 for start in range(0,n,32):
  count=min(32,n-start);assert count>=2,'This locked128/209frame scope has no single-I final GOP'
  chunk=copy.deepcopy(cfg);chunk['protocol']['frames']=count;chunk['sequences'][0]['frame_paths']=seq['frame_paths'][start:start+count];chunk['output']=str(folder/'gops'/f'g{start:06d}'/'native');chunk['study_scope']='NATIVE_GOP_SEGMENT';chunk['global_frame_start']=start;chunk['full_config_sha256']=native.digest(cfg)
  cp=folder/'gops'/f'g{start:06d}'/'config.json'
  if cp.exists():assert json.loads(cp.read_text(encoding='utf-8'))==chunk
  else:native.save(cp,chunk)
  native.validate_config(chunk)
  for op in ['encode','decode']:cf=phase(chunk,cp,model,rate,op)
  enc,dec=native.verify_case(cf,chunk);assert enc['identity']['frames']==count
  raw=native.read_packets(cf/'stream.ctb',{k:v for k,v in enc['identity'].items() if k!='repeat'})
  for i,(packet,row) in enumerate(zip(raw,enc['rows'])):
   assert packet['kind']==('I' if i==0 else 'P');packet['index']=start+i;packets.append(packet);row={**row,'index':start+i};all_rows.append(row)
  if backend is None:backend=enc['backend']
  else:assert backend==enc['backend']
  gops.append({'start':start,'frames':count,'path':str(cf),'stream_sha256':enc['stream_sha256'],'source_paths_sha256':enc['identity']['input_paths_sha256'],'checkpoint_sha256':enc['identity']['checkpoint_sha256'],'fresh_gop_decode':True})
  native.save(folder/'gop_progress.json',{'scope':'Exactly true-intra GOP boundaries; no mid-GOP restart or old64frame concatenation','completed':gops,'full_frames':n,'full_complete':start+count==n})
 assert len(all_rows)==len(packets)==n
 if not(folder/'encode.json').exists():
  stream=folder/'stream.ctb'
  if stream.exists():raise RuntimeError('Partial assembled container retained; cannot overwrite it')
  torch=native.setup(cfg);env=native.environment(torch,cfg)
  identity={'config_sha256':native.digest(cfg),'model':model,'sequence':seq['name'],'sequence_index':0,'rate_index':rate,'repeat':0,'checkpoint_sha256':{k:v['sha256'] for k,v in native.checkpoint_identity(cfg,model,rate).items()},'frames':n,'gop':32,'width':seq['width'],'height':seq['height'],'fps':seq['fps'],'input_paths_sha256':native.digest(seq['frame_paths'])}
  with stream.open('xb') as f:
   f.write(native.MAGIC);native.write_json_block(f,{k:v for k,v in identity.items() if k!='repeat'})
   for packet in packets:native.write_packet(f,packet)
  native.read_packets(stream,{k:v for k,v in identity.items() if k!='repeat'})
  native.save(folder/'encode.json',{'status':'COMPLETE','operation':'encode','identity':identity,'environment':env,'environment_sha256':native.digest(env),'backend':backend,'rows':all_rows,'seconds':sum(r['seconds'] for r in all_rows),'actual_container_bits':stream.stat().st_size*8,'stream_sha256':native.sha(stream),'gop_checkpoints':gops,'encoding_driver':'independent true-I GOPs, full native packets assembled before fresh all-frame decode','codec_classes_changed':False,'task_metrics_measured':False})
 # This second decoder checks every global frame and each full-container GOP transition.
 phase(cfg,config_path,model,rate,'decode');enc,dec=native.verify_case(folder,cfg)
 native.save(folder/'verified.json',{'status':'PASS','identity':enc['identity'],'stream_sha256':enc['stream_sha256'],'full_fresh_decode_all_frames':True,'GOP_starts':[g['start'] for g in gops]})
 return folder
