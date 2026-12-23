"""Offline R003.9 projections for passage evidence. No mutation of the evaluated article or the short model."""
from pathlib import Path
import numpy as np, hashlib, json, time, sys
from passage_records import read_back, digest
from scope41 import ensure,scope
from capture43 import token
HERE=Path(__file__).resolve().parent
D=HERE/'passage34'
STORE=D/'transfer44'
NATURAL=('n024','n106','n114','n196','n210','n232')
def read(path):
    return json.loads(Path(path).read_text('utf-8-sig'))
def dump(path,value):
    text=json.dumps(value,ensure_ascii=False,allow_nan=False,indent=1)
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        ensure(read(path)==value,'stale_cache_'+path.name)
        return
    with path.open('x',encoding='utf-8') as fp:fp.write(text+'\n')
def sources(group,device='cuda'):
    if group in ('dev','contrast','natural','natural_all'):
        dataset='natural' if group.startswith('natural') else 'edited'
        m=read(D/'final40/config.json')
        root=D/('scope41/development' if group=='dev' else 'final40')
        path=D/(dataset+'.json')
        ensure(digest(path)==m['datasets'][dataset],'manifest')
        for ex in read(path):
            if group=='dev':
                if ex['kind']!='intact' or ex['group']!='train':continue
            elif ex['group']!='holdout' or (group=='natural' and ex['key'] not in NATURAL):continue
            src=root/(ex['key']+'.json');row=read(src)
            ensure(row['wave_sha256']==ex['sha'] and row['code']==m['versions'],'stale_record')
            yield ex['key'],D/ex['audio'],src,row
    elif group=='long':
        for name in ['intact','changed','trial']:
            path=D/'long42'/('expanded-'+device+'.json') if name=='trial' else D/'long40'/device/(name+'.json')
            wav=D/('long42' if name=='trial' else 'long35')/(name+'.wav')
            src=Path(read(path)['receipt'])
            yield 'long_'+name,wav,src,read_back(src)['measurement']
    else:raise ValueError('unknown_group')
def encoder(device):
    from article_engine34 import torch
    from score import Scorer
    class Features(Scorer):
        def project(self,z,zipx,word,alt):
            result=super().project(z,zipx,word,alt)
            g,w,o,ph,c,aux=result
            self.values=dict(pred=g.tolist(),word=w.tolist(),ordinal=o.tolist(),phones=ph.tolist(),wi=z['wi'].tolist(),
                   completion=float(c),cap=float(z['voice_cap']),aux=aux.tolist())
            return result
    return Features(device)
def samples(wav,row):
    from article_engine34 import load_file
    from line39 import clean
    signal,bad=load_file(wav,maximum=1200.)
    ensure(not bad and digest(wav)==row['wave_sha256'],'mismatched_waveform')
    if row.get('interference_check',{}).get('applied'):
        z=clean(signal,'insufficient_level_contrast')
        ensure(z and z[1]['filter']==row['interference_check']['filter'],'correction_mismatch')
        signal=z[0]
    return signal
class Reader:
    def __init__(self,device,root=None):
        self.api=None;self.device=device;self.root=root;self.count=0;self.total=0;self.buffer={}
    def capture(self,wav,row):
        scope(row)
        ensure(row['device']==self.device and row['acoustic_version']=='speakai-en-R003.9','device_or_model')
        x=samples(wav,row)
        rows={};diff=[]
        for g in row['segments']:
            if g['research_score'] is None:continue
            txt,lo,hi=token(g)
            ensure(0<=lo<min(hi,len(x)) and hi<=len(x)+1 and g['stop']-g['first']==len(txt.split()),'fragment_bounds')
            pcm=x[lo:hi]
            h=hashlib.sha256(pcm.tobytes()+b'\0'+txt.encode()+row['acoustic_inventory'].encode()+self.device.encode()).hexdigest()
            file=self.root/(h+'.json') if self.root else None
            if h in self.buffer:info=self.buffer[h]
            elif file and file.is_file():info=read(file)
            else:
                if self.api is None:self.api=encoder(self.device)
                self.api.values=None
                result=self.api.score_signal(pcm,txt,g['source_range_seconds'][0])
                ensure(result['research_score'] is not None and self.api.values is not None,'fragment_replay_failed')
                info=self.api.values|dict(short=result['research_score'],hash=h)
                self.count+=1
                if file:dump(file,info)
            self.buffer[h]=info;self.total+=1
            delta=abs(info['short']-g['research_score'])
            ensure(delta<=.010001 and info['hash']==h and len(info['word'])==g['stop']-g['first'],'short_projection_drift')
            diff.append(delta)
            rows[str(g['index'])]=info
        return rows,max(diff,default=0.)
def main(device,groups):
    from article_engine34 import torch
    a=Reader(device,STORE/'fragments'/device)
    start=time.perf_counter()
    for group in groups:
        for n,(key,wav,src,r) in enumerate(sources(group,device),1):
            table,delta=a.capture(wav,r)
            info=dict(source=digest(src),device=device,measurements={k:v['hash'] for k,v in table.items()},delta=delta)
            dump(STORE/'index'/device/(key+'.json'),info)
            if n<=2 or n%10==0 or group in ('long','natural'):
                print(group,key,n,a.total,a.count,round(time.perf_counter()-start,2),flush=True)
        print('completed',group,n,'total',a.total,'new',a.count,'peak',round(torch.cuda.max_memory_allocated()/2**20,1),
              'elapsed',round(time.perf_counter()-start,3),flush=True)
if __name__=='__main__':main(sys.argv[1],sys.argv[2:])
