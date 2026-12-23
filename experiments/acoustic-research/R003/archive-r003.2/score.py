"""SpeakAI short-sentence research inference. No account, web service or saved audio."""
import argparse,sys,time,wave,os,json,re,hashlib
from pathlib import Path
import numpy as np
from stack import (A,BaseFrames,Neutral,Zipa,UnitNet,word_data,one,run_export,apply,combine,zipseg,
    words,ref,sha,torch,YS,Y0)
VERSION='speakai-en-R003.2'
ROOT_DIGEST='a92c59485c1b2f2225cf8f81453e70dd43f5092a9708354aaa3fc83aafea7dcd'
def verify():
    path=A/'sha256.json'
    if sha(path)!=ROOT_DIGEST:raise ValueError('Unexpected model inventory')
    manifest=json.loads(path.read_text('utf8'))
    for f,expected in manifest.items():
        if sha(A/f)!=expected:raise ValueError('Asset digest mismatch for '+f)
    return len(manifest)
def policy(event,args):
    if event in {'socket.connect','socket.getaddrinfo','socket.sendto','socket.gethostbyname'}:
        raise RuntimeError('Offline inference does not allow network connections')
def load_file(path):
    try:
        with wave.open(str(path),'rb') as stream:
            if (stream.getframerate(),stream.getsampwidth(),stream.getnchannels())!=(16000,2,1):
                return None,'expected_16k_mono_pcm16_wav'
            n=stream.getnframes()
            if not 12800<=n<=240000:return None,'outside_0.8_to_15_seconds'
            raw=stream.readframes(n)
            if len(raw)!=2*n:return None,'truncated_wav'
            return np.frombuffer(raw,dtype='<i2').astype('float32')/32768,None
    except (wave.Error,EOFError,ValueError):return None,'invalid_wav'
    except OSError:return None,'file_unavailable'
def quality(signal):
    rms=float(10*np.log10(1e-12+np.mean(signal**2)))
    frame=signal[:len(signal)//320*320].reshape(-1,320)
    levels=10*np.log10(1e-12+np.mean(frame**2,axis=1))
    p10,p95=np.percentile(levels,[10,95])
    contrast=float(p95-p10)
    clipping=float(np.mean(abs(signal)>.998))
    info={'seconds':round(len(signal)/16000,4),'rms_dbfs':round(rms,2),'frame_contrast_db':round(contrast,2),'clipped_fraction':round(clipping,5)}
    if rms<-65:return info,'silence'
    if rms<-45:return info,'level_too_low'
    if clipping>.01:return info,'clipping'
    if contrast<12:return info,'insufficient_level_contrast'
    active=np.where(levels>=p95-25)[0]
    boundaries=np.where(np.diff(active)>10)[0]
    info['internal_low_energy_intervals']=[[round(float(active[i]+1)*.02,3),round(float(active[i+1])*.02,3)] for i in boundaries]
    return info,None
def reference_check(text):
    if not isinstance(text,str) or not text.strip():return 'missing_reference'
    text=text.strip()
    if len(text)>240 or re.search(r"[.!?].*[A-Za-z]",text,re.S) or not 3<=len(words(text))<=10:
        return 'requires_one_sentence_3_to_10_words'
    if re.search("[^a-zA-Z ’'.,?!;:\"-]",text):return 'use_english_words_spell_out_digits'
    if ref(text)[2]:return 'unknown_pronunciation_in_dictionary'
    return None
def floor(x):
    return float(np.clip(x,0,100))
class Scorer:
    def __init__(self,device=None):
        self.device=device or ('cuda' if torch.cuda.is_available() else 'cpu')
        verify()
        torch.set_num_threads(2)
        self.config=json.loads((A/'calibration.json').read_text('utf8'))
        self.match=dict(np.load(A/'match.npz',allow_pickle=False))
        self.completion=dict(np.load(A/'word_params.npz',allow_pickle=False))
        self.hub=Neutral(self.device)
        self.base=BaseFrames(self.device)
        self.zip=Zipa()
        self.heads=[]
        for j in self.config['models']:
            for k in range(5):
                c=torch.load(A/f'heads/net{j}_{k}.pt',map_location='cpu',weights_only=True)
                net=UnitNet(**c['cfg'])
                net.load_state_dict(c['net'],strict=True)
                self.heads.append(net.eval().to(self.device))
    @torch.inference_mode()
    def estimate(self,z,zipx,word):
        def t(x):return torch.as_tensor(x,device=self.device).unsqueeze(0)
        inputs=[t(z[k]) for k in ('tar','wi','num','h','cov')]
        inputs.append(torch.ones_like(inputs[0],dtype=torch.bool))
        extra=t(zipx.astype('float16'))
        with torch.autocast('cuda',dtype=torch.float16,enabled=self.device=='cuda'):
            models=[net(*inputs,extra)[0][0] for net in self.heads]
        vals=(torch.stack(models).cpu().numpy().astype(float)*YS+Y0).clip(0,100)
        _,acc,flu,pro,_=vals.mean(0)
        completeness=apply(self.completion,word,np.array([len(word)]))[0]
        score=.8*acc*completeness/100+.1*(flu+pro)
        r=self.config['recipe']
        return floor(score*r['slope']+r['intercept'])
    def score(self,path,text):
        row={'model':VERSION,'scope':'single_sentence','official_score':None,'research_score':None,
             'device':self.device,'state':'withheld','reason':None}
        signal,bad=load_file(path)
        if bad:return row|dict(reason=bad)
        info,bad=quality(signal)
        row['audio']=info
        bad=bad or reference_check(text)
        if bad:return row|dict(reason=bad)
        normalized=' '.join(words(text))
        q,h=self.hub(signal)
        z,alignment=combine(signal,normalized,self.base(signal),q,h)
        if not alignment['valid'] or alignment['unresolved']:return row|dict(reason='alignment_not_supported')
        word=word_data(q,normalized)
        consistency=run_export(self.match,one(z['cov'][8:],word)[None,:])[0]
        if consistency<float(self.match['cut']):return row|dict(reason='review_reading_against_reference')
        zipx=zipseg({'p'+str(i):v for i,v in enumerate(self.zip(signal))},z['ix'])
        score=self.estimate(z,zipx,word)
        if not np.isfinite(score):return row|dict(reason='numerical_failure')
        return row|dict(state='research_only',research_score=round(score,2))
def main():
    sys.addaudithook(policy)
    p=argparse.ArgumentParser(description='Local English short-reading model. 16 kHz mono PCM16 WAV. Research only.')
    p.add_argument('--wav',type=Path)
    p.add_argument('--text')
    p.add_argument('--device',choices=['cpu','cuda'])
    p.add_argument('--verify',action='store_true')
    p.add_argument('--batch',type=Path,help='UTF-8 JSONL with id, wav and text. Relative audio paths resolve beside the list.')
    a=p.parse_args()
    if a.verify:
        print(json.dumps(dict(model=VERSION,verified=verify(),cuda=torch.cuda.is_available())))
        return
    if a.batch:
        if a.wav or a.text:p.error('Choose a batch or a single input')
        inputs=[json.loads(line) for line in a.batch.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
        root=a.batch.parent
    else:
        if not a.wav and not a.text and sys.stdin.isatty():
            a.wav=Path(input('WAV path: ').strip().strip('"'))
            a.text=input('Reference sentence: ')
        if not a.wav or not a.text:p.error('Provide --wav and --text')
        inputs=[dict(wav=a.wav,text=a.text)]
        root=Path.cwd()
    scorer=Scorer(a.device)
    for item in inputs:
        row=scorer.score(root/item['wav'],item['text'])
        if 'id' in item:row['id']=item['id']
        print(json.dumps(row,ensure_ascii=False,allow_nan=False),flush=True)
if __name__=='__main__':main()

