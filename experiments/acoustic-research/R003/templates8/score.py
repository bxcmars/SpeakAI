"""SpeakAI short-sentence research inference. No account, web service or saved audio."""
import argparse,sys,time,wave,os,json,re,hashlib
from pathlib import Path
import numpy as np
from stack import (A,BaseFrames,Neutral,Zipa,UnitNet,word_data,one,run_export,apply,combine,zipseg,
    words,ref,sha,torch,YS,Y0,Grain,Ordered,Alternative,alternate_context,single_prediction,Voice,margin,reverse_evidence,analyze)
from level import controlled_gain,flat_peak_fraction
from capacity8 import sparse_guard,voice_evidence,adjust
from stack import Multilingual,predict,word_signal,forest,word_margins
VERSION='speakai-en-R003.VERSION_TAG'
ROOT_DIGEST='040824d58d40eaa212ef5647bac2a65bb1b7ea68c6d1a21b0673837f7a8b3824'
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
def load_file(path,start=None,end=None,maximum=15.):
    import math,struct
    try:
        with wave.open(str(path),'rb') as stream:
            sr,width,channels=stream.getframerate(),stream.getsampwidth(),stream.getnchannels()
            if sr not in {16000,22050,24000,32000,44100,48000,88200,96000} or width!=2 or channels not in {1,2}:
                return None,'expected_pcm16_mono_or_stereo_16_to_96_khz_wav'
            total=stream.getnframes()
            if start is not None or end is not None:
                if not all(type(v) in (float,int) and math.isfinite(v) for v in (start,end)):
                    return None,'invalid_segment'
                if not (0<=start<end<=total/sr):return None,'invalid_segment'
                offset=round(start*sr)
                n=round(end*sr)-offset
                stream.setpos(offset)
            else:n=total
            if not .5*sr<=n<=maximum*sr:return None,f'outside_0.5_to_{maximum:g}_seconds'
            raw=stream.readframes(n)
            if len(raw)!=width*channels*n:return None,'truncated_wav'
            a=np.frombuffer(raw,dtype='<i2').astype('float32')/32768
            if channels==2 or sr!=16000:
                if np.mean(abs(a)>.998)>.01:return None,'clipping'
                if channels==2:a=a.reshape(-1,2).mean(1)
                if sr!=16000:
                    from scipy.signal import resample_poly
                    m=math.gcd(16000,sr)
                    a=resample_poly(a,16000//m,sr//m)
            return np.ascontiguousarray(a,dtype='float32'),None
    except (wave.Error,EOFError,ValueError,OverflowError,struct.error,RuntimeError,TypeError):return None,'invalid_wav'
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
    plateau=flat_peak_fraction(signal)
    info['flat_peak_fraction']=round(plateau,5)
    if plateau>.01:return info,'attenuated_clipping'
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
def time_evidence(z,ws,values,cut,duration,offset):
    # A short surrounding replay window, not manually labelled word boundaries.
    centers=z['ix']*.02+.0125
    out=[]
    for i,w in enumerate(ws):
        ix=np.where(z['wi']==i)[0]
        s=max(0.,float(centers[ix[0]])-.16)
        e=min(duration,float(centers[ix[-1]])+.18)
        out.append({'index':i,'word':w,'replay_seconds':[round(s+offset,4),round(e+offset,4)],
            'first_peak_s':round(float(centers[ix[0]])+offset,4),'last_peak_s':round(float(centers[ix[-1]])+offset,4),
            'suggest_replay':bool(values[i]>=cut)})
    return out
def split_text(text):
    if not isinstance(text,str) or len(text)>1600:return []
    chunks=[t.strip() for t in re.split(r'(?<=[.!?])\s+',text.strip()) if t.strip()]
    if not 2<=len(chunks)<=8 or any(reference_check(z) for z in chunks):return []
    return chunks
def boundaries(signal,peaks,counts):
    t=np.asarray(peaks)
    if not counts or min(counts)<1 or sum(counts)!=len(t) or np.any(np.diff(t)<=0):return []
    if t[0]<0 or t[-1]>len(signal)/16000:return []
    out=[0]
    for j in np.cumsum(counts)[:-1]:
        lo,hi=t[j-1],t[j]
        center=(lo+hi)/2
        # Search only between neighboring phonetic peaks for a low-energy cut.
        if hi-lo<=.095:cut=round(center*16000)
        else:
            candidate=np.arange(round((lo+.035)*16000),round((hi-.035)*16000),80)
            power=np.array([np.mean(signal[i-240:i+240]**2) for i in candidate])
            energy=10*np.log10(power+1e-10)
            cut=int(candidate[np.argmin(energy+6*np.abs(candidate/16000-center)/(hi-lo))])
        out.append(cut)
    out.append(len(signal))
    if min(np.diff(out))<8000 or max(np.diff(out))>240000:return []
    return out
class Scorer:
    def __init__(self,device=None):
        self.device=device or ('cuda' if torch.cuda.is_available() else 'cpu')
        verify()
        torch.set_num_threads(2)
        self.config=json.loads((A/'calibration.json').read_text('utf8'))
        self.match=dict(np.load(A/'support_trial.npz',allow_pickle=False))
        self.risk=[dict(np.load(A/f'crit{j}_params.npz',allow_pickle=False)) for j in [4,6]]
        self.completion=dict(np.load(A/'word_params.npz',allow_pickle=False))
        self.hub=Neutral(self.device)
        self.base=BaseFrames(self.device)
        self.speech=Voice()
        self.orientation=dict(np.load(A/'direction.npz',allow_pickle=False))
        self.heads=[]
        self.large=None
        self.zip=Zipa()
        self.bert=None
        for name in self.config['params']:
            if name[0] in ('K','W') and self.bert is None:
                self.bert=Multilingual('bert',self.device)
            if name[0] in ('J','L','O') and self.large is None:
                self.large=Alternative('large',self.device)
            for k in range(5):
                c=torch.load(A/f'heads/{name}_{k}.pt',map_location='cpu',weights_only=True)
                if c['cfg']['zip_dim'] and self.zip is None:self.zip=Zipa()
                net=(Ordered if name[0]=='O' else Grain)(**c['cfg'])
                net.load_state_dict(c['net'],strict=True)
                self.heads.append((name,net.eval().to(self.device)))
    @torch.inference_mode()
    def project(self,z,zipx,word,alt):
        def t(x):return torch.as_tensor(x,device=self.device).unsqueeze(0)
        basic=[t(z[k]) for k in ('tar','wi','num','h','cov')]
        basic.extend([torch.ones_like(basic[0],dtype=torch.bool),t(zipx.astype('float16')) if zipx is not None else None])
        full=list(basic)
        multilingual=list(basic)
        if alt is not None:full[3]=t(alternate_context(z['h'],alt))
        if self.bert is not None:multilingual[3]=t(alternate_context(z['h'],z['bert']))
        with torch.autocast('cuda',dtype=torch.float16,enabled=self.device=='cuda'):
            vals=[net(*(full if name[0] in ('L','O','J') else multilingual if name[0] in ('K','W') else basic)) for name,net in self.heads]
        a,w,p,o=[torch.stack(x).squeeze(1) for x in zip(*vals)]
        grades=(a.cpu().numpy()*YS+Y0).clip(0,100).mean(0,dtype=float)
        words_raw=(w[:,:len(word)].cpu().numpy()*20+80).clip(0,100).mean(0,dtype=float)
        ordinal=o[:,:len(word)].sigmoid().cpu().numpy().mean(0,dtype=float)
        phones=p.softmax(-1).cpu().numpy().mean(0,dtype=float)
        ordinal=np.column_stack([ordinal,z['risk']])
        coverage=predict(self.completion,word,np.array([len(word)]))[0]
        return grades,words_raw,ordinal,phones,coverage
    def estimate(self,z,zipx,word,alt):
        features=self.project(z,zipx,word,alt)
        if not all(np.isfinite(x).all() for x in features):
            return float('nan'),np.zeros(len(word)),float('nan')
        score=single_prediction(*features,self.config['calibration'])
        corrected=adjust(score,float(features[-1]),float(z['voice_cap']))
        return float(corrected),word_signal(features[2]),float(features[-1])
    def sentences(self,path,text):
        output=self.result()|dict(scope='sentence_segments',segments=[])
        chunks=split_text(text)
        if not chunks:return output|dict(reason='requires_2_to_8_supported_short_sentences')
        signal,reason=load_file(path,maximum=45.)
        if reason:return output|dict(reason=reason)
        boosted,change=controlled_gain(signal)
        info,reason=quality(boosted)
        if reason:return output|dict(reason=reason)
        q,_=self.hub(boosted)
        _,alignment=analyze(q,' '.join(chunks),True)
        if not alignment['valid']:return output|dict(reason='unsupported_sentence_alignment')
        positions=boundaries(signal,alignment['peak_seconds'],[len(ref(c)[0]) for c in chunks])
        if not positions:return output|dict(reason='review_sentence_boundaries')
        data=[]
        for j,(chunk,s,e) in enumerate(zip(chunks,positions,positions[1:])):
            item=self.score_signal(signal[s:e],chunk,float(s/16000))
            data.append(dict(sentence_index=j,**item))
        return output|dict(state='segments_only',segments=data,reason='whole_reading_not_validated')
    def score(self,path,text,start=None,end=None):
        signal,bad=load_file(path,start,end)
        if bad:return self.result()|dict(reason=bad)
        return self.score_signal(signal,text,float(start or 0))
    def result(self):
        row={'model':VERSION,'scope':'single_sentence','official_score':None,'research_score':None,
             'device':self.device,'state':'withheld','reason':None}
        return row
    def score_signal(self,signal,text,offset=0.):
        row=self.result()
        if signal is None or signal.ndim!=1 or not 8000<=len(signal)<=240000 or not np.isfinite(signal).all():
            return row|dict(reason='invalid_audio_or_duration')
        row['source_range_seconds']=[round(offset,4),round(offset+len(signal)/16000,4)]
        signal,change=controlled_gain(signal)
        info,bad=quality(signal)
        info['input_rms_dbfs']=round(info['rms_dbfs']-change,2)
        info['gain_db']=round(change,3)
        row['audio']=info
        bad=bad or reference_check(text)
        if bad:return row|dict(reason=bad)
        normalized=' '.join(words(text))
        frames=self.speech.frames(signal)
        voice=self.speech.describe(signal,frames)
        info['detected_speech_seconds']=round(float(voice[0]),3)
        if voice[5]>=.90 or voice[6]>=.30:return row|dict(reason='unreliable_speech_spectrum')
        if voice[0]<.24:return row|dict(reason='insufficient_speech')
        base=self.base(signal)
        normal=margin(self.orientation,base)
        flipped=margin(self.orientation,self.base(signal[::-1].copy()))
        if reverse_evidence(normal,flipped):return row|dict(reason='unusual_playback_direction')
        q,h=self.hub(signal)
        z,alignment=combine(signal,normalized,base,q,h)
        if not alignment['valid'] or alignment['unresolved']:return row|dict(reason='alignment_not_supported')
        word=word_data(q,normalized)
        consistency=run_export(self.match,one(z['cov'][8:],word)[None,:])[0]
        row['_reference_support']=float(consistency)
        if consistency<float(self.match['cuts'][0]):return row|dict(reason='review_reading_against_reference')
        zipall=self.zip(signal)
        zipx=zipseg({'p'+str(i):v for i,v in enumerate(zipall)},z['ix'])
        features=word_margins(q,zipall[0],z['tar'],z['wi'],word)
        z['risk']=np.column_stack([forest(m,features) for m in self.risk])
        z['voice_cap']=sparse_guard(voice_evidence(signal,frames,z['tar']),self.config['speech_guard'])[0]
        info['activity_limit']=round(float(z['voice_cap']),3)
        if self.bert is not None:z['bert']=self.bert(signal,z['ix'])
        alt=self.large(signal,z['ix']) if self.large is not None else None
        score,cues,coverage=self.estimate(z,zipx,word,alt)
        if not np.isfinite(coverage) or not np.isfinite(cues).all():return row|dict(reason='numerical_failure')
        if coverage<70:return row|dict(reason='coverage_requires_review')
        if not np.isfinite(score):return row|dict(reason='numerical_failure')
        field=next(r for r in self.config['intervals'] if r[0]<=score<r[1])
        row['development_error_band_90']=[round(floor(score+field[i]),1) for i in [3,4]]
        row['word_evidence']=time_evidence(z,words(text),cues,self.config['review_cut'],len(signal)/16000,offset)
        for item in row['word_evidence']:
            if not item['suggest_replay']:continue
            j=item['index']
            ix=np.flatnonzero(z['wi']==j)
            item['acoustic_evidence']={'aligned_phones':len(ix),'first_phone_peak_s':item['first_peak_s'],
                'last_phone_peak_s':item['last_peak_s'],'cue':'local_acoustic_pattern_needs_review',
                'independent_phone_check':bool(z['risk'][j,1]>=.5)}
        row['duration_group']='shorter_than_0.8s' if len(signal)<12800 else 'standard'
        return row|dict(state='research_only',research_score=round(score,2))
def main(factory=Scorer,extra_check=None):
    sys.addaudithook(policy)
    p=argparse.ArgumentParser(description='Local English short-reading model. PCM16 WAV, mono or stereo. Research only.')
    p.add_argument('--wav',type=Path)
    p.add_argument('--text')
    p.add_argument('--sentences',action='store_true',help='Align 2 to 8 short sentences to <=45 s of audio. No article score.')
    p.add_argument('--start',type=float,help='Segment start, seconds')
    p.add_argument('--end',type=float,help='Segment end, seconds')
    p.add_argument('--device',choices=['cpu','cuda'])
    p.add_argument('--verify',action='store_true')
    p.add_argument('--batch',type=Path,help='UTF-8 JSONL with id, wav and text. Relative audio paths resolve beside the list.')
    a=p.parse_args()
    if a.verify:
        print(json.dumps(dict(model=VERSION,verified=verify(),cuda=torch.cuda.is_available(),asr_assets=extra_check() if extra_check else None)))
        return
    if a.sentences and (a.start is not None or a.end is not None):p.error('Use --sentences or --start/--end')
    if a.batch:
        if a.start is not None or a.end is not None:p.error('For batch input specify start and end inside each record')
        if a.wav or a.text:p.error('Choose a batch or a single input')
        inputs=[json.loads(line) for line in a.batch.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
        root=a.batch.parent
    else:
        if not a.wav and not a.text and sys.stdin.isatty():
            a.wav=Path(input('WAV path: ').strip().strip('"'))
            a.text=input('Reference sentence: ')
        if not a.wav or not a.text:p.error('Provide --wav and --text')
        inputs=[dict(wav=a.wav,text=a.text,start=a.start,end=a.end)]
        root=Path.cwd()
    scorer=factory(a.device)
    for item in inputs:
        if a.sentences or item.get('sentences') is True:
            if item.get('start') is not None or item.get('end') is not None:
                row=scorer.result()|dict(reason='conflicting_segment_modes')
            else:row=scorer.sentences(root/item['wav'],item['text'])
        else:row=scorer.score(root/item['wav'],item['text'],item.get('start'),item.get('end'))
        if 'id' in item:row['id']=item['id']
        print(json.dumps(row,ensure_ascii=False,allow_nan=False),flush=True)
if __name__=='__main__':main()

