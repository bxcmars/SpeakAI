"""Optional HuPER Recognizer edit-path replay worker, no scoring or persistence."""
import hashlib
import json
import sys
import wave
from collections import defaultdict
from functools import lru_cache
from itertools import dropwhile
from pathlib import Path

import numpy as np
from numba import njit

from server.asr import normalize_token
from server.pronunciation import _lexicon_weight
from server.text import article_segments

MODEL_SHA = "6117404b02dcdeeabf3602feae10c2f95f4f5dcf73df8af92a942e301f510113"

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

@njit(cache=True)
def marginal(emission, match, deletion, ins):
    T, V = emission.shape
    N = match.shape[0]
    # F[t,i,u] after t frames and i reference units, previous raw CTC symbol u.
    # Each time slice is scaled to sum to 1, and the backward pass reuses it.
    F = np.zeros((T+1,N+1,V), np.float64)
    F[0,0,0] = 1.
    scale = np.zeros(T)
    start = np.zeros((N+1,V))
    lz = 0.
    for t in range(T):
        z = 0.
        for i in range(N+1):
            total = 0.
            for v in range(V):
                total += F[t,i,v]
            F[t+1,i,0] = total * emission[t,0]
            z += F[t+1,i,0]
            for v in range(1,V):
                # Incoming raw v distinct from preceding symbol.
                fresh = max(0., total-F[t,i,v])
                mass = F[t,i,v] + ins * fresh
                s = fresh
                if i>0:
                    mass += start[i-1,v]*match[i-1,v]
                    s += deletion[i-1]*start[i-1,v]
                start[i,v] = s
                a = mass*emission[t,v]
                F[t+1,i,v] = a
                z += a
        assert z > 0.
        scale[t] = z
        F[t+1] /= z
        lz += np.log(z)
    tail = np.ones(N+1)
    for i in range(N-1,-1,-1):
        tail[i] = deletion[i]*tail[i+1]
    z = 0.
    for i in range(N+1):
        for v in range(V):
            z += F[T,i,v]*tail[i]
    assert z > 0.
    B = np.empty((N+1,V))
    prev = np.empty_like(B)
    for i in range(N+1):
        B[i,:] = tail[i]/z
    # Distribution over perceived phone (column 0 is DEL) for each reference.
    post = np.zeros((N,V))
    peak = np.zeros((N,V))
    time = np.full((N,V),-1,np.int32)
    moments = np.zeros((N,2))
    gap = np.zeros((N,2))
    suffix = 0.
    for i in range(N):
        suffix += F[T,i,:].sum()*tail[i]/z
        post[i,0] = suffix
        peak[i,0] = suffix
        time[i,0] = T
        gap[i,0] = T*suffix
        gap[i,1] = T*T*suffix
    go = np.empty((N+1,V))
    for t in range(T-1,-1,-1):
        # Weight of a prefix that may next consume symbol v after deletions.
        for i in range(N):
            total = 0.
            for v in range(V):
                total += F[t,i,v]
            for v in range(1,V):
                u = max(0.,total-F[t,i,v])
                if i>0:
                    u += deletion[i-1]*start[i-1,v]
                start[i,v] = u
        inv = 1./scale[t]
        for i in range(N,-1,-1):
            total = B[i,0]*emission[t,0]
            dg = 0.
            for v in range(1,V):
                vout = 0.
                if i<N:
                    a = match[i,v]*B[i+1,v]
                    b = deletion[i]*go[i+1,v]
                    vout = a+b
                    prefix = start[i,v]*emission[t,v]*inv
                    p = prefix*a
                    post[i,v] += p
                    moments[i,0] += t*p
                    moments[i,1] += t*t*p
                    if p>=peak[i,v] and p>0.:
                        peak[i,v]=p
                        time[i,v]=t
                    dg += prefix*b
                go[i,v] = vout
                d = (ins*B[i,v]+vout)*emission[t,v]
                total += d
                prev[i,v] = B[i,v]*emission[t,v]-d
            prev[i,0] = total*inv
            for v in range(1,V):
                prev[i,v] = max(0.,total+prev[i,v])*inv
            if i<N:
                post[i,0] += dg
                gap[i,0] += t*dg
                gap[i,1] += t*t*dg
                if dg>=peak[i,0] and dg>0.:
                    peak[i,0]=dg
                    time[i,0]=t
        B,prev = prev,B
    return post,peak,time,moments,gap,lz+np.log(z),B[0,0]

def collapse(em):
    # Top CTC symbols with their maximum posterior frame in each run.
    y = em.argmax(1)
    edges = np.r_[0,np.where(np.diff(y))[0]+1,len(y)]
    return np.asarray([a+int(em[a:b,y[a]].argmax()) for a,b in zip(edges,edges[1:]) if y[a]],dtype=int)

def tokens(em, peaks, hard=True):
    # Explicit separators keep repeated identical collapsed tokens distinct.
    v = em.shape[1]
    x = np.zeros((len(peaks)*2,v),dtype=np.float64)
    x[1::2,0]=1.
    if hard:
        x[::2] = np.eye(v)[em[peaks].argmax(1)]
    else:
        x[::2,1:]=em[peaks,1:]
        x[::2] /= x[::2].sum(axis=1,keepdims=True)
    return x

def choices(expected,observed):
    # All admissible realized phones and omissions within one dictionary word.
    from server.pronunciation import _edit_paths
    return _edit_paths(observed,expected)[1]

PH='DEL AA AE AH AO AW AY B CH D DH DX EH ER EY F G HH IH IY JH K L M N NG OW OY P R S SH T TH UH UW V W Y Z ZH'.split()
ID={s:i for i,s in enumerate(PH)}
V=len(PH)
VOWELS=set('AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW'.split())
WEAK=set('a the and an to for of at in is was he you her his him we them are can that as has it have be been would could should do some your or but from on me our she with than'.split())

MIN_RMS=10**(-55/20)

@lru_cache(maxsize=40000)
def word_spec(text, variants):
    if not variants:
        return [('?',set(PH),True,True)]
    ref=variants[0]
    allowed=[{t} for t in ref]
    for alt in variants[1:]:
        for i,opts in enumerate(choices(ref,alt)):
            for q in opts:allowed[i].add(q[1] if q is not None else 'DEL')
    result=[]
    for j,t in enumerate(ref):
        accept=set(allowed[j]);weak=text.lower() in WEAK
        if t in ('AA','AO'):accept.update(('AA','AO'))
        if t in ('T','D'):accept.add('DX')
        if t=='DX':accept.update(('T','D'))
        # Reduced unstressed vowels may be legitimate. Treat as unverified.
        if t in ('AH','IH','IY','EH','AE','UW','UH') and (len(ref)>2 or weak):
            accept.update(['AH','IH','IY','EH','UW','UH'])
        accept.add('DX')
        # Do not flag optional phones, linking reductions, or shared word boundaries.
        protect='DEL' in accept or weak and (t in VOWELS or len(ref)<3 or t in ('T','D','H','HH','V','R'))
        result.append((t,accept,protect,weak))
    return result

def reference(c):
    p=[]
    for i,w in enumerate(c['words']):
        info=word_spec(w['text'],tuple(tuple(x)for x in w['variants']))
        for j,(t,ok,protect,weak) in enumerate(info):
            p.append(dict(i=i,j=j,p=t,allow=ok,protect=protect,weak=weak,length=len(info),word=w['text']))
    for n,v in enumerate(p):
        v['boundary']=(v['j']==0 or v['j']==v['length']-1)
        v['protect']=v['protect'] or any(0<=j<len(p) and p[j]['p']==v['p']for j in (n-1,n+1))
    return p

def ref_arrays(ref):
    n=len(ref)
    allowed=np.zeros((n,V),bool)
    target=np.zeros(n,dtype=int)
    for i,u in enumerate(ref):
        target[i]=ID.get(u['p'],0)
        for t in u['allow']:allowed[i,ID[t]]=True
        allowed[i,0]=u['protect']
    return target,allowed

def convert(raw,vocab):
    prob=np.zeros((len(raw),V),np.float64)
    for j,p in enumerate(vocab):prob[:,ID.get(p,0)]+=raw[:,j]
    prob/=prob.sum(1)[:,None]
    return prob

@lru_cache(None)
def dictionary(L):
 vocab=set('AA AE AH AO AW AY B CH D DH EH ER EY F G HH IH IY JH K L M N NG OW OY P R S SH T TH UH UW V W Y Z ZH'.split())
 m=defaultdict(dict);path=L/'models/pronunciation/mfa/english_us_arpa.dict'
 if digest(path) != 'e8c6c7b036ae2b7c78d2768b8dc6b1f9359175b842956d00b48c53c9c332e6b0': raise ValueError('dictionary mismatch')
 for line in path.read_text(encoding='utf8').splitlines():
  if not line.strip():continue
  word,*fields=line.split()
  ph=tuple(x.rstrip('012')for x in dropwhile(_lexicon_weight,fields))
  if ph and set(ph)<=vocab:
   weight=float(fields[0])if _lexicon_weight(fields[0])else 1.
   m[word][ph]=max(m[word].get(ph,0.),weight)
 return {k:[list(x)for x in sorted(v,key=v.get,reverse=True)] for k,v in m.items()}
def contexts(ref,Z):
    n=len(ref)
    # Mark a possible deletion only between two supported neighbouring peaks.
    # No interpolation at sentence ends, repeated boundaries or optional phones.
    ok=np.zeros((n,1),dtype=bool)
    center=np.zeros_like(ok,dtype=float)
    lo=np.zeros_like(center);hi=np.zeros_like(center)
    if n<=2:return ok,center,lo,hi
    p=Z[:,:,1:,0]
    v=p.argmax(2)+1
    peak=Z[np.arange(n)[:,None],np.arange(1)[None,:],v,:]
    anchor=(peak[:,:,0]>=.48)&(peak[:,:,2]>=.48)&(peak[:,:,4]>=MIN_RMS)
    anchor &= np.array([q['p']!='?'for q in ref])[:,None]
    f=peak[:,:,1]
    gap=f[2:]-f[:-2]
    ok[1:-1]=anchor[:-2]&anchor[2:]&(gap>=1)&(gap<=19)
    ok &= np.array([not q['protect']for q in ref])[:,None]
    lo[1:-1]=.0125+.02*f[:-2]
    hi[1:-1]=.0125+.02*f[2:]
    center[1:-1]=(hi[1:-1]+lo[1:-1])/2
    return ok,center,lo,hi


def candidates(words, audio, raw, vocab):
    ref = reference({"words": words})
    prob = convert(raw, vocab)
    peaks = collapse(prob)
    if not len(peaks) or not ref:
        return []
    if len(ref) * len(peaks) > 650000:
        raise ValueError("alignment too large")
    target, legal = ref_arrays(ref)
    target[target == ID["AO"]] = ID["AA"]
    weights = np.where(np.eye(V, dtype=bool)[target], 1., .14)
    weights[target == 0] = .8
    emission = tokens(prob, peaks, True)
    post, _, at, _, _, _, trace = marginal(emission, weights, np.where(target == 0, .3, .065), .065)
    if not np.allclose(post.sum(1), 1.) or not np.isclose(trace, 1.):
        raise ValueError("alignment failed")
    rms = audio[40:40+320*len(prob)].reshape(len(prob), 320).std(1)
    frames = np.where(at < 0, -1, np.r_[peaks, len(prob)][at//2])
    ix = np.clip(frames, 0, len(prob)-1)
    valid = (frames >= 0) & (frames < len(prob))
    local = np.where(valid, prob[ix, np.arange(V)], 0)
    level = np.where(valid, rms[ix], 0)
    z = np.stack([post, frames, local, local, level], axis=2).astype(np.float32)
    ok, _, left, right = contexts(ref, z[:, None])
    evidence = np.minimum(z[:,:,0], z[:,:,2]) * (z[:,:,4] >= MIN_RMS)
    evidence[:,0] = np.where(ok[:,0], z[:,0,0], 0.)
    evidence[legal] = 0
    results = []
    for j, v in enumerate(evidence.argmax(1)):
        if evidence[j,v] < .55 or target[j] == 0:
            continue
        t = .0125 + .02 * frames[j,v]
        start, end = (t,t) if v else (left[j,0],right[j,0])
        results.append(dict(i=ref[j]['i'], support=float(evidence[j,v]),
                            seconds=[max(0., start-.38), min(len(audio)/16000, end+.43)]))
    return results


def run(root, path, text):
    with wave.open(str(path)) as f:
        if f.getparams()[:3] != (1,2,16000) or not 400 <= f.getnframes() <= 16000*90:
            raise ValueError("unsupported recording")
        audio = np.frombuffer(f.readframes(f.getnframes()), dtype='<i2').astype(np.float32)/32768
    lex = dictionary(root)
    words = [dict(text=text[a:b], start=a, end=b, variants=lex.get(normalize_token(text[a:b]), []))
             for kind,a,b in article_segments(text) if kind=='word']
    if not words or len(words)>200:
        raise ValueError("unsupported scope")
    import torch
    from transformers import WavLMForCTC, Wav2Vec2Processor
    model_path = root/'acoustic-research/HuPER-20261224/huper_recognizer'
    if digest(model_path/'model.safetensors') != MODEL_SHA:
        raise ValueError("model mismatch")
    torch.set_num_threads(2)
    processor = Wav2Vec2Processor.from_pretrained(str(model_path),local_files_only=True)
    model = WavLMForCTC.from_pretrained(str(model_path),local_files_only=True,use_safetensors=True).cuda().eval()
    vocab = [processor.tokenizer.convert_ids_to_tokens(i) for i in range(model.config.vocab_size)]
    with torch.inference_mode():
        x = processor(audio,sampling_rate=16000,return_tensors="pt").to("cuda")
        raw = model(**x).logits[0].float().softmax(-1).cpu().numpy()
    items = candidates(words,audio,raw,vocab)
    out = {}
    for q in sorted(items,key=lambda x:-x["support"]):
        i=q["i"]
        if i not in out:
            out[i]=dict(start=words[i]["start"],end=words[i]["end"],seconds=q["seconds"])
    return list(out.values())[:3]


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1]),Path(sys.argv[2]),json.load(sys.stdin)),allow_nan=False))
