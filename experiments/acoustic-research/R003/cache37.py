"""Cache a single lightweight independent HuBERT phoneme pass for controlled diagnostics, no ASR, no labels."""
from article_engine34 import Neutral,Tracks,assemble,controlled_gain,plan,load_file,torch,verify,V,BLANK
from frames import OUT,sha,json,time,np,Path
import sys
from measure34 import D

def gather(group):
    if group in ('local','control'):
        from run_chain import full_rows
        for key,p,t,flag in full_rows(group):
            if group=='local' and key not in [f'R0{i}' for i in range(1,7)]:continue
            yield (key,p,sha(p))
    elif group=='long':
        for key in ('intact','changed'):
            p=D/'long35'/(key+'.wav')
            yield ('long_'+key,p,sha(p))
    else:
        for part in ('edited','natural'):
            for ex in json.loads((D/(part+'.json')).read_text('utf8')):
                if ex['group']!=group:continue
                if group=='train' and ex['kind'] not in ('intact','skip_sentence','skip_paragraph','repeat','repair','continuous_reading'):continue
                yield ex['key'],D/ex['audio'],ex['sha']
def main(device,groups):
    dst=D/'ctc37'/device
    dst.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(2)
    verify()
    model=Neutral(device)
    start=time.perf_counter()
    for group in groups:
        items=list(gather(group))
        for k,(key,p,h) in enumerate(items,1):
            dest=dst/(key+'.npz')
            if dest.exists():
                with np.load(dest,allow_pickle=False) as m:assert str(m['wave'])==sha(p)==h
                continue
            assert sha(p)==h
            x,err=load_file(p,maximum=1200.)
            if err or x is None or len(x)<8000:
                print('unsupported',key,err,flush=True)
                continue
            x=controlled_gain(x)[0]
            track=Tracks(x);q=[]
            for pair in plan(track):
                a,b,*_=pair;lp,hidden=model(x[a:b]);del hidden
                q.append((pair,lp))
            logits=assemble(q,track)
            tmp=dest.with_suffix('.tmp.npz')
            np.savez_compressed(tmp,wave=h,seconds=len(x)/16000,logits=logits.astype('float32'))
            tmp.replace(dest)
            if k==1 or k%12==0 or k==len(items):
                print(group,k,len(items),key,len(logits),round(time.perf_counter()-start,2),flush=True)
if __name__=='__main__':main(sys.argv[1],sys.argv[2:])
