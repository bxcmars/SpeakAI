from article_engine34 import *
from run_chain import full_rows
def show():
    verify()
    net=Neutral('cuda')
    rev={v:k for k,v in V.items()}
    for group,tags in [('local',['R01','R04','R06']),('control',['repeat_word','replace_word','omit_word'])]:
        table=json.loads((HERE/f'passage34/{group}_cuda.json').read_text('utf8'))
        for k,p,text,flag in full_rows(group):
            if k not in tags:continue
            x,b=load_file(p,maximum=35.)
            q,h=net(controlled_gain(x)[0])
            rr=np.argmax(q,axis=-1)
            ph=np.flatnonzero((rr!=np.r_[-1,rr[:-1]]) & (rr!=BLANK))
            print(k,'expected',[(w,[rev[u] for u in lexicon()[w]]) for w in ['NOTICE','THE','WORDS']] if k=='R01' else '',flush=True)
            print(' '.join(f'{rev.get(rr[i],"?")}{i*.02+.0125:.2f}' for i in ph if (i*.02>4.4)),flush=True)
            print(' '.join(w['text']+' '+str(w['start'])+'-'+str(w['end']) for w in table[k]['observed'][-7:]),flush=True)
if __name__=='__main__':show()
