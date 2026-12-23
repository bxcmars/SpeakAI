"""Five-minute controlled passage through the actual article entry. Reused recordings, no human totals."""
from reading40 import Reader,signature,ARTICLE
from lab34 import digest,validate,atomic,torch, D
from passage import assess,read_back,replay
from measure34 import dist,total
from longform35 import S,review
import json,sys,time
O=D/'long40'
LOCK='c802b37efd13119130cb4a6a7b86e1ef7922d53f6410e408393aa8597fbaba92'

def inspect(name,r,meta):
    base=review(name,r)
    spans={x['index']:x['seconds'] for x in meta['spoken']}
    whole=[];accepted=[];center_hits=[];markers=[]
    for s in r['sentences']:
        i=s['index']
        if i in meta['drop']:
            if s['source_range_seconds'] or s['acoustic_words'] or s['segments'] or s.get('review_only_seconds'):
                markers.append(i)
            continue
        a,b=spans[i];pred=s['source_range_seconds']
        fragments=[r['segments'][j] for j in s['segments'] if r['segments'][j]['research_score'] is not None]
        if pred:whole.append(abs((a+b-pred[0]-pred[1])/2))
        if fragments:
            u=fragments[0]['source_range_seconds'][0];v=fragments[-1]['source_range_seconds'][1]
            accepted.append(abs((a+b-u-v)/2));center_hits.append(u<=(a+b)/2<=v)
    data=dict(primary=base,spoken=len(spans),sentence_center_error_s=dist(whole),accepted_attempt_center_error_s=dist(accepted),
        center_in_acoustic_range=total(sum(center_hits),len(spans)),credit_on_skips=markers,independent_cues=r['independent_skip_cues'],
        phones_sparse=r['phonetic_coverage']['unsupported_sentences'],segments=len(r['segments']),valid=r['overview']['valid_fragments'],
        pace=r['overview']['pace'],prosody=r['overview']['prosody'],speech_gaps=r['overview']['speech_breaks'],
        references=r['overview']['reference_words'],independent_alignment_status=r['phonetic_coverage']['status'])
    if name=='changed':
        n,edge=next((n,t) for n,t in enumerate(r['transitions'],1) if t['following']==73)
        x,y=meta['expected'][-1]['seconds']
        def coverage(win):
            if not win:return None
            return max(0.,min(y,win[1])-max(x,win[0]))/(y-x)
        s=r['sentences'][40];frag=r['segments'][s['segments'][0]]
        data['repeat']=dict(first_attempt=meta['expected'][2]['seconds'],second_attempt=spans[40],
            both_in_replay=s['replay_seconds'],scored_clip=frag['source_range_seconds'])
        data['pause']=dict(transition=n,added=[x,y],low_energy=edge['quiet_range_seconds'],speech=edge['speech_break_range_seconds'],
            low_energy_overlap=coverage(edge['quiet_range_seconds']),speech_overlap=coverage(edge['speech_break_range_seconds']))
    return data
def run(device):
    assert digest(D/'protocol40.json')==LOCK
    meta=json.loads((S/'manifest.json').read_text('utf8'))
    assert digest(S/'reference.txt')==meta['reference_sha']
    text=(S/'reference.txt').read_text('utf8')
    out=O/device;out.mkdir(exist_ok=True,parents=True)
    score={};api=None;prior=None
    for key in ('intact','changed'):
        marker=out/(key+'.json');src=S/(key+'.wav')
        assert digest(src)==meta['samples'][key]['sha256']
        if marker.exists():summary=json.loads(marker.read_text('utf8'))
        else:
            if api is None:api=Reader(device)
            summary=assess(api,src,text,'受控长文-拼接样例-第1版',prior)
            atomic(marker,summary)
        attempt=read_back(summary['receipt'])
        if prior:
            assert attempt['previous_recording_id']==prior['recording_id']
            assert attempt['comparison_to_previous']['verified_progress'] is None
        prior=attempt
        r=attempt['measurement'];validate(r)
        assert r['code']==signature() and r['model']==ARTICLE and r['device']==device
        assert len(r['sentences'])==84 and len(r['document']['paragraphs'])==18 and r['overview']['reference_words']==624
        stats=inspect(key,r,meta['samples'][key])
        clips=[e['id'] for e in r['content']['events'] if e['kind'] in
             ('possible_paragraph_skip','possible_sentence_skip','possible_repetition','possible_self_correction')]
        if key=='changed':
            clips.extend(['sentence-41','fragment-'+str(r['sentences'][40]['segments'][0]+1),'transition-'+str(stats['pause']['transition'])])
        else:clips.extend(['sentence-1','sentence-84'])
        stats['clips']=[str(replay(summary['receipt'],src,k)) for k in clips]
        stats.update(receipt=summary['receipt'],report=summary['report'],official_score=None)
        score[key]=stats
    if api is not None:score['torch_peak_mib']=round(torch.cuda.max_memory_allocated()/2**20,1) if device=='cuda' else 0
    elif (out/'report.json').exists():score['torch_peak_mib']=json.loads((out/'report.json').read_text('utf8')).get('torch_peak_mib')
    atomic(out/'report.json',score)
    print('peak',score.get('torch_peak_mib'),'published grade',None,flush=True)
if __name__=='__main__':run(sys.argv[1])
