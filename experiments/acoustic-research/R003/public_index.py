"""Search public metadata using generic dataset terms only; no recordings or local content sent."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import requests,time,json,sys,re,hashlib
D=Path(__file__).resolve().parent/'external/public-index'
D.mkdir(exist_ok=True,parents=True)
QUERIES={'hf':['pronunciation','mispron','english-proficiency','speaking','english-reading','l2-english','oral-reading','second-language','learner','learner-speech','EFL','oral-fluency','speech-assessment','accentedness','read-aloud','L2-speech','CELPIP','English-assessment','pronun','speech-evaluation','accent-evaluation','l2eval','l2speech','englisch','spoken-english','accent','english speech score','l2_english','children-reading','AIHub','pronounciation','发音评测','口语评分','发音评分','영어발음','英语口语','발음평가'],
'datacite':['"pronunciation assessment"','"pronunciation scoring"','"L2 English" AND "speech"','"oral reading" AND "fluency"','"English" AND "accentedness"','"reading aloud" AND "English"','"speaking assessment" AND "English"','"read speech" AND "learner"','"child" AND "pronunciation" AND "corpus"','"intelligibility" AND "L2" AND "English"'],
'zenodo':['"pronunciation assessment"','"oral reading fluency"','"L2 English" AND "speech"','"English" AND "accentedness"']}
def fetch(pair):
    key,q=pair
    file=D/(key+'-'+hashlib.sha256(q.encode()).hexdigest()[:12]+'.json')
    if file.is_file():return
    try:
        if key=='hf':
            url='https://huggingface.co/api/datasets'
            params=dict(search=q,limit=300)
        elif key=='datacite':
            url='https://api.datacite.org/dois'
            params={'query':q,'resource-type-id':'dataset','page[size]':150}
        else:
            url='https://zenodo.org/api/records'
            params=dict(q=q,size=60,type='dataset')
        resp=requests.get(url,params=params,timeout=35)
        resp.raise_for_status()
        a=resp.json()
        if key=='hf':
            rows=[dict(id=r['id'],title=r['id'],description=r.get('description','')[:1600],access=r.get('gated'),tags=r.get('tags'),sha=r.get('sha')) for r in a]
        elif key=='datacite':
            rows=[dict(id=r['doi'],title=r['titles'][0]['title'],description=' '.join(s['description'] for s in r.get('descriptions',[]))[:2700],url=r.get('url')) for r in [t['attributes'] for t in a['data']]]
        else:
            rows=[dict(id=r['id'],title=r['metadata']['title'],description=r['metadata'].get('description','')[:2200]) for r in a['hits']['hits']]
        file.write_text(json.dumps(dict(source=resp.url,query=q,rows=rows),indent=1,ensure_ascii=False),'utf8')
        print(key,q,len(rows),flush=True)
    except Exception as e:print(key,q,str(e)[:115],flush=True)
    time.sleep(.48)
def hits(key):
    return {r['id']:r for p in D.glob(key+'-*.json') for r in json.loads(p.read_text('utf8'))['rows']}
if __name__=='__main__':
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(fetch,[(k,q) for k in sys.argv[1:] for q in QUERIES[k]]))
