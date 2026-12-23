"""Public metadata only. Generic search queries for open corpora."""
from public_index import *
def limited(q):
    name='zen8-'+hashlib.sha256(q.encode()).hexdigest()[:12]+'.json'
    file=D/name
    if file.is_file():return
    try:
        url='https://zenodo.org/api/records'
        resp=requests.get(url,params={'q':q,'size':10},timeout=35)
        resp.raise_for_status()
        rows=[dict(id=str(r['id']),title=r['metadata']['title'],description=r['metadata'].get('description','')[:2250],
                   files=[f['key'] for f in r.get('files',[])[:12]]) for r in resp.json()['hits']['hits']]
        file.write_text(json.dumps(dict(source=resp.url,query=q,rows=rows),indent=1,ensure_ascii=False),'utf8')
        print(q,len(rows),flush=True)
    except Exception as e:print(q,str(e)[:130],flush=True)
    time.sleep(1.2)
zen=QUERIES['zenodo']+['"speech assessment" AND "English"','"English pronunciation" AND "dataset"','"accentedness" AND "English" AND "ratings"','"L2" AND "speech" AND "comprehensibility"','"English" AND "reading aloud"','"read speech" AND "proficiency"','"non-native" AND "pronunciation scoring"','"English" AND "pronunciation" AND "learner speech"','"English" AND "repeated reading" AND "audio"','"speaking" AND "pronunciation ratings"','"foreign accent strength"','"mispronunciation detection"','"children" AND "oral reading"','"read aloud" AND "proficiency"','"speaking proficiency" AND "speech"','"English" AND "learner corpus" AND "ratings"']
more=['"rating" AND "repeated reading"','"pronunciation" AND "pretest" AND "English"','"English" AND "L2 comprehensibility"','"comprehensibility" AND "audio" AND "English"','"perceived fluency" AND "speech"','"L2" AND "pronunciation accuracy"','"reading" AND "pronunciation" AND "children"','"prosody" AND "reading" AND "ratings"','"speech" AND "pronunciation ratings"','"English" AND "oral reading fluency"','"speech" AND "pronunciation quality"','"speaking proficiency" AND "English"','"audio" AND "L2" AND "fluency" AND "raters"','"accent" AND "rating" AND "audio"']
if __name__=='__main__':
    with ThreadPoolExecutor(max_workers=2) as pool:
        a=pool.submit(lambda:[limited(q) for q in zen])
        b=pool.submit(lambda:[fetch(('datacite',q)) for q in more])
        a.result();b.result()

