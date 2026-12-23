import json,urllib.request,urllib.parse,concurrent.futures,pathlib
out=pathlib.Path(__file__).parent/'external'
def query(q):
    url='https://huggingface.co/api/datasets?limit=500&search='+urllib.parse.quote(q)
    try:
        r=json.load(urllib.request.urlopen(url,timeout=25))
        (out/('survey-'+q+'.json')).write_text(json.dumps(r),'utf8')
        print(q,len(r))
    except Exception as e: print(q,str(e))
with concurrent.futures.ThreadPoolExecutor(4) as pool:
    list(pool.map(query,['pronunciation','pronounce','pronunciat','accentedness','comprehensibility','oral-reading','speech scoring','speech assessment','speech-assessment','fluency','L2-English','read-aloud','readaloud','mispronunciation','speaking-score','pron-scoring']))
