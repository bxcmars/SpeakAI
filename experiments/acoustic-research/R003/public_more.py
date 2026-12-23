from public_index import *
def meta(repo):
    p=D/(repo.replace('/','_')+'.json')
    if not p.exists():
        link='https://huggingface.co/api/datasets/'+repo
        response=requests.get(link,params={'blobs':'true'},timeout=25)
        if not response.ok:print(repo,response.status_code);return
        p.write_text(json.dumps(response.json(),indent=1,ensure_ascii=False),'utf8')
    a=json.loads(p.read_text('utf8'))
    print(repo,a.get('sha'),a.get('gated'),len(a['siblings']),[r['rfilename'] for r in a['siblings'][:5]],(a.get('tags') or [])[:10],flush=True)
def datasets():
    for repo in ['flexge/hubert-pronunciation-dataset-v2','seohyun-kang-ringle/pronunciation','aigc-x/Pronunciation-boldvoice']:
        try:meta(repo)
        except Exception as e:print(str(e)[:80])
    for f in ('25814359','12210494'):
        url='https://api.figshare.com/v2/articles/'+f
        try:
            a=requests.get(url,timeout=25).json()
            (D/(f+'.json')).write_text(json.dumps(a,indent=1),'utf8')
            print(f,len(a.get('files',[])),[r['name'] for r in a.get('files',[])[:6]],flush=True)
        except Exception as e:print(f,str(e)[:70])
if __name__=='__main__':datasets()
