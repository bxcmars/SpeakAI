"""SO severity and reliability audit. No assumption that array positions identify people."""
from validation import *
from corpus import *
def main():
    rows=load_rows()
    report={}
    for key in ['train','test']:
        group=[r for r in rows if (r['part']=='test')==(key=='test')]
        x=np.stack([r['raters'][0] for r in group])
        sp=np.array([r['speaker'] for r in group])
        a=icc_stats(x)
        b=clustered_icc(x,sp,reps=2000)
        print(key,a['range_mean'],a['ICC_A1'],a['ICC_Ak'],a['permutation_bounds'],a['ICC_1k'],b,flush=True)
        report[key]=dict(**a,speaker_bootstrap=b,source_ratings=list(group[0]['raw'].keys()),identity='No individual reviewer keys or explicit guarantee of constant order in source.')
    (OUT/'rating_check.json').write_text(json.dumps(report,indent=2,allow_nan=False),'utf8')
if __name__=='__main__':main()
