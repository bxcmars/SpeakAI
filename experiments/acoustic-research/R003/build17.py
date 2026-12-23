"""Assemble only the selected candidate with verified local speech models and matching spectral transforms."""
from frames import *
from pathlib import Path
import shutil,textwrap,re
from lock17 import write_once
SRC=OUT/'runtime8'
DST=OUT/'runtime9'
def copy(source,dst,expected):
    dst.parent.mkdir(parents=True,exist_ok=True)
    if not dst.exists():
        tmp=dst.with_suffix(dst.suffix+'.partial')
        shutil.copyfile(source,tmp)
        if sha(tmp)!=expected:raise ValueError('source changed '+source.name)
        tmp.replace(dst)
    assert sha(dst)==expected,dst
def txt(path):return path.read_text('utf-8-sig')
def build():
    cfg=OUT/'cal9.json'
    assert sha(cfg)=='6a1462e167a09c90802a3c25b58ea3d704ade1c3c2c53225b3483456f7681d00'
    lock=json.loads(txt(cfg))
    assert not lock['formal_enabled'] and lock['version']=='9'
    assert all(sha(OUT/name)==c for name,c in lock['additional'].items())
    assert sha(SRC/'assets/sha256.json')==lock['old_inventory'] and sha(SRC/'reference-asr/inventory.json')==lock['old_asr']
    A=DST/'assets'
    manifest={}
    for rel,h in json.loads(txt(SRC/'assets/sha256.json')).items():
        if rel.startswith('heads/') or rel=='calibration.json':continue
        copy(SRC/'assets'/rel,A/rel,h)
        manifest[rel]=h
    assert manifest['word_params.npz']==sha(OUT/'occupancy_frozen.npz')
    for k,h in lock['assets'].items():
        s,f=k.removesuffix('.pt').split('_')
        copy(OUT/'model9'/s/('fold'+f+'.pt'),A/'heads'/k,h)
        manifest['heads/'+k]=h
    copy(cfg,A/'calibration.json',sha(cfg))
    manifest['calibration.json']=sha(cfg)
    write_once(A/'sha256.json',json.dumps(manifest,sort_keys=True,indent=2).encode('utf8'))
    root=sha(A/'sha256.json')
    origin=SRC/'reference-asr';reference=DST/'reference-asr'
    for rel,h in json.loads(txt(origin/'inventory.json')).items():
        copy(origin/rel,reference/rel,h)
    copy(origin/'inventory.json',reference/'inventory.json',lock['old_asr'])
    for name in ['level.py','coach.py','reading.py','recognizer.py','gate7.py','signal8.py','capacity8.py','stack.py']:
        copy(SRC/name,DST/name,sha(SRC/name))
    for name in ['evidence9.py','scale9.py']:copy(OUT/name,DST/name,lock['additional'][name])
    source=txt(SRC/'score.py')
    source=source.replace("VERSION='speakai-en-R003.8'","VERSION='speakai-en-R003.9'")
    source=re.sub(r"(?m)^ROOT_DIGEST='[a-f0-9]{64}'$", "ROOT_DIGEST='"+root+"'",source)
    source=source.replace('from level import controlled_gain','from evidence9 import PairHead\nfrom scale9 import apply as grade9\nfrom level import controlled_gain')
    start=source.index('        self.heads=[]')
    end=source.index('    def sentences(',start)
    body=txt(OUT/'candidate17.py')
    source=source[:start]+'        self.load_heads()\n'+textwrap.indent(body[body.index('def load_heads'):],'    ')+'\n'+source[end:]
    source=source.replace("        z['risk']=np.column_stack","        z['margins']=features\n        z['risk']=np.column_stack")
    assert source.count('def project(')==1 and root in source and "z['margins']=features" in source
    compile(source,'score.py','exec')
    write_once(DST/'score.py',source.encode('utf8'))
    from run_release import deployment
    print('frozen',root,'files',len(manifest),'deployment',deployment(DST),flush=True)
if __name__=='__main__':build()
