"""Independent V7 family. Additional reference-word acoustic features and a separate reading gate."""
from pathlib import Path
import ast
D=Path(__file__).resolve().parent
S=D/'templates5'
T=D/'templates7'
T.mkdir(exist_ok=True)
def read(p):return p.read_text('utf-8-sig')
def save(p,code):
    ast.parse(code)
    if not p.exists():p.write_text(code,encoding='utf8')
    else:assert read(p)==code,p
def update(x,subs):
    for a,b in subs:
        if a not in x:raise ValueError(a)
        x=x.replace(a,b)
    return x
for f in ('level.py','reading.py','recognizer.py'):save(T/f,read(S/f))
score=update(read(S/'score.py'),[
    ('from level import controlled_gain,flat_peak_fraction','from level import controlled_gain,flat_peak_fraction\nfrom stack import Multilingual,predict,word_signal,forest,word_margins'),
    ('if not .8*sr<=n<=maximum*sr','if not .5*sr<=n<=maximum*sr'),('outside_0.8_to_','outside_0.5_to_'),
    ('12800','8000'),
    ("self.match=dict(np.load(A/'match.npz',allow_pickle=False))","""self.match=dict(np.load(A/'support_trial.npz',allow_pickle=False))
        self.risk=[dict(np.load(A/f'crit{j}_params.npz',allow_pickle=False)) for j in [4,6]]"""),
    ("self.zip=None","self.zip=Zipa()\n        self.bert=None"),
    ("if name[0] in ('L','O') and self.large is None:","""if name[0] in ('K','W') and self.bert is None:
                self.bert=Multilingual('bert',self.device)
            if name[0] in ('J','L','O') and self.large is None:"""),
    ("        if alt is not None:full[3]=t(alternate_context(z['h'],alt))","""        multilingual=list(basic)
        if alt is not None:full[3]=t(alternate_context(z['h'],alt))
        if self.bert is not None:multilingual[3]=t(alternate_context(z['h'],z['bert']))"""),
    ("full if name[0] in ('L','O') else basic","full if name[0] in ('L','O','J') else multilingual if name[0] in ('K','W') else basic"),
    ("coverage=apply(self.completion,word,np.array([len(word)]))[0]","""ordinal=np.column_stack([ordinal,z['risk']])
        coverage=predict(self.completion,word,np.array([len(word)]))[0]"""),
    ("return score,features[2][:,1],float(features[-1])","return score,word_signal(features[2]),float(features[-1])"),
    ("        if consistency<float(self.match['cut']):","""        row['_reference_support']=float(consistency)
        if consistency<float(self.match['cuts'][0]):"""),
    ("        zipx=zipseg({'p'+str(i):v for i,v in enumerate(self.zip(signal))},z['ix']) if self.zip is not None else None","""        zipall=self.zip(signal)
        zipx=zipseg({'p'+str(i):v for i,v in enumerate(zipall)},z['ix'])
        features=word_margins(q,zipall[0],z['tar'],z['wi'],word)
        z['risk']=np.column_stack([forest(m,features) for m in self.risk])
        if self.bert is not None:z['bert']=self.bert(signal,z['ix'])"""),
    ("        row['word_evidence']=time_evidence(z,words(text),cues,self.config['review_cut'],len(signal)/16000,offset)","""        row['word_evidence']=time_evidence(z,words(text),cues,self.config['review_cut'],len(signal)/16000,offset)
        for item in row['word_evidence']:
            if not item['suggest_replay']:continue
            j=item['index']
            ix=np.flatnonzero(z['wi']==j)
            item['acoustic_evidence']={'aligned_phones':len(ix),'first_phone_peak_s':item['first_peak_s'],
                'last_phone_peak_s':item['last_peak_s'],'cue':'local_acoustic_pattern_needs_review',
                'independent_phone_check':bool(z['risk'][j,1]>=.5)}
        row['duration_group']='shorter_than_0.8s' if len(signal)<12800 else 'standard'""")
])
save(T/'score.py',score)
coach=update(read(S/'coach.py'),[
    ('from level import controlled_gain','from level import controlled_gain\nfrom gate7 import decode_gate,veto'),
    ("        if r['reason'] not in","        consistency=r.pop('_reference_support',0.)\n        if r['reason'] not in"),
    ("        if not r['reason'] and check['block']:","        check.update(decode_gate(check['block'],consistency,self.match['cuts']))\n        if not r['reason'] and check['block']:"),
    ("            failure=check['block'] or evidence['block']","""            q=z.pop('_reference_support',0.)
            failure=check['block'] or decode_gate(evidence['block'],q,self.match['cuts'])['block']""")
])
save(T/'coach.py',coach)
export=update(read(D/'export5.py'),[
    ("else '5'","else '7'"),("if not version.isalnum():","if (not version.isalnum()) or version in ['1','2','3','4','5','6']:"),
    ("templates=OUT/'templates5'","templates=OUT/'templates7'"),
    ('from fit5 import FOLDERS','from fit7 import FOLDERS'),
    ("'score.py','recognizer.py'","'score.py','recognizer.py','gate7.py'"),
    ("    if any(n[0] in ('L','O') for n in cfg['params']):","""    if any(n[0] in ('K','W') for n in cfg['params']):
        for file in ['README.md','config.json','preprocessor_config.json','model.safetensors']:
            copy(OUT/'external/w2v-bert-2.0'/file,A/'w2v-bert-2.0'/file)
    if any(n[0] in ('L','O','J') for n in cfg['params']):"""),
    ("    if any((n[0] in ('L','B') and int(n[1:]) in (2,3)) or (n[0] in ('O','T') and int(n[1:]) in (2,3,5)) for n in cfg['params']):","    if cfg['params']:"),
    ("    for name in ['match.npz','direction.npz']:","    assert all(sha(OUT/k)==v for k,v in cfg['additional'].items())\n    for name in ['support_trial.npz','crit4_params.npz','crit6_params.npz','direction.npz']:"),
    ("OUT/'cover5.npz'","OUT/'occupancy_frozen.npz'"),
    ("# Generated by export5.py","# Generated by export7.py"),
    ("('scale5.py',['tone_features','spline','calibrated','single_prediction'])", """('multi_audio.py',['Multilingual']),('occupancy.py',['absence','predict']),
                     ('phone_margin.py',['monotone_cost','ipa_sets','margin_inputs','word_margins']),('word_forest.py',['forest']),
                     ('scale7.py',['word_signal','summary_pair','tone_features','spline','calibrated','single_prediction'])""")
])
save(D/'export7.py',export)
print('New templates validated.')
