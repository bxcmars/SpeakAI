import unittest,numpy as np,copy,json
from pathlib import Path
from cue41 import candidates,select,single,BLANK,V,features
D=Path(__file__).resolve().parent/'passage34'
class Acoustic(unittest.TestCase):
    def test_token_likelihood_ratio(self):
        h=V['HH'];t=V['T'];q=np.zeros((4,43))
        q[:,BLANK]=10
        self.assertGreater(single(q,h)['competitor_advantage'],0)
        q[2,h]=24
        self.assertLess(single(q,h)['competitor_advantage'],0)
        q[2,t]=29
        self.assertGreater(single(q,h)['competitor_advantage'],0)
        self.assertEqual(single(q,h)['alternative'],t)
        self.assertAlmostEqual(single(q+5,h)['competitor_advantage'],single(q,h)['competitor_advantage'])
    def test_does_not_use_transcript_or_grade_values(self):
        key='ABA_intact'
        row=json.loads((D/'scope41/development'/(key+'.json')).read_text('utf8'))
        raw=np.load(D/'scope41/phones'/(key+'.npz'))['logits']
        one=candidates(row,raw)
        before=copy.deepcopy(row)
        self.assertGreater(len(one),90)
        self.assertTrue(all(np.isfinite(features(v)).all() for v in one))
        self.assertTrue(all(x['window'][0]<=x['anchor']<=x['window'][1] for x in one if x['audible']))
        self.assertFalse(any(x['allow_extra'] for x in one if x['existing']))
        copy2=copy.deepcopy(before);copy2['content']={};copy2['observed']=[]
        for f in copy2['segments']:
            if f['research_score'] is not None:f['research_score']=0.
        self.assertEqual(one,candidates(copy2,raw))
        self.assertEqual(before,row)
    def test_budget_and_retain(self):
        vec=[dict(i=i,existing=i==0,allow_extra=i not in [0,1]) for i in range(20)]
        v=select(vec,np.linspace(1,.1,20),.2,20)
        self.assertEqual(v,[2,3,4])
        self.assertEqual(select(vec,[0.]*20,.5,20),[])
        self.assertEqual(select([],[],.2,0),[])
if __name__=='__main__':unittest.main()
