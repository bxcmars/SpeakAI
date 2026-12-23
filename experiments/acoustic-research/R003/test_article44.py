import unittest
from article44 import sections,flow,union,estimate
from capture44 import read,STORE,sources
from copy import deepcopy
class DocumentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg=read(STORE/'bridge.json')
        cls.cases={}
        for k,_,_,r in sources('contrast'):
            idx=read(STORE/'index/cuda'/(k+'.json'))
            cls.cases[k.split('_',1)[1]]=r,{j:read(STORE/'fragments/cuda'/(h+'.json')) for j,h in idx['measurements'].items()}
            if k.endswith('_long_pause'):break
    def score(self,name):
        r,feat=self.cases[name]
        orig=deepcopy(r)
        z=estimate(r,feat,self.cfg)
        self.assertEqual(orig,r)
        self.assertIsNone(z['whole_score'])
        self.assertIsNone(z['official_score'])
        self.assertFalse(z['whole_score_enabled'])
        return z
    def test_intact(self):
        z=self.score('intact')
        self.assertEqual(z['scope']['missing'],0)
        self.assertEqual(z['scope']['unknown'],0)
        self.assertEqual(z['scope']['reference'],109)
        self.assertEqual(len(z['segments']),14)
        self.assertGreater(z['experimental_estimate'],0)
    def test_phone_corroborated(self):
        a=self.score('intact');b=self.score('skip_sentence');c=self.score('skip_paragraph')
        self.assertEqual(b['scope']['missing'],10)
        self.assertEqual(b['scope']['reference'],109)
        self.assertGreater(c['scope']['missing'],10)
        self.assertGreater(a['experimental_estimate'],b['experimental_estimate'])
        self.assertGreater(b['experimental_estimate'],c['experimental_estimate'])
    def test_no_penalty_when_uncorroborated(self):
        r,feat=deepcopy(self.cases['skip_sentence'])
        i=r['independent_skip_cues'][0]['sentences'][0]
        r['phonetic_coverage']['sentences'][i].update(sparse=False,support=4)
        from whole37 import support_notes
        r['independent_skip_cues']=support_notes(r)
        no_time=estimate(r,feat,self.cfg,time_check=False)
        self.assertEqual(no_time['scope']['missing'],0)
        with_time=estimate(r,feat,self.cfg)
        self.assertEqual(with_time['scope']['missing'],10)
        self.assertIn('time_supported_omission_review',with_time['warnings'])
        r['phonetic_coverage']['sentences'][i].update(sparse=False,support=6)
        r['independent_skip_cues']=support_notes(r)
        z=estimate(r,feat,self.cfg)
        self.assertEqual(z['scope']['missing'],0)
        self.assertEqual(z['scope']['unknown'],10)
        self.assertLess(z['dimensions']['unknown_scenarios'][0],z['experimental_estimate'])
    def test_missing_clip(self):
        r,feat=deepcopy(self.cases['intact']);del feat['0']
        with self.assertRaises(ValueError):estimate(r,feat,self.cfg)
    def test_no_direct_asr_value(self):
        r,feat=deepcopy(self.cases['intact'])
        q=estimate(r,feat,self.cfg);r['overview']['matched_words']=0
        for o in r['observed']:o.update(text='something',confidence=0)
        r['content']['counts']={}
        self.assertEqual(q['experimental_estimate'],estimate(r,feat,self.cfg)['experimental_estimate'])
    def test_time_attribution(self):
        a=self.score('intact')
        b=self.score('long_pause')
        self.assertGreater(b['time']['excess_s'],a['time']['excess_s']+1)
        for k in ['repeat','repair']:
            e=self.score(k)
            self.assertGreater(e['time']['retried_s'],0.)
            self.assertLess(e['time']['factor'],a['time']['factor'])
    def test_overlap(self):
        self.assertEqual(union([[2,4],(3,5),(1,2),(7,8),(7,8)]),[(1,5),(7,8)])
    def test_unavailable(self):
        for k,_,_,r in sources('natural'):
            if k not in ('n106','n114'):continue
            idx=read(STORE/'index/cuda'/(k+'.json'))
            data={j:read(STORE/'fragments/cuda'/(h+'.json')) for j,h in idx['measurements'].items()}
            z=estimate(r,data,self.cfg)
            self.assertIsNone(z['experimental_estimate'])
            self.assertIn('single_sentence_only',z['warnings'])
    def test_timestamp_attribution(self):
        r,feat=deepcopy(self.cases['repeat'])
        for w in r['observed']:
            w.pop('first_peak_s',None)
            w.update(ctc_support=0)
        self.assertEqual(flow(r,self.cfg)['retried_s'],0)
if __name__=='__main__':unittest.main()
