import unittest
from pathlib import Path
from passage44 import config,make_packet,show,validate,collect,compact
from capture44 import sources,STORE,read,digest
from copy import deepcopy
class EntryTest(unittest.TestCase):
    def example(self,kind='intact'):
        group='natural' if kind=='n106' else 'contrast'
        for k,w,src,r in sources(group):
            if not k.endswith(kind):continue
            idx=read(STORE/'index/cuda'/(k+'.json'))
            features={j:read(STORE/'fragments/cuda'/(h+'.json')) for j,h in idx['measurements'].items()}
            return make_packet(dict(measurement=r,recording_id='demo',article_version='v1',text_sha256='x'),features,digest(src))
    def test_official(self):
        r=self.example()
        self.assertGreater(r['experimental_estimate'],0)
        self.assertFalse(r['whole_score_enabled'])
        self.assertIsNone(r['whole_score'])
        self.assertIn('研究估分',show(r,{}))
        self.assertIn('覆盖',show(r,{}))
        validate(r)
        r['official_score']=100
        with self.assertRaises(ValueError):validate(r)
    def test_no_fake_zero(self):
        z=self.example('n106')
        self.assertIn('不提供整篇估分',show(z,{}))
        self.assertIsNone(compact(z)['experimental_estimate'])
    def test_uncertainty(self):
        t=show(self.example('skip_paragraph'),{})
        self.assertIn('疑似',t)
        self.assertIn('issue-',t)
    def test_retry_serialization(self):
        import json
        for k in ['repeat','repair','long_pause','skip_sentence']:
            z=self.example(k)
            self.assertEqual([], [key for key,v in z.items() if json.loads(json.dumps(v))!=v])
    def test_corrupt_digest(self):
        from tempfile import TemporaryDirectory
        with TemporaryDirectory(dir=STORE) as d:
            f=Path(d)/'broken.json';f.write_text('{}','utf8')
            with self.assertRaises(ValueError):config(f)
if __name__=='__main__':unittest.main()
