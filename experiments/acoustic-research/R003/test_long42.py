from pathlib import Path
import unittest,json,itertools,numpy as np
from phones37 import sequence,evidence
from article_text34 import parse
from long_phonetic42 import checkpoint_path,measure,trace_budget
D=Path(__file__).resolve().parent/'passage34'
V={'SH':0,'ZH':1,'F':2,'S':3,'Z':4,'[UNK]':5,'[PAD]':6}
class Paths(unittest.TestCase):
    def test_very_small_including_edge_ties(self):
        seq=[list(x) for n in range(4) for x in itertools.product(range(3),repeat=n)]
        for s in seq:
            for t in seq:
                self.assertEqual(checkpoint_path(s,t,V,2),sequence(s,t,V))
    def test_gap_crosses_many_checkpoints(self):
        for a,b in [([0,1]+[4]*141+[2,3],[0,1,2,3]),([0]*55+[1],[0]*54+[1]),([4]*53,[2]*31)]:
            for x,y in [(a,b),(b,a)]:
                for block in (1,7,23,1000):
                    self.assertEqual(checkpoint_path(x,y,V,block),sequence(x,y,V))
    def test_asymmetric_and_repeated(self):
        rng=np.random.default_rng(13002)
        for i in range(70):
            a=rng.integers(0,5,size=rng.integers(4,240)).tolist()
            b=rng.integers(0,5,size=rng.integers(1,255)).tolist()
            self.assertEqual(checkpoint_path(a,b,V),sequence(a,b,V))
    def test_matches_original_details(self):
        doc=parse('Alpha beta. Missing unknown. Gamma here.')
        lex={'ALPHA':[0,1,2,1],'BETA':[4,3,4],'GAMMA':[1,0],'HERE':[0,2,4,3]}
        for seq in ([0,6,1,2,1,4,3,4,1,0,6,0,2,4,3],[6]*20,[1]*9):
            scores=np.eye(7)[seq]
            baseline=evidence(doc,scores,lex,V,1.)
            self.assertEqual(measure(doc,scores,lex,V,1.,force=True),baseline)
            self.assertEqual(measure(doc,scores,lex,V,1.),baseline)
    def test_forced_article_on_real_logits(self):
        f=D/'scope41/phones/EBVS_intact.npz'
        q=np.load(f)['logits'];r=json.loads((D/'final40/EBVS_intact.json').read_text('utf8'))
        from article_engine34 import V,lexicon
        self.assertEqual(measure(r['document'],q,lexicon(),V,r['audio']['seconds'],force=True),r['phonetic_coverage'])
    def test_memory(self):
        b=trace_budget(8700,8400)
        self.assertLess(b['path_buffer_bytes'],5*1024*1024)
        self.assertGreater(b['full_path_bytes'],60_000_000)
if __name__=='__main__':unittest.main()
