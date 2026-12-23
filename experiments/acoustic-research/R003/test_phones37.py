"""Synthetic transcription primitives only. They never supply human grade annotations."""
import unittest,numpy as np
from article_text34 import parse
from phones37 import evidence

V={x:i for i,x in enumerate('AA P AH K UW T AY M IY S W B R AE Z EH HH L Y D [PAD]'.split())}
LEX={'SAY':[9,2],'YOU':[18,4],'WILL':[10,8,17],'TIME':[5,6,7],'MY':[7,6],'WAY':[10,2],
    'RED':[12,15,19],'WAS':[10,13,14],'YES':[18,15,9],'KEY':[3,8],'TAKE':[5,2,3],
    'PAST':[1,13,9,5],'PAL':[1,13,17],'BY':[11,6],'ME':[7,8],'HELP':[16,15,17,1]}
def synth(labels):
    q=[20]*3
    for k in labels:q.extend((k,k,20))
    q.extend([20]*2)
    return 12.*np.eye(len(V))[q]
def run(t,said):
    seq=[v for w in said.split() for v in LEX[w]]
    z=synth(seq)
    return evidence(parse(t),z,LEX,V,len(z)*.02+.02)

class IndependentPhoneTest(unittest.TestCase):
    text='Say you will time my way.\n\nRed was yes key take past pal.\n\nBy me help.'
    def test_sharp_gap(self):
        a=run(self.text,'SAY YOU WILL TIME MY WAY BY ME HELP')
        self.assertEqual(a['unsupported_sentences'],[1])
        self.assertEqual(a['words'][0]['support'],2)
        self.assertEqual(a['words'][11]['support'],0)
        self.assertEqual(a['sentences'][2]['support'],8)
        self.assertEqual(a['matched'],sum(w['support'] or 0 for w in a['words']))
        self.assertEqual(a['longest_unsupported_words'],7)
    def test_repeated_prefix_and_unknown(self):
        a=run('Time my way. Yes key take.','TIME MY WAY TIME MY WAY YES KEY TAKE')
        self.assertEqual(a['matched'],a['expected'])
        self.assertEqual(a['unsupported_sentences'],[])
        self.assertGreater(a['observed'],a['matched'])
        b=run('Xyxqz. Yes key take.','YES KEY TAKE')
        self.assertEqual(b['words'][0]['support'],None)
        self.assertEqual(b['unsupported_sentences'],[])
    def test_silent(self):
        r=run(self.text,'')
        self.assertEqual(r['status'],'no_usable_phone_events')
        self.assertEqual(r['unsupported_sentences'],[])
    def test_no_confidence_or_target_scores(self):
        r=run(self.text,'SAY YOU WILL TIME MY WAY RED WAS YES KEY TAKE PAST PAL BY ME HELP')
        self.assertNotIn('score',r)
        self.assertEqual(r['matched'],r['expected'])
        centers=[u['range_seconds'][0] for u in r['words']]
        self.assertTrue(all(a<b for a,b in zip(centers,centers[1:])))
        with self.assertRaises(ValueError):evidence(parse('By me.'),np.full((7,21),np.nan),LEX,V,.16)
if __name__=='__main__':unittest.main()
