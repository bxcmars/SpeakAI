import unittest,copy,json
from inspect42 import D,S,read
from passage_records import read_back
from decision43 import needs_check,apply_view,review_actions,render_view,versions
class Stability(unittest.TestCase):
    def test_cutoff_band_and_strong_signals(self):
        self.assertTrue(needs_check(.2134,.008,.214))
        self.assertTrue(needs_check(.359,.512,.214))
        self.assertFalse(needs_check(.03,.512,.214))
        self.assertFalse(needs_check(.95,.99,.214))
    def test_cpu_identity_and_no_score_changes(self):
        h=read_back(read(S/'expanded-cpu.json')['receipt']);ref=copy.deepcopy(h)
        actions=review_actions(h,None,None)
        view=apply_view(h,actions)
        self.assertEqual(ref,h);self.assertEqual(view,h)
        self.assertEqual(actions['fallbacks'],[])
        self.assertIsNone(view['measurement']['whole_score'])
        msg=render_view(view,actions)
        self.assertNotIn('还需要独立的整篇专家评分验证',msg)
        self.assertIn('综合分未启用',msg)
    def test_requires_gpu_values(self):
        h=read_back(read(S/'expanded-cuda.json')['receipt'])
        with self.assertRaisesRegex(ValueError,'missing_capture'):review_actions(h,None,None)
    def test_only_usable_unmodified_positions(self):
        h=read_back(read(S/'expanded-cpu.json')['receipt']);r=h['measurement']
        work=review_actions(h,None,None)
        work['changes']=[dict(word_index=1090,old=[True,False],new=[False,None])]
        view=apply_view(h,work)
        self.assertEqual(view['measurement']['overview']['review_word_count'],r['overview']['review_word_count']-1)
        self.assertEqual([s['research_score'] for s in view['measurement']['segments']],[s['research_score'] for s in r['segments']])
        with self.assertRaises(ValueError):apply_view(view,work)
        work['changes'][0]['word_index']=446
        with self.assertRaises(ValueError):apply_view(h,work)
if __name__=='__main__':unittest.main()
