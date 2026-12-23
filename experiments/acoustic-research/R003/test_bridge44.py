import unittest,numpy as np
from bridge44 import bridge,inputs,aggregate,physical,source_key,clip_key
class BridgeTest(unittest.TestCase):
    def setUp(self):
        self.cfg={'phone':[0.,50.,50.],'word':[0.,.5,0,0,0,0,0,.5,0],'accuracy':[0.,.5,0.,.5,0.,0.]}
        self.v=dict(word=[70.,90.,80.],ordinal=np.full((3,5),.3),phones=np.array([[0,0,1],[0,.4,.6],[0,0,1],[0,1,0]]),
          wi=[0,0,1,2],short=80.,pred=[80,85,70,90,98],cap=100.,completion=95.)
    def test_fragment(self):
        v=bridge(self.v,self.cfg)
        self.assertAlmostEqual(v['accuracy'],82.5)
        self.assertAlmostEqual(v['fluency'],70.)
        self.assertAlmostEqual(v['prosody'],90.)
        self.assertAlmostEqual(v['completion'],95.)
        self.assertEqual(v['words'],3)
    def test_physical(self):
        self.assertAlmostEqual(physical(80,75,70,90),64.)
    def test_cap(self):
        a=bridge(self.v,self.cfg); b=bridge(self.v|dict(cap=47.5),self.cfg)
        self.assertEqual(b['completion'],47.5)
        self.assertEqual(a['accuracy'],b['accuracy'])
        self.assertAlmostEqual(a['fluency'],b['fluency']*2)
    def test_degrade_phone(self):
        original=bridge(self.v,self.cfg)
        self.v['phones'][0]=[1,0,0]
        self.assertLess(bridge(self.v,self.cfg)['accuracy'],original['accuracy'])
    def test_invalid_input(self):
        for change in (dict(phones=[[0,0,1]]),dict(wi=[0,1,1,1]),dict(wi=[0,0,2,1]),dict(short=float('nan')),
                       dict(cap=-50),dict(completion=101),dict(ordinal=np.ones((3,5))*1.1)):
            with self.subTest(change=list(change)),self.assertRaises(ValueError):bridge(self.v|change,self.cfg)
    def test_repetition_invariance_and_missed(self):
        v=bridge(self.v,self.cfg)
        a=aggregate([v],0,0,1)
        b=aggregate([v,v],0,0,1)
        self.assertEqual(a['estimate'],b['estimate'])
        c=aggregate([v],3,0,1)
        self.assertAlmostEqual(c['completion'],a['completion']/2)
        self.assertAlmostEqual(c['accuracy'],a['accuracy'])
        self.assertLess(c['estimate'],a['estimate'])
    def test_unknown_has_bounds(self):
        v=bridge(self.v,self.cfg);a=aggregate([v],0,3,1)
        self.assertLess(a['unknown_scenarios'][0],a['estimate'])
        self.assertGreater(a['unknown_scenarios'][1],a['estimate'])
        self.assertAlmostEqual(a['estimate'],aggregate([v],0,0,1)['estimate'])
    def test_timing_only_changes_fluency(self):
        v=bridge(self.v,self.cfg);a=aggregate([v],0,0,1);b=aggregate([v],0,0,.75)
        for k in ['prosody','accuracy','completion']:self.assertEqual(a[k],b[k])
        self.assertAlmostEqual(b['fluency'],.75*a['fluency'])
    def test_clip_overshoot_only(self):
        from bridge44 import protected
        z=protected(self.v|dict(short=34.),self.cfg)
        self.assertEqual(z['completion'],95.)
        self.assertLess(z['preserved_scale'],1.)
        self.assertAlmostEqual(aggregate([z],0,0,1)['estimate'],34.)
        w=protected(self.v|dict(short=100.),self.cfg)
        self.assertAlmostEqual(w['preserved_scale'],1.)
        self.assertAlmostEqual(w['accuracy'],bridge(self.v,self.cfg)['accuracy'])
    def test_original_segment_exact_key(self):
        g=dict(reference='a b c',source_range_seconds=[.5,54.5321])
        self.assertEqual(source_key(g,872513),('a b c',8000,872513))
        self.assertEqual(clip_key('a b c',.5,864513),source_key(g,872513))
        with self.assertRaises(ValueError):source_key(g,872502)
if __name__=='__main__':unittest.main()
