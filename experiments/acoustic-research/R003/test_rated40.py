"""Numerical checks only. No generated examples enter an expert-grade corpus."""
import unittest,json,copy
import numpy as np
from frames import OUT
from rated40 import descriptors,split_audit,check_matrix,fit_ridge,predict,repeat_stats,assess
from passage_records import read_back
class Rated(unittest.TestCase):
    def source(self):
        s=json.loads((OUT/'cli40-n210.json').read_text('utf-8-sig'))
        return read_back(s['receipt'])['measurement']
    def test_descriptor_integrity(self):
        r=self.source()
        f=descriptors(r)
        z=copy.deepcopy(r);z['content']={};z['overview']['matched_words']=0;z['overview']['pace']['words_per_minute']=0
        z['overview']['acoustic_coverage']=0;z['overview']['events']={}
        self.assertEqual(descriptors(z),f)
        self.assertTrue('ctc_supported_share' in f and 'vowel_npvi' in f and 'speech_gap_share' in f)
        z=copy.deepcopy(r);z['whole_score']=62
        with self.assertRaises(ValueError):descriptors(z)
        self.assertIsNone(descriptors(dict(state='withheld')))
    def test_spoof_leak(self):
        a=dict(speaker='x',pcm='foo',wave='h',text='title',origin='a',id='1')
        b=dict(speaker='y',pcm='bar',wave='k',text='other',origin='b',id='2')
        self.assertFalse(split_audit([a],[b])['blocked'])
        for key in ('speaker','pcm','wave','id'):
            with self.subTest(key=key):self.assertTrue(split_audit([a],[b|{key:a[key]}])['blocked'])
        self.assertFalse(split_audit([a],[b|{'text':'title'}])['blocked'])
        self.assertEqual(split_audit([a],[b|{'text':'title'}])['overlap']['text'],1)
    def test_missing_and_held_extremes(self):
        x=np.array([[1.,0.,np.nan],[.2,.5,np.nan],[.35,.1,np.nan],[.77,np.nan,np.nan]])
        a=np.array([3.,1.,1.5,2.8]);ids=['a','b','c','d']
        model=fit_ridge(x,a,ids)
        pred=predict(model,x)
        self.assertTrue(np.isfinite(pred).all())
        self.assertGreater(pred[0],pred[1])
        y=predict(model,np.vstack([x,[1e10,-1e10,9999]]))
        np.testing.assert_allclose(pred,y[:-1])
        self.assertTrue(0<=y[-1]<=100)
        other=fit_ridge(np.vstack([x,x[0]]),np.r_[a,a[0]],ids+['a'])
        np.testing.assert_allclose(pred,predict(other,x),rtol=1.e-7)
    def test_real_reliability_formula(self):
        panel=check_matrix([{'a':1,'b':9},{'b':6,'a':2}],0.,10.)
        np.testing.assert_array_equal(panel,[[10,90],[20,60]])
        with self.assertRaises(ValueError):check_matrix([{'a':1,'b':9},{'b':6,'c':2}],0.,10.)
        with self.assertRaises(ValueError):check_matrix([{'a':-1}],0.,10.)
        with self.assertRaises(ValueError):check_matrix([{'a':float('nan')}],0.,10.)
    def test_repeat_filters(self):
        actual=np.array([40.,46.,60.,71.,35.,20.])
        pairs=[(0,1),(2,3),(4,5)]
        z=repeat_stats(actual,np.array([41.,44.,61.,70.,36.,np.nan]),['a','a','b','b','c','c'],pairs)
        self.assertEqual(z['all'],3);self.assertEqual(z['returned'],2)
        self.assertEqual(z['direction_large']['all'],2);self.assertEqual(z['direction_large']['returned'],1)
        self.assertFalse(z['pass_stability'])
        self.assertAlmostEqual(z['delta_MAE'],2.5)
        self.assertIsNone(repeat_stats(actual,actual,['a']*6,[])['pass_stability'])
    def test_no_reject_to_pass(self):
        y=np.array([20.,37.,65.,86.]);p=np.array([np.nan,37.,65.,86.])
        a=assess(y,p,['z','z','q','r'],['unknown','minor','adult','adult'],70.)
        self.assertIsNone(a['all_predictions'])
        self.assertFalse(a['full_performance_pass'])
        self.assertEqual(a['available']['under40']['all'],2)
        self.assertEqual(a['available']['under40']['n'],1)
        self.assertEqual(a['age']['minor']['under40']['n'],1)
if __name__=='__main__':unittest.main()
