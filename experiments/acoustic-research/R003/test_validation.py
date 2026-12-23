"""Numerical invariants tested with existing five-rater recordings, never replacement annotations."""
from corpus import *
import unittest
import validation as v
class TestValidation(unittest.TestCase):
    @classmethod
    def setUpClass(c):
        rr=[r for r in load_rows() if r['part']=='test']
        c.matrix=np.stack([r['raters'][0] for r in rr])
        c.y=c.matrix.mean(1)
        c.sp=np.array([r['speaker'] for r in rr])
        c.p=np.load(OUT/'selected3.npz')['p']
        c.prior=float(json.loads((OUT/'cal3.json').read_text())['train_mean'])
    def test_icc_absolute(self):
        m=self.matrix
        a=v.icc_stats(m)
        self.assertAlmostEqual(a['ICC_Ak'],reliability(m)['ICC_A5'],10)
        self.assertAlmostEqual(a['ICC_A1'],reliability(m)['ICC_A1'],10)
        self.assertAlmostEqual(a['range_mean'],25.45784,1)
        self.assertEqual(a['k'],5)
        self.assertIsNone(a['confirmed_design_ICC'])
        self.assertEqual(v.icc_stats(m,True)['confirmed_design_ICC'],a['ICC_Ak'])
    def test_permutation(self):
        rng=np.random.default_rng(20261217)
        m=self.matrix
        a,b=v.icc_stats(m)['permutation_bounds']
        self.assertLessEqual(a,b)
        for i in range(30):
            shuffled=rng.permuted(m,axis=1)
            r=v.icc_stats(shuffled)
            self.assertGreaterEqual(r['ICC_Ak'],a-1e-12)
            self.assertLessEqual(r['ICC_Ak'],b+1e-12)
            np.testing.assert_allclose(r['permutation_bounds'],(a,b))
        self.assertAlmostEqual(v.icc_stats(np.sort(m,axis=1))['ICC_Ak'],b)
    def test_low_scores_cannot_disappear(self):
        p=self.p.copy()
        result=v.metrics(self.y,p,self.sp,self.prior)
        self.assertFalse(result['performance_pass'])
        self.assertEqual(result['under40']['all'],75)
        self.assertAlmostEqual(result['under40']['positive_mean'],15.484,2)
        self.assertAlmostEqual(result['worst'],16.015,2)
        self.assertGreater(result['under40']['positive_mean'],result['under40']['signed_mean'])
        p[self.y<40]=np.nan
        withheld=v.metrics(self.y,p,self.sp,self.prior)
        self.assertIsNone(withheld['checks']['under40'])
        self.assertFalse(withheld['performance_pass'])
        self.assertEqual(withheld['under40']['denominator_speakers'],19)
    def test_incomplete_panel(self):
        with self.assertRaises(ValueError):v.icc_stats(self.matrix[:,:1])
        bad=self.matrix.copy();bad[1,1]=np.nan
        with self.assertRaises(ValueError):v.icc_stats(bad)
    def test_no_outputs(self):
        report=v.metrics(self.y,np.full_like(self.y,np.nan),self.sp,self.prior)
        self.assertFalse(report['performance_pass'])
        self.assertEqual(report['n'],0)
    def test_mixed_validity(self):
        p=self.p.copy()
        p[::3]=np.nan
        res=v.metrics(self.y,p,self.sp,self.prior)
        ok=np.isfinite(p)
        a=scores(self.y[ok],p[ok],self.sp[ok])
        self.assertAlmostEqual(a['MAE'],res['MAE'])
        self.assertAlmostEqual(a['PCC'],res['PCC'])
        self.assertEqual(res['n'],int(sum(ok)))
if __name__=='__main__':unittest.main()

