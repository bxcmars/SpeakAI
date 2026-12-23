import unittest
from repetition17 import criteria
class Boundaries(unittest.TestCase):
    def test_p95(self):
        p=lambda level:criteria(12,24,.9,3,level,-2.)
        self.assertTrue(p(12)['pass_study_targets'])
        self.assertFalse(p(12)['optimization_met'])
        self.assertTrue(p(8)['optimization_met'])
        self.assertFalse(p(12.000001)['pass_study_targets'])
    def test_guards(self):
        a=[12,24,.9,3,8.,2.]
        for j,bad in enumerate([11,23,.899,3.001,12.01,-2.01]):
            v=list(a);v[j]=bad
            self.assertFalse(criteria(*v)['pass_study_targets'])
        self.assertFalse(criteria(12,24,.9,3,float('nan'),1)['pass_study_targets'])
if __name__=='__main__':unittest.main()
