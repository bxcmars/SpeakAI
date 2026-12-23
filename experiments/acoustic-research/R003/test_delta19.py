import unittest,numpy as np
from delta19 import estimate,correct,paired
class Delta(unittest.TestCase):
    def test_per_speaker(self):
        s=np.array(['a','b','a','b','c'])
        x=np.array([70,60,80,76,100],float)
        y=np.array([75,70,80,78,99],float)
        b=estimate(x,y,s)
        self.assertAlmostEqual(b['slope'],.5)
        self.assertEqual(b['count'],2)
        pairs=paired(s)
        self.assertEqual({tuple(r) for r in pairs}, {(0,2),(1,3)})
    def test_no_flattening_outliers(self):
        x=np.arange(101,dtype=float)
        o=np.zeros((101,20,5));o[:,4:,1]=1
        a=dict(ordinal=o,nw=np.full(101,4))
        b=dict(slope=.62,center=80.)
        p=correct(x,a,b)
        self.assertTrue(np.allclose(p[:51],x[:51]))
        self.assertTrue(np.min(np.diff(p))>0.)
        self.assertAlmostEqual(p[90],86.2)
        self.assertAlmostEqual(p[80],80.)
        o[:,:4,1]=1
        self.assertTrue(np.all(abs(correct(x,a,b)-x)<=abs(p-x)+1e-8))
if __name__=='__main__':unittest.main()
