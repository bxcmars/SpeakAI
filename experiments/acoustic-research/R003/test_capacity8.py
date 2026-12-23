import unittest
import numpy as np
from capacity8 import capacity,adjust
class TestCaps(unittest.TestCase):
    def setUp(self):
        self.p={'refs':[.15,.12,.21,.2,.18], 'weights':[.1,.2,.05,.15,.5], 'units':'vowel'}
        a=np.zeros((13,12))
        a[:,0]=12;a[:,1]=4
        a[:,[2,3,8,9,10]]=np.arange(13)[:,None]*.1
        self.a=a
    def test_monotonic(self):
        z=capacity(self.a,self.p)
        self.assertEqual(z[0],0.)
        self.assertEqual(z[-1],100.)
        self.assertTrue((np.diff(z)>=0).all())
        self.assertTrue(np.allclose(z,[capacity(a[None],self.p)[0] for a in self.a]))
    def test_complete_input(self):
        p=np.linspace(5,100,len(self.a))
        c=p*.25+70
        np.testing.assert_array_equal(adjust(p,c,np.full_like(p,100.)),p)
        q=adjust(p,c,capacity(self.a,self.p))
        self.assertTrue((q<=p).all() and (q>=0).all())
        self.assertEqual(q[0],0)
    def test_invalid(self):
        for bad in [np.nan,-.1]:
            self.a[1,8]=bad
            with self.assertRaises(ValueError):capacity(self.a,self.p)
if __name__=='__main__':unittest.main()
