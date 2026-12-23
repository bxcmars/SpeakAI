import unittest
import numpy as np
from events25 import attach,paired_counts
class Events(unittest.TestCase):
    def test_alignment_and_demographics(self):
        metadata=dict(ids=np.array(['a','b']),n=np.array([2,1]),tar=np.array([1,2,3]),wi=np.array([0,1,0]))
        z=dict(**metadata,x=np.zeros((3,51)))
        x=np.ones((3,2))
        self.assertEqual(attach(x,metadata,z,12).shape,(3,14))
        for k in metadata:
            other={**z,k:z[k][::-1].copy() if k!='wi' else z[k]+1}
            with self.assertRaises(ValueError):attach(x,metadata,other,51)
        z['x'][0,1]=np.inf
        with self.assertRaises(ValueError):attach(x,metadata,z,12)
    def test_correct_pair_counts(self):
        y=np.array([1,0,0,1,1,0]); a=np.array([.4,1,.2,.3,.05,.02]);b=np.array([.9,.2,.3,.4,.7,.1])
        d=paired_counts(y,a,b,np.array([0,0,1,1,2,2]),2,50)
        self.assertEqual([d[k] for k in ['common','lost','won']],[1,0,1])
        self.assertEqual(d['total_change'],1)
if __name__=='__main__':unittest.main()
