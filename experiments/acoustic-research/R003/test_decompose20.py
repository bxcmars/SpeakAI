import unittest,torch,numpy as np
from decompose20 import baseline_targets,SplitHead,paired_contrast
class Decompose(unittest.TestCase):
    def test_heldout_identity_is_not_a_target(self):
        y=np.arange(12,dtype=float).reshape(6,2)
        s=np.array(['a','b','c','a','b','c'])
        d=baseline_targets(y,s,np.array([0,1,3,4]))
        self.assertTrue(np.array_equal(d[[0,1,3,4]],y[[3,4,0,1]]))
        self.assertTrue(np.isnan(d[[2,5]]).all())
        y[0]+=12
        a=baseline_targets(y,s,np.array([0,1,3,4]))
        self.assertTrue(np.array_equal(a[0],d[0]))
    def test_head_preserves_pretrained_start(self):
        seq=torch.nn.Sequential(torch.nn.Linear(12,8))
        h=SplitHead(seq,12).eval()
        x=torch.randn(4,12)
        self.assertTrue(torch.equal(h(x),seq(x)))
    def test_correct_direction_for_meaningful_changes(self):
        y=torch.tensor([.1,.8,.5,.4])
        s=torch.tensor([3,3,1,2])
        self.assertLess(paired_contrast(y,y,s),paired_contrast(-y,y,s))
        self.assertTrue(torch.equal(paired_contrast(y,y,torch.arange(4)),torch.tensor(0.)))
if __name__=='__main__':unittest.main()
