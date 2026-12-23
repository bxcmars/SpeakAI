import unittest,torch
from focal24 import local,ordinal,risk,targets
class Focus(unittest.TestCase):
    def test_strict_total_with_grade_permutations(self):
        all_scores=torch.tensor([[3.,4.,3.,3.,2.],[5.,6.,6.,6.,6.]])*10
        v=targets(all_scores)
        self.assertTrue(torch.equal(v,targets(all_scores.flip(1))))
        self.assertLess(ordinal(torch.tensor([31.,58.]),v).mean(),ordinal(torch.tensor([65.,30.]),v).mean())
    def test_few_severe_favors_evidence(self):
        y=torch.tensor([38.,40.,53.,38.,38.])
        p=torch.tensor([55.,22.,25.,55.,31.])
        c=torch.tensor([2,3,1,4,2])
        a=risk(p,y,c)
        self.assertGreater(a[0],0.)
        self.assertGreater(a[1],0.)
        self.assertTrue((a[2:]==0.).all())
    def test_cannot_compare_padding_or_speech_between_people(self):
        w=torch.tensor([[0.,0.,0.],[1.,1.,1.]],requires_grad=True)
        labels=torch.tensor([[[.8,.8,.8,1.,1.],[0.,0.,0.,.1,1.],[0.,0.,0.,.1,1.]],
            [[0.,0.,0.,.1,1.],[0.,0.,0.,.1,1.],[.9,.9,.9,1.,1.]]])
        keep=torch.tensor([[1,1,0],[1,1,0]],dtype=torch.bool)
        val=local(w,labels,keep);val.sum().backward()
        # The logit marks an error, so gradient descent raises it for the bad word.
        self.assertLess(w.grad[0,0],0.);self.assertGreater(w.grad[0,1],0.)
        self.assertLess(local(w-.1*w.grad,labels,keep)[0],val[0])
        self.assertFalse(w.grad[1].any() or w.grad[:,2].any())
if __name__=='__main__':unittest.main()
