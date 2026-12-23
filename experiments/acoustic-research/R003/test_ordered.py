"""Ordered targets recover the human rubric without duplicating people or injecting fictional scores."""
from corpus import *
import unittest
import torch
from ordered import ordered_targets,iso_mean
class Check(unittest.TestCase):
    def test_reconstruction(self):
        m=np.load(OUT/'targets_train.npz')['raters'][:,:,:]
        assert m.shape==(2500,5,5)
        z=torch.as_tensor(m,dtype=torch.float32)
        a=ordered_targets(z)
        self.assertEqual(a.shape,(2500,4,10))
        self.assertTrue((a[:,:,1:]<=a[:,:,:-1]).all().item())
        self.assertTrue((a>=0).all().item() and (a<=1).all().item())
        y=(z[:,:4].mean(-1)-75)/20
        torch.testing.assert_close(iso_mean(a),y,atol=2e-6,rtol=0)
if __name__=='__main__':unittest.main()

