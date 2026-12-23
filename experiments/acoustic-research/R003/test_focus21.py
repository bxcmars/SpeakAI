import torch,unittest
from focus21 import multi,matched
class Evidence(unittest.TestCase):
    def test_unknown_phones_no_gradient(self):
        mask=torch.tensor([[1,1,1,0]],dtype=torch.bool)
        wi=torch.tensor([[0,1,1,0]])
        v=torch.tensor([[[1.,0,0],[0,0,0],[0,0,1],[1,0,0]]])
        r=torch.zeros((1,4),requires_grad=True)
        loss=multi(r,v,wi,mask)
        loss.sum().backward()
        self.assertLess(r.grad[0,0],0.)
        self.assertFalse(r.grad[0,1:].any())
    def test_real_difference(self):
        words=torch.zeros(2,20)
        risks=torch.zeros(2,20,5);risks[:,0,1]=torch.tensor([1.,-1.])
        sev=torch.tensor([[1.,2.],[-1.,-2.]])
        phone=torch.tensor([[0,1],[0,1]])
        valid=torch.tensor([[True,False]])
        ix=torch.tensor([0,0])
        def cost(a,b):return matched(words,a,b,ix,phone,valid)
        self.assertLess(cost(risks,sev),cost(-risks,-sev))
        self.assertAlmostEqual(float(cost(risks,sev)),float(cost(risks,sev*torch.tensor([1.,10.]))))
if __name__=='__main__':unittest.main()
