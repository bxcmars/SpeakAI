import unittest,torch
from transfer13 import sounds
class TransferTest(unittest.TestCase):
    def test_unknown_and_padded(self):
        labels=torch.tensor([[0,0,1,2,-1,1]])
        target=torch.tensor([[3,1,1,5,6,4]])
        m=torch.tensor([[True,True,True,True,True,False]])
        who=torch.zeros(1,dtype=torch.long)
        c=torch.zeros(1,6,43,requires_grad=True)
        p=torch.tensor([[-4.,-4.,4.,4.,6.,-7.]],requires_grad=True)
        bias=torch.zeros(43,requires_grad=True)
        loss=sounds(p,c,labels,target,m,who,bias)
        self.assertLess(loss,sounds(-p,c,labels,target,m,who,bias))
        loss.backward()
        self.assertEqual(p.grad[0,-2:].abs().sum().item(),0.)
        self.assertEqual(c.grad[0,2:].abs().sum().item(),0.)
        self.assertLess(p.grad[0,3],p.grad[0,2])
        self.assertEqual(sounds(p,c,labels,target,~(m|True),who,bias),0.)
if __name__=='__main__':unittest.main()
