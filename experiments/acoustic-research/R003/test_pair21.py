import numpy as np, unittest
from pair21 import make_pool,draw
class Pairs(unittest.TestCase):
    def test_words_and_phones_from_training_only(self):
        token=['a','a','a','b','a','a']
        ny=np.array([1,1,1,1,1,1])
        sp=np.array(['1','2','1','4','5','6'])
        word=np.array([[3]*5]+[[9]*5]*5)
        tar=np.array([2,3]*4+[2,4,2,3])
        ph=np.array([[0]*5,[2]*5]+[[2]*5]*10)
        pair=make_pool(token,ny,ny*2,sp,word,tar,np.tile([0,0],6),ph,np.arange(5))
        self.assertEqual(len(pair),1)
        indices,words,phones,valid=draw(pair,np.random.default_rng(0),4)
        self.assertEqual(indices.tolist(),[0]*4+[1]*4)
        self.assertTrue((words==0).all() and (phones[:,0]==0).all())
        self.assertTrue((valid.sum(1)==1).all())
    def test_unlabeled_cannot_be_comparison(self):
        token=['a','a'];n=np.array([1,1]);sp=np.array(['1','2'])
        bad=np.array([[3]*5,[10]*5]);ph=np.array([[-1]*5,[2]*5])
        a=make_pool(token,n,n,sp,bad,np.array([4,4]),np.array([0,0]),ph,np.arange(2))
        self.assertEqual(len(a),1)
        self.assertFalse(draw(a,np.random.default_rng(0),1)[3].any())
if __name__=='__main__':unittest.main()
