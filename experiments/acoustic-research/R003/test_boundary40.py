"""A final expected phone must not steal the next word's onset across a pause."""
import unittest,copy
import numpy as np
from crosspause40 import adjust

class Boundary(unittest.TestCase):
    def setUp(self):
        self.words=[dict(text='cats',first_peak_s=.1125,last_peak_s=.8125,ctc_support=2,start=.05,end=.77),
                    dict(text='go',first_peak_s=.8325,last_peak_s=.9925,ctc_support=1,start=.78,end=1.)]
        self.k={'CATS':[2,3,4,5],'GO':[6,7]}
        x=np.zeros(80,int);x[[5,9,15,40,49]]=[2,3,4,6,7]
        self.l=np.eye(8)[x]
        self.t=type('Tracks',(),{'quiet':lambda _,a,b,c:[(.4,.80)]})()
    def test_duplicate_peak(self):
        z=adjust(self.words,self.l,self.t,self.k,0)
        self.assertEqual(len(z),1)
        self.assertEqual(self.words[0]['last_peak_s'],.3125)
        self.assertEqual(self.words[1]['first_peak_s'],.8125)
        self.assertEqual(self.words[0]['ctc_support'],2)
        self.assertEqual(self.words[1]['text'],'go')
        self.assertEqual(adjust(self.words,self.l,self.t,self.k,0),[])
    def test_protect_real_final(self):
        for mode in ('no_gap','real_match','wrong_next','short','fully_supported'):
            words=copy.deepcopy(self.words);logits=self.l.copy();before=self.t
            if mode=='no_gap':before=type('T',(),{'quiet':lambda _,a,b,c:[]})()
            if mode=='real_match':logits[40]=np.eye(8)[5]
            if mode=='wrong_next':logits[40]=np.eye(8)[3]
            if mode=='short':words[0]['first_peak_s']=.7125
            if mode=='fully_supported':words[0]['ctc_support']=4
            orig=copy.deepcopy(words)
            self.assertEqual(adjust(words,logits,before,self.k,0),[])
            self.assertEqual(words,orig)
if __name__=='__main__':unittest.main()
