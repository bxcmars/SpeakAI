import unittest
from article_phonetic34 import repeats,prefix
class Test(unittest.TestCase):
    def test_pairs(self):
        x='N AO T IH Z N AA AO T IH Z'.split()
        t=[6.13,6.31,6.39,6.57,6.61,6.87,6.99,7.01,7.09,7.29,7.33]
        witness=repeats(x,t,['N','OW','T','AH','S'])
        self.assertIsNotNone(witness)
        self.assertEqual(witness['repeat_onsets'],[6.13,6.87])
        self.assertIsNone(repeats(x[:5],t[:5],['N','OW','T','AH','S']))
        self.assertIsNone(repeats(x,t,['B','EH','T','ER','Z']))
    def test_restart_with_unspoken_tail(self):
        self.assertEqual(prefix("W IY W SH IY T ER N".split(),"W IY W IH L HH AE V".split()),3)
        self.assertEqual(prefix("W IY L HH AE V SH IY T ER N".split(),"W IY L HH AE V T UW W AA CH".split()),6)
        self.assertEqual(prefix("W IY W IH L".split(),"W IY W IH L".split()),0)
        self.assertEqual(prefix("W IY S EY D".split(),"W IY W IH L".split()),0)
    def test_general(self):
        x=['S','T','EH','P','S','T','EH','P'];t=[i*.09 for i in range(8)]
        self.assertIsNotNone(repeats(x,t,['S','T','EH','P']))
        for seq in ('F IH SH T AY M','AH DH AH DH AH DH','W EY D T OW R S'):
            s=seq.split()
            self.assertIsNone(repeats(s,t[:len(s)],['S','T','EH','P']))
if __name__=='__main__':unittest.main()
