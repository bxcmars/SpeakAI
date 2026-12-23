import unittest
from map9 import trusted_pairs,parse_labels
class AlignedLabels(unittest.TestCase):
    def test_vowel(self):
        self.assertEqual(trusted_pairs(['S','AO','NG'],['S','AH','NG']),[(0,0),(2,2)])
    def test_repetition_ambiguity(self):
        self.assertEqual(trusted_pairs(['T','S','S','AA'],['T','S','AA']),[(0,0),(3,2)])
    def test_gap(self):
        self.assertEqual(trusted_pairs(['T','K','AH'],['T','R','K','AH']),[(0,0),(1,2),(2,3)])
        self.assertEqual(trusted_pairs([],['A']),[])
    def test_all(self):
        seq=['T','AA','N','N']
        self.assertEqual(trusted_pairs(seq,seq),list(enumerate(range(4))))
        self.assertEqual(trusted_pairs(['AA','T'],['T','AA']),[])
    def test_parser(self):
        self.assertEqual(parse_labels('B {AO0} [L] (NG)'),[('B',2),('AO',1),('NG',0)])
if __name__=='__main__':unittest.main()
