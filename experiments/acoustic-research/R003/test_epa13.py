import unittest
from epa13 import map_ipa
class SoundSupervision(unittest.TestCase):
    def test_trusted(self):
        content=[('0','A','-'),('Th','T','-'),('IY','IH','-'),('DH','0','-'),('AA','AA','+')]
        self.assertEqual(map_ipa(['T','IY','DH','AA'],content).tolist(),[1,1,2,0])
        self.assertEqual(map_ipa(['TH','IY','DH','AA'],content).tolist(),[-1,1,2,0])
    def test_ambiguous(self):
        self.assertEqual(map_ipa(['AA','AA','D'],[('AA','AA','+'),('D','0','-')]).tolist(),[-1,-1,2])
        with self.assertRaises(ValueError):map_ipa(['D'],[('D','T','+')])
if __name__=='__main__':unittest.main()
