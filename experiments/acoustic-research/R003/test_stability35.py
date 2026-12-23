import unittest,copy
from pathlib import Path
import json
from stability35 import differences,minimal
class Check(unittest.TestCase):
    def setUp(self):
        root=Path(__file__).resolve().parent/'passage34/full_dev2'
        self.ref=minimal(json.loads((root/'n000.json').read_text('utf8')))
    def test_identity(self):
        self.assertTrue(differences(self.ref,copy.deepcopy(self.ref),'identity')['local_checks_pass'])
    def test_negative(self):
        r=copy.deepcopy(self.ref);r['scores']['0']+=.11
        self.assertFalse(differences(self.ref,r,'queue')['local_checks_pass'])
        self.assertTrue(differences(self.ref,r,'device')['local_checks_pass'])
        r['decisions'].append('changed')
        self.assertFalse(differences(self.ref,r,'device')['local_checks_pass'])
    def test_ranges(self):
        r=copy.deepcopy(self.ref); r['times'][next(iter(r['times']))][0]+=.05
        self.assertFalse(differences(self.ref,r,'device')['local_checks_pass'])
    def test_blank(self):
        r=copy.deepcopy(self.ref);r['scores'].clear()
        self.assertFalse(differences(r,r,'device')['local_checks_pass'])
if __name__=='__main__':unittest.main()
